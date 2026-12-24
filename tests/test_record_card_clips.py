import json
import wave
from types import SimpleNamespace

import pytest
from google.genai import errors

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import record_card_clips
from mtg_cube_draft.offline.record_card_clips import Audio, ClipFailed

RATE = 24000

KEYS = {'GEMINI_API_KEY_FREE_1': 'key-one', 'GEMINI_API_KEY_FREE_2': 'key-two'}

LOTUS = 'I pick Black Lotus.'
GIVER = 'I pick Giver of Runes.'
LIFE_DEATH = 'I pick Life and Death.'


def pcm(seconds: float = 1.5) -> bytes:
    return bytes(int(seconds * RATE) * 2)


def api_error(code: int, status: str, message: str, details: list | None = None) -> errors.APIError:
    error_class = errors.ClientError if code < 500 else errors.ServerError

    return error_class(
        code, {'error': {'code': code, 'message': message, 'status': status, 'details': details or []}}
    )


def quota_error(period: str, retry_delay: str = '44s') -> errors.APIError:
    """A 429 shaped like Gemini's, naming the quota it hit and how long to wait."""
    return api_error(
        code=429,
        status='RESOURCE_EXHAUSTED',
        message=f'You exceeded your current quota. Please retry in {retry_delay[:-1]}.2s.',
        details=[
            {
                '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                'violations': [{'quotaId': f'GenerateRequestsPer{period}PerProjectPerModel-FreeTier'}],
            },
            {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': retry_delay},
        ],
    )


def overloaded(message: str = 'This model is currently experiencing high demand.') -> errors.APIError:
    return api_error(code=503, status='UNAVAILABLE', message=message)


def bad_request() -> errors.APIError:
    """What every request got while api_version was "v1": a config error, not a card's."""
    return api_error(code=400, status='INVALID_ARGUMENT', message='Unknown name "speechConfig".')


class RemoteProtocolError(Exception):
    """Named like httpx's, which is how a dropped connection is recognised."""


class FakeSpeaker:
    """
    Answers with a clip unless ``answers`` says otherwise.

    ``answers`` maps (key, text), or just a key, to a list of what to do on each call: an
    exception to raise, or None for a normal clip. Once a list runs out, calls succeed.
    """

    def __init__(self, answers: dict | None = None):
        self.answers = {key: list(value) for key, value in (answers or {}).items()}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, api_key: str, text: str) -> Audio:
        self.calls.append((api_key, text))
        for selector in ((api_key, text), api_key):
            queue = self.answers.get(selector)
            if queue:
                outcome = queue.pop(0) if len(queue) > 1 else queue[0]
                if outcome is not None:
                    raise outcome
                break

        return Audio(pcm=pcm(), sample_rate=RATE)

    @property
    def texts(self) -> list[str]:
        return [text for _, text in self.calls]


class FakeClock:
    """Time that moves only when something sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def shipped_parameters():
    return config.import_args(toml_path=paths.config_folder() / 'record_card_clips.toml')


def write_cube(folder):
    """cube_cards.json as ingest_cube_list.py writes it, and the CubeCobra export with Elo."""
    folder.mkdir(parents=True, exist_ok=True)
    cards = [
        {'name': 'Giver of Runes', 'oracle_id': 'oracle-giver'},
        {'name': 'Life // Death', 'oracle_id': 'oracle-life-death'},
        {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus'},
    ]
    (folder / 'cube_cards.json').write_text(json.dumps({'card_count': 3, 'cards': cards}), encoding='utf-8')
    export = {
        'cards': {
            'mainboard': [
                {'details': {'oracle_id': 'oracle-giver', 'elo': 1408.3}},
                # Life // Death has no Elo, so it goes last whatever its place in the cube.
                {'details': {'oracle_id': 'oracle-life-death'}},
                {'details': {'oracle_id': 'oracle-lotus', 'elo': 1821.0}},
            ],
            'basics': ['not a card entry'],
        }
    }
    (folder / 'export.json').write_text(json.dumps(export), encoding='utf-8')


@pytest.fixture
def parameters(shipped_parameters, tmp_path):
    write_cube(tmp_path)

    return {
        **shipped_parameters,
        'verbose': 0,
        'cards_input': str(tmp_path / 'cube_cards.json'),
        'elo_source': str(tmp_path / 'export.json'),
        'env_file': str(tmp_path / 'absent.env'),
        'clip_folder': str(tmp_path / 'clips'),
        'manifest_output': str(tmp_path / 'card_clips.json'),
        # none here: the notices have tests of their own below
        'notices': {},
        'notice_folder': str(tmp_path / 'notices'),
        'api_error_log': str(tmp_path / 'api_errors.log'),
        # The pace is real, and there is no server here to be polite to; _Pacer is tested below.
        'seconds_between_requests': 0.0,
    }


def run(parameters, speaker, environ=None, clock=None):
    clock = clock or FakeClock()

    return record_card_clips.record(
        parameters,
        speaker=speaker,
        environ=KEYS if environ is None else environ,
        sleep=clock.sleep,
        clock=clock,
    )


def manifest(parameters) -> dict:
    with open(parameters['manifest_output'], encoding='utf-8') as file:
        return json.load(file)


# --- the happy path -----------------------------------------------------------------------


def test_every_card_is_recorded_best_elo_first(parameters):
    speaker = FakeSpeaker()

    result = run(parameters, speaker)

    assert speaker.texts == [LOTUS, GIVER, LIFE_DEATH]
    assert result.done_at_end == 3
    assert result.recorded == ['Black Lotus', 'Giver of Runes', 'Life // Death']
    clips = manifest(parameters)['clips']
    assert clips['oracle-lotus']['text'] == LOTUS
    assert clips['oracle-lotus']['voice_name'] == parameters['voice_name']


def test_a_clip_is_a_wav_the_robot_speakers_take(parameters):
    run(parameters, FakeSpeaker())

    with wave.open(str(paths.from_root(parameters['clip_folder'], 'oracle-lotus.wav')), 'rb') as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, RATE)
        assert clip.getnframes() == int(1.5 * RATE)


def test_cube_order_is_kept_when_asked_for(parameters):
    speaker = FakeSpeaker()

    run({**parameters, 'order': 'cube'}, speaker)

    assert speaker.texts == [GIVER, LIFE_DEATH, LOTUS]


def test_a_missing_export_falls_back_to_cube_order(parameters, tmp_path):
    speaker = FakeSpeaker()

    run({**parameters, 'elo_source': str(tmp_path / 'nowhere.json')}, speaker)

    assert speaker.texts == [GIVER, LIFE_DEATH, LOTUS]


def test_a_spoken_name_override_wins(parameters):
    speaker = FakeSpeaker()

    run({**parameters, 'spoken_names': {'Life // Death': 'Life, Death'}}, speaker)

    assert 'I pick Life, Death.' in speaker.texts


def test_a_template_without_the_name_is_refused(parameters):
    with pytest.raises(ValueError, match='name'):
        run({**parameters, 'message_template': 'I pick this one.'}, FakeSpeaker())


# --- resuming -----------------------------------------------------------------------------


def test_a_rerun_asks_for_nothing_already_done(parameters):
    run(parameters, FakeSpeaker())
    speaker = FakeSpeaker()

    result = run(parameters, speaker)

    assert speaker.calls == []
    assert result.stopped_because == 'every card has its clip'


def test_a_changed_text_rerecords_only_that_card(parameters):
    run(parameters, FakeSpeaker())
    speaker = FakeSpeaker()

    result = run({**parameters, 'spoken_names': {'Giver of Runes': 'Giver of Runes!'}}, speaker)

    assert speaker.texts == ['I pick Giver of Runes!.']
    assert result.stale_at_start == 1


def test_a_changed_voice_rerecords_every_card(parameters):
    run(parameters, FakeSpeaker())
    speaker = FakeSpeaker()

    run({**parameters, 'voice_name': 'kore'}, speaker)

    assert len(speaker.calls) == 3


def test_a_deleted_clip_is_recorded_again(parameters):
    run(parameters, FakeSpeaker())
    paths.from_root(parameters['clip_folder'], 'oracle-giver.wav').unlink()
    speaker = FakeSpeaker()

    run(parameters, speaker)

    assert speaker.texts == [GIVER]


# --- keys and quotas ----------------------------------------------------------------------


def test_a_spent_key_hands_over_to_the_next_without_losing_the_card(parameters):
    speaker = FakeSpeaker({'key-one': [quota_error('Day')]})

    result = run(parameters, speaker)

    assert speaker.calls == [
        ('key-one', LOTUS),
        ('key-two', LOTUS),
        ('key-two', GIVER),
        ('key-two', LIFE_DEATH),
    ]
    assert result.keys_spent == ['GEMINI_API_KEY_FREE_1']
    assert result.done_at_end == 3


def test_when_every_key_is_spent_the_run_stops_and_the_next_one_resumes(parameters):
    speaker = FakeSpeaker({('key-one', GIVER): [quota_error('Day')], 'key-two': [quota_error('Day')]})

    first = run(parameters, speaker)

    assert first.done_at_end == 1
    assert first.stopped_because.startswith('every key')
    assert first.keys_spent == list(KEYS)

    second = run(parameters, FakeSpeaker())

    assert second.recorded == ['Giver of Runes', 'Life // Death']


def test_a_per_minute_limit_is_waited_out_as_asked(parameters):
    clock = FakeClock()
    speaker = FakeSpeaker({('key-one', LOTUS): [quota_error('Minute', retry_delay='44s'), None]})

    result = run(parameters, speaker, clock=clock)

    assert 44.0 in clock.sleeps
    assert result.done_at_end == 3
    assert result.keys_spent == []


def test_overload_fails_the_card_after_its_attempts_and_the_run_goes_on(parameters):
    speaker = FakeSpeaker({('key-one', LOTUS): [overloaded()]})

    result = run({**parameters, 'max_attempts': 2}, speaker)

    assert speaker.texts == [LOTUS, LOTUS, GIVER, LIFE_DEATH]
    assert list(result.failed) == ['Black Lotus']
    assert result.done_at_end == 2


def test_a_dropped_connection_is_retried(parameters):
    speaker = FakeSpeaker({('key-one', LOTUS): [RemoteProtocolError('Server disconnected'), None]})

    result = run(parameters, speaker)

    assert result.failed == {}
    assert speaker.texts[:2] == [LOTUS, LOTUS]


def test_failures_in_a_row_stop_the_run(parameters):
    speaker = FakeSpeaker({'key-one': [bad_request()]})

    result = run({**parameters, 'max_consecutive_failures': 2}, speaker)

    # A 400 is not retried: one request per clip.
    assert speaker.texts == [LOTUS, GIVER]
    assert 'in a row' in result.stopped_because


# --- the overload window ------------------------------------------------------------------


def test_a_steady_overload_stops_the_run_after_that_many_requests(parameters):
    speaker = FakeSpeaker({'key-one': [overloaded()]})

    window = {'overload_window': 10, 'overload_max_failures': 6}

    result = run({**parameters, 'max_attempts': 3, **window}, speaker)

    # Two clips' worth of attempts, not the three clips (9 requests) the old rule took.
    assert speaker.texts == [LOTUS] * 3 + [GIVER] * 3
    assert 'overload' in result.stopped_because
    assert (result.requests, result.failed_requests) == (6, 6)
    # An overloaded model is overloaded for every key: the next key is kept for later.
    assert result.keys_spent == []
    assert 'key-two' not in {key for key, _ in speaker.calls}


def test_a_success_does_not_reset_the_window(parameters):
    # Every clip gets through on its second attempt, so no clip ever fails and a count of
    # clips failed in a row would never stop this run, which spends two requests per clip.
    speaker = FakeSpeaker(
        {
            ('key-one', LOTUS): [overloaded(), None],
            ('key-one', GIVER): [overloaded(), None],
            ('key-one', LIFE_DEATH): [overloaded(), None],
        }
    )

    window = {'overload_window': 10, 'overload_max_failures': 3}

    result = run({**parameters, 'max_attempts': 2, **window}, speaker)

    assert result.recorded == ['Black Lotus', 'Giver of Runes']
    assert result.requests == 5
    assert 'overload' in result.stopped_because


def test_overloaded_clips_do_not_count_as_failures_in_a_row(parameters):
    speaker = FakeSpeaker({('key-one', LOTUS): [overloaded()], ('key-one', GIVER): [overloaded()]})

    result = run({**parameters, 'max_attempts': 1, 'max_consecutive_failures': 2}, speaker)

    assert result.recorded == ['Life // Death']
    assert result.stopped_because == 'every card still to do was asked for'


def test_quota_429s_stay_out_of_the_window(parameters):
    speaker = FakeSpeaker(
        {'key-one': [quota_error('Day')], ('key-two', GIVER): [quota_error('Minute'), None]}
    )

    # A window that trips on a single counted request.
    result = run({**parameters, 'overload_window': 1, 'overload_max_failures': 1}, speaker)

    assert result.done_at_end == 3
    assert result.failed_requests == 2


def test_a_window_that_cannot_trip_is_refused(parameters):
    with pytest.raises(ValueError, match='overload_max_failures'):
        run({**parameters, 'overload_window': 10, 'overload_max_failures': 11}, FakeSpeaker())


def test_what_counts_as_an_overload():
    assert record_card_clips.is_overload(overloaded())
    assert record_card_clips.is_overload(api_error(code=500, status='INTERNAL', message='oops'))
    assert record_card_clips.is_overload(RemoteProtocolError('Server disconnected without a response.'))
    assert not record_card_clips.is_overload(quota_error('Minute'))
    assert not record_card_clips.is_overload(bad_request())
    assert not record_card_clips.is_overload(ClipFailed('the answer held no audio'))


# --- the error log ------------------------------------------------------------------------


def test_every_failed_request_is_logged_without_the_key(parameters):
    leaky = overloaded(message='High demand for key=key-one, AIzaSyA1b2C3d4E5f6G7h8I9j0 says hello.')
    speaker = FakeSpeaker({('key-one', LOTUS): [leaky, None]})

    result = run(parameters, speaker)

    log = paths.from_root(parameters['api_error_log']).read_text(encoding='utf-8')
    assert result.error_log == paths.from_root(parameters['api_error_log'])
    assert log.startswith('--- run started ')
    assert 'GEMINI_API_KEY_FREE_1  503 UNAVAILABLE' in log
    assert '1 of the last 1 requests overloaded' in log
    assert 'key-one' not in log
    assert 'AIza' not in log
    assert 'run ended: 3 clip(s) recorded, 1 of 4 request(s) failed' in log


def test_a_failed_clip_is_logged_with_its_card(parameters):
    speaker = FakeSpeaker({('key-one', GIVER): [bad_request()]})

    run(parameters, speaker)

    log = paths.from_root(parameters['api_error_log']).read_text(encoding='utf-8')
    assert 'not an overload, not counted' in log
    assert 'Giver of Runes: failed, left for the next run (400 INVALID_ARGUMENT' in log


def test_a_clean_run_writes_no_log(parameters):
    result = run(parameters, FakeSpeaker())

    assert result.error_log is None
    assert not paths.from_root(parameters['api_error_log']).exists()


def test_a_log_that_cannot_be_written_does_not_stop_the_run(parameters, tmp_path):
    speaker = FakeSpeaker({('key-one', LOTUS): [overloaded(), None]})

    # A folder where the file should be: opening it fails.
    result = run({**parameters, 'api_error_log': str(tmp_path)}, speaker)

    assert result.done_at_end == 3
    assert result.error_log is None


def test_a_rejected_key_is_skipped_and_reported(parameters):
    invalid = api_error(
        code=400,
        status='INVALID_ARGUMENT',
        message='API key not valid. Please pass a valid API key.',
        details=[{'@type': 'type.googleapis.com/google.rpc.ErrorInfo', 'reason': 'API_KEY_INVALID'}],
    )
    speaker = FakeSpeaker({'key-one': [invalid]})

    result = run(parameters, speaker)

    assert list(result.keys_rejected) == ['GEMINI_API_KEY_FREE_1']
    assert result.done_at_end == 3


def test_a_bug_is_not_swallowed_as_a_failed_clip(parameters):
    with pytest.raises(TypeError):
        run(parameters, FakeSpeaker({'key-one': [TypeError('a bug')]}))


def test_the_cap_stops_after_that_many_new_clips(parameters):
    speaker = FakeSpeaker()

    result = run({**parameters, 'maximum_clips': 1}, speaker)

    assert speaker.texts == [LOTUS]
    assert result.done_at_end == 1


def test_no_key_is_an_error_that_says_where_to_put_one(parameters):
    with pytest.raises(RuntimeError, match='GEMINI_API_KEY_FREE_'):
        run(parameters, FakeSpeaker(), environ={})


def test_requests_are_spaced_out(parameters):
    clock = FakeClock()

    run({**parameters, 'seconds_between_requests': 21.0}, FakeSpeaker(), clock=clock)

    assert clock.sleeps == [21.0, 21.0]


def test_a_per_day_429_is_told_apart_from_a_per_minute_one():
    assert record_card_clips.is_daily_quota(quota_error('Day'))
    assert not record_card_clips.is_daily_quota(quota_error('Minute'))
    assert not record_card_clips.is_daily_quota(overloaded())
    assert record_card_clips.retry_delay_seconds(quota_error('Minute', retry_delay='7s')) == 7.0


# --- reading the env file -----------------------------------------------------------------


def test_keys_come_in_natural_order_and_the_environment_wins(tmp_path):
    env_file = tmp_path / '.env'
    env_file.write_text(
        '# a comment\n'
        'GEMINI_API_KEY_FREE_10=ten\n'
        'export GEMINI_API_KEY_FREE_2="two"\n'
        '#GEMINI_API_KEY_FREE_3=commented out\n'
        'GEMINI_API_KEY_FREE_4=\n'
        'OTHER_KEY=other  # not a free key\n',
        encoding='utf-8',
    )

    keys = record_card_clips.api_keys(
        prefix='GEMINI_API_KEY_FREE_',
        env_file=env_file,
        environ={'GEMINI_API_KEY_FREE_10': 'ten from the environment'},
    )

    assert keys == {'GEMINI_API_KEY_FREE_2': 'two', 'GEMINI_API_KEY_FREE_10': 'ten from the environment'}


def test_an_empty_prefix_is_refused(tmp_path):
    with pytest.raises(ValueError):
        record_card_clips.api_keys(prefix='', env_file=tmp_path / '.env', environ={})


# --- the answer and the audio -------------------------------------------------------------


def response(*parts, finish_reason='STOP'):
    content = SimpleNamespace(parts=list(parts))

    return SimpleNamespace(
        candidates=[SimpleNamespace(content=content, finish_reason=finish_reason)], prompt_feedback=None
    )


def audio_part(data=b'\x00\x01', mime_type='audio/L16;codec=pcm;rate=24000'):
    return SimpleNamespace(inline_data=SimpleNamespace(data=data, mime_type=mime_type))


def test_the_audio_and_its_rate_are_read_from_the_answer():
    audio = record_card_clips.audio_from_response(response(SimpleNamespace(inline_data=None), audio_part()))

    assert audio == Audio(pcm=b'\x00\x01', sample_rate=24000)


def test_an_answer_without_audio_is_a_failed_clip_not_an_empty_one():
    with pytest.raises(ClipFailed, match='OTHER'):
        record_card_clips.audio_from_response(response(finish_reason='OTHER'))


def test_a_blocked_prompt_names_its_block_and_the_way_round_it():
    # What Gemini answered for "I pick Voice of Victory.": no candidates, only the block.
    blocked = SimpleNamespace(
        candidates=None, prompt_feedback=SimpleNamespace(block_reason='PROHIBITED_CONTENT')
    )

    with pytest.raises(ClipFailed, match=r'PROHIBITED_CONTENT.*spoken_names'):
        record_card_clips.audio_from_response(blocked)


def test_audio_that_is_not_raw_pcm_is_refused():
    with pytest.raises(ClipFailed, match='mp3'):
        record_card_clips.audio_from_response(response(audio_part(mime_type='audio/mp3')))


@pytest.mark.parametrize(
    ('audio', 'match'),
    [
        (Audio(pcm=pcm(), sample_rate=16000), 'Hz'),
        (Audio(pcm=pcm(seconds=0.1), sample_rate=RATE), 'long'),
        (Audio(pcm=pcm(seconds=20.0), sample_rate=RATE), 'long'),
    ],
)
def test_audio_the_robot_cannot_use_is_refused(shipped_parameters, audio, match):
    with pytest.raises(ClipFailed, match=match):
        record_card_clips.check_audio(audio=audio, parameters=shipped_parameters)


def test_a_refused_clip_is_not_saved(parameters):
    class ShortSpeaker(FakeSpeaker):
        def __call__(self, api_key, text):
            super().__call__(api_key, text)
            return Audio(pcm=pcm(seconds=0.1), sample_rate=RATE)

    result = run({**parameters, 'max_consecutive_failures': 5}, ShortSpeaker())

    assert result.done_at_end == 0
    assert not paths.from_root(parameters['clip_folder'], 'oracle-lotus.wav').exists()


# --- paths --------------------------------------------------------------------------------


def test_relative_paths_are_resolved_against_the_project_root(shipped_parameters, relocate_project_root):
    root = relocate_project_root()
    write_cube(root / 'data' / 'cube')
    parameters = {
        **shipped_parameters,
        'verbose': 0,
        'cards_input': 'data/cube/cube_cards.json',
        'elo_source': 'data/cube/export.json',
        'env_file': 'absent.env',
        'clip_folder': 'data/voice/cards',
        'manifest_output': 'data/voice/card_clips.json',
        'seconds_between_requests': 0.0,
    }

    run(parameters, FakeSpeaker())

    assert (root / 'data' / 'voice' / 'cards' / 'oracle-lotus.wav').is_file()
    assert (root / 'data' / 'voice' / 'card_clips.json').is_file()


# --- the notices --------------------------------------------------------------------------

CANNOT_READ = "I can't read every card. Check the ones in red."


def test_the_notices_are_recorded_first_into_their_own_folder_and_section(parameters, tmp_path):
    """Every draft can need them, so they come before even the best card."""
    parameters = {**parameters, 'notices': {'cannot_read': CANNOT_READ}}
    speaker = FakeSpeaker()

    result = run(parameters, speaker)

    assert speaker.texts == [CANNOT_READ, LOTUS, GIVER, LIFE_DEATH]
    assert result.done_at_end == 4 and result.recorded[0] == 'notice cannot_read'
    with wave.open(str(tmp_path / 'notices' / 'cannot_read.wav'), 'rb') as clip:
        assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, RATE)
    written = manifest(parameters)
    assert written['notices']['cannot_read']['text'] == CANNOT_READ
    assert 'kind' not in written['notices']['cannot_read']  # the section says it
    assert set(written['clips']) == {'oracle-lotus', 'oracle-giver', 'oracle-life-death'}
    assert written['clip_count'] == 3
    assert not (tmp_path / 'clips' / 'cannot_read.wav').exists()


def test_a_notice_is_recorded_again_only_when_its_sentence_changes(parameters):
    parameters = {**parameters, 'notices': {'cannot_read': CANNOT_READ}}
    run(parameters, FakeSpeaker())

    again = FakeSpeaker()
    assert run(parameters, again).stopped_because == 'every card has its clip' and again.texts == []

    changed = FakeSpeaker()
    result = run({**parameters, 'notices': {'cannot_read': 'Some cards are unreadable.'}}, changed)
    assert changed.texts == ['Some cards are unreadable.'] and result.stale_at_start == 1


def test_a_failed_notice_is_named_and_the_cards_go_on(parameters):
    parameters = {**parameters, 'notices': {'cannot_read': CANNOT_READ}}
    speaker = FakeSpeaker({('key-one', CANNOT_READ): [ClipFailed('refused')]})

    result = run(parameters, speaker)

    assert result.failed == {'notice cannot_read': 'refused'}
    assert result.recorded == ['Black Lotus', 'Giver of Runes', 'Life // Death']


@pytest.mark.parametrize('name, text', [('Cannot Read', 'x'), ('../cannot_read', 'x'), ('cannot_read', '  ')])
def test_a_notice_the_robot_could_not_ask_for_or_that_says_nothing_is_refused(parameters, name, text):
    with pytest.raises(ValueError, match='notice'):
        run({**parameters, 'notices': {name: text}}, FakeSpeaker())


def test_the_shipped_config_has_the_notices_the_robot_says_in_the_folder_it_reads(shipped_parameters):
    from mtg_cube_draft.runtime import card_clips

    for notice in (card_clips.CANNOT_READ, card_clips.CHECK_PACK, card_clips.ALREADY_PICKED):
        assert notice in shipped_parameters['notices']
    robot = card_clips.CardClips.from_config(sample_rate=RATE)
    assert robot.notice_folder == paths.from_root(shipped_parameters['notice_folder'])
