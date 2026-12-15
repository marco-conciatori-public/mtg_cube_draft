"""
Record the clip that says each cube card's name as a pick, a day's free Gemini quota at a time.

Run it from the IDE with no arguments, once a day. Everything comes from
``configs/record_card_clips.toml``.

Why clips recorded ahead, and why a few at a time: DESIGN.md sections 7 and 13. Gemini TTS
allows about 20 requests a day per model on the free tier and a draft is 45 picks, so the robot
cannot say its picks live. It plays the clip recorded here for the card it picked instead, and
says nothing when that card has none yet (PLAN 2.4).

**Resumable by construction.** A card is done when its clip is on disk and the manifest says
that clip speaks the current text in the current voice. Each run asks only for the cards that
are not done, best Elo first, and writes every clip and the manifest as it goes, so a run
stopped by the quota, by an error or by closing the IDE loses at most the clip in flight. The
same rule re-records exactly the clips a config change made stale, and nothing else.

**Several free keys, one after the other.** Every key named with the configured prefix is
used until its daily quota runs out, then the next takes over. When the last one is spent the
run stops and the next day's run carries on.

**Two kinds of 429.** Gemini answers 429 both for the per-minute rate limit, which clears by
itself, and for the per-day quota, which does not until the reset. Only the first is waited
out; the second moves to the next key at once, because on the free tier every request counts
against the day, failed ones included, so retrying a spent key buys nothing.

Development PC only: the robot plays these clips, it never makes them.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import json
import os
import re
import time
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list

_SUMMARY_PRINT_LEVEL = 1
_PROGRESS_PRINT_LEVEL = 1
_DETAIL_PRINT_LEVEL = 2

# How many failures to name in the summary before switching to a count.
_NAMES_LISTED = 10

_ORDER_ELO = 'elo'
_ORDER_CUBE = 'cube'

_NAME_FIELD = '{name}'
_SPLIT_CARD_SEPARATOR = ' // '
_SPLIT_CARD_SPOKEN = ' and '

# The robot's speakers take mono 16 bit and nothing else (see sample_rate in the config).
_CHANNELS = 1
_SAMPLE_WIDTH_BYTES = 2

_RATE_LIMITED = 429
# 429 is in here for its per-minute meaning only: a per-day one is told apart before this is
# consulted, by _PER_DAY_PATTERN.
_TRANSIENT_STATUS_CODES = frozenset({_RATE_LIMITED, 500, 502, 503, 504})
_KEY_REJECTED_STATUS_CODES = frozenset({401, 403})
# A key Google does not accept comes back as a 400 INVALID_ARGUMENT, the same status as a bad
# request, so only the reason tells it apart from a card the model would not say.
_KEY_REJECTED_MARKERS = ('API_KEY_INVALID', 'API key not valid', 'API key expired')
# The violated quota's id names its period: GenerateRequestsPerDayPerProjectPerModel-FreeTier
# against ...PerMinute... for the rate limit.
_PER_DAY_PATTERN = re.compile(r'per[\s_-]?day', re.IGNORECASE)
# How long a 429 asks to be left alone: a google.rpc.RetryInfo detail ("retryDelay": "44s"),
# or, failing that, the message's own "Please retry in 44.08s".
_RETRY_DELAY_PATTERNS = (
    re.compile(r"""retry[_-]?delay["']?\s*[:=]\s*["']?(\d+(?:\.\d+)?)s""", re.IGNORECASE),
    re.compile(r'retry in (\d+(?:\.\d+)?)\s*s', re.IGNORECASE),
)
# An overloaded endpoint often just drops the connection instead of answering 503, which
# reaches here as a transport error from the HTTP library rather than as an APIError. Matched
# by class name, since which HTTP library google-genai uses has already changed once.
_TRANSPORT_ERROR_NAMES = frozenset(
    {'TransportError', 'RemoteProtocolError', 'RemoteDisconnected', 'ConnectionError', 'TimeoutException'}
)
# Characters of an error's message kept for a log line, which only needs to say what it was.
_REASON_LENGTH = 160

_MANIFEST_VERSION = 1


class DailyQuotaUsed(Exception):
    """The key has used its quota for the day: the next key takes over."""


class KeyRejected(Exception):
    """Google does not accept the key at all: the next key takes over, and the summary says so."""


class ClipFailed(Exception):
    """This card's clip failed in a way that says nothing against the key. The card stays to do."""


@dataclass(frozen=True)
class Audio:
    """Raw 16 bit little-endian PCM, as Gemini sends it, with the rate it was sent at."""

    pcm: bytes
    sample_rate: int


@dataclass(frozen=True)
class ClipRequest:
    card: cube_list.CubeCard
    text: str


# (api key, text) -> its audio. GeminiSpeaker in a real run; a fake in the tests.
Speaker = Callable[[str, str], Audio]


@dataclass
class RecordingRun:
    """What one run did, for the summary and the tests."""

    card_count: int = 0
    to_do_at_start: int = 0
    stale_at_start: int = 0
    recorded: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    keys_spent: list[str] = field(default_factory=list)
    keys_rejected: dict[str, str] = field(default_factory=dict)
    stopped_because: str = ''
    done_at_end: int = 0


def main(**overrides: Any) -> RecordingRun:
    """Load the config and record clips until the cards or the day's quota run out."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return record(parameters)


def record(
    parameters: dict[str, Any],
    speaker: Speaker | None = None,
    environ: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> RecordingRun:
    """
    Record from an already loaded config.

    :param speaker: injected in the tests so that nothing here touches the network.
    :param environ: where keys are looked up before the env file. Defaults to the process
        environment.
    :param sleep: injected in the tests, which have no rate limit to respect.
    :param clock: as above.
    """
    verbose = parameters.get('verbose', 0)
    requests = clip_requests(parameters)
    clip_folder = _resolve(parameters['clip_folder'])
    manifest_path = _resolve(parameters['manifest_output'])
    manifest = read_manifest(manifest_path)

    to_do = [request for request in requests if not is_current(manifest, request, parameters, clip_folder)]
    run = RecordingRun(
        card_count=len(requests),
        to_do_at_start=len(to_do),
        stale_at_start=sum(1 for request in to_do if request.card.oracle_id in manifest),
    )

    if not to_do:
        run.stopped_because = 'every card has its clip'
    else:
        keys = api_keys(
            prefix=parameters['api_key_env_prefix'],
            env_file=_resolve(parameters['env_file']),
            environ=environ,
        )
        if not keys:
            raise RuntimeError(
                f'No Gemini key found: add the free keys to "{_resolve(parameters["env_file"])}" '
                f'(gitignored) as {parameters["api_key_env_prefix"]}1=..., '
                f'{parameters["api_key_env_prefix"]}2=..., or set them in the environment.'
            )
        if verbose >= _PROGRESS_PRINT_LEVEL:
            print(f'{len(to_do)} of {len(requests)} card clips to record. Keys in order: {", ".join(keys)}')

        _record_clips(
            to_do=to_do,
            keys=keys,
            speaker=speaker or GeminiSpeaker(parameters),
            manifest=manifest,
            manifest_path=manifest_path,
            clip_folder=clip_folder,
            parameters=parameters,
            pacer=_Pacer(interval=parameters['seconds_between_requests'], sleep=sleep, clock=clock),
            run=run,
        )

    run.done_at_end = sum(1 for request in requests if is_current(manifest, request, parameters, clip_folder))
    if verbose >= _SUMMARY_PRINT_LEVEL:
        _print_summary(run=run, clip_folder=clip_folder)

    return run


# --- what to record, and in which order ----------------------------------------------------


def clip_requests(parameters: dict[str, Any]) -> list[ClipRequest]:
    """Every cube card with the sentence to say for it, in recording order."""
    template = parameters['message_template']
    if _NAME_FIELD not in template:
        raise ValueError(f'message_template must contain {_NAME_FIELD}, got "{template}".')
    overrides = parameters.get('spoken_names', {})

    cards = ordered_cards(cards=_read_cube_cards(parameters), parameters=parameters)

    return [ClipRequest(card=card, text=message_text(card.name, template, overrides)) for card in cards]


def message_text(name: str, template: str, spoken_names: Mapping[str, str]) -> str:
    """The sentence the clip says for ``name``."""
    return template.replace(_NAME_FIELD, spoken_name(name, spoken_names))


def spoken_name(name: str, spoken_names: Mapping[str, str]) -> str:
    """``name`` as it should be said: the config's override if it has one."""
    if name in spoken_names:
        return spoken_names[name]

    # Read out literally, "Life // Death" comes out as "Life slash slash Death".
    return name.replace(_SPLIT_CARD_SEPARATOR, _SPLIT_CARD_SPOKEN)


def ordered_cards(cards: list[cube_list.CubeCard], parameters: dict[str, Any]) -> list[cube_list.CubeCard]:
    """The cards in the order to record them, so that the first days cover the likeliest picks."""
    order = parameters['order']
    if order == _ORDER_CUBE:
        return cards
    if order != _ORDER_ELO:
        raise ValueError(f'order must be "{_ORDER_ELO}" or "{_ORDER_CUBE}", got "{order}".')

    elo_path = _resolve(parameters['elo_source'])
    if not elo_path.is_file():
        if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
            print(f'No CubeCobra export at "{elo_path}" to read Elo from: recording in cube order.')
        return cards

    ratings = elo_ratings(elo_path)
    # Stable, so cards with no Elo keep their cube order behind the rated ones.
    return sorted(cards, key=lambda card: (card.oracle_id not in ratings, -ratings.get(card.oracle_id, 0.0)))


def elo_ratings(export_path: Path) -> dict[str, float]:
    """Oracle id -> CubeCobra draft Elo, from a CubeCobra cube JSON export."""
    payload = json.loads(export_path.read_text(encoding='utf-8'))
    boards = payload.get('cards', [])
    # Newer exports split the cards by board; older ones were a single list.
    entry_lists = (
        [value for value in boards.values() if isinstance(value, list)]
        if isinstance(boards, dict)
        else [boards]
    )

    ratings: dict[str, float] = {}
    for entries in entry_lists:
        for entry in entries:
            details = entry.get('details') if isinstance(entry, dict) else None
            if not isinstance(details, dict):
                continue
            oracle_id = details.get('oracle_id')
            elo = details.get('elo')
            # bool is an int, and True is not a rating.
            if oracle_id and isinstance(elo, int | float) and not isinstance(elo, bool):
                ratings[oracle_id] = float(elo)

    return ratings


def _read_cube_cards(parameters: dict[str, Any]) -> list[cube_list.CubeCard]:
    path = _resolve(parameters['cards_input'])
    if not path.is_file():
        raise FileNotFoundError(
            f'Cube card list not found: "{path}". Run ingest_cube_list.py first, which builds it '
            f'from the CubeCobra export.'
        )

    cards = cube_list.from_dictionaries(json.loads(path.read_text(encoding='utf-8')).get('cards', []))
    # The clip is looked up by the oracle id the recogniser reports, so a card without one
    # could be recorded but never played.
    unnamed = [card.name for card in cards if not card.oracle_id]
    if unnamed:
        raise ValueError(
            f'{len(unnamed)} card(s) have no oracle id, which names their clip: {unnamed[:_NAMES_LISTED]}'
        )

    return cards


# --- what is already done ------------------------------------------------------------------


def read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Oracle id -> the manifest's entry for its clip. Empty before the first run."""
    if not path.is_file():
        return {}

    return dict(json.loads(path.read_text(encoding='utf-8')).get('clips', {}))


def is_current(
    manifest: Mapping[str, dict[str, Any]],
    request: ClipRequest,
    parameters: dict[str, Any],
    clip_folder: Path,
) -> bool:
    """True when this card's clip is on disk and says the current text in the current voice."""
    entry = manifest.get(request.card.oracle_id)
    if entry is None:
        return False

    return (
        entry.get('text') == request.text
        and entry.get('model_name') == parameters['model_name']
        and entry.get('voice_name') == parameters['voice_name']
        and clip_path(clip_folder, request.card).is_file()
    )


def clip_path(clip_folder: Path, card: cube_list.CubeCard) -> Path:
    return clip_folder / f'{card.oracle_id}.wav'


# --- keys ----------------------------------------------------------------------------------


def api_keys(prefix: str, env_file: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """
    Name -> key for every variable whose name starts with ``prefix``, in natural name order.

    No list of names to keep in step with the env file: every GEMINI_API_KEY_FREE_1, _2, ...
    (or _MARCO, which the log then shows when that key runs out) is used. The environment wins
    over the file, and empty values are skipped.
    """
    if not prefix:
        # An empty prefix matches PATH and everything else, and would send it as a key.
        raise ValueError('api_key_env_prefix is empty.')

    values = read_env_file(env_file) if env_file.is_file() else {}
    values.update(os.environ if environ is None else environ)
    names = sorted(
        (name for name, value in values.items() if name.startswith(prefix) and value), key=_natural_order
    )

    return {name: values[name] for name in names}


def read_env_file(path: Path) -> dict[str, str]:
    """``NAME=value`` lines of a .env file. Comments, blank lines and ``export`` are allowed."""
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        line = line.removeprefix('export ').lstrip()
        name, separator, value = line.partition('=')
        if not separator:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        else:
            value = value.split(' #', 1)[0].strip()
        values[name.strip()] = value

    return values


def _natural_order(name: str) -> list[int | str]:
    # "_2" before "_10". re.split puts text at even and numbers at odd positions, so two names
    # never compare a number with text.
    return [int(part) if part.isdigit() else part for part in re.split(r'(\d+)', name)]


# --- asking Gemini -------------------------------------------------------------------------


class GeminiSpeaker:
    """Text to audio with Gemini TTS, one client per key."""

    def __init__(self, parameters: dict[str, Any]) -> None:
        self._model_name = parameters['model_name']
        self._api_version = parameters['api_version']
        self._timeout_milliseconds = int(parameters['timeout_seconds'] * 1000)
        self._config = types.GenerateContentConfig(
            response_modalities=['AUDIO'],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=parameters['voice_name'])
                )
            ),
        )
        self._clients: dict[str, genai.Client] = {}

    def __call__(self, api_key: str, text: str) -> Audio:
        if api_key not in self._clients:
            self._clients[api_key] = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    api_version=self._api_version,
                    timeout=self._timeout_milliseconds,
                    # Retries are decided here, not by the client: on the free tier each one is a
                    # request out of the day's quota, and a per-day 429 must not be retried at all.
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        response = self._clients[api_key].models.generate_content(
            model=self._model_name,
            contents=text,
            config=self._config,
        )

        return audio_from_response(response)


def audio_from_response(response: Any) -> Audio:
    """
    The audio in a generate_content answer.

    A refusal is not an error: it comes back as a 200 with no audio in it. Raising here keeps it
    from being saved as an empty clip, which the resume rule would then count as done.
    """
    finish_reasons = []
    for candidate in response.candidates or []:
        finish_reasons.append(str(candidate.finish_reason))
        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        for part in parts:
            inline_data = part.inline_data
            if inline_data is not None and inline_data.data:
                return Audio(pcm=inline_data.data, sample_rate=_sample_rate(inline_data.mime_type))

    reason = f', finish reason {", ".join(finish_reasons)}' if finish_reasons else ''
    raise ClipFailed(f'the answer held no audio{reason}')


def _sample_rate(mime_type: str | None) -> int:
    """The rate in a raw PCM mime type such as ``audio/L16;codec=pcm;rate=24000``."""
    text = (mime_type or '').lower()
    if 'l16' not in text and 'pcm' not in text:
        raise ClipFailed(f'the audio came back as "{mime_type}", not raw 16 bit PCM')
    match = re.search(r'rate=(\d+)', text)
    if match is None:
        raise ClipFailed(f'the audio format "{mime_type}" names no sample rate')

    return int(match.group(1))


class _Pacer:
    """Keeps requests at least ``interval`` seconds apart, to stay under the per-minute limit."""

    def __init__(self, interval: float, sleep: Callable[[float], None], clock: Callable[[], float]) -> None:
        self._interval = interval
        self._sleep = sleep
        self._clock = clock
        self._last_request: float | None = None

    def wait_for_turn(self) -> None:
        if self._last_request is not None:
            remaining = self._interval - (self._clock() - self._last_request)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request = self._clock()

    def pause(self, seconds: float) -> None:
        if seconds > 0:
            self._sleep(seconds)


def speak_with_retries(
    speaker: Speaker,
    api_key: str,
    text: str,
    parameters: dict[str, Any],
    pacer: _Pacer,
) -> Audio:
    """
    One clip's audio, retrying what clears by itself.

    Raises DailyQuotaUsed or KeyRejected when the key cannot go on, and ClipFailed when this
    clip failed for any other API reason. Anything else is a bug and is left to propagate.
    """
    attempts = max(1, parameters['max_attempts'])
    for attempt in range(1, attempts + 1):
        pacer.wait_for_turn()
        try:
            return speaker(api_key, text)
        except ClipFailed:
            raise
        except errors.APIError as error:
            if is_daily_quota(error):
                raise DailyQuotaUsed(_reason(error)) from error
            if _is_key_rejected(error):
                raise KeyRejected(_reason(error)) from error
            if error.code not in _TRANSIENT_STATUS_CODES or attempt == attempts:
                raise ClipFailed(_reason(error)) from error
            # Kept under another name: Python unbinds an except clause's name when it ends.
            retried = error
        except Exception as error:
            if not _is_transport_error(error):
                raise
            if attempt == attempts:
                raise ClipFailed(_reason(error)) from error
            retried = error

        wait = _wait_before_retry(error=retried, attempt=attempt, parameters=parameters)
        if parameters.get('verbose', 0) >= _PROGRESS_PRINT_LEVEL:
            print(f'    retrying in {wait:.0f} s: {_reason(retried)}')
        pacer.pause(wait)

    raise AssertionError('unreachable: the last attempt returns or raises')


def is_daily_quota(error: Exception) -> bool:
    """True for a 429 naming a per-day quota, as opposed to the per-minute rate limit."""
    if getattr(error, 'code', None) != _RATE_LIMITED:
        return False

    return bool(_PER_DAY_PATTERN.search(_error_text(error)))


def retry_delay_seconds(error: Exception) -> float | None:
    """The wait a 429 asks for, if it names one."""
    text = _error_text(error)
    for pattern in _RETRY_DELAY_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return float(match.group(1))

    return None


def _wait_before_retry(error: Exception, attempt: int, parameters: dict[str, Any]) -> float:
    if getattr(error, 'code', None) == _RATE_LIMITED:
        asked = retry_delay_seconds(error)
        return asked if asked is not None else parameters['rate_limit_wait_seconds']

    return parameters['retry_backoff_seconds'] * 2 ** (attempt - 1)


def _is_key_rejected(error: errors.APIError) -> bool:
    if error.code in _KEY_REJECTED_STATUS_CODES:
        return True

    text = _error_text(error)
    return any(marker in text for marker in _KEY_REJECTED_MARKERS)


def _is_transport_error(error: Exception) -> bool:
    return any(cls.__name__ in _TRANSPORT_ERROR_NAMES for cls in type(error).__mro__)


def _error_text(error: Exception) -> str:
    details = getattr(error, 'details', None)
    detail_text = json.dumps(details) if isinstance(details, dict | list) else str(details or '')

    return f'{error} {detail_text}'


def _reason(error: Exception) -> str:
    """The error's head for a log line, "429 RESOURCE_EXHAUSTED: ...", not the whole JSON body."""
    if isinstance(error, errors.APIError):
        head = f'{error.code} {error.status}'
        message = (error.message or '').strip()
    else:
        head = type(error).__name__
        message = str(error).strip()
    if len(message) > _REASON_LENGTH:
        message = message[:_REASON_LENGTH] + '...'

    return f'{head}: {message}' if message else head


# --- the run -------------------------------------------------------------------------------


def _record_clips(
    to_do: list[ClipRequest],
    keys: dict[str, str],
    speaker: Speaker,
    manifest: dict[str, dict[str, Any]],
    manifest_path: Path,
    clip_folder: Path,
    parameters: dict[str, Any],
    pacer: _Pacer,
    run: RecordingRun,
) -> None:
    verbose = parameters.get('verbose', 0)
    key_names = list(keys)
    key_position = 0
    consecutive_failures = 0
    maximum_clips = parameters['maximum_clips']

    for request in to_do:
        if 0 < maximum_clips <= len(run.recorded):
            run.stopped_because = f'maximum_clips ({maximum_clips}) reached'
            return

        while key_position < len(key_names):
            key_name = key_names[key_position]
            if verbose >= _DETAIL_PRINT_LEVEL:
                print(f'  asking for "{request.text}" with {key_name}')
            try:
                audio = speak_with_retries(
                    speaker=speaker,
                    api_key=keys[key_name],
                    text=request.text,
                    parameters=parameters,
                    pacer=pacer,
                )
                seconds = check_audio(audio=audio, parameters=parameters)
            except DailyQuotaUsed as quota:
                run.keys_spent.append(key_name)
                key_position += 1
                if verbose >= _PROGRESS_PRINT_LEVEL:
                    print(f'  {key_name} has used its daily quota ({quota})')
                continue
            except KeyRejected as rejection:
                run.keys_rejected[key_name] = str(rejection)
                key_position += 1
                if verbose >= _PROGRESS_PRINT_LEVEL:
                    print(f'  {key_name} was rejected ({rejection})')
                continue
            except ClipFailed as failure:
                run.failed[request.card.name] = str(failure)
                consecutive_failures += 1
                if verbose >= _PROGRESS_PRINT_LEVEL:
                    print(f'  {request.card.name}: failed, left for the next run ({failure})')
                break

            _save_clip(
                request=request,
                audio=audio,
                seconds=seconds,
                manifest=manifest,
                manifest_path=manifest_path,
                clip_folder=clip_folder,
                parameters=parameters,
            )
            run.recorded.append(request.card.name)
            consecutive_failures = 0
            if verbose >= _PROGRESS_PRINT_LEVEL:
                count = f'{len(run.recorded)}/{run.to_do_at_start}'
                print(f'  {count} {request.card.name} ({seconds:.1f} s, {key_name})')
            break

        if key_position >= len(key_names):
            run.stopped_because = 'every key has used its daily quota or was rejected'
            return
        if consecutive_failures >= parameters['max_consecutive_failures']:
            # Either the service is down, or every request is wrong the same way (a config
            # error): the reasons in the summary tell which.
            run.stopped_because = f'{consecutive_failures} clips failed in a row, see why below'
            return

    run.stopped_because = 'every card still to do was asked for'


def check_audio(audio: Audio, parameters: dict[str, Any]) -> float:
    """The clip's length in seconds, if the robot can play it and it sounds like just the name."""
    if audio.sample_rate != parameters['sample_rate']:
        raise ClipFailed(
            f'the audio came back at {audio.sample_rate} Hz, but the robot plays '
            f'{parameters["sample_rate"]} Hz'
        )

    seconds = len(audio.pcm) // (_CHANNELS * _SAMPLE_WIDTH_BYTES) / audio.sample_rate
    if not parameters['minimum_clip_seconds'] <= seconds <= parameters['maximum_clip_seconds']:
        raise ClipFailed(
            f'the clip is {seconds:.1f} s long, outside {parameters["minimum_clip_seconds"]} to '
            f'{parameters["maximum_clip_seconds"]} s'
        )

    return seconds


def _save_clip(
    request: ClipRequest,
    audio: Audio,
    seconds: float,
    manifest: dict[str, dict[str, Any]],
    manifest_path: Path,
    clip_folder: Path,
    parameters: dict[str, Any],
) -> None:
    """Write the clip, then the manifest that says it is done, each in one step."""
    path = clip_path(clip_folder, request.card)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = _CHANNELS * _SAMPLE_WIDTH_BYTES
    pcm = audio.pcm[: len(audio.pcm) - len(audio.pcm) % frame_bytes]

    # Written aside and moved into place, so a run killed mid-write never leaves a truncated
    # file under the name the robot looks for.
    partial_path = path.with_name(path.name + '.part')
    with wave.open(str(partial_path), 'wb') as clip:
        clip.setnchannels(_CHANNELS)
        clip.setsampwidth(_SAMPLE_WIDTH_BYTES)
        clip.setframerate(audio.sample_rate)
        clip.writeframes(pcm)
    os.replace(partial_path, path)

    manifest[request.card.oracle_id] = {
        'name': request.card.name,
        'text': request.text,
        'model_name': parameters['model_name'],
        'voice_name': parameters['voice_name'],
        'file': path.name,
        'seconds': round(seconds, 2),
        'recorded_at': datetime.now(UTC).isoformat(timespec='seconds'),
    }
    write_manifest(path=manifest_path, manifest=manifest, sample_rate=parameters['sample_rate'])


def write_manifest(path: Path, manifest: Mapping[str, dict[str, Any]], sample_rate: int) -> None:
    payload = {
        'version': _MANIFEST_VERSION,
        'sample_rate': sample_rate,
        'clip_count': len(manifest),
        'clips': dict(manifest),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(path.name + '.part')
    partial_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8', newline='\n')
    os.replace(partial_path, path)


def _print_summary(run: RecordingRun, clip_folder: Path) -> None:
    print(
        f'\nCard clips: {run.done_at_end} of {run.card_count} done, {len(run.recorded)} recorded '
        f'this run, in "{clip_folder}".'
    )
    if run.stale_at_start:
        print(
            f'{run.stale_at_start} clip(s) were stale at the start (recorded with another text or '
            f'voice): they stay playable until their new recording replaces them.'
        )
    print(f'Stopped because {run.stopped_because}.')
    if run.keys_spent:
        print(f'Daily quota used: {", ".join(run.keys_spent)}. Run again after the reset, around 09:00.')
    for key_name, reason in run.keys_rejected.items():
        print(f'Key {key_name} was rejected, fix or remove it: {reason}')
    if run.failed:
        print(f'{len(run.failed)} clip(s) failed and stay to do:')
        for name, reason in list(run.failed.items())[:_NAMES_LISTED]:
            print(f'  {name}: {reason}')
        if len(run.failed) > _NAMES_LISTED:
            print(f'  ... and {len(run.failed) - _NAMES_LISTED} more')


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
