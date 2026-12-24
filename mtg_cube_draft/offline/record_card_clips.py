"""
Record the clip that says each cube card's name as a pick, a day's free Gemini quota at a time.

Run it from the IDE with no arguments, once a day. Everything comes from
``configs/record_card_clips.toml``.

Why clips recorded ahead, and why a few at a time: DESIGN.md sections 7 and 13. Gemini TTS
allows about 20 requests a day per model on the free tier and a draft is 45 picks, so the robot
cannot say its picks live. It plays the clip recorded here for the card it picked instead, and
says nothing when that card has none yet (PLAN 2.4).

**A few fixed notices too**, recorded before the cards, since every draft can need them: the
config's ``[notices]``, one clip each, named by what it is for, into a folder of their own and a
section of the manifest of their own. ``cannot_read`` is said instead of a pick while a card
could not be read (PLAN 2.6), ``check_pack`` and ``already_picked`` for the draft state's doubts
and a pack already picked from (PLAN 3.3). The same rules hold: done when on disk with the current text and
voice, recorded again when either changes.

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

**An overloaded model stops the run, judged over requests.** A 503 "high demand" or a dropped
connection fails only its clip, but every attempt at it was a request out of the day's quota.
So the run counts its last requests, retries included and across keys (an overloaded model is
overloaded for every key), and stops once too many of them were overloads, keeping the rest of
the quota for a later run. Counting failed clips in a row instead, as the first version did,
spends three requests per clip before it counts one, and never fires on a steady 70% failure
rate, since any clip that gets through resets it. Every failed request also goes to a log
file, since the console that showed it is gone by the time anyone asks what it was.

Development PC only: the robot plays these clips, it never makes them.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import json
import os
import re
import time
import wave
from collections import deque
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
# The statuses that mean the model lacks capacity right now (503 "high demand" above all), and
# so count against the run's overload window. A 429 is a quota, never an overload.
_OVERLOAD_STATUS_CODES = frozenset({500, 502, 503, 504})
# Characters of an error's message kept for a log line, which only needs to say what it was.
_REASON_LENGTH = 160
# The log file's lines are longer: they are read after the fact, to find out what happened.
_LOG_REASON_LENGTH = 300
# Error texts should carry no key, but the log is a file that outlives the run, so anything
# shaped like one is masked before it is written.
_KEY_SHAPED = re.compile(r'AIza[0-9A-Za-z_\-]{10,}|AQ\.[0-9A-Za-z_\-.]{10,}|key=[^&\s]+')

_MANIFEST_VERSION = 1
# The manifest's sections: the cards' clips by oracle id, and the notices by name. Kept apart in
# the file; in memory one dict holds both, the notices marked, as oracle ids and notice names
# never collide (a UUID against a word).
_CARDS_SECTION = 'clips'
_NOTICES_SECTION = 'notices'
_KIND = 'kind'
_NOTICE = 'notice'


class DailyQuotaUsed(Exception):
    """The key has used its quota for the day: the next key takes over."""


class KeyRejected(Exception):
    """Google does not accept the key at all: the next key takes over, and the summary says so."""


class ClipFailed(Exception):
    """This card's clip failed in a way that says nothing against the key. The card stays to do."""


class ClipOverloaded(ClipFailed):
    """The model stayed overloaded through this clip's attempts. The overload window judges the run."""


class SustainedOverload(Exception):
    """Too many of the run's recent requests failed on an overload: the run stops, a later one resumes."""


@dataclass(frozen=True)
class Audio:
    """Raw 16 bit little-endian PCM, as Gemini sends it, with the rate it was sent at."""

    pcm: bytes
    sample_rate: int


@dataclass(frozen=True)
class ClipRequest:
    """One clip to record: a card's pick, or one of the fixed notices."""

    # the manifest's key and the file's stem: a card's oracle id, or a notice's name
    key: str
    # for people: the card's name, or the notice's
    name: str
    text: str
    path: Path
    notice: bool = False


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
    # Every request sent, retries included, and how many of those failed for any reason.
    requests: int = 0
    failed_requests: int = 0
    # Where the failed requests were written, if any were.
    error_log: Path | None = None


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

    to_do = [request for request in requests if not is_current(manifest, request, parameters)]
    run = RecordingRun(
        card_count=len(requests),
        to_do_at_start=len(to_do),
        stale_at_start=sum(1 for request in to_do if request.key in manifest),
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
            print(f'{len(to_do)} of {len(requests)} clips to record. Keys in order: {", ".join(keys)}')

        window = RequestWindow(
            size=parameters['overload_window'],
            max_failures=parameters['overload_max_failures'],
            log_path=_resolve(parameters['api_error_log']) if parameters['api_error_log'] else None,
            verbose=verbose,
        )
        _record_clips(
            to_do=to_do,
            keys=keys,
            speaker=speaker or GeminiSpeaker(parameters),
            manifest=manifest,
            manifest_path=manifest_path,
            parameters=parameters,
            pacer=_Pacer(interval=parameters['seconds_between_requests'], sleep=sleep, clock=clock),
            window=window,
            run=run,
        )
        run.requests = window.requests
        run.failed_requests = window.failed_requests
        # Only a run that had something to log says how it ended there.
        if window.logged:
            window.note(
                f'run ended: {len(run.recorded)} clip(s) recorded, {window.failed_requests} of '
                f'{window.requests} request(s) failed, stopped because {run.stopped_because}'
            )
            run.error_log = window.log_path

    run.done_at_end = sum(1 for request in requests if is_current(manifest, request, parameters))
    if verbose >= _SUMMARY_PRINT_LEVEL:
        _print_summary(run=run, clip_folder=clip_folder)

    return run


# --- what to record, and in which order ----------------------------------------------------


def clip_requests(parameters: dict[str, Any]) -> list[ClipRequest]:
    """The notices, then every cube card with the sentence to say for it, in recording order."""
    return notice_requests(parameters) + card_requests(parameters)


def notice_requests(parameters: dict[str, Any]) -> list[ClipRequest]:
    """The config's fixed notices, in its order."""
    folder = _resolve(parameters['notice_folder'])
    requests = []
    for name, text in parameters.get('notices', {}).items():
        # the robot asks for a notice by this name, as a file name
        if not re.fullmatch(r'[a-z0-9_]+', name):
            raise ValueError(f'A notice\'s name is its file\'s: lower case, digits and _, got "{name}".')
        if not str(text).strip():
            raise ValueError(f'The notice "{name}" says nothing.')
        requests.append(
            ClipRequest(key=name, name=f'notice {name}', text=text, path=folder / f'{name}.wav', notice=True)
        )

    return requests


def card_requests(parameters: dict[str, Any]) -> list[ClipRequest]:
    """Every cube card with the sentence to say for it, in recording order."""
    template = parameters['message_template']
    if _NAME_FIELD not in template:
        raise ValueError(f'message_template must contain {_NAME_FIELD}, got "{template}".')
    overrides = parameters.get('spoken_names', {})

    cards = ordered_cards(cards=_read_cube_cards(parameters), parameters=parameters)
    folder = _resolve(parameters['clip_folder'])

    return [
        ClipRequest(
            key=card.oracle_id,
            name=card.name,
            text=message_text(card.name, template, overrides),
            path=clip_path(folder, card),
        )
        for card in cards
    ]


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
    details = cube_list.export_details(export_path.read_text(encoding='utf-8'))
    elos = {oracle_id: cube_list.draft_elo(card) for oracle_id, card in details.items()}

    return {oracle_id: elo for oracle_id, elo in elos.items() if elo is not None}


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
    """Oracle id or notice name -> the manifest's entry for its clip. Empty before the first run."""
    if not path.is_file():
        return {}

    payload = json.loads(path.read_text(encoding='utf-8'))
    manifest = dict(payload.get(_CARDS_SECTION, {}))
    for name, entry in payload.get(_NOTICES_SECTION, {}).items():
        manifest[name] = {**entry, _KIND: _NOTICE}

    return manifest


def is_current(
    manifest: Mapping[str, dict[str, Any]],
    request: ClipRequest,
    parameters: dict[str, Any],
) -> bool:
    """True when this clip is on disk and says the current text in the current voice."""
    entry = manifest.get(request.key)
    if entry is None:
        return False

    return (
        entry.get('text') == request.text
        and entry.get('model_name') == parameters['model_name']
        and entry.get('voice_name') == parameters['voice_name']
        and request.path.is_file()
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

    A blocked prompt has no candidates at all, only a block reason, and the block is on the words:
    "I pick Voice of Victory." was blocked as PROHIBITED_CONTENT in every run, while the same
    sentence with the name in quotes was not. So the reason is named, with the way round it.
    """
    feedback = response.prompt_feedback
    if feedback is not None and feedback.block_reason is not None:
        raise ClipFailed(
            f'the prompt was blocked ({feedback.block_reason}): the same words will be blocked again, '
            f'so give the card another wording in [spoken_names]'
        )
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


class RequestWindow:
    """
    The run's last ``size`` requests: stops the run once ``max_failures`` of them failed on an overload.

    Every request is reported, retries included. Only overloads count (is_overload): a quota
    429, a rejected key or an answer with no audio is logged but stays out of the window, since
    none of them says the model lacks capacity. The window trips as soon as ``max_failures`` of
    the last ``size`` failed, without waiting to be full, and a success does not reset it, so a
    steady high failure rate stops the run too, not only an unbroken run of failures.

    Every failed request, and every line added with note, is appended to ``log_path`` (if set)
    with its local time, under a line that says when the run started. A run with nothing to
    log writes nothing, so the file holds only runs worth looking at.
    """

    def __init__(self, size: int, max_failures: int, log_path: Path | None = None, verbose: int = 0) -> None:
        if size < 1 or not 1 <= max_failures <= size:
            raise ValueError(
                f'overload_max_failures must be between 1 and overload_window, got {max_failures} of {size}.'
            )
        self.size = size
        self.max_failures = max_failures
        self.log_path = log_path
        self.requests = 0
        self.failed_requests = 0
        # True for a request that failed on an overload, False for one that got an answer.
        self._recent: deque[bool] = deque(maxlen=size)
        self._verbose = verbose
        self._started = datetime.now()
        self._logged = False
        self._log_broken = False

    @property
    def recent_failures(self) -> int:
        return sum(self._recent)

    @property
    def logged(self) -> bool:
        """True once this run has written to the log."""
        return self._logged

    def describe(self) -> str:
        """The window's state, such as "4 of the last 10 requests overloaded (stops at 6 of 10)"."""
        return (
            f'{self.recent_failures} of the last {len(self._recent)} requests overloaded '
            f'(stops at {self.max_failures} of {self.size})'
        )

    def succeeded(self) -> None:
        self.requests += 1
        self._recent.append(False)

    def failed(self, error: Exception, key_name: str) -> None:
        """Record a request that raised ``error``; raise SustainedOverload once the window trips."""
        self.requests += 1
        self.failed_requests += 1
        counted = is_overload(error)
        if counted:
            self._recent.append(True)
            verdict = self.describe()
        elif is_daily_quota(error):
            verdict = 'daily quota, not counted'
        else:
            verdict = 'not an overload, not counted'
        self.note(f'{key_name}  {_reason(error, length=_LOG_REASON_LENGTH)}  [{verdict}]')

        if counted and self.recent_failures >= self.max_failures:
            reason = f'{self.recent_failures} of the last {len(self._recent)} requests failed on an overload'
            self.note(f'STOP: {reason}')
            raise SustainedOverload(reason) from error

    def note(self, text: str) -> None:
        """Append a line to the log: a failed request, a failed clip, the run's end."""
        if self.log_path is None or self._log_broken:
            return

        lines = [] if self._logged else [f'--- run started {self._started:%Y-%m-%d %H:%M:%S}']
        lines.append(f'{datetime.now():%Y-%m-%d %H:%M:%S}  {_KEY_SHAPED.sub("<key>", text)}')
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open('a', encoding='utf-8', newline='\n') as log:
                log.write(''.join(f'{line}\n' for line in lines))
        except OSError as error:
            # A log must never stop a run that is spending the day's quota.
            self._log_broken = True
            if self._verbose >= _SUMMARY_PRINT_LEVEL:
                print(f'Could not write the API error log "{self.log_path}", carrying on without it: {error}')
            return
        self._logged = True


def speak_with_retries(
    speaker: Speaker,
    api_key: str,
    key_name: str,
    text: str,
    parameters: dict[str, Any],
    pacer: _Pacer,
    window: RequestWindow,
) -> Audio:
    """
    One clip's audio, retrying what clears by itself.

    Every attempt is reported to ``window``, which raises SustainedOverload, with no further
    attempt, once too many of the run's recent requests were overloads. Otherwise raises
    DailyQuotaUsed or KeyRejected when the key cannot go on, ClipOverloaded when the model
    stayed overloaded through every attempt, and ClipFailed when this clip failed for any other
    API reason. Anything else is a bug and is left to propagate.
    """
    attempts = max(1, parameters['max_attempts'])
    for attempt in range(1, attempts + 1):
        pacer.wait_for_turn()
        try:
            audio = speaker(api_key, text)
        except ClipFailed as failure:
            # Answered, but with no audio in it: a request spent all the same.
            window.failed(failure, key_name=key_name)
            raise
        except errors.APIError as error:
            window.failed(error, key_name=key_name)
            if is_daily_quota(error):
                raise DailyQuotaUsed(_reason(error)) from error
            if _is_key_rejected(error):
                raise KeyRejected(_reason(error)) from error
            if error.code not in _TRANSIENT_STATUS_CODES or attempt == attempts:
                raise _clip_failure(error) from error
            # Kept under another name: Python unbinds an except clause's name when it ends.
            retried = error
        except Exception as error:
            if not _is_transport_error(error):
                raise
            window.failed(error, key_name=key_name)
            if attempt == attempts:
                raise _clip_failure(error) from error
            retried = error
        else:
            window.succeeded()
            return audio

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


def is_overload(error: Exception) -> bool:
    """
    True when the model lacked the capacity to answer: a 5xx, 503 "high demand" above all, or a
    dropped connection, which is how an overloaded endpoint often answers instead.
    """
    code = getattr(error, 'code', None)
    if isinstance(code, int):
        return code in _OVERLOAD_STATUS_CODES

    return _is_transport_error(error)


def _clip_failure(error: Exception) -> ClipFailed:
    """The clip's failure for the error its last attempt ended on."""
    failure_class = ClipOverloaded if is_overload(error) else ClipFailed

    return failure_class(_reason(error))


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


def _reason(error: Exception, length: int = _REASON_LENGTH) -> str:
    """The error's head for a log line, "429 RESOURCE_EXHAUSTED: ...", not the whole JSON body."""
    if isinstance(error, errors.APIError):
        head = f'{error.code} {error.status}'
        message = error.message or ''
    else:
        head = type(error).__name__
        message = str(error)
    # On one line, since a log line is one line.
    message = ' '.join(message.split())
    if len(message) > length:
        message = message[:length] + '...'

    return f'{head}: {message}' if message else head


# --- the run -------------------------------------------------------------------------------


def _record_clips(
    to_do: list[ClipRequest],
    keys: dict[str, str],
    speaker: Speaker,
    manifest: dict[str, dict[str, Any]],
    manifest_path: Path,
    parameters: dict[str, Any],
    pacer: _Pacer,
    window: RequestWindow,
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
                    key_name=key_name,
                    text=request.text,
                    parameters=parameters,
                    pacer=pacer,
                    window=window,
                )
                seconds = check_audio(audio=audio, parameters=parameters)
            except SustainedOverload as overload:
                # Not the next key: an overloaded model is overloaded for every key.
                run.stopped_because = (
                    f'{overload}: Gemini is overloaded, run again later, the quota not spent is kept'
                )
                return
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
                run.failed[request.name] = str(failure)
                # Overloads are the window's to judge, by request. What counts here is the
                # rest, a refusal or a bad request: one that fails every clip is a config error.
                if not isinstance(failure, ClipOverloaded):
                    consecutive_failures += 1
                window.note(f'{request.name}: failed, left for the next run ({failure})')
                if verbose >= _PROGRESS_PRINT_LEVEL:
                    print(f'  {request.name}: failed, left for the next run ({failure})')
                break

            _save_clip(
                request=request,
                audio=audio,
                seconds=seconds,
                manifest=manifest,
                manifest_path=manifest_path,
                parameters=parameters,
            )
            run.recorded.append(request.name)
            consecutive_failures = 0
            if verbose >= _PROGRESS_PRINT_LEVEL:
                count = f'{len(run.recorded)}/{run.to_do_at_start}'
                print(f'  {count} {request.name} ({seconds:.1f} s, {key_name})')
            break

        if key_position >= len(key_names):
            run.stopped_because = 'every key has used its daily quota or was rejected'
            return
        if consecutive_failures >= parameters['max_consecutive_failures']:
            # Every request is likely wrong the same way (a config error): the reasons in the
            # summary tell.
            run.stopped_because = (
                f'{consecutive_failures} clips in a row failed for a reason other than an overload, '
                f'see why below'
            )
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
    parameters: dict[str, Any],
) -> None:
    """Write the clip, then the manifest that says it is done, each in one step."""
    path = request.path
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

    manifest[request.key] = {
        'name': request.name,
        'text': request.text,
        'model_name': parameters['model_name'],
        'voice_name': parameters['voice_name'],
        'file': path.name,
        'seconds': round(seconds, 2),
        'recorded_at': datetime.now(UTC).isoformat(timespec='seconds'),
    }
    if request.notice:
        manifest[request.key][_KIND] = _NOTICE
    write_manifest(path=manifest_path, manifest=manifest, sample_rate=parameters['sample_rate'])


def write_manifest(path: Path, manifest: Mapping[str, dict[str, Any]], sample_rate: int) -> None:
    cards = {key: entry for key, entry in manifest.items() if entry.get(_KIND) != _NOTICE}
    notices = {
        key: {field: value for field, value in entry.items() if field != _KIND}
        for key, entry in manifest.items()
        if entry.get(_KIND) == _NOTICE
    }
    payload = {
        'version': _MANIFEST_VERSION,
        'sample_rate': sample_rate,
        'clip_count': len(cards),
        _CARDS_SECTION: cards,
        _NOTICES_SECTION: notices,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(path.name + '.part')
    partial_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8', newline='\n')
    os.replace(partial_path, path)


def _print_summary(run: RecordingRun, clip_folder: Path) -> None:
    print(
        f'\nClips (notices and cards): {run.done_at_end} of {run.card_count} done, '
        f'{len(run.recorded)} recorded this run, the cards in "{clip_folder}".'
    )
    if run.stale_at_start:
        print(
            f'{run.stale_at_start} clip(s) were stale at the start (recorded with another text or '
            f'voice): they stay playable until their new recording replaces them.'
        )
    print(f'Stopped because {run.stopped_because}.')
    if run.requests:
        print(f'{run.requests} request(s) sent, retries included; {run.failed_requests} failed.')
    if run.error_log is not None:
        print(f'What failed, request by request: "{run.error_log}".')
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
