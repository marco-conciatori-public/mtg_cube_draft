"""
Rate limited, retrying HTTP GET, shared by the CubeCobra and Scryfall fetches.

Both fetches want the same three things and neither is interesting enough to write twice:

- **A custom ``User-Agent``.** Scryfall answers the default ``python-requests`` one with a
  400 (``subcode: generic_user_agent``), so this is not politeness, it is the difference
  between working and not.
- **A minimum gap between requests.** Scryfall asks for 50 to 100 ms. The gap is measured
  from the end of the previous request, so a slow response is already part of the wait and a
  fetch is never slower than it needs to be.
- **Retries that distinguish "try again" from "this will never work".** A 429 or a 5xx is
  worth retrying, a 404 means the card does not exist, and a 400 means the request itself is
  wrong. Retrying either of the last two just turns a clear failure into a slow one.

The session and the clock are injected, so the tests exercise all of this without a network.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import requests

# Status codes worth trying again. Everything else is either success or a request that will
# fail identically no matter how often it is repeated.
_TOO_MANY_REQUESTS = 429
_RETRY_STATUS_CODES = frozenset({_TOO_MANY_REQUESTS, 500, 502, 503, 504})

_NOT_FOUND = 404

# Cap on a server-supplied Retry-After, so that a header asking for an hour cannot wedge a
# run that a person is sitting and watching.
_MAX_RETRY_AFTER_SECONDS = 60.0

# How much of an error response body to quote back. Enough for Scryfall's 'details' field,
# which usually says exactly what is wrong.
_ERROR_BODY_CHARACTERS = 400


class Session(Protocol):
    """The slice of ``requests.Session`` used here, so a test can pass a fake instead."""

    def get(self, url: str, **kwargs: Any) -> Any: ...


class HttpError(RuntimeError):
    """A request that failed in a way retrying would not fix, or ran out of retries."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NotFoundError(HttpError):
    """A 404. Its own type because a missing card is a result, not a crash."""


@dataclass(frozen=True)
class RequestPolicy:
    """How to behave towards a server. Every field comes from a config file."""

    user_agent: str
    timeout_seconds: float = 30.0
    # Scryfall documents 50 to 100 ms between requests. Measured, 100 ms sustained over
    # hundreds of requests does get 429ed, so the useful default is slower than the documented
    # floor and the limiter below adapts from there.
    delay_seconds: float = 0.2
    max_retries: int = 5
    retry_backoff_seconds: float = 2.0
    # Ceiling for the adaptive slowdown. Reached only by a server that keeps saying no.
    maximum_delay_seconds: float = 2.0


class Downloader:
    """
    Issues the GETs, one at a time, no faster than the policy allows.

    One instance per host is the intended use, since the rate limit it enforces is per
    server: sharing an instance between the Scryfall API and the image CDN would make each
    wait for the other for no reason.
    """

    def __init__(
        self,
        policy: RequestPolicy,
        session: Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request_finished_at: float | None = None
        # Starts at the configured delay and only ever grows, see _slow_down.
        self._delay_seconds = policy.delay_seconds

    @property
    def delay_seconds(self) -> float:
        """The gap currently being left between requests, after any adaptive slowdown."""
        return self._delay_seconds

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        """GET a JSON document. Raises :class:`HttpError` when the body is not JSON."""
        response = self.get(url=url, params=params, accept='application/json')
        try:
            return response.json()
        except ValueError as error:
            raise HttpError(f'Expected JSON from "{url}", got {response.text[:100]!r}.') from error

    def get_bytes(self, url: str, params: dict[str, Any] | None = None, accept: str = '*/*') -> bytes:
        """GET a binary body, such as a card image."""
        return self.get(url=url, params=params, accept=accept).content

    def get_text(self, url: str, params: dict[str, Any] | None = None, accept: str = '*/*') -> str:
        """GET a text body, such as a CSV export."""
        return self.get(url=url, params=params, accept=accept).text

    def get(self, url: str, params: dict[str, Any] | None = None, accept: str = '*/*') -> Any:
        """GET a URL, waiting out the rate limit and retrying what is worth retrying."""
        headers = {'User-Agent': self._policy.user_agent, 'Accept': accept}

        last_failure = ''
        for attempt in range(self._policy.max_retries + 1):
            self._wait_for_the_rate_limit()
            try:
                response = self._session.get(
                    url=url,
                    params=params,
                    headers=headers,
                    timeout=self._policy.timeout_seconds,
                )
            except requests.RequestException as error:
                # A refused connection or a timeout: no response to inspect, but worth a retry
                # since both are routinely transient.
                last_failure = f'{type(error).__name__}: {error}'
                self._wait_before_retrying(attempt=attempt, retry_after=None)
                continue
            finally:
                self._mark_request_finished()

            status_code = int(response.status_code)
            if 200 <= status_code < 300:
                return response

            if status_code == _NOT_FOUND:
                raise NotFoundError(f'404 for "{url}".', status_code=status_code)

            if status_code not in _RETRY_STATUS_CODES:
                raise HttpError(
                    f'{status_code} for "{url}": {_body_snippet(response)}',
                    status_code=status_code,
                )

            if status_code == _TOO_MANY_REQUESTS:
                self._slow_down()

            last_failure = f'{status_code}: {_body_snippet(response)}'
            self._wait_before_retrying(attempt=attempt, retry_after=_retry_after_seconds(response))

        raise HttpError(f'Gave up on "{url}" after {self._policy.max_retries + 1} attempts. {last_failure}')

    def _wait_for_the_rate_limit(self) -> None:
        if self._last_request_finished_at is None:
            return

        # The gap is computed here rather than scheduled when the last request finished, so
        # that a slowdown applies to the very next request instead of one after it.
        remaining = (self._last_request_finished_at + self._delay_seconds) - self._monotonic()
        if remaining > 0:
            self._sleep(remaining)

    def _mark_request_finished(self) -> None:
        # Measured from the end of the request rather than the start, so the gap is a real
        # gap and a slow server is not also charged the delay.
        self._last_request_finished_at = self._monotonic()

    def _slow_down(self) -> None:
        """
        Back off permanently after being rate limited, not just for the retry.

        A batch fetch is hundreds of requests, so a delay that earns a 429 once will earn it
        again and again. Backing off for the retry alone turns that into a run that crawls and
        eventually gives up; halving the rate for the rest of the run costs a minute and
        finishes. It only ever grows, since the server has already shown what it thinks of the
        faster rate.
        """
        self._delay_seconds = min(self._delay_seconds * 2, self._policy.maximum_delay_seconds)

    def _wait_before_retrying(self, attempt: int, retry_after: float | None) -> None:
        if attempt >= self._policy.max_retries:
            return

        # Exponential, because whatever is wrong is unlikely to clear in the same interval
        # twice. A server that said how long to wait is believed, within reason.
        backoff = self._policy.retry_backoff_seconds * (2**attempt)
        self._sleep(max(backoff, retry_after) if retry_after is not None else backoff)


def _retry_after_seconds(response: Any) -> float | None:
    header = getattr(response, 'headers', {}).get('Retry-After')
    if header is None:
        return None

    try:
        # Retry-After may also be an HTTP date. That form is rare and not worth parsing: the
        # exponential backoff below is a reasonable answer either way.
        return min(float(header), _MAX_RETRY_AFTER_SECONDS)
    except (TypeError, ValueError):
        return None


def _body_snippet(response: Any) -> str:
    try:
        return str(response.text)[:_ERROR_BODY_CHARACTERS]
    except Exception:
        return '<unreadable body>'
