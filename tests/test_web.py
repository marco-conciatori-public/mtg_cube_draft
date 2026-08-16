import pytest
import requests

from mtg_cube_draft.offline import web

POLICY = web.RequestPolicy(
    user_agent='mtg-cube-draft/test',
    timeout_seconds=5.0,
    delay_seconds=0.1,
    max_retries=2,
    retry_backoff_seconds=1.0,
)


class Clock:
    """A monotonic clock that only advances when something sleeps on it."""

    def __init__(self):
        self.now = 0.0
        self.slept = []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def downloader_for(session, clock, policy=POLICY):
    return web.Downloader(policy=policy, session=session, sleep=clock.sleep, monotonic=clock.monotonic)


def test_the_custom_user_agent_is_sent_because_scryfall_rejects_the_default_one(
    session_factory,
    response_factory,
    clock,
):
    session = session_factory(lambda url, params: response_factory(json_body={'ok': True}))

    downloader_for(session, clock).get_json(url='https://example.test/card')

    assert session.requests[0]['headers']['User-Agent'] == 'mtg-cube-draft/test'
    assert session.requests[0]['headers']['Accept'] == 'application/json'
    assert session.requests[0]['timeout'] == 5.0


def test_requests_are_spaced_by_the_configured_delay(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(json_body={}))
    downloader = downloader_for(session, clock)

    for _ in range(3):
        downloader.get_json(url='https://example.test/card')

    # The first request goes out immediately; each one after it waits out the delay.
    assert clock.slept == [pytest.approx(0.1), pytest.approx(0.1)]


def test_the_first_request_does_not_wait(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(json_body={}))

    downloader_for(session, clock).get_json(url='https://example.test/card')

    assert clock.slept == []


def test_a_rate_limited_reply_is_retried_and_then_succeeds(session_factory, response_factory, clock):
    replies = [response_factory(status_code=429), response_factory(json_body={'ok': True})]
    session = session_factory(lambda url, params: replies.pop(0))

    payload = downloader_for(session, clock).get_json(url='https://example.test/card')

    assert payload == {'ok': True}
    assert len(session.requests) == 2


def test_a_server_error_is_retried_until_the_attempts_run_out(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(status_code=503, text='busy'))

    with pytest.raises(web.HttpError, match='Gave up'):
        downloader_for(session, clock).get_json(url='https://example.test/card')

    # One initial attempt plus max_retries.
    assert len(session.requests) == 3


def test_the_backoff_grows_between_attempts(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(status_code=503))

    with pytest.raises(web.HttpError):
        downloader_for(session, clock).get_json(url='https://example.test/card')

    # Backoffs of 1 and 2, with the rate limit delay in between.
    assert [seconds for seconds in clock.slept if seconds >= 1.0] == [1.0, 2.0]


def test_a_retry_after_header_is_honoured_when_it_asks_for_longer(
    session_factory,
    response_factory,
    clock,
):
    replies = [
        response_factory(status_code=429, headers={'Retry-After': '5'}),
        response_factory(json_body={}),
    ]
    session = session_factory(lambda url, params: replies.pop(0))

    downloader_for(session, clock).get_json(url='https://example.test/card')

    assert 5.0 in clock.slept


def test_an_absurd_retry_after_is_capped_so_a_run_cannot_be_wedged(
    session_factory,
    response_factory,
    clock,
):
    replies = [
        response_factory(status_code=429, headers={'Retry-After': '86400'}),
        response_factory(json_body={}),
    ]
    session = session_factory(lambda url, params: replies.pop(0))

    downloader_for(session, clock).get_json(url='https://example.test/card')

    assert max(clock.slept) == 60.0


def test_being_rate_limited_slows_every_later_request_not_just_the_retry(
    session_factory,
    response_factory,
    clock,
):
    """
    A batch fetch is hundreds of requests, so a rate that earns a 429 once will earn it again.

    Backing off only for the retry turns that into a run that crawls and then gives up.
    """
    replies = [response_factory(status_code=429), response_factory(json_body={})]
    session = session_factory(lambda url, params: replies.pop(0))
    downloader = downloader_for(session, clock)

    downloader.get_json(url='https://example.test/card')

    assert downloader.delay_seconds == pytest.approx(0.2)


def test_the_slowdown_stops_at_the_configured_ceiling(session_factory, response_factory, clock):
    policy = web.RequestPolicy(
        user_agent='mtg-cube-draft/test',
        delay_seconds=0.1,
        max_retries=6,
        retry_backoff_seconds=0.0,
        maximum_delay_seconds=0.4,
    )
    session = session_factory(lambda url, params: response_factory(status_code=429))

    downloader = downloader_for(session, clock, policy=policy)
    with pytest.raises(web.HttpError):
        downloader.get_json(url='https://example.test/card')

    assert downloader.delay_seconds == pytest.approx(0.4)


def test_a_missing_card_is_its_own_error_and_is_not_retried(session_factory, response_factory, clock):
    """A 404 is a result the caller handles, not a failure worth repeating."""
    session = session_factory(lambda url, params: response_factory(status_code=404))

    with pytest.raises(web.NotFoundError):
        downloader_for(session, clock).get_json(url='https://example.test/card')

    assert len(session.requests) == 1


def test_a_bad_request_fails_immediately_with_the_servers_explanation(
    session_factory,
    response_factory,
    clock,
):
    """Scryfall's generic_user_agent 400 is the case this exists for."""
    session = session_factory(
        lambda url, params: response_factory(status_code=400, text='{"details": "Your User-Agent"}')
    )

    with pytest.raises(web.HttpError, match='User-Agent') as raised:
        downloader_for(session, clock).get_json(url='https://example.test/card')

    assert raised.value.status_code == 400
    assert len(session.requests) == 1


def test_a_connection_failure_is_retried(session_factory, response_factory, clock):
    attempts = []

    def handler(url, params):
        attempts.append(url)
        if len(attempts) < 2:
            raise requests.ConnectionError('refused')

        return response_factory(json_body={'ok': True})

    session = session_factory(handler)

    assert downloader_for(session, clock).get_json(url='https://example.test/card') == {'ok': True}
    assert len(attempts) == 2


def test_a_body_that_is_not_json_is_reported_as_such(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(text='<html>nope</html>'))

    with pytest.raises(web.HttpError, match='Expected JSON'):
        downloader_for(session, clock).get_json(url='https://example.test/card')


def test_bytes_and_text_bodies_come_back_whole(session_factory, response_factory, clock):
    session = session_factory(lambda url, params: response_factory(content=b'\x89PNG', text='name,Set'))
    downloader = downloader_for(session, clock)

    assert downloader.get_bytes(url='https://example.test/image.png') == b'\x89PNG'
    assert downloader.get_text(url='https://example.test/list.csv') == 'name,Set'
