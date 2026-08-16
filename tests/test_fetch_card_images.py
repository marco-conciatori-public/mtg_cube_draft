import json

import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import fetch_card_images

IMAGE_BODY = b'\xff\xd8\xff not really a jpeg'


@pytest.fixture
def shipped_parameters():
    return config.import_args(toml_path=paths.config_folder() / 'fetch_card_images.toml')


@pytest.fixture
def cards_file(tmp_path):
    """A two-card cube_cards.json, as ingest_cube_list.py writes it."""
    payload = {
        'source': {'path': 'data/cube/modovintage.json', 'digest': 'sha256:abc123'},
        'card_count': 2,
        'cards': [
            {'name': 'Giver of Runes', 'oracle_id': 'oracle-giver'},
            {'name': 'Life // Death', 'oracle_id': 'oracle-life-death'},
        ],
    }
    path = tmp_path / 'cube_cards.json'
    path.write_text(json.dumps(payload), encoding='utf-8')

    return path


@pytest.fixture
def parameters(shipped_parameters, cards_file, tmp_path):
    return {
        **shipped_parameters,
        'verbose': 0,
        'cards_input': str(cards_file),
        'image_folder': str(tmp_path / 'card_images'),
        'catalogue_output': str(tmp_path / 'card_images.json'),
        # The rate limit is real, and there is no server here to be polite to. Its behaviour is
        # tested directly in test_web.py rather than paid for in every test that fetches.
        'api_request_delay_seconds': 0.0,
        'image_request_delay_seconds': 0.0,
    }


@pytest.fixture
def api_session(session_factory, search_response, single_faced_printing, split_card_printing):
    """Answers an oracle id search with that card's printings."""
    printings = {
        'oracle-giver': single_faced_printing,
        'oracle-life-death': split_card_printing,
    }

    def handler(url, params):
        oracle_id = params['q'].split(':', 1)[1]

        return search_response([printings[oracle_id]])

    return session_factory(handler)


@pytest.fixture
def image_session(session_factory, response_factory):
    return session_factory(lambda url, params: response_factory(content=IMAGE_BODY))


def run(parameters, api_session, image_session):
    return fetch_card_images.fetch(parameters, api_session=api_session, image_session=image_session)


# --- the happy path -----------------------------------------------------------------------


def test_every_card_gets_its_images_downloaded_and_catalogued(parameters, api_session, image_session):
    written = run(parameters, api_session, image_session)

    catalogue = json.loads(written['catalogue'].read_text(encoding='utf-8'))
    assert catalogue['card_count'] == 2
    assert catalogue['image_count'] == 2
    assert {image['name'] for image in catalogue['images']} == {'Giver of Runes', 'Life // Death'}
    assert catalogue['missing_cards'] == []


def test_the_image_files_land_under_the_configured_folder_named_by_scryfall_id(
    parameters,
    api_session,
    image_session,
    tmp_path,
):
    run(parameters, api_session, image_session)

    folder = tmp_path / 'card_images'
    assert sorted(path.name for path in folder.iterdir()) == ['print-1.jpg', 'print-split.jpg']
    assert (folder / 'print-split.jpg').read_bytes() == IMAGE_BODY


def test_the_catalogue_carries_the_provenance_of_the_cube_list(parameters, api_session, image_session):
    """The chain from CubeCobra export to hash database has to be traceable from either end."""
    written = run(parameters, api_session, image_session)

    catalogue = json.loads(written['catalogue'].read_text(encoding='utf-8'))
    assert catalogue['source']['digest'] == 'sha256:abc123'
    assert catalogue['image_size'] == 'normal'


# --- caching ------------------------------------------------------------------------------


def test_a_rerun_asks_scryfall_nothing_and_downloads_nothing(parameters, api_session, image_session):
    """The whole point of the catalogue: run once, then instant."""
    run(parameters, api_session, image_session)
    requests_after_first_run = len(api_session.requests), len(image_session.requests)

    run(parameters, api_session, image_session)

    assert (len(api_session.requests), len(image_session.requests)) == requests_after_first_run


def test_a_deleted_image_is_downloaded_again_without_asking_scryfall(
    parameters,
    api_session,
    image_session,
    tmp_path,
):
    run(parameters, api_session, image_session)
    (tmp_path / 'card_images' / 'print-1.jpg').unlink()
    searches_before = len(api_session.requests)

    run(parameters, api_session, image_session)

    assert (tmp_path / 'card_images' / 'print-1.jpg').is_file()
    assert len(api_session.requests) == searches_before


def test_an_empty_image_file_is_replaced_rather_than_counting_as_cached(
    parameters,
    api_session,
    image_session,
    tmp_path,
):
    """An interrupted write leaves an empty file, which would otherwise hide a missing card."""
    run(parameters, api_session, image_session)
    (tmp_path / 'card_images' / 'print-1.jpg').write_bytes(b'')

    run(parameters, api_session, image_session)

    assert (tmp_path / 'card_images' / 'print-1.jpg').read_bytes() == IMAGE_BODY


def test_changing_the_image_size_invalidates_the_cached_catalogue(parameters, api_session, image_session):
    """The size is part of every image URL, so a cached URL is wrong once it changes."""
    run(parameters, api_session, image_session)
    searches_before = len(api_session.requests)

    written = run({**parameters, 'image_size': 'png'}, api_session, image_session)

    assert len(api_session.requests) > searches_before
    catalogue = json.loads(written['catalogue'].read_text(encoding='utf-8'))
    assert catalogue['images'][0]['file_name'].endswith('.png')


def test_refresh_search_asks_again_even_when_the_catalogue_covers_the_card(
    parameters,
    api_session,
    image_session,
):
    run(parameters, api_session, image_session)
    searches_before = len(api_session.requests)

    run({**parameters, 'refresh_search': True}, api_session, image_session)

    assert len(api_session.requests) > searches_before


# --- partial runs and failures ------------------------------------------------------------


def test_the_card_count_can_be_capped_for_a_cheap_trial_run(parameters, api_session, image_session):
    written = run({**parameters, 'maximum_cards': 1}, api_session, image_session)

    catalogue = json.loads(written['catalogue'].read_text(encoding='utf-8'))
    assert catalogue['card_count'] == 1
    assert [image['name'] for image in catalogue['images']] == ['Giver of Runes']


def test_a_card_scryfall_cannot_find_stops_the_run_but_keeps_what_worked(
    parameters,
    session_factory,
    response_factory,
    search_response,
    single_faced_printing,
    image_session,
    tmp_path,
):
    def handler(url, params):
        if 'oracle-life-death' in params['q']:
            return response_factory(status_code=404)

        return search_response([single_faced_printing])

    api_session = session_factory(handler)

    with pytest.raises(RuntimeError, match='could not be resolved'):
        run(parameters, api_session, image_session)

    # Written before raising, so the next run resumes rather than starting over.
    catalogue = json.loads((tmp_path / 'card_images.json').read_text(encoding='utf-8'))
    assert catalogue['image_count'] == 1
    assert 'Life // Death' in catalogue['missing_cards'][0]
    assert (tmp_path / 'card_images' / 'print-1.jpg').is_file()


def test_a_known_incomplete_fetch_can_be_accepted_on_purpose(
    parameters,
    session_factory,
    response_factory,
    search_response,
    single_faced_printing,
    image_session,
):
    def handler(url, params):
        if 'oracle-life-death' in params['q']:
            return response_factory(status_code=404)

        return search_response([single_faced_printing])

    written = run({**parameters, 'allow_missing': True}, session_factory(handler), image_session)

    assert written['catalogue'].is_file()


def test_an_image_that_will_not_download_is_reported_rather_than_written_empty(
    parameters,
    api_session,
    session_factory,
    response_factory,
    tmp_path,
):
    image_session = session_factory(lambda url, params: response_factory(status_code=403, text='no'))

    with pytest.raises(RuntimeError, match='could not be downloaded'):
        run(parameters, api_session, image_session)

    assert list((tmp_path / 'card_images').iterdir()) == []


# --- wiring -------------------------------------------------------------------------------


def test_a_missing_cube_card_list_says_which_script_builds_it(
    parameters,
    api_session,
    image_session,
    tmp_path,
):
    with pytest.raises(FileNotFoundError, match='ingest_cube_list'):
        run({**parameters, 'cards_input': str(tmp_path / 'absent.json')}, api_session, image_session)


def test_relative_output_paths_are_anchored_to_the_project_root(
    parameters,
    api_session,
    image_session,
    monkeypatch,
    tmp_path,
):
    """A script launched from its own folder must not scatter output next to itself."""
    monkeypatch.chdir(tmp_path)

    written = run(
        {**parameters, 'catalogue_output': 'data/cube/from_a_test.json'},
        api_session,
        image_session,
    )

    assert written['catalogue'] == paths.from_root('data', 'cube', 'from_a_test.json')
    written['catalogue'].unlink()


def test_the_api_and_the_image_host_get_their_own_rate_limits(shipped_parameters):
    """One shared limiter would make each host wait for the other for no reason."""
    assert shipped_parameters['api_request_delay_seconds'] >= 0.05
    assert shipped_parameters['image_request_delay_seconds'] < shipped_parameters['api_request_delay_seconds']


def test_the_shipped_config_supplies_every_parameter_the_script_reads(
    shipped_parameters,
    cards_file,
    api_session,
    image_session,
    tmp_path,
):
    """The IDE Run button passes no arguments, so a missing key is a crash at launch."""
    written = fetch_card_images.fetch(
        {
            **shipped_parameters,
            'verbose': 0,
            'cards_input': str(cards_file),
            'image_folder': str(tmp_path / 'card_images'),
            'catalogue_output': str(tmp_path / 'card_images.json'),
        },
        api_session=api_session,
        image_session=image_session,
    )

    assert written['catalogue'].is_file()
