import hashlib
import json
from datetime import UTC, datetime

import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import fetch_cube_list

FETCHED_AT = datetime(2026, 8, 16, 12, 30, tzinfo=UTC)


@pytest.fixture
def shipped_parameters():
    return config.import_args(toml_path=paths.config_folder() / 'fetch_cube_list.toml')


@pytest.fixture
def parameters(shipped_parameters, tmp_path):
    """The shipped config writing outside the repository, with the size floor out of the way."""
    return {
        **shipped_parameters,
        'verbose': 0,
        'export_output': str(tmp_path / 'modovintage.json'),
        'minimum_card_count': 1,
    }


@pytest.fixture
def download(session_factory, response_factory, cube_json_export):
    """A session serving the fixture cube as a CubeCobra export."""
    body = json.dumps(cube_json_export).encode('utf-8')

    return body, session_factory(lambda url, params: response_factory(content=body))


def test_the_export_is_downloaded_from_the_json_endpoint_for_the_configured_cube(parameters, download):
    body, session = download

    written = fetch_cube_list.fetch(parameters, session=session, now=lambda: FETCHED_AT)

    assert session.urls == ['https://cubecobra.com/cube/api/cubeJSON/modovintage']
    assert written['export'].read_bytes() == body


def test_the_csv_endpoint_is_used_for_the_csv_format(
    parameters,
    session_factory,
    response_factory,
    cube_csv_export,
):
    session = session_factory(lambda url, params: response_factory(content=cube_csv_export.encode('utf-8')))

    fetch_cube_list.fetch(
        {**parameters, 'source_format': 'csv', 'export_output': parameters['export_output'] + '.csv'},
        session=session,
        now=lambda: FETCHED_AT,
    )

    assert session.urls == ['https://cubecobra.com/cube/download/csv/modovintage']


def test_the_fetch_record_pins_down_which_list_this_is(parameters, download):
    """The cube rotates, so 'which export was this' has to be answerable later."""
    body, session = download

    written = fetch_cube_list.fetch(parameters, session=session, now=lambda: FETCHED_AT)

    record = json.loads(written['fetch_record'].read_text(encoding='utf-8'))
    assert record['digest'] == f'sha256:{hashlib.sha256(body).hexdigest()}'
    assert record['source_url'] == 'https://cubecobra.com/cube/api/cubeJSON/modovintage'
    assert record['fetched_at'] == '2026-08-16T12:30:00+00:00'
    assert record['card_count'] == 2
    assert record['byte_count'] == len(body)


def test_the_fetch_record_sits_beside_the_export_where_ingestion_looks_for_it(parameters, download):
    _, session = download

    written = fetch_cube_list.fetch(parameters, session=session, now=lambda: FETCHED_AT)

    assert written['fetch_record'].name == 'modovintage.fetch.json'
    assert written['fetch_record'].parent == written['export'].parent


def test_a_download_holding_too_few_cards_leaves_the_previous_export_alone(
    parameters,
    session_factory,
    response_factory,
    tmp_path,
):
    """
    A CSV truncated after its header parses perfectly well into zero cards.

    The previous export is the thing that still works, so it has to survive a bad refresh.
    """
    export_path = tmp_path / 'modovintage.json'
    export_path.write_text('{"cards": {"mainboard": [{"name": "Kept"}]}}', encoding='utf-8')
    session = session_factory(
        lambda url, params: response_factory(content=b'{"cards": {"mainboard": [{"name": "Thin"}]}}')
    )

    with pytest.raises(ValueError, match='minimum_card_count'):
        fetch_cube_list.fetch({**parameters, 'minimum_card_count': 2}, session=session)

    assert 'Kept' in export_path.read_text(encoding='utf-8')


def test_a_csv_that_lost_everything_after_its_header_is_refused(
    parameters,
    session_factory,
    response_factory,
    tmp_path,
):
    """This is the case the card count floor exists for: it parses fine, into nothing."""
    session = session_factory(lambda url, params: response_factory(content=b'name,Set,Collector Number\n'))
    csv_path = tmp_path / 'modovintage.csv'

    with pytest.raises(ValueError, match='minimum_card_count'):
        fetch_cube_list.fetch(
            {**parameters, 'source_format': 'csv', 'export_output': str(csv_path)},
            session=session,
        )

    assert not csv_path.exists()


def test_a_download_that_is_not_utf8_is_refused(parameters, session_factory, response_factory):
    session = session_factory(lambda url, params: response_factory(content=b'\xff\xfe not text'))

    with pytest.raises(ValueError, match='not UTF-8'):
        fetch_cube_list.fetch(parameters, session=session)


def test_no_temporary_file_is_left_behind(parameters, download):
    _, session = download

    written = fetch_cube_list.fetch(parameters, session=session, now=lambda: FETCHED_AT)

    assert list(written['export'].parent.glob('*.part')) == []


def test_a_plain_text_list_cannot_be_downloaded_and_says_so(parameters, download):
    _, session = download

    with pytest.raises(ValueError, match='cannot be downloaded'):
        fetch_cube_list.fetch({**parameters, 'source_format': 'text'}, session=session)


def test_relative_output_paths_are_anchored_to_the_project_root(parameters, download, relocate_project_root):
    """A script launched from its own folder must not scatter output next to itself."""
    _, session = download
    root = relocate_project_root()

    written = fetch_cube_list.fetch(
        {**parameters, 'export_output': 'data/cube/modovintage.json'},
        session=session,
        now=lambda: FETCHED_AT,
    )

    assert written['export'] == root / 'data' / 'cube' / 'modovintage.json'
    assert written['export'].is_file()
    assert written['fetch_record'].is_file()


def test_the_shipped_config_supplies_every_parameter_the_script_reads(shipped_parameters, download, tmp_path):
    """The IDE Run button passes no arguments, so a missing key is a crash at launch."""
    _, session = download

    written = fetch_cube_list.fetch(
        {
            **shipped_parameters,
            'verbose': 0,
            'export_output': str(tmp_path / 'modovintage.json'),
            'minimum_card_count': 1,
        },
        session=session,
        now=lambda: FETCHED_AT,
    )

    assert written['export'].is_file()


def test_the_shipped_config_points_at_the_cube_the_project_actually_drafts(shipped_parameters):
    assert shipped_parameters['cube_id'] == 'modovintage'
    assert shipped_parameters['source_format'] == 'json'
    # The suffix decides which parser ingestion picks, so the two settings have to agree.
    assert shipped_parameters['export_output'].endswith('.json')
