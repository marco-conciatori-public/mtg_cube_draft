import json

import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.offline import cube_list, ingest_cube_list


@pytest.fixture
def parameters(shipped_cube_list_parameters, cube_json_path, tmp_path):
    """The shipped config reading a small fixture cube and writing outside the repository."""
    return {
        **shipped_cube_list_parameters,
        'verbose': 0,
        'cube_list_input': str(cube_json_path),
        'cards_output': str(tmp_path / 'cube_cards.json'),
        'expected_card_count': 2,
    }


def test_the_artifact_holds_every_card_with_the_identity_the_export_supplied(parameters):
    written = ingest_cube_list.ingest(parameters)

    payload = json.loads(written['cards'].read_text(encoding='utf-8'))
    assert payload['card_count'] == 2
    assert [card['name'] for card in payload['cards']] == ['Giver of Runes', 'Life // Death']
    assert payload['cards'][0]['oracle_id'] == 'a1b2c3d4-0000-0000-0000-000000000001'


def test_the_artifact_records_which_export_it_came_from(parameters):
    """The cube rotates, so an artifact that cannot say what it was built from is a trap."""
    written = ingest_cube_list.ingest(parameters)

    payload = json.loads(written['cards'].read_text(encoding='utf-8'))
    assert payload['source']['path'] == parameters['cube_list_input']
    assert payload['source']['digest'].startswith('sha256:')
    assert payload['source']['byte_count'] > 0


def test_the_digest_describes_the_bytes_that_were_actually_read(parameters, cube_json_path):
    """Computed here rather than trusted from the fetch record, so a hand-edited file shows up."""
    first = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    cube_json_path.write_text(cube_json_path.read_text(encoding='utf-8') + ' ', encoding='utf-8')
    second = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    assert first['source']['digest'] != second['source']['digest']


def test_the_fetch_record_left_by_the_downloader_is_carried_into_the_artifact(parameters, cube_json_path):
    """Which URL, and when. Neither can be recovered from the export file itself."""
    cube_json_path.with_suffix('.fetch.json').write_text(
        json.dumps(
            {
                'source_url': 'https://cubecobra.com/cube/api/cubeJSON/modovintage',
                'fetched_at': '2026-08-16T12:30:00+00:00',
                'digest': 'sha256:whatever',
            }
        ),
        encoding='utf-8',
    )

    payload = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    assert payload['source']['source_url'] == 'https://cubecobra.com/cube/api/cubeJSON/modovintage'
    assert payload['source']['fetched_at'] == '2026-08-16T12:30:00+00:00'


def test_an_export_downloaded_by_hand_has_no_fetch_record_and_that_is_fine(parameters):
    payload = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    assert 'source_url' not in payload['source']
    assert payload['source']['digest'].startswith('sha256:')


def test_a_corrupt_fetch_record_does_not_fail_an_otherwise_fine_ingest(parameters, cube_json_path):
    """It is provenance. The digest computed here still identifies the list exactly."""
    cube_json_path.with_suffix('.fetch.json').write_text('{ not json', encoding='utf-8')

    payload = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    assert payload['card_count'] == 2


def test_a_card_count_that_does_not_match_the_config_stops_the_run(parameters):
    """Reading the wrong file or the wrong board is otherwise silent until the hash database."""
    with pytest.raises(ValueError, match='expected_card_count'):
        ingest_cube_list.ingest({**parameters, 'expected_card_count': 540})


def test_the_card_count_check_can_be_switched_off(parameters):
    written = ingest_cube_list.ingest({**parameters, 'expected_card_count': 0})

    assert written['cards'].is_file()


def test_output_folders_are_created_as_needed(parameters, tmp_path):
    written = ingest_cube_list.ingest(
        {**parameters, 'cards_output': str(tmp_path / 'nested' / 'cube_cards.json')}
    )

    assert written['cards'].is_file()


def test_relative_output_paths_are_anchored_to_the_project_root(parameters, relocate_project_root):
    """A script launched from its own folder must not scatter output next to itself."""
    root = relocate_project_root()

    written = ingest_cube_list.ingest({**parameters, 'cards_output': 'data/cube/cube_cards.json'})

    assert written['cards'] == root / 'data' / 'cube' / 'cube_cards.json'
    assert written['cards'].is_file()


def test_rerunning_gives_a_byte_identical_artifact(parameters):
    first = ingest_cube_list.ingest(parameters)['cards'].read_bytes()
    second = ingest_cube_list.ingest(parameters)['cards'].read_bytes()

    assert first == second
    assert b'\r\n' not in first


def test_the_csv_export_produces_the_same_cards_as_the_json_one(parameters, cube_csv_path):
    """The two CubeCobra exports describe one cube, so ingestion must not disagree about it."""
    from_csv = ingest_cube_list.ingest({**parameters, 'cube_list_input': str(cube_csv_path)})
    csv_payload = json.loads(from_csv['cards'].read_text(encoding='utf-8'))
    json_payload = json.loads(ingest_cube_list.ingest(parameters)['cards'].read_text(encoding='utf-8'))

    assert [card['name'] for card in csv_payload['cards']] == [card['name'] for card in json_payload['cards']]


def test_the_shipped_config_supplies_every_parameter_the_script_reads(
    shipped_cube_list_parameters,
    cube_json_path,
    tmp_path,
):
    """
    The IDE Run button passes no arguments, so a key missing from the committed config is a
    crash at launch rather than a default quietly kicking in.
    """
    written = ingest_cube_list.ingest(
        {
            **shipped_cube_list_parameters,
            'verbose': 0,
            'cube_list_input': str(cube_json_path),
            'cards_output': str(tmp_path / 'cube_cards.json'),
            'expected_card_count': 0,
        }
    )

    assert written['cards'].is_file()


def test_the_real_cube_export_parses_when_it_has_been_downloaded(shipped_cube_list_parameters):
    """
    Checks the parser against the genuine 540-card export rather than a fixture.

    ``data/`` is gitignored, so this is skipped on a fresh clone until the export is fetched.
    """
    source_path = paths.from_root(shipped_cube_list_parameters['cube_list_input'])
    if not source_path.is_file():
        pytest.skip(f'No cube export at "{source_path}". Download it from CubeCobra first.')

    cards = cube_list.load(
        path=source_path,
        source_format=shipped_cube_list_parameters['source_format'],
        include_maybeboard=shipped_cube_list_parameters['include_maybeboard'],
        include_basics=shipped_cube_list_parameters['include_basics'],
    )

    assert len(cards) == shipped_cube_list_parameters['expected_card_count']
    assert cube_list.duplicate_names(cards) == []
    assert all(card.has_identifier for card in cards)
