import json

import pytest

from mtg_cube_draft import config, paths


@pytest.fixture
def shipped_mat_parameters():
    """
    The committed ``configs/generate_mat.toml``.

    Tests use the real config rather than a fixture of their own wherever they can, because a
    committed config that produces an undetectable mat is exactly the failure worth catching,
    and it would only show up at the printer otherwise.
    """
    return config.import_args(toml_path=paths.config_folder() / 'generate_mat.toml')


@pytest.fixture
def shipped_cube_list_parameters():
    """The committed ``configs/ingest_cube_list.toml``, exactly as the IDE Run button sees it."""
    return config.import_args(toml_path=paths.config_folder() / 'ingest_cube_list.toml')


@pytest.fixture
def cube_json_export():
    """
    A CubeCobra JSON export, shaped like the real one and trimmed to the fields that are read.

    'Life // Death' is in it because it is the one split card in the cube, and its name is the
    one that breaks anything using a card name as a filename.
    """
    return {
        'name': 'MTGO Vintage Cube',
        'shortId': 'modovintage',
        'cards': {
            'mainboard': [
                {
                    'cardID': '6681b4a5-d848-4982-a4bf-e18e15b2c1b2',
                    'name': 'Giver of Runes',
                    'collector_number': '12',
                    'details': {
                        'name': 'Giver of Runes',
                        'oracle_id': 'a1b2c3d4-0000-0000-0000-000000000001',
                        'scryfall_id': '6681b4a5-d848-4982-a4bf-e18e15b2c1b2',
                        'set': 'mh1',
                        'collector_number': '13',
                    },
                },
                {
                    'cardID': '11111111-2222-3333-4444-555555555555',
                    'name': 'Life // Death',
                    'details': {
                        'name': 'Life // Death',
                        'oracle_id': 'd476f4b3-db63-4756-ab76-4b35f63c2825',
                        'scryfall_id': '11111111-2222-3333-4444-555555555555',
                        'set': 'apc',
                        'collector_number': '130',
                    },
                },
            ],
            'maybeboard': [
                {
                    'cardID': '99999999-9999-9999-9999-999999999999',
                    'name': 'Sol Ring',
                    'details': {'name': 'Sol Ring', 'oracle_id': 'sol-ring-oracle', 'set': 'lea'},
                }
            ],
            'basics': [
                {
                    'cardID': '88888888-8888-8888-8888-888888888888',
                    'name': 'Island',
                    'details': {'name': 'Island', 'oracle_id': 'island-oracle', 'set': 'unf'},
                }
            ],
        },
    }


@pytest.fixture
def cube_csv_export():
    """The same two cards plus a maybeboard one, in the CSV export's current column set."""
    return (
        'name,CMC,Type,Color,Set,Collector Number,Rarity,board,maybeboard,Custom,Artist\n'
        '"Giver of Runes",1,"Creature - Human Cleric",W,"mh1","13",rare,mainboard,false,false,"Chris Rahn"\n'
        '"Life // Death",1,"Sorcery",BG,"apc","130",common,mainboard,false,false,"Ron Spencer"\n'
        '"Sol Ring",1,"Artifact",,"lea","270",uncommon,maybeboard,true,false,"Mark Tedin"\n'
    )


@pytest.fixture
def cube_json_path(cube_json_export, tmp_path):
    path = tmp_path / 'cube.json'
    path.write_text(json.dumps(cube_json_export), encoding='utf-8')

    return path


@pytest.fixture
def cube_csv_path(cube_csv_export, tmp_path):
    path = tmp_path / 'cube.csv'
    path.write_text(cube_csv_export, encoding='utf-8')

    return path
