import json

import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import build_pick_order
from mtg_cube_draft.runtime import pick_engine
from mtg_cube_draft.runtime.pick_engine import RatedCard

CUBE_CARDS = [
    {'name': 'Giver of Runes', 'oracle_id': 'giver'},
    {'name': 'Brazen Borrower', 'oracle_id': 'borrower'},
    {'name': 'Volcanic Island', 'oracle_id': 'volcanic'},
    {'name': 'Brand New Card', 'oracle_id': 'new'},
]


def export_entry(oracle_id, name, elo, color_identity, colors=()):
    """A CubeCobra export entry: the cube's own colours outside, Scryfall's record in 'details'."""
    details = {'oracle_id': oracle_id, 'name': name, 'colors': list(colors), 'color_identity': color_identity}
    if elo is not None:
        details['elo'] = elo

    return {'name': name, 'colors': list(colors), 'details': details}


@pytest.fixture
def parameters(tmp_path):
    cards_path = tmp_path / 'cube_cards.json'
    cards_path.write_text(json.dumps({'card_count': len(CUBE_CARDS), 'cards': CUBE_CARDS}), encoding='utf-8')
    export_path = tmp_path / 'export.json'
    export = {
        'cards': {
            'mainboard': [
                export_entry('giver', 'Giver of Runes', 1408.346, ['W'], colors=['W']),
                # the cube list names the front face; the export's record is what has the Elo
                export_entry('borrower', 'Brazen Borrower', 1901.04, ['U'], colors=['U']),
                # a land: no colour in its cost, both in its identity
                export_entry('volcanic', 'Volcanic Island', 1700.0, ['U', 'R']),
                export_entry('new', 'Brand New Card', None, ['G'], colors=['G']),
            ],
            'maybeboard': [export_entry('elsewhere', 'Not In The Cube', 2000.0, ['B'], colors=['B'])],
        }
    }
    export_path.write_text(json.dumps(export), encoding='utf-8')

    return {
        **config.import_args(caller_name='build_pick_order.py'),
        'verbose': 0,
        'cards_input': str(cards_path),
        'cube_export': str(export_path),
        'output': str(tmp_path / 'pick_order.csv'),
    }


def test_every_card_of_the_cube_with_an_elo_gets_a_row_best_first(parameters):
    written = build_pick_order.build(parameters)

    assert pick_engine.read_pick_order(written) == [
        RatedCard(oracle_id='borrower', name='Brazen Borrower', colours='U', rating=1901.0),
        RatedCard(oracle_id='volcanic', name='Volcanic Island', colours='UR', rating=1700.0),
        RatedCard(oracle_id='giver', name='Giver of Runes', colours='W', rating=1408.3),
    ]


def test_a_card_with_no_elo_is_left_out_and_named(parameters, capsys):
    build_pick_order.build({**parameters, 'verbose': 1})

    output = capsys.readouterr().out
    assert '3 cards rated' in output
    assert '1 card(s) of the cube have no Elo' in output
    assert 'Brand New Card' in output


def test_only_the_cube_list_decides_which_cards_get_a_row(parameters):
    """The maybeboard's card has an Elo, but it is not in a pack."""
    names = [card.name for card in pick_engine.read_pick_order(build_pick_order.build(parameters))]

    assert 'Not In The Cube' not in names


def test_the_table_is_what_the_engine_reads(parameters):
    order = pick_engine.PickOrder(
        cards=pick_engine.read_pick_order(build_pick_order.build(parameters)),
        colour_bonus=0.1,
        commitment_cards=10,
    )

    assert order.pick(pack=['giver', 'volcanic', 'new'], pool=[], pack_number=1, pick_number=1) == 'volcanic'


def test_rerunning_gives_a_byte_identical_table(parameters):
    first = build_pick_order.build(parameters).read_bytes()
    second = build_pick_order.build(parameters).read_bytes()

    assert first == second
    assert b'\r\n' not in first


def test_a_missing_export_says_where_it_comes_from(parameters, tmp_path):
    with pytest.raises(FileNotFoundError, match='fetch_cube_list'):
        build_pick_order.build({**parameters, 'cube_export': str(tmp_path / 'nowhere.json')})


def test_a_missing_cube_list_says_where_it_comes_from(parameters, tmp_path):
    with pytest.raises(FileNotFoundError, match='ingest_cube_list'):
        build_pick_order.build({**parameters, 'cards_input': str(tmp_path / 'nowhere.json')})


def test_relative_paths_are_anchored_to_the_project_root(parameters, relocate_project_root):
    root = relocate_project_root()

    written = build_pick_order.build({**parameters, 'output': 'configs/pick_order.csv'})

    assert written == root / 'configs' / 'pick_order.csv'
    assert written.is_file()


def test_the_shipped_config_writes_the_table_the_engine_reads():
    """The builder's output and the engine's input are one file, named in two configs."""
    builder = config.import_args(caller_name='build_pick_order.py')

    assert paths.from_root(builder['output']) == paths.from_root(pick_engine.load_parameters()['pick_order'])
