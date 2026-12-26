"""
The pick engine (runtime/pick_engine.py, PLAN 2.1 and 2.2).

The table below is rated so that its range is 1200 points, 1200 to 2400: with the shipped
colour_bonus of 0.1 a settled pool is then worth exactly 120 points to a card in its colours,
which keeps the arithmetic of each test checkable by eye.
"""

import math

import numpy
import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.runtime import pick_engine
from mtg_cube_draft.runtime.pick_engine import PickEngine, PickOrder, RatedCard

TABLE = [
    RatedCard(oracle_id='lotus', name='Black Lotus', colours='', rating=2400.0),
    RatedCard(oracle_id='recall', name='Ancestral Recall', colours='U', rating=2270.0),
    RatedCard(oracle_id='bolt', name='Lightning Bolt', colours='R', rating=1800.0),
    RatedCard(oracle_id='swords', name='Swords to Plowshares', colours='W', rating=1750.0),
    RatedCard(oracle_id='counterspell', name='Counterspell', colours='U', rating=1700.0),
    RatedCard(oracle_id='volcanic', name='Volcanic Island', colours='UR', rating=1690.0),
    RatedCard(oracle_id='brainstorm', name='Brainstorm', colours='U', rating=1500.0),
    RatedCard(oracle_id='chain', name='Chain Lightning', colours='R', rating=1500.0),
    RatedCard(oracle_id='filler', name='Grizzly Bears', colours='G', rating=1200.0),
]


def engine(colour_bonus=0.1, commitment_cards=10, cards=TABLE):
    return PickOrder(cards=cards, colour_bonus=colour_bonus, commitment_cards=commitment_cards)


def pick(pack, pool=(), **kwargs):
    return engine(**kwargs).pick(pack=pack, pool=list(pool), pack_number=1, pick_number=1)


def test_with_nothing_drafted_the_highest_rating_is_taken_whatever_its_colour():
    assert pick(['counterspell', 'bolt', 'swords']) == 'bolt'


def test_a_settled_pool_takes_a_card_in_its_colours_over_a_slightly_better_one():
    """Bolt is 100 points better; ten blue cards make Counterspell worth 120 more."""
    assert pick(['bolt', 'counterspell'], pool=['brainstorm'] * 10) == 'counterspell'


def test_a_settled_pool_still_takes_a_much_better_card_outside_its_colours():
    """Ancestral Recall is 470 points better than Bolt: more than the bonus can make up."""
    assert pick(['bolt', 'recall'], pool=['chain'] * 10) == 'recall'


def test_the_first_picks_hardly_commit_the_robot():
    """One blue card is a tenth of the commitment: 12 points, not enough to pass up Bolt."""
    assert pick(['bolt', 'counterspell'], pool=['brainstorm']) == 'bolt'


def test_the_commitment_grows_with_the_coloured_cards_drafted():
    order = engine()

    assert order.commitment(pool=[])[1] == 0.0
    assert order.commitment(pool=['brainstorm'] * 5)[1] == pytest.approx(0.5)
    assert order.commitment(pool=['brainstorm'] * 25)[1] == 1.0


def test_colourless_cards_do_not_commit_the_pool():
    affinity, commitment = engine().commitment(pool=['lotus'] * 10)

    assert commitment == 0.0
    assert set(affinity.values()) == {0.0}


def test_each_colour_counts_relative_to_the_most_drafted_one():
    affinity, _ = engine().commitment(pool=['brainstorm'] * 4 + ['chain'] * 2 + ['volcanic'])

    assert affinity == {'W': 0.0, 'U': 1.0, 'B': 0.0, 'R': pytest.approx(0.6), 'G': 0.0}


def test_a_gold_card_fits_only_a_pool_in_both_its_colours():
    blue = engine().scores(pack=['volcanic'], pool=['brainstorm'] * 10)[0]
    blue_red = engine().scores(pack=['volcanic'], pool=['brainstorm'] * 5 + ['chain'] * 5)[0]

    assert blue.fit == 0.0
    assert blue_red.fit == 1.0


def test_a_colourless_card_fits_every_pool():
    score = engine().scores(pack=['lotus'], pool=['swords'] * 10)[0]

    assert score.fit == 1.0


def test_the_score_is_the_rescaled_rating_plus_the_bonus():
    score = engine().scores(pack=['counterspell'], pool=['brainstorm'] * 5)[0]

    # (1700 - 1200) / 1200, plus 0.1 of the bonus at half commitment and a full fit
    assert score.score == pytest.approx(500 / 1200 + 0.1 * 0.5 * 1.0)


def test_scores_come_best_first():
    scores = engine().scores(pack=['filler', 'bolt', 'lotus', 'swords'], pool=[])

    assert [entry.oracle_id for entry in scores] == ['lotus', 'bolt', 'swords', 'filler']
    assert scores[0].name == 'Black Lotus'


def test_a_card_missing_from_the_pick_order_comes_after_every_card_in_it():
    scores = engine().scores(pack=['new-card', 'filler'], pool=['brainstorm'] * 10)

    assert [entry.oracle_id for entry in scores] == ['filler', 'new-card']
    assert scores[1].card is None
    assert scores[1].name == 'new-card'


def test_a_pack_of_cards_all_missing_from_the_pick_order_still_gets_a_pick():
    assert pick(['zeta', 'alpha']) == 'alpha'


def test_a_pool_card_missing_from_the_pick_order_counts_for_nothing():
    assert engine().commitment(pool=['new-card'] * 10) == engine().commitment(pool=[])


def test_the_order_the_pack_was_read_in_never_changes_the_pick():
    """Brainstorm and Chain Lightning rate the same, and the recogniser lists a pack in any order."""
    assert pick(['chain', 'brainstorm']) == pick(['brainstorm', 'chain']) == 'brainstorm'


def test_a_zero_bonus_drafts_by_rating_alone():
    assert pick(['bolt', 'counterspell'], pool=['brainstorm'] * 10, colour_bonus=0.0) == 'bolt'


def test_pack_and_pick_number_play_no_part():
    order = engine()
    picks = {
        order.pick(
            pack=['bolt', 'counterspell'], pool=['brainstorm'] * 10, pack_number=pack, pick_number=number
        )
        for pack in (1, 2, 3)
        for number in (1, 8, 15)
    }

    assert picks == {'counterspell'}


def test_an_empty_pack_is_refused():
    with pytest.raises(ValueError, match='empty pack'):
        pick([])


def test_a_table_of_equal_ratings_still_picks():
    cards = [RatedCard(oracle_id=name, name=name, colours='U', rating=5.0) for name in ('b', 'a')]

    assert pick(['b', 'a'], cards=cards) == 'a'


@pytest.mark.parametrize(
    ('cards', 'colour_bonus', 'commitment_cards', 'message'),
    [
        ([*TABLE, TABLE[0]], 0.1, 10, 'twice'),
        ([RatedCard(oracle_id='x', name='X', colours='UX', rating=1.0)], 0.1, 10, 'not letters'),
        ([], 0.1, 10, 'empty'),
        (TABLE, -0.1, 10, 'colour_bonus'),
        (TABLE, 0.1, 0, 'commitment_cards'),
    ],
)
def test_a_bad_table_or_parameter_is_refused(cards, colour_bonus, commitment_cards, message):
    with pytest.raises(ValueError, match=message):
        PickOrder(cards=cards, colour_bonus=colour_bonus, commitment_cards=commitment_cards)


def test_the_static_engine_is_a_pick_engine():
    """The interface phase 4 implements again: the drafting code holds a PickEngine, not a PickOrder."""
    chosen: PickEngine = engine()

    assert chosen.pick(pack=['bolt'], pool=[], pack_number=1, pick_number=1) == 'bolt'


# --- the table on disk ---------------------------------------------------------------------


def test_the_table_reads_back_as_written_best_first(tmp_path):
    path = tmp_path / 'pick_order.csv'
    pick_engine.write_pick_order(path, reversed(TABLE))

    assert pick_engine.read_pick_order(path) == sorted(TABLE, key=lambda card: (-card.rating, card.name))
    text = path.read_bytes()
    assert b'\r\n' not in text
    assert text.splitlines()[1] == b'Black Lotus,,2400,lotus'


def test_names_with_commas_and_quotes_survive_the_table(tmp_path):
    card = RatedCard(oracle_id='jace', name='Jace, the Mind Sculptor "JTMS"', colours='U', rating=2000.0)
    path = tmp_path / 'pick_order.csv'
    pick_engine.write_pick_order(path, [card])

    assert pick_engine.read_pick_order(path) == [card]


def test_a_table_edited_by_hand_may_order_its_columns_and_spell_its_colours_freely(tmp_path):
    path = tmp_path / 'pick_order.csv'
    path.write_text('oracle_id,rating,name,colours\nvolcanic, 7.5 ,Volcanic Island,ru\n', encoding='utf-8')

    assert pick_engine.read_pick_order(path) == [
        RatedCard(oracle_id='volcanic', name='Volcanic Island', colours='UR', rating=7.5)
    ]


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('name,colours,rating\nBolt,R,1800\n', 'oracle_id'),
        ('name,colours,rating,oracle_id\nBolt,R,good,bolt\n', 'not a number'),
        ('name,colours,rating,oracle_id\nBolt,R,nan,bolt\n', 'line 2'),
        ('name,colours,rating,oracle_id\nBolt,R,1800,\n', 'no oracle id'),
        ('name,colours,rating,oracle_id\nBolt,X,1800,bolt\n', 'letters of WUBRG'),
    ],
)
def test_a_broken_table_says_what_is_wrong(tmp_path, text, message):
    path = tmp_path / 'pick_order.csv'
    path.write_text(text, encoding='utf-8')

    with pytest.raises(ValueError, match=message):
        pick_engine.read_pick_order(path)


def test_a_missing_table_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match='build_pick_order'):
        pick_engine.read_pick_order(tmp_path / 'nowhere.csv')


@pytest.mark.parametrize(('colours', 'letters'), [('ur', 'UR'), (['R', 'U'], 'UR'), ('', ''), ('GWG', 'WG')])
def test_colours_are_written_once_each_in_wubrg_order(colours, letters):
    assert pick_engine.colour_letters(colours) == letters


def test_a_relative_table_path_is_anchored_to_the_project_root(tmp_path, relocate_project_root):
    root = relocate_project_root()
    pick_engine.write_pick_order(root / 'configs' / 'pick_order.csv', TABLE)
    parameters = root / 'configs' / 'pick_engine.toml'
    parameters.write_text(
        'pick_order = "configs/pick_order.csv"\ncolour_bonus = 0.1\ncommitment_cards = 10\n', encoding='utf-8'
    )

    order = PickOrder.from_config('configs/pick_engine.toml')

    assert len(order.cards) == len(TABLE)


# --- the high-value cards ------------------------------------------------------------------


def test_the_high_value_cards_are_those_rated_the_threshold_or_more(tmp_path):
    ratings = {'over': 1800.0, 'at': 1750.0, 'under': 1749.9}
    table = [RatedCard(oracle_id=name, name=name, colours='', rating=r) for name, r in ratings.items()]
    pick_engine.write_pick_order(tmp_path / 'pick_order.csv', table)
    parameters = tmp_path / 'pick_engine.toml'
    parameters.write_text(
        f'pick_order = "{(tmp_path / "pick_order.csv").as_posix()}"\nhigh_value_rating = 1750\n',
        encoding='utf-8',
    )

    assert pick_engine.high_value_cards(parameters) == {'over', 'at'}


# --- the shipped table ---------------------------------------------------------------------


@pytest.fixture(scope='module')
def shipped():
    return PickOrder.from_config()


def test_the_shipped_pick_order_loads_and_picks(shipped):
    first_pack = list(shipped.cards)[:15]

    assert shipped.pick(pack=first_pack[::-1], pool=[], pack_number=1, pick_number=1) == first_pack[0]
    assert all(math.isfinite(card.rating) for card in shipped.cards.values())


def test_the_shipped_pick_order_rates_every_card_the_robot_can_read(shipped):
    """
    A card the hash database holds and the table does not is picked last whatever it is: the two
    are built from the same cube list, so this fails when one was rebuilt after a rotation and
    the other was not. ``data/`` is gitignored, so this is skipped until the database is built.
    """
    database_path = paths.data_folder() / 'cube' / 'hash_database.npz'
    if not database_path.is_file():
        pytest.skip(f'No hash database at "{database_path}".')

    with numpy.load(str(database_path), allow_pickle=False) as payload:
        readable = set(payload['oracle_ids'].tolist())

    assert readable - set(shipped.cards) == set()


def test_the_shipped_threshold_keeps_the_high_value_cards_few(shipped):
    """
    The threshold is on the ratings' own scale, so ratings on another one (PLAN 2.3) would make the
    robot's sound play at every pick, or never, with no error anywhere.
    """
    high_value = pick_engine.high_value_cards()
    names = {shipped.cards[oracle_id].name for oracle_id in high_value}

    assert 'Black Lotus' in names
    assert len(high_value) <= 0.1 * len(shipped.cards)
