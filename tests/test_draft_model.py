"""
CubeCobra's draftbot as a pick engine (runtime/draft_model.py, PLAN 4.2).

The model here is small enough to read by eye: the first layer passes the pool through unchanged and
the second adds it, through a matrix, to a base logit per card, so ``logits = BASE + pool @ SYNERGY``.
"""

import math
from pathlib import Path

import numpy
import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.runtime import draft_model, pick_engine
from mtg_cube_draft.runtime.draft_model import DenseLayer, DraftModel
from mtg_cube_draft.runtime.pick_engine import PickEngine, PickOrder, RatedCard

CARDS = ['a', 'b', 'c', 'd']
BASE = numpy.array([3.0, 2.0, 1.0, 0.0], dtype=numpy.float32)
# Having drafted d makes c worth 5 more.
SYNERGY = numpy.zeros((4, 4), dtype=numpy.float32)
SYNERGY[3, 2] = 5.0

LAYERS = [
    DenseLayer(kernel=numpy.eye(4, dtype=numpy.float32), bias=numpy.zeros(4, dtype=numpy.float32), relu=True),
    DenseLayer(kernel=SYNERGY, bias=BASE, relu=False),
]

# a and b blue, c and d red, rated in the order of their base logits.
TABLE = [
    RatedCard(oracle_id='a', name='Card A', colours='U', rating=2000.0),
    RatedCard(oracle_id='b', name='Card B', colours='U', rating=1800.0),
    RatedCard(oracle_id='c', name='Card C', colours='R', rating=1600.0),
    RatedCard(oracle_id='d', name='Card D', colours='R', rating=1400.0),
]


def model(extra_cards=(), colour_group_minimum=1, layers=LAYERS):
    order = PickOrder(cards=[*TABLE, *extra_cards], colour_bonus=0.1, commitment_cards=10)

    return DraftModel(
        oracle_ids=CARDS,
        layers=layers,
        version='test',
        pick_order=order,
        colour_group_minimum=colour_group_minimum,
    )


def pick(engine, pack, pool=()):
    return engine.pick(pack=pack, pool=list(pool), pack_number=1, pick_number=1)


def test_with_nothing_drafted_the_highest_base_logit_is_taken():
    assert pick(model(), ['c', 'b', 'd']) == 'b'


def test_the_pool_changes_the_pick():
    """d drafted: c is 1 + 5 = 6, above b's 2."""
    assert pick(model(), ['b', 'c'], pool=['d']) == 'c'


def test_the_logits_are_the_networks_output_for_the_pool():
    numpy.testing.assert_allclose(model().logits(['d']), [3.0, 2.0, 6.0, 0.0])


def test_the_order_the_pack_was_read_in_never_changes_the_pick():
    tied = [
        LAYERS[0],
        DenseLayer(kernel=SYNERGY, bias=numpy.array([1.0, 1.0, 0.0, 0.0], dtype=numpy.float32), relu=False),
    ]
    engine = model(layers=tied)

    assert pick(engine, ['b', 'a']) == pick(engine, ['a', 'b']) == 'a'


def test_a_pool_card_the_model_does_not_know_is_left_out_of_its_input():
    numpy.testing.assert_allclose(model().logits(['stranger', 'd']), model().logits(['d']))


def test_an_unknown_card_scores_the_logit_at_its_ratings_percentile_among_its_colours():
    """
    New, blue, rated 1900: above b, below a, so half way up the blue cards' logits, 2 and 3, gives 2.5.
    The red cards play no part.
    """
    engine = model(extra_cards=[RatedCard(oracle_id='new', name='New', colours='U', rating=1900.0)])

    scores = {entry.oracle_id: entry for entry in engine.scores(pack=['new', 'b'], pool=[])}

    assert scores['new'].score == pytest.approx(2.5)
    assert not scores['new'].known
    assert scores['b'].known
    assert engine.unknown == ['new']


def test_an_unknown_card_follows_the_pool_through_its_colours():
    """The best red card: the highest red logit, 1 with nothing drafted, 6 once d makes c better."""
    engine = model(extra_cards=[RatedCard(oracle_id='new', name='New', colours='R', rating=3000.0)])

    assert pick(engine, ['b', 'new']) == 'b'
    assert pick(engine, ['b', 'new'], pool=['d']) == 'new'


def test_a_rating_tied_with_every_card_of_its_colours_lands_in_their_middle():
    """c and d rated alike, and the new red card with them: half way between their logits, 1 and 0."""
    tied = [
        *TABLE[:2],
        *(
            RatedCard(oracle_id=card.oracle_id, name=card.name, colours='R', rating=1500.0)
            for card in TABLE[2:]
        ),
    ]
    order = PickOrder(
        cards=[*tied, RatedCard(oracle_id='new', name='New', colours='R', rating=1500.0)],
        colour_bonus=0.1,
        commitment_cards=10,
    )
    engine = DraftModel(
        oracle_ids=CARDS, layers=LAYERS, version='test', pick_order=order, colour_group_minimum=1
    )

    assert engine.scores(pack=['new'], pool=[])[0].score == pytest.approx(0.5)


def test_too_few_cards_of_its_identity_and_the_cards_sharing_a_colour_stand_in():
    """
    Blue-red has no known card, so the four blue or red ones stand in: above all of them gives their
    highest logit, 3, rather than the reds' 1.
    """
    engine = model(
        extra_cards=[RatedCard(oracle_id='new', name='New', colours='UR', rating=3000.0)],
        colour_group_minimum=2,
    )

    assert engine.scores(pack=['new'], pool=[])[0].score == pytest.approx(3.0)


def test_a_colourless_unknown_card_with_no_colourless_card_known_is_placed_among_every_card():
    engine = model(
        extra_cards=[RatedCard(oracle_id='new', name='New', colours='', rating=1700.0)],
        colour_group_minimum=1,
    )

    # above c and d, below a and b: half way up the logits 0, 1, 2, 3
    assert engine.scores(pack=['new'], pool=[])[0].score == pytest.approx(1.5)


def test_a_card_neither_the_model_nor_the_pick_order_knows_comes_last():
    scores = model().scores(pack=['ghost', 'd'], pool=[])

    assert [entry.oracle_id for entry in scores] == ['d', 'ghost']
    assert scores[1].score == -math.inf


def test_an_empty_pack_is_refused():
    with pytest.raises(ValueError, match='empty pack'):
        pick(model(), [])


def test_it_is_a_pick_engine():
    engine: PickEngine = model()

    assert pick(engine, ['a']) == 'a'


def test_layers_that_do_not_chain_are_refused():
    broken = [LAYERS[0], DenseLayer(kernel=numpy.zeros((3, 4), dtype=numpy.float32), bias=BASE, relu=False)]

    with pytest.raises(ValueError, match='Layer 1 takes'):
        model(layers=broken)


def test_a_model_not_giving_one_value_per_card_is_refused():
    short = [
        LAYERS[0],
        DenseLayer(kernel=numpy.zeros((4, 3), dtype=numpy.float32), bias=BASE[:3], relu=False),
    ]

    with pytest.raises(ValueError, match='one for each'):
        model(layers=short)


def test_the_file_reads_back_as_written(tmp_path):
    path = tmp_path / 'cube' / 'draft_model.npz'

    draft_model.write_draft_model(path=path, oracle_ids=CARDS, layers=LAYERS, version='20261111-134940')
    oracle_ids, layers, version = draft_model.load_draft_model(path)

    assert oracle_ids == CARDS
    assert version == '20261111-134940'
    assert [layer.relu for layer in layers] == [True, False]
    for read, written in zip(layers, LAYERS, strict=True):
        numpy.testing.assert_array_equal(read.kernel, written.kernel)
        numpy.testing.assert_array_equal(read.bias, written.bias)
    assert list(path.parent.iterdir()) == [path]


def test_a_missing_file_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match=r'build_draft_model\.py'):
        draft_model.load_draft_model(tmp_path / 'draft_model.npz')


def test_forward_takes_a_batch_as_rows():
    batch = numpy.stack([numpy.zeros(4), numpy.eye(4)[3]]).astype(numpy.float32)

    numpy.testing.assert_allclose(draft_model.forward(batch, LAYERS), [BASE, [3.0, 2.0, 6.0, 0.0]])


def _engine_config(tmp_path: Path, engine: str) -> Path:
    """The shipped pick_engine.toml, naming the engine and a draft model in tmp_path."""
    model_path = tmp_path / 'draft_model.npz'
    draft_model.write_draft_model(path=model_path, oracle_ids=CARDS, layers=LAYERS, version='test')
    shipped = (paths.config_folder() / 'pick_engine.toml').read_text(encoding='utf-8')
    lines = []
    for line in shipped.splitlines():
        if line.startswith('engine ='):
            line = f'engine = "{engine}"'
        elif line.startswith('draft_model ='):
            line = f"draft_model = '{model_path}'"
        lines.append(line)
    config_path = tmp_path / 'pick_engine.toml'
    config_path.write_text('\n'.join(lines), encoding='utf-8')

    return config_path


def test_the_shipped_config_picks_by_the_draft_model():
    # The parameter, not from_config(): the model file is gitignored, and this must hold on a fresh clone.
    assert pick_engine.load_parameters()['engine'] == pick_engine.DRAFT_MODEL_ENGINE


def test_the_shipped_draft_model_knows_every_card_of_the_pick_order():
    """
    What the robot will load. Both are built from one cube list, so a card the model does not know means
    one of them is stale. ``data/`` is gitignored, so this is skipped until the model is built.
    """
    model_path = paths.from_root(pick_engine.load_parameters()['draft_model'])
    if not model_path.is_file():
        pytest.skip(f'No draft model at "{model_path}". Run build_draft_model.py first.')

    engine = pick_engine.from_config()

    assert isinstance(engine, DraftModel)
    assert engine.unknown == []


def test_the_config_can_name_the_draft_model(tmp_path):
    engine = pick_engine.from_config(_engine_config(tmp_path, engine='draft_model'))

    assert isinstance(engine, DraftModel)
    # every card of the real pick order is unknown to this four-card model
    assert len(engine.unknown) == len(engine.pick_order.cards)


def test_an_engine_the_config_names_wrongly_is_refused(tmp_path):
    with pytest.raises(ValueError, match='not one of'):
        pick_engine.from_config(_engine_config(tmp_path, engine='oracle'))
