"""
CubeCobra's draftbot as a pick engine (PLAN 4.2, DESIGN.md section 8).

**What it runs.** CubeCobra's bots pick with a neural network: an encoder takes the pool as a multi-hot
vector over the cards it knows, and a draft decoder turns that into one logit per card; the pick is the
pack's card with the highest logit. Both are a few dense layers with ReLU between them, so the forward
pass is a handful of numpy matrix products, and nothing beyond numpy runs on the robot.

**Cut down to the cube.** The pack and the pool only ever hold cube cards, so the model is kept only for
them: the rows of the first layer and the columns of the last layer that belong to the cube's cards, a
few MB in place of CubeCobra's 160. That gives exactly the logits the whole model gives for those cards.
``offline/build_draft_model.py`` downloads the model on the PC, checks it against CubeCobra's own
reference outputs and writes the cut-down file, ``data/cube/draft_model.npz``, which is copied to the
robot like the hash database. Its format is written and read here, so the two halves cannot drift.

**A card the model does not know** (a new card, after the cube rotates and before the file is rebuilt
from a model trained on it) is scored from its rating in the pick order, mapped onto the model's scale
for this pool by its percentile among the known cards of its colours (:meth:`DraftModel.scores`). Elo
and the logit are on different scales, and the logit moves with the pool, mostly by colour, so a
percentile over the whole cube would place the card by rating alone; within its colours it follows the
pool too. In simulated drafts, with a known card pretended unknown, the pick stayed the model's own 94%
of the time this way, 88% with the card ranked last, as CubeCobra ranks a card it does not know.

Pack and pick number play no part, as in :class:`~mtg_cube_draft.runtime.pick_engine.PickOrder`: the
model's only input is the pool. Board-agnostic and free of state; numpy and the standard library only,
as everything in ``runtime/``.
"""

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy

from mtg_cube_draft import paths
from mtg_cube_draft.runtime import pick_engine
from mtg_cube_draft.runtime.pick_engine import PickOrder

# The file's keys, written by write_draft_model and read by load_draft_model.
_ORACLE_IDS = 'oracle_ids'
_VERSION = 'version'
_RELU = 'relu'
_KERNEL = 'kernel_{}'
_BIAS = 'bias_{}'


@dataclass(frozen=True)
class DenseLayer:
    """One layer of the network: ``x @ kernel + bias``, then ReLU if ``relu``."""

    kernel: numpy.ndarray
    bias: numpy.ndarray
    relu: bool


@dataclass(frozen=True)
class ModelScore:
    """Why one card of the pack stands where it does, for the draft log and the tests."""

    oracle_id: str
    # The model's logit, or for a card it does not know, the logit its rating maps to; -inf for a card
    # neither the model nor the pick order knows.
    score: float
    # False when the score comes from the pick order's rating rather than from the model.
    known: bool


class DraftModel:
    """CubeCobra's draft model as a :class:`~mtg_cube_draft.runtime.pick_engine.PickEngine`."""

    def __init__(
        self,
        oracle_ids: Sequence[str],
        layers: Sequence[DenseLayer],
        version: str,
        pick_order: PickOrder,
        colour_group_minimum: int,
    ) -> None:
        _check_shapes(oracle_ids=oracle_ids, layers=layers)
        if colour_group_minimum < 1:
            raise ValueError(f'colour_group_minimum counts cards, at least 1, got {colour_group_minimum}.')
        self.oracle_ids = [str(oracle_id) for oracle_id in oracle_ids]
        self.index = {oracle_id: position for position, oracle_id in enumerate(self.oracle_ids)}
        self.layers = list(layers)
        self.version = version
        self.pick_order = pick_order
        self.colour_group_minimum = int(colour_group_minimum)
        # The pick order's cards the model does not know, which get their score from their rating.
        self.unknown = sorted(oracle_id for oracle_id in pick_order.cards if oracle_id not in self.index)
        # The known cards a rating is placed among, by colour identity, built as they are needed.
        self._groups: dict[str, tuple[numpy.ndarray, numpy.ndarray]] = {}

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> 'DraftModel':
        parameters = pick_engine.load_parameters(path)
        oracle_ids, layers, version = load_draft_model(_resolve(parameters['draft_model']))

        return cls(
            oracle_ids=oracle_ids,
            layers=layers,
            version=version,
            pick_order=PickOrder.from_config(path),
            colour_group_minimum=parameters['colour_group_minimum'],
        )

    def pick(self, pack: Sequence[str], pool: Sequence[str], pack_number: int, pick_number: int) -> str:
        """The pack's card with the highest logit. Pack and pick number play no part (module docstring)."""
        if not pack:
            raise ValueError('An empty pack has nothing to pick.')

        return self.scores(pack=pack, pool=pool)[0].oracle_id

    def scores(self, pack: Sequence[str], pool: Sequence[str]) -> list[ModelScore]:
        """
        Every card of the pack, best first. A card the model does not know is scored from its rating in
        the pick order (module docstring); one the pick order does not know either comes last, since both
        are built from the cube list and such a card means both are stale.
        """
        logits = self.logits(pool)
        scores = []
        for oracle_id in pack:
            position = self.index.get(oracle_id)
            if position is not None:
                scores.append(ModelScore(oracle_id=oracle_id, score=float(logits[position]), known=True))
            else:
                scores.append(
                    ModelScore(
                        oracle_id=oracle_id, score=self._score_from_rating(oracle_id, logits), known=False
                    )
                )

        # The oracle id last only breaks exact ties, so that the order the recogniser happened to list the
        # pack in never changes the pick.
        return sorted(scores, key=lambda entry: (-entry.score, entry.oracle_id))

    def logits(self, pool: Sequence[str]) -> numpy.ndarray:
        """The model's logit for every card it knows, in the order of ``oracle_ids``, given the pool."""
        values = numpy.zeros(len(self.oracle_ids), dtype=numpy.float32)
        # A pool card the model does not know has no input to set, the same as CubeCobra leaves it out.
        drafted = [self.index[oracle_id] for oracle_id in pool if oracle_id in self.index]
        values[drafted] = 1.0

        return forward(values, self.layers)

    def _score_from_rating(self, oracle_id: str, logits: numpy.ndarray) -> float:
        """The logit at the card's rating percentile among the known cards of its colours, for this pool."""
        card = self.pick_order.cards.get(oracle_id)
        if card is None:
            return -math.inf
        members, ratings = self._group(card.colours)
        if members.size == 0:
            return -math.inf

        # Ties count half, so a card rated the same as every member lands in the middle, not at an end.
        share = (numpy.sum(ratings < card.rating) + 0.5 * numpy.sum(ratings == card.rating)) / ratings.size

        return float(numpy.quantile(logits[members], share))

    def _group(self, colours: str) -> tuple[numpy.ndarray, numpy.ndarray]:
        """
        The known, rated cards a rating with these colours is placed among, and their ratings: those of
        the same colour identity, or when fewer than ``colour_group_minimum`` (a colour pair has a handful
        of cards in a cube), those sharing a colour with it, or for a colourless card, every card.
        """
        if colours not in self._groups:
            rated = [
                (self.index[oracle_id], card)
                for oracle_id, card in self.pick_order.cards.items()
                if oracle_id in self.index
            ]
            group = [(position, card) for position, card in rated if card.colours == colours]
            if len(group) < self.colour_group_minimum:
                group = [(position, card) for position, card in rated if set(card.colours) & set(colours)]
                if not colours or not group:
                    group = rated
            self._groups[colours] = (
                numpy.array([position for position, _ in group], dtype=numpy.int64),
                numpy.array([card.rating for _, card in group], dtype=numpy.float64),
            )

        return self._groups[colours]


def forward(values: numpy.ndarray, layers: Sequence[DenseLayer]) -> numpy.ndarray:
    """The network's output for one input vector, or for a batch of them as rows."""
    for layer in layers:
        values = values @ layer.kernel + layer.bias
        if layer.relu:
            values = numpy.maximum(values, 0.0)

    return values


def write_draft_model(
    path: str | Path, oracle_ids: Sequence[str], layers: Sequence[DenseLayer], version: str
) -> None:
    """Write the cut-down model, replacing the file only once the new one is whole."""
    _check_shapes(oracle_ids=oracle_ids, layers=layers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        _ORACLE_IDS: numpy.array([str(oracle_id) for oracle_id in oracle_ids]),
        _VERSION: numpy.array(version),
        _RELU: numpy.array([layer.relu for layer in layers], dtype=bool),
    }
    for number, layer in enumerate(layers):
        arrays[_KERNEL.format(number)] = numpy.asarray(layer.kernel, dtype=numpy.float32)
        arrays[_BIAS.format(number)] = numpy.asarray(layer.bias, dtype=numpy.float32)

    # Through an open file, since numpy.savez adds '.npz' to a name that lacks it, which '.part' does. And
    # os.replace is atomic on Windows and POSIX alike, so a run that stops leaves the old file or the new.
    temporary_path = path.with_name(f'{path.name}.part')
    with open(temporary_path, 'wb') as model_file:
        numpy.savez(model_file, **arrays)
    os.replace(temporary_path, path)


def load_draft_model(path: str | Path) -> tuple[list[str], list[DenseLayer], str]:
    """The cube's oracle ids, the layers and CubeCobra's version name, as write_draft_model wrote them."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Draft model not found: "{path}". Run offline/build_draft_model.py on the PC, which writes it '
            f"from CubeCobra's model, and copy it to the robot as the hash database is."
        )

    # allow_pickle=False: the file holds only numbers and strings, and nothing in it should run code.
    with numpy.load(path, allow_pickle=False) as data:
        relu = [bool(flag) for flag in data[_RELU]]
        layers = [
            DenseLayer(kernel=data[_KERNEL.format(number)], bias=data[_BIAS.format(number)], relu=flag)
            for number, flag in enumerate(relu)
        ]
        oracle_ids = [str(oracle_id) for oracle_id in data[_ORACLE_IDS]]
        version = str(data[_VERSION])
    _check_shapes(oracle_ids=oracle_ids, layers=layers)

    return oracle_ids, layers, version


def _check_shapes(oracle_ids: Sequence[str], layers: Sequence[DenseLayer]) -> None:
    """The layers chain, and take in and give out one value per card."""
    if not layers:
        raise ValueError('The draft model has no layers.')
    if len(set(oracle_ids)) != len(oracle_ids):
        raise ValueError('The draft model lists a card twice.')
    width = len(oracle_ids)
    for number, layer in enumerate(layers):
        if layer.kernel.ndim != 2 or layer.kernel.shape[0] != width:
            raise ValueError(f'Layer {number} takes {layer.kernel.shape[:1]} values, not {width}.')
        width = layer.kernel.shape[1]
        if layer.bias.shape != (width,):
            raise ValueError(f'Layer {number} has a bias of shape {layer.bias.shape}, not ({width},).')
    if width != len(oracle_ids):
        raise ValueError(
            f'The draft model gives {width} values, not one for each of its {len(oracle_ids)} cards.'
        )


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
