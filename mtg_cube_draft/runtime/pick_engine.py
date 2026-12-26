"""
Which card the robot takes from a pack (PLAN 2.1 and 2.2, DESIGN.md section 8).

**The interface** is :class:`PickEngine`, ``pick(pack, pool, pack_number, pick_number)``, so that
CubeCobra's draftbot (phase 4, ``runtime/draft_model.py``) can replace the first engine in one
place, :func:`from_config`, by the engine the config names. Cards go in and come out as **oracle
ids**, not names: the oracle id is what the recogniser reports with every card,
what the hash database and the spoken clips are keyed on, and it means one card whatever the
printing. Names are not unique enough across the pipeline's own sources: for the 20 double-faced
cards of the cube the recogniser says "Brazen Borrower // Petty Theft" where the cube list says
"Brazen Borrower".

**The first engine** is :class:`PickOrder`, a static pick order: the highest-rated card in the
pack, plus a small bonus for fitting the colours already drafted. Deterministic and debuggable,
and the pick can be explained in one line ("highest rated, and in its colours"), which is what
lets a table of people trust or correct it. Its table is ``configs/pick_order.csv``, one row per
card with its name, colour identity, rating and oracle id, written by
``offline/build_pick_order.py`` from CubeCobra's draft Elo until task 2.3's own ratings replace it.

The colour bonus, in the terms of the code below:

- A card's **fit** is how well its colours match the pool: 1 for a colourless card, which any deck
  plays, otherwise the share of its least-drafted colour relative to the most-drafted one. A card
  needs every one of its colours, so a gold card fits only a pool already in both.
- The **commitment** grows with the coloured cards drafted, up to ``commitment_cards`` of them, so
  the first picks go by rating alone and the robot settles into its colours as a person would.
- The score is the rating, rescaled to 0 for the table's lowest and 1 for its highest, plus
  ``colour_bonus`` times commitment times fit. Rescaling keeps the bonus a share of the table's
  range whatever scale the ratings are on: 0.1 of CubeCobra's Elo range is about 130 Elo.

Colour identity rather than the cost's colours, since it counts what a deck needs to play the
card: a dual land's colours (none in its cost), a back face's, a flashback's. A fetch land has no
identity and fits every pool, which is about right.

Board-agnostic and free of state: the draft state (phase 3) owns the pool and passes it in.
Standard library only, as everything in ``runtime/``.
"""

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from mtg_cube_draft import config, paths

_PARAMETERS_FILE = 'pick_engine.toml'

# The five colours in the order Magic writes them, which is also the order a card's colours are
# written in the table.
COLOURS = 'WUBRG'

# The table's columns, named here because both the robot (reading) and the builder on the PC
# (writing) depend on them. Looked up by name, so their order in the file is free.
NAME = 'name'
COLOUR_IDENTITY = 'colours'
RATING = 'rating'
ORACLE_ID = 'oracle_id'
_COLUMNS = (NAME, COLOUR_IDENTITY, RATING, ORACLE_ID)

# The engines configs/pick_engine.toml can name (from_config).
PICK_ORDER_ENGINE = 'pick_order'
DRAFT_MODEL_ENGINE = 'draft_model'


class PickEngine(Protocol):
    """Anything that can choose a card from a pack (PLAN 2.1)."""

    def pick(self, pack: Sequence[str], pool: Sequence[str], pack_number: int, pick_number: int) -> str:
        """
        The oracle id of the card to take.

        :param pack: the oracle ids of the cards in the pack, as read from the mat.
        :param pool: the oracle ids of the cards drafted so far, in this draft.
        :param pack_number: which pack this is, from 1.
        :param pick_number: which pick in the pack, from 1.
        """
        ...


@dataclass(frozen=True)
class RatedCard:
    """One row of the pick order."""

    oracle_id: str
    name: str
    # Letters of COLOURS, in that order; empty for a colourless card.
    colours: str
    rating: float


@dataclass(frozen=True)
class PickScore:
    """Why one card of the pack stands where it does, for the draft log and the tests."""

    oracle_id: str
    # None when the card is not in the pick order at all.
    card: RatedCard | None
    fit: float
    score: float

    @property
    def name(self) -> str:
        return self.card.name if self.card is not None else self.oracle_id


class PickOrder:
    """The static pick-order engine (PLAN 2.2). See the module's docstring for the scoring."""

    def __init__(self, cards: Iterable[RatedCard], colour_bonus: float, commitment_cards: int) -> None:
        self.cards: dict[str, RatedCard] = {}
        for card in cards:
            if card.oracle_id in self.cards:
                raise ValueError(f'The pick order lists "{card.name}" ({card.oracle_id}) twice.')
            if any(letter not in COLOURS for letter in card.colours):
                raise ValueError(f'"{card.name}" has colours "{card.colours}", not letters of {COLOURS}.')
            self.cards[card.oracle_id] = card
        if not self.cards:
            raise ValueError('The pick order is empty.')
        if colour_bonus < 0.0:
            raise ValueError(
                f'colour_bonus is a share of the rating range, not negative, got {colour_bonus}.'
            )
        if commitment_cards < 1:
            raise ValueError(f'commitment_cards counts cards, at least 1, got {commitment_cards}.')
        self.colour_bonus = float(colour_bonus)
        self.commitment_cards = int(commitment_cards)

        ratings = [card.rating for card in self.cards.values()]
        self._lowest = min(ratings)
        # A table of equal ratings has no range to rescale by; every card then scores the same.
        self._range = (max(ratings) - self._lowest) or 1.0

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> 'PickOrder':
        parameters = load_parameters(path)

        return cls(
            cards=read_pick_order(_resolve(parameters['pick_order'])),
            colour_bonus=parameters['colour_bonus'],
            commitment_cards=parameters['commitment_cards'],
        )

    def pick(self, pack: Sequence[str], pool: Sequence[str], pack_number: int, pick_number: int) -> str:
        """
        The best card in the pack. Pack and pick number play no part: what the robot should take
        depends on what it has drafted, and the pool says that directly.
        """
        if not pack:
            raise ValueError('An empty pack has nothing to pick.')

        return self.scores(pack=pack, pool=pool)[0].oracle_id

    def scores(self, pack: Sequence[str], pool: Sequence[str]) -> list[PickScore]:
        """
        Every card of the pack, best first. A card missing from the pick order comes after every
        card in it: the table is built from the cube list the recogniser knows, so a missing card
        means a stale table, and guessing its worth is not this engine's job.
        """
        affinity, commitment = self.commitment(pool)
        scores = []
        for oracle_id in pack:
            card = self.cards.get(oracle_id)
            if card is None:
                scores.append(PickScore(oracle_id=oracle_id, card=None, fit=0.0, score=0.0))
                continue
            fit = _fit(colours=card.colours, affinity=affinity)
            rating = (card.rating - self._lowest) / self._range
            scores.append(
                PickScore(
                    oracle_id=oracle_id,
                    card=card,
                    fit=fit,
                    score=rating + self.colour_bonus * commitment * fit,
                )
            )

        # The oracle id last only breaks exact ties, so that the order the recogniser happened to
        # list the pack in never changes the pick.
        return sorted(scores, key=lambda entry: (entry.card is None, -entry.score, entry.oracle_id))

    def commitment(self, pool: Sequence[str]) -> tuple[dict[str, float], float]:
        """
        Each colour's share of the pool relative to the most-drafted colour, and how committed
        the pool is overall, from 0 for no coloured card to 1 at ``commitment_cards`` of them.
        A pool card missing from the pick order has no known colours and counts for nothing.
        """
        counts = dict.fromkeys(COLOURS, 0)
        coloured = 0
        for oracle_id in pool:
            card = self.cards.get(oracle_id)
            if card is None or not card.colours:
                continue
            coloured += 1
            for colour in card.colours:
                counts[colour] += 1

        most = max(counts.values())
        affinity = {colour: count / most if most else 0.0 for colour, count in counts.items()}

        return affinity, min(1.0, coloured / self.commitment_cards)


def from_config(path: str | Path | None = None) -> PickEngine:
    """
    The engine ``configs/pick_engine.toml`` names, so that switching engines (PLAN 4.3) is a config
    value rather than a code change on the robot.
    """
    parameters = load_parameters(path)
    engine = parameters['engine']
    if engine == PICK_ORDER_ENGINE:
        return PickOrder.from_config(path)
    if engine == DRAFT_MODEL_ENGINE:
        # Imported here rather than at the top, since draft_model builds on this module.
        from mtg_cube_draft.runtime.draft_model import DraftModel

        return DraftModel.from_config(path)

    raise ValueError(f'engine "{engine}" is not one of "{PICK_ORDER_ENGINE}" or "{DRAFT_MODEL_ENGINE}".')


def high_value_cards(path: str | Path | None = None) -> frozenset[str]:
    """
    The oracle ids of the cards rated ``high_value_rating`` or more, whose pick the robot announces
    with a sound (DESIGN.md section 7). By the pick order's rating whichever engine picks: the draft
    model's score of a card moves with the pool, and what is a great card does not.
    """
    parameters = load_parameters(path)
    threshold = parameters['high_value_rating']

    return frozenset(
        card.oracle_id
        for card in read_pick_order(_resolve(parameters['pick_order']))
        if card.rating >= threshold
    )


def read_pick_order(path: str | Path) -> list[RatedCard]:
    """The rows of a pick-order CSV, as :func:`write_pick_order` writes it or a person edits it."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f'Pick order not found: "{path}". Run offline/build_pick_order.py on the PC, which writes '
            f"it from the cube list and CubeCobra's Elo, and commit it."
        )

    with open(path, encoding='utf-8', newline='') as table_file:
        reader = csv.DictReader(table_file)
        missing = [column for column in _COLUMNS if column not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'The pick order at "{path}" has no {missing} column.')

        cards = []
        for row in reader:
            try:
                rating = float(row[RATING])
            except ValueError:
                raise ValueError(
                    f'"{row[NAME]}" in "{path}", line {reader.line_num}: the rating "{row[RATING]}" is not '
                    f'a number.'
                ) from None
            if not math.isfinite(rating):
                raise ValueError(
                    f'"{row[NAME]}" in "{path}", line {reader.line_num}: the rating is {rating}.'
                )
            if not row[ORACLE_ID].strip():
                # the recogniser reports cards by oracle id, so a row without one is never picked
                raise ValueError(f'"{row[NAME]}" in "{path}", line {reader.line_num}: no oracle id.')
            try:
                colours = colour_letters(row[COLOUR_IDENTITY])
            except ValueError as error:
                raise ValueError(f'"{row[NAME]}" in "{path}", line {reader.line_num}: {error}') from None
            cards.append(
                RatedCard(
                    oracle_id=row[ORACLE_ID].strip(), name=row[NAME].strip(), colours=colours, rating=rating
                )
            )

    return cards


def write_pick_order(path: str | Path, cards: Iterable[RatedCard]) -> None:
    """Write a pick-order CSV, best-rated first so that the file reads as the pick order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(cards, key=lambda card: (-card.rating, card.name))
    # lineterminator '\n' keeps the committed file the same on every platform; the csv module's
    # default is '\r\n'.
    with open(path, 'w', encoding='utf-8', newline='') as table_file:
        writer = csv.writer(table_file, lineterminator='\n')
        writer.writerow([NAME, COLOUR_IDENTITY, RATING, ORACLE_ID])
        for card in ordered:
            # '.10g' writes 2026.0 as 2026 and keeps every digit of any rating a person would type
            writer.writerow([card.name, card.colours, f'{card.rating:.10g}', card.oracle_id])


def colour_letters(colours: Iterable[str]) -> str:
    """Colours as the table writes them: upper case, in WUBRG order, each once. Accepts "ur" or ['R', 'U']."""
    letters = {str(letter).strip().upper() for letter in colours} - {''}
    unknown = letters - set(COLOURS)
    if unknown:
        raise ValueError(f'Colours are letters of {COLOURS}, got {sorted(unknown)}.')

    return ''.join(colour for colour in COLOURS if colour in letters)


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The engine's parameters, by default from ``configs/pick_engine.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _fit(colours: str, affinity: dict[str, float]) -> float:
    if not colours:
        return 1.0

    return min(affinity[colour] for colour in colours)


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
