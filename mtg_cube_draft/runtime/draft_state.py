"""
The draft as the robot has seen it (PLAN 3.1 to 3.3; DESIGN.md section 9): what it has drafted,
the pack and pick it is on, and every pack it has seen, by its cards, so that what does not add
up is noticed rather than assumed away.

**The count** places a look. Everybody at the table picks at once, so each pack that reaches the
robot has one card fewer than the one before, and a new round of packs starts full. Against the
pack seen last, a look with the same number of cards is that pack again; one card fewer, the next
pick; a full pack after a round's last card, the next round. The pick number follows from the
count: a round starts at ``pack_size`` cards, and each pick has one fewer.

**The cards** say which pack it is. The cube is singleton, so two looks sharing a card are the
same pack, and with the number of players known the robot knows which pack is due: one new to it
in a round's first lap, then the pack it had ``players`` picks before, back with ``players``
fewer cards and its own pick from it gone. The cards also tell apart what the count alone cannot:
the pack in front of the robot one card short, its pick gone, is LOOK tapped again after the pick
was taken out (``Position.taken``), not the next pick. With one player (Marco's test of taking a
pack down one card at a time) it is the next pick, unless the robot made no pick from it: then the
card gone is not its own, a doubt as it is with more players.

**A pack looked at again** (a card fixed after it could not be read, or LOOK tapped twice) has its
pick made again, from the same pool, replacing the one before: one pack never gives two cards. A
pick joins the pool when the next pack is seen, so a look of the same pack that could not pick (a
card it cannot read) leaves the pack with no pick, as the panel says.

**What does not add up is a doubt** (``Doubt``): a count other than the one due (more cards than
the same pack had included), a card already drafted or seen in another pack, a card the pack did
not have when last seen (looked at again, its pick taken out, or back), a pack back after a
number of picks other than the players, or one not back when due. A card swapped into the pack
on the mat looks like a name misread before and read right now: both are a doubt, the second
confirmed by looking again. A doubted look is not placed:
nothing changes and the robot does not pick, so that the table can check and put it right. The
same doubt on the next look means the table found nothing to put right: it is confirmed, the look
is placed all the same, and the robot picks. So a misread never reaches the pool unseen, and the
table is never stuck. A doubt is shown, never acted on (no card is dropped from a pack for it),
since a conflict proves a misread somewhere but not on which side (Marco, 2026-12-20).

**A look can be taken back** (``undo``, PLAN 3.4): the draft goes back to as it was before the
last look placed, for one the robot went on with wrongly, a doubt confirmed by mistake say. It is
noticed as the pick is said, with the pack still on the mat, so the table puts it right and looks
again; taken back again, the look before goes too (Marco, 2026-12-20).

**A draft is kept on disk** (PLAN 3.5, ``runtime/draft_log.py``) as ``to_dict`` writes it, the
looks UNDO can take back included, and read back with ``from_dict``, so that it goes on after a
crash as it was, not as the looks replayed through a library fixed since would place it.

Cards are oracle ids, as everywhere the pick engine is concerned (``runtime/pick_engine.py``).
Board-agnostic: the Jetson's drafting keeps one for as long as the drafting sub-mode is on, and a
new one, an empty draft, each time it is entered and when NEW DRAFT is asked for (Marco,
2026-12-20), until PLAN 3.5 keeps the draft on disk. Standard library only, as everything in
``runtime/``.
"""

import copy
import dataclasses
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths

_PARAMETERS_FILE = 'draft_state.toml'

# The most players that can be set. A 540-card cube in 45-card pools seats 12; the rest is room for
# a larger cube.
MAX_PLAYERS = 16

# What a doubt is about, the most telling first: a card in question can be outlined on the panel,
# so it leads; a wrong count says least about what to look at.
DOUBT_DRAFTED = 'drafted'
DOUBT_ELSEWHERE = 'elsewhere'
DOUBT_NOT_IN_PACK = 'not in pack'
DOUBT_PLAYERS = 'players'
DOUBT_NOT_BACK = 'not back'
DOUBT_COUNT = 'count'
_DOUBT_ORDER = (DOUBT_DRAFTED, DOUBT_ELSEWHERE, DOUBT_NOT_IN_PACK, DOUBT_PLAYERS, DOUBT_NOT_BACK, DOUBT_COUNT)

# How a look is placed.
_AGAIN = 'again'
_TAKEN = 'taken'
_NEXT = 'next'
_NEW_ROUND = 'new round'

# What to_dict writes, and from_dict reads back: a new number whenever that changes, so that a draft
# kept by another version is started afresh rather than misread.
_FORMAT = 1


@dataclass(frozen=True)
class Doubt:
    """What does not add up in a look, for the table to check before the robot picks."""

    # Every DOUBT_* the look raised, the most telling first.
    kinds: tuple[str, ...]
    # One short sentence for each, for the panel.
    text: str
    # The cards in question (oracle ids), for the panel to outline: none when what is wrong is a
    # card that is not there.
    suspects: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Position:
    """Where a look falls in the draft."""

    pack_number: int
    pick_number: int
    # The same pack as the look before: its pick is made again.
    again: bool
    # The cards drafted before this pack, in pick order: what the pick engine weighs the pack against.
    pool: tuple[str, ...]
    # The robot's pick from this pack (an oracle id), already taken out of it: nothing to pick.
    taken: str | None = None
    # What did not add up. Not confirmed, the look is not placed: the numbers above are where it
    # would fall, nothing has changed and there is nothing to pick.
    doubt: Doubt | None = None
    # The doubt was the look before's too, so the table found nothing to put right: placed all the same.
    confirmed: bool = False

    @property
    def placed(self) -> bool:
        return self.doubt is None or self.confirmed

    @property
    def to_pick(self) -> bool:
        """Whether the robot picks from this look, with ``DraftState.choose`` after it."""
        return self.placed and self.taken is None


@dataclass
class _Sighting:
    """One pack as the robot had it at one pick."""

    # Which physical pack: the same for every sighting of it.
    pack: int
    round: int
    pick_number: int
    # Its cards then, before the robot's pick: those read and how many more.
    count: int
    cards: set[str]
    unread: int
    pick: str | None = None


@dataclass(frozen=True)
class _Judgement:
    placement: str
    # The physical pack the look is, None for one new to the robot.
    pack: int | None
    doubt: Doubt | None
    # The players a pack back after some number of picks says there are.
    players: int | None


class DraftState:
    def __init__(self, pack_size: int, players: int | None = None, rounds: int = 3):
        """
        :param pack_size: the cards in a full pack, where a round of packs starts.
        :param players: at the table, the robot included. None for not known: the first pack back
            then says how many.
        :param rounds: of packs, each player opening one in each: what ``finished`` goes by.
        """
        if pack_size < 1:
            raise ValueError(f'A pack has at least one card, got pack_size {pack_size}.')
        if rounds < 1:
            raise ValueError(f'A draft has at least one round, got rounds {rounds}.')
        self.pack_size = pack_size
        self.rounds = rounds
        self.players: int | None = None
        # The last number known, for one more or fewer while it is not known.
        self._players_known = 1
        if players is not None:
            self.set_players(players)
        self.pool: list[str] = []
        self.pack_number = 0
        # Packs that went by with no pick, so a card the table took for the robot is not in the pool.
        self.unpicked = 0
        self._round_size = pack_size
        self._sightings: list[_Sighting] = []
        # Every card read, by the physical pack it was in: the cube is singleton, so it has one.
        self._pack_of: dict[str, int] = {}
        self._packs = 0
        # The last look's doubt, until a look is placed: the same doubt again confirms it.
        self._doubt: Doubt | None = None
        # Whether choose applies: the last look was placed with a pick to make.
        self._choosing = False
        # For each look placed, latest last: the state before it and where it fell, for undo.
        self._history: list[tuple[dict[str, Any], Position]] = []

    @classmethod
    def from_config(cls, path: str | Path | None = None, players: int | None = None) -> 'DraftState':
        """:param players: in place of the config's, such as the number the table set last."""
        parameters = load_parameters(path)

        return cls(
            pack_size=parameters['pack_size'],
            players=players or parameters['players'],
            rounds=parameters['rounds'],
        )

    def set_players(self, players: int) -> None:
        if not 1 <= players <= MAX_PLAYERS:
            raise ValueError(f'The players go from 1 to {MAX_PLAYERS}, got {players}.')
        self.players = self._players_known = players

    def change_players(self, change: int) -> int:
        """One player more or fewer (the panel's + and -), kept from 1 to ``MAX_PLAYERS``; while the
        number is not known, from the last one that was. The number now."""
        base = self.players if self.players is not None else self._players_known
        self.set_players(min(MAX_PLAYERS, max(1, base + change)))

        return self.players

    @property
    def started(self) -> bool:
        """Whether a look has been placed in this draft."""
        return bool(self._sightings)

    @property
    def finished(self) -> bool:
        """Whether the robot has had its last pick: the last round's pack placed at its last card."""
        return self.pack_number >= self.rounds and bool(self._sightings) and self._sightings[-1].count == 1

    @property
    def pick_number(self) -> int | None:
        """The pick the pack last placed was at."""
        return self._sightings[-1].pick_number if self._sightings else None

    @property
    def count(self) -> int | None:
        """The cards in the pack last placed, before the robot's pick."""
        return self._sightings[-1].count if self._sightings else None

    @property
    def pick(self) -> str | None:
        """The pick made from the pack last placed: it joins the pool when the next pack is seen."""
        return self._sightings[-1].pick if self._sightings else None

    @property
    def drafted(self) -> list[str]:
        """The pool and the pick from the pack on the mat: every card the robot has or is taking."""
        return [*self.pool, self.pick] if self.pick is not None else list(self.pool)

    def see(self, cards: Sequence[str] = (), unread: int = 0) -> Position:
        """
        A look: the cards read on the mat (oracle ids) and how many more it could not read. Where
        it falls in the draft, or what does not add up about it. Only for a look that saw the whole
        mat, since a card past the frame's edge is not counted at all.
        """
        read = list(cards)
        count = len(read) + unread
        if unread < 0 or count < 1:
            raise ValueError(
                f'A pack on the mat has at least one card, got {len(read)} read and {unread} not.'
            )

        judgement = self._judge(read=read, count=count)
        doubt = judgement.doubt
        if doubt is not None and doubt != self._doubt:
            self._doubt = doubt
            self._choosing = False
            pack_number, pick_number = self._numbers(placement=judgement.placement, count=count)
            return Position(
                pack_number=pack_number,
                pick_number=pick_number,
                again=judgement.placement in (_AGAIN, _TAKEN),
                pool=tuple(self.pool),
                doubt=doubt,
            )

        before = copy.deepcopy(self._fields())
        self._doubt = None
        if judgement.players is not None:
            self.set_players(judgement.players)
        if doubt is not None and DOUBT_NOT_BACK in doubt.kinds:
            # more players than were set: the pack due back says how many when it comes
            self.players = None
        position = self._place(placement=judgement.placement, pack=judgement.pack, read=read, unread=unread)
        position = replace(position, doubt=doubt, confirmed=doubt is not None)
        self._history.append((before, position))

        return position

    def undo(self) -> Position | None:
        """
        Takes back the last look placed (PLAN 3.4): the draft as it was before it, so the pick made
        from it is gone and the pick before is out of the pool again; the players too, if it set
        them. The next look is judged afresh, never as the confirmation of a doubt, and there is
        nothing to choose until then. Where the look taken back fell, None when no look is left.
        """
        if not self._history:
            return None
        before, position = self._history.pop()
        vars(self).update(before)
        self._doubt = None
        self._choosing = False

        return position

    def to_dict(self) -> dict[str, Any]:
        """The whole draft as JSON can hold it, the looks UNDO can take back included (PLAN 3.5)."""
        return {
            'format': _FORMAT,
            **_encode_fields(self._fields()),
            'history': [
                {'before': _encode_fields(before), 'position': _encode_position(position)}
                for before, position in self._history
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'DraftState':
        """A draft as ``to_dict`` wrote it. ValueError for one written in another format, or not whole."""
        if not isinstance(data, dict) or data.get('format') != _FORMAT:
            found = data.get('format') if isinstance(data, dict) else type(data).__name__
            raise ValueError(f'A draft kept in format {found}, not {_FORMAT}.')
        draft = cls.__new__(cls)
        try:
            vars(draft).update(_decode_fields(data))
            draft._history = [
                (_decode_fields(entry['before']), _decode_position(entry['position']))
                for entry in data['history']
            ]
        except (KeyError, TypeError) as error:
            missing = f'{type(error).__name__} {error}'
            raise ValueError(f'A draft kept without all of its parts: {missing}') from error

        return draft

    def choose(self, oracle_id: str | None) -> None:
        """The pick made from the pack last placed, None for none: it replaces the pack's pick before."""
        if not self._choosing:
            raise ValueError('No pack to pick from: the last look was not placed with a pick to make.')
        self._sightings[-1].pick = oracle_id

    def expected_cards(self) -> frozenset[str]:
        """
        The cards the next look can hold if it is the pack due or the one on the mat again, as far
        as they were read: empty when the next pack is new to the robot, or nothing is known. For
        the recogniser's second chance at a card it could not read (PLAN 3.3).
        """
        if not self._sightings:
            return frozenset()
        current = self._sightings[-1]
        cards = set(current.cards)
        due = self._due(current)
        if due is not None:
            cards |= due.cards - {due.pick}

        return frozenset(cards - set(self.pool))

    def _judge(self, read: list[str], count: int) -> _Judgement:
        """How the look would be placed, and what does not add up about it."""
        current = self._sightings[-1] if self._sightings else None
        # Which pack it is: the one most of its cards seen before were in, unless more of them are
        # new to the robot, beyond the cards it could not read in that pack then. One shared card
        # is the same pack, but the majority outvotes a misread either way.
        packs = Counter(self._pack_of[card] for card in read if card in self._pack_of)
        new = sum(1 for card in read if card not in self._pack_of)
        known = None
        if packs:
            candidate, shared = packs.most_common(1)[0]
            if shared >= new - self._last_sighting(candidate).unread:
                known = candidate
        doubts: list[tuple[str, str, frozenset[str]]] = []
        players = None
        reference = None  # the sighting of this pack whose cards the look's have to be among

        if current is None:
            placement, pack = _NEW_ROUND, None
            if count != self.pack_size:
                doubts.append(
                    (DOUBT_COUNT, f'I count {_cards(count)}, a new pack has {self.pack_size}.', frozenset())
                )
        else:
            if known is not None:
                same = known == current.pack
            elif read and current.cards:
                same = False  # cards read, none seen before: a pack new to the robot
            else:
                same = count == current.count  # nothing to tell it by but the count
            if same and (self.players != 1 or count >= current.count):
                placement, pack, reference = _AGAIN, current.pack, current
                if count > current.count:
                    # a card added, or one the look before did not see at all (not even unread)
                    expected = f'I count {_cards(count)}, I expected {current.count}.'
                    doubts.append((DOUBT_COUNT, expected, frozenset()))
                elif count < current.count:
                    if count == current.count - 1 and current.pick is not None and current.pick not in read:
                        placement = _TAKEN
                    else:
                        expected = f'I count {_cards(count)}, I expected {current.count}.'
                        doubts.append((DOUBT_COUNT, expected, frozenset()))
            elif count > current.count or current.count == 1:
                placement, pack = _NEW_ROUND, None
                if current.count > 1:
                    expected = f'I count {_cards(count)}, I expected {current.count - 1}.'
                    doubts.append((DOUBT_COUNT, expected, frozenset()))
                elif count != self.pack_size:
                    expected = f'I count {_cards(count)}, a new pack has {self.pack_size}.'
                    doubts.append((DOUBT_COUNT, expected, frozenset()))
            else:
                placement, pack = _NEXT, known
                if count != current.count - 1:
                    expected = f'I count {_cards(count)}, I expected {current.count - 1}.'
                    doubts.append((DOUBT_COUNT, expected, frozenset()))
                elif same and current.pick is None:
                    # one player, and no pick from the pack on the mat (it could not read a card): the
                    # card gone is not the robot's, so the table has to say it went on. Unchecked, it
                    # went to the next pick and lost this one (Marco at the robot, 2026-12-20)
                    expected = f'I count {_cards(count)}, I expected {current.count}.'
                    doubts.append((DOUBT_COUNT, expected, frozenset()))
                due = self._due(current)
                if known is not None and (due is None or known != due.pack):
                    seen = self._last_sighting(known)
                    after = current.pick_number + 1 - seen.pick_number
                    if seen.round != current.round or after < 1:
                        pack = None  # a pack that cannot come back: its cards are in question below
                    elif self.players is None:
                        players = after
                    else:
                        players = after
                        back = f'This pack came back after {after} picks, not {self.players}.'
                        doubts.append((DOUBT_PLAYERS, back, frozenset()))
                elif known is None and due is not None and due.cards:
                    late = (
                        f'I expected the pack from pick {due.pick_number} back, with {self.players} players.'
                    )
                    doubts.append((DOUBT_NOT_BACK, late, frozenset()))
                if due is not None and known == due.pack:
                    reference = due

        before = set(self.pool)
        if placement in (_NEXT, _NEW_ROUND) and current is not None and current.pick is not None:
            before.add(current.pick)  # it joins the pool as this look is placed
        drafted = frozenset(card for card in read if card in before)
        if drafted:
            doubts.append((DOUBT_DRAFTED, _red(drafted, 'already in my pool', present=True), drafted))
        elsewhere = frozenset(
            card for card in read if card not in drafted and self._pack_of.get(card, pack) != pack
        )
        if elsewhere:
            doubts.append((DOUBT_ELSEWHERE, _red(elsewhere, 'in another pack'), elsewhere))
        if reference is not None:
            # a card of the pack's own from before the reference (taken by another player since) is
            # as out of place as a new one; one drafted or from another pack is said as such above
            unseen = frozenset(card for card in read if card not in reference.cards | drafted | elsewhere)
            if len(unseen) > reference.unread:  # beyond the cards it could not read then
                missing = _red(unseen, f'not in this pack at pick {reference.pick_number}')
                doubts.append((DOUBT_NOT_IN_PACK, missing, unseen))

        doubt = None
        if doubts:
            doubts.sort(key=lambda found: _DOUBT_ORDER.index(found[0]))
            doubt = Doubt(
                kinds=tuple(kind for kind, _, _ in doubts),
                text=' '.join(text for _, text, _ in doubts),
                suspects=frozenset().union(*(suspects for _, _, suspects in doubts)),
            )

        return _Judgement(placement=placement, pack=pack, doubt=doubt, players=players)

    def _due(self, current: _Sighting) -> _Sighting | None:
        """The sighting of the pack due back at the next pick: None in a round's first lap, or with
        the players not known. With one player it is the pack on the mat, one card down."""
        if self.players is None:
            return None
        pick_number = current.pick_number + 1 - self.players
        if pick_number < 1:
            return None

        return next(
            (
                sighting
                for sighting in reversed(self._sightings)
                if sighting.round == current.round and sighting.pick_number == pick_number
            ),
            None,
        )

    def _fields(self) -> dict[str, Any]:
        """Everything the draft is, but the looks UNDO can take back: what one of them restores."""
        return {name: value for name, value in vars(self).items() if name != '_history'}

    def _last_sighting(self, pack: int) -> _Sighting:
        return next(sighting for sighting in reversed(self._sightings) if sighting.pack == pack)

    def _numbers(self, placement: str, count: int) -> tuple[int, int]:
        """The pack and pick number a look would have, without placing it."""
        if placement == _NEW_ROUND:
            return self.pack_number + 1, max(self.pack_size, count) - count + 1
        if placement == _TAKEN:
            return self.pack_number, self._sightings[-1].pick_number

        return self.pack_number, max(self._round_size, count) - count + 1

    def _place(self, placement: str, pack: int | None, read: list[str], unread: int) -> Position:
        count = len(read) + unread
        if placement in (_AGAIN, _TAKEN):
            current = self._sightings[-1]
            if placement == _TAKEN:
                current.cards |= set(read)
            else:
                if unread == 0:
                    # a look that read every card is the pack as it is: a name an earlier look
                    # misread goes, so that the real card turning up elsewhere is no doubt
                    for card in current.cards - set(read):
                        if self._pack_of.get(card) == current.pack and card != current.pick:
                            del self._pack_of[card]
                    current.cards = set(read)
                else:
                    current.cards |= set(read)
                current.count, current.unread = count, unread
                self._round_size = max(self._round_size, count)
                current.pick_number = self._round_size - count + 1
            self._remember(read=read, pack=current.pack)
            self._choosing = placement == _AGAIN
            return Position(
                pack_number=self.pack_number,
                pick_number=current.pick_number,
                again=True,
                pool=tuple(self.pool),
                taken=current.pick if placement == _TAKEN else None,
            )

        self._pass_on()
        if placement == _NEW_ROUND:
            self.pack_number += 1
            self._round_size = max(self.pack_size, count)
        if pack is None:
            pack, self._packs = self._packs, self._packs + 1
        sighting = _Sighting(
            pack=pack,
            round=self.pack_number,
            pick_number=self._round_size - count + 1,
            count=count,
            cards=set(read),
            unread=unread,
        )
        self._sightings.append(sighting)
        self._remember(read=read, pack=pack)
        self._choosing = True

        return Position(
            pack_number=self.pack_number, pick_number=sighting.pick_number, again=False, pool=tuple(self.pool)
        )

    def _remember(self, read: list[str], pack: int) -> None:
        """The pack each card was in, the latest sighting's where a confirmed doubt said otherwise."""
        for card in read:
            self._pack_of[card] = pack

    def _pass_on(self) -> None:
        """The pack before has gone on: its pick, if it had one, was taken out for the robot."""
        if not self._sightings:
            return
        pick = self._sightings[-1].pick
        if pick is not None:
            self.pool.append(pick)
        else:
            self.unpicked += 1


# Every field of a draft but its history, as format 1 has them: one more, or one fewer, is a new format.
_FIELDS = (
    'pack_size',
    'rounds',
    'players',
    '_players_known',
    'pool',
    'pack_number',
    'unpicked',
    '_round_size',
    '_sightings',
    '_pack_of',
    '_packs',
    '_doubt',
    '_choosing',
)


def _encode_fields(fields: dict[str, Any]) -> dict[str, Any]:
    if set(fields) != set(_FIELDS):
        raise ValueError(f'The draft has other fields than format {_FORMAT} keeps: {sorted(fields)}.')
    encoded = dict(fields)
    encoded['pool'] = list(fields['pool'])
    encoded['_sightings'] = [
        {**dataclasses.asdict(sighting), 'cards': sorted(sighting.cards)} for sighting in fields['_sightings']
    ]
    encoded['_pack_of'] = dict(fields['_pack_of'])
    encoded['_doubt'] = _encode_doubt(fields['_doubt'])

    return encoded


def _decode_fields(data: dict[str, Any]) -> dict[str, Any]:
    fields = {name: data[name] for name in _FIELDS}
    fields['pool'] = list(data['pool'])
    fields['_sightings'] = [
        _Sighting(**{**sighting, 'cards': set(sighting['cards'])}) for sighting in data['_sightings']
    ]
    fields['_pack_of'] = dict(data['_pack_of'])
    fields['_doubt'] = _decode_doubt(data['_doubt'])

    return fields


def _encode_doubt(doubt: Doubt | None) -> dict[str, Any] | None:
    if doubt is None:
        return None

    return {'kinds': list(doubt.kinds), 'text': doubt.text, 'suspects': sorted(doubt.suspects)}


def _decode_doubt(data: dict[str, Any] | None) -> Doubt | None:
    if data is None:
        return None

    return Doubt(kinds=tuple(data['kinds']), text=data['text'], suspects=frozenset(data['suspects']))


def _encode_position(position: Position) -> dict[str, Any]:
    return {
        **{field.name: getattr(position, field.name) for field in dataclasses.fields(position)},
        'pool': list(position.pool),
        'doubt': _encode_doubt(position.doubt),
    }


def _decode_position(data: dict[str, Any]) -> Position:
    return Position(**{**data, 'pool': tuple(data['pool']), 'doubt': _decode_doubt(data['doubt'])})


def _cards(count: int) -> str:
    return f'{count} card' if count == 1 else f'{count} cards'


def _red(cards: frozenset[str], what: str, present: bool = False) -> str:
    """A sentence about the cards the panel outlines in red."""
    if len(cards) == 1:
        return f'The card in red {"is" if present else "was"} {what}.'

    return f'The cards in red {"are" if present else "were"} {what}.'


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The draft's parameters, by default from ``configs/draft_state.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
