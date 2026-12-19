"""
The draft as the robot has seen it (PLAN 3.1, with 3.2's count rule; DESIGN.md section 9): what
it has drafted, and the pack and pick it is on.

The robot sees only packs on the mat, one look at a time, and the number of cards on the mat is
what places a look in the draft. Everybody at the table picks at once, so each pack that reaches
the robot has one card fewer than the one before, and a new round of packs starts full. Against
the last pack seen, a look with:

- **the same number of cards** is the same pack looked at again: a card fixed after it could not
  be read, or LOOK tapped twice. Its pick is made again, from the same pool, and replaces the one
  before; it is never added twice.
- **fewer cards** is the next pick of the round. The pick made from the pack before joins the
  pool: whoever is at the table took that card out for the robot before passing the pack on.
- **more cards** is a new round of packs, pack 2 or 3, its first pick.

So a pick joins the pool only when the next pack is seen, and until then it is the pack's pick,
the latest look's: a look of the same pack that could not pick (a card it cannot read) leaves the
pack with no pick, as the panel says. The pick number follows from the count too, not from how
many looks there were: a round starts at ``pack_size`` cards, or more if a pack has more, and each
pick has one fewer, so a look at 12 cards is pick 4 even if a pack went by unseen.

Cards are oracle ids, as everywhere the pick engine is concerned (``runtime/pick_engine.py``).
Board-agnostic: the Jetson's drafting keeps one for as long as the drafting sub-mode is on, and a
new one, an empty draft, each time it is entered (Marco, 2026-12-20), until PLAN 3.5 keeps the
draft on disk. Standard library only, as everything in ``runtime/``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths

_PARAMETERS_FILE = 'draft_state.toml'


@dataclass(frozen=True)
class Position:
    """Where a look falls in the draft."""

    pack_number: int
    pick_number: int
    # The same pack as the look before: its pick is made again.
    again: bool
    # The cards drafted before this pack, in pick order: what the pick engine weighs the pack against.
    pool: tuple[str, ...]


class DraftState:
    def __init__(self, pack_size: int):
        """:param pack_size: the cards in a full pack, where a round of packs starts."""
        if pack_size < 1:
            raise ValueError(f'A pack has at least one card, got pack_size {pack_size}.')
        self.pack_size = pack_size
        self.pool: list[str] = []
        # The pick made from the pack on the mat: it joins the pool when the next pack is seen.
        self.pick: str | None = None
        self.pack_number = 0
        self.count: int | None = None
        self._round_size = pack_size
        # Packs that went by with no pick, so a card the table took for the robot is not in the pool.
        self.unpicked = 0

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> 'DraftState':
        return cls(pack_size=load_parameters(path)['pack_size'])

    def see(self, count: int) -> Position:
        """
        A look with ``count`` cards on the mat, read or not: where it falls in the draft. Only for a
        look that saw the whole mat, since a card past the frame's edge is not counted at all.
        """
        if count < 1:
            raise ValueError(f'A pack on the mat has at least one card, got {count}.')

        again = self.count == count
        if not again:
            self._pass_on()
            if self.count is None or count > self.count:
                self.pack_number += 1
                self._round_size = max(self.pack_size, count)
        self.count = count

        return Position(
            pack_number=self.pack_number,
            pick_number=self._round_size - count + 1,
            again=again,
            pool=tuple(self.pool),
        )

    def choose(self, oracle_id: str | None) -> None:
        """The pick made from the pack last seen, None for none: it replaces the pack's pick before."""
        if self.count is None:
            raise ValueError('No pack seen yet to pick from.')
        self.pick = oracle_id

    @property
    def drafted(self) -> list[str]:
        """The pool and the pick from the pack on the mat: every card the robot has or is taking."""
        return [*self.pool, self.pick] if self.pick is not None else list(self.pool)

    def _pass_on(self) -> None:
        """The pack before has gone on: its pick, if it had one, was taken out for the robot."""
        if self.count is None:
            return
        if self.pick is not None:
            self.pool.append(self.pick)
        else:
            self.unpicked += 1
        self.pick = None


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The draft's parameters, by default from ``configs/draft_state.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
