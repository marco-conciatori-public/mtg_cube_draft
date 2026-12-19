"""
Write the pick order the robot drafts by, ``configs/pick_order.csv`` (PLAN 2.2).

Run it from the IDE with no arguments. Everything comes from ``configs/build_pick_order.toml``;
there is deliberately no command line interface.

One row per card of the cube list (``data/cube/cube_cards.json``, the same list the hash database
is built from, so every card the robot can read is in it), with the rating and the colour
identity looked up by oracle id in the CubeCobra export. The rating is CubeCobra's draft Elo, how
often drafters on every cube take the card over the rest of its pack, until task 2.3 produces this
cube's own ratings. The table is committed rather than left in the gitignored ``data/``: the robot
gets it with the code, and once ratings are made by hand they are not regenerable.

**It overwrites the table.** Rerun it after the cube rotates, together with the hash database;
git keeps the previous table.

Imports here are absolute rather than relative on purpose: this module is launched directly by the
IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import json
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list
from mtg_cube_draft.runtime import pick_engine
from mtg_cube_draft.runtime.pick_engine import RatedCard

_SUMMARY_PRINT_LEVEL = 1
# How many cards to name in the summary, at the top of the order and among those left out.
_NAMES_LISTED = 5


def main(**overrides: Any) -> Path:
    """Load the config, build the table, write it. Returns the path written."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return build(parameters)


def build(parameters: dict[str, Any]) -> Path:
    """Build the table from an already loaded config and write it."""
    cards = _read_cube_cards(_resolve(parameters['cards_input']))
    export_path = _resolve(parameters['cube_export'])
    if not export_path.is_file():
        raise FileNotFoundError(
            f'CubeCobra export not found: "{export_path}". Run fetch_cube_list.py first: it is where '
            f'the Elo and the colour identity come from.'
        )
    details = cube_list.export_details(export_path.read_text(encoding='utf-8'))

    rated, left_out = rate(cards=cards, details=details)
    output = _resolve(parameters['output'])
    pick_engine.write_pick_order(output, rated)

    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        _print_summary(rated=rated, left_out=left_out, output=output)

    return output


def rate(
    cards: list[cube_list.CubeCard], details: dict[str, dict[str, Any]]
) -> tuple[list[RatedCard], list[str]]:
    """
    The rated cards, and the names of those left out for want of an oracle id or an Elo. A card
    left out is still read by the robot; the engine puts it below every card in the table, and the
    summary names it so that it can be rated.
    """
    rated = []
    left_out = []
    for card in cards:
        card_details = details.get(card.oracle_id) if card.oracle_id else None
        elo = cube_list.draft_elo(card_details) if card_details is not None else None
        if elo is None:
            left_out.append(card.name)
            continue
        rated.append(
            RatedCard(
                oracle_id=card.oracle_id,
                name=card.name,
                colours=pick_engine.colour_letters(card_details.get('color_identity') or ()),
                # a tenth of an Elo point is already below anything a draft could tell apart
                rating=round(elo, 1),
            )
        )

    return rated, left_out


def _read_cube_cards(path: Path) -> list[cube_list.CubeCard]:
    if not path.is_file():
        raise FileNotFoundError(
            f'Cube card list not found: "{path}". Run ingest_cube_list.py first, which builds it '
            f'from the CubeCobra export.'
        )

    return cube_list.from_dictionaries(json.loads(path.read_text(encoding='utf-8')).get('cards', []))


def _print_summary(rated: list[RatedCard], left_out: list[str], output: Path) -> None:
    best = sorted(rated, key=lambda card: -card.rating)[:_NAMES_LISTED]
    print(f'Pick order: {len(rated)} cards rated by CubeCobra Elo, written to "{output}".')
    print(f'  Top of the order: {", ".join(f"{card.name} ({card.rating:g})" for card in best)}.')
    if left_out:
        hidden = len(left_out) - _NAMES_LISTED
        remainder = f' and {hidden} more' if hidden > 0 else ''
        print(
            f'  WARNING: {len(left_out)} card(s) of the cube have no Elo and are left out, so the robot '
            f'takes them last: {", ".join(left_out[:_NAMES_LISTED])}{remainder}.'
        )


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
