"""
Read a cube list into the card entries the rest of the offline pipeline works from.

This is the front of the database pipeline: the list read here decides which cards get
fetched from Scryfall (0.5) and therefore which cards end up in the hash database (0.6).

Three input formats, because the cube is maintained on CubeCobra and every one of its export
buttons is a plausible thing to be handed:

- **CubeCobra JSON** (``/cube/api/cubeJSON/<id>``), the preferred one. Its entries already
  carry Scryfall's ``oracle_id`` and ``scryfall_id``, so nothing has to be resolved by name
  later. Names are ambiguous in a way ids are not, and a name lookup is the step that
  silently picks the wrong printing.
- **CubeCobra CSV** (``/cube/download/csv/<id>``). No ids, but ``Set`` plus
  ``Collector Number`` identify a printing exactly, which Scryfall resolves directly.
- **Plain text**, one name per line. The fallback for a cube that is not on CubeCobra at all.
  Names only, so every entry has to be resolved against Scryfall afterwards.

Nothing here touches the network. Resolving what a name or a printing means is 0.5's job, and
keeping it out of here means the whole of ingestion is testable from a string.

The CSV column set is not stable: the export gained ``board``, ``Custom``, ``Voucher`` and
``Artist`` columns between December 2024 and now. Columns are therefore looked up by name,
case-insensitively, and anything unrecognised is ignored rather than being an error.
"""

import csv
import io
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Board names used by the CubeCobra JSON export, and by the CSV's newer 'board' column.
_MAINBOARD = 'mainboard'
_MAYBEBOARD = 'maybeboard'
_BASICS = 'basics'

# Accepted values of the 'source_format' parameter. 'auto' picks by file suffix, falling back
# to sniffing the content, so a file saved under the wrong extension still loads.
JSON_FORMAT = 'json'
CSV_FORMAT = 'csv'
TEXT_FORMAT = 'text'
AUTO_FORMAT = 'auto'
SOURCE_FORMATS = (AUTO_FORMAT, JSON_FORMAT, CSV_FORMAT, TEXT_FORMAT)

_SUFFIX_FORMATS = {
    '.json': JSON_FORMAT,
    '.csv': CSV_FORMAT,
    '.txt': TEXT_FORMAT,
    '.text': TEXT_FORMAT,
    '.list': TEXT_FORMAT,
}

_COMMENT_PREFIXES = ('#', '//')

# Longest leading digit run still treated as a quantity in a plain text list, rather than as
# part of the card's own name. See _without_quantity.
_MAX_QUANTITY_DIGITS = 2


@dataclass(frozen=True)
class CubeCard:
    """
    One card in the cube, with whatever identity the source could supply.

    ``name`` is the only field always present. The three identifier fields are populated
    per format, and 0.5 uses the most specific one available: ``oracle_id`` names the card
    regardless of printing, which is what the hash database is keyed on; ``scryfall_id`` and
    the ``set_code`` / ``collector_number`` pair each name one specific printing.
    """

    name: str
    oracle_id: str | None = None
    scryfall_id: str | None = None
    set_code: str | None = None
    collector_number: str | None = None

    @property
    def has_identifier(self) -> bool:
        """True when this card can be fetched without a name lookup."""
        return bool(self.oracle_id or self.scryfall_id or (self.set_code and self.collector_number))


def load(
    path: str | Path,
    source_format: str = AUTO_FORMAT,
    include_maybeboard: bool = False,
    include_basics: bool = False,
) -> list[CubeCard]:
    """
    Read a cube list file into :class:`CubeCard` entries, in the order the file lists them.

    :param path: the export file. Callers pass an absolute path, since resolving one against
        the working directory is exactly what this project does not do.
    :param source_format: one of :data:`SOURCE_FORMATS`. ``'auto'`` picks by suffix and falls
        back to sniffing the content.
    :param include_maybeboard: keep cards parked on the maybeboard. They are not in the cube,
        so the default drops them.
    :param include_basics: keep the basic lands CubeCobra stores alongside the cube. They are
        never in a pack, so the default drops them.
    """
    path = Path(path)
    if source_format not in SOURCE_FORMATS:
        raise ValueError(f'Unknown source_format "{source_format}". Expected one of {SOURCE_FORMATS}.')

    if not path.is_file():
        raise FileNotFoundError(
            f'Cube list not found: "{path}". Export the cube from CubeCobra '
            f'(Download > CSV, or the cubeJSON API) and point cube_list_input at the file.'
        )

    # utf-8-sig rather than utf-8: a CSV that has been through Excel keeps a byte order mark,
    # which would otherwise become part of the first column's name and hide the 'name' column.
    text = path.read_text(encoding='utf-8-sig')
    resolved_format = detect_format(path=path, text=text) if source_format == AUTO_FORMAT else source_format

    if resolved_format == JSON_FORMAT:
        return parse_json(
            text=text,
            include_maybeboard=include_maybeboard,
            include_basics=include_basics,
        )
    if resolved_format == CSV_FORMAT:
        return parse_csv(text=text, include_maybeboard=include_maybeboard)

    return parse_text(text=text)


def detect_format(path: Path, text: str) -> str:
    """Pick a parser by file suffix, falling back to the content when the suffix says nothing."""
    suffix_format = _SUFFIX_FORMATS.get(path.suffix.lower())
    if suffix_format is not None:
        return suffix_format

    stripped = text.lstrip()
    if stripped.startswith(('{', '[')):
        return JSON_FORMAT

    # A CubeCobra CSV always has a header naming a 'name' column. A plain list of card names
    # can contain commas ('Jaya Ballard, Task Mage'), so the comma alone decides nothing.
    first_line = stripped.split('\n', 1)[0].lower()
    if 'name' in [column.strip().strip('"') for column in first_line.split(',')]:
        return CSV_FORMAT

    return TEXT_FORMAT


def parse_json(
    text: str,
    include_maybeboard: bool = False,
    include_basics: bool = False,
) -> list[CubeCard]:
    """
    Parse a CubeCobra JSON export.

    Handles both shapes the export has had: ``cards`` as a dict of boards, and ``cards`` as a
    flat list. A bare top-level list of card entries also works, since that is what falls out
    of pulling one board from the payload by hand.
    """
    payload = json.loads(text)

    if isinstance(payload, list):
        boards = {_MAINBOARD: payload}
    elif isinstance(payload, dict):
        cards = payload.get('cards', payload)
        boards = cards if isinstance(cards, dict) else {_MAINBOARD: cards}
    else:
        raise ValueError('Cube JSON must be an object or a list of card entries.')

    wanted_boards = [_MAINBOARD]
    if include_maybeboard:
        wanted_boards.append(_MAYBEBOARD)
    if include_basics:
        wanted_boards.append(_BASICS)

    entries: list[dict[str, Any]] = []
    for board in wanted_boards:
        board_entries = boards.get(board) or []
        if not isinstance(board_entries, list):
            raise ValueError(f'Cube JSON board "{board}" should hold a list of card entries.')
        entries.extend(entry for entry in board_entries if isinstance(entry, dict))

    if not entries:
        raise ValueError(
            f'Cube JSON has no cards on {wanted_boards}. Expected a CubeCobra export with a '
            f'"cards" object, or a list of card entries.'
        )

    return [_card_from_json_entry(entry) for entry in entries]


def export_details(text: str) -> dict[str, dict[str, Any]]:
    """
    Oracle id -> the Scryfall record CubeCobra caches with each card of a JSON export, every board.

    For what a :class:`CubeCard` does not keep and only this export has, CubeCobra's draft Elo, and
    the colour identity: the clips are recorded in Elo order, and the pick order is built from both.
    """
    payload = json.loads(text)
    boards = payload.get('cards', []) if isinstance(payload, dict) else payload
    # Newer exports split the cards by board; older ones were a single list.
    entry_lists = (
        [value for value in boards.values() if isinstance(value, list)]
        if isinstance(boards, dict)
        else [boards]
    )

    found: dict[str, dict[str, Any]] = {}
    for entries in entry_lists:
        for entry in entries:
            details = entry.get('details') if isinstance(entry, dict) else None
            if isinstance(details, dict) and details.get('oracle_id'):
                found.setdefault(details['oracle_id'], details)

    return found


def draft_elo(details: dict[str, Any]) -> float | None:
    """CubeCobra's draft Elo from a card's details, or None when it has none."""
    elo = details.get('elo')
    # bool is an int, and True is not a rating.
    if isinstance(elo, int | float) and not isinstance(elo, bool):
        return float(elo)

    return None


def parse_csv(text: str, include_maybeboard: bool = False) -> list[CubeCard]:
    """Parse a CubeCobra CSV export. Columns are matched by name, so column order is free."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise ValueError('Cube CSV is empty: expected a header row naming at least a "name" column.')

    columns = {str(field).strip().lower(): field for field in reader.fieldnames if field is not None}
    if 'name' not in columns:
        raise ValueError(
            f'Cube CSV has no "name" column. Found: {sorted(columns)}. A CubeCobra export starts '
            f'with "name,CMC,Type,...".'
        )

    cards = []
    for row in reader:
        name = _cell(row=row, columns=columns, key='name')
        if not name:
            # Trailing blank lines are normal, and a row with no name is not a card either way.
            continue
        if not include_maybeboard and _is_maybeboard(row=row, columns=columns):
            continue

        cards.append(
            CubeCard(
                name=name,
                set_code=_cell(row=row, columns=columns, key='set') or None,
                collector_number=_cell(row=row, columns=columns, key='collector number') or None,
            )
        )

    return cards


def parse_text(text: str) -> list[CubeCard]:
    """
    Parse a plain text list, one card name per line.

    Blank lines and comments are skipped, and a leading quantity is stripped. Every entry
    comes out with a name and nothing else, so 0.5 has to resolve them against Scryfall.
    """
    cards = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(_COMMENT_PREFIXES):
            continue

        cards.append(CubeCard(name=_without_quantity(line)))

    return cards


def duplicate_names(cards: Iterable[CubeCard]) -> list[str]:
    """
    Names appearing more than once, in first-seen order.

    A cube is singleton, so a duplicate is a data problem worth reporting: it means either the
    export is wrong or the same card is in the list twice, and both would put a card into the
    hash database that draft-time singleton logic (3.3) will then insist cannot repeat.
    """
    seen: dict[str, int] = {}
    for card in cards:
        seen[card.name] = seen.get(card.name, 0) + 1

    return [name for name, count in seen.items() if count > 1]


def as_dictionaries(cards: Iterable[CubeCard]) -> list[dict[str, Any]]:
    """The cards as plain dicts, with unset identifier fields dropped rather than left null."""
    return [{key: value for key, value in asdict(card).items() if value is not None} for card in cards]


def from_dictionaries(entries: Iterable[dict[str, Any]]) -> list[CubeCard]:
    """
    Rebuild cards from the written form, which is how the Scryfall fetch reads the artifact.

    Unknown keys are ignored rather than rejected, so that a field added to the artifact later
    does not break a step that has no interest in it.
    """
    fields = {field for field in CubeCard.__dataclass_fields__}

    return [CubeCard(**{key: value for key, value in entry.items() if key in fields}) for entry in entries]


def _card_from_json_entry(entry: dict[str, Any]) -> CubeCard:
    # 'details' is Scryfall's own record of the printing, cached by CubeCobra. It is the only
    # place the oracle id appears, and it is also the more trustworthy source for the rest.
    details = entry.get('details')
    details = details if isinstance(details, dict) else {}

    name = _text_or_none(details.get('name')) or _text_or_none(entry.get('name'))
    if name is None:
        raise ValueError(f'Cube JSON entry has no name: {entry!r}')

    return CubeCard(
        name=name,
        oracle_id=_text_or_none(details.get('oracle_id')),
        # cardID is CubeCobra's own field for the chosen printing, and it holds a Scryfall id.
        scryfall_id=_text_or_none(details.get('scryfall_id')) or _text_or_none(entry.get('cardID')),
        set_code=_text_or_none(details.get('set')),
        collector_number=_text_or_none(details.get('collector_number'))
        or _text_or_none(entry.get('collector_number')),
    )


def _is_maybeboard(row: dict[str, Any], columns: dict[str, str]) -> bool:
    # Newer exports carry a 'board' column naming the board outright; older ones only have a
    # 'maybeboard' boolean. Both appear in the wild, so both are honoured.
    board = _cell(row=row, columns=columns, key='board').lower()
    if board:
        return board == _MAYBEBOARD

    return _cell(row=row, columns=columns, key='maybeboard').lower() in ('true', 'yes', '1')


def _cell(row: dict[str, Any], columns: dict[str, str], key: str) -> str:
    field = columns.get(key)
    if field is None:
        return ''

    value = row.get(field)

    return '' if value is None else str(value).strip()


def _without_quantity(line: str) -> str:
    """
    Strip a leading '1 ' or '1x ' from a text list entry, leaving the name.

    The digit run is capped at two characters so that a card whose name genuinely starts with
    a number survives: '1996 World Champion' is a card, and no cube holds 1996 of anything.
    """
    count, separator, remainder = line.partition(' ')
    if not separator:
        return line

    stripped_count = count[:-1] if count.lower().endswith('x') else count
    if stripped_count.isdigit() and len(stripped_count) <= _MAX_QUANTITY_DIGITS and remainder.strip():
        return remainder.strip()

    return line


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()

    return text or None
