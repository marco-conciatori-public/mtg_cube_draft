"""
Read the cube list export and write the card artifact the rest of the pipeline reads.

Run it from the IDE with no arguments. Everything comes from ``configs/ingest_cube_list.toml``;
there is deliberately no command line interface.

One output, ``data/cube/cube_cards.json``: the cube as a flat list of card entries, each with
whatever identity the export could supply (see :mod:`mtg_cube_draft.offline.cube_list`). The
Scryfall fetch (0.5) reads that file rather than the raw export, so it only ever deals with
one shape no matter which CubeCobra button produced the list.

Ingestion is deliberately offline. Turning a name into a card is a network question and it
belongs to 0.5, which means this step stays instant and stays testable from a string.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list

_SUMMARY_PRINT_LEVEL = 1

# How many unidentified card names to name in the summary before giving up and counting them.
_NAMES_LISTED = 5

_DIGEST_NAME = 'sha256'

# Fields copied from the fetch record that fetch_cube_list.py leaves beside an export. Absent
# when the export was downloaded by hand, which is why none of them is required.
_FETCH_RECORD_FIELDS = ('source_url', 'fetched_at')


def main(**overrides: Any) -> dict[str, Path]:
    """Load the config, read the cube list, write the artifact. Returns the paths written."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return ingest(parameters)


def ingest(parameters: dict[str, Any]) -> dict[str, Path]:
    """Read the cube list from an already loaded config and write the artifact."""
    source_path = _resolve(parameters['cube_list_input'])
    cards = cube_list.load(
        path=source_path,
        source_format=parameters['source_format'],
        include_maybeboard=parameters['include_maybeboard'],
        include_basics=parameters['include_basics'],
    )

    expected_count = parameters['expected_card_count']
    if expected_count > 0 and len(cards) != expected_count:
        raise ValueError(
            f'Cube list has {len(cards)} cards, but expected_card_count is {expected_count}. '
            f'The cube really may have changed size, in which case update the config; a wrong '
            f'count here otherwise means the wrong file or the wrong board was read.'
        )

    written = {'cards': _write_cards(cards=cards, source_path=source_path, parameters=parameters)}

    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        _print_summary(cards=cards, source_path=source_path, written=written)

    return written


def _write_cards(
    cards: list[cube_list.CubeCard],
    source_path: Path,
    parameters: dict[str, Any],
) -> Path:
    path = _resolve(parameters['cards_output'])
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        # The source is recorded because the cube list is not stable: the MTGO Vintage Cube
        # rotates, and 123 of its 540 cards changed between December 2024 and August 2026. A
        # hash database that no longer matches the physical cube is otherwise a silent failure.
        'source': _source_record(source_path),
        'card_count': len(cards),
        'cards': cube_list.as_dictionaries(cards),
    }

    # newline='\n' keeps the file byte-identical across platforms, and ensure_ascii=False keeps
    # accented names ('Lorien Revealed') readable rather than escaped.
    with open(path, 'w', encoding='utf-8', newline='\n') as cards_file:
        json.dump(payload, cards_file, indent=1, ensure_ascii=False)
        cards_file.write('\n')

    return path


def _source_record(source_path: Path) -> dict[str, Any]:
    """
    Everything needed later to answer "which cube list was this built from".

    The digest is computed here rather than trusted from the fetch record, so that it
    describes the bytes actually read even when the export was replaced by hand. The URL and
    the fetch time can only come from the record, and are simply absent without one.
    """
    body = source_path.read_bytes()
    record: dict[str, Any] = {
        'path': str(source_path),
        'digest': f'{_DIGEST_NAME}:{hashlib.new(_DIGEST_NAME, body).hexdigest()}',
        'byte_count': len(body),
    }

    fetch_record_path = source_path.with_suffix('.fetch.json')
    if fetch_record_path.is_file():
        try:
            fetched = json.loads(fetch_record_path.read_text(encoding='utf-8'))
        except ValueError:
            # A corrupt fetch record is not worth failing an otherwise fine ingest over: it is
            # provenance, and the digest above still identifies the list exactly.
            fetched = {}
        for field in _FETCH_RECORD_FIELDS:
            if fetched.get(field) is not None:
                record[field] = fetched[field]

    return record


def _print_summary(
    cards: list[cube_list.CubeCard],
    source_path: Path,
    written: dict[str, Path],
) -> None:
    identified = [card for card in cards if card.has_identifier]
    with_oracle_id = [card for card in cards if card.oracle_id]
    print(f'Cube list: {len(cards)} cards from "{source_path}".')
    print(
        f'  {len(with_oracle_id)} carry an oracle id, {len(identified)} can be fetched without a name lookup.'
    )

    unidentified = [card.name for card in cards if not card.has_identifier]
    if unidentified:
        shown = ', '.join(unidentified[:_NAMES_LISTED])
        hidden = len(unidentified) - _NAMES_LISTED
        remainder = f' and {hidden} more' if hidden > 0 else ''
        print(f'  {len(unidentified)} will be resolved by name against Scryfall: {shown}{remainder}.')

    duplicates = cube_list.duplicate_names(cards)
    if duplicates:
        print(f'  WARNING: {len(duplicates)} name(s) appear more than once in a singleton cube: {duplicates}')

    for name, path in written.items():
        print(f'  {name}: "{path}"')


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
