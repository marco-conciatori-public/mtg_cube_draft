"""
Download the cube list from CubeCobra, so that refreshing it is not a manual step.

Run it from the IDE with no arguments. Everything comes from ``configs/fetch_cube_list.toml``.

This exists because **the cube rotates**: 123 of the MTGO Vintage Cube's 540 cards changed
between December 2024 and August 2026. A hash database built from a stale list fails in the
worst way available, by confidently matching a card that is no longer in the cube, so the
refresh has to be one click rather than a thing to remember.

Two outputs:

- **the export itself**, written only once it has been downloaded whole and parsed. A
  half-written file that still parses is the failure that would be discovered at the printer,
  so the download lands on a temporary file and is moved into place at the very end.
- **a fetch record** beside it (``<name>.fetch.json``), holding the URL, the time, and a
  digest of the bytes. Ingestion copies those into ``cube_cards.json``, which is what lets a
  hash database answer "was I built from the list that is on the table".

Kept separate from ``ingest_cube_list.py`` on purpose. Ingestion never touches the network,
which is what makes it instant and testable from a string, and folding a download into it
would cost exactly that.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import hashlib
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list, web

# The two CubeCobra endpoints, by the source_format they produce. The cube's short id is a
# config value rather than part of a hardcoded URL, so pointing this at a different cube is a
# one-line change.
_EXPORT_URLS = {
    cube_list.JSON_FORMAT: 'https://cubecobra.com/cube/api/cubeJSON/{cube_id}',
    cube_list.CSV_FORMAT: 'https://cubecobra.com/cube/download/csv/{cube_id}',
}

_SUMMARY_PRINT_LEVEL = 1

_DIGEST_NAME = 'sha256'


def main(**overrides: Any) -> dict[str, Path]:
    """Load the config, download the export, write it and its fetch record."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return fetch(parameters)


def fetch(
    parameters: dict[str, Any],
    session: web.Session | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Path]:
    """
    Download the export from an already loaded config. Returns the paths written.

    :param session: injected in tests so that nothing here touches the network.
    :param now: injected in tests so the recorded timestamp is predictable.
    """
    source_format = parameters['source_format']
    if source_format not in _EXPORT_URLS:
        raise ValueError(
            f'source_format "{source_format}" cannot be downloaded. CubeCobra exports '
            f'{sorted(_EXPORT_URLS)}; a plain text list has to be supplied by hand.'
        )

    url = _EXPORT_URLS[source_format].format(cube_id=parameters['cube_id'])
    downloader = web.Downloader(policy=_policy_from_config(parameters), session=session)
    body = downloader.get_bytes(url=url, accept='application/json' if source_format == 'json' else 'text/csv')

    card_count = _validated_card_count(body=body, source_format=source_format, parameters=parameters, url=url)

    export_path = _resolve(parameters['export_output'])
    export_path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(path=export_path, body=body)

    record_path = _write_fetch_record(
        export_path=export_path,
        url=url,
        body=body,
        card_count=card_count,
        fetched_at=now(),
    )

    written = {'export': export_path, 'fetch_record': record_path}
    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        print(f'Cube export: {card_count} cards, {len(body)} bytes from "{url}".')
        for name, path in written.items():
            print(f'  {name}: "{path}"')
        print('Run ingest_cube_list.py next to rebuild data/cube/cube_cards.json.')

    return written


def _validated_card_count(body: bytes, source_format: str, parameters: dict[str, Any], url: str) -> int:
    """
    Parse the download before it is allowed to replace the file already on disk.

    A truncated JSON body fails to parse outright, but a CSV that lost everything after its
    header parses perfectly well into zero cards, and an export server having a bad day can
    answer 200 with something useless. Both have to be caught here, because past this point
    the previous good export is gone.
    """
    try:
        text = body.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        raise ValueError(f'The export from "{url}" is not UTF-8 text.') from error

    if source_format == cube_list.JSON_FORMAT:
        cards = cube_list.parse_json(text=text)
    else:
        cards = cube_list.parse_csv(text=text)

    minimum = parameters['minimum_card_count']
    if len(cards) < minimum:
        raise ValueError(
            f'The export from "{url}" holds {len(cards)} cards, below minimum_card_count '
            f'({minimum}). The file already on disk has been left alone.'
        )

    return len(cards)


def _write_atomically(path: Path, body: bytes) -> None:
    # os.replace is atomic on both Windows and POSIX, so an interrupted run leaves either the
    # old export or the new one, never a half of either.
    temporary_path = path.with_name(f'{path.name}.part')
    temporary_path.write_bytes(body)
    os.replace(temporary_path, path)


def _write_fetch_record(
    export_path: Path,
    url: str,
    body: bytes,
    card_count: int,
    fetched_at: datetime,
) -> Path:
    record_path = export_path.with_suffix('.fetch.json')
    record = {
        'source_url': url,
        'fetched_at': fetched_at.isoformat(),
        'digest': f'{_DIGEST_NAME}:{hashlib.new(_DIGEST_NAME, body).hexdigest()}',
        'byte_count': len(body),
        'card_count': card_count,
    }
    with open(record_path, 'w', encoding='utf-8', newline='\n') as record_file:
        json.dump(record, record_file, indent=1)
        record_file.write('\n')

    return record_path


def _policy_from_config(parameters: dict[str, Any]) -> web.RequestPolicy:
    return web.RequestPolicy(
        user_agent=parameters['user_agent'],
        timeout_seconds=parameters['timeout_seconds'],
        delay_seconds=parameters['request_delay_seconds'],
        max_retries=parameters['max_retries'],
        retry_backoff_seconds=parameters['retry_backoff_seconds'],
        maximum_delay_seconds=parameters['maximum_delay_seconds'],
    )


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
