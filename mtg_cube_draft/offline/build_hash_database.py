"""
Build the hash database the robot matches against.

Run it from the IDE with no arguments. Everything comes from
``configs/build_hash_database.toml``.

Reads the image catalogue from 0.5, pushes every image through the **same** normalization the
robot will apply to a photographed card (:mod:`mtg_cube_draft.runtime.card_image`), hashes it,
and writes one compact ``.npz``. Regenerating after a cube change is seconds, which it has to
be: the cube rotates, and a database that is slow to rebuild is a database someone will draft
without rebuilding.

The catalogue is the input rather than the folder, so a card is never inferred from a file
name. That matters here more than anywhere: the file names are Scryfall ids precisely because
names could not survive a filesystem.

Also reports the **separation** of the finished database, meaning the distance from each image
to the nearest image of a *different* card. That number, not the build itself, is what says
whether 256-bit pHash can tell this cube apart, and it is the input to the 0.10 decision on
thresholds.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import json
import time
from pathlib import Path
from typing import Any

import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime import card_image, hash_database, perceptual_hash

_SUMMARY_PRINT_LEVEL = 1
_PROGRESS_PRINT_LEVEL = 1

# Rows compared at a time when measuring separation. The intermediate is one byte per hash
# byte per pair, so this trades a few megabytes for the whole matrix never existing at once.
_SEPARATION_BLOCK_ROWS = 256

# Stands in for "no different card to compare against", above any possible Hamming distance.
_NO_DISTANCE = 1 << 30

_FAILURES_LISTED = 10


def main(**overrides: Any) -> dict[str, Path]:
    """Load the config, hash every catalogued image, write the database."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return build(parameters)


def build(parameters: dict[str, Any]) -> dict[str, Path]:
    """Build from an already loaded config. Returns the paths written."""
    started_at = time.monotonic()
    catalogue, image_folder = _read_catalogue(parameters)

    rows, failures = _hash_every_image(
        catalogue=catalogue,
        image_folder=image_folder,
        parameters=parameters,
    )
    if not rows:
        raise ValueError(
            'No image could be hashed, so there is no database to write. The catalogue lists '
            f'{len(catalogue)} images under "{image_folder}".'
        )

    database = hash_database.from_rows(
        rows=rows,
        hash_size=parameters['hash_size'],
        inset_fraction=parameters['inset_fraction'],
    )
    database_path = _resolve(parameters['database_output'])
    database_path.parent.mkdir(parents=True, exist_ok=True)
    database.save(database_path)

    written = {'database': database_path}
    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        _print_summary(
            database=database,
            failures=failures,
            written=written,
            elapsed_seconds=time.monotonic() - started_at,
            parameters=parameters,
        )

    if failures and not parameters['allow_missing_images']:
        raise RuntimeError(
            f'{len(failures)} catalogued image(s) could not be hashed, so those cards are not in the '
            'database and the robot can never recognise them. Rerun the fetch to replace them, '
            'or set allow_missing_images = true to accept it.'
        )

    return written


def _read_catalogue(parameters: dict[str, Any]) -> tuple[list[dict[str, Any]], Path]:
    path = _resolve(parameters['catalogue_input'])
    if not path.is_file():
        raise FileNotFoundError(
            f'Image catalogue not found: "{path}". Run fetch_card_images.py first, which downloads '
            'the images and writes it.'
        )

    payload = json.loads(path.read_text(encoding='utf-8'))
    images = payload.get('images', [])

    # The catalogue records the folder the fetch actually wrote to, which is more trustworthy
    # than a second copy of the same setting here. The config value is the fallback.
    folder = payload.get('image_folder') or parameters['image_folder']

    maximum_images = parameters['maximum_images']
    if maximum_images > 0:
        images = images[:maximum_images]

    return images, _resolve(folder)


def _hash_every_image(
    catalogue: list[dict[str, Any]],
    image_folder: Path,
    parameters: dict[str, Any],
) -> tuple[list[tuple[numpy.ndarray, dict[str, Any]]], list[str]]:
    hash_size = parameters['hash_size']
    inset_fraction = parameters['inset_fraction']
    # The one place the two sizes are tied together, so the database cannot be built at a
    # resolution the robot does not hash at.
    output_size = perceptual_hash.image_size_for(hash_size)

    rows = []
    failures = []
    for index, entry in enumerate(catalogue, start=1):
        path = image_folder / entry['file_name']
        try:
            image = card_image.read_image(path)
            normalized = card_image.normalize_for_hashing(
                image=image,
                inset_fraction=inset_fraction,
                output_size=output_size,
            )
            packed = perceptual_hash.perceptual_hash(image=normalized, hash_size=hash_size)
        except (OSError, ValueError) as error:
            failures.append(f'{entry.get("name")} ({entry["file_name"]}): {error}')
            continue

        rows.append((packed, entry))
        _print_progress(index=index, total=len(catalogue), parameters=parameters)

    return rows, failures


def separation(database: hash_database.HashDatabase) -> numpy.ndarray:
    """
    Distance from every row to the nearest row belonging to a **different** card.

    This is the measurement that decides whether the approach works. A match is accepted only
    when it beats the runner-up by a margin (DESIGN.md section 2), so the smallest separation
    in the database is the size of the margin available before two cards become
    indistinguishable. Rows of the same card are excluded, since two arts of one card being
    close is the system working, not failing.
    """
    hashes = database.hashes
    oracle_ids = database.oracle_ids
    closest = numpy.full(len(hashes), _NO_DISTANCE, dtype=numpy.int64)

    for start in range(0, len(hashes), _SEPARATION_BLOCK_ROWS):
        stop = min(start + _SEPARATION_BLOCK_ROWS, len(hashes))
        distances = perceptual_hash.hamming_distance_matrix(queries=hashes[start:stop], hashes=hashes)
        # Mask out every row of the same card, which also removes each row's distance to itself.
        same_card = oracle_ids[start:stop][:, None] == oracle_ids[None, :]
        distances = numpy.where(same_card, _NO_DISTANCE, distances)
        closest[start:stop] = distances.min(axis=1)

    return closest


def _print_summary(
    database: hash_database.HashDatabase,
    failures: list[str],
    written: dict[str, Path],
    elapsed_seconds: float,
    parameters: dict[str, Any],
) -> None:
    distinct_cards = len({str(oracle_id) for oracle_id in database.oracle_ids})
    print(
        f'Hash database: {len(database)} images of {distinct_cards} cards, '
        f'{database.hash_size**2}-bit hashes at a {database.inset_fraction:.0%} inset, '
        f'built in {elapsed_seconds:.1f}s.'
    )

    if failures:
        print(f'  {len(failures)} image(s) could not be hashed:')
        for failure in failures[:_FAILURES_LISTED]:
            print(f'    {failure}')
        if len(failures) > _FAILURES_LISTED:
            print(f'    ... and {len(failures) - _FAILURES_LISTED} more')

    conflicts = hash_database.duplicate_hash_conflicts(database)
    if conflicts:
        print(
            f'  WARNING: {len(conflicts)} hash(es) shared by different cards, which no '
            'threshold can separate:'
        )
        for names in conflicts[:_FAILURES_LISTED]:
            print(f'    {" == ".join(names)}')

    if parameters['report_separation']:
        _print_separation(database)

    for name, path in written.items():
        print(f'  {name}: "{path}"')


def _print_separation(database: hash_database.HashDatabase) -> None:
    closest = separation(database)
    comparable = closest[closest < _NO_DISTANCE]
    if not len(comparable):
        return

    print(
        f'  Separation from the nearest different card: min {int(comparable.min())}, '
        f'1st percentile {int(numpy.percentile(comparable, 1))}, '
        f'median {int(numpy.median(comparable))} bits of {database.hash_size**2}.'
    )
    print('  That minimum is the margin available before two cards become indistinguishable.')


def _print_progress(index: int, total: int, parameters: dict[str, Any]) -> None:
    every = parameters['progress_every']
    if every <= 0 or parameters.get('verbose', 0) < _PROGRESS_PRINT_LEVEL:
        return

    if index % every == 0:
        print(f'  ... {index}/{total}')


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(value))


if __name__ == '__main__':
    main()
