"""
Recognise the cards in saved photographs of the mat, and print what was found.

Run it from the IDE with no arguments. Everything comes from ``configs/recognise_photos.toml``.

This is the PC end of the runtime pipeline (:mod:`mtg_cube_draft.runtime.card_recogniser`): the
same code the robot will run, pointed at a folder of photographs instead of the camera. It only
reports. Scoring against the labels and drawing annotated images is the 0.9 harness.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime import card_image
from mtg_cube_draft.runtime.card_recogniser import CardRecogniser, Recognition
from mtg_cube_draft.runtime.hash_database import HashDatabase
from mtg_cube_draft.runtime.mat_geometry import MatGeometry

_IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg')
_SUMMARY_PRINT_LEVEL = 1
_DETAIL_PRINT_LEVEL = 2


def main(**overrides: Any) -> dict[str, Recognition]:
    """Load the config and recognise every photograph it names."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return recognise(parameters)


def recognise(parameters: dict[str, Any]) -> dict[str, Recognition]:
    """Recognise from an already loaded config. Returns the recognition of each photo, by file name."""
    verbose = parameters.get('verbose', 0)
    database = HashDatabase.load(_resolve(parameters['database_input']))
    geometry = MatGeometry.load(_resolve(parameters['geometry_input']))
    recogniser = CardRecogniser.from_config(
        geometry=geometry, database=database, path=_resolve(parameters['recogniser_config'])
    )

    results = {}
    for path in photo_paths(folder=_resolve(parameters['photo_folder']), names=parameters['photo_names']):
        recognition = recogniser.recognise(card_image.read_image(path))
        results[path.name] = recognition
        if verbose >= _SUMMARY_PRINT_LEVEL:
            print(describe(name=path.name, recognition=recognition, detailed=verbose >= _DETAIL_PRINT_LEVEL))

    if verbose >= _SUMMARY_PRINT_LEVEL and results:
        cards = sum(len(recognition.cards) for recognition in results.values())
        rejected = sum(len(recognition.rejected) for recognition in results.values())
        not_found = sum(not recognition.location.found for recognition in results.values())
        seconds = sorted(recognition.seconds for recognition in results.values())
        print(
            f'\n{len(results)} photos: {cards} cards recognised, {rejected} rejected, mat not found in '
            f'{not_found}. Time per photo: median {seconds[len(seconds) // 2]:.1f} s, '
            f'slowest {seconds[-1]:.1f} s.'
        )

    return results


def photo_paths(folder: Path, names: list[str]) -> list[Path]:
    """The named photos in folder, or every image in it when no names are given."""
    if not folder.is_dir():
        raise FileNotFoundError(f'Photo folder not found: "{folder}".')

    if not names:
        return sorted(path for path in folder.iterdir() if path.suffix.lower() in _IMAGE_SUFFIXES)

    found = []
    for name in names:
        candidates = [folder / name] + [folder / f'{name}{suffix}' for suffix in _IMAGE_SUFFIXES]
        existing = [candidate for candidate in candidates if candidate.is_file()]
        if not existing:
            raise FileNotFoundError(f'No photo called "{name}" in "{folder}".')
        found.append(existing[0])

    return found


def describe(name: str, recognition: Recognition, detailed: bool) -> str:
    """A photo's results as text: one line, or one line per card when detailed."""
    location = recognition.location
    if not location.found:
        return f'{name}: mat not found, {location.reason}'

    header = (
        f'{name}: {len(recognition.cards)} cards, {len(recognition.rejected)} rejected, '
        f'{recognition.seconds:.1f} s, {recognition.searches} searches'
    )
    if location.markers_missing:
        header += f', markers missing {location.markers_missing}'
    if not detailed:
        return f'{header}: {", ".join(sorted(recognition.names))}'

    lines = [f'{header}, homography error {location.reprojection_error_mm:.2f} mm']
    for card in sorted(recognition.cards, key=lambda card: (card.centre_mm[1], card.centre_mm[0])):
        lines.append(f'  {_card_line(card)}')
    for card in recognition.rejected:
        lines.append(f'  rejected: {_card_line(card)}')

    return '\n'.join(lines)


def _card_line(card) -> str:
    return (
        f'{card.name:<32} distance {card.distance:>3}  margin {card.margin:>3} '
        f'(next {card.runner_up_name})  at ({card.centre_mm[0]:.0f}, {card.centre_mm[1]:.0f}) mm '
        f'{card.angle_degrees:.0f} deg'
    )


def _resolve(value: str) -> Path:
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
