"""
Score the recogniser against a labelled photo session: the phase 0 test harness (task 0.9).

Run it from the IDE with no arguments. Everything comes from ``configs/score_photos.toml``, and
the recogniser's own parameters from the shared ``configs/card_recogniser.toml``, so what is
scored here is exactly what the robot will run.

For every photo it runs the recogniser and judges each result against the labels:

- a label is **recognised** when an accepted card has its name, **rejected** when the only
  sighting of it was turned down although the guess was right (a threshold too strict), and
  **missed** otherwise;
- an accepted card whose name is not on the photo's labels is **wrong**. A wrong card is the
  failure that matters: a rejection can ask a human, a wrong card gets drafted.

Top-1 accuracy is recognised over labelled. The phase 0 gate is set in the config (98%, and no
wrong card at all), and it is judged on the gate photos only: the session marks some photos as
kept apart, taken under conditions no draft should see, and those are scored on their own.

It writes, into the output folder:

- ``summary.txt``, what it also prints: per photo, every miss with the note from its label file,
  the totals, the gate verdict, the distances and margins, and a threshold sweep;
- ``labels.csv``, one row per labelled card: its outcome, distance and margin;
- ``detections.csv``, one row per result the recogniser produced, accepted or not, with its
  verdict: the raw material for tuning the thresholds;
- one annotated JPEG per photo: every card outlined in the colour of its verdict, with its name,
  distance and margin, and a dot on the card's own top left corner to show which way up it lies.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import csv
import difflib
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline.photo_session import Label, SessionPhoto, load_session
from mtg_cube_draft.runtime import card_image
from mtg_cube_draft.runtime.card_matcher import CardMatch
from mtg_cube_draft.runtime.card_recogniser import CardRecogniser, Recognition, load_parameters
from mtg_cube_draft.runtime.hash_database import HashDatabase
from mtg_cube_draft.runtime.mat_geometry import MatGeometry

_SUMMARY_PRINT_LEVEL = 1
_PROGRESS_PRINT_LEVEL = 2

CORRECT = 'correct'
WRONG = 'wrong'
REJECTED_RIGHT = 'rejected, right guess'
REJECTED_WRONG = 'rejected, wrong guess'
REJECTED_FOUND = 'rejected, already found'

RECOGNISED = 'recognised'
REJECTED = 'rejected'
MISSED = 'missed'
NOT_SCORED = 'not scored'

# BGR. Green and red for what counts, orange for the near misses worth a look, grey for the rest.
_VERDICT_COLOURS = {
    CORRECT: (70, 200, 70),
    WRONG: (40, 40, 235),
    REJECTED_RIGHT: (0, 160, 255),
    REJECTED_WRONG: (170, 170, 170),
    REJECTED_FOUND: (200, 190, 60),
}
_MAT_OUTLINE_COLOUR = (230, 200, 0)
_FACE_BLOB_COLOUR = (230, 60, 230)
_LEGEND = (
    'green: recognised   red: WRONG   orange: rejected, right guess   grey: rejected, wrong guess',
    "blue: rejected, already found   magenta: marked as card face   dot: the card's own top left",
)
_TEXT_COLOUR = (255, 255, 255)
_PANEL_COLOUR = (25, 25, 25)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class Detection:
    """One result of the recogniser, judged against the labels."""

    match: CardMatch
    accepted: bool
    verdict: str


@dataclass
class LabelOutcome:
    label: Label
    outcome: str
    # The detection that named this card, if any did.
    detection: Detection | None = None


@dataclass
class PhotoScore:
    photo: SessionPhoto
    apart: bool
    recognition: Recognition
    detections: list[Detection] = field(default_factory=list)
    # One per scored label. The labels marked "not scored" are only in unscored.
    outcomes: list[LabelOutcome] = field(default_factory=list)
    unscored: list[Label] = field(default_factory=list)
    # Oracle ids of every label, and of the scored ones: a card in the first and not the second
    # counts neither way.
    label_ids: set[str] = field(default_factory=set)
    scored_ids: set[str] = field(default_factory=set)

    def count(self, outcome: str) -> int:
        return sum(item.outcome == outcome for item in self.outcomes)

    @property
    def wrong(self) -> list[Detection]:
        return [detection for detection in self.detections if detection.verdict == WRONG]


@dataclass
class Totals:
    photos: int = 0
    labelled: int = 0
    recognised: int = 0
    rejected: int = 0
    missed: int = 0
    wrong: int = 0
    not_scored: int = 0
    mat_not_found: int = 0

    @property
    def accuracy(self) -> float:
        return self.recognised / self.labelled if self.labelled else 0.0


def main(**overrides: Any) -> list[PhotoScore]:
    """Load the config and score every photo of the session it names."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return score_session(parameters)


def score_session(parameters: dict[str, Any]) -> list[PhotoScore]:
    """Score from an already loaded config. Returns the score of each photo."""
    verbose = parameters.get('verbose', 0)
    session_folder = _resolve(parameters['session_folder'])
    database = HashDatabase.load(_resolve(parameters['database_input']))
    geometry = MatGeometry.load(_resolve(parameters['geometry_input']))
    recogniser_parameters = load_parameters(_resolve(parameters['recogniser_config']))
    recogniser = CardRecogniser.from_parameters(
        parameters=recogniser_parameters, geometry=geometry, database=database
    )

    photos = select_photos(load_session(session_folder), names=parameters['photo_names'])
    oracle_ids = label_oracle_ids(photos=photos, database=database)
    apart = {Path(name).stem for name in parameters['photos_apart']}
    scale = float(parameters['image_scale'])
    output_folder = _output_folder(parameters=parameters, session_folder=session_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    scores = []
    for photo in photos:
        image = _scaled(card_image.read_image(photo.path), scale=scale)
        recognition = recogniser.recognise(image)
        photo_score = judge(
            photo=photo, recognition=recognition, oracle_ids=oracle_ids, apart=photo.stem in apart
        )
        scores.append(photo_score)
        if verbose >= _PROGRESS_PRINT_LEVEL:
            print(_photo_lines(photo_score)[0])
        if parameters['write_images']:
            annotated = annotate(image=image, score=photo_score, geometry=geometry)
            cv2.imwrite(
                str(output_folder / f'{photo.stem}.jpg'),
                annotated,
                [cv2.IMWRITE_JPEG_QUALITY, int(parameters['image_quality'])],
            )

    summary = report(
        scores=scores,
        parameters=parameters,
        recogniser_parameters=recogniser_parameters,
        session_folder=session_folder,
    )
    (output_folder / 'summary.txt').write_text(summary + '\n', encoding='utf-8', newline='\n')
    write_label_table(scores=scores, path=output_folder / 'labels.csv')
    write_detection_table(scores=scores, path=output_folder / 'detections.csv')
    if verbose >= _SUMMARY_PRINT_LEVEL:
        print(summary)
        print(f'\nWritten to "{output_folder}".')

    return scores


def select_photos(photos: list[SessionPhoto], names: list[str]) -> list[SessionPhoto]:
    """The named photos, with or without extension, or all of them when no names are given."""
    if not names:
        return photos

    by_stem = {photo.stem: photo for photo in photos}
    unknown = [name for name in names if Path(name).stem not in by_stem]
    if unknown:
        raise ValueError(f'Not photos of this session: {unknown}. It has {sorted(by_stem)}.')

    return [by_stem[Path(name).stem] for name in names]


def label_oracle_ids(photos: list[SessionPhoto], database: HashDatabase) -> dict[str, str]:
    """
    The oracle id of every name on the labels, refusing a name the database does not hold.

    Cards are compared by oracle id, never by name, as everywhere else. A label the database
    cannot place is a typo or a card that is not in the cube, and either would otherwise be
    scored as a miss the recogniser never had a chance at.
    """
    known: dict[str, str] = {}
    for name, oracle_id in zip(database.names.tolist(), database.oracle_ids.tolist(), strict=True):
        known.setdefault(str(name), str(oracle_id))

    unknown = sorted({label.name for photo in photos for label in photo.labels if label.name not in known})
    if unknown:
        hints = []
        for name in unknown:
            close = difflib.get_close_matches(name, list(known), n=3, cutoff=0.6)
            hints.append(f'  "{name}"' + (f', did you mean {close}?' if close else ', nothing close'))
        raise ValueError('Labels that name no card in the database:\n' + '\n'.join(hints))

    return {label.name: known[label.name] for photo in photos for label in photo.labels}


def judge(
    photo: SessionPhoto, recognition: Recognition, oracle_ids: dict[str, str], apart: bool
) -> PhotoScore:
    expected = {oracle_ids[label.name]: label for label in photo.labels}
    accepted_ids = {match.oracle_id for match in recognition.cards}
    detections = [
        Detection(match=match, accepted=True, verdict=CORRECT if match.oracle_id in expected else WRONG)
        for match in recognition.cards
    ]
    for match in recognition.rejected:
        if match.oracle_id not in expected:
            verdict = REJECTED_WRONG
        elif match.oracle_id in accepted_ids:
            verdict = REJECTED_FOUND
        else:
            verdict = REJECTED_RIGHT
        detections.append(Detection(match=match, accepted=False, verdict=verdict))

    outcomes = []
    for oracle_id, label in expected.items():
        if not label.scored:
            continue
        correct = [d for d in detections if d.verdict == CORRECT and d.match.oracle_id == oracle_id]
        right_guesses = [
            d for d in detections if d.verdict == REJECTED_RIGHT and d.match.oracle_id == oracle_id
        ]
        if correct:
            outcomes.append(LabelOutcome(label=label, outcome=RECOGNISED, detection=correct[0]))
        elif right_guesses:
            closest = min(right_guesses, key=lambda detection: detection.match.distance)
            outcomes.append(LabelOutcome(label=label, outcome=REJECTED, detection=closest))
        else:
            outcomes.append(LabelOutcome(label=label, outcome=MISSED))

    return PhotoScore(
        photo=photo,
        apart=apart,
        recognition=recognition,
        detections=detections,
        outcomes=outcomes,
        unscored=[label for label in photo.labels if not label.scored],
        label_ids=set(expected),
        scored_ids={oracle_id for oracle_id, label in expected.items() if label.scored},
    )


def totals(scores: list[PhotoScore]) -> Totals:
    result = Totals()
    for score in scores:
        result.photos += 1
        result.labelled += len(score.outcomes)
        result.recognised += score.count(RECOGNISED)
        result.rejected += score.count(REJECTED)
        result.missed += score.count(MISSED)
        result.wrong += len(score.wrong)
        result.not_scored += len(score.unscored)
        result.mat_not_found += not score.recognition.location.found

    return result


def sweep(
    scores: list[PhotoScore], distances: list[int], margins: list[int]
) -> dict[tuple[int, int], tuple[int, int]]:
    """
    Recognised and wrong counts had the thresholds been different, for every pair.

    **Approximate.** It re-judges the results the recogniser actually produced, accepted and
    rejected alike, so a tighter threshold is close to exact, while a looser one only sees the
    guesses that were recorded: the search itself would have run differently, since it stops
    trying seeds at the first acceptance. Confirm a promising pair by running with it.
    """
    results = {}
    for maximum_distance in distances:
        for minimum_margin in margins:
            recognised = wrong = 0
            for score in scores:
                passing = {
                    d.match.oracle_id
                    for d in score.detections
                    if d.match.distance <= maximum_distance and d.match.margin >= minimum_margin
                }
                recognised += len(passing & score.scored_ids)
                wrong += len(passing - score.label_ids)
            results[(maximum_distance, minimum_margin)] = (recognised, wrong)

    return results


def report(
    scores: list[PhotoScore],
    parameters: dict[str, Any],
    recogniser_parameters: dict[str, Any],
    session_folder: Path,
) -> str:
    gate_scores = [score for score in scores if not score.apart]
    apart_scores = [score for score in scores if score.apart]
    lines = [
        f'Session {session_folder.name}, {len(scores)} photos, scored {datetime.now():%Y-%m-%d %H:%M}.',
        f'Recogniser: maximum distance {recogniser_parameters["maximum_distance"]}, minimum margin '
        f'{recogniser_parameters["minimum_margin"]}, image scale {float(parameters["image_scale"]):g}.',
        '',
    ]
    for score in scores:
        lines += _photo_lines(score)

    gate = totals(gate_scores)
    minimum_accuracy = float(parameters['gate_minimum_accuracy'])
    maximum_wrong = int(parameters['gate_maximum_wrong'])
    passed = gate.labelled > 0 and gate.accuracy >= minimum_accuracy and gate.wrong <= maximum_wrong
    lines += [
        '',
        _totals_line('Gate photos', gate),
        f'Gate ({minimum_accuracy:.0%} recognised, at most {maximum_wrong} wrong): '
        + ('PASSED' if passed else 'NOT PASSED'),
    ]
    if apart_scores:
        names = ', '.join(score.photo.stem for score in apart_scores)
        lines.append(_totals_line(f'Kept apart ({names})', totals(apart_scores)))
    lines.append(_totals_line('All photos', totals(scores)))

    lines += ['', 'Distances and margins on the gate photos, in bits of 256:']
    lines += _statistics_lines(gate_scores)

    distances = [int(value) for value in parameters['sweep_maximum_distances']]
    margins = [int(value) for value in parameters['sweep_minimum_margins']]
    if distances and margins:
        lines += [
            '',
            f'Threshold sweep on the gate photos, recognised / wrong of {gate.labelled} (approximate):',
        ]
        lines += _sweep_lines(
            sweep(scores=gate_scores, distances=distances, margins=margins), distances, margins
        )

    return '\n'.join(lines)


def annotate(image: numpy.ndarray, score: PhotoScore, geometry: MatGeometry) -> numpy.ndarray:
    """The photo with every result outlined in the colour of its verdict, and a banner on top."""
    canvas = image.copy()
    location = score.recognition.location
    thickness = max(2, round(canvas.shape[1] / 650))
    text_scale = canvas.shape[1] / 2600
    if location.found:
        x, y, width, height = geometry.field_mm
        field_corners = numpy.array([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
        cv2.polylines(
            canvas, [_pixels(location.mat_to_image(field_corners))], True, _MAT_OUTLINE_COLOUR, 1, cv2.LINE_AA
        )
        _draw_face_blobs(canvas, score.recognition, location)
        for detection in score.detections:
            _draw_detection(canvas, detection, location, thickness=thickness, text_scale=text_scale)

    banner = [_photo_lines(score)[0]]
    banner += [
        f'{item.outcome}: {item.label.describe()}' for item in score.outcomes if item.outcome != RECOGNISED
    ]
    banner += [f'{NOT_SCORED}: {label.describe()}' for label in score.unscored]
    banner += _LEGEND
    _draw_panel(canvas, banner, origin=(10, 10), text_scale=text_scale * 1.1)

    return canvas


def write_label_table(scores: list[PhotoScore], path: Path) -> None:
    with open(path, 'w', encoding='utf-8', newline='') as table_file:
        writer = csv.writer(table_file)
        writer.writerow(
            ['photo', 'layout', 'kept_apart', 'card', 'outcome', 'distance', 'margin', 'runner_up', 'note']
        )
        for score in scores:
            for item in score.outcomes:
                match = item.detection.match if item.detection is not None else None
                writer.writerow(
                    [
                        score.photo.file_name,
                        score.photo.layout,
                        score.apart,
                        item.label.name,
                        item.outcome,
                        '' if match is None else match.distance,
                        '' if match is None else match.margin,
                        '' if match is None else match.runner_up_name,
                        item.label.note,
                    ]
                )
            for label in score.unscored:
                row = [score.photo.file_name, score.photo.layout, score.apart, label.name, NOT_SCORED]
                writer.writerow([*row, '', '', '', label.note])


def write_detection_table(scores: list[PhotoScore], path: Path) -> None:
    with open(path, 'w', encoding='utf-8', newline='') as table_file:
        writer = csv.writer(table_file)
        writer.writerow(
            [
                'photo',
                'layout',
                'kept_apart',
                'verdict',
                'name',
                'distance',
                'margin',
                'runner_up',
                'runner_up_distance',
                'centre_x_mm',
                'centre_y_mm',
                'angle_degrees',
            ]
        )
        for score in scores:
            for detection in score.detections:
                match = detection.match
                writer.writerow(
                    [
                        score.photo.file_name,
                        score.photo.layout,
                        score.apart,
                        detection.verdict,
                        match.name,
                        match.distance,
                        match.margin,
                        match.runner_up_name,
                        match.runner_up_distance,
                        f'{match.centre_mm[0]:.1f}',
                        f'{match.centre_mm[1]:.1f}',
                        f'{match.angle_degrees:.1f}',
                    ]
                )


def _photo_lines(score: PhotoScore) -> list[str]:
    name = score.photo.stem + (' (apart)' if score.apart else '')
    head = f'{name:<18} layout {score.photo.layout:>2}'
    location = score.recognition.location
    if not location.found:
        return [f'{head}  mat not found: {location.reason}']

    rejected = sum(not detection.accepted for detection in score.detections)
    found = f'{score.count(RECOGNISED):>2}/{len(score.outcomes):<2}'
    lines = [
        f'{head}  {found} recognised, {len(score.wrong)} wrong, {rejected} rejected, '
        f'{score.recognition.seconds:.1f} s'
    ]
    for item in score.outcomes:
        if item.outcome == RECOGNISED:
            continue
        found = ''
        if item.detection is not None:
            found = f' (distance {item.detection.match.distance}, margin {item.detection.match.margin})'
        lines.append(f'    {item.outcome:<10} {item.label.describe()}{found}')
    for detection in score.wrong:
        match = detection.match
        lines.append(f'    WRONG      {match.name} (distance {match.distance}, margin {match.margin})')
    accepted_names = {detection.match.name for detection in score.detections if detection.accepted}
    for label in score.unscored:
        found = ' (recognised anyway)' if label.name in accepted_names else ''
        lines.append(f'    {NOT_SCORED:<10} {label.describe()}{found}')

    return lines


def _totals_line(title: str, result: Totals) -> str:
    line = (
        f'{title}: {result.recognised} of {result.labelled} cards recognised ({result.accuracy:.1%}), '
        f'{result.wrong} wrong, {result.rejected} rejected with the right guess, {result.missed} missed'
    )
    if result.not_scored:
        line += f'; {result.not_scored} not scored'
    if result.mat_not_found:
        line += f'; mat not found in {result.mat_not_found} of {result.photos} photos'

    return line


def _statistics_lines(scores: list[PhotoScore]) -> list[str]:
    groups = {
        'correct, accepted': [d.match for s in scores for d in s.detections if d.verdict == CORRECT],
        'right guess, rejected': [
            d.match for s in scores for d in s.detections if d.verdict == REJECTED_RIGHT
        ],
        'wrong guess, any': [
            d.match for s in scores for d in s.detections if d.verdict in (WRONG, REJECTED_WRONG)
        ],
    }
    lines = []
    for title, matches in groups.items():
        if not matches:
            lines.append(f'  {title:<22} none')
            continue
        distances = sorted(match.distance for match in matches)
        margins = sorted(match.margin for match in matches)
        lines.append(
            f'  {title:<22} {len(matches):>3}: distance {distances[0]} to {distances[-1]}, median '
            f'{statistics.median(distances):g}; margin {margins[0]} to {margins[-1]}, median '
            f'{statistics.median(margins):g}'
        )

    return lines


def _sweep_lines(
    results: dict[tuple[int, int], tuple[int, int]], distances: list[int], margins: list[int]
) -> list[str]:
    lines = ['  distance <=  ' + ''.join(f'margin >= {margin:<4}' for margin in margins)]
    for maximum_distance in distances:
        cells = ''.join(f'{_pair(results[(maximum_distance, margin)]):<14}' for margin in margins)
        lines.append(f'  {maximum_distance:>11}  {cells}')

    return lines


def _pair(counts: tuple[int, int]) -> str:
    return f'{counts[0]} / {counts[1]}'


def _draw_face_blobs(canvas, recognition: Recognition, location) -> None:
    """Thin outlines of everything the card finder marked as face, mapped back into the photo."""
    if recognition.face_mask is None:
        return

    contours, _ = cv2.findContours(recognition.face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        mat_points = contour.reshape(-1, 2).astype(numpy.float64) / recognition.face_mask_pixels_per_mm
        cv2.polylines(
            canvas, [_pixels(location.mat_to_image(mat_points))], True, _FACE_BLOB_COLOUR, 1, cv2.LINE_AA
        )


def _draw_detection(canvas, detection: Detection, location, thickness: int, text_scale: float) -> None:
    match = detection.match
    colour = _VERDICT_COLOURS[detection.verdict]
    corners = _pixels(location.mat_to_image(match.corners_mm()))
    cv2.polylines(
        canvas,
        [corners],
        True,
        colour,
        thickness if detection.accepted else max(1, thickness // 2),
        cv2.LINE_AA,
    )
    # The card's own top left corner, which shows at a glance which way up it was read.
    cv2.circle(canvas, tuple(int(value) for value in corners[0][0]), thickness * 3, colour, -1, cv2.LINE_AA)

    centre = location.mat_to_image(numpy.array([match.centre_mm]))[0]
    text = [match.name if detection.accepted else f'? {match.name}', f'd {match.distance}  m {match.margin}']
    _draw_panel(canvas, text, origin=None, centre=centre, text_scale=text_scale, colour=colour)


def _draw_panel(canvas, lines, origin, text_scale, centre=None, colour=_TEXT_COLOUR) -> None:
    """Lines of text on a dark box, at a top left corner or centred on a point."""
    thickness = max(1, round(text_scale * 2))
    sizes = [cv2.getTextSize(line, _FONT, text_scale, thickness)[0] for line in lines]
    line_height = int(max(height for _, height in sizes) * 1.6)
    width = max(width for width, _ in sizes) + 12
    height = line_height * len(lines) + 8
    if origin is None:
        origin = (int(centre[0] - width / 2), int(centre[1] - height / 2))
    left = min(max(0, origin[0]), max(0, canvas.shape[1] - width))
    top = min(max(0, origin[1]), max(0, canvas.shape[0] - height))
    region = canvas[top : top + height, left : left + width]
    region[:] = (region * 0.35 + numpy.array(_PANEL_COLOUR) * 0.65).astype(numpy.uint8)
    for index, line in enumerate(lines):
        baseline = top + 4 + line_height * (index + 1) - line_height // 4
        cv2.putText(canvas, line, (left + 6, baseline), _FONT, text_scale, colour, thickness, cv2.LINE_AA)


def _pixels(points: numpy.ndarray) -> numpy.ndarray:
    return numpy.round(points).astype(numpy.int32).reshape(-1, 1, 2)


def _scaled(image: numpy.ndarray, scale: float) -> numpy.ndarray:
    """The photo at a fraction of its resolution, which is how 0.10 asks how much is needed."""
    if scale == 1.0:
        return image
    if not 0.0 < scale <= 1.0:
        raise ValueError(f'image_scale shrinks the photos, so it must be in (0, 1], got {scale}.')

    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _output_folder(parameters: dict[str, Any], session_folder: Path) -> Path:
    return (
        _resolve(parameters['output_folder']) if parameters['output_folder'] else session_folder / 'scoring'
    )


def _resolve(value: str) -> Path:
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
