"""
Parking guidance for the drafting sub-mode (PLAN 1.5, DESIGN.md section 4).

The robot drafts standing on the table at its edge, its arm in one stored pose, so where the mat
falls in the frame depends only on where the robot was put down. Parked a few centimetres off, it
reads every card just as well: every frame finds the mat afresh. What the parking has to get right
is that the mat's printed field, where the cards lie, sits inside the frame with room to spare on
every side. This turns one sighting of the mat into whether it does and, when it does not, the
one thing to do about it, in the robot's own terms: move it to its left or right, closer or back,
or turn it. The camera looks along the robot's heading, so the robot's left is the picture's left.

One instruction at a time, the one that matters most, because the person parking watches the
live view change and asks again with every frame: a list of three corrections that each change
the other two would only be read once. The mat's homography maps the whole table, not only the
mat, so it predicts where the mat would sit after a move along the table, with no camera model,
in whole centimetres, taken as if the robot stood square to the mat; the next frame corrects what
that misses. Each move fixes its own sides of the frame: closer or back the top and bottom,
left or right the sides, and the distance comes first, since it scales the mat in the frame.
Back goes only as far as it has to, as a robot further back reads smaller cards and may have
no table behind it; closer and sideways go on to the middle of the room. A turn has no amount,
since where the robot turns about is not in the picture, and "a little" then "a little more"
is quicker to follow than a number of degrees. On a pinhole model of the drafting pose,
following the advice parks the robot from up to 15 cm to either side, 10 cm too close, 30 cm
too far or 12 degrees turned, in two or three instructions, about where the pose was set up
(tests/test_parking.py).

It finds the mat itself, on the photo shrunk as the recogniser shrinks it, but from **two markers**
where recognition wants three. Two adjacent markers fix the far side of the mat badly, which a
reading of cards cannot afford and a parking can: they still say which way the rest of the mat
runs out of the frame, and a turned robot far from the mat can leave exactly two in sight. With
one marker in sight, only which corner it is says anything, so the advice falls back to that.

Board-agnostic and free of state: the Jetson's drafting service calls it on every frame of the
live view.
"""

import math
from pathlib import Path
from typing import Any

import cv2
import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation, MatLocator

_PARAMETERS_FILE = 'parking.toml'
# Markers a parking needs for a homography (see the module's docstring).
_MINIMUM_MARKERS = 2

PARKED = 'parked'
LEFT = 'left'
RIGHT = 'right'
CLOSER = 'closer'
BACK = 'back'
TURN_LEFT = 'turn_left'
TURN_RIGHT = 'turn_right'
# no mat marker in the picture at all
FIND = 'find'
# the mat sits well, but a marker inside the frame was not read: something lies on it
UNCOVER = 'uncover'

# How the mat moves past the robot when the robot makes each move, in mat millimetres per
# millimetre: mat x runs to the robot's right, mat y toward it (the robot stands past the near edge).
_MOVES = {
    LEFT: numpy.array([1.0, 0.0]),
    RIGHT: numpy.array([-1.0, 0.0]),
    CLOSER: numpy.array([0.0, 1.0]),
    BACK: numpy.array([0.0, -1.0]),
}
_INSTRUCTIONS = {
    LEFT: 'Move the robot about {centimetres} cm to its left',
    RIGHT: 'Move the robot about {centimetres} cm to its right',
    CLOSER: 'Move the robot about {centimetres} cm closer to the mat',
    BACK: 'Move the robot back about {centimetres} cm, or the mat away',
}
# The furthest move looked at, in centimetres: a robot further off than that is told the way, and
# told again from the next frame.
_REACH_CM = 60
# the sides of the frame, as _room names them
TOP, BOTTOM, LEFT_SIDE, RIGHT_SIDE = 'top', 'bottom', 'left', 'right'
# How much further than the prediction says is enough a move back goes: an 'about' followed by hand
# that falls a little short then still parks, at no cost, the room behind the robot being 24 cm.
_BACK_MARGIN_CM = 2
# A move back that the distance alone needs, extended by up to this much when that parks the robot
# outright: one instruction instead of a second one sideways, for a mat a few centimetres smaller.
_BACK_SLACK_CM = 4


class ParkingAdvice:
    """What one frame says about the parking."""

    def __init__(
        self,
        move: str,
        instruction: str,
        room: dict[str, float] | None = None,
        outline: numpy.ndarray | None = None,
        tilt_degrees: float | None = None,
    ) -> None:
        # One of the module's moves, PARKED when there is nothing to do.
        self.move = move
        # The same, as a sentence for the touch panel.
        self.instruction = instruction
        # Per side of the frame, the share of its width (left, right) or height (top, bottom)
        # between the field and that edge; negative where the field runs out of the frame. None
        # without the mat's homography.
        self.room = room
        # The field's corners in image pixels, clockwise from the far left, out of the frame
        # where it runs out of it. None without the homography.
        self.outline = outline
        # How far the field's far and near edges lean in the picture, on average: positive when
        # their right ends are lower. A robot square to the mat leaves them level.
        self.tilt_degrees = tilt_degrees

    @property
    def ok(self) -> bool:
        return self.move == PARKED

    @property
    def smallest_room(self) -> float | None:
        return min(self.room.values()) if self.room else None

    def __repr__(self) -> str:
        return f'ParkingAdvice({self.move!r}, {self.instruction!r})'


class ParkingGuide:
    def __init__(
        self,
        geometry: MatGeometry,
        minimum_room: float,
        turn_tolerance_degrees: float,
        processing_scale: float = 0.5,
    ) -> None:
        if not 0.0 <= minimum_room < 0.5:
            raise ValueError(f'minimum_room is a share of the frame, below a half, got {minimum_room}.')
        self.geometry = geometry
        self.minimum_room = float(minimum_room)
        self.turn_tolerance_degrees = float(turn_tolerance_degrees)
        self.processing_scale = float(processing_scale)
        self._locator = MatLocator(geometry=geometry, minimum_markers=_MINIMUM_MARKERS)
        x, y, width, height = geometry.field_mm
        self._field = numpy.array(
            [[x, y], [x + width, y], [x + width, y + height], [x, y + height]], dtype=numpy.float64
        )
        self._middle = numpy.array([x + width / 2.0, y + height / 2.0])
        self._marker_centres = {
            marker_id: numpy.asarray(corners, dtype=numpy.float64).mean(axis=0)
            for marker_id, corners in geometry.marker_corners_mm.items()
        }

    @classmethod
    def from_config(cls, geometry: MatGeometry, path: str | Path | None = None) -> 'ParkingGuide':
        parameters = load_parameters(path)

        return cls(
            geometry=geometry,
            minimum_room=parameters['minimum_room'],
            turn_tolerance_degrees=parameters['turn_tolerance_degrees'],
            processing_scale=parameters['processing_scale'],
        )

    def check(self, image: numpy.ndarray) -> ParkingAdvice:
        """What to do about the parking, from one frame of the live view."""
        return self.advise(self.locate(image), image_shape=image.shape)

    def locate(self, image: numpy.ndarray) -> MatLocation:
        """The mat in ``image``, from two markers up; the location maps the pixels of ``image`` as passed."""
        scale = self.processing_scale
        if scale == 1.0:
            return self._locator.locate(image)
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        location = self._locator.locate(small)
        if location.homography is not None:
            location.homography = location.homography @ numpy.diag([scale, scale, 1.0])

        return location

    def target(self, image_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        """``(x, y, width, height)`` in image pixels: where the field has to lie for the parking to do."""
        height, width = image_shape[:2]
        left, top = round(width * self.minimum_room), round(height * self.minimum_room)

        return left, top, width - 2 * left, height - 2 * top

    def advise(self, location: MatLocation, image_shape: tuple[int, ...]) -> ParkingAdvice:
        """What to do about the parking, from where the mat is in one frame of ``image_shape``."""
        if not location.found:
            return self._from_markers(location)

        height, width = image_shape[:2]
        to_image = numpy.linalg.inv(location.homography)
        outline = _project(to_image, self._field)
        room = _room(outline, width=width, height=height)
        tilt = (_lean(outline[0], outline[1]) + _lean(outline[3], outline[2])) / 2.0

        def advice(move: str, instruction: str) -> ParkingAdvice:
            return ParkingAdvice(move, instruction, room=room, outline=outline, tilt_degrees=tilt)

        smallest = min(room.values())
        if smallest >= self.minimum_room:
            hidden = self._hidden_markers(location, width=width, height=height)
            if hidden:
                return advice(UNCOVER, f'Uncover the {_and(hidden)} marker{"s" if len(hidden) > 1 else ""}')
            return advice(PARKED, 'Parked well')

        # A turned robot shifts the picture sideways and leans it, and straightening it changes what the
        # other moves would have to be, so it comes first.
        if abs(tilt) > self.turn_tolerance_degrees:
            # right ends lower: the mat's right side is nearer, so the robot is turned to its left
            if tilt > 0:
                return advice(TURN_RIGHT, 'Turn the robot a little to its right')
            return advice(TURN_LEFT, 'Turn the robot a little to its left')

        # The homography maps the whole table, not only the mat, so it predicts where the field would
        # be after each move: the robot moving one way is the mat moving the other way past it. Each
        # move is judged on its own sides only. Judged on all four, by the room short over them and
        # then by the smallest room, back won whenever the robot was also off sideways: a mat further
        # away is smaller, so moving back makes room everywhere, and the robot was sent 26 cm back
        # where 2 or 3 would have done, ending further back than it needed with smaller cards (Marco,
        # 2026-12-19). The distance comes first, since it scales the mat in the frame; the sideways
        # moves are then judged at the distance the robot will be parked at.
        short = {side for side, value in room.items() if value < self.minimum_room}
        if short & {TOP, BOTTOM} or {LEFT_SIDE, RIGHT_SIDE} <= short:
            if short & {TOP, BOTTOM} == {TOP}:
                # the far edge out of the top: too far, closer to the middle of the room
                centimetres = self._most_even(to_image, CLOSER, (TOP, BOTTOM), width=width, height=height)
                return advice(CLOSER, _INSTRUCTIONS[CLOSER].format(centimetres=centimetres or 1))
            # too close (the near edge out of the bottom), or the mat larger than the frame: back, as
            # far as the sides out need and no further
            sides = (TOP, BOTTOM) if short & {TOP, BOTTOM} else (LEFT_SIDE, RIGHT_SIDE)
            enough = self._enough(to_image, BACK, sides, width=width, height=height)
            if enough is None:
                # no distance within reach does: the field is larger than the frame allows
                return advice(BACK, 'Move the robot back, or the mat away')
            parks = self._enough(to_image, BACK, tuple(room), width=width, height=height)
            if parks is not None and parks <= enough + _BACK_SLACK_CM:
                enough = parks
            centimetres = min(enough + _BACK_MARGIN_CM, _REACH_CM)
            return advice(BACK, _INSTRUCTIONS[BACK].format(centimetres=centimetres))

        # one side out: to the middle, since sideways costs nothing and leaves room both ways
        move = LEFT if LEFT_SIDE in short else RIGHT
        centimetres = self._most_even(to_image, move, (LEFT_SIDE, RIGHT_SIDE), width=width, height=height)
        return advice(move, _INSTRUCTIONS[move].format(centimetres=centimetres or 1))

    def _moved_rooms(self, to_image: numpy.ndarray, move: str, width: int, height: int):
        """(centimetres, the room on each side) after each distance of move, to the reach or the horizon."""
        for centimetres in range(1, _REACH_CM + 1):
            moved = _project(to_image, self._field + _MOVES[move] * 10.0 * centimetres)
            if moved is None:
                return  # past the camera's horizon: no picture of it to judge
            yield centimetres, _room(moved, width=width, height=height)

    def _enough(
        self, to_image: numpy.ndarray, move: str, sides: tuple, width: int, height: int
    ) -> int | None:
        """The shortest distance of move that leaves sides their room, None when none within reach does."""
        for centimetres, room in self._moved_rooms(to_image, move, width=width, height=height):
            if min(room[side] for side in sides) >= self.minimum_room:
                return centimetres

        return None

    def _most_even(self, to_image: numpy.ndarray, move: str, sides: tuple, width: int, height: int) -> int:
        """The distance of move that leaves the smaller of sides the most room: the middle between them. 0
        when no move does better than staying."""
        best_centimetres, best = 0, None
        for centimetres, room in self._moved_rooms(to_image, move, width=width, height=height):
            smaller = min(room[side] for side in sides)
            if best is None or smaller > best:
                best_centimetres, best = centimetres, smaller

        return best_centimetres

    def _hidden_markers(self, location: MatLocation, width: int, height: int) -> list[str]:
        """The markers not read although the frame holds them, by where they are on the mat."""
        hidden = []
        for marker_id in location.markers_missing:
            corners = location.mat_to_image(self.geometry.marker_corners_mm[marker_id])
            inside = (corners >= 0).all() and (corners[:, 0] < width).all() and (corners[:, 1] < height).all()
            if inside:
                hidden.append(self._corner_name(marker_id))

        return hidden

    def _corner_name(self, marker_id: int) -> str:
        x, y = self._marker_centres[marker_id]
        depth = 'far' if y < self._middle[1] else 'near'
        side = 'left' if x < self._middle[0] else 'right'

        return f'{depth} {side}'

    def _from_markers(self, location: MatLocation) -> ParkingAdvice:
        """Without a homography, one marker at most: the mat runs out of the frame away from it."""
        if not location.markers_found:
            return ParkingAdvice(FIND, 'No mat in sight: put it in front of the robot')
        # the mat's own corner says where the rest of it is; sideways first, since the robot can
        # always move sideways at the table's edge and not always back
        x, y = self._marker_centres[location.markers_found[0]]
        if x < self._middle[0]:
            # a left marker: the mat runs out of the frame to the right
            return ParkingAdvice(RIGHT, 'Move the robot to its right')
        if x > self._middle[0]:
            return ParkingAdvice(LEFT, 'Move the robot to its left')
        if y > self._middle[1]:
            # a near marker: the far edge runs out of the top
            return ParkingAdvice(CLOSER, 'Move the robot closer to the mat')
        return ParkingAdvice(BACK, 'Move the robot back, or the mat away')


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The guide's parameters, by default from ``configs/parking.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE
    if not resolved.is_absolute():
        resolved = paths.from_root(str(resolved))

    return config.read_toml(resolved)


def _project(to_image: numpy.ndarray, points_mm: numpy.ndarray) -> numpy.ndarray | None:
    """Mat millimetres to image pixels, or None when any point is past the camera's horizon.

    cv2.perspectiveTransform would divide through regardless, and a point behind the camera comes
    out mirrored into the picture. The third homogeneous coordinate of a point in front of the
    camera has the sign of the mat's middle; one past the horizon has the other.
    """
    points = numpy.column_stack([points_mm, numpy.ones(len(points_mm))]) @ to_image.T
    weights = points[:, 2]
    if not ((weights > 0).all() or (weights < 0).all()):
        return None

    return points[:, :2] / weights[:, None]


def _room(outline: numpy.ndarray, width: int, height: int) -> dict[str, float]:
    return {
        'left': float(outline[:, 0].min()) / width,
        'right': (width - float(outline[:, 0].max())) / width,
        'top': float(outline[:, 1].min()) / height,
        'bottom': (height - float(outline[:, 1].max())) / height,
    }


def _lean(start: numpy.ndarray, end: numpy.ndarray) -> float:
    return math.degrees(math.atan2(float(end[1] - start[1]), float(end[0] - start[0])))


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]
