"""
The parking guidance (runtime/parking.py), against a pinhole model of the robot's drafting pose.

The model is pose A as the robot measured it on 2026-12-19 (DESIGN.md section 4): the camera 343 mm
above the mat and 212 mm short of its near edge, looking 46 degrees down along the robot's heading,
with the focal lengths its photographs fit. Moving the model's robot is moving a real robot on the
table, so the tests can ask what the person parking would ask: is the instruction the right way,
about the right amount, and does following it end parked.
"""

import math

import cv2
import numpy
import pytest

from mtg_cube_draft.runtime import parking
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation
from mtg_cube_draft.runtime.parking import ParkingGuide

WIDTH, HEIGHT = 2592, 1944
FX, FY = 1951.0, 2570.0
SHAPE = (HEIGHT, WIDTH, 3)
# The robot turns about a point this far behind the camera's ground point.
PIVOT_MM = 180.0


@pytest.fixture(scope='module')
def geometry():
    return MatGeometry.load()


@pytest.fixture(scope='module')
def guide(geometry):
    return ParkingGuide.from_config(geometry)


def mat_to_image(sideways=0.0, back=0.0, turned_left=0.0):
    """The 3x3 map from mat mm to image pixels, for the robot moved to its right by ``sideways`` mm,
    back from the mat by ``back`` mm and turned to its left by ``turned_left`` degrees."""
    angle = math.radians(turned_left)
    heading = numpy.array([-math.sin(angle), -math.cos(angle), 0.0])
    right = numpy.array([math.cos(angle), -math.sin(angle), 0.0])
    pivot = numpy.array([210.0 + sideways, 297.0 + 212.0 + back + PIVOT_MM])
    ground = pivot + PIVOT_MM * heading[:2]
    centre = numpy.array([ground[0], ground[1], -343.0])  # mat z runs into the table
    tilt = math.radians(46.2)
    forward = math.cos(tilt) * heading + math.sin(tilt) * numpy.array([0.0, 0.0, 1.0])
    rotation = numpy.array([right, numpy.cross(forward, right), forward])
    intrinsics = numpy.array([[FX, 0.0, WIDTH / 2], [0.0, FY, HEIGHT / 2], [0.0, 0.0, 1.0]])
    # a point on the mat (x, y, 0): rotation @ ((x, y, 0) - centre), so the plane's map is
    return intrinsics @ numpy.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ centre])


def sighting(geometry, **robot):
    """What the camera would find: the markers wholly inside the frame, and a homography from two."""
    to_image = mat_to_image(**robot)
    found, missing = [], []
    for marker_id, corners in geometry.marker_corners_mm.items():
        points = cv2.perspectiveTransform(numpy.asarray(corners, dtype=numpy.float64)[None], to_image)[0]
        inside = (points >= 0).all() and (points[:, 0] < WIDTH).all() and (points[:, 1] < HEIGHT).all()
        (found if inside else missing).append(marker_id)
    homography = numpy.linalg.inv(to_image) if len(found) >= 2 else None
    return MatLocation(
        homography=homography,
        markers_found=found,
        markers_missing=missing,
        markers_duplicated=[],
        reprojection_error_mm=0.5 if homography is not None else None,
    )


def centimetres(advice):
    numbers = [int(word) for word in advice.instruction.split() if word.isdigit()]
    return numbers[0] if numbers else None


def test_square_in_front_of_the_mat_it_is_parked_with_room_all_round(guide, geometry):
    advice = guide.advise(sighting(geometry), SHAPE)
    assert advice.ok and advice.instruction == 'Parked well'
    assert advice.smallest_room > 0.1  # pose A's measured room, about 8 degrees
    assert abs(advice.tilt_degrees) < 0.1


@pytest.mark.parametrize('sideways, move', [(70.0, parking.LEFT), (-70.0, parking.RIGHT)])
def test_a_robot_off_to_one_side_is_told_back_to_the_middle(guide, geometry, sideways, move):
    advice = guide.advise(sighting(geometry, sideways=sideways), SHAPE)
    assert advice.move == move
    assert advice.instruction.endswith(f'to its {move}')
    assert abs(centimetres(advice) - 7) <= 1  # back to the middle, where the room is even


def test_too_far_from_the_mat_it_is_told_closer(guide, geometry):
    advice = guide.advise(sighting(geometry, back=250.0), SHAPE)
    assert advice.move == parking.CLOSER
    assert 15 <= centimetres(advice) <= 25


def test_too_close_it_is_told_back_or_to_move_the_mat(guide, geometry):
    """At the table's edge the robot may have nowhere to go back to, so the mat is offered too."""
    advice = guide.advise(sighting(geometry, back=-90.0), SHAPE)
    assert advice.move == parking.BACK
    assert advice.instruction.endswith('or the mat away') and centimetres(advice) >= 3


@pytest.mark.parametrize('too_close_cm, needed_cm', [(7, 1), (10, 4), (20, 14)])
def test_back_goes_only_as_far_as_it_needs(guide, geometry, too_close_cm, needed_cm):
    """Seen at the robot (Marco, 2026-12-20): "back about 26 cm" where 2 or 3 would have done. Back used to go
    on to the middle of the room, about 6 cm behind where the pose was set up, where the cards are smaller and
    the table may have ended; now it goes as far as parks the robot, and 2 cm more for an "about" that falls
    short."""
    advice = guide.advise(sighting(geometry, back=-10.0 * too_close_cm), SHAPE)
    assert advice.move == parking.BACK
    assert needed_cm + 1 <= centimetres(advice) <= needed_cm + 3
    moved = sighting(geometry, back=-10.0 * (too_close_cm - centimetres(advice)))
    assert guide.advise(moved, SHAPE).ok


def test_a_robot_off_to_one_side_and_a_little_close_is_told_sideways_not_back(guide, geometry):
    """Moving back makes room on every side, the mat being smaller further away, so judged on all four sides
    it used to win: "back about 14 cm" for a robot 5 cm off to its right."""
    advice = guide.advise(sighting(geometry, sideways=50.0, back=-30.0), SHAPE)
    assert advice.move == parking.LEFT and abs(centimetres(advice) - 5) <= 1


def test_too_close_and_off_to_one_side_the_distance_comes_first_and_short(guide, geometry):
    """The distance scales the mat in the frame, so it is fixed first, the sideways move judged after it."""
    advice = guide.advise(sighting(geometry, sideways=120.0, back=-100.0), SHAPE)
    assert advice.move == parking.BACK and centimetres(advice) <= 9


@pytest.mark.parametrize('turned_left, move', [(10.0, parking.TURN_RIGHT), (-10.0, parking.TURN_LEFT)])
def test_a_turned_robot_is_told_to_turn_square_first(guide, geometry, turned_left, move):
    advice = guide.advise(sighting(geometry, turned_left=turned_left, sideways=30.0), SHAPE)
    assert advice.move == move
    # the edges lean the way the robot is turned: right ends lower when turned to its left
    assert (advice.tilt_degrees > 0) == (turned_left > 0)


def test_a_slightly_off_robot_is_parked_all_the_same(guide, geometry):
    """Parked a few centimetres off it reads every card as well: nothing to ask of anyone."""
    for robot in ({'sideways': 30.0}, {'back': -40.0}, {'back': 120.0}, {'turned_left': 3.0}):
        assert guide.advise(sighting(geometry, **robot), SHAPE).ok, robot


def test_following_the_advice_parks_the_robot_from_wherever_it_starts(guide, geometry):
    """The point of it all. A turn is taken 3 degrees at a time, a move without an amount 3 cm."""
    effects = {
        parking.LEFT: ('sideways', -10.0),
        parking.RIGHT: ('sideways', 10.0),
        parking.CLOSER: ('back', -10.0),
        parking.BACK: ('back', 10.0),
        parking.TURN_LEFT: ('turned_left', 3.0),
        parking.TURN_RIGHT: ('turned_left', -3.0),
    }
    for sideways in (-150.0, -60.0, 0.0, 90.0, 150.0):
        for back in (-100.0, 0.0, 150.0, 300.0):
            for turned_left in (-12.0, 0.0, 6.0, 12.0):
                robot = {'sideways': sideways, 'back': back, 'turned_left': turned_left}
                start = dict(robot)
                for _ in range(10):
                    advice = guide.advise(sighting(geometry, **robot), SHAPE)
                    if advice.ok:
                        break
                    key, step = effects[advice.move]
                    is_turn = key == 'turned_left'
                    robot[key] += step if is_turn else step * (centimetres(advice) or 3)
                assert advice.ok, (start, robot, advice)
                # never sent further back than it started or than the room needs
                assert robot['back'] <= max(start['back'], 50.0), (start, robot)


def test_one_marker_in_sight_says_which_way_the_rest_of_the_mat_is(guide, geometry):
    def alone(marker_id):
        missing = [other for other in geometry.marker_ids if other != marker_id]
        return MatLocation(None, [marker_id], missing, [], None, reason='one marker')

    for marker_id, corners in geometry.marker_corners_mm.items():
        x = numpy.mean(corners, axis=0)[0]
        expected = parking.RIGHT if x < geometry.width_mm / 2 else parking.LEFT
        assert guide.advise(alone(marker_id), SHAPE).move == expected


def test_no_marker_in_sight_asks_for_the_mat(guide):
    advice = guide.advise(MatLocation(None, [], [0, 1, 2, 3], [], None, reason='none'), SHAPE)
    assert advice.move == parking.FIND and 'No mat' in advice.instruction
    assert advice.room is None and advice.outline is None


def test_a_covered_marker_well_inside_the_frame_is_named(guide, geometry):
    location = sighting(geometry)
    covered = MatLocation(location.homography, [0, 1, 3], [2], [], 0.5)
    advice = guide.advise(covered, SHAPE)
    assert advice.move == parking.UNCOVER and advice.instruction == 'Uncover the near right marker'


def test_the_target_is_the_frame_less_the_room(guide):
    x, y, width, height = guide.target(SHAPE)
    assert (x, y) == (round(WIDTH * guide.minimum_room), round(HEIGHT * guide.minimum_room))
    assert (x + width, y + height) == (WIDTH - x, HEIGHT - y)


def test_the_room_must_be_a_share_of_the_frame(geometry):
    with pytest.raises(ValueError, match='minimum_room'):
        ParkingGuide(geometry=geometry, minimum_room=0.6, turn_tolerance_degrees=3.0)


def test_a_photograph_of_the_mat_is_read_the_same_as_its_model(guide, geometry, rendered_mat):
    """End to end on pixels: the shipped mat photographed through the model, found from the
    shrunk frame as the live view finds it, gives the advice the model's own sighting gives."""
    image, width_mm, _ = rendered_mat
    pixels_per_mm = image.shape[1] / width_mm
    for robot in ({}, {'sideways': 70.0}, {'back': 250.0}):
        to_image = mat_to_image(**robot) @ numpy.diag([1.0 / pixels_per_mm, 1.0 / pixels_per_mm, 1.0])
        table = (95, 110, 125)
        photo = cv2.warpPerspective(image, to_image, (WIDTH, HEIGHT), flags=cv2.INTER_AREA, borderValue=table)
        seen = guide.check(photo)
        modelled = sighting(geometry, **robot)
        advice = guide.advise(modelled, SHAPE)
        assert (seen.move, seen.instruction) == (advice.move, advice.instruction), robot
        # from two markers the far side is extrapolated, and a pixel's error there is a few
        # millimetres; from all four the room is measured
        tolerance = 0.005 if len(modelled.markers_found) == 4 else 0.02
        assert abs(seen.smallest_room - advice.smallest_room) < tolerance, robot
