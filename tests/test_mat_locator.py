import cv2
import numpy
import pytest

from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocator

# Points spread over the whole mat, where the homography is checked against the truth.
_CHECK_POINTS_MM = numpy.array([[20.0, 20.0], [210.0, 148.5], [400.0, 20.0], [400.0, 277.0], [20.0, 277.0]])
# Every card pose downstream inherits this error, and the hash wants it well under a millimetre.
_TOLERANCE_MM = 0.3


@pytest.fixture(scope='module')
def geometry():
    return MatGeometry.load()


@pytest.fixture
def locator(geometry):
    return MatLocator(geometry=geometry)


def test_the_mat_is_located_to_a_fraction_of_a_millimetre(mat_scene, locator):
    photo, image_to_mat = mat_scene.photograph()

    location = locator.locate(photo)

    assert location.found
    assert location.markers_found == [0, 1, 2, 3]
    assert location.markers_missing == []
    assert location.reprojection_error_mm < _TOLERANCE_MM
    _assert_same_mapping(location, image_to_mat)


def test_a_duplicated_mat_id_is_trusted_nowhere(mat_scene, locator, geometry):
    """A copy of marker 1 on a card could be either one, so neither may place a corner of the mat."""
    mat_scene.paste(mat_scene.crop(geometry.quiet_zones_mm[1]), top_left_mm=(200.0, 140.0))
    photo, image_to_mat = mat_scene.photograph()

    location = locator.locate(photo)

    assert location.markers_duplicated == [1]
    assert location.markers_found == [0, 2, 3]
    assert location.markers_missing == [1]
    # Three markers are still enough, and the copy pulled nothing out of place.
    assert location.found
    _assert_same_mapping(location, image_to_mat)


def test_an_id_the_mat_does_not_use_is_ignored(mat_scene, locator):
    """Card art decodes as a stray valid id now and then; it must not count for anything."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, 7, 90)
    patch = cv2.copyMakeBorder(marker, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    mat_scene.paste(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), top_left_mm=(200.0, 140.0))
    photo, _ = mat_scene.photograph()

    location = locator.locate(photo)

    assert location.markers_found == [0, 1, 2, 3]
    assert location.markers_duplicated == []


def test_two_markers_are_not_enough_by_default(mat_scene, locator, geometry):
    for marker_id in (0, 1):
        mat_scene.fill(geometry.quiet_zones_mm[marker_id], colour=(38, 32, 30))
    photo, _ = mat_scene.photograph()

    location = locator.locate(photo)

    assert not location.found
    assert location.markers_found == [2, 3]
    assert '2 of the mat markers' in location.reason
    with pytest.raises(ValueError, match='not found'):
        location.image_to_mat(numpy.zeros((1, 2)))


def test_the_minimum_can_be_lowered(mat_scene, geometry):
    for marker_id in (0, 1):
        mat_scene.fill(geometry.quiet_zones_mm[marker_id], colour=(38, 32, 30))
    photo, _ = mat_scene.photograph()

    location = MatLocator(geometry=geometry, minimum_markers=2).locate(photo)

    assert location.found


def test_a_blank_image_finds_nothing(locator):
    location = locator.locate(numpy.full((600, 800, 3), 128, numpy.uint8))

    assert not location.found
    assert location.markers_missing == [0, 1, 2, 3]


def test_the_minimum_must_be_possible(geometry):
    with pytest.raises(ValueError, match='between 1 and the 4 markers'):
        MatLocator(geometry=geometry, minimum_markers=5)


def test_mat_and_image_points_map_back_and_forth(mat_scene, locator):
    photo, _ = mat_scene.photograph()
    location = locator.locate(photo)

    round_trip = location.image_to_mat(location.mat_to_image(_CHECK_POINTS_MM))

    numpy.testing.assert_allclose(round_trip, _CHECK_POINTS_MM, atol=1e-6)


def _assert_same_mapping(location, image_to_mat):
    """The located homography puts every check point where the true one does."""
    pixels = cv2.perspectiveTransform(_CHECK_POINTS_MM.reshape(1, -1, 2), numpy.linalg.inv(image_to_mat))[0]

    found = location.image_to_mat(pixels)

    assert numpy.abs(found - _CHECK_POINTS_MM).max() < _TOLERANCE_MM
