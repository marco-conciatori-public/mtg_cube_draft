import numpy
import pytest

from mtg_cube_draft.runtime.card_finder import CardFinder, CardSeed, normalise_angle, rectangle_corners
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocator

_FIELD_COLOUR = (38, 32, 30)


@pytest.fixture(scope='module')
def geometry():
    return MatGeometry.load()


def face_map_of(mat_scene, geometry):
    photo, _ = mat_scene.photograph()
    location = MatLocator(geometry=geometry).locate(photo)

    return CardFinder(geometry=geometry).face_map(image=photo, location=location)


def nearest_seed(seeds, centre_mm, angle_degrees):
    """Distance in mm to the closest seed whose axes agree with the angle to within 3 degrees."""
    distances = [
        numpy.hypot(*numpy.subtract(seed.centre_mm, centre_mm))
        for seed in seeds
        if _axis_difference(seed.angle_degrees, angle_degrees) <= 3.0
    ]

    return min(distances, default=numpy.inf)


def _axis_difference(first, second):
    difference = abs(first - second) % 90.0

    return min(difference, 90.0 - difference)


@pytest.mark.parametrize(
    ('angle', 'expected'),
    [(0.0, 0.0), (90.0, 90.0), (-90.0, 90.0), (135.0, -45.0), (-135.0, 45.0), (270.0, 90.0)],
)
def test_angles_fold_into_one_half_turn(angle, expected):
    """A card's axes repeat every half turn; which way up it lies is for the matcher to find."""
    assert normalise_angle(angle) == expected


def test_rectangle_corners_run_clockwise_from_the_top_left():
    corners = rectangle_corners(centre_mm=(10.0, 20.0), angle_degrees=0.0, size_mm=(4.0, 6.0))

    assert corners.tolist() == [[8.0, 17.0], [12.0, 17.0], [12.0, 23.0], [8.0, 23.0]]


def test_a_card_turned_a_quarter_turn_has_its_top_on_the_right():
    """Positive angles turn clockwise as seen on the mat, since its y axis points down."""
    corners = rectangle_corners(centre_mm=(0.0, 0.0), angle_degrees=90.0, size_mm=(4.0, 6.0))

    numpy.testing.assert_allclose(corners[0], [3.0, -2.0], atol=1e-6)


def test_the_paper_margin_and_the_marker_patches_are_not_faces(mat_scene, geometry):
    face_map = face_map_of(mat_scene, geometry)

    assert face_map.blobs() == []


def test_a_whole_face_is_one_seed_at_its_centre(mat_scene, bordered_card_picture, geometry):
    mat_scene.place(bordered_card_picture(seed=1), centre_mm=(140.0, 150.0), angle_degrees=6.0)
    face_map = face_map_of(mat_scene, geometry)

    (blob,) = face_map.blobs()
    seeds = face_map.seeds(blob)

    assert len(seeds) == 1
    assert nearest_seed(seeds, (140.0, 150.0), 6.0) < 1.5


def test_a_half_dark_face_gets_a_seed_near_the_card_centre(mat_scene, bordered_card_picture, geometry):
    """Dark art leaves only part of the face marked; the card can extend past it either way."""
    picture = bordered_card_picture(seed=2)
    picture[picture.shape[0] // 2 :] = _FIELD_COLOUR
    mat_scene.place(picture, centre_mm=(210.0, 150.0), angle_degrees=-4.0)
    face_map = face_map_of(mat_scene, geometry)

    (blob,) = face_map.blobs()
    seeds = face_map.seeds(blob)

    assert len(seeds) > 1
    assert nearest_seed(seeds, (210.0, 150.0), -4.0) < 3.0


def test_two_thinned_faces_with_the_area_of_one_still_get_a_seed_each(
    mat_scene, bordered_card_picture, geometry
):
    """As the two proxies under the lamp in photo_006: one blob, two cards wide, one card's area."""
    for seed, centre in ((5, (140.0, 150.0)), (6, (210.0, 150.0))):
        picture = bordered_card_picture(seed=seed)
        picture[picture.shape[0] * 2 // 5 :] = _FIELD_COLOUR
        mat_scene.place(picture, centre_mm=centre, angle_degrees=0.0)
    mat_scene.fill((165.0, 112.0, 20.0, 10.0), colour=(225, 225, 225))
    face_map = face_map_of(mat_scene, geometry)

    (blob,) = face_map.blobs()
    seeds = face_map.seeds(blob)

    # Between the two, where the blob's centre is, neither card would be found.
    assert nearest_seed(seeds, (140.0, 150.0), 0.0) < 4.0
    assert nearest_seed(seeds, (210.0, 150.0), 0.0) < 4.0


def test_merged_faces_are_split_into_one_seed_per_card(mat_scene, bordered_card_picture, geometry):
    """Glare across the gap between two cards joins their faces; each card still needs its own seed."""
    for seed, centre in ((3, (140.0, 150.0)), (4, (206.0, 150.0))):
        mat_scene.place(bordered_card_picture(seed=seed), centre_mm=centre, angle_degrees=0.0)
    mat_scene.fill((165.0, 140.0, 16.0, 12.0), colour=(225, 225, 225))
    face_map = face_map_of(mat_scene, geometry)

    (blob,) = face_map.blobs()
    seeds = face_map.seeds(blob)

    assert nearest_seed(seeds, (140.0, 150.0), 0.0) < 4.0
    assert nearest_seed(seeds, (206.0, 150.0), 0.0) < 4.0


def test_erasing_a_card_removes_its_blob(mat_scene, bordered_card_picture, geometry):
    mat_scene.place(bordered_card_picture(seed=1), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    face_map = face_map_of(mat_scene, geometry)

    face_map.erase(rectangle_corners(centre_mm=(140.0, 150.0), angle_degrees=0.0, size_mm=(74.0, 99.0)))

    assert face_map.blobs() == []


def test_seeds_this_close_are_the_same_attempt():
    first = CardSeed(centre_mm=(100.0, 100.0), angle_degrees=1.0)
    nearby = CardSeed(centre_mm=(100.4, 99.6), angle_degrees=0.5)
    turned = CardSeed(centre_mm=(100.0, 100.0), angle_degrees=90.0)

    assert first.key() == nearby.key()
    assert first.key() != turned.key()
