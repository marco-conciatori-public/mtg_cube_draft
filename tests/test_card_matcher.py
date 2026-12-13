import numpy
import pytest

from mtg_cube_draft.runtime import perceptual_hash
from mtg_cube_draft.runtime.card_finder import CardSeed
from mtg_cube_draft.runtime.card_matcher import CardMatch, CardMatcher, PhotoView, SearchGrid
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocator

_TRUE_CENTRE = (210.0, 150.0)
_TRUE_ANGLE = 4.0


@pytest.fixture
def database(card_database):
    return card_database(seeds=range(8))


@pytest.fixture
def view(mat_scene, bordered_card_picture):
    mat_scene.place(bordered_card_picture(seed=5), centre_mm=_TRUE_CENTRE, angle_degrees=_TRUE_ANGLE)
    photo, _ = mat_scene.photograph()
    location = MatLocator(geometry=MatGeometry.load()).locate(photo)

    return PhotoView(image=photo, image_to_mat=location.homography)


def test_the_crop_at_the_true_pose_hashes_like_the_database_image(view, database):
    """
    The matcher cuts its crops its own way, so this is the normalization contract checked.

    What is left between the two is the synthetic photograph's blur and resampling: 12 bits when
    written, against more than 110 to any other card.
    """
    matcher = CardMatcher(database=database)
    crop = matcher.crops(view=view, poses=[(numpy.array(_TRUE_CENTRE), _TRUE_ANGLE)])

    query = perceptual_hash.perceptual_hashes(images=crop, hash_size=16)[0]

    distances = perceptual_hash.hamming_distances(query=query, hashes=database.hashes)
    assert list(database.names).index('Card 5') == int(numpy.argmin(distances))
    assert distances.min() <= 20


def test_a_grid_holds_every_shift_at_every_turn():
    grid = SearchGrid(reach_mm=3.0, step_mm=1.5, reach_degrees=2.0, step_degrees=2.0)

    poses = grid.poses(centre_mm=(100.0, 50.0), angle_degrees=0.0)

    assert len(poses) == len(grid) == 5 * 5 * 3
    angles = sorted({angle for _, angle in poses})
    assert angles == [-2.0, 0.0, 2.0]
    assert any(numpy.allclose(centre, (100.0, 50.0)) and angle == 0.0 for centre, angle in poses)


def test_a_grid_shifts_along_the_card_not_the_mat():
    grid = SearchGrid(reach_mm=1.0, step_mm=1.0, reach_degrees=0.0, step_degrees=1.0)

    centres = numpy.array([centre for centre, _ in grid.poses(centre_mm=(0.0, 0.0), angle_degrees=90.0)])

    # Turned a quarter, the card's x axis points down the mat.
    assert any(numpy.allclose(centre, (0.0, 1.0)) for centre in centres)
    assert numpy.allclose(numpy.abs(centres).max(), 1.0)


def test_a_seed_a_few_millimetres_off_is_pulled_onto_the_card(view, database):
    matcher = CardMatcher(database=database)
    seed = CardSeed(centre_mm=(_TRUE_CENTRE[0] + 3.0, _TRUE_CENTRE[1] - 2.5), angle_degrees=_TRUE_ANGLE + 2.0)

    match = matcher.refine(view=view, seed=seed, grid=matcher.narrow_grid)

    assert match.name == 'Card 5'
    assert matcher.accepts(match)
    assert numpy.hypot(*numpy.subtract(match.centre_mm, _TRUE_CENTRE)) < 0.8
    assert abs(match.angle_degrees - _TRUE_ANGLE) < 0.8


def test_a_seed_too_far_for_the_narrow_search_falls_back_to_the_wide_one(view, database):
    matcher = CardMatcher(database=database)
    seed = CardSeed(centre_mm=(_TRUE_CENTRE[0] + 10.0, _TRUE_CENTRE[1] + 9.0), angle_degrees=_TRUE_ANGLE)

    narrow = matcher.refine(view=view, seed=seed, grid=matcher.narrow_grid)
    match = matcher.match(view=view, seed=seed)

    assert not matcher.accepts(narrow)
    assert match.name == 'Card 5' and matcher.accepts(match)
    assert matcher.searches == 3


def test_the_runner_up_is_the_nearest_different_card(view, database):
    matcher = CardMatcher(database=database)

    match = matcher.match(view=view, seed=CardSeed(centre_mm=_TRUE_CENTRE, angle_degrees=_TRUE_ANGLE))

    assert match.runner_up_name != match.name
    assert match.runner_up_name.startswith('Card ')
    assert match.margin == match.runner_up_distance - match.distance


def test_with_no_other_card_the_runner_up_is_as_far_as_a_hash_can_be(view, card_database):
    matcher = CardMatcher(database=card_database(seeds=[5]))

    match = matcher.match(view=view, seed=CardSeed(centre_mm=_TRUE_CENTRE, angle_degrees=_TRUE_ANGLE))

    assert match.runner_up_name == ''
    assert match.runner_up_distance == 256


def test_a_match_reports_the_corners_of_the_card_itself():
    match = CardMatch(
        row=0,
        name='Card 0',
        oracle_id='oracle-0',
        distance=10,
        runner_up_name='Card 1',
        runner_up_distance=90,
        centre_mm=(100.0, 100.0),
        angle_degrees=180.0,
        card_size_mm=(63.0, 88.0),
    )

    corners = match.corners_mm()

    # Upside down, the card's own top left is the bottom right as the mat sees it.
    numpy.testing.assert_allclose(corners[0], (131.5, 144.0), atol=1e-4)


def test_an_empty_database_is_refused(database):
    empty = database.__class__(
        hashes=database.hashes[:0],
        names=database.names[:0],
        oracle_ids=database.oracle_ids[:0],
        scryfall_ids=database.scryfall_ids[:0],
        faces=database.faces[:0],
        hash_size=database.hash_size,
        inset_fraction=database.inset_fraction,
    )

    with pytest.raises(ValueError, match='empty'):
        CardMatcher(database=empty)
