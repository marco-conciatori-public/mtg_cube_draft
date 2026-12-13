import cv2
import numpy
import pytest

from mtg_cube_draft.runtime.card_recogniser import CardRecogniser
from mtg_cube_draft.runtime.mat_geometry import MatGeometry

# The cards in the test database. Anything else laid on the mat is a card the robot has never seen.
_KNOWN_SEEDS = range(12)
# The search ends on a 0.4 mm and 0.4 degree grid, and the hash cannot tell apart poses much
# closer than that. The tolerances are the step and a little more.
_CENTRE_TOLERANCE_MM = 0.8
_ANGLE_TOLERANCE_DEGREES = 0.8


@pytest.fixture
def database(card_database):
    return card_database(seeds=_KNOWN_SEEDS)


@pytest.fixture
def recogniser(database):
    """The shipped recognition config, so a committed value that breaks recognition fails here."""
    return CardRecogniser.from_config(geometry=MatGeometry.load(), database=database)


def test_cards_are_named_and_placed_where_they_lie(mat_scene, bordered_card_picture, recogniser):
    laid = {
        'Card 1': ((72.0, 55.0), 0.0),
        'Card 4': ((210.0, 150.0), 8.0),
        'Card 7': ((348.0, 244.0), -5.0),
    }
    for name, (centre, angle) in laid.items():
        mat_scene.place(
            bordered_card_picture(seed=int(name.split()[1])), centre_mm=centre, angle_degrees=angle
        )
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert sorted(recognition.names) == sorted(laid)
    assert recognition.rejected == []
    # Handed over for diagnosis, at the scale it was made at, and holding the three faces.
    assert recognition.face_mask_pixels_per_mm == recogniser.finder.pixels_per_mm
    assert recognition.face_mask[round(150 * 4.0), round(210 * 4.0)] == 255
    for card in recognition.cards:
        centre, angle = laid[card.name]
        assert numpy.hypot(*numpy.subtract(card.centre_mm, centre)) < _CENTRE_TOLERANCE_MM
        assert abs(card.angle_degrees - angle) < _ANGLE_TOLERANCE_DEGREES
        assert card.margin >= recogniser.matcher.minimum_margin


def test_a_card_upside_down_is_recognised_and_reported_upside_down(
    mat_scene, bordered_card_picture, recogniser
):
    mat_scene.place(bordered_card_picture(seed=3), centre_mm=(140.0, 150.0), angle_degrees=177.0)
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert recognition.names == ['Card 3']
    assert abs(recognition.cards[0].angle_degrees - 177.0) < _ANGLE_TOLERANCE_DEGREES


def test_cards_whose_sleeves_touch_are_both_found(mat_scene, bordered_card_picture, recogniser):
    mat_scene.place(bordered_card_picture(seed=5), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=6), centre_mm=(206.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert sorted(recognition.names) == ['Card 5', 'Card 6']


def test_cards_in_white_sleeves_side_by_side_are_both_found(mat_scene, bordered_card_picture, recogniser):
    """
    White sleeves mark as face, so the two cards are one blob, and one big enough to look like three.

    The split into three puts no seed near the first card; finding the second and erasing it is
    what leaves the first as a blob of its own.
    """
    for seed, centre in ((3, (140.0, 150.0)), (4, (207.0, 152.0))):
        mat_scene.place(
            bordered_card_picture(seed=seed),
            centre_mm=centre,
            angle_degrees=10.0,
            sleeve_colour=(235, 235, 235),
        )
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert sorted(recognition.names) == ['Card 3', 'Card 4']


def test_the_same_photo_gives_the_same_result_whatever_ran_before(
    mat_scene, bordered_card_picture, recogniser
):
    """Splitting merged blobs is randomised; a harness that scored differently run to run would mislead."""
    for seed, centre in ((3, (140.0, 150.0)), (4, (207.0, 152.0))):
        mat_scene.place(
            bordered_card_picture(seed=seed),
            centre_mm=centre,
            angle_degrees=10.0,
            sleeve_colour=(235, 235, 235),
        )
    photo, _ = mat_scene.photograph()

    first = recogniser.recognise(photo)
    cv2.setRNGSeed(987654)
    cv2.kmeans(
        numpy.random.rand(50, 2).astype(numpy.float32),
        3,
        None,
        (cv2.TERM_CRITERIA_MAX_ITER, 5, 0),
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    second = recogniser.recognise(photo)

    assert [(card.name, card.centre_mm, card.distance) for card in first.cards] == [
        (card.name, card.centre_mm, card.distance) for card in second.cards
    ]
    assert first.searches == second.searches


def test_a_card_outside_the_database_is_rejected_not_guessed(mat_scene, bordered_card_picture, recogniser):
    mat_scene.place(bordered_card_picture(seed=2), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=99), centre_mm=(280.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert recognition.names == ['Card 2']
    assert len(recognition.rejected) == 1
    stranger = recognition.rejected[0]
    assert not recogniser.matcher.accepts(stranger)
    # Still reported where it lies, so the robot can say which card it could not read: on the
    # stranger's own card. Not much closer than that, since a card the database lacks has no
    # true pose to find; over twelve strangers the search landed up to 12 mm off, at full
    # resolution and at half alike.
    offset_x, offset_y = numpy.abs(numpy.subtract(stranger.centre_mm, (280.0, 150.0)))
    assert offset_x < 63.0 / 2 and offset_y < 88.0 / 2


def test_an_empty_mat_has_no_cards(mat_scene, recogniser):
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert recognition.location.found
    assert recognition.cards == []
    assert recognition.rejected == []


def test_the_location_maps_the_photo_as_passed_in_whatever_it_was_shrunk_to(mat_scene, recogniser):
    """The shipped config halves every photo; a caller still draws on its own, full-size one."""
    assert recogniser.processing_scale == 0.5
    photo, image_to_mat = mat_scene.photograph()
    pixels = numpy.array([[300.0, 250.0], [1100.0, 800.0], [1900.0, 1400.0]])

    recognition = recogniser.recognise(photo)

    truth = cv2.perspectiveTransform(pixels.reshape(1, -1, 2), image_to_mat)[0]
    assert numpy.abs(recognition.location.image_to_mat(pixels) - truth).max() < 0.5


def test_a_scale_that_would_enlarge_is_refused(recogniser):
    with pytest.raises(ValueError, match='processing_scale'):
        CardRecogniser(
            locator=recogniser.locator,
            finder=recogniser.finder,
            matcher=recogniser.matcher,
            processing_scale=2.0,
        )


def test_without_the_mat_nothing_is_attempted(recogniser):
    recognition = recogniser.recognise(numpy.full((600, 800, 3), 128, numpy.uint8))

    assert not recognition.location.found
    assert recognition.cards == []
    assert recognition.searches == 0


def test_one_card_found_twice_is_reported_once(database, bordered_card_picture, mat_scene, recogniser):
    """A cube holds one copy of each card, so a second sighting is a mistake, never a second copy."""
    mat_scene.place(bordered_card_picture(seed=8), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=8), centre_mm=(280.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo)

    assert recognition.names == ['Card 8']
    assert [card.name for card in recognition.rejected] == ['Card 8']
