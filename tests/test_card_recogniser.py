import cv2
import numpy
import pytest

from mtg_cube_draft.runtime import card_image, hash_database, perceptual_hash
from mtg_cube_draft.runtime.card_matcher import CardMatch
from mtg_cube_draft.runtime.card_recogniser import CardRecogniser, Recognition
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation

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
    assert recognition.unread == [stranger]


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


def test_locating_alone_maps_the_photo_as_recognising_does(mat_scene, recogniser):
    photo, _ = mat_scene.photograph()
    pixels = numpy.array([[300.0, 250.0], [1100.0, 800.0], [1900.0, 1400.0]])

    location = recogniser.locate(photo)

    assert location.found
    expected = recogniser.recognise(photo).location.image_to_mat(pixels)
    assert numpy.abs(location.image_to_mat(pixels) - expected).max() < 1e-6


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
    # which of the two is the real one the robot cannot know, so the other is one it could not read
    assert recognition.unread == recognition.rejected


def _match(name: str, distance: int, centre_mm: tuple[float, float]) -> CardMatch:
    return CardMatch(
        row=0,
        name=name,
        oracle_id=name,
        distance=distance,
        runner_up_name='Other',
        runner_up_distance=distance + 5,
        centre_mm=centre_mm,
        angle_degrees=0.0,
        card_size_mm=(63.0, 88.0),
    )


def _recognition(cards: list[CardMatch], rejected: list[CardMatch]) -> Recognition:
    location = MatLocation(
        homography=numpy.eye(3),
        markers_found=[0],
        markers_missing=[],
        markers_duplicated=[],
        reprojection_error_mm=0.0,
    )

    return Recognition(location=location, cards=cards, rejected=rejected, seconds=1.0, searches=4)


def test_each_unread_card_is_reported_once_and_a_read_one_never():
    """A blob is tried seed by seed, so one unreadable card can leave several rejections, and a
    card that was read in the end can leave some from before."""
    recognition = _recognition(
        cards=[_match('Read', distance=40, centre_mm=(100.0, 100.0))],
        rejected=[
            _match('Early guess', distance=75, centre_mm=(104.0, 98.0)),  # the read card, before it was read
            _match('Second seed', distance=80, centre_mm=(252.0, 101.0)),
            _match('First seed', distance=72, centre_mm=(250.0, 100.0)),
            _match('Alone', distance=90, centre_mm=(380.0, 230.0)),
        ],
    )

    assert [spot.name for spot in recognition.unread] == ['First seed', 'Alone']


def test_a_guess_across_two_read_cards_is_not_a_card_unread():
    """Two cards whose faces ran into one blob leave a guess between them, before either is read:
    under half of it on each, nearly all of it on the two together. Counted as a card, it made a
    pack of 12 one of 13 at the robot and lost the draft's last pick (2026-12-21, these poses)."""
    recognition = _recognition(
        cards=[
            _match('Above', distance=40, centre_mm=(136.8, 151.6)),
            _match('Below', distance=16, centre_mm=(139.1, 247.0)),
        ],
        rejected=[
            _match('Between', distance=72, centre_mm=(134.4, 195.4)),
            _match('Beside', distance=74, centre_mm=(193.0, 200.0)),  # its edge on both, as laid askew
        ],
    )

    assert [spot.name for spot in recognition.unread] == ['Beside']


# ----------------------------------------------------------------------------------------- a second chance


@pytest.fixture
def twin_recogniser(bordered_card_picture):
    """The test cards, plus a near-twin of Card 3 named 'Twin': six of its colour blocks changed,
    which leaves a photo of Card 3 nearest its own image, 12 bits off, but the twin only 6 bits
    further, under the margin, so Card 3 is not read (measured on the synthetic mat)."""
    twin = bordered_card_picture(seed=3).copy()
    generator = numpy.random.RandomState(1006)
    block_height, block_width = twin.shape[0] // 34, twin.shape[1] // 24
    for _ in range(6):
        row, column = generator.randint(4, 30), generator.randint(3, 21)
        twin[
            row * block_height : (row + 1) * block_height, column * block_width : (column + 1) * block_width
        ] = generator.randint(0, 256, 3)
    pictures = [(f'Card {seed}', f'oracle-{seed}', bordered_card_picture(seed=seed)) for seed in _KNOWN_SEEDS]
    rows = []
    for name, oracle_id, picture in [*pictures, ('Twin', 'oracle-twin', twin)]:
        normalized = card_image.normalize_for_hashing(image=picture, inset_fraction=0.04)
        identity = {'name': name, 'oracle_id': oracle_id, 'scryfall_id': f'print-{name}', 'face': 'front'}
        rows.append((perceptual_hash.perceptual_hash(image=normalized, hash_size=16), identity))
    database = hash_database.from_rows(rows=rows, hash_size=16, inset_fraction=0.04)

    return CardRecogniser.from_config(geometry=MatGeometry.load(), database=database)


def test_a_card_not_read_is_read_among_the_cards_the_draft_expects(
    mat_scene, bordered_card_picture, twin_recogniser
):
    mat_scene.place(bordered_card_picture(seed=3), centre_mm=(200.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=5), centre_mm=(320.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()
    assert twin_recogniser.recognise(photo).names == ['Card 5']

    recognition = twin_recogniser.recognise(photo, candidates={'oracle-3', 'oracle-5', 'oracle-7'})

    assert sorted(recognition.names) == ['Card 3', 'Card 5']
    assert recognition.unread == []
    card = next(card for card in recognition.cards if card.name == 'Card 3')
    offset_x, offset_y = numpy.abs(numpy.subtract(card.centre_mm, (200.0, 150.0)))
    assert offset_x < _CENTRE_TOLERANCE_MM and offset_y < _CENTRE_TOLERANCE_MM


def test_a_card_that_is_none_of_the_expected_stays_unread(mat_scene, bordered_card_picture, recogniser):
    mat_scene.place(bordered_card_picture(seed=99), centre_mm=(200.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = recogniser.recognise(photo, candidates={'oracle-2', 'oracle-4'})

    assert recognition.names == [] and len(recognition.unread) == 1


def test_a_card_read_is_never_read_again_against_the_expected(mat_scene, bordered_card_picture, recogniser):
    """A read that contradicts the draft is the draft state's to doubt, not the recogniser's to overrule."""
    mat_scene.place(bordered_card_picture(seed=2), centre_mm=(200.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    assert recogniser.recognise(photo, candidates={'oracle-4'}).names == ['Card 2']


def test_a_near_twin_among_the_expected_still_keeps_the_card_unread(
    mat_scene, bordered_card_picture, twin_recogniser
):
    """The margin holds among the expected cards too: the twin is as near as it was."""
    mat_scene.place(bordered_card_picture(seed=3), centre_mm=(200.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = twin_recogniser.recognise(photo, candidates={'oracle-3', 'oracle-twin'})

    assert recognition.names == [] and len(recognition.unread) == 1


def test_the_expected_cards_never_give_one_name_twice(mat_scene, bordered_card_picture, twin_recogniser):
    mat_scene.place(bordered_card_picture(seed=3), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=3), centre_mm=(280.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()

    recognition = twin_recogniser.recognise(photo, candidates={'oracle-3'})

    assert recognition.names == ['Card 3'] and len(recognition.unread) == 1
