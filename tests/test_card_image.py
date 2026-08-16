import cv2
import numpy
import pytest

from mtg_cube_draft.runtime import card_image, perceptual_hash


def test_the_inset_is_removed_from_all_four_edges(card_picture):
    picture = card_picture(seed=1, width=100, height=200)

    cropped = card_image.inset_crop(image=picture, inset_fraction=0.1)

    # 10% off each edge of each axis leaves 80%.
    assert cropped.shape[:2] == (160, 80)


def test_a_zero_inset_leaves_the_image_alone(card_picture):
    picture = card_picture(seed=1, width=100, height=200)

    assert numpy.array_equal(card_image.inset_crop(image=picture, inset_fraction=0.0), picture)


@pytest.mark.parametrize('inset_fraction', [-0.01, 0.5, 0.9])
def test_an_inset_that_cannot_be_taken_from_both_edges_is_rejected(card_picture, inset_fraction):
    with pytest.raises(ValueError, match='inset_fraction'):
        card_image.inset_crop(image=card_picture(seed=1), inset_fraction=inset_fraction)


def test_cropping_a_tiny_image_to_nothing_is_rejected(card_picture):
    picture = card_picture(seed=1, width=10, height=10)

    with pytest.raises(ValueError, match='too small to hash'):
        card_image.inset_crop(image=picture, inset_fraction=0.45)


@pytest.mark.parametrize('channels', [1, 3, 4])
def test_greyscale_accepts_every_shape_opencv_might_hand_over(channels):
    shape = (20, 10) if channels == 1 else (20, 10, channels)
    image = numpy.full(shape, 128, dtype=numpy.uint8)

    greyscale = card_image.to_greyscale(image)

    assert greyscale.ndim == 2
    assert greyscale.shape == (20, 10)


def test_an_image_with_an_unexpected_channel_count_is_rejected():
    with pytest.raises(ValueError, match='greyscale, BGR or BGRA'):
        card_image.to_greyscale(numpy.zeros((5, 5, 2), dtype=numpy.uint8))


def test_normalization_produces_exactly_what_the_hash_expects(card_picture):
    normalized = card_image.normalize_for_hashing(image=card_picture(seed=1), output_size=64)

    assert normalized.shape == (64, 64)
    assert normalized.dtype == numpy.uint8
    # The pair has to agree, and this is the only place that can be checked without a database.
    perceptual_hash.perceptual_hash(image=normalized, hash_size=16)


def hash_of(picture):
    return perceptual_hash.perceptual_hash(image=card_image.normalize_for_hashing(image=picture))


# Bounds rather than equality, because a perceptual hash is approximate by construction and
# demanding an exact match would be testing a coincidence. What has to hold is the gap: a
# distortion costs a handful of bits where a different card costs a hundred. Measured on the
# real Scryfall images, halving the resolution costs 2 to 4 bits and a brightness shift under
# 16, while two different cards sit ~120 apart.
_DISTORTION_BUDGET_BITS = 16
_DIFFERENT_CARD_FLOOR_BITS = 60


def test_the_same_card_at_a_different_resolution_hashes_almost_identically(card_picture):
    """
    The point of the whole module: a database scan and a captured photo are never the same
    size, so normalization has to erase the difference before the hash sees it.
    """
    full_size = card_picture(seed=7, width=488, height=680)
    smaller = cv2.resize(full_size, (244, 340), interpolation=cv2.INTER_AREA)

    distance = perceptual_hash.hamming_distance(hash_of(full_size), hash_of(smaller))

    assert distance <= _DISTORTION_BUDGET_BITS


def test_normalization_survives_the_brightness_shift_between_a_scan_and_a_photo(card_picture):
    picture = card_picture(seed=11)
    dimmer = numpy.clip(picture.astype(numpy.int16) - 40, 0, 255).astype(numpy.uint8)

    distance = perceptual_hash.hamming_distance(hash_of(picture), hash_of(dimmer))

    assert distance <= _DISTORTION_BUDGET_BITS


def test_a_distorted_card_stays_far_closer_to_itself_than_to_another_card(card_picture):
    """The margin the whole recognition approach rests on, in one assertion."""
    picture = card_picture(seed=7)
    blurred = cv2.GaussianBlur(picture, (7, 7), 0)
    other_card = card_picture(seed=2)

    to_itself = perceptual_hash.hamming_distance(hash_of(picture), hash_of(blurred))
    to_another = perceptual_hash.hamming_distance(hash_of(picture), hash_of(other_card))

    assert to_itself <= _DISTORTION_BUDGET_BITS
    assert to_another >= _DIFFERENT_CARD_FLOOR_BITS
    assert to_another > to_itself * 3


def test_two_different_cards_do_not_normalize_to_the_same_hash(card_picture):
    distance = perceptual_hash.hamming_distance(hash_of(card_picture(seed=1)), hash_of(card_picture(seed=2)))

    assert distance >= _DIFFERENT_CARD_FLOOR_BITS


def test_an_unreadable_image_says_which_file_rather_than_returning_none(tmp_path):
    """cv2.imread returns None instead of raising, and a None travels a long way before it fails."""
    with pytest.raises(OSError, match='could not read'):
        card_image.read_image(tmp_path / 'absent.jpg')


def test_a_written_image_reads_back(written_card_picture):
    path = written_card_picture(seed=3, file_name='card.jpg')

    image = card_image.read_image(path)

    assert image.ndim == 3
    assert image.shape[2] == 3
