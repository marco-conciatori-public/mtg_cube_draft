import numpy
import pytest

from mtg_cube_draft.runtime import card_image, perceptual_hash


def normalized(card_picture, seed, hash_size=perceptual_hash.DEFAULT_HASH_SIZE):
    return card_image.normalize_for_hashing(
        image=card_picture(seed=seed),
        output_size=perceptual_hash.image_size_for(hash_size),
    )


def test_a_sixteen_by_sixteen_hash_is_256_bits(card_picture):
    packed = perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=1), hash_size=16)

    assert packed.dtype == numpy.uint8
    assert len(packed) == 32
    assert perceptual_hash.hash_length_in_bytes(16) == 32


@pytest.mark.parametrize('hash_size', [8, 16])
def test_the_image_size_and_the_hash_size_stay_in_step(card_picture, hash_size):
    packed = perceptual_hash.perceptual_hash(
        image=normalized(card_picture, seed=1, hash_size=hash_size),
        hash_size=hash_size,
    )

    assert len(packed) == perceptual_hash.hash_length_in_bytes(hash_size)
    assert perceptual_hash.image_size_for(hash_size) == hash_size * 4


def test_an_image_of_the_wrong_size_is_rejected_rather_than_resized(card_picture):
    """
    A database and a robot that quietly disagree about this would produce hashes that never
    match, with no error anywhere to explain it.
    """
    wrong_size = card_image.normalize_for_hashing(image=card_picture(seed=1), output_size=32)

    with pytest.raises(ValueError, match='expects a 64x64'):
        perceptual_hash.perceptual_hash(image=wrong_size, hash_size=16)


def test_a_colour_image_is_rejected_because_normalization_should_have_happened_first(card_picture):
    with pytest.raises(ValueError, match='greyscale'):
        perceptual_hash.perceptual_hash(image=card_picture(seed=1, width=64, height=64))


def test_hashing_is_deterministic(card_picture):
    image = normalized(card_picture, seed=5)

    first = perceptual_hash.perceptual_hash(image=image)
    second = perceptual_hash.perceptual_hash(image=image)

    assert numpy.array_equal(first, second)


def test_roughly_half_the_bits_are_set_because_the_threshold_is_the_median(card_picture):
    """A hash that leaned one way would be wasting most of its 256 bits."""
    packed = perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=9))

    bits_set = int(numpy.unpackbits(packed).sum())
    assert 100 <= bits_set <= 156


def test_the_distance_between_a_hash_and_itself_is_zero(card_picture):
    packed = perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=2))

    assert perceptual_hash.hamming_distance(packed, packed) == 0


def test_different_pictures_land_far_apart(card_picture):
    first = perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=1))
    second = perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=2))

    distance = perceptual_hash.hamming_distance(first, second)
    assert 60 <= distance <= 256


def test_the_vectorised_distances_agree_with_the_single_one(card_picture):
    hashes = numpy.array(
        [perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=seed)) for seed in range(6)]
    )

    vectorised = perceptual_hash.hamming_distances(query=hashes[0], hashes=hashes)

    expected = [perceptual_hash.hamming_distance(hashes[0], row) for row in hashes]
    assert list(vectorised) == expected
    assert vectorised[0] == 0


def test_the_distance_matrix_agrees_with_the_single_one(card_picture):
    hashes = numpy.array(
        [perceptual_hash.perceptual_hash(image=normalized(card_picture, seed=seed)) for seed in range(5)]
    )

    matrix = perceptual_hash.hamming_distance_matrix(queries=hashes[:2], hashes=hashes)

    assert matrix.shape == (2, 5)
    assert matrix[1][3] == perceptual_hash.hamming_distance(hashes[1], hashes[3])
    # The diagonal of the block compared against itself.
    assert matrix[0][0] == 0 and matrix[1][1] == 0


@pytest.mark.parametrize('hash_size', [8, 16])
def test_the_batched_hash_is_bit_for_bit_the_single_one(card_picture, hash_size):
    """The matcher hashes its search crops in batches, so they must agree with the database."""
    images = numpy.array([normalized(card_picture, seed=seed, hash_size=hash_size) for seed in range(12)])

    batched = perceptual_hash.perceptual_hashes(images=images, hash_size=hash_size)

    expected = numpy.array(
        [perceptual_hash.perceptual_hash(image=image, hash_size=hash_size) for image in images]
    )
    assert numpy.array_equal(batched, expected)


def test_the_batched_hash_refuses_images_of_the_wrong_size(card_picture):
    images = numpy.zeros((2, 32, 32), dtype=numpy.uint8)

    with pytest.raises(ValueError, match='64x64'):
        perceptual_hash.perceptual_hashes(images=images, hash_size=16)
