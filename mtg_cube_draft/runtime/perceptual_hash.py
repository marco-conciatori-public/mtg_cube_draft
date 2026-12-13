"""
Perceptual hashing (pHash) and Hamming comparison.

pHash in three steps: take the DCT of a small greyscale image, keep only the top-left
low-frequency block, and record for each coefficient whether it is above the median. What
survives is the coarse structure of the picture, which is what makes it robust to the things
that vary between a Scryfall scan and a photograph of a sleeved card on a mat: brightness,
contrast, colour cast, print gamma, focus, JPEG artefacts. What it is **not** robust to is
reframing, which is why everything goes through :mod:`card_image` first.

16x16 gives a 256-bit hash. Nearest-neighbour over a few thousand of those is a matter of
microseconds, which is the whole argument for this approach over a neural network
(DESIGN.md section 2).

Written on ``cv2.dct`` rather than by taking on ``imagehash``: it is a dozen lines, and
imagehash would drag scipy and PyWavelets onto an ARM board to compute them.

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

import cv2
import numpy

# 16x16 coefficients, so 256 bits. A starting value; 0.10 settles it against real photos.
DEFAULT_HASH_SIZE = 16

# The image is hashed at four times the hash size, so the retained block really is the low
# frequency corner of a larger transform rather than most of a small one. This is the factor
# the reference implementations use.
_HIGH_FREQUENCY_FACTOR = 4

_BITS_PER_BYTE = 8


def image_size_for(hash_size=DEFAULT_HASH_SIZE):
    """Side of the square image a hash of this size expects. The only source of that number."""
    return hash_size * _HIGH_FREQUENCY_FACTOR


def hash_length_in_bytes(hash_size=DEFAULT_HASH_SIZE):
    """Packed length of a hash, so a database can size its array without hashing anything."""
    return hash_size * hash_size // _BITS_PER_BYTE


def perceptual_hash(image, hash_size=DEFAULT_HASH_SIZE):
    """
    Hash a normalized image, returning the bits packed into a ``uint8`` array.

    :param image: the square greyscale image from :func:`card_image.normalize_for_hashing`,
        whose side must be :func:`image_size_for` of this ``hash_size``. The size is checked
        rather than fixed up, because a database and a robot that quietly disagree about it
        would produce hashes that never match and no error to explain why.
    """
    expected_side = image_size_for(hash_size)
    if image.ndim != 2 or image.shape != (expected_side, expected_side):
        raise ValueError(
            f'A hash_size of {hash_size} expects a {expected_side}x{expected_side} greyscale '
            f'image, got shape {image.shape}. Normalize with card_image.normalize_for_hashing'
            '(output_size=perceptual_hash.image_size_for(hash_size)).'
        )

    # cv2.dct needs floating point, and float32 is both enough and what the board prefers.
    coefficients = cv2.dct(numpy.float32(image))
    low_frequencies = coefficients[:hash_size, :hash_size]

    # Median rather than mean, so that the bits stay balanced and one extreme coefficient
    # cannot drag the threshold past everything else. The [0][0] term is the image's mean
    # brightness and is always above the median, so one of the 256 bits is a constant; the
    # reference implementations keep it and it costs nothing to agree with them.
    bits = low_frequencies > numpy.median(low_frequencies)

    return numpy.packbits(bits.flatten())


def perceptual_hashes(images, hash_size=DEFAULT_HASH_SIZE):
    """
    :func:`perceptual_hash` of a whole stack of images at once, bit for bit the same.

    The card matcher (0.8) hashes a few hundred slightly different crops of every card while it
    searches for the exact pose, so one call per crop would spend most of its time in Python.
    Here the DCT is two matrix products over the stack instead. Only the low frequency block is
    ever computed, since that is all a hash keeps, and the matrix is the same orthonormal DCT-II
    that ``cv2.dct`` applies, so the coefficients agree to float rounding and the bits agree
    exactly (checked against :func:`perceptual_hash` in the tests).

    :param images: ``(count, side, side)`` greyscale stack, ``side`` being
        :func:`image_size_for` of ``hash_size``.
    :return: ``(count, hash_length_in_bytes(hash_size))`` packed ``uint8`` hashes.
    """
    side = image_size_for(hash_size)
    images = numpy.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (side, side):
        raise ValueError(
            f'A hash_size of {hash_size} expects a stack of {side}x{side} greyscale images, got '
            f'shape {images.shape}.'
        )

    transform = _low_frequency_dct_matrix(hash_size)
    coefficients = transform @ images.astype(numpy.float32) @ transform.T
    flattened = coefficients.reshape(len(images), -1)
    bits = flattened > numpy.median(flattened, axis=1, keepdims=True)

    return numpy.packbits(bits, axis=1)


def _low_frequency_dct_matrix(hash_size):
    """The first ``hash_size`` rows of the orthonormal DCT-II matrix ``cv2.dct`` uses."""
    side = image_size_for(hash_size)
    samples = numpy.arange(side)
    frequencies = numpy.arange(hash_size)[:, None]
    matrix = numpy.sqrt(2.0 / side) * numpy.cos(numpy.pi * (2 * samples + 1) * frequencies / (2 * side))
    matrix[0] /= numpy.sqrt(2.0)

    return matrix.astype(numpy.float32)


def hamming_distance(first, second):
    """Number of differing bits between two packed hashes."""
    return int(numpy.unpackbits(numpy.bitwise_xor(first, second)).sum())


def hamming_distances(query, hashes):
    """
    Distances from one packed hash to every row of a packed hash matrix.

    Vectorised because this is the operation the robot runs per card per frame: XOR the whole
    matrix at once, then count bits through a 256-entry table, which is far quicker than
    unpacking a few thousand rows into bits.
    """
    differences = numpy.bitwise_xor(hashes, query)

    return _BIT_COUNTS[differences].sum(axis=1)


def hamming_distance_matrix(queries, hashes):
    """
    Every distance between two sets of packed hashes, as a ``(queries, hashes)`` array.

    Feed it in blocks: the intermediate is one byte per hash byte per pair, so the whole
    database against itself at once would be gigabytes where a few hundred rows at a time is
    megabytes.
    """
    differences = numpy.bitwise_xor(hashes[None, :, :], queries[:, None, :])

    return _BIT_COUNTS[differences].sum(axis=2)


# Population count for every possible byte, built once. Indexing this with a uint8 array is
# how the bit counting stays inside numpy.
_BIT_COUNTS = numpy.unpackbits(numpy.arange(256, dtype=numpy.uint8)[:, None], axis=1).sum(axis=1)
