"""
Turn a card image into the exact form the perceptual hash expects.

**This module is the contract between the database and the robot.** A pHash only matches when
both sides were framed identically, so the images hashed into the database (0.6) and the cards
photographed on the mat (0.8) have to come through here, with the same parameters, or every
distance is large and nothing ever matches. That is the whole reason this is one function in
one place rather than two that look alike.

The inset crop is the interesting step. The contour detector finds the **sleeve** outline, not
the card: a Dragon Shield sleeve is ~66x91mm around a ~63x88mm card, so the card content sits
inset by ~1.5mm per edge (see DESIGN.md section 5). Cropping a fixed fraction off all edges
normalizes that away, and as a bonus removes the card's own black border, which differs
between old and modern frames.

One caveat for the 0.10 threshold work, since the arithmetic is not quite symmetric: 4% of a
database image is 4% of the 63mm card, ~2.5mm, while 4% of a captured image is 4% of the 66mm
sleeve, ~2.6mm, of which ~1.5mm is sleeve and only ~1.1mm is card. So the two sides do not
crop the same amount of *card*, they differ by ~1.4mm, about 2% of the width, which is a pixel
or so at hashing resolution. Low-frequency DCT tolerates that, but if 0.9 shows distances
sitting higher than expected, a separate inset per side is the first thing to try.

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

import cv2
import numpy

# Fraction cropped off each edge before hashing. A starting value, not a settled one: 0.10
# tunes it against real photos, which is why it reaches here from a config file rather than
# being written into the code.
DEFAULT_INSET_FRACTION = 0.04

# Below this many pixels a side, a crop has nothing left worth hashing.
_MINIMUM_SIDE_PIXELS = 8


def normalize_for_hashing(image, inset_fraction=DEFAULT_INSET_FRACTION, output_size=64):
    """
    Crop the inset, drop to greyscale, resize to the square the hash wants.

    :param image: a card, already rectified to a flat front-on view. A database image arrives
        that way; a captured one gets there by being perspective-warped first (0.8).
    :param inset_fraction: fraction of width and height removed from **each** edge.
    :param output_size: side of the square handed to the hash. Always
        ``perceptual_hash.image_size_for(hash_size)``, never a number of its own choosing.
    :return: a single channel ``uint8`` image, ``output_size`` x ``output_size``.
    """
    cropped = inset_crop(image=image, inset_fraction=inset_fraction)
    greyscale = to_greyscale(cropped)

    # INTER_AREA is the right filter for shrinking: it averages the pixels being discarded
    # rather than sampling one of them, so the result does not depend on where the grid landed.
    return cv2.resize(greyscale, (output_size, output_size), interpolation=cv2.INTER_AREA)


def inset_crop(image, inset_fraction=DEFAULT_INSET_FRACTION):
    """Remove ``inset_fraction`` of the width and height from each of the four edges."""
    if not 0.0 <= inset_fraction < 0.5:
        raise ValueError(
            'inset_fraction must be at least 0 and below 0.5, since it is removed from both '
            f'edges of each axis. Got {inset_fraction}.'
        )

    height, width = image.shape[:2]
    inset_rows = round(height * inset_fraction)
    inset_columns = round(width * inset_fraction)
    remaining_height = height - 2 * inset_rows
    remaining_width = width - 2 * inset_columns
    if remaining_height < _MINIMUM_SIDE_PIXELS or remaining_width < _MINIMUM_SIDE_PIXELS:
        raise ValueError(
            f'Cropping {inset_fraction} off each edge of a {width}x{height} image leaves '
            f'{remaining_width}x{remaining_height}, which is too small to hash.'
        )

    return image[inset_rows : inset_rows + remaining_height, inset_columns : inset_columns + remaining_width]


def to_greyscale(image):
    """Single channel, whatever came in. Colour is discarded before hashing anyway."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        # Alpha would otherwise be averaged into the brightness as if it were a colour.
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    raise ValueError(f'Expected a greyscale, BGR or BGRA image, got shape {image.shape}.')


def read_image(path):
    """
    Read an image from disk as BGR.

    ``cv2.imread`` returns None for a missing or unreadable file rather than raising, and a
    None flowing onwards becomes an error somewhere far less informative than here.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'OpenCV could not read an image from "{path}".')

    return numpy.asarray(image)
