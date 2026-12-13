"""
Turn a card image into the exact form the perceptual hash expects.

**This module is the contract between the database and the robot.** A pHash only matches when
both sides were framed identically, so the images hashed into the database (0.6) and the cards
photographed on the mat (0.8) have to come through here, with the same parameters, or every
distance is large and nothing ever matches. That is the whole reason this is one function in
one place rather than two that look alike.

The inset crop discards the card's own edge: the black border, which differs between old and
modern frames, and the outermost millimetre or two, where a photograph's crop is least sure.

**The photographed side does not call this function, but it does the same three steps.** The
card matcher (0.8, :mod:`card_matcher`) cuts each card out of the photograph as a rotated quad,
which an upright crop cannot express, so it warps the window straight from the photograph
instead: the 63 x 88 mm card at its refined pose, inset by the database's own
``inset_fraction``, greyscale, shrunk to the same size with the same INTER_AREA. Both values
are read from the database file, so the two sides cannot be configured apart, and a test checks
that the two paths hash a card alike. Since 0.8 the window is the card itself rather than the
sleeve, so the inset now takes the same share of card off both sides (DESIGN.md section 5).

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
