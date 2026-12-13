"""
Find roughly where the cards are: the first half of recognition, the matcher being the second.

**Rough is the point.** The hash cannot be given a card outline traced from the photograph,
because no outline in it is precise enough: measured on the 0.7 photographs, a pose 1 mm off
costs 10 to 15 bits of 256 and 3 mm off makes a card as far from itself as from any other. A card
also sits up to 1.5 mm off-centre in its sleeve, and its black border varies by a millimetre
between printings. So this module only proposes **seeds**, a centre and an angle good to a few
millimetres and degrees, and :mod:`card_matcher` finds the exact pose by searching for the one
whose hash is closest to the database (DESIGN.md section 2).

**What it looks for is the card face, not the outline.** On the printed mat, under ordinary
light, a black sleeve and a card's black border photograph as the same grey as the field, and
the only trace of a sleeve's edge is a thin dark line (DESIGN.md section 4.2). The face inside
the border does stand out: everything whose colour differs enough from the field is marked,
after modelling the field's colour as a smooth surface so that a lamp's fall-off is not mistaken
for a card. Faces of neighbouring cards stay apart even when their sleeves touch, because a band
of border and sleeve always separates them.

Three kinds of blob come out, and each gets its own seeds:

- **one face**, the common case: its centre and angle.
- **part of a face**, when dark art or glare leaves only the bright parts marked: the card can
  extend past the blob in any direction, so the blob is tried at each edge and corner of a card.
- **several faces merged**, through white sleeves, gold borders or the sheen on black sleeves:
  split into as many clusters as the area holds faces, each cluster's angle read from the
  direction of the edges inside it (frames, art and text boxes all run along the card's axes).

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

from typing import List, Tuple

import cv2
import numpy

from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation

Point = Tuple[float, float]
Size = Tuple[float, float]

# Width x height of the printed face inside a card's black border, in mm. Measured on the
# database images: the border is 2.5 to 3.4 mm at the sides and up to 6 mm at the bottom.
DEFAULT_FACE_SIZE_MM = (57.0, 82.0)
# A Dragon Shield sleeve. White sleeves mark as face too, so a blob can be this large.
DEFAULT_SLEEVE_SIZE_MM = (66.0, 91.0)

DEFAULT_PIXELS_PER_MM = 4.0
DEFAULT_COLOUR_THRESHOLD = 20.0
DEFAULT_FIELD_INSET_MM = 3.0
DEFAULT_OPENING_MM = 2.0
DEFAULT_CLOSING_MM = 6.0
DEFAULT_MINIMUM_BLOB_AREA_MM2 = 1200.0
DEFAULT_FACE_AREA_MM2 = 4500.0

# The field colour is modelled at this resolution: it is smooth by definition.
_FIELD_MODEL_PIXELS_PER_MM = 1.0
# A pixel counts as field while fitting the model when it is this close to it, in Lab units.
_FIELD_SEED_DISTANCE = 18.0
_FIELD_FIT_DISTANCE = 14.0
_FIELD_FIT_ROUNDS = 3
# Two angle estimates closer than this are treated as the same seed.
_SAME_ANGLE_DEGREES = 3.0
# k-means starts from OpenCV's global random generator, so without a fixed seed the same photo
# could be split differently depending on what ran before it, and score differently.
_KMEANS_SEED = 1


class CardSeed:
    """A rough card pose: centre in mat mm, and the angle of the card's x axis in degrees."""

    def __init__(self, centre_mm: Point, angle_degrees: float) -> None:
        self.centre_mm = (float(centre_mm[0]), float(centre_mm[1]))
        self.angle_degrees = normalise_angle(angle_degrees)

    def key(self) -> Tuple[int, int, int]:
        """Seeds this close together are the same attempt: 2 mm and 3 degrees."""
        return (
            round(self.centre_mm[0] / 2.0),
            round(self.centre_mm[1] / 2.0),
            round(self.angle_degrees / _SAME_ANGLE_DEGREES),
        )

    def __repr__(self) -> str:
        return (
            f'CardSeed(({self.centre_mm[0]:.1f}, {self.centre_mm[1]:.1f}) mm, {self.angle_degrees:.1f} deg)'
        )


class FaceMap:
    """One photograph's flat view of the mat, and the mask of everything that looks like a face."""

    def __init__(
        self,
        mask: numpy.ndarray,
        gradients: Tuple[numpy.ndarray, numpy.ndarray],
        pixels_per_mm: float,
        face_size_mm: Size,
        sleeve_size_mm: Size,
        minimum_blob_area_mm2: float,
        face_area_mm2: float,
    ) -> None:
        self.mask = mask
        self.gradients = gradients
        self.pixels_per_mm = pixels_per_mm
        self.face_size_mm = face_size_mm
        self.sleeve_size_mm = sleeve_size_mm
        self.minimum_blob_area_mm2 = minimum_blob_area_mm2
        self.face_area_mm2 = face_area_mm2

    def blobs(self) -> List[numpy.ndarray]:
        """Outer contours of the face regions still unexplained, in flat-view pixels."""
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum_area = self.minimum_blob_area_mm2 * self.pixels_per_mm**2

        return [contour for contour in contours if cv2.contourArea(contour) >= minimum_area]

    def erase(self, corners_mm: numpy.ndarray) -> None:
        """Remove a recognised card from the mask, so that what is left of a blob gets new seeds."""
        polygon = numpy.round(numpy.asarray(corners_mm) * self.pixels_per_mm).astype(numpy.int32)
        cv2.fillPoly(self.mask, [polygon], 0)

    def seeds(self, contour: numpy.ndarray) -> List[CardSeed]:
        """Rough poses for the card or cards in one blob, the likeliest first."""
        area_mm2 = cv2.contourArea(contour) / self.pixels_per_mm**2
        centre, angle, size = self._rotated_box(contour.reshape(-1, 2))
        count = max(1, round(area_mm2 / self.face_area_mm2))
        if count > 1:
            return self._cluster_seeds(contour=contour, count=count)

        seeds = [CardSeed(centre_mm=centre, angle_degrees=angle)]
        if self._looks_like_one_face(size):
            return seeds

        return seeds + self._partial_face_seeds(contour=contour, centre=centre, angle=angle, size=size)

    def _looks_like_one_face(self, size: Size) -> bool:
        # From a face a little eroded by glare or a dark frame, up to a whole white sleeve.
        width, height = size
        face_width, face_height = self.face_size_mm
        sleeve_width, sleeve_height = self.sleeve_size_mm

        return (
            0.84 * face_width <= width <= sleeve_width + 4.0
            and 0.85 * face_height <= height <= sleeve_height + 6.0
        )

    def _partial_face_seeds(
        self, contour: numpy.ndarray, centre: Point, angle: float, size: Size
    ) -> List[CardSeed]:
        """
        A card flush with each edge and corner of the blob, the card either way round.

        A blob smaller than a card is a piece of a face, and the card reaches past it. A blob
        larger than a card but with the area of only one is two pieces of neighbouring faces,
        both thinned by glare (the two proxies of photo_006), and a card flush with each end
        lands on one of them; its centre, where the plain seed goes, lies between the two.
        """
        seeds = []
        edge_angle = self._edge_angle(self._fill(contour))
        if not _same_axis(edge_angle, angle):
            # The blob's outline is a poor guide to a partial face; its edges are a better one.
            angle = edge_angle
            seeds.append(CardSeed(centre_mm=centre, angle_degrees=angle))

        axis_x, axis_y = axes(angle)
        width, height = size
        face_width, face_height = self.face_size_mm
        for card_angle, (along_x, along_y) in (
            (angle, (face_width, face_height)),
            (angle + 90.0, (face_height, face_width)),
        ):
            spare_x = abs(along_x - width) / 2.0
            spare_y = abs(along_y - height) / 2.0
            for step_x in (-1, 0, 1):
                for step_y in (-1, 0, 1):
                    if step_x == 0 and step_y == 0 and card_angle == angle:
                        continue
                    shifted = numpy.asarray(centre) + step_x * spare_x * axis_x + step_y * spare_y * axis_y
                    seeds.append(CardSeed(centre_mm=(shifted[0], shifted[1]), angle_degrees=card_angle))

        return seeds

    def _cluster_seeds(self, contour: numpy.ndarray, count: int) -> List[CardSeed]:
        """Split a merged blob into ``count`` faces, each with its own angle."""
        blob = self._fill(contour)
        # Every other pixel is plenty for k-means, and four times quicker.
        rows, columns = numpy.nonzero(blob[::2, ::2])
        points = numpy.float32(numpy.stack([columns * 2, rows * 2], axis=1))
        if len(points) < count:
            return []

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        cv2.setRNGSeed(_KMEANS_SEED)
        _, labels, centres = cv2.kmeans(points, count, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        seeds = []
        for index in range(count):
            cluster = points[labels.ravel() == index].astype(numpy.int32)
            region = numpy.zeros_like(self.mask)
            region[cluster[:, 1], cluster[:, 0]] = 255
            region = cv2.dilate(region, numpy.ones((3, 3), numpy.uint8))
            angle = self._edge_angle(region)
            centre = (centres[index][0] / self.pixels_per_mm, centres[index][1] / self.pixels_per_mm)
            # Which way round the card lies is not known: the edges only give the axes.
            seeds.append(CardSeed(centre_mm=centre, angle_degrees=angle))
            seeds.append(CardSeed(centre_mm=centre, angle_degrees=angle + 90.0))

        return seeds

    def _edge_angle(self, region: numpy.ndarray) -> float:
        """Card axis angle, modulo 90 degrees, from the direction of the strongest edges inside region."""
        gradient_x, gradient_y = self.gradients
        inside = region > 0
        weight = gradient_x[inside] ** 2 + gradient_y[inside] ** 2
        direction = numpy.degrees(numpy.arctan2(gradient_y[inside], gradient_x[inside])) % 90.0
        # Half-degree bins over the 90 degrees, smoothed circularly over two and a half degrees.
        histogram = numpy.bincount(
            numpy.minimum((direction * 2).astype(int), 179), weights=weight, minlength=180
        )
        wrapped = numpy.concatenate([histogram[-2:], histogram, histogram[:2]])
        smoothed = numpy.convolve(wrapped, numpy.ones(5) / 5.0, mode='same')[2:-2]

        return normalise_angle(numpy.argmax(smoothed) / 2.0 + 0.25)

    def _fill(self, contour: numpy.ndarray) -> numpy.ndarray:
        blob = numpy.zeros_like(self.mask)
        cv2.drawContours(blob, [contour], -1, 255, thickness=-1)

        return blob

    def _rotated_box(self, points: numpy.ndarray) -> Tuple[Point, float, Size]:
        """Centre, angle and size in mm of the smallest rotated rectangle, portrait way up."""
        (centre_x, centre_y), (width, height), angle = cv2.minAreaRect(points.astype(numpy.float32))
        if width > height:
            width, height = height, width
            angle += 90.0
        scale = self.pixels_per_mm

        return (centre_x / scale, centre_y / scale), normalise_angle(angle), (width / scale, height / scale)


class CardFinder:
    """Turns a photograph whose mat has been located into a :class:`FaceMap`."""

    def __init__(
        self,
        geometry: MatGeometry,
        pixels_per_mm: float = DEFAULT_PIXELS_PER_MM,
        colour_threshold: float = DEFAULT_COLOUR_THRESHOLD,
        field_inset_mm: float = DEFAULT_FIELD_INSET_MM,
        opening_mm: float = DEFAULT_OPENING_MM,
        closing_mm: float = DEFAULT_CLOSING_MM,
        minimum_blob_area_mm2: float = DEFAULT_MINIMUM_BLOB_AREA_MM2,
        face_area_mm2: float = DEFAULT_FACE_AREA_MM2,
        face_size_mm: Size = DEFAULT_FACE_SIZE_MM,
        sleeve_size_mm: Size = DEFAULT_SLEEVE_SIZE_MM,
    ) -> None:
        self.geometry = geometry
        self.pixels_per_mm = float(pixels_per_mm)
        self.colour_threshold = float(colour_threshold)
        self.field_inset_mm = float(field_inset_mm)
        self.opening_mm = float(opening_mm)
        self.closing_mm = float(closing_mm)
        self.minimum_blob_area_mm2 = float(minimum_blob_area_mm2)
        self.face_area_mm2 = float(face_area_mm2)
        self.face_size_mm = (float(face_size_mm[0]), float(face_size_mm[1]))
        self.sleeve_size_mm = (float(sleeve_size_mm[0]), float(sleeve_size_mm[1]))

    def face_map(self, image: numpy.ndarray, location: MatLocation) -> FaceMap:
        flat = render_flat(
            image=image, location=location, geometry=self.geometry, pixels_per_mm=self.pixels_per_mm
        )
        region = self._search_region(scale=self.pixels_per_mm)
        mask = self._face_mask(flat=flat, region=region)
        grey = cv2.GaussianBlur(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(numpy.float32), (0, 0), 1.0)
        gradients = (cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))

        return FaceMap(
            mask=mask,
            gradients=gradients,
            pixels_per_mm=self.pixels_per_mm,
            face_size_mm=self.face_size_mm,
            sleeve_size_mm=self.sleeve_size_mm,
            minimum_blob_area_mm2=self.minimum_blob_area_mm2,
            face_area_mm2=self.face_area_mm2,
        )

    def _face_mask(self, flat: numpy.ndarray, region: numpy.ndarray) -> numpy.ndarray:
        lab = cv2.cvtColor(cv2.GaussianBlur(flat, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(numpy.float32)
        model_size = _flat_size(geometry=self.geometry, pixels_per_mm=_FIELD_MODEL_PIXELS_PER_MM)
        small_lab = cv2.resize(lab, model_size, interpolation=cv2.INTER_AREA)
        small_region = self._search_region(scale=_FIELD_MODEL_PIXELS_PER_MM)
        background = field_model(lab=small_lab, region=small_region)
        background = cv2.resize(background, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)

        distance = numpy.linalg.norm(lab - background, axis=2)
        mask = ((distance > self.colour_threshold) & (region > 0)).astype(numpy.uint8) * 255
        # Opening drops specks, slot outlines and legend text; closing then joins a face's pieces
        # across thin dark lines. Its size stays well under the 9 mm of border and sleeve that
        # separate two faces even when their sleeves touch.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disc(self.opening_mm * self.pixels_per_mm))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disc(self.closing_mm * self.pixels_per_mm))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = numpy.zeros_like(mask)
        # Filled, so that dark art inside a bright frame does not leave a hole.
        cv2.drawContours(filled, contours, -1, 255, thickness=-1)

        return filled

    def _search_region(self, scale: float) -> numpy.ndarray:
        """The field less a small inset, and less the white marker patches, as a mask."""
        width, height = _flat_size(geometry=self.geometry, pixels_per_mm=scale)
        region = numpy.zeros((height, width), numpy.uint8)
        x, y, field_width, field_height = self.geometry.field_mm
        # The inset absorbs the homography's error at the mat's edge (about 1.4 mm in the far
        # corner in the 0.7 photographs), which would otherwise let the white page margin in.
        inset = self.field_inset_mm
        _fill_rectangle(
            region, (x + inset, y + inset, field_width - 2 * inset, field_height - 2 * inset), scale, 255
        )
        for zone_x, zone_y, zone_width, zone_height in self.geometry.quiet_zones_mm.values():
            _fill_rectangle(
                region, (zone_x - 1.0, zone_y - 1.0, zone_width + 2.0, zone_height + 2.0), scale, 0
            )

        return region


def render_flat(
    image: numpy.ndarray, location: MatLocation, geometry: MatGeometry, pixels_per_mm: float
) -> numpy.ndarray:
    """The whole mat, seen from straight above, at ``pixels_per_mm``."""
    scale = numpy.diag([pixels_per_mm, pixels_per_mm, 1.0])

    return cv2.warpPerspective(
        image,
        scale @ location.homography,
        _flat_size(geometry=geometry, pixels_per_mm=pixels_per_mm),
        flags=cv2.INTER_LINEAR,
    )


def field_model(lab: numpy.ndarray, region: numpy.ndarray) -> numpy.ndarray:
    """
    The field's colour at every pixel, as a smooth quadratic surface in each Lab channel.

    The field is what most of the visible mat is, so the fit starts from the most common
    brightness and is then refitted on the pixels that agree with it. A quadratic follows a
    lamp's fall-off across the mat; it does not follow a sharp shadow, which is the robot's own
    and a case the 0.7 session showed the headlight fixes.
    """
    height, width = lab.shape[:2]
    inside = region > 0
    pixels = lab[inside]
    if len(pixels) == 0:
        raise ValueError('The search region is empty, so there is no field to model.')

    brightness = numpy.clip(pixels[:, 0], 0, 255).astype(int)
    histogram = numpy.convolve(numpy.bincount(brightness, minlength=256), numpy.ones(9), mode='same')
    mode = int(numpy.argmax(histogram))
    typical = numpy.median(pixels[numpy.abs(pixels[:, 0] - mode) < 12], axis=0)
    candidate = inside & (numpy.linalg.norm(lab - typical, axis=2) < _FIELD_SEED_DISTANCE)

    rows, columns = numpy.mgrid[0:height, 0:width]
    x = columns / float(width) - 0.5
    y = rows / float(height) - 0.5
    design = numpy.stack([numpy.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    background = numpy.broadcast_to(typical, lab.shape).astype(numpy.float32)
    for _ in range(_FIELD_FIT_ROUNDS):
        if candidate.sum() < design.shape[-1] * 10:
            break
        coefficients = numpy.linalg.lstsq(design[candidate], lab[candidate], rcond=None)[0]
        background = (design @ coefficients).astype(numpy.float32)
        candidate = inside & (numpy.linalg.norm(lab - background, axis=2) < _FIELD_FIT_DISTANCE)

    return numpy.ascontiguousarray(background)


def axes(angle_degrees: float) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Unit x and y axes of a card at this angle, in mat coordinates (y down)."""
    theta = numpy.deg2rad(angle_degrees)

    return numpy.array([numpy.cos(theta), numpy.sin(theta)]), numpy.array(
        [-numpy.sin(theta), numpy.cos(theta)]
    )


def rectangle_corners(centre_mm: Point, angle_degrees: float, size_mm: Size) -> numpy.ndarray:
    """Corners of a rotated rectangle, clockwise from its own top left, as a ``(4, 2)`` array."""
    axis_x, axis_y = axes(angle_degrees)
    half_width, half_height = size_mm[0] / 2.0, size_mm[1] / 2.0
    centre = numpy.asarray(centre_mm, dtype=numpy.float64)

    return numpy.float32(
        [
            centre - half_width * axis_x - half_height * axis_y,
            centre + half_width * axis_x - half_height * axis_y,
            centre + half_width * axis_x + half_height * axis_y,
            centre - half_width * axis_x + half_height * axis_y,
        ]
    )


def normalise_angle(angle_degrees: float) -> float:
    """Into (-90, 90]: a card's axes repeat every 180 degrees, which way up is the matcher's job."""
    wrapped = (float(angle_degrees) + 90.0) % 180.0 - 90.0

    return 90.0 if wrapped == -90.0 else wrapped


def _same_axis(first: float, second: float) -> bool:
    difference = abs(normalise_angle(first - second)) % 90.0

    return min(difference, 90.0 - difference) <= _SAME_ANGLE_DEGREES


def _flat_size(geometry: MatGeometry, pixels_per_mm: float) -> Tuple[int, int]:
    return round(geometry.width_mm * pixels_per_mm), round(geometry.height_mm * pixels_per_mm)


def _fill_rectangle(
    image: numpy.ndarray, rectangle_mm: Tuple[float, float, float, float], scale: float, value: int
) -> None:
    x, y, width, height = rectangle_mm
    left, top = round(x * scale), round(y * scale)
    right, bottom = round((x + width) * scale), round((y + height) * scale)
    image[max(0, top) : max(0, bottom), max(0, left) : max(0, right)] = value


def _disc(diameter_pixels: float) -> numpy.ndarray:
    side = max(1, round(diameter_pixels))

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side))
