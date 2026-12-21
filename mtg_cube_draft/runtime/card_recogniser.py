"""
The whole recognition pipeline: a photograph of the mat in, the cards on it out.

1. :mod:`mat_locator` finds the four markers and the image-to-mat homography.
2. :mod:`card_finder` marks the card faces on a flat view of the mat and proposes rough poses.
3. :mod:`card_matcher` searches around each rough pose for the exact one and identifies the card.

The loop around step 3 is **explain away**. A blob is tried seed by seed, the likeliest first,
until one is accepted; that card's footprint is then erased from the face mask and the blobs
are found again. Whatever is left of a blob that held two touching cards becomes a blob of its
own, with fresh seeds sized for one card. The loop ends when a whole pass accepts nothing.

**One name per pack.** A cube holds one copy of each card, so two acceptances with the same name
are one card found twice, or a near-twin of it; the closer one is kept and the other reported
among the rejections.

**A second chance** (PLAN 3.3). The draft state knows the cards the next look can hold when it is
a pack seen before: the pack on the mat again, or the one due back. Given those, a card that
could not be read is searched again at its pose among them alone, less those already read. Only
an unread card is looked at again, never one read: a read that contradicts the draft is the
draft state's to doubt, not this to overrule.

Every rejection is kept, with its best guess, distances and pose. The robot cannot act on a
guess, but it can tell Marco which card it could not read, and the 0.9 harness needs to see what
was nearly accepted to tune the thresholds.
"""

import time
from collections.abc import Collection
from pathlib import Path
from typing import Any

import cv2
import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime.card_finder import CardFinder, CardSeed, rectangle_corners
from mtg_cube_draft.runtime.card_matcher import CardMatch, CardMatcher, PhotoView, SearchGrid
from mtg_cube_draft.runtime.hash_database import HashDatabase
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation, MatLocator

# The recognition parameters, shared by every caller so that the PC scores what the robot runs.
_PARAMETERS_FILE = 'card_recogniser.toml'

# An accepted card is erased from the face mask as a sleeve plus this much all round, so that
# its own edges, glare on its sleeve or a sliver of dark border cannot come back as a blob.
_ERASE_MARGIN_MM = 4.0
# Two acceptances sharing more than this fraction of a card's area are the same card, and a rejection
# with more than this of it on accepted cards is no card of its own. On the 0.7 photos and the first
# draft at the robot, the cards truly unread had at most 0.2 of theirs on others, a guess across two 0.87.
_SAME_CARD_OVERLAP = 0.5


class Recognition:
    """Everything one photograph produced."""

    def __init__(
        self,
        location: MatLocation,
        cards: list[CardMatch],
        rejected: list[CardMatch],
        seconds: float,
        searches: int,
        face_mask: numpy.ndarray | None = None,
        face_mask_pixels_per_mm: float = 0.0,
    ) -> None:
        self.location = location
        # Accepted, in no particular order.
        self.cards = cards
        # Best guesses that failed the distance or margin threshold, or repeated an accepted name.
        self.rejected = rejected
        self.seconds = seconds
        # Pose searches run, narrow and wide counted separately: the cost driver on the robot.
        self.searches = searches
        # What the card finder marked as card face, before any card was erased from it, on the
        # flat view of the mat at face_mask_pixels_per_mm. For diagnosis: a card with no
        # result at all was never marked, which is a different problem from one rejected.
        self.face_mask = face_mask
        self.face_mask_pixels_per_mm = face_mask_pixels_per_mm

    @property
    def names(self) -> list[str]:
        return [card.name for card in self.cards]

    @property
    def unread(self) -> list[CardMatch]:
        """
        One best guess for each card the recogniser saw but could not name.

        The rejections no accepted card explains, the closest kept where several fell on the same
        card: a blob is tried seed by seed, so one unreadable card can leave several. These are
        what the robot asks about rather than guess at (DESIGN.md section 7), and where the touch
        panel draws its red outlines.
        """
        return _unread(rejected=self.rejected, cards=self.cards)


class CardRecogniser:
    def __init__(
        self, locator: MatLocator, finder: CardFinder, matcher: CardMatcher, processing_scale: float = 1.0
    ) -> None:
        if not 0.0 < processing_scale <= 1.0:
            raise ValueError(
                f'processing_scale shrinks the photo, so it must be in (0, 1], got {processing_scale}.'
            )

        self.locator = locator
        self.finder = finder
        self.matcher = matcher
        # Every photo is shrunk by this factor before anything else. Task 0.10 found half the
        # camera's 2592x1944 recognises as many cards as the whole of it, and finds the mat's
        # markers in a dim photo where the full resolution lost two (DESIGN.md section 13).
        self.processing_scale = float(processing_scale)

    @classmethod
    def from_config(
        cls,
        geometry: MatGeometry,
        database: HashDatabase,
        path: str | Path | None = None,
        **overrides: Any,
    ) -> 'CardRecogniser':
        """Build from ``configs/card_recogniser.toml``, or another file, with any values overridden."""
        parameters = load_parameters(path)
        parameters.update(overrides)

        return cls.from_parameters(parameters=parameters, geometry=geometry, database=database)

    @classmethod
    def from_parameters(
        cls, parameters: dict[str, Any], geometry: MatGeometry, database: HashDatabase
    ) -> 'CardRecogniser':
        """Build from a flat config dict, the keys being those of ``configs/card_recogniser.toml``."""
        locator = MatLocator(geometry=geometry, minimum_markers=parameters['minimum_markers'])
        finder = CardFinder(
            geometry=geometry,
            pixels_per_mm=parameters['flat_pixels_per_mm'],
            colour_threshold=parameters['colour_threshold'],
            field_inset_mm=parameters['field_inset_mm'],
            face_size_mm=parameters['face_size_mm'],
            sleeve_size_mm=parameters['sleeve_size_mm'],
            face_area_mm2=parameters['face_area_mm2'],
            minimum_blob_area_mm2=parameters['minimum_blob_area_mm2'],
        )
        wide_grid: SearchGrid | None = None
        if parameters['wide_search']:
            wide_grid = SearchGrid(
                reach_mm=parameters['wide_reach_mm'],
                step_mm=parameters['wide_step_mm'],
                reach_degrees=parameters['wide_reach_degrees'],
                step_degrees=parameters['wide_step_degrees'],
            )
        matcher = CardMatcher(
            database=database,
            card_size_mm=parameters['card_size_mm'],
            maximum_distance=parameters['maximum_distance'],
            minimum_margin=parameters['minimum_margin'],
            narrow_grid=SearchGrid(
                reach_mm=parameters['narrow_reach_mm'],
                step_mm=parameters['narrow_step_mm'],
                reach_degrees=parameters['narrow_reach_degrees'],
                step_degrees=parameters['narrow_step_degrees'],
            ),
            wide_grid=wide_grid,
        )

        return cls(
            locator=locator, finder=finder, matcher=matcher, processing_scale=parameters['processing_scale']
        )

    def locate(self, image: numpy.ndarray) -> MatLocation:
        """
        Only where the mat is in ``image``, found as :meth:`recognise` finds it: on the photo shrunk
        by ``processing_scale``, which keeps markers the full size can lose. The location maps the
        pixels of ``image`` as passed in. The focus sweep needs this before it can measure the mat.
        """
        scale = self.processing_scale
        if scale != 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        return _unscaled(self.locator.locate(image), scale=scale)

    def recognise(self, image: numpy.ndarray, candidates: Collection[str] = ()) -> Recognition:
        """
        Every card on the mat in ``image``.

        The location in the result maps the pixels of ``image`` as it was passed in, whatever
        ``processing_scale`` shrank it to, so a caller can draw on its own photo.

        :param candidates: oracle ids of the cards the draft expects on the mat, if it knows
            (``DraftState.expected_cards``): a card that could not be read is searched again
            among those.
        """
        started = time.monotonic()
        scale = self.processing_scale
        if scale != 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        location = self.locator.locate(image)
        if not location.found:
            return Recognition(
                location=_unscaled(location, scale=scale),
                cards=[],
                rejected=[],
                seconds=time.monotonic() - started,
                searches=0,
            )

        face_map = self.finder.face_map(image=image, location=location)
        initial_mask = face_map.mask.copy()
        view = PhotoView(image=image, image_to_mat=location.homography)
        accepted: list[CardMatch] = []
        rejected: list[CardMatch] = []
        tried: set[tuple[int, int, int]] = set()
        searches = 0
        progress = True
        while progress:
            progress = False
            for contour in face_map.blobs():
                best, count = self._best_in_blob(view=view, seeds=face_map.seeds(contour), tried=tried)
                searches += count
                if best is None:
                    continue
                if not self.matcher.accepts(best):
                    rejected.append(best)
                    continue

                if not any(_overlap(best, other) > _SAME_CARD_OVERLAP for other in accepted):
                    accepted.append(best)
                sleeve_width, sleeve_height = self.finder.sleeve_size_mm
                footprint = rectangle_corners(
                    centre_mm=best.centre_mm,
                    angle_degrees=best.angle_degrees,
                    size_mm=(sleeve_width + 2 * _ERASE_MARGIN_MM, sleeve_height + 2 * _ERASE_MARGIN_MM),
                )
                face_map.erase(footprint)
                progress = True

        cards, repeated = _one_per_name(accepted)
        rejected += repeated
        if candidates:
            rescued, count = self._second_chance(
                view=view, cards=cards, rejected=rejected, candidates=candidates
            )
            cards += rescued
            searches += count

        return Recognition(
            location=_unscaled(location, scale=scale),
            cards=cards,
            rejected=rejected,
            seconds=time.monotonic() - started,
            searches=searches,
            face_mask=initial_mask,
            face_mask_pixels_per_mm=face_map.pixels_per_mm,
        )

    def _second_chance(
        self, view: PhotoView, cards: list[CardMatch], rejected: list[CardMatch], candidates: Collection[str]
    ) -> tuple[list[CardMatch], int]:
        """The cards found where a card could not be read, among the candidates not read already,
        one name each; and the searches that took."""
        spots = _unread(rejected=rejected, cards=cards)
        left = set(candidates) - {card.oracle_id for card in cards}
        matcher = self.matcher.among(left) if spots and left else None
        if matcher is None:
            return [], 0
        found = []
        for spot in spots:
            seed = CardSeed(centre_mm=spot.centre_mm, angle_degrees=spot.angle_degrees)
            match = matcher.refine(view=view, seed=seed, grid=matcher.narrow_grid)
            if matcher.accepts(match):
                found.append(match)
        kept, _ = _one_per_name(found)

        return kept, matcher.searches

    def _best_in_blob(
        self, view: PhotoView, seeds: list[CardSeed], tried: set[tuple[int, int, int]]
    ) -> tuple[CardMatch | None, int]:
        """The first accepted match among the untried seeds, or else the closest one."""
        best: CardMatch | None = None
        searches = 0
        for seed in seeds:
            if seed.key() in tried:
                continue
            tried.add(seed.key())
            before = self.matcher.searches
            match = self.matcher.match(view=view, seed=seed)
            searches += self.matcher.searches - before
            if best is None or match.distance < best.distance:
                best = match
            if self.matcher.accepts(match):
                return match, searches

        return best, searches


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The recognition parameters, by default from the shared ``configs/card_recogniser.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE
    if not resolved.is_absolute():
        resolved = paths.from_root(str(resolved))

    return config.read_toml(resolved)


def _unscaled(location: MatLocation, scale: float) -> MatLocation:
    """The same location, mapping the pixels of the photo before it was shrunk by ``scale``."""
    if scale == 1.0 or location.homography is None:
        return location

    return MatLocation(
        homography=location.homography @ numpy.diag([scale, scale, 1.0]),
        markers_found=location.markers_found,
        markers_missing=location.markers_missing,
        markers_duplicated=location.markers_duplicated,
        reprojection_error_mm=location.reprojection_error_mm,
        reason=location.reason,
    )


def _unread(rejected: list[CardMatch], cards: list[CardMatch]) -> list[CardMatch]:
    """Recognition.unread, for a recognition still being put together."""
    spots: list[CardMatch] = []
    for match in sorted(rejected, key=lambda candidate: candidate.distance):
        # By the read cards together, not one at a time: two whose faces ran into one blob leave a
        # guess across both, half on each. No card lies over another, so a guess mostly on read
        # cards is none, and counted as one it makes the draft's pack a card too many.
        if sum(_overlap(match, card) for card in cards) > _SAME_CARD_OVERLAP:
            continue
        if any(_overlap(match, spot) > _SAME_CARD_OVERLAP for spot in spots):
            continue
        spots.append(match)

    return spots


def _one_per_name(matches: list[CardMatch]) -> tuple[list[CardMatch], list[CardMatch]]:
    kept: dict[str, CardMatch] = {}
    repeated: list[CardMatch] = []
    for match in sorted(matches, key=lambda candidate: candidate.distance):
        if match.oracle_id in kept:
            repeated.append(match)
        else:
            kept[match.oracle_id] = match

    return list(kept.values()), repeated


def _overlap(first: CardMatch, second: CardMatch) -> float:
    """Shared area of two cards, as a fraction of one card."""
    width, height = first.card_size_mm
    kind, points = cv2.rotatedRectangleIntersection(
        (first.centre_mm, first.card_size_mm, first.angle_degrees),
        (second.centre_mm, second.card_size_mm, second.angle_degrees),
    )
    if kind == cv2.INTERSECT_NONE or points is None:
        return 0.0

    return float(cv2.contourArea(cv2.convexHull(points))) / (width * height)
