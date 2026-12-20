"""
Identify a card from a rough pose: search the poses around it for the one that hashes closest.

**Why search instead of cutting one crop and hashing it.** The hash is unforgiving about pose.
Measured on the 0.7 photographs, a crop 1 mm off costs 10 to 15 bits of the 256, 2 mm about 40,
and from 3 mm a card is as far from its own database image as from any other card; a degree of
rotation costs 5 to 15 bits. Nothing in the photograph gives the card's outline that precisely
(see :mod:`card_finder`), but the hash itself can: near the true pose the distance to the right
card falls steeply, and away from it every card is equally far. So the matcher cuts a few hundred
crops around the seed, hashes them all in one batch, keeps the pose that came closest to anything
in the database, and narrows the search around it twice.

**The crop is the card, not the sleeve.** Each crop is the 63 x 88 mm card at the trial pose,
inset by the database's own ``inset_fraction`` on every side, then warped square and shrunk the
way :func:`card_image.normalize_for_hashing` shrinks a Scryfall image. So the photograph and the
database go through the same crop, and both values that define it are read from the database
file rather than configured twice.

**Both ways up.** A card can lie upside down, so every crop is also hashed turned by 180 degrees,
which costs nothing extra in warping.

**Acceptance** needs two things: the best distance is small, and the nearest *different* card is
clearly further away (the margin). The margin is what rejects a card that is not in the database,
or one too damaged by glare to tell apart from its neighbours: everything is equally far then.
"""

from collections.abc import Collection, Sequence

import cv2
import numpy

from mtg_cube_draft.runtime import card_image, perceptual_hash
from mtg_cube_draft.runtime.card_finder import CardSeed, axes, rectangle_corners
from mtg_cube_draft.runtime.hash_database import HashDatabase

Point = tuple[float, float]
Size = tuple[float, float]
Pose = tuple[numpy.ndarray, float]

# A standard Magic card.
DEFAULT_CARD_SIZE_MM = (63.0, 88.0)
DEFAULT_MAXIMUM_DISTANCE = 64
DEFAULT_MINIMUM_MARGIN = 18

# Crops are warped at this multiple of the hash's image size, then shrunk with INTER_AREA, so
# that every photograph pixel inside the crop contributes, as when a database image is shrunk.
_OVERSAMPLING = 2


class SearchGrid:
    """Poses around a centre: shifts along the card's own axes, and turns either way."""

    def __init__(self, reach_mm: float, step_mm: float, reach_degrees: float, step_degrees: float) -> None:
        if step_mm <= 0 or step_degrees <= 0 or reach_mm < 0 or reach_degrees < 0:
            raise ValueError('A search grid needs positive steps and reaches that are not negative.')

        self.reach_mm = float(reach_mm)
        self.step_mm = float(step_mm)
        self.reach_degrees = float(reach_degrees)
        self.step_degrees = float(step_degrees)

    def poses(self, centre_mm: Sequence[float], angle_degrees: float) -> list[Pose]:
        shifts = _symmetric_steps(reach=self.reach_mm, step=self.step_mm)
        turns = _symmetric_steps(reach=self.reach_degrees, step=self.step_degrees)
        centre = numpy.asarray(centre_mm, dtype=numpy.float64)
        poses = []
        for turn in turns:
            angle = angle_degrees + turn
            axis_x, axis_y = axes(angle)
            for shift_y in shifts:
                for shift_x in shifts:
                    poses.append((centre + shift_x * axis_x + shift_y * axis_y, angle))

        return poses

    def __len__(self) -> int:
        shifts = len(_symmetric_steps(reach=self.reach_mm, step=self.step_mm))

        return shifts * shifts * len(_symmetric_steps(reach=self.reach_degrees, step=self.step_degrees))


# The first search around a seed, and the wider one tried when that fails. The narrow grid covers
# a seed that is a few millimetres off; the wide one a partial face whose centre is far from the
# card's, at the cost of three times the crops.
DEFAULT_NARROW_GRID = SearchGrid(reach_mm=4.5, step_mm=1.5, reach_degrees=3.0, step_degrees=1.5)
DEFAULT_WIDE_GRID = SearchGrid(reach_mm=12.0, step_mm=2.4, reach_degrees=6.0, step_degrees=3.0)
# Each stage searches 3 x 3 x 3 poses around the best so far, finer each time. Two stages take the
# coarse grid's step down to well under the millimetre the hash needs.
DEFAULT_FINE_STEPS = ((0.75, 0.75), (0.4, 0.4))


class CardMatch:
    """The best identification found for one card, accepted or not."""

    def __init__(
        self,
        row: int,
        name: str,
        oracle_id: str,
        distance: int,
        runner_up_name: str,
        runner_up_distance: int,
        centre_mm: Point,
        angle_degrees: float,
        card_size_mm: Size,
    ) -> None:
        self.row = row
        self.name = name
        self.oracle_id = oracle_id
        self.distance = distance
        # The nearest database image of a different card, at the same pose.
        self.runner_up_name = runner_up_name
        self.runner_up_distance = runner_up_distance
        self.centre_mm = (float(centre_mm[0]), float(centre_mm[1]))
        # Direction the card's text runs, in mat coordinates, in (-180, 180]: 0 is upright as seen
        # from the mat's top edge, 180 upside down.
        self.angle_degrees = float(angle_degrees)
        self.card_size_mm = card_size_mm

    @property
    def margin(self) -> int:
        return self.runner_up_distance - self.distance

    def corners_mm(self) -> numpy.ndarray:
        """The card's corners in mat mm: its own top left first, then clockwise as it reads."""
        return rectangle_corners(
            centre_mm=self.centre_mm, angle_degrees=self.angle_degrees, size_mm=self.card_size_mm
        )

    def __repr__(self) -> str:
        return (
            f'CardMatch({self.name!r}, distance {self.distance}, margin {self.margin}, '
            f'at ({self.centre_mm[0]:.1f}, {self.centre_mm[1]:.1f}) mm, {self.angle_degrees:.1f} deg)'
        )


class PhotoView:
    """One photograph, prepared once for the many crops the matcher cuts from it."""

    def __init__(self, image: numpy.ndarray, image_to_mat: numpy.ndarray) -> None:
        # The hash is greyscale, so converting once here saves converting every crop.
        self.grey = card_image.to_greyscale(image)
        self.mat_to_image = numpy.linalg.inv(image_to_mat)


class CardMatcher:
    def __init__(
        self,
        database: HashDatabase,
        card_size_mm: Size = DEFAULT_CARD_SIZE_MM,
        maximum_distance: int = DEFAULT_MAXIMUM_DISTANCE,
        minimum_margin: int = DEFAULT_MINIMUM_MARGIN,
        narrow_grid: SearchGrid = DEFAULT_NARROW_GRID,
        wide_grid: SearchGrid | None = DEFAULT_WIDE_GRID,
        fine_steps: Sequence[tuple[float, float]] = DEFAULT_FINE_STEPS,
    ) -> None:
        if len(database) == 0:
            raise ValueError('The hash database is empty, so there is nothing to match against.')

        self.database = database
        self.card_size_mm = (float(card_size_mm[0]), float(card_size_mm[1]))
        self.maximum_distance = int(maximum_distance)
        self.minimum_margin = int(minimum_margin)
        self.narrow_grid = narrow_grid
        self.wide_grid = wide_grid
        self.fine_steps = tuple((float(step_mm), float(step_degrees)) for step_mm, step_degrees in fine_steps)

        self._side = perceptual_hash.image_size_for(database.hash_size)
        self._warp_side = self._side * _OVERSAMPLING
        keep = 1.0 - 2.0 * database.inset_fraction
        self._window_mm = (self.card_size_mm[0] * keep, self.card_size_mm[1] * keep)
        last = float(self._warp_side)
        self._warp_target = numpy.float32([[0, 0], [last, 0], [last, last], [0, last]])
        # No other card at all, as in a one-card test database: as far as a hash can be.
        self._no_runner_up = perceptual_hash.hash_length_in_bytes(database.hash_size) * 8
        # Pose searches run so far, each a grid plus its fine stages: what recognition costs.
        self.searches = 0

    def among(self, oracle_ids: Collection[str]) -> 'CardMatcher | None':
        """
        The same matcher over only the database rows of ``oracle_ids``, None when it holds none
        of them: for a second search at a card that could not be read, among the few cards the
        draft says it can be (PLAN 3.3). The margin is then to the nearest of those, which is
        what reads a card with a near-twin elsewhere in the cube; the distance limit still holds,
        so a card that is none of them stays unread.
        """
        rows = numpy.isin(self.database.oracle_ids, list(oracle_ids))
        if not rows.any():
            return None
        database = HashDatabase(
            hashes=self.database.hashes[rows],
            names=self.database.names[rows],
            oracle_ids=self.database.oracle_ids[rows],
            scryfall_ids=self.database.scryfall_ids[rows],
            faces=self.database.faces[rows],
            hash_size=self.database.hash_size,
            inset_fraction=self.database.inset_fraction,
        )

        return CardMatcher(
            database=database,
            card_size_mm=self.card_size_mm,
            maximum_distance=self.maximum_distance,
            minimum_margin=self.minimum_margin,
            narrow_grid=self.narrow_grid,
            wide_grid=None,
            fine_steps=self.fine_steps,
        )

    def accepts(self, match: CardMatch) -> bool:
        return match.distance <= self.maximum_distance and match.margin >= self.minimum_margin

    def match(self, view: PhotoView, seed: CardSeed) -> CardMatch:
        """The narrow search, then the wide one if that did not produce an acceptable match."""
        best = self.refine(view=view, seed=seed, grid=self.narrow_grid)
        if self.accepts(best) or self.wide_grid is None:
            return best

        wide = self.refine(view=view, seed=seed, grid=self.wide_grid)

        return wide if wide.distance < best.distance else best

    def refine(self, view: PhotoView, seed: CardSeed, grid: SearchGrid) -> CardMatch:
        """Search ``grid`` around the seed both ways up, then narrow in on the best pose."""
        self.searches += 1
        poses = grid.poses(centre_mm=seed.centre_mm, angle_degrees=seed.angle_degrees)
        (centre, angle), upside_down, query = self._closest(
            view=view, poses=poses, orientations=(False, True)
        )
        for step_mm, step_degrees in self.fine_steps:
            fine = SearchGrid(
                reach_mm=step_mm, step_mm=step_mm, reach_degrees=step_degrees, step_degrees=step_degrees
            )
            poses = fine.poses(centre_mm=centre, angle_degrees=angle)
            (centre, angle), _, query = self._closest(view=view, poses=poses, orientations=(upside_down,))

        return self._identify(query=query, centre=centre, angle=angle + (180.0 if upside_down else 0.0))

    def crops(self, view: PhotoView, poses: Sequence[Pose]) -> numpy.ndarray:
        """The hashing window of the card at each pose, as the stack the hash takes."""
        crops = numpy.empty((len(poses), self._side, self._side), numpy.float32)
        for index, (centre, angle) in enumerate(poses):
            window = rectangle_corners(centre_mm=centre, angle_degrees=angle, size_mm=self._window_mm)
            corners = cv2.perspectiveTransform(window[None].astype(numpy.float64), view.mat_to_image)[0]
            transform = cv2.getPerspectiveTransform(corners.astype(numpy.float32), self._warp_target)
            warped = cv2.warpPerspective(
                view.grey, transform, (self._warp_side, self._warp_side), flags=cv2.INTER_LINEAR
            )
            crops[index] = cv2.resize(warped, (self._side, self._side), interpolation=cv2.INTER_AREA)

        return crops

    def _closest(
        self, view: PhotoView, poses: Sequence[Pose], orientations: Sequence[bool]
    ) -> tuple[Pose, bool, numpy.ndarray]:
        """The pose and orientation whose crop is nearest to any database image, and its hash."""
        crops = self.crops(view=view, poses=poses)
        stacks = [crops[:, ::-1, ::-1] if upside_down else crops for upside_down in orientations]
        hashes = perceptual_hash.perceptual_hashes(
            images=numpy.concatenate(stacks), hash_size=self.database.hash_size
        )
        # Only the nearest row matters while searching, and OpenCV finds it about five times
        # quicker than the full distance matrix numpy would build.
        nearest, _ = cv2.batchDistance(
            hashes, self.database.hashes, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=1
        )
        best = int(numpy.argmin(nearest[:, 0]))

        return poses[best % len(poses)], orientations[best // len(poses)], hashes[best]

    def _identify(self, query: numpy.ndarray, centre: numpy.ndarray, angle: float) -> CardMatch:
        distances = perceptual_hash.hamming_distances(query=query, hashes=self.database.hashes)
        row = int(numpy.argmin(distances))
        oracle_id = str(self.database.oracle_ids[row])
        others = numpy.nonzero(self.database.oracle_ids != oracle_id)[0]
        if len(others):
            runner_up = int(others[numpy.argmin(distances[others])])
            runner_up_name = str(self.database.names[runner_up])
            runner_up_distance = int(distances[runner_up])
        else:
            runner_up_name, runner_up_distance = '', self._no_runner_up

        return CardMatch(
            row=row,
            name=str(self.database.names[row]),
            oracle_id=oracle_id,
            distance=int(distances[row]),
            runner_up_name=runner_up_name,
            runner_up_distance=runner_up_distance,
            centre_mm=(float(centre[0]), float(centre[1])),
            angle_degrees=_normalise_direction(angle),
            card_size_mm=self.card_size_mm,
        )


def _symmetric_steps(reach: float, step: float) -> list[float]:
    count = int(numpy.floor(reach / step + 1e-6))

    return [index * step for index in range(-count, count + 1)]


def _normalise_direction(angle_degrees: float) -> float:
    """Into (-180, 180]: unlike a card's axes, the direction its text runs is not symmetric."""
    wrapped = (angle_degrees + 180.0) % 360.0 - 180.0

    return 180.0 if wrapped == -180.0 else wrapped
