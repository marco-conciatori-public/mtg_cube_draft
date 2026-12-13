"""
Find the mat in a photograph: ArUco markers to the image-to-mat homography.

Everything downstream works in mat millimetres, so this step is what makes the rest independent
of where the camera happened to be parked. The homography is fitted to every corner of every
marker that is trusted, four points per marker, rather than to the marker centres alone.

**Only the ids the geometry names are trusted, and a duplicated id is not trusted at all.** Card
art decodes as some other valid ``DICT_4X4_50`` id often enough to have happened twice while
aiming for task 0.7. A phantom with an id the mat does not use is simply ignored. A phantom that
happens to carry one of the mat's ids makes that id appear twice, and nothing in the picture says
which of the two is the card, so both are dropped (DESIGN.md section 2).

**At least three markers are required by default.** Two adjacent markers fix the near edge of
the mat well and extrapolate badly across the rest of it, and in the 0.7 session the two-marker
photograph was also the one too dark to use.

Python 3.8 syntax: this runs on the robot. See CLAUDE.md.
"""

from typing import List, Optional

import cv2
import numpy

from mtg_cube_draft.runtime.mat_geometry import MatGeometry

DEFAULT_MINIMUM_MARKERS = 3


class MatLocation:
    """Where the mat is in one photograph, or why it could not be found."""

    def __init__(
        self,
        homography: Optional[numpy.ndarray],
        markers_found: List[int],
        markers_missing: List[int],
        markers_duplicated: List[int],
        reprojection_error_mm: Optional[float],
        reason: str = '',
    ) -> None:
        # Maps image pixels to mat millimetres. None when the mat was not found.
        self.homography = homography
        self.markers_found = markers_found
        self.markers_missing = markers_missing
        self.markers_duplicated = markers_duplicated
        # Largest distance between a trusted marker corner and where the fitted homography puts
        # it. Around a millimetre is normal for the 0.7 parking, see DESIGN.md section 13.
        self.reprojection_error_mm = reprojection_error_mm
        self.reason = reason

    @property
    def found(self) -> bool:
        return self.homography is not None

    def image_to_mat(self, points: numpy.ndarray) -> numpy.ndarray:
        """Image pixels to mat millimetres, for an ``(n, 2)`` array of points."""
        return _transform(points=points, homography=self._require_homography())

    def mat_to_image(self, points: numpy.ndarray) -> numpy.ndarray:
        """Mat millimetres to image pixels, for an ``(n, 2)`` array of points."""
        return _transform(points=points, homography=numpy.linalg.inv(self._require_homography()))

    def _require_homography(self) -> numpy.ndarray:
        if self.homography is None:
            raise ValueError(f'The mat was not found in this photograph: {self.reason}')

        return self.homography


class MatLocator:
    """Holds the ArUco detector, which is worth building once rather than per photograph."""

    def __init__(self, geometry: MatGeometry, minimum_markers: int = DEFAULT_MINIMUM_MARKERS) -> None:
        if not 1 <= minimum_markers <= len(geometry.marker_ids):
            raise ValueError(
                f'minimum_markers must be between 1 and the {len(geometry.marker_ids)} markers the '
                f'mat has, got {minimum_markers}.'
            )

        self.geometry = geometry
        self.minimum_markers = int(minimum_markers)
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, geometry.dictionary_name))
        parameters = cv2.aruco.DetectorParameters()
        # Sub-pixel corners: the homography is only as good as the sixteen points it is fitted
        # to, and every card pose downstream inherits its error.
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    def locate(self, image: numpy.ndarray) -> MatLocation:
        corners, ids, _ = self._detector.detectMarkers(image)
        sightings = {}  # type: Dict[int, List[numpy.ndarray]]
        for marker_corners, marker_id in zip(corners, [] if ids is None else ids.flatten()):
            sightings.setdefault(int(marker_id), []).append(marker_corners.reshape(4, 2))

        expected = self.geometry.marker_ids
        duplicated = sorted(marker_id for marker_id in expected if len(sightings.get(marker_id, [])) > 1)
        trusted = sorted(marker_id for marker_id in expected if len(sightings.get(marker_id, [])) == 1)
        missing = sorted(marker_id for marker_id in expected if marker_id not in trusted)

        if len(trusted) < self.minimum_markers:
            reason = f'{len(trusted)} of the mat markers were found, {self.minimum_markers} are needed'
            if duplicated:
                reason += f' (ids {duplicated} were seen twice, so neither copy is trusted)'
            return MatLocation(
                homography=None,
                markers_found=trusted,
                markers_missing=missing,
                markers_duplicated=duplicated,
                reprojection_error_mm=None,
                reason=reason,
            )

        image_points = numpy.concatenate([sightings[marker_id][0] for marker_id in trusted]).astype(
            numpy.float32
        )
        mat_points = numpy.concatenate([self.geometry.marker_corners_mm[marker_id] for marker_id in trusted])
        homography, _ = cv2.findHomography(image_points, mat_points)
        if homography is None:
            return MatLocation(
                homography=None,
                markers_found=trusted,
                markers_missing=missing,
                markers_duplicated=duplicated,
                reprojection_error_mm=None,
                reason='the trusted markers do not define a homography',
            )

        residuals = _transform(points=image_points, homography=homography) - mat_points
        return MatLocation(
            homography=homography,
            markers_found=trusted,
            markers_missing=missing,
            markers_duplicated=duplicated,
            reprojection_error_mm=float(numpy.linalg.norm(residuals, axis=1).max()),
        )


def _transform(points: numpy.ndarray, homography: numpy.ndarray) -> numpy.ndarray:
    array = numpy.asarray(points, dtype=numpy.float64).reshape(1, -1, 2)

    return cv2.perspectiveTransform(array, homography)[0]
