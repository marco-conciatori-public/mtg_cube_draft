"""
The focus sweep the robot runs on entering the drafting sub-mode (DESIGN.md section 4).

The arm camera's autofocus settles once, when the camera opens, and then holds; from the 0.7
session's parking it settled outside the sharp range in about half the opens, with the far
corner marker blurred out of detection. Waiting for the sharpness to stop changing would not
have caught that: the frames were steady, just steadily soft. A sweep over the manual range
found a plateau, 220 to 290 out of 0 to 800, sharp over the whole mat. So the robot measures its
own focus every time it is parked: a coarse pass over the whole range, a fine pass around the
sharpest value, and the middle of the plateau is kept for the rest of the sub-mode. The config
holds the camera's range and the steps, which belong to the camera; the focus itself is found,
never typed in, so nothing needs calibrating per setup.

Each step has to wait for the lens to arrive. A coarse pass at 0.8 s a step read 200 and 300 as
soft where a finer pass found them on the edge of the plateau, so a step here keeps reading
frames until two in a row agree, within a time limit.

Board-agnostic: the camera is anything with ``set_focus`` and ``capture``, the Jetson's or a
fake in the tests.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocation

_PARAMETERS_FILE = 'focus_sweep.toml'

# (x, y, width, height) in image pixels.
Region = tuple[int, int, int, int]


class FocusCamera(Protocol):
    def set_focus(self, value: int) -> None:
        """Move the lens to a manual focus value, autofocus off."""

    def capture(self) -> numpy.ndarray:
        """The next frame, BGR."""


class FocusResult:
    def __init__(self, focus: int, samples: dict[int, float], seconds: float, region: Region | None) -> None:
        # The value the camera was left at.
        self.focus = focus
        # Sharpness by focus value, every value tried, for the log and for tuning the steps.
        self.samples = samples
        self.seconds = seconds
        # Where the sharpness was measured, None for the whole frame.
        self.region = region

    def __repr__(self) -> str:
        return f'FocusResult(focus {self.focus}, {len(self.samples)} values tried, {self.seconds:.1f} s)'


def sharpness(image: numpy.ndarray, region: Region | None = None) -> float:
    """
    Variance of the Laplacian over ``region`` of the image, the measure of the 0.7 session.

    Higher is sharper, and the scale belongs to the camera and the scene, so a value only means
    something next to others taken of the same scene.
    """
    if region is not None:
        x, y, width, height = region
        image = image[y : y + height, x : x + width]
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def plateau_middle(samples: dict[int, float], fraction: float) -> int:
    """
    The middle of the sharp plateau around the sharpest value.

    The values within ``fraction`` of the sharpest, taken in focus order, form runs; the run that
    holds the sharpest is the plateau, and its middle is the safest value in it: the focus stays
    sharp whichever way the lens settles a little off, or the mat sits a little nearer or farther.
    The sharpest value alone would sit on whichever edge of the plateau noise favoured.
    """
    if not samples:
        raise ValueError('No focus values were tried.')
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f'The plateau fraction must be in (0, 1], got {fraction}.')

    ordered = sorted(samples)
    best = max(ordered, key=lambda value: samples[value])
    threshold = samples[best] * fraction
    position = ordered.index(best)
    low = high = position
    while low > 0 and samples[ordered[low - 1]] >= threshold:
        low -= 1
    while high < len(ordered) - 1 and samples[ordered[high + 1]] >= threshold:
        high += 1

    return round((ordered[low] + ordered[high]) / 2.0)


def mat_region(location: MatLocation, geometry: MatGeometry, image_shape: tuple[int, ...]) -> Region | None:
    """
    The bounding box, in image pixels, of the mat's printed field: where the cards lie, and the
    region the 0.7 session measured its sharpness over. None when the mat was not found.
    """
    if not location.found:
        return None
    x, y, width, height = geometry.field_mm
    corners = numpy.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]], dtype=numpy.float64
    )
    points = location.mat_to_image(corners)
    image_height, image_width = image_shape[:2]
    left = int(max(0, numpy.floor(points[:, 0].min())))
    top = int(max(0, numpy.floor(points[:, 1].min())))
    right = int(min(image_width, numpy.ceil(points[:, 0].max())))
    bottom = int(min(image_height, numpy.ceil(points[:, 1].max())))
    if right - left < 2 or bottom - top < 2:
        return None

    return left, top, right - left, bottom - top


def centre_region(image_shape: tuple[int, ...], fraction: float = 0.5) -> Region:
    """The middle of the frame, ``fraction`` of its width and height: where the mat is aimed."""
    height, width = image_shape[:2]
    region_width, region_height = int(width * fraction), int(height * fraction)

    return (width - region_width) // 2, (height - region_height) // 2, region_width, region_height


class FocusSweep:
    def __init__(
        self,
        focus_minimum: int,
        focus_maximum: int,
        coarse_step: int,
        fine_step: int,
        fine_reach: int,
        plateau_fraction: float,
        settle_tolerance: float,
        settle_minimum_frames: int,
        settle_maximum_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not focus_minimum < focus_maximum:
            raise ValueError(f'The focus range is empty: {focus_minimum} to {focus_maximum}.')
        if coarse_step <= 0 or fine_step <= 0 or fine_reach < 0:
            raise ValueError('The steps must be positive and the fine reach not negative.')

        self.focus_minimum = int(focus_minimum)
        self.focus_maximum = int(focus_maximum)
        self.coarse_step = int(coarse_step)
        self.fine_step = int(fine_step)
        self.fine_reach = int(fine_reach)
        self.plateau_fraction = float(plateau_fraction)
        self.settle_tolerance = float(settle_tolerance)
        self.settle_minimum_frames = max(2, int(settle_minimum_frames))
        self.settle_maximum_seconds = float(settle_maximum_seconds)
        self.clock = clock

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any]) -> 'FocusSweep':
        """Build from a flat config dict, the keys being those of ``configs/focus_sweep.toml``."""
        return cls(
            focus_minimum=parameters['focus_minimum'],
            focus_maximum=parameters['focus_maximum'],
            coarse_step=parameters['coarse_step'],
            fine_step=parameters['fine_step'],
            fine_reach=parameters['fine_reach'],
            plateau_fraction=parameters['plateau_fraction'],
            settle_tolerance=parameters['settle_tolerance'],
            settle_minimum_frames=parameters['settle_minimum_frames'],
            settle_maximum_seconds=parameters['settle_maximum_seconds'],
        )

    def coarse_values(self) -> list[int]:
        values = list(range(self.focus_minimum, self.focus_maximum + 1, self.coarse_step))
        if values[-1] != self.focus_maximum:
            values.append(self.focus_maximum)

        return values

    def fine_values(self, centre: int) -> list[int]:
        low = max(self.focus_minimum, centre - self.fine_reach)
        high = min(self.focus_maximum, centre + self.fine_reach)

        return list(range(low, high + 1, self.fine_step))

    def run(self, camera: FocusCamera, region: Region | None = None) -> FocusResult:
        """
        Sweep, leave the camera at the middle of the plateau, and say where that was.

        ``region`` is where to measure, the same for every value so that they compare: the mat's
        field (:func:`mat_region`) when the caller found the mat, else the whole frame.
        """
        started = self.clock()
        samples: dict[int, float] = {}
        for value in self.coarse_values():
            samples[value] = self.measure(camera=camera, value=value, region=region)
        coarse_best = max(samples, key=lambda value: samples[value])
        for value in self.fine_values(coarse_best):
            if value not in samples:
                samples[value] = self.measure(camera=camera, value=value, region=region)

        focus = plateau_middle(samples, fraction=self.plateau_fraction)
        camera.set_focus(focus)

        return FocusResult(focus=focus, samples=samples, seconds=self.clock() - started, region=region)

    def measure(self, camera: FocusCamera, value: int, region: Region | None) -> float:
        """Move the lens and read frames until two in a row agree, or the time is up."""
        camera.set_focus(value)
        deadline = self.clock() + self.settle_maximum_seconds
        previous: float | None = None
        frames = 0
        while True:
            current = sharpness(camera.capture(), region=region)
            frames += 1
            settled = previous is not None and abs(current - previous) <= self.settle_tolerance * max(
                current, previous, 1e-9
            )
            if (settled and frames >= self.settle_minimum_frames) or self.clock() >= deadline:
                return current
            previous = current


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The sweep's parameters, by default from ``configs/focus_sweep.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE
    if not resolved.is_absolute():
        resolved = paths.from_root(str(resolved))

    return config.read_toml(resolved)
