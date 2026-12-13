import cv2
import numpy
import pytest

from mtg_cube_draft.runtime.focus_sweep import (
    FocusSweep,
    centre_region,
    load_parameters,
    mat_region,
    plateau_middle,
    sharpness,
)
from mtg_cube_draft.runtime.mat_geometry import MatGeometry
from mtg_cube_draft.runtime.mat_locator import MatLocator

# The fake lens is sharp from 220 to 290, as the 0.7 session's sweep found the real one.
_PLATEAU = (220, 290)


def _texture() -> numpy.ndarray:
    generator = numpy.random.default_rng(seed=7)
    noise = generator.integers(0, 256, size=(120, 160), dtype=numpy.uint8)

    return cv2.cvtColor(cv2.resize(noise, (320, 240), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeCamera:
    """A lens that takes a few frames to reach the focus it was set to, sharp only on the plateau."""

    def __init__(self, clock: FakeClock, lens_speed: float = 60.0, frame_seconds: float = 0.1) -> None:
        self.clock = clock
        self.lens_speed = lens_speed
        self.frame_seconds = frame_seconds
        self.lens = 0.0
        self.target = 0.0
        self.set_values: list[int] = []
        self.texture = _texture()

    def set_focus(self, value: int) -> None:
        self.target = float(value)
        self.set_values.append(value)

    def capture(self) -> numpy.ndarray:
        self.clock.now += self.frame_seconds
        step = numpy.clip(self.target - self.lens, -self.lens_speed, self.lens_speed)
        self.lens += float(step)
        low, high = _PLATEAU
        off = max(0.0, low - self.lens, self.lens - high)
        if off == 0.0:
            return self.texture.copy()

        return cv2.GaussianBlur(self.texture, (0, 0), sigmaX=0.4 + off / 40.0)


def _sweep(clock: FakeClock, **overrides) -> FocusSweep:
    parameters = dict(load_parameters())
    parameters.update(overrides)
    sweep = FocusSweep.from_parameters(parameters)
    sweep.clock = clock

    return sweep


def test_a_blurred_image_is_less_sharp_and_the_region_is_what_counts():
    texture = _texture()
    blurred = cv2.GaussianBlur(texture, (0, 0), sigmaX=2.0)
    assert sharpness(blurred) < sharpness(texture) / 4

    half_blurred = texture.copy()
    half_blurred[:, 160:] = blurred[:, 160:]
    assert sharpness(half_blurred, region=(0, 0, 160, 240)) == pytest.approx(sharpness(texture[:, :160]))


def test_the_middle_of_the_plateau_is_kept_not_its_sharpest_edge():
    samples = {150: 60.0, 200: 140.0, 220: 300.0, 230: 335.0, 250: 320.0, 270: 330.0, 290: 310.0, 300: 150.0}
    assert plateau_middle(samples, fraction=0.85) == 255
    # a second sharp reading elsewhere, not next to the sharpest, is not part of its plateau
    samples[600] = 300.0
    assert plateau_middle(samples, fraction=0.85) == 255
    assert plateau_middle({400: 10.0}, fraction=0.85) == 400

    with pytest.raises(ValueError):
        plateau_middle({}, fraction=0.85)
    with pytest.raises(ValueError):
        plateau_middle({1: 1.0}, fraction=1.5)


def test_the_sweep_finds_the_plateau_and_leaves_the_lens_in_its_middle():
    clock = FakeClock()
    camera = FakeCamera(clock=clock)

    result = _sweep(clock).run(camera)

    low, high = _PLATEAU
    assert low + 10 <= result.focus <= high - 10
    assert camera.set_values[-1] == result.focus
    # the coarse pass over the whole range, then the fine one around its sharpest
    assert {0, 400, 800} <= set(result.samples)
    assert any(value % 50 for value in result.samples)
    assert result.seconds == pytest.approx(clock.now)


def test_a_step_waits_for_a_slow_lens_to_arrive():
    """A lens set 250 away from where it was reads as soft until it gets there: the step must not
    take that first frame. The 0.7 session's coarse pass at 0.8 s a step read the plateau's edges
    as soft."""
    clock = FakeClock()
    camera = FakeCamera(clock=clock, lens_speed=50.0)
    sweep = _sweep(clock)

    sharp = sweep.measure(camera=camera, value=250, region=None)

    assert camera.lens == pytest.approx(250.0)
    assert sharp == pytest.approx(sharpness(camera.texture))


class HuntingCamera(FakeCamera):
    """A lens that never settles: every frame is sharp or soft in turn."""

    def capture(self) -> numpy.ndarray:
        self.clock.now += self.frame_seconds
        self.lens = 250.0 if self.lens != 250.0 else 600.0
        if self.lens == 250.0:
            return self.texture.copy()

        return cv2.GaussianBlur(self.texture, (0, 0), sigmaX=5.0)


def test_a_step_gives_up_at_its_time_limit():
    clock = FakeClock()
    camera = HuntingCamera(clock=clock)
    sweep = _sweep(clock, settle_maximum_seconds=0.5)

    sweep.measure(camera=camera, value=800, region=None)

    assert clock.now == pytest.approx(0.5)


def test_the_passes_stay_inside_the_camera_range():
    sweep = _sweep(FakeClock(), focus_minimum=0, focus_maximum=820, coarse_step=100)
    assert sweep.coarse_values() == [0, 100, 200, 300, 400, 500, 600, 700, 800, 820]
    assert sweep.fine_values(centre=10) == [0, 10, 20, 30, 40, 50, 60]
    assert sweep.fine_values(centre=820)[-1] == 820

    with pytest.raises(ValueError):
        FocusSweep.from_parameters(dict(load_parameters(), focus_minimum=500, focus_maximum=500))


def test_the_region_is_the_field_of_the_mat_when_it_is_found(mat_scene):
    geometry = MatGeometry.load()
    photo, _ = mat_scene.photograph()
    location = MatLocator(geometry=geometry).locate(photo)

    region = mat_region(location, geometry=geometry, image_shape=photo.shape)

    x, y, width, height = region
    assert x >= 0 and y >= 0 and x + width <= photo.shape[1] and y + height <= photo.shape[0]
    # the field is most of an A3 sheet in landscape, so is its picture
    assert 1.2 < width / height < 1.7
    assert width * height > 0.3 * photo.shape[0] * photo.shape[1]


def test_without_the_mat_the_region_falls_back_to_the_middle_of_the_frame():
    blank = numpy.full((200, 400, 3), 128, dtype=numpy.uint8)
    location = MatLocator(geometry=MatGeometry.load()).locate(blank)

    assert mat_region(location, geometry=MatGeometry.load(), image_shape=blank.shape) is None
    assert centre_region(blank.shape) == (100, 50, 200, 100)
