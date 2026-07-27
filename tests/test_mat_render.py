import cv2
import numpy as np
import pytest

from mtg_cube_draft.offline import generate_mat, mat_render
from mtg_cube_draft.offline.mat_layout import Rectangle
from mtg_cube_draft.offline.pdf_canvas import to_points

# Enough resolution to detect comfortably without making the test slow. The real arm camera
# sees an A3 mat at roughly 4.6 px/mm at 1080p, which is coarser than this.
_TEST_DPI = 150.0
_PIXELS_PER_MM = _TEST_DPI / 25.4

# ArUco corner detection without sub-pixel refinement lands within a pixel or so, and the
# renderer rounds to whole pixels on top of that.
_CORNER_TOLERANCE_MM = 0.5


@pytest.fixture
def shipped_mat(shipped_mat_parameters):
    return (
        generate_mat.layout_from_config(shipped_mat_parameters),
        generate_mat.style_from_config(shipped_mat_parameters),
    )


def test_the_shipped_config_produces_a_valid_layout(shipped_mat):
    """build_layout raises on a mat whose cards could cover a marker, so reaching here is it."""
    layout, _ = shipped_mat

    assert len(layout.markers) == 4
    assert len(layout.card_slots) == layout.card_slot_rows * layout.card_slot_columns


def test_marker_cells_come_from_opencv_itself():
    """Printing OpenCV's own rendering is what makes the mat detectable by construction."""
    cells = mat_render.marker_cells(dictionary_name='DICT_4X4_50', marker_id=0)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    assert cells.shape == (6, 6)
    assert np.array_equal(cells, dictionary.generateImageMarker(0, 6) == 0)
    # The border ring is black, which is why the mat prints a white patch underneath.
    assert cells[0].all() and cells[-1].all()


def test_an_unknown_dictionary_names_the_ones_that_exist():
    with pytest.raises(ValueError, match='DICT_4X4_50'):
        mat_render.aruco_dictionary('DICT_NOT_REAL')


def test_a_marker_id_outside_the_dictionary_is_rejected():
    with pytest.raises(ValueError, match='outside DICT_4X4_50'):
        mat_render.marker_cells(dictionary_name='DICT_4X4_50', marker_id=50)


def test_markers_are_drawn_last_so_nothing_can_cover_them(shipped_mat):
    layout, style = shipped_mat

    primitives = mat_render.build_display_list(layout=layout, style=style)
    quiet_zones = [marker.quiet_zone for marker in layout.markers]
    first_marker_index = min(
        index
        for index, primitive in enumerate(primitives)
        if isinstance(primitive, mat_render.FilledRectangle) and primitive.rectangle in quiet_zones
    )

    later = primitives[first_marker_index:]
    assert not any(isinstance(primitive, mat_render.OutlinedRectangle) for primitive in later)
    assert not any(isinstance(primitive, mat_render.Label) for primitive in later)


def test_the_legend_stays_inside_its_strip(shipped_mat):
    """Legend text running over the card area would give the contour stage things to chew on."""
    layout, style = shipped_mat

    labels = [
        primitive
        for primitive in mat_render.build_display_list(layout=layout, style=style)
        if isinstance(primitive, mat_render.Label)
    ]

    assert labels
    for label in labels:
        assert label.x_mm >= layout.legend_area.x_mm
        assert label.x_mm + label.max_width_mm <= layout.legend_area.right_mm
        assert layout.legend_area.y_mm <= label.baseline_y_mm <= layout.legend_area.bottom_mm


def test_a_legend_that_does_not_fit_is_refused_rather_than_drawn_over_the_cards(shipped_mat):
    layout, style = shipped_mat
    oversized = mat_render.MatStyle(**{**vars(style), 'calibration_length_mm': 10_000.0})

    with pytest.raises(ValueError, match='calibration_length_mm'):
        mat_render.build_display_list(layout=layout, style=oversized)


def test_opencv_detects_every_marker_where_the_layout_says_it_is(shipped_mat):
    """
    The test that matters: render the mat, hand it back to cv2.aruco, and check that all four
    markers are found at the millimetre positions the geometry artifact promises the detector.

    This closes the loop the whole task exists for. If the mat and the artifact ever disagree,
    every millimetre the robot reports is wrong and nothing downstream would notice.
    """
    layout, style = shipped_mat
    image = mat_render.render_image(layout=layout, style=style, dots_per_inch=_TEST_DPI)

    detector = cv2.aruco.ArucoDetector(
        mat_render.aruco_dictionary(layout.dictionary_name),
        cv2.aruco.DetectorParameters(),
    )
    corners, ids, _ = detector.detectMarkers(image)

    assert ids is not None, 'no markers detected at all'
    assert sorted(int(marker_id) for marker_id in ids.ravel()) == sorted(
        marker.id for marker in layout.markers
    )

    expected = {marker.id: np.array(marker.square.corners_mm()) for marker in layout.markers}
    for quad, marker_id in zip(corners, ids.ravel(), strict=True):
        detected_mm = quad.reshape(4, 2) / _PIXELS_PER_MM
        assert np.abs(detected_mm - expected[int(marker_id)]).max() < _CORNER_TOLERANCE_MM


def test_the_rendered_image_is_the_sheet_at_the_requested_resolution(shipped_mat):
    layout, style = shipped_mat

    image = mat_render.render_image(layout=layout, style=style, dots_per_inch=_TEST_DPI)

    assert image.shape[1] == round(layout.page.width_mm * _PIXELS_PER_MM)
    assert image.shape[0] == round(layout.page.height_mm * _PIXELS_PER_MM)


def test_card_slots_do_not_bleed_into_the_marker_patches(shipped_mat):
    """A slot outline crossing a quiet zone would eat into the marker's white surround."""
    layout, _ = shipped_mat

    for marker in layout.markers:
        assert not any(slot.overlaps(marker.quiet_zone) for slot in layout.card_slots)


def test_white_runs_merge_adjacent_cells():
    row = np.array([True, False, False, True, False, True])

    assert mat_render._white_runs(row) == [(1, 3), (4, 5)]


def test_the_pdf_draws_each_marker_square_at_its_layout_position(shipped_mat):
    """
    Cross-check the printed path against the layout, including the flip to PDF's y-up axis.

    The raster round-trip above cannot catch a mirrored PDF, and neither can anything else
    short of printing the sheet.
    """
    layout, style = shipped_mat
    content = mat_render.render_pdf(layout=layout, style=style).to_bytes().decode('latin-1')

    for marker in layout.markers:
        square = marker.square
        bottom_up_y_mm = layout.page.height_mm - square.bottom_mm
        assert _rectangle_operator(square, bottom_up_y_mm) in content


def _rectangle_operator(square: Rectangle, bottom_up_y_mm: float) -> str:
    return (
        f'{to_points(square.x_mm):.4f} {to_points(bottom_up_y_mm):.4f} '
        f'{to_points(square.width_mm):.4f} {to_points(square.height_mm):.4f} re f'
    )
