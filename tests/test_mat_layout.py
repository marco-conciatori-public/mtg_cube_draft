import tomllib

import pytest

from mtg_cube_draft.offline import mat_layout
from mtg_cube_draft.offline.mat_layout import Rectangle

# Small, round numbers so the expected positions in the tests can be worked out by hand.
_LAYOUT_KWARGS = {
    'page_width_mm': 200.0,
    'page_height_mm': 100.0,
    'page_margin_mm': 5.0,
    'aruco_dictionary': 'DICT_4X4_50',
    'marker_ids': [0, 1, 2, 3],
    'marker_size_mm': 10.0,
    'marker_quiet_zone_mm': 2.0,
    'marker_inset_mm': 3.0,
    'card_slot_columns': 2,
    'card_slot_rows': 1,
    'card_slot_width_mm': 40.0,
    'card_slot_height_mm': 60.0,
    'card_slot_column_gap_mm': 4.0,
    'card_slot_row_gap_mm': 4.0,
}


def build(**overrides):
    return mat_layout.build_layout(**{**_LAYOUT_KWARGS, **overrides})


def test_corners_run_clockwise_from_the_top_left():
    """The order cv2.aruco.detectMarkers returns, so the two can be compared directly."""
    corners = Rectangle(x_mm=10.0, y_mm=20.0, width_mm=4.0, height_mm=6.0).corners_mm()

    assert corners == ((10.0, 20.0), (14.0, 20.0), (14.0, 26.0), (10.0, 26.0))


def test_touching_rectangles_do_not_count_as_overlapping():
    left = Rectangle(x_mm=0.0, y_mm=0.0, width_mm=10.0, height_mm=10.0)
    flush = Rectangle(x_mm=10.0, y_mm=0.0, width_mm=10.0, height_mm=10.0)
    biting = Rectangle(x_mm=9.0, y_mm=0.0, width_mm=10.0, height_mm=10.0)

    assert not left.overlaps(flush)
    assert left.overlaps(biting)


def test_markers_sit_in_the_four_corners_of_the_field():
    layout = build()
    by_position = {marker.position: marker for marker in layout.markers}

    # Field starts at 5, marker patch inset another 3, marker inset another 2 for the quiet
    # zone: 10 mm in from the sheet edge, and 10 mm square.
    assert by_position['top_left'].square == Rectangle(10.0, 10.0, 10.0, 10.0)
    assert by_position['top_right'].square == Rectangle(180.0, 10.0, 10.0, 10.0)
    assert by_position['bottom_right'].square == Rectangle(180.0, 80.0, 10.0, 10.0)
    assert by_position['bottom_left'].square == Rectangle(10.0, 80.0, 10.0, 10.0)


def test_marker_ids_are_assigned_clockwise_from_the_top_left():
    layout = build(marker_ids=[7, 8, 9, 10])

    assert [(marker.position, marker.id) for marker in layout.markers] == [
        ('top_left', 7),
        ('top_right', 8),
        ('bottom_right', 9),
        ('bottom_left', 10),
    ]


def test_the_quiet_zone_surrounds_the_marker_square():
    marker = build().markers[0]

    assert marker.quiet_zone.contains(marker.square)
    assert marker.square.width_mm == pytest.approx(marker.quiet_zone.width_mm - 4.0)


def test_card_slots_are_centred_and_row_major():
    layout = build()

    # Two 40 mm slots with a 4 mm gap is 84 mm, centred on a 200 mm sheet.
    assert layout.card_slots[0] == Rectangle(58.0, 20.0, 40.0, 60.0)
    assert layout.card_slots[1] == Rectangle(102.0, 20.0, 40.0, 60.0)
    assert layout.card_grid() == Rectangle(58.0, 20.0, 84.0, 60.0)


def test_zero_columns_switches_the_grid_off_entirely():
    layout = build(card_slot_columns=0)

    assert layout.card_slots == ()
    assert layout.card_grid() is None
    assert layout.card_slot_columns == 0


def test_the_legend_area_is_the_strip_left_of_the_cards():
    layout = build()

    assert layout.legend_area.x_mm == 5.0
    assert layout.legend_area.right_mm == 58.0
    # Between the bottom of the top-left patch and the top of the bottom-left one.
    assert layout.legend_area.y_mm == 22.0
    assert layout.legend_area.bottom_mm == 78.0


def test_a_card_slot_overlapping_a_marker_is_rejected():
    """The failure that matters: a card laid there hides a marker and the mat is lost."""
    with pytest.raises(ValueError, match=r'overlaps the .* marker'):
        build(card_slot_width_mm=90.0)


def test_markers_that_collide_with_each_other_are_rejected():
    """Each patch still fits the field on its own; there is just no room for four of them."""
    with pytest.raises(ValueError, match='patches overlap'):
        build(marker_size_mm=50.0, card_slot_columns=0)


def test_a_marker_hanging_off_the_sheet_is_rejected():
    with pytest.raises(ValueError, match='does not fit inside the mat field'):
        build(marker_size_mm=200.0, card_slot_columns=0)


def test_a_missing_quiet_zone_is_rejected():
    """Without a white patch the black marker border has nothing to contrast against."""
    with pytest.raises(ValueError, match='quiet_zone_mm must be positive'):
        build(marker_quiet_zone_mm=0.0)


@pytest.mark.parametrize('ids', [[0, 1, 2], [0, 1, 2, 3, 4], [0, 1, 1, 2], [0, 1, 2, -1]])
def test_bad_marker_id_lists_are_rejected(ids):
    with pytest.raises(ValueError, match='marker_ids'):
        build(marker_ids=ids)


def test_a_margin_that_eats_the_whole_sheet_is_rejected():
    with pytest.raises(ValueError, match='no mat field'):
        build(page_margin_mm=60.0)


def test_the_geometry_artifact_parses_as_toml_and_matches_the_layout():
    layout = build()

    geometry = tomllib.loads(mat_layout.geometry_toml(layout))

    assert geometry['mat_width_mm'] == 200.0
    assert geometry['mat_height_mm'] == 100.0
    assert geometry['aruco_dictionary'] == 'DICT_4X4_50'
    assert geometry['marker_size_mm'] == 10.0
    assert geometry['marker_ids'] == [0, 1, 2, 3]
    assert geometry['card_slot_rows'] == 1
    assert geometry['card_slot_columns'] == 2
    assert geometry['card_slots_mm'] == [[58.0, 20.0, 40.0, 60.0], [102.0, 20.0, 40.0, 60.0]]
    # The page shrunk by its 5 mm margin.
    assert geometry['field_mm'] == [5.0, 5.0, 190.0, 90.0]

    assert [entry['id'] for entry in geometry['marker']] == [0, 1, 2, 3]
    assert geometry['marker'][0]['position'] == 'top_left'
    assert geometry['marker'][0]['corners_mm'] == [
        [10.0, 10.0],
        [20.0, 10.0],
        [20.0, 20.0],
        [10.0, 20.0],
    ]
    # The marker square grown by its 2 mm quiet zone.
    assert geometry['marker'][0]['quiet_zone_mm'] == [8.0, 8.0, 14.0, 14.0]


def test_the_geometry_artifact_keeps_whole_numbers_as_floats():
    """A consumer reading 420 as an int and 419.5 as a float would be a nasty surprise."""
    geometry = tomllib.loads(mat_layout.geometry_toml(build()))

    assert isinstance(geometry['mat_width_mm'], float)
    assert all(isinstance(value, float) for value in geometry['card_slots_mm'][0])


def test_an_empty_grid_still_produces_a_readable_artifact():
    geometry = tomllib.loads(mat_layout.geometry_toml(build(card_slot_columns=0)))

    assert geometry['card_slots_mm'] == []
    assert geometry['card_slot_rows'] == 0
