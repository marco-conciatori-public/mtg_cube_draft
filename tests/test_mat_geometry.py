import tomllib

import numpy
import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.runtime.mat_geometry import MatGeometry


@pytest.fixture
def committed():
    with open(paths.config_folder() / 'mat_geometry.toml', 'rb') as geometry_file:
        return tomllib.load(geometry_file)


def test_the_committed_artifact_loads():
    geometry = MatGeometry.load()

    assert geometry.marker_ids == [0, 1, 2, 3]
    assert geometry.dictionary_name == 'DICT_4X4_50'
    assert (geometry.width_mm, geometry.height_mm) == (420.0, 297.0)
    assert geometry.field_mm == (5.0, 5.0, 410.0, 287.0)
    assert geometry.quiet_zones_mm[0] == (8.0, 8.0, 26.0, 26.0)
    assert len(geometry.card_slots_mm) == 15


def test_marker_corners_come_in_the_order_aruco_returns_them():
    geometry = MatGeometry.load()

    corners = geometry.marker_corners_mm[0]

    assert corners.dtype == numpy.float32
    assert corners.tolist() == [[12.0, 12.0], [30.0, 12.0], [30.0, 30.0], [12.0, 30.0]]


def test_an_artifact_from_before_the_card_finder_asks_to_be_regenerated(committed):
    """The field and the quiet zones were added for 0.8; an older file says how to get them."""
    del committed['field_mm']

    with pytest.raises(ValueError, match='regenerate it'):
        MatGeometry.from_dict(committed)


def test_a_marker_without_its_quiet_zone_is_refused(committed):
    del committed['marker'][2]['quiet_zone_mm']

    with pytest.raises(ValueError, match='quiet_zone_mm'):
        MatGeometry.from_dict(committed)


def test_a_rectangle_needs_four_numbers_and_a_size(committed):
    committed['field_mm'] = [5.0, 5.0, 0.0, 287.0]

    with pytest.raises(ValueError, match='positive size'):
        MatGeometry.from_dict(committed)


def test_a_relative_path_is_anchored_to_the_project_root(relocate_project_root):
    artifact = (paths.config_folder() / 'mat_geometry.toml').read_bytes()
    root = relocate_project_root()
    (root / 'elsewhere').mkdir()
    (root / 'elsewhere' / 'geometry.toml').write_bytes(artifact)

    geometry = MatGeometry.load('elsewhere/geometry.toml')

    assert geometry.marker_ids == [0, 1, 2, 3]
