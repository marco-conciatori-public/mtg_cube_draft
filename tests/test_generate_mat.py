import tomllib
from pathlib import Path

import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.offline import generate_mat


@pytest.fixture
def parameters(shipped_mat_parameters, tmp_path):
    """The shipped config with every output redirected out of the repository."""
    return {
        **shipped_mat_parameters,
        'verbose': 0,
        'pdf_output': str(tmp_path / 'draft_mat.pdf'),
        'png_output': str(tmp_path / 'preview' / 'draft_mat.png'),
        'geometry_output': str(tmp_path / 'mat_geometry.toml'),
        # The preview is only checked for existence here, so keep it cheap.
        'png_dots_per_inch': 60.0,
    }


def test_every_output_is_written(parameters):
    written = generate_mat.generate(parameters)

    assert set(written) == {'pdf', 'png', 'geometry'}
    for path in written.values():
        assert path.is_file()
        assert path.stat().st_size > 0


def test_the_preview_can_be_switched_off(parameters):
    written = generate_mat.generate({**parameters, 'write_png': False})

    assert set(written) == {'pdf', 'geometry'}


def test_output_folders_are_created_as_needed(parameters):
    """The PNG path points at a subfolder that does not exist yet."""
    written = generate_mat.generate(parameters)

    assert written['png'].parent.is_dir()


def test_relative_output_paths_are_anchored_to_the_project_root(parameters, relocate_project_root):
    """A script launched from its own folder must not scatter output next to itself."""
    root = relocate_project_root()

    written = generate_mat.generate({**parameters, 'pdf_output': 'data/mat/draft_mat.pdf'})

    assert written['pdf'] == root / 'data' / 'mat' / 'draft_mat.pdf'
    assert written['pdf'].is_file()


def test_regenerating_gives_a_byte_identical_geometry_artifact(parameters):
    """The artifact is committed, so a no-op run must not show up as a diff."""
    first = generate_mat.generate(parameters)['geometry'].read_bytes()
    second = generate_mat.generate(parameters)['geometry'].read_bytes()

    assert first == second
    assert b'\r\n' not in first


def test_the_geometry_artifact_describes_the_mat_that_was_drawn(parameters):
    written = generate_mat.generate(parameters)

    geometry = tomllib.loads(written['geometry'].read_text(encoding='utf-8'))
    layout = generate_mat.layout_from_config(parameters)

    assert geometry['mat_width_mm'] == layout.page.width_mm
    assert geometry['marker_size_mm'] == layout.marker_size_mm
    assert [entry['id'] for entry in geometry['marker']] == [marker.id for marker in layout.markers]


def test_the_committed_artifact_is_up_to_date_with_the_committed_config(parameters):
    """
    The artifact is what the detector will read, so a stale one is a silent wrong answer.

    If this fails, run mtg_cube_draft/offline/generate_mat.py and commit the result, then
    reprint the mat, because the geometry it describes has changed.
    """
    committed = paths.config_folder() / 'mat_geometry.toml'
    regenerated = generate_mat.generate(parameters)['geometry']

    assert committed.read_text(encoding='utf-8') == regenerated.read_text(encoding='utf-8')


def test_a_config_that_cannot_be_printed_fails_before_anything_is_written(parameters):
    """Slots wide enough to reach the corner markers. The grid still fits the sheet, so this
    is the case a size check alone would wave through."""
    doomed = {**parameters, 'card_slot_width_mm': 75.0}

    with pytest.raises(ValueError, match=r'overlaps the .* marker patch'):
        generate_mat.generate(doomed)

    assert not Path(doomed['pdf_output']).exists()
