import pytest

from mtg_cube_draft import config, paths


@pytest.fixture
def shipped_mat_parameters():
    """
    The committed ``configs/generate_mat.toml``.

    Tests use the real config rather than a fixture of their own wherever they can, because a
    committed config that produces an undetectable mat is exactly the failure worth catching,
    and it would only show up at the printer otherwise.
    """
    return config.import_args(toml_path=paths.config_folder() / 'generate_mat.toml')
