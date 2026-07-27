from mtg_cube_draft import paths


def test_project_root_is_the_folder_holding_pyproject():
    root = paths.project_root()

    assert (root / 'pyproject.toml').is_file()
    assert (root / 'mtg_cube_draft' / '__init__.py').is_file()


def test_project_root_does_not_depend_on_the_working_directory(monkeypatch, tmp_path):
    expected = paths.project_root()

    # The cache would hide a CWD-dependent implementation, so drop it before moving.
    paths.project_root.cache_clear()
    monkeypatch.chdir(tmp_path)

    assert paths.project_root() == expected


def test_from_root_joins_parts_onto_the_root():
    assert paths.from_root('a', 'b.toml') == paths.project_root() / 'a' / 'b.toml'


def test_config_folder_sits_under_the_root():
    assert paths.config_folder() == paths.project_root() / 'configs'


def test_data_folder_sits_under_the_root_and_accepts_parts():
    assert paths.data_folder() == paths.project_root() / 'data'
    assert paths.data_folder('card_images') == paths.project_root() / 'data' / 'card_images'


def test_data_folder_creates_on_request(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, 'from_root', lambda *parts: tmp_path.joinpath(*parts))

    created = paths.data_folder('nested', 'folder', create=True)

    assert created.is_dir()
