import sys

import pytest

from mtg_cube_draft import config

_SAMPLE_TOML = """
name = "default name"
threshold = 12
scale = 0.5
enabled = true
sizes = [1, 2, 3]

[nested]
key = "value"
"""


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / 'sample.toml'
    path.write_text(_SAMPLE_TOML, encoding='utf-8')

    return path


def test_reads_every_value_from_the_file(config_file):
    loaded = config.import_args(toml_path=config_file)

    assert loaded['name'] == 'default name'
    assert loaded['threshold'] == 12
    assert loaded['scale'] == 0.5
    assert loaded['enabled'] is True
    assert loaded['sizes'] == [1, 2, 3]
    assert loaded['nested'] == {'key': 'value'}


def test_zero_command_line_arguments_works(config_file, monkeypatch):
    """The IDE Run button passes no arguments, and pytest's own argv must not leak in."""
    monkeypatch.setattr(sys, 'argv', ['pytest', '--some-unrelated-flag', 'value'])

    loaded = config.import_args(toml_path=config_file)

    assert loaded['threshold'] == 12


def test_caller_name_resolves_to_a_file_named_after_the_script(tmp_path):
    (tmp_path / 'my_script.toml').write_text('threshold = 99\n', encoding='utf-8')

    loaded = config.import_args(caller_name='/somewhere/else/my_script.py', config_folder=tmp_path)

    assert loaded['threshold'] == 99


def test_keyword_arguments_override_the_file(config_file):
    loaded = config.import_args(toml_path=config_file, threshold=42)

    assert loaded['threshold'] == 42


def test_keyword_arguments_can_add_keys_absent_from_the_file(config_file):
    loaded = config.import_args(toml_path=config_file, brand_new=7)

    assert loaded['brand_new'] == 7


def test_command_line_overrides_the_file(config_file, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['script', '--threshold', '30', '--name', 'from cli'])

    loaded = config.import_args(toml_path=config_file, read_from_command_line=True)

    assert loaded['threshold'] == 30
    assert loaded['name'] == 'from cli'
    # Untouched values still come from the file.
    assert loaded['scale'] == 0.5


def test_keyword_arguments_beat_the_command_line(config_file, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['script', '--threshold', '30'])

    loaded = config.import_args(toml_path=config_file, read_from_command_line=True, threshold=42)

    assert loaded['threshold'] == 42


@pytest.mark.parametrize('text', ['false', 'False', 'no', 'off', '0'])
def test_command_line_parses_falsey_booleans(config_file, monkeypatch, text):
    """bool('false') is True, so a naive type=bool would silently ignore this."""
    monkeypatch.setattr(sys, 'argv', ['script', '--enabled', text])

    loaded = config.import_args(toml_path=config_file, read_from_command_line=True)

    assert loaded['enabled'] is False


@pytest.mark.parametrize('text', ['true', 'True', 'yes', 'on', '1'])
def test_command_line_parses_truthy_booleans(config_file, monkeypatch, text):
    monkeypatch.setattr(sys, 'argv', ['script', '--enabled', text])

    loaded = config.import_args(toml_path=config_file, read_from_command_line=True)

    assert loaded['enabled'] is True


def test_command_line_rejects_a_non_boolean(config_file, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['script', '--enabled', 'maybe'])

    with pytest.raises(SystemExit):
        config.import_args(toml_path=config_file, read_from_command_line=True)


def test_command_line_overrides_a_list_keeping_the_item_type(config_file, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['script', '--sizes', '7', '8'])

    loaded = config.import_args(toml_path=config_file, read_from_command_line=True)

    assert loaded['sizes'] == [7, 8]


def test_nested_tables_get_no_command_line_flag(config_file, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['script', '--nested', 'anything'])

    with pytest.raises(SystemExit):
        config.import_args(toml_path=config_file, read_from_command_line=True)


def test_missing_file_raises_with_the_path_in_the_message(tmp_path):
    missing = tmp_path / 'absent.toml'

    with pytest.raises(FileNotFoundError, match=r'absent\.toml'):
        config.import_args(toml_path=missing)


def test_supplying_neither_source_is_rejected():
    with pytest.raises(ValueError, match='exactly one'):
        config.import_args()


def test_supplying_both_sources_is_rejected(config_file):
    with pytest.raises(ValueError, match='exactly one'):
        config.import_args(toml_path=config_file, caller_name='script.py')
