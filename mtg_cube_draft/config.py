"""
TOML config loading.

Priority, highest wins: Python kwargs > CLI arguments (``--key value``) > TOML file.

Running a script with **zero CLI arguments must always work**, because scripts are launched
from the IDE Run button, which passes none. Every parameter therefore has a default in the
TOML file, and CLI arguments are only overrides layered on top. Command line support is
opt-in per script via ``read_from_command_line``; a script with no command line interface at
all is fine, and often preferable.

A call supplies either an explicit ``toml_path`` or a ``caller_name`` (the calling script's
``__file__``, resolved to ``<configs>/<stem>.toml``). Paths are anchored to the project root,
never to the working directory.

Config files use flat top-level keys. Nested TOML tables load fine and are returned as
dicts, but they get no command line override, so keep anything tunable at the top level.

Annotations here are deliberately ``typing.Dict`` / ``typing.Optional`` rather than
``dict[...]`` / ``X | None``: this module is shared with the robot, where the interpreter
can be as old as 3.8. See ``vermin.ini``.
"""

import argparse
import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

from . import paths

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.8 to 3.10, where tomllib does not exist yet
    import tomli as tomllib

_TRUE_STRINGS = frozenset({'true', 't', 'yes', 'y', 'on', '1'})
_FALSE_STRINGS = frozenset({'false', 'f', 'no', 'n', 'off', '0'})

_VERBOSE_PRINT_LEVEL = 3


def import_args(
    toml_path: Optional[Union[str, Path]] = None,
    caller_name: Optional[str] = None,
    config_folder: Optional[Union[str, Path]] = None,
    read_from_command_line: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Load a script's parameters. See the module docstring for the priority rules.

    :param toml_path: explicit path to a config file, absolute or relative to the project
        root. Mutually exclusive with ``caller_name``.
    :param caller_name: the calling script's ``__file__``, resolved to
        ``<config_folder>/<stem>.toml``. Mutually exclusive with ``toml_path``.
    :param config_folder: override for the folder searched by ``caller_name``. Defaults to
        the project's ``configs/``.
    :param read_from_command_line: parse ``--key value`` overrides from the command line.
        Leave False for scripts that have no command line interface.
    :param kwargs: overrides that beat both the file and the command line.
    """
    if (toml_path is None) == (caller_name is None):
        raise ValueError('Supply exactly one of toml_path or caller_name.')

    if caller_name is not None:
        folder = Path(config_folder) if config_folder is not None else paths.config_folder()
        resolved_path = folder / f'{Path(caller_name).resolve().stem}.toml'
    else:
        resolved_path = Path(toml_path)
        if not resolved_path.is_absolute():
            resolved_path = paths.from_root(str(resolved_path))

    data_dict = read_toml(toml_path=resolved_path)

    if read_from_command_line:
        # Command line arguments have priority over the file.
        data_dict = from_command_line(default_data_dict=data_dict)

    # Function arguments have priority over the file AND the command line.
    data_dict = from_function_arguments(default_data_dict=data_dict, **kwargs)

    if data_dict.get('verbose', 0) >= _VERBOSE_PRINT_LEVEL:
        print(f'Config file: "{resolved_path}"')
        print('Imported parameters:')
        for key in sorted(data_dict):
            print(f'  {key}: {data_dict[key]}')

    return data_dict


def read_toml(toml_path: Union[str, Path]) -> Dict[str, Any]:
    """Read a TOML file into a dict, with an explanatory error if it is missing."""
    toml_path = Path(toml_path)
    if not toml_path.is_file():
        raise FileNotFoundError(
            f'Config file not found: "{toml_path}". Every script needs a config file supplying '
            f'a default for every parameter, so that running it with no command line arguments '
            f'works.'
        )

    with open(toml_path, 'rb') as config_file:
        return tomllib.load(config_file)


def from_command_line(default_data_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Layer ``--key value`` overrides on top of the values already loaded from the file."""
    parser = argparse.ArgumentParser(
        description='Every argument is optional and overrides the matching value in the TOML '
        'config file. Running with no arguments at all uses the file as-is.'
    )
    for key, value in default_data_dict.items():
        _add_override_argument(parser=parser, key=key, default_value=value)

    updated_data_dict = copy.deepcopy(default_data_dict)
    for key, value in vars(parser.parse_args()).items():
        # None means the argument was absent, which leaves the file value in place. TOML has
        # no null, so a real config value can never be None and this is unambiguous.
        if value is not None:
            updated_data_dict[key] = value

    return updated_data_dict


def from_function_arguments(default_data_dict: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
    """Layer Python keyword arguments on top, the highest priority source."""
    updated_data_dict = copy.deepcopy(default_data_dict)
    updated_data_dict.update(kwargs)

    return updated_data_dict


def _add_override_argument(parser: argparse.ArgumentParser, key: str, default_value: Any) -> None:
    flag = f'--{key}'

    # bool is a subclass of int, so it has to be tested first.
    if isinstance(default_value, bool):
        # argparse cannot take bool as a type: bool('false') is True.
        parser.add_argument(flag, dest=key, type=_parse_bool, default=None)
    elif isinstance(default_value, list):
        item_type = type(default_value[0]) if default_value else str
        parser.add_argument(flag, dest=key, nargs='*', type=item_type, default=None)
    elif isinstance(default_value, dict):
        # Nested tables get no command line override, see the module docstring.
        return
    else:
        parser.add_argument(flag, dest=key, type=type(default_value), default=None)


def _parse_bool(text: str) -> bool:
    lowered = str(text).strip().lower()
    if lowered in _TRUE_STRINGS:
        return True
    if lowered in _FALSE_STRINGS:
        return False

    accepted = sorted(_TRUE_STRINGS) + sorted(_FALSE_STRINGS)
    raise argparse.ArgumentTypeError(f'Expected a boolean, got "{text}". Accepted: {accepted}.')
