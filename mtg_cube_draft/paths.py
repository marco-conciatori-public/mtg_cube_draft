"""
Project-root anchored paths.

Nothing in this project resolves a path against the current working directory. Scripts are
launched from the IDE Run button, which may set the working directory to either the project
root or the script's own folder, so a CWD-relative path works about half the time. Every
path is built from :func:`project_root` instead, which is found once by walking up from this
file and then cached.

This also keeps working when the repo is vendored into a robot repo as a git submodule: a
submodule directory carries both a ``pyproject.toml`` and a ``.git`` file, so the walk stops
there rather than escaping into the parent repository.
"""

import functools
from pathlib import Path

# A .git submodule entry is a file, not a directory, so existence is the only safe test.
_ROOT_MARKERS = ('pyproject.toml', '.git')
_MAX_PARENT_WALK = 6


@functools.lru_cache(maxsize=1)
def project_root() -> Path:
    """Absolute path of the repository root, independent of the working directory."""
    start = Path(__file__).resolve().parent
    for candidate in [start, *list(start.parents)[:_MAX_PARENT_WALK]]:
        if any((candidate / marker).exists() for marker in _ROOT_MARKERS):
            return candidate

    raise RuntimeError(
        f'Could not locate the project root above "{start}". Expected to find one of '
        f'{_ROOT_MARKERS} within {_MAX_PARENT_WALK} parent directories.'
    )


def from_root(*parts: str) -> Path:
    """Build an absolute path from parts relative to the project root."""
    return project_root().joinpath(*parts)


def config_folder() -> Path:
    """Folder holding the committed TOML config files, one per script."""
    return from_root('configs')


def data_folder(*parts: str, create: bool = False) -> Path:
    """
    Folder holding regenerable working data: downloaded card images, built hash databases,
    capture photos, annotated test-harness output. Gitignored.

    Pass ``create=True`` to make the folder if it does not exist yet.
    """
    folder = from_root('data', *parts)
    if create:
        folder.mkdir(parents=True, exist_ok=True)

    return folder
