"""
Read a labelled photo session: what was photographed, and which cards each photo holds.

A session is the folder the Jetson's capture tool writes (``scripts/capture_mat_photos.py`` in
``voice_robot_interaction``) and 0.7 filled in: ``photo_NNN.png``, a ``session.json`` describing
every photo, and one ``layout_NN.cards.txt`` per card layout with the names a human read off the
photographs. Several photos share a layout, since a layout was shot under several lights.

A label is a card name with an optional note after a ``#``. The note is not decoration: it is
where the unusual cases were written down (a proxy, glare, an overlap), and the scoring harness
prints it beside a miss so that the miss explains itself.

**A note that starts with "not scored"** takes the card out of the score: it is a case the
recogniser is not asked to handle, such as a card half covered by another (Marco, 2026-12-13:
he lays every pack out himself, so cards never overlap in a draft). The card stays on the
labels, so that recognising it anyway is not counted as wrong.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SESSION_FILE = 'session.json'
_NOT_SCORED = 'not scored'


@dataclass(frozen=True)
class Label:
    name: str
    note: str = ''
    scored: bool = True

    def describe(self) -> str:
        return f'{self.name}  # {self.note}' if self.note else self.name


@dataclass(frozen=True)
class SessionPhoto:
    file_name: str
    path: Path
    layout: int
    labels: tuple[Label, ...]
    # The photo's whole session.json entry: lighting, headlight, pack size, measurements.
    details: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def stem(self) -> str:
        return Path(self.file_name).stem


def load_session(folder: Path) -> list[SessionPhoto]:
    """Every photo of a session with its labels, in the order they were taken."""
    session_path = folder / _SESSION_FILE
    if not session_path.is_file():
        raise FileNotFoundError(f'No {_SESSION_FILE} in "{folder}": is this a capture session folder?')

    session = json.loads(session_path.read_text(encoding='utf-8'))
    labels_by_file: dict[str, tuple[Label, ...]] = {}
    photos = []
    for run in session.get('runs', []):
        for entry in run.get('photos', []):
            cards_file = entry['cards_file']
            if cards_file not in labels_by_file:
                labels_by_file[cards_file] = tuple(read_labels(folder / cards_file))
            photos.append(
                SessionPhoto(
                    file_name=entry['file_name'],
                    path=folder / entry['file_name'],
                    layout=int(entry['layout']),
                    labels=labels_by_file[cards_file],
                    details=entry,
                )
            )

    return photos


def read_labels(path: Path) -> list[Label]:
    """The card names in a ``.cards.txt`` file. Blank lines and ``#`` lines are skipped."""
    if not path.is_file():
        raise FileNotFoundError(f'Label file not found: "{path}".')

    labels = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        name, _, note = line.partition('#')
        name = name.strip()
        if not name:
            continue
        if any(label.name == name for label in labels):
            # A cube holds one copy of each card, so this is a typo or a copy-paste slip.
            raise ValueError(f'"{name}" is listed twice in "{path}" (line {line_number}).')
        note = note.strip()
        labels.append(Label(name=name, note=note, scored=not note.lower().startswith(_NOT_SCORED)))

    return labels
