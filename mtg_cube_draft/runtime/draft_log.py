"""
Each draft kept on disk (PLAN 3.5; DESIGN.md section 9): its state after every change, so that a
crash or a power cut does not lose it, and a line for each look with the photograph it read, so
that a look can be gone over on the PC with each card's distance and margin, which the panel does
not show (PLAN 1.6).

A draft is a numbered folder under ``data/drafts`` (``configs/draft_log.toml``) holding:

- ``state.json``: the draft state (``DraftState.to_dict``), the card names it needs besides, and
  when it was saved. Written whole after every change, to a file of its own first and then put in
  place, so that a power cut midway leaves the one before whole.
- ``log.jsonl``: one JSON line per event, appended: each look, with every card read and the best
  guess at each card it could not read, and what the draft made of the look; and each UNDO, NEW
  DRAFT and resume.
- ``look_0001.jpg`` and so on: the photograph each look read, at full resolution.

**Entering the drafting sub-mode resumes the last draft** if it still has picks left and its last
change is recent (Marco, 2026-12-20): a crash, a power cut, or leaving and coming back the same
evening go on with it, and a test on another day starts afresh. NEW DRAFT ends it for good. The
state is read back as it was kept, never rebuilt by replaying the looks: a library fixed since
could place them otherwise than the table saw them placed.

The folders are numbered rather than named by the time alone, since the Jetson's clock may be
behind after a power cut until it reaches the network; the time is in the name only for whoever
looks for a draft. Standard library and OpenCV only, as everything in ``runtime/``.
"""

import json
import os
import re
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime.draft_state import DraftState

_PARAMETERS_FILE = 'draft_log.toml'

STATE_FILE = 'state.json'
LOG_FILE = 'log.jsonl'
# What NEW DRAFT leaves in the state of the draft it ends, which is then never resumed.
ENDED_NEW_DRAFT = 'new draft'

# What state.json is, besides the draft's own format (DraftState.to_dict).
_STATE_FORMAT = 1
# A draft's folder: its number first, then when it started.
_FOLDER = re.compile(r'^(\d+)_')
_CAPTURE = re.compile(r'^look_(\d+)\.jpg$')


class DraftLog:
    """One draft's folder: its state, its log and the photographs of its looks."""

    def __init__(self, folder: Path, capture_quality: int = 95) -> None:
        self.folder = folder
        self.capture_quality = capture_quality
        # The looks recorded, so that a resumed draft numbers its photographs on from the last.
        self.looks = _looks_recorded(folder)

    @property
    def name(self) -> str:
        return self.folder.name

    def save(
        self, draft: DraftState, names: Mapping[str, str] | None = None, ended: str | None = None
    ) -> None:
        """
        The draft as it is now, in place of the one before.

        :param names: card names by oracle id, for a pick named after its card has left the mat.
        :param ended: why the draft is over for good (``ENDED_NEW_DRAFT``): it is never resumed.
        """
        state = {
            'format': _STATE_FORMAT,
            'saved': time.time(),
            'saved_at': _clock(),
            'ended': ended,
            'names': dict(names or {}),
            'draft': draft.to_dict(),
        }
        _write_whole(self.folder / STATE_FILE, json.dumps(state, ensure_ascii=False))

    def end(
        self, draft: DraftState, names: Mapping[str, str] | None = None, why: str = ENDED_NEW_DRAFT
    ) -> None:
        """The draft over for good, as NEW DRAFT ends it: kept as it was, never to be resumed."""
        self.save(draft, names=names, ended=why)
        self.record('ended', why=why)

    def record(self, event: str, **details: Any) -> None:
        """A line in the draft's log: what happened, when, and its details, which JSON has to hold."""
        line = json.dumps({'event': event, 'at': _clock(), **details}, ensure_ascii=False)
        with open(self.folder / LOG_FILE, 'a', encoding='utf-8', newline='\n') as file:
            file.write(line + '\n')

    def record_look(self, image: numpy.ndarray | None, **details: Any) -> int:
        """
        A look: the photograph it read, and a line with what it read and what the draft made of it
        (``card_entry`` for each card). The look's number in the draft.
        """
        self.looks += 1
        capture = f'look_{self.looks:04d}.jpg'
        written = image is not None and cv2.imwrite(
            str(self.folder / capture), image, [cv2.IMWRITE_JPEG_QUALITY, self.capture_quality]
        )
        self.record('look', look=self.looks, capture=capture if written else None, **details)

        return self.looks


@dataclass
class Resumed:
    """A draft gone on with after the robot entered the drafting again."""

    log: DraftLog
    draft: DraftState
    names: dict[str, str]


class DraftArchive:
    """The drafts kept on disk, one numbered folder each, the last one the draft to resume."""

    def __init__(
        self, folder: Path, resume_hours: float = 3.0, keep_drafts: int = 20, capture_quality: int = 95
    ) -> None:
        self.folder = folder
        self.resume_hours = resume_hours
        self.keep_drafts = keep_drafts
        self.capture_quality = capture_quality

    @classmethod
    def from_config(cls, path: str | Path | None = None) -> 'DraftArchive':
        parameters = load_parameters(path)

        return cls(
            folder=_resolve(parameters['folder']),
            resume_hours=float(parameters['resume_hours']),
            keep_drafts=int(parameters['keep_drafts']),
            capture_quality=int(parameters['capture_quality']),
        )

    def drafts(self) -> list[Path]:
        """The drafts' folders, the oldest first."""
        if not self.folder.is_dir():
            return []
        numbered = [
            (int(match.group(1)), path)
            for path in self.folder.iterdir()
            if path.is_dir() and (match := _FOLDER.match(path.name))
        ]

        return [path for _, path in sorted(numbered)]

    def start(self, now: float | None = None) -> DraftLog:
        """A new draft's folder, numbered after the last one; the oldest go beyond ``keep_drafts``."""
        existing = self.drafts()
        number = int(_FOLDER.match(existing[-1].name).group(1)) + 1 if existing else 1
        stamp = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime(now))
        folder = self.folder / f'{number:04d}_{stamp}'
        folder.mkdir(parents=True)
        if self.keep_drafts > 0:
            for old in existing[: max(0, len(existing) + 1 - self.keep_drafts)]:
                shutil.rmtree(old, ignore_errors=True)

        return DraftLog(folder, capture_quality=self.capture_quality)

    def resume(self, now: float | None = None) -> tuple[Resumed | None, str]:
        """
        The last draft, to go on with, and why or why not, for the robot's log. Only the last one:
        an older draft left unfinished had a newer one started after it. None when there is none, it
        ended with NEW DRAFT, it is over, it has no look placed, its last change is more than
        ``resume_hours`` old, or it cannot be read. A last change later than now is resumed: the
        clock is behind, after a power cut, which is a time to resume.
        """
        existing = self.drafts()
        if not existing:
            return None, 'no draft kept yet'
        folder = existing[-1]
        try:
            state = json.loads((folder / STATE_FILE).read_text(encoding='utf-8'))
            if not isinstance(state, dict) or state.get('format') != _STATE_FORMAT:
                found = state.get('format') if isinstance(state, dict) else type(state).__name__
                raise ValueError(f'kept in format {found}, not {_STATE_FORMAT}')
            draft = DraftState.from_dict(state['draft'])
            names, saved, ended = dict(state['names']), float(state['saved']), state['ended']
        except FileNotFoundError:
            return None, f'draft {folder.name} has no state kept'
        except (OSError, ValueError, KeyError, TypeError) as error:
            return None, f'draft {folder.name} could not be read ({type(error).__name__}: {error})'
        if ended:
            return None, f'draft {folder.name} ended ({ended})'
        if draft.finished:
            return None, f'draft {folder.name} is over'
        if not draft.started:
            return None, f'draft {folder.name} has no look placed'
        hours = ((time.time() if now is None else now) - saved) / 3600
        if hours > self.resume_hours:
            return None, f'draft {folder.name} last changed {hours:.1f} hours ago'
        log = DraftLog(folder, capture_quality=self.capture_quality)
        resumed = Resumed(log=log, draft=draft, names=names)

        return resumed, f'draft {folder.name} resumed, last changed {max(hours, 0.0) * 60:.0f} minutes ago'


def card_entry(card: Any) -> dict[str, Any]:
    """
    What the log keeps of a card read, or of the best guess at one it could not read (a
    ``CardMatch``): enough to go over the match on the PC.
    """
    return {
        'name': card.name,
        'oracle_id': card.oracle_id,
        'distance': int(card.distance),
        'margin': int(card.margin),
        'runner_up': card.runner_up_name,
        'runner_up_distance': int(card.runner_up_distance),
        'centre_mm': [round(float(value), 1) for value in card.centre_mm],
        'angle_degrees': round(float(card.angle_degrees), 1) + 0.0,  # no -0.0
    }


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The drafts' parameters, by default from ``configs/draft_log.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))


def _looks_recorded(folder: Path) -> int:
    """The highest look number among the photographs and the log's lines: a crash between the two
    leaves one ahead of the other."""
    numbers = [0]
    if folder.is_dir():
        numbers += [int(match.group(1)) for path in folder.iterdir() if (match := _CAPTURE.match(path.name))]
    log = folder / LOG_FILE
    if log.is_file():
        for line in log.read_text(encoding='utf-8').splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # a line cut short by a power cut
            if not isinstance(entry, dict) or entry.get('event') != 'look':
                continue
            if isinstance(entry.get('look'), int):
                numbers.append(entry['look'])

    return max(numbers)


def _write_whole(path: Path, text: str) -> None:
    """The file replaced at once: on disk before it takes the old one's place."""
    temporary = path.with_name(f'{path.name}.tmp')
    with open(temporary, 'w', encoding='utf-8', newline='\n') as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def _clock() -> str:
    """The time for a person reading the log: the Jetson's clock, which may be behind after a power cut."""
    return time.strftime('%Y-%m-%d %H:%M:%S')
