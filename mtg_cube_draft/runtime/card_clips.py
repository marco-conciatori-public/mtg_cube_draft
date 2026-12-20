"""
The pick said out loud (PLAN 2.4, DESIGN.md section 7): the clip recorded ahead for a card.

``offline/record_card_clips.py`` records the clips on the PC, one mono 16 bit WAV per card named by
its oracle id, a few dozen a day on the free tier's quota, and they are copied to the robot as they
come. A card is said when its clip is on disk and not otherwise: a pick with no clip yet is shown
on the panel and not said, so the voice comes in bit by bit instead of all at once when the last
of 540 is done. Only the file is read, not the recorder's manifest: the recorder writes a clip
only once it has passed its checks, and a stale one (recorded with an older sentence or voice) is
still the right name said aloud until its new one replaces it.

Besides the cards, a few fixed **notices**, recorded by the same script into a folder of their
own and named by what they are for: :data:`CANNOT_READ`, said when a look cannot pick because a
card could not be read (PLAN 2.6), so whoever is at the table looks at the panel for the red
outline; :data:`CHECK_PACK`, when something about the pack does not add up (PLAN 3.3, the draft
state's doubts); :data:`ALREADY_PICKED`, for the pack the robot already took its card from.

The robot's speaker plays exactly the frames it is sent (the RDK X3 writes them straight to ALSA),
so a clip at another rate or format than the speaker's would come out as noise or at the wrong
pitch, with no error anywhere. Such a clip is refused here instead, where it can be named.

Board-agnostic and free of state: the clips are looked up on disk at every pick, so ones copied in
during a draft are said from the next pick on. Standard library only, as everything in ``runtime/``.
"""

import wave
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths

_PARAMETERS_FILE = 'card_clips.toml'

# What the speaker takes, besides its rate, which the robot passes in: mono, 16 bit.
_CHANNELS = 1
_SAMPLE_WIDTH = 2

# The notices, each said instead of a pick. A name is its file's, and the key of its sentence in
# record_card_clips.toml's [notices].
# A card could not be read.
CANNOT_READ = 'cannot_read'
# The look is in doubt (draft_state.Doubt): the panel says why, and the same look again goes on.
CHECK_PACK = 'check_pack'
# The robot's pick is gone from the pack on the mat: it was taken out, and the pack is to pass on.
ALREADY_PICKED = 'already_picked'


class ClipUnusable(ValueError):
    """A clip on disk that would not play right on the robot's speaker."""


class CardClips:
    """The recorded clips, by oracle id, and the notices, by name, as the speaker takes them."""

    CANNOT_READ = CANNOT_READ
    CHECK_PACK = CHECK_PACK
    ALREADY_PICKED = ALREADY_PICKED

    def __init__(self, clip_folder: str | Path, sample_rate: int, notice_folder: str | Path | None = None):
        """
        :param clip_folder: the folder of ``<oracle id>.wav`` files.
        :param sample_rate: the speaker's rate, in Hz: the robot's, not the config's, since it is the
            speaker that has to agree.
        :param notice_folder: the folder of ``<notice name>.wav`` files; None for no notices.
        """
        self.clip_folder = Path(clip_folder)
        self.sample_rate = sample_rate
        self.notice_folder = Path(notice_folder) if notice_folder is not None else None

    @classmethod
    def from_config(cls, sample_rate: int, path: str | Path | None = None) -> 'CardClips':
        parameters = load_parameters(path)

        return cls(
            clip_folder=_resolve(parameters['clip_folder']),
            sample_rate=sample_rate,
            notice_folder=_resolve(parameters['notice_folder']),
        )

    def __len__(self) -> int:
        """The clips on disk now."""
        if not self.clip_folder.is_dir():
            return 0

        return sum(1 for _ in self.clip_folder.glob('*.wav'))

    def path(self, oracle_id: str) -> Path:
        return self.clip_folder / f'{_file_stem(oracle_id, what="an oracle id")}.wav'

    def pcm(self, oracle_id: str) -> bytes | None:
        """
        The card's clip as the speaker takes it: the WAV's frames, without its header. None when the
        card has no clip yet. Raises :class:`ClipUnusable` for a clip that would not play right.
        """
        return self._read(self.path(oracle_id))

    def notice_pcm(self, name: str) -> bytes | None:
        """The notice ``name`` (such as :data:`CANNOT_READ`) as the speaker takes it, as :meth:`pcm`."""
        if self.notice_folder is None:
            return None

        return self._read(self.notice_folder / f'{_file_stem(name, what="a notice name")}.wav')

    def _read(self, path: Path) -> bytes | None:
        if not path.is_file():
            return None

        try:
            with wave.open(str(path), 'rb') as clip:
                channels, width, rate = clip.getnchannels(), clip.getsampwidth(), clip.getframerate()
                frames = clip.readframes(clip.getnframes())
        except (wave.Error, EOFError) as error:
            raise ClipUnusable(f'{path.name} is not a readable WAV: {error}') from error

        if (channels, width, rate) != (_CHANNELS, _SAMPLE_WIDTH, self.sample_rate):
            raise ClipUnusable(
                f'{path.name} is {channels} channel(s), {8 * width} bit, {rate} Hz; '
                f'the speaker takes mono {8 * _SAMPLE_WIDTH} bit at {self.sample_rate} Hz'
            )
        if not frames:
            raise ClipUnusable(f'{path.name} has no sound in it')

        return frames


def _file_stem(name: str, what: str) -> str:
    # an oracle id is a UUID, a notice a word: anything with a folder in it would read a file elsewhere
    if not name or Path(name).name != name:
        raise ValueError(f'Not {what}: "{name}".')

    return name


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The clips' parameters, by default from ``configs/card_clips.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
