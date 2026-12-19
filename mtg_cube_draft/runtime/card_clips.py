"""
The pick said out loud (PLAN 2.4, DESIGN.md section 7): the clip recorded ahead for a card.

``offline/record_card_clips.py`` records the clips on the PC, one mono 16 bit WAV per card named by
its oracle id, a few dozen a day on the free tier's quota, and they are copied to the robot as they
come. A card is said when its clip is on disk and not otherwise: a pick with no clip yet is shown
on the panel and not said, so the voice comes in bit by bit instead of all at once when the last
of 540 is done. Only the file is read, not the recorder's manifest: the recorder writes a clip
only once it has passed its checks, and a stale one (recorded with an older sentence or voice) is
still the right name said aloud until its new one replaces it.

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


class ClipUnusable(ValueError):
    """A clip on disk that would not play right on the robot's speaker."""


class CardClips:
    """The recorded clips in one folder, by oracle id, as the speaker takes them."""

    def __init__(self, clip_folder: str | Path, sample_rate: int):
        """
        :param clip_folder: the folder of ``<oracle id>.wav`` files.
        :param sample_rate: the speaker's rate, in Hz: the robot's, not the config's, since it is the
            speaker that has to agree.
        """
        self.clip_folder = Path(clip_folder)
        self.sample_rate = sample_rate

    @classmethod
    def from_config(cls, sample_rate: int, path: str | Path | None = None) -> 'CardClips':
        parameters = load_parameters(path)

        return cls(clip_folder=_resolve(parameters['clip_folder']), sample_rate=sample_rate)

    def __len__(self) -> int:
        """The clips on disk now."""
        if not self.clip_folder.is_dir():
            return 0

        return sum(1 for _ in self.clip_folder.glob('*.wav'))

    def path(self, oracle_id: str) -> Path:
        # an oracle id is a UUID; anything with a folder in it would read a file outside the clips
        if not oracle_id or Path(oracle_id).name != oracle_id:
            raise ValueError(f'Not an oracle id: "{oracle_id}".')

        return self.clip_folder / f'{oracle_id}.wav'

    def pcm(self, oracle_id: str) -> bytes | None:
        """
        The card's clip as the speaker takes it: the WAV's frames, without its header. None when the
        card has no clip yet. Raises :class:`ClipUnusable` for a clip that would not play right.
        """
        path = self.path(oracle_id)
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


def load_parameters(path: str | Path | None = None) -> dict[str, Any]:
    """The clips' parameters, by default from ``configs/card_clips.toml``."""
    resolved = Path(path) if path is not None else paths.config_folder() / _PARAMETERS_FILE

    return config.read_toml(_resolve(resolved))


def _resolve(value: str | Path) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(str(path))
