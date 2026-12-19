"""The recorded card clips, as the robot's speaker takes them (runtime/card_clips.py)."""

import re
import wave

import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.runtime.card_clips import CardClips, ClipUnusable

RATE = 24000
SOL_RING = '6ad8011d-3471-4369-9d68-b264cc027487'


def write_clip(folder, oracle_id, frames=b'\x01\x00\x02\x00' * 100, rate=RATE, channels=1, width=2):
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(folder / f'{oracle_id}.wav'), 'wb') as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(width)
        clip.setframerate(rate)
        clip.writeframes(frames)
    return frames


def test_a_card_with_a_clip_gives_its_frames_without_the_header(tmp_path):
    frames = write_clip(tmp_path, SOL_RING)
    assert CardClips(tmp_path, sample_rate=RATE).pcm(SOL_RING) == frames


def test_a_card_with_no_clip_yet_gives_nothing(tmp_path):
    assert CardClips(tmp_path, sample_rate=RATE).pcm(SOL_RING) is None
    assert CardClips(tmp_path / 'not there', sample_rate=RATE).pcm(SOL_RING) is None


@pytest.mark.parametrize(
    'rate, channels, width, words',
    [(16000, 1, 2, '16000 Hz'), (RATE, 2, 2, '2 channel(s)'), (RATE, 1, 1, '8 bit')],
)
def test_a_clip_the_speaker_would_play_wrong_is_refused_by_name(tmp_path, rate, channels, width, words):
    """The speaker plays whatever frames it gets: at the wrong rate a clip is noise, and nothing says so."""
    write_clip(tmp_path, SOL_RING, frames=b'\x00' * 400, rate=rate, channels=channels, width=width)
    with pytest.raises(ClipUnusable, match=re.escape(words)) as refused:
        CardClips(tmp_path, sample_rate=RATE).pcm(SOL_RING)
    assert SOL_RING in str(refused.value)


def test_a_file_that_is_not_a_wav_or_is_silent_is_refused(tmp_path):
    (tmp_path / f'{SOL_RING}.wav').write_bytes(b'not a wav at all')
    with pytest.raises(ClipUnusable, match='not a readable WAV'):
        CardClips(tmp_path, sample_rate=RATE).pcm(SOL_RING)
    write_clip(tmp_path, SOL_RING, frames=b'')
    with pytest.raises(ClipUnusable, match='no sound'):
        CardClips(tmp_path, sample_rate=RATE).pcm(SOL_RING)


def test_an_oracle_id_cannot_reach_outside_the_clip_folder(tmp_path):
    clips = CardClips(tmp_path / 'cards', sample_rate=RATE)
    for bad in ('../secret', 'a/b', ''):
        with pytest.raises(ValueError, match='Not an oracle id'):
            clips.pcm(bad)


def test_a_notice_gives_its_frames_and_nothing_until_it_is_recorded(tmp_path):
    clips = CardClips(tmp_path / 'cards', sample_rate=RATE, notice_folder=tmp_path / 'notices')
    assert clips.notice_pcm(CardClips.CANNOT_READ) is None
    frames = write_clip(tmp_path / 'notices', CardClips.CANNOT_READ)
    assert clips.notice_pcm(CardClips.CANNOT_READ) == frames
    assert clips.pcm(CardClips.CANNOT_READ) is None  # a notice is not a card
    assert CardClips(tmp_path / 'cards', sample_rate=RATE).notice_pcm(CardClips.CANNOT_READ) is None
    with pytest.raises(ValueError, match='Not a notice name'):
        clips.notice_pcm('../cards/x')


def test_the_clips_are_counted_as_they_are_on_disk(tmp_path):
    clips = CardClips(tmp_path / 'cards', sample_rate=RATE)
    assert len(clips) == 0
    write_clip(tmp_path / 'cards', SOL_RING)
    write_clip(tmp_path / 'cards', 'another')
    assert len(clips) == 2  # looked up afresh: clips copied in during a draft count from the next pick


def test_the_shipped_config_reads_the_folder_the_recorder_writes():
    """Two configs name the folder, the recorder's and the robot's: they have to agree."""
    recorder = config.read_toml(paths.config_folder() / 'record_card_clips.toml')
    clips = CardClips.from_config(sample_rate=RATE)
    assert clips.clip_folder == paths.from_root(recorder['clip_folder'])
    assert clips.sample_rate == recorder['sample_rate'] == RATE
