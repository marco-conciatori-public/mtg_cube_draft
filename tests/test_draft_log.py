"""Each draft kept on disk: resumed when the robot enters the drafting again, gone over on the PC."""

import json
import time

import cv2
import numpy
import pytest

from mtg_cube_draft import paths
from mtg_cube_draft.runtime.card_matcher import CardMatch
from mtg_cube_draft.runtime.draft_log import (
    ENDED_NEW_DRAFT,
    LOG_FILE,
    STATE_FILE,
    DraftArchive,
    DraftLog,
    card_entry,
)
from mtg_cube_draft.runtime.draft_state import DraftState

NOW = time.mktime((2026, 12, 20, 21, 0, 0, 0, 0, -1))
HOUR = 3600.0


def started_draft(picks: int = 2) -> DraftState:
    """A draft some picks in, a pack of its own at each."""
    draft = DraftState(pack_size=15, players=8)
    for pick in range(picks):
        cards = [f'p{pick}c{card}' for card in range(15 - pick)]
        draft.see(cards)
        draft.choose(cards[0])
    return draft


def kept(archive: DraftArchive, draft: DraftState, saved: float = NOW, **kwargs) -> DraftLog:
    """A draft kept as the robot keeps it, last saved at saved."""
    log = archive.start(now=saved)
    log.save(draft, **kwargs)
    state = json.loads((log.folder / STATE_FILE).read_text(encoding='utf-8'))
    state['saved'] = saved
    (log.folder / STATE_FILE).write_text(json.dumps(state), encoding='utf-8')
    return log


@pytest.fixture
def archive(tmp_path) -> DraftArchive:
    return DraftArchive(folder=tmp_path / 'drafts', resume_hours=3.0, keep_drafts=3)


# ---------------------------------------------------------------------------------------------- resumed


def test_the_last_draft_kept_is_resumed_as_it_was(archive):
    draft = started_draft()
    log = kept(archive, draft, names={'p0c0': 'Sol Ring'})

    resumed, reason = archive.resume(now=NOW + HOUR)

    assert vars(resumed.draft) == vars(draft)
    assert resumed.names == {'p0c0': 'Sol Ring'}
    assert resumed.log.folder == log.folder
    assert reason == f'draft {log.name} resumed, last changed 60 minutes ago'


@pytest.mark.parametrize(
    'case, expected',
    [
        ('old', 'last changed 3.5 hours ago'),
        ('ended', 'ended (new draft)'),
        ('over', 'is over'),
        ('not started', 'has no look placed'),
    ],
)
def test_a_draft_is_not_resumed_when_old_ended_over_or_not_started(archive, case, expected):
    """Marco, 2026-12-20: only one with picks left, and recent: a test on another day starts afresh."""
    if case == 'over':
        draft = started_draft()
        draft.pack_number, draft._sightings[-1].count = 3, 1  # the last round's last card
    else:
        draft = started_draft() if case != 'not started' else DraftState(pack_size=15, players=8)
    kept(archive, draft, ended=ENDED_NEW_DRAFT if case == 'ended' else None)

    resumed, reason = archive.resume(now=NOW + (3.5 if case == 'old' else 1.0) * HOUR)

    assert resumed is None and reason.endswith(expected)


def test_a_last_change_later_than_now_is_resumed_since_the_clock_is_behind(archive):
    """After a power cut the Jetson's clock may be behind until it reaches the network: the time to resume."""
    kept(archive, started_draft())
    resumed, _ = archive.resume(now=NOW - 5 * HOUR)
    assert resumed is not None


def test_a_draft_ended_by_new_draft_is_kept_and_never_resumed(archive):
    log = kept(archive, started_draft())
    log.end(started_draft(), names={'p0c0': 'Sol Ring'})
    resumed, reason = archive.resume(now=time.time())
    assert resumed is None and reason.endswith('ended (new draft)')
    assert json.loads((log.folder / LOG_FILE).read_text(encoding='utf-8'))['event'] == 'ended'


def test_only_the_last_draft_is_resumed(archive):
    """An older draft left unfinished had a newer one started after it."""
    kept(archive, started_draft())
    kept(archive, started_draft(), ended=ENDED_NEW_DRAFT)
    assert archive.resume(now=NOW)[0] is None


@pytest.mark.parametrize('content', ['{"format": 1, "sav', '[]', '{"format": 9}', '{"format": 1}'])
def test_a_state_that_cannot_be_read_starts_afresh_and_says_why(archive, content):
    log = archive.start(now=NOW)
    (log.folder / STATE_FILE).write_text(content, encoding='utf-8')
    resumed, reason = archive.resume(now=NOW)
    assert resumed is None and reason.startswith(f'draft {log.name} could not be read (')


def test_nothing_kept_is_nothing_to_resume(archive):
    assert archive.resume(now=NOW) == (None, 'no draft kept yet')
    log = archive.start(now=NOW)
    assert archive.resume(now=NOW) == (None, f'draft {log.name} has no state kept')


def test_a_draft_kept_in_another_draft_format_is_not_resumed(archive):
    log = kept(archive, started_draft())
    state = json.loads((log.folder / STATE_FILE).read_text(encoding='utf-8'))
    state['draft']['format'] = 0
    (log.folder / STATE_FILE).write_text(json.dumps(state), encoding='utf-8')
    resumed, reason = archive.resume(now=NOW)
    assert resumed is None and 'format 0' in reason


# ---------------------------------------------------------------------------------------------- the folders


def test_drafts_are_numbered_and_the_oldest_go_beyond_the_ones_kept(archive):
    logs = [archive.start(now=NOW + index) for index in range(5)]
    assert [log.name for log in logs] == [
        f'000{number}_2026-12-20_21-00-0{number - 1}' for number in range(1, 6)
    ]
    assert [path.name for path in archive.drafts()] == [log.name for log in logs[2:]]


def test_a_new_draft_is_numbered_after_the_last_whatever_the_clock_says(archive):
    archive.start(now=NOW)
    assert archive.start(now=NOW - 10 * HOUR).name.startswith('0002_')


def test_keeping_0_drafts_keeps_them_all(tmp_path):
    archive = DraftArchive(folder=tmp_path, keep_drafts=0)
    for index in range(4):
        archive.start(now=NOW + index)
    assert len(archive.drafts()) == 4


def test_only_draft_folders_are_counted_or_deleted(archive):
    archive.folder.mkdir(parents=True)
    (archive.folder / 'notes').mkdir()
    (archive.folder / '0099.txt').write_text('mine', encoding='utf-8')
    for index in range(5):
        archive.start(now=NOW + index)
    assert (archive.folder / 'notes').is_dir() and (archive.folder / '0099.txt').is_file()
    assert len(archive.drafts()) == 3


def test_the_state_is_replaced_whole(archive):
    log = archive.start(now=NOW)
    log.save(started_draft(picks=1))
    log.save(started_draft(picks=2))
    assert [path.name for path in log.folder.iterdir()] == [STATE_FILE]
    assert len(json.loads((log.folder / STATE_FILE).read_text(encoding='utf-8'))['draft']['pool']) == 1


def test_the_config_puts_the_drafts_in_data():
    archive = DraftArchive.from_config()
    assert archive.folder == paths.data_folder('drafts')
    assert archive.resume_hours == 3.0 and archive.keep_drafts == 20 and archive.capture_quality == 95


# ---------------------------------------------------------------------------------------------- the log


def test_a_look_keeps_its_photograph_and_a_line_with_what_it_read(archive):
    log = archive.start(now=NOW)
    image = numpy.full((60, 80, 3), 128, dtype=numpy.uint8)

    number = log.record_look(image, pick='Sol Ring', cards=[{'name': 'Sol Ring'}])

    assert number == 1
    assert cv2.imread(str(log.folder / 'look_0001.jpg')).shape == (60, 80, 3)
    line = json.loads((log.folder / LOG_FILE).read_text(encoding='utf-8'))
    assert line['event'] == 'look' and line['look'] == 1 and line['capture'] == 'look_0001.jpg'
    assert line['pick'] == 'Sol Ring' and line['cards'] == [{'name': 'Sol Ring'}]


def test_a_resumed_draft_numbers_its_looks_on_from_the_last(archive):
    """From the photographs or the lines, whichever is ahead: a crash between the two leaves one behind."""
    log = archive.start(now=NOW)
    log.record_look(None)
    log.record_look(None)
    cv2.imwrite(str(log.folder / 'look_0003.jpg'), numpy.zeros((4, 4, 3), dtype=numpy.uint8))
    with open(log.folder / LOG_FILE, 'a', encoding='utf-8') as file:
        file.write('{"event": "look", "lo')  # cut short
    assert DraftLog(log.folder).record_look(None) == 4


def test_names_with_accents_stay_readable_in_the_log(archive):
    log = archive.start(now=NOW)
    log.record('look', pick='Troll of Khazad-dûm')
    assert 'Khazad-dûm' in (log.folder / LOG_FILE).read_text(encoding='utf-8')


def test_a_card_entry_has_what_the_match_is_judged_by():
    card = CardMatch(
        row=3,
        name='Sol Ring',
        oracle_id='oracle-sol-ring',
        distance=61,
        runner_up_name='Mox Jet',
        runner_up_distance=95,
        centre_mm=(101.234, 57.0),
        angle_degrees=-0.04,
        card_size_mm=(63.0, 88.0),
    )
    assert card_entry(card) == {
        'name': 'Sol Ring',
        'oracle_id': 'oracle-sol-ring',
        'distance': 61,
        'margin': 34,
        'runner_up': 'Mox Jet',
        'runner_up_distance': 95,
        'centre_mm': [101.2, 57.0],
        'angle_degrees': 0.0,
    }
