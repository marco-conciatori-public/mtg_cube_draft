import csv

import cv2
import numpy
import pytest

from mtg_cube_draft.offline import score_photos
from mtg_cube_draft.offline.photo_session import Label, SessionPhoto
from mtg_cube_draft.runtime.card_matcher import CardMatch
from mtg_cube_draft.runtime.card_recogniser import Recognition
from mtg_cube_draft.runtime.mat_locator import MatLocation


def match(name, distance=20, margin=60, oracle_id=None):
    return CardMatch(
        row=0,
        name=name,
        oracle_id=oracle_id or f'oracle-{name.split()[-1]}',
        distance=distance,
        runner_up_name='Card 0',
        runner_up_distance=distance + margin,
        centre_mm=(100.0, 100.0),
        angle_degrees=0.0,
        card_size_mm=(63.0, 88.0),
    )


def recognition(cards, rejected=()):
    location = MatLocation(
        homography=numpy.eye(3),
        markers_found=[0, 1, 2, 3],
        markers_missing=[],
        markers_duplicated=[],
        reprojection_error_mm=0.1,
    )

    return Recognition(location=location, cards=list(cards), rejected=list(rejected), seconds=0.5, searches=4)


@pytest.fixture
def photo():
    labels = (Label('Card 1'), Label('Card 2'), Label('Card 3', note='under the lamp'), Label('Card 4'))

    return SessionPhoto(file_name='photo_001.png', path=None, layout=1, labels=labels)


@pytest.fixture
def oracle_ids(photo):
    return {label.name: f'oracle-{label.name.split()[-1]}' for label in photo.labels}


def test_each_label_and_each_result_gets_its_verdict(photo, oracle_ids):
    result = recognition(
        cards=[match('Card 1'), match('Card 9', distance=60, margin=20)],
        rejected=[
            match('Card 3', distance=68, margin=16),
            match('Card 1', distance=70, margin=4),
            match('Card 7', distance=80, margin=5),
        ],
    )

    score = score_photos.judge(photo=photo, recognition=result, oracle_ids=oracle_ids, apart=False)

    assert [(item.label.name, item.outcome) for item in score.outcomes] == [
        ('Card 1', score_photos.RECOGNISED),
        ('Card 2', score_photos.MISSED),
        ('Card 3', score_photos.REJECTED),
        ('Card 4', score_photos.MISSED),
    ]
    assert [detection.verdict for detection in score.detections] == [
        score_photos.CORRECT,
        score_photos.WRONG,
        score_photos.REJECTED_RIGHT,
        score_photos.REJECTED_FOUND,
        score_photos.REJECTED_WRONG,
    ]
    assert [detection.match.name for detection in score.wrong] == ['Card 9']


def test_a_card_not_scored_counts_neither_way(oracle_ids):
    """Recognised anyway it is not wrong, and missed it is not a miss."""
    labels = (
        Label('Card 1'),
        Label('Card 2', note='not scored: under Card 1', scored=False),
        Label('Card 3'),
    )
    photo = SessionPhoto(file_name='photo_001.png', path=None, layout=1, labels=labels)
    result = recognition(cards=[match('Card 1'), match('Card 2')])

    score = score_photos.judge(photo=photo, recognition=result, oracle_ids=oracle_ids, apart=False)

    assert [(item.label.name, item.outcome) for item in score.outcomes] == [
        ('Card 1', score_photos.RECOGNISED),
        ('Card 3', score_photos.MISSED),
    ]
    assert score.wrong == []
    assert score.unscored == [labels[1]]
    totals = score_photos.totals([score])
    assert (totals.labelled, totals.recognised, totals.not_scored) == (2, 1, 1)
    assert score_photos.sweep(scores=[score], distances=[64], margins=[18])[(64, 18)] == (1, 0)


def test_the_totals_count_cards_not_results(photo, oracle_ids):
    perfect = recognition(cards=[match(f'Card {index}') for index in range(1, 5)])
    partial = recognition(cards=[match('Card 1'), match('Card 9')])
    scores = [
        score_photos.judge(photo=photo, recognition=perfect, oracle_ids=oracle_ids, apart=False),
        score_photos.judge(photo=photo, recognition=partial, oracle_ids=oracle_ids, apart=False),
    ]

    totals = score_photos.totals(scores)

    assert (totals.labelled, totals.recognised, totals.missed, totals.wrong) == (8, 5, 3, 1)
    assert totals.accuracy == pytest.approx(5 / 8)


def test_the_sweep_rejudges_every_recorded_result(photo, oracle_ids):
    result = recognition(
        cards=[match('Card 1', distance=20, margin=60)],
        rejected=[match('Card 3', distance=68, margin=16), match('Card 7', distance=74, margin=20)],
    )
    score = score_photos.judge(photo=photo, recognition=result, oracle_ids=oracle_ids, apart=False)

    results = score_photos.sweep(scores=[score], distances=[64, 72, 80], margins=[12, 18])

    assert results[(64, 18)] == (1, 0)
    # Loosened past the right guess under the lamp, and then past the wrong one too.
    assert results[(72, 12)] == (2, 0)
    assert results[(80, 18)] == (1, 1)
    assert results[(80, 12)] == (2, 1)


def test_a_label_the_database_does_not_hold_is_refused_with_a_suggestion(card_database):
    photo = SessionPhoto(
        file_name='photo_001.png', path=None, layout=1, labels=(Label('Card 1'), Label('Crad 2'))
    )

    with pytest.raises(ValueError, match=r"Crad 2.*did you mean \['Card 2'"):
        score_photos.label_oracle_ids(photos=[photo], database=card_database(seeds=range(4)))


def test_photos_are_picked_by_name_with_or_without_extension(photo):
    other = SessionPhoto(file_name='photo_002.png', path=None, layout=1, labels=photo.labels)

    assert score_photos.select_photos([photo, other], names=['photo_002']) == [other]
    assert score_photos.select_photos([photo, other], names=[]) == [photo, other]
    with pytest.raises(ValueError, match='photo_404'):
        score_photos.select_photos([photo, other], names=['photo_404.png'])


@pytest.fixture
def session(tmp_path, mat_scene, bordered_card_picture, card_database, write_session, photo_entry):
    """
    Two photos of one layout: one with two of its three cards and a stranger, one without the mat.

    The second is kept apart, as photo_002 is in the real session.
    """
    mat_scene.place(bordered_card_picture(seed=1), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    mat_scene.place(bordered_card_picture(seed=2), centre_mm=(210.0, 150.0), angle_degrees=180.0)
    mat_scene.place(bordered_card_picture(seed=99), centre_mm=(280.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()
    folder = write_session(
        tmp_path / 'session',
        photos=[
            photo_entry('photo_001.png', 1, 'layout_01.cards.txt'),
            photo_entry('photo_002.png', 1, 'layout_01.cards.txt'),
        ],
        labels_by_file={'layout_01.cards.txt': 'Card 1\nCard 2\nCard 3  # face down\n'},
    )
    cv2.imwrite(str(folder / 'photo_001.png'), photo)
    cv2.imwrite(str(folder / 'photo_002.png'), numpy.full((400, 600, 3), 128, numpy.uint8))
    database_path = tmp_path / 'hash_database.npz'
    card_database(seeds=range(6)).save(database_path)

    return folder, database_path


def test_a_session_is_scored_and_every_output_written(session, tmp_path, capsys):
    folder, database_path = session
    output = tmp_path / 'scoring'

    scores = score_photos.main(
        session_folder=str(folder),
        database_input=str(database_path),
        output_folder=str(output),
        photos_apart=['photo_002'],
        verbose=1,
    )

    first, second = scores
    assert [(item.label.name, item.outcome) for item in first.outcomes] == [
        ('Card 1', score_photos.RECOGNISED),
        ('Card 2', score_photos.RECOGNISED),
        ('Card 3', score_photos.MISSED),
    ]
    assert first.wrong == []
    assert [detection.verdict for detection in first.detections if not detection.accepted] == [
        score_photos.REJECTED_WRONG
    ]
    assert second.apart and not second.recognition.location.found

    summary = (output / 'summary.txt').read_text(encoding='utf-8')
    assert summary in capsys.readouterr().out
    assert 'missed     Card 3  # face down' in summary
    assert 'Gate photos: 2 of 3 cards recognised (66.7%), 0 wrong' in summary
    assert 'NOT PASSED' in summary
    assert 'Kept apart (photo_002): 0 of 3' in summary

    with open(output / 'labels.csv', encoding='utf-8', newline='') as table:
        rows = list(csv.DictReader(table))
    assert [(row['photo'], row['card'], row['outcome']) for row in rows][:3] == [
        ('photo_001.png', 'Card 1', 'recognised'),
        ('photo_001.png', 'Card 2', 'recognised'),
        ('photo_001.png', 'Card 3', 'missed'),
    ]
    with open(output / 'detections.csv', encoding='utf-8', newline='') as table:
        verdicts = sorted(row['verdict'] for row in csv.DictReader(table))
    assert verdicts == ['correct', 'correct', 'rejected, wrong guess']

    for stem in ('photo_001', 'photo_002'):
        annotated = cv2.imread(str(output / f'{stem}.jpg'))
        assert annotated is not None


def test_the_gate_passes_when_every_card_is_recognised(session, tmp_path):
    folder, database_path = session
    (folder / 'layout_01.cards.txt').write_text('Card 1\nCard 2\n', encoding='utf-8')

    score_photos.main(
        session_folder=str(folder),
        database_input=str(database_path),
        output_folder=str(tmp_path / 'scoring'),
        photos_apart=['photo_002'],
        write_images=False,
        verbose=0,
    )

    summary = (tmp_path / 'scoring' / 'summary.txt').read_text(encoding='utf-8')
    assert 'PASSED' in summary and 'NOT PASSED' not in summary
    assert not (tmp_path / 'scoring' / 'photo_001.jpg').exists()


def test_photos_can_be_scored_at_a_lower_resolution(session, tmp_path):
    folder, database_path = session

    scores = score_photos.main(
        session_folder=str(folder),
        database_input=str(database_path),
        output_folder=str(tmp_path / 'scoring'),
        photo_names=['photo_001'],
        image_scale=0.8,
        write_images=False,
        verbose=0,
    )

    assert scores[0].count(score_photos.RECOGNISED) == 2


def test_a_scale_that_would_enlarge_is_refused(session, tmp_path):
    folder, database_path = session

    with pytest.raises(ValueError, match='image_scale'):
        score_photos.main(
            session_folder=str(folder),
            database_input=str(database_path),
            output_folder=str(tmp_path / 'scoring'),
            image_scale=1.5,
            verbose=0,
        )
