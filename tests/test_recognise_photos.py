import cv2
import numpy
import pytest

from mtg_cube_draft.offline import recognise_photos


@pytest.fixture
def photo_folder(tmp_path, mat_scene, bordered_card_picture):
    mat_scene.place(bordered_card_picture(seed=1), centre_mm=(140.0, 150.0), angle_degrees=0.0)
    photo, _ = mat_scene.photograph()
    folder = tmp_path / 'photos'
    folder.mkdir()
    cv2.imwrite(str(folder / 'photo_001.png'), photo)
    cv2.imwrite(str(folder / 'photo_002.jpg'), photo)
    (folder / 'notes.txt').write_text('not a photo', encoding='utf-8')

    return folder


@pytest.fixture
def database_path(tmp_path, card_database):
    path = tmp_path / 'hash_database.npz'
    card_database(seeds=range(4)).save(path)

    return path


def test_every_photo_in_the_folder_is_recognised(photo_folder, database_path, capsys):
    results = recognise_photos.main(
        photo_folder=str(photo_folder), database_input=str(database_path), verbose=2
    )

    assert sorted(results) == ['photo_001.png', 'photo_002.jpg']
    assert all(recognition.names == ['Card 1'] for recognition in results.values())
    printed = capsys.readouterr().out
    assert 'Card 1' in printed
    assert '2 photos: 2 cards recognised, 0 rejected' in printed


def test_photos_can_be_named_without_their_extension(photo_folder):
    paths = recognise_photos.photo_paths(folder=photo_folder, names=['photo_002'])

    assert [path.name for path in paths] == ['photo_002.jpg']


def test_a_missing_photo_is_named_in_the_error(photo_folder):
    with pytest.raises(FileNotFoundError, match='photo_404'):
        recognise_photos.photo_paths(folder=photo_folder, names=['photo_404'])


def test_a_photo_without_the_mat_says_why(tmp_path, database_path, capsys):
    folder = tmp_path / 'blank'
    folder.mkdir()
    cv2.imwrite(str(folder / 'blank.png'), numpy.full((300, 400, 3), 128, numpy.uint8))

    recognise_photos.main(photo_folder=str(folder), database_input=str(database_path), verbose=1)

    assert 'mat not found, 0 of the mat markers were found' in capsys.readouterr().out
