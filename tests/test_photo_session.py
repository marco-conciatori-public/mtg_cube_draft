import pytest

from mtg_cube_draft.offline.photo_session import Label, load_session, read_labels


def test_a_label_is_a_name_with_an_optional_note(tmp_path):
    path = tmp_path / 'layout_01.cards.txt'
    path.write_text(
        '# Card names for layout 1.\n'
        '\n'
        'Brainstorm\n'
        'Preordain  # Italian M11 printing, "Predestinare"\n'
        '   Fire // Ice   \n',
        encoding='utf-8',
    )

    labels = read_labels(path)

    assert labels == [
        Label(name='Brainstorm'),
        Label(name='Preordain', note='Italian M11 printing, "Predestinare"'),
        Label(name='Fire // Ice'),
    ]
    assert labels[1].describe() == 'Preordain  # Italian M11 printing, "Predestinare"'


def test_a_note_starting_with_not_scored_takes_the_card_out_of_the_score(tmp_path):
    path = tmp_path / 'layout_02.cards.txt'
    path.write_text(
        'Mana Leak  # Not scored: its corner is under Burst Lightning\n'
        'Burst Lightning  # on top of Mana Leak, which is not scored\n',
        encoding='utf-8',
    )

    covered, on_top = read_labels(path)

    assert not covered.scored
    assert covered.note == 'Not scored: its corner is under Burst Lightning'
    # Only a note that starts with it counts, so prose that mentions it does not.
    assert on_top.scored


def test_a_card_listed_twice_is_refused(tmp_path):
    """A cube holds one copy of each card, so a second line is a slip, not a second card."""
    path = tmp_path / 'layout_01.cards.txt'
    path.write_text('Brainstorm\nPonder\nBrainstorm  # again\n', encoding='utf-8')

    with pytest.raises(ValueError, match=r'listed twice.*line 3'):
        read_labels(path)


def test_photos_come_in_order_with_the_labels_of_their_layout(tmp_path, write_session, photo_entry):
    folder = write_session(
        tmp_path / 'session',
        photos=[
            photo_entry('photo_001.png', 1, 'layout_01.cards.txt'),
            photo_entry('photo_002.png', 1, 'layout_01.cards.txt'),
            photo_entry('photo_003.png', 2, 'layout_02.cards.txt'),
        ],
        labels_by_file={'layout_01.cards.txt': 'Brainstorm\nPonder\n', 'layout_02.cards.txt': 'Sol Ring\n'},
    )

    photos = load_session(folder)

    assert [photo.file_name for photo in photos] == ['photo_001.png', 'photo_002.png', 'photo_003.png']
    assert [photo.stem for photo in photos] == ['photo_001', 'photo_002', 'photo_003']
    assert photos[0].labels == photos[1].labels == (Label('Brainstorm'), Label('Ponder'))
    assert photos[2].layout == 2
    assert photos[2].path == folder / 'photo_003.png'
    assert photos[2].details['headlight_on'] is False


def test_a_folder_without_a_session_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match=r'session\.json'):
        load_session(tmp_path)


def test_a_missing_label_file_is_named(tmp_path, write_session, photo_entry):
    folder = write_session(
        tmp_path / 'session',
        photos=[photo_entry('photo_001.png', 1, 'layout_01.cards.txt')],
        labels_by_file={},
    )

    with pytest.raises(FileNotFoundError, match=r'layout_01\.cards\.txt'):
        load_session(folder)
