import numpy
import pytest

from mtg_cube_draft.runtime import hash_database


def packed(byte_value):
    """A 32-byte packed hash filled with one value, so distances are easy to reason about."""
    return numpy.full(32, byte_value, dtype=numpy.uint8)


@pytest.fixture
def rows():
    lotus = {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus', 'face': 'front'}
    ring = {'name': 'Sol Ring', 'oracle_id': 'oracle-ring', 'face': 'front'}

    return [
        (packed(0x00), {**lotus, 'scryfall_id': 'a'}),
        (packed(0x0F), {**lotus, 'scryfall_id': 'b'}),
        (packed(0xFF), {**ring, 'scryfall_id': 'c'}),
    ]


@pytest.fixture
def database(rows):
    return hash_database.from_rows(rows=rows, hash_size=16, inset_fraction=0.04)


def test_a_database_holds_one_row_per_image(database):
    assert len(database) == 3
    assert database.hashes.shape == (3, 32)
    assert list(database.names) == ['Black Lotus', 'Black Lotus', 'Sol Ring']


def test_a_row_comes_back_as_the_card_it_came_from(database):
    assert database.row(2) == {
        'name': 'Sol Ring',
        'oracle_id': 'oracle-ring',
        'scryfall_id': 'c',
        'face': 'front',
    }


def test_an_empty_database_is_rejected():
    with pytest.raises(ValueError, match='at least one row'):
        hash_database.from_rows(rows=[], hash_size=16, inset_fraction=0.04)


def test_columns_of_different_lengths_are_rejected():
    with pytest.raises(ValueError, match='same number of rows'):
        hash_database.HashDatabase(
            hashes=numpy.zeros((2, 32), dtype=numpy.uint8),
            names=numpy.array(['one']),
            oracle_ids=numpy.array(['a', 'b']),
            scryfall_ids=numpy.array(['a', 'b']),
            faces=numpy.array(['front', 'front']),
            hash_size=16,
            inset_fraction=0.04,
        )


def test_a_card_with_no_face_recorded_still_makes_a_usable_row():
    database = hash_database.from_rows(
        rows=[(packed(0x00), {'name': 'Black Lotus'})],
        hash_size=16,
        inset_fraction=0.04,
    )

    assert database.row(0) == {'name': 'Black Lotus', 'oracle_id': '', 'scryfall_id': '', 'face': ''}


# --- the file format ----------------------------------------------------------------------


def test_a_database_survives_a_round_trip_to_disk(database, tmp_path):
    path = tmp_path / 'hash_database.npz'

    database.save(path)
    loaded = hash_database.HashDatabase.load(path)

    assert len(loaded) == len(database)
    assert numpy.array_equal(loaded.hashes, database.hashes)
    assert list(loaded.names) == list(database.names)
    assert loaded.row(1) == database.row(1)


def test_the_file_keeps_the_name_it_was_given(database, tmp_path):
    """numpy appends .npz to a path that lacks it, which would hide the file from the config."""
    path = tmp_path / 'hash_database.bin'

    database.save(path)

    assert path.is_file()
    assert not (tmp_path / 'hash_database.bin.npz').exists()


def test_the_normalization_parameters_travel_with_the_hashes(database, tmp_path):
    """
    Without these, a database and a robot cropping differently would produce hashes that never
    match and nothing anywhere to say why.
    """
    path = tmp_path / 'hash_database.npz'
    database.save(path)

    loaded = hash_database.HashDatabase.load(path)

    assert loaded.hash_size == 16
    assert loaded.inset_fraction == pytest.approx(0.04)


def test_a_caller_normalizing_differently_is_told_so(database):
    assert database.normalization_matches(hash_size=16, inset_fraction=0.04)
    assert not database.normalization_matches(hash_size=8, inset_fraction=0.04)
    assert not database.normalization_matches(hash_size=16, inset_fraction=0.06)


def test_a_database_missing_its_parameters_says_to_rebuild_it(tmp_path):
    path = tmp_path / 'hash_database.npz'
    with open(path, 'wb') as database_file:
        numpy.savez_compressed(database_file, hashes=numpy.zeros((1, 32), dtype=numpy.uint8))

    with pytest.raises(ValueError, match='build_hash_database'):
        hash_database.HashDatabase.load(path)


# --- collisions ---------------------------------------------------------------------------


def test_two_arts_of_one_card_sharing_a_hash_is_not_a_conflict():
    """Expected and harmless: either row answers with the same card."""
    database = hash_database.from_rows(
        rows=[
            (packed(0x00), {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus'}),
            (packed(0x00), {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus'}),
        ],
        hash_size=16,
        inset_fraction=0.04,
    )

    assert hash_database.duplicate_hash_conflicts(database) == []


def test_two_different_cards_sharing_a_hash_is_reported():
    """No threshold can separate these, so it has to surface before a draft rather than during."""
    database = hash_database.from_rows(
        rows=[
            (packed(0x00), {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus'}),
            (packed(0x00), {'name': 'Sol Ring', 'oracle_id': 'oracle-ring'}),
        ],
        hash_size=16,
        inset_fraction=0.04,
    )

    assert hash_database.duplicate_hash_conflicts(database) == [['Black Lotus', 'Sol Ring']]


def test_a_database_with_no_collisions_reports_none(database):
    assert hash_database.duplicate_hash_conflicts(database) == []
