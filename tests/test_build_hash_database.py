import json

import numpy
import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import build_hash_database
from mtg_cube_draft.runtime import card_image, hash_database, perceptual_hash


@pytest.fixture
def shipped_parameters():
    return config.import_args(toml_path=paths.config_folder() / 'build_hash_database.toml')


@pytest.fixture
def catalogue(written_card_picture, tmp_path):
    """Four images of three cards, written to disk with a catalogue describing them."""
    image_folder = tmp_path / 'card_images'
    entries = [
        ('Black Lotus', 'oracle-lotus', 'lotus-a.jpg', 1),
        ('Black Lotus', 'oracle-lotus', 'lotus-b.jpg', 2),
        ('Sol Ring', 'oracle-ring', 'ring.jpg', 3),
        ('Ancestral Recall', 'oracle-recall', 'recall.jpg', 4),
    ]
    images = []
    for name, oracle_id, file_name, seed in entries:
        written_card_picture(seed=seed, file_name=file_name, folder=image_folder)
        images.append(
            {
                'name': name,
                'oracle_id': oracle_id,
                'scryfall_id': file_name.split('.')[0],
                'face': 'front',
                'file_name': file_name,
            }
        )

    path = tmp_path / 'card_images.json'
    path.write_text(
        json.dumps({'image_folder': str(image_folder), 'image_count': len(images), 'images': images}),
        encoding='utf-8',
    )

    return path


@pytest.fixture
def parameters(shipped_parameters, catalogue, tmp_path):
    return {
        **shipped_parameters,
        'verbose': 0,
        'catalogue_input': str(catalogue),
        'database_output': str(tmp_path / 'hash_database.npz'),
    }


def test_every_catalogued_image_becomes_a_row(parameters):
    written = build_hash_database.build(parameters)

    database = hash_database.HashDatabase.load(written['database'])
    assert len(database) == 4
    assert list(database.names).count('Black Lotus') == 2


def test_the_database_records_the_normalization_it_was_built_with(parameters):
    """The robot checks these before matching, so they have to come from the config, not a default."""
    written = build_hash_database.build({**parameters, 'hash_size': 8, 'inset_fraction': 0.06})

    database = hash_database.HashDatabase.load(written['database'])
    assert database.normalization_matches(hash_size=8, inset_fraction=0.06)
    assert database.hashes.shape == (4, 8)


def test_rebuilding_gives_the_same_hashes(parameters, tmp_path):
    first = hash_database.HashDatabase.load(build_hash_database.build(parameters)['database']).hashes
    second_path = str(tmp_path / 'again.npz')
    second = hash_database.HashDatabase.load(
        build_hash_database.build({**parameters, 'database_output': second_path})['database']
    ).hashes

    assert numpy.array_equal(first, second)


def test_two_arts_of_one_card_land_closer_to_each_other_than_to_another_card(parameters):
    """Not a property of the builder, but the property the whole database exists to have."""
    written = build_hash_database.build(parameters)
    database = hash_database.HashDatabase.load(written['database'])

    closest_different = build_hash_database.separation(database)

    # Every row is nearer some row of its own card than the nearest row of any other card.
    assert (closest_different >= 60).all()


def test_the_separation_measurement_ignores_other_arts_of_the_same_card():
    """
    Otherwise it would report the distance to a card's own reprint as if it were a rival, and
    every multi-art card would look like a near collision.
    """
    lotus = {'name': 'Black Lotus', 'oracle_id': 'oracle-lotus'}
    database = hash_database.from_rows(
        rows=[
            (numpy.zeros(32, dtype=numpy.uint8), lotus),
            # One bit from the row above, and the same card: the nearest row overall, and the
            # one that must be ignored.
            (numpy.array([1] + [0] * 31, dtype=numpy.uint8), lotus),
            (numpy.full(32, 0xFF, dtype=numpy.uint8), {'name': 'Sol Ring', 'oracle_id': 'oracle-ring'}),
        ],
        hash_size=16,
        inset_fraction=0.04,
    )

    closest = build_hash_database.separation(database)

    assert list(closest) == [256, 255, 255]


def test_the_image_count_can_be_capped_for_a_trial_run(parameters):
    written = build_hash_database.build({**parameters, 'maximum_images': 2})

    assert len(hash_database.HashDatabase.load(written['database'])) == 2


# --- failures -----------------------------------------------------------------------------


def test_an_unreadable_image_stops_the_run_but_the_database_is_still_written(parameters, tmp_path):
    catalogue_path = tmp_path / 'card_images.json'
    payload = json.loads(catalogue_path.read_text(encoding='utf-8'))
    payload['images'].append({'name': 'Missing Card', 'oracle_id': 'x', 'file_name': 'absent.jpg'})
    catalogue_path.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(RuntimeError, match='could not be hashed'):
        build_hash_database.build(parameters)

    # Written before raising, so the four cards that did work are not thrown away.
    assert len(hash_database.HashDatabase.load(tmp_path / 'hash_database.npz')) == 4


def test_a_known_incomplete_build_can_be_accepted_on_purpose(parameters, tmp_path):
    catalogue_path = tmp_path / 'card_images.json'
    payload = json.loads(catalogue_path.read_text(encoding='utf-8'))
    payload['images'].append({'name': 'Missing Card', 'oracle_id': 'x', 'file_name': 'absent.jpg'})
    catalogue_path.write_text(json.dumps(payload), encoding='utf-8')

    written = build_hash_database.build({**parameters, 'allow_missing_images': True})

    assert written['database'].is_file()


def test_a_catalogue_where_nothing_can_be_hashed_is_rejected(parameters, tmp_path):
    catalogue_path = tmp_path / 'empty.json'
    catalogue_path.write_text(json.dumps({'images': []}), encoding='utf-8')

    with pytest.raises(ValueError, match='No image could be hashed'):
        build_hash_database.build({**parameters, 'catalogue_input': str(catalogue_path)})


def test_a_missing_catalogue_says_which_script_builds_it(parameters, tmp_path):
    with pytest.raises(FileNotFoundError, match='fetch_card_images'):
        build_hash_database.build({**parameters, 'catalogue_input': str(tmp_path / 'absent.json')})


# --- wiring -------------------------------------------------------------------------------


def test_relative_output_paths_are_anchored_to_the_project_root(parameters, relocate_project_root):
    """A script launched from its own folder must not scatter output next to itself."""
    root = relocate_project_root()

    written = build_hash_database.build({**parameters, 'database_output': 'data/cube/hash_database.npz'})

    assert written['database'] == root / 'data' / 'cube' / 'hash_database.npz'
    assert written['database'].is_file()


def test_the_catalogue_decides_where_the_images_are(parameters, tmp_path):
    """It records the folder the fetch really wrote to; the config value is only a fallback."""
    written = build_hash_database.build({**parameters, 'image_folder': 'data/does_not_exist'})

    assert len(hash_database.HashDatabase.load(written['database'])) == 4


def test_the_shipped_config_supplies_every_parameter_the_script_reads(
    shipped_parameters,
    catalogue,
    tmp_path,
):
    """The IDE Run button passes no arguments, so a missing key is a crash at launch."""
    written = build_hash_database.build(
        {
            **shipped_parameters,
            'verbose': 0,
            'catalogue_input': str(catalogue),
            'database_output': str(tmp_path / 'hash_database.npz'),
        }
    )

    assert written['database'].is_file()


def test_the_shipped_config_normalizes_the_way_the_runtime_defaults_do(shipped_parameters):
    """
    A drift between these would not fail anything here, it would fail on the robot, by
    rejecting every card for no visible reason.
    """
    assert shipped_parameters['hash_size'] == perceptual_hash.DEFAULT_HASH_SIZE
    assert shipped_parameters['inset_fraction'] == pytest.approx(card_image.DEFAULT_INSET_FRACTION)


def test_the_real_card_images_build_a_separable_database(shipped_parameters, tmp_path):
    """
    Builds from a slice of the genuine 2083-image catalogue rather than a fixture.

    ``data/`` is gitignored, so this is skipped until the fetch has run.
    """
    catalogue_path = paths.from_root(shipped_parameters['catalogue_input'])
    if not catalogue_path.is_file():
        pytest.skip(f'No image catalogue at "{catalogue_path}". Run fetch_card_images.py first.')

    written = build_hash_database.build(
        {
            **shipped_parameters,
            'verbose': 0,
            'maximum_images': 120,
            'database_output': str(tmp_path / 'hash_database.npz'),
        }
    )

    database = hash_database.HashDatabase.load(written['database'])
    assert len(database) == 120
    assert hash_database.duplicate_hash_conflicts(database) == []
    # Real cards, so this is the actual separation the recognition margin will have to live in.
    assert build_hash_database.separation(database).min() > 30
