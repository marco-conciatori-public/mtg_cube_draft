import json

import pytest

from mtg_cube_draft.offline import cube_list

# --- JSON --------------------------------------------------------------------------------


def test_the_json_export_yields_only_the_mainboard_by_default(cube_json_path):
    cards = cube_list.load(path=cube_json_path)

    assert [card.name for card in cards] == ['Giver of Runes', 'Life // Death']


def test_the_json_export_carries_the_oracle_id_that_spares_a_name_lookup(cube_json_path):
    cards = cube_list.load(path=cube_json_path)

    assert cards[0].oracle_id == 'a1b2c3d4-0000-0000-0000-000000000001'
    assert cards[0].scryfall_id == '6681b4a5-d848-4982-a4bf-e18e15b2c1b2'
    assert all(card.has_identifier for card in cards)


def test_scryfall_details_win_over_the_cube_entry_when_the_two_disagree(cube_json_path):
    """CubeCobra's own fields can lag; 'details' is its cached copy of the Scryfall record."""
    cards = cube_list.load(path=cube_json_path)

    assert cards[0].collector_number == '13'


def test_the_card_id_is_used_when_details_has_no_scryfall_id(tmp_path):
    payload = {'cards': {'mainboard': [{'cardID': 'card-id-only', 'name': 'Black Lotus', 'details': {}}]}}
    path = tmp_path / 'cube.json'
    path.write_text(json.dumps(payload), encoding='utf-8')

    cards = cube_list.load(path=path)

    assert cards[0].scryfall_id == 'card-id-only'
    assert cards[0].name == 'Black Lotus'


def test_the_maybeboard_and_the_basics_are_included_only_when_asked_for(cube_json_path):
    cards = cube_list.load(path=cube_json_path, include_maybeboard=True, include_basics=True)

    assert [card.name for card in cards] == ['Giver of Runes', 'Life // Death', 'Sol Ring', 'Island']


def test_a_flat_list_of_cards_is_read_as_the_mainboard(cube_json_export, tmp_path):
    """Pulling one board out of the payload by hand is a normal thing to be handed."""
    path = tmp_path / 'cube.json'
    path.write_text(json.dumps(cube_json_export['cards']['mainboard']), encoding='utf-8')

    cards = cube_list.load(path=path)

    assert [card.name for card in cards] == ['Giver of Runes', 'Life // Death']


def test_a_json_export_with_no_cards_is_rejected_rather_than_yielding_an_empty_cube(tmp_path):
    path = tmp_path / 'cube.json'
    path.write_text(json.dumps({'cards': {'mainboard': []}}), encoding='utf-8')

    with pytest.raises(ValueError, match='no cards'):
        cube_list.load(path=path)


# --- CSV ---------------------------------------------------------------------------------


def test_the_csv_export_yields_the_printing_even_though_it_has_no_ids(cube_csv_path):
    cards = cube_list.load(path=cube_csv_path)

    assert cards[0].name == 'Giver of Runes'
    assert cards[0].set_code == 'mh1'
    assert cards[0].collector_number == '13'
    assert cards[0].oracle_id is None
    assert cards[0].has_identifier


def test_the_csv_maybeboard_is_dropped_by_default(cube_csv_path):
    names = [card.name for card in cube_list.load(path=cube_csv_path)]

    assert names == ['Giver of Runes', 'Life // Death']
    assert len(cube_list.load(path=cube_csv_path, include_maybeboard=True)) == 3


def test_an_older_csv_without_a_board_column_still_has_its_maybeboard_dropped(tmp_path):
    """The December 2024 export had only the boolean column, so both spellings must work."""
    path = tmp_path / 'cube.csv'
    path.write_text(
        'name,Set,Collector Number,maybeboard\n'
        '"Giver of Runes","mh1","13",false\n'
        '"Sol Ring","lea","270",true\n',
        encoding='utf-8',
    )

    assert [card.name for card in cube_list.load(path=path)] == ['Giver of Runes']


def test_csv_columns_are_matched_by_name_so_new_columns_do_not_break_the_parser(tmp_path):
    """The export gained board, Custom, Voucher and Artist columns between 2024 and 2026."""
    path = tmp_path / 'cube.csv'
    path.write_text(
        'Voucher,Collector Number,name,Artist,Set\nfalse,"13","Giver of Runes","Chris Rahn","mh1"\n',
        encoding='utf-8',
    )

    cards = cube_list.load(path=path)

    assert cards[0].name == 'Giver of Runes'
    assert cards[0].set_code == 'mh1'


def test_a_csv_saved_by_excel_keeps_its_name_column_despite_the_byte_order_mark(tmp_path):
    path = tmp_path / 'cube.csv'
    path.write_text('name,Set\n"Giver of Runes","mh1"\n', encoding='utf-8-sig')

    assert [card.name for card in cube_list.load(path=path)] == ['Giver of Runes']


def test_a_csv_without_a_name_column_is_rejected_with_the_columns_it_did_find(tmp_path):
    path = tmp_path / 'cube.csv'
    path.write_text('title,Set\n"Giver of Runes","mh1"\n', encoding='utf-8')

    with pytest.raises(ValueError, match='no "name" column'):
        cube_list.load(path=path)


# --- plain text --------------------------------------------------------------------------


def test_a_plain_text_list_yields_names_with_no_identifiers(tmp_path):
    path = tmp_path / 'cube.txt'
    path.write_text('Black Lotus\nGiver of Runes\n', encoding='utf-8')

    cards = cube_list.load(path=path)

    assert [card.name for card in cards] == ['Black Lotus', 'Giver of Runes']
    assert not any(card.has_identifier for card in cards)


def test_a_plain_text_list_skips_blank_lines_and_comments(tmp_path):
    path = tmp_path / 'cube.txt'
    path.write_text(
        '# my cube\n\nBlack Lotus\n// removed: Sol Ring\n  \nAncestral Recall\n',
        encoding='utf-8',
    )

    assert [card.name for card in cube_list.load(path=path)] == ['Black Lotus', 'Ancestral Recall']


@pytest.mark.parametrize(
    ('line', 'expected_name'),
    [
        ('1 Black Lotus', 'Black Lotus'),
        ('1x Black Lotus', 'Black Lotus'),
        ('10 Black Lotus', 'Black Lotus'),
        ('Black Lotus', 'Black Lotus'),
        # A comma in a name must not make the line look like a CSV row.
        ('Jaya Ballard, Task Mage', 'Jaya Ballard, Task Mage'),
        # A name that genuinely starts with a number keeps it: no cube holds 1996 of anything.
        ('1996 World Champion', '1996 World Champion'),
    ],
)
def test_a_leading_quantity_is_stripped_without_eating_the_card_name(tmp_path, line, expected_name):
    path = tmp_path / 'cube.txt'
    path.write_text(f'{line}\n', encoding='utf-8')

    assert cube_list.load(path=path)[0].name == expected_name


# --- format detection and errors ---------------------------------------------------------


def test_the_format_is_sniffed_from_the_content_when_the_suffix_says_nothing(
    cube_json_export,
    cube_csv_export,
    tmp_path,
):
    json_path = tmp_path / 'cube.export'
    json_path.write_text(json.dumps(cube_json_export), encoding='utf-8')
    csv_path = tmp_path / 'list.export'
    csv_path.write_text(cube_csv_export, encoding='utf-8')
    text_path = tmp_path / 'names.export'
    text_path.write_text('Black Lotus\nJaya Ballard, Task Mage\n', encoding='utf-8')

    assert len(cube_list.load(path=json_path)) == 2
    assert len(cube_list.load(path=csv_path)) == 2
    assert [card.name for card in cube_list.load(path=text_path)] == [
        'Black Lotus',
        'Jaya Ballard, Task Mage',
    ]


def test_an_explicit_format_overrides_a_misleading_extension(cube_csv_export, tmp_path):
    """A CSV saved as .txt would otherwise be read as two cards named after its header."""
    path = tmp_path / 'cube.txt'
    path.write_text(cube_csv_export, encoding='utf-8')

    cards = cube_list.load(path=path, source_format=cube_list.CSV_FORMAT)

    assert [card.name for card in cards] == ['Giver of Runes', 'Life // Death']


def test_a_missing_cube_list_says_where_to_get_one(tmp_path):
    with pytest.raises(FileNotFoundError, match='CubeCobra'):
        cube_list.load(path=tmp_path / 'absent.json')


def test_an_unknown_source_format_is_rejected(cube_json_path):
    with pytest.raises(ValueError, match='Unknown source_format'):
        cube_list.load(path=cube_json_path, source_format='yaml')


# --- helpers -----------------------------------------------------------------------------


def test_duplicate_names_are_reported_because_a_cube_is_singleton():
    cards = [
        cube_list.CubeCard(name='Black Lotus'),
        cube_list.CubeCard(name='Sol Ring'),
        cube_list.CubeCard(name='Black Lotus'),
    ]

    assert cube_list.duplicate_names(cards) == ['Black Lotus']


def test_a_card_with_only_a_name_cannot_be_fetched_without_a_lookup():
    assert not cube_list.CubeCard(name='Black Lotus').has_identifier
    assert cube_list.CubeCard(name='Black Lotus', oracle_id='x').has_identifier
    # A set without a collector number identifies nothing on its own.
    assert not cube_list.CubeCard(name='Black Lotus', set_code='lea').has_identifier
    assert cube_list.CubeCard(name='Black Lotus', set_code='lea', collector_number='233').has_identifier


def test_unset_identifier_fields_are_left_out_of_the_written_form():
    dictionaries = cube_list.as_dictionaries([cube_list.CubeCard(name='Black Lotus', oracle_id='x')])

    assert dictionaries == [{'name': 'Black Lotus', 'oracle_id': 'x'}]


# --- what only the JSON export has ---------------------------------------------------------


def test_the_export_details_are_found_by_oracle_id_on_every_board():
    text = json.dumps(
        {
            'cards': {
                'mainboard': [
                    {'details': {'oracle_id': 'lotus', 'elo': 2410.4}},
                    {'details': {'name': 'no id'}},
                ],
                'maybeboard': [
                    {'details': {'oracle_id': 'lotus', 'elo': 1.0}},
                    {'details': {'oracle_id': 'jace'}},
                ],
            }
        }
    )

    details = cube_list.export_details(text)

    assert sorted(details) == ['jace', 'lotus']
    # the mainboard comes first and is kept
    assert details['lotus']['elo'] == 2410.4


def test_an_older_flat_export_has_details_too():
    text = json.dumps({'cards': [{'details': {'oracle_id': 'lotus', 'elo': 2410}}]})

    assert cube_list.draft_elo(cube_list.export_details(text)['lotus']) == 2410.0


@pytest.mark.parametrize('elo', [None, True, '1500'])
def test_a_card_without_a_numeric_elo_has_none(elo):
    assert cube_list.draft_elo({'oracle_id': 'x', 'elo': elo}) is None
