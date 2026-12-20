"""The draft as the robot has seen it: placed by the count, checked by the cards, doubted if they disagree."""

import json

import pytest

from mtg_cube_draft.runtime.draft_state import (
    DOUBT_COUNT,
    DOUBT_DRAFTED,
    DOUBT_ELSEWHERE,
    DOUBT_NOT_BACK,
    DOUBT_NOT_IN_PACK,
    DOUBT_PLAYERS,
    DraftState,
    Position,
)


def pack(name: str, size: int = 15) -> list[str]:
    """A pack of its own cards, as the singleton cube has: 'a' gives a1, a2 and so on."""
    return [f'{name}{index}' for index in range(1, size + 1)]


def without(cards: list[str], *taken: str) -> list[str]:
    return [card for card in cards if card not in taken]


class Table:
    """A table around the robot: everybody takes a card from the pack in front of them at once,
    then the packs move one seat on, so the robot's first pack is back after ``players`` picks."""

    def __init__(self, players: int, pack_size: int = 15, round_number: int = 1):
        self.players = players
        self.packs = [
            [f'r{round_number}s{seat}c{card}' for card in range(pack_size)] for seat in range(players)
        ]
        self.pick = 1

    def in_front(self) -> list[str]:
        return list(self.packs[(self.pick - 1) % self.players])

    def pass_on(self, robot_takes: str) -> None:
        robots = (self.pick - 1) % self.players
        for seat, cards in enumerate(self.packs):
            if seat == robots:
                cards.remove(robot_takes)
            elif cards:
                cards.pop()
        self.pick += 1


def play(draft: DraftState, table: Table, picks: int) -> None:
    """The robot drafts ``picks`` picks at ``table``, taking the first card it sees, with nothing in doubt."""
    for _ in range(picks):
        cards = table.in_front()
        position = draft.see(cards)
        assert position.doubt is None, position.doubt
        draft.choose(cards[0])
        table.pass_on(robot_takes=cards[0])


# ---------------------------------------------------------------------------------------------- the count


def test_the_first_full_pack_is_pack_1_pick_1_with_nothing_drafted():
    draft = DraftState(pack_size=15, players=8)
    assert not draft.started
    assert draft.see(pack('a')) == Position(pack_number=1, pick_number=1, again=False, pool=())
    assert draft.started


def test_a_pick_joins_the_pool_when_the_next_pack_is_seen():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    assert draft.pool == [] and draft.drafted == ['a1']

    position = draft.see(pack('b', 14))

    assert position == Position(pack_number=1, pick_number=2, again=False, pool=('a1',))
    assert draft.pick is None


def test_the_same_pack_again_makes_its_pick_again_from_the_same_pool():
    """A card fixed after it could not be read, or LOOK tapped twice: never a second card from one pack."""
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    again = draft.see(pack('b', 14))

    assert again == Position(pack_number=1, pick_number=2, again=True, pool=('a1',))
    draft.choose('b2')
    assert draft.see(pack('c', 13)).pool == ('a1', 'b2')


def test_a_look_of_the_same_pack_that_could_not_pick_leaves_it_with_no_pick():
    """As the panel says: a pack's pick is its latest look's, and one that could not read a card has none."""
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('a', 14), unread=1)
    draft.choose(None)

    assert draft.see(pack('b', 14)).pool == ()
    assert draft.unpicked == 1


@pytest.mark.parametrize('players', [1, 2, 3, 5, 8, 12])
def test_whole_rounds_at_any_table_add_up(players):
    """The first lap of new packs, then each pack back with as many cards fewer as there are players."""
    draft = DraftState(pack_size=15, players=players)
    play(draft, Table(players=players), picks=15)
    next_round = Table(players=players, round_number=2)

    position = draft.see(next_round.in_front())

    assert (position.pack_number, position.pick_number, position.doubt) == (2, 1, None)
    assert len(position.pool) == 15
    draft.choose(next_round.in_front()[0])
    next_round.pass_on(robot_takes=next_round.in_front()[0])
    play(draft, next_round, picks=14)


def test_cards_it_cannot_read_still_count():
    draft = DraftState(pack_size=15, players=8)
    assert draft.see([], unread=15).pick_number == 1
    draft.choose(None)
    assert draft.see([], unread=15).again
    assert draft.see(pack('b', 4), unread=10).pick_number == 2


# ---------------------------------------------------------------------------------------------- the cards


def test_looking_again_after_the_pick_was_taken_out_is_not_a_second_pick():
    """The count alone took this for the next pick, and picked a second card from the same pack."""
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see(without(pack('a'), 'a1'))

    assert position.taken == 'a1' and position.doubt is None
    assert position.placed and not position.to_pick
    assert (position.pack_number, position.pick_number) == (1, 1)
    with pytest.raises(ValueError, match='No pack to pick from'):
        draft.choose('a2')
    assert draft.see(pack('b', 14)) == Position(pack_number=1, pick_number=2, again=False, pool=('a1',))


def test_with_one_player_the_same_pack_a_card_down_is_the_next_pick():
    """Marco's test at the robot: one pack taken down a card at a time."""
    draft = DraftState(pack_size=15, players=1)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see(without(pack('a'), 'a1'))

    assert position == Position(pack_number=1, pick_number=2, again=False, pool=('a1',))


def test_with_one_player_a_card_gone_from_a_pack_it_made_no_pick_from_is_a_doubt():
    """Marco at the robot: no pick for a card it could not read, then a card taken out. It went on to the
    next pick, as if the table had moved on, and lost this one; with more players it was a doubt already."""
    draft = DraftState(pack_size=15, players=1)
    draft.see(pack('a'))
    draft.choose('a1')
    cards = without(pack('a'), 'a1')
    assert draft.see(cards[:-1], unread=1).to_pick  # a14 not read: the robot asks, no pick
    gone = without(cards, 'a5')

    position = draft.see(gone)

    assert position.doubt.kinds == (DOUBT_COUNT,)
    assert position.doubt.text == 'I count 13 cards, I expected 14.'
    assert not position.placed and draft.pool == ['a1']
    confirmed = draft.see(gone)  # the table says it went on: as before, the next pick with none from this one
    assert confirmed.confirmed and confirmed.pick_number == 3 and draft.unpicked == 1


def test_with_one_player_the_card_gone_after_an_undo_of_the_pick_is_a_doubt():
    """Marco's look: the pick made without the card it could not read, taken back, then a card taken out."""
    draft = DraftState(pack_size=15, players=1)
    draft.see(pack('a'))
    draft.choose('a1')
    cards = without(pack('a'), 'a1')
    draft.see(cards[:-1], unread=1)
    draft.see(cards[:-1], unread=1)
    draft.choose('a2')  # LOOK again: picked without it
    draft.undo()

    assert draft.see(without(cards, 'a5')).doubt.kinds == (DOUBT_COUNT,)


def test_a_look_again_that_reads_every_card_forgets_a_name_misread_before():
    """Once confirmed: the name read right is new to the pack, as a card swapped in would be."""
    draft = DraftState(pack_size=15, players=8)
    draft.see([*without(pack('a'), 'a15'), 'b3'])  # a15 misread as b3
    draft.choose('a1')
    assert draft.see(pack('a')).doubt.suspects == {'a15'}
    assert draft.see(pack('a')).confirmed
    draft.choose('a1')

    assert draft.see(pack('b', 14)).doubt is None  # b3 in the next pack, where it belongs


def test_a_pack_back_may_show_a_card_it_could_not_read_before():
    draft = DraftState(pack_size=15, players=2)
    draft.see(pack('a', 14), unread=1)  # a15 not read
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    assert draft.see(without(pack('a'), 'a1', 'a2')).doubt is None


def test_the_expected_cards_are_the_pack_on_the_mat_and_the_one_due_back():
    draft = DraftState(pack_size=15, players=2)
    assert draft.expected_cards() == frozenset()
    draft.see(pack('a'))
    draft.choose('a1')
    assert draft.expected_cards() == frozenset(pack('a'))
    draft.see(pack('b', 14))
    draft.choose('b1')
    assert draft.expected_cards() == frozenset(pack('b', 14)) | frozenset(without(pack('a'), 'a1'))


# ---------------------------------------------------------------------------------------------- doubts


def test_a_count_other_than_the_one_due_is_a_doubt_until_the_same_look_again():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    look = pack('b', 13)

    doubted = draft.see(look)

    assert doubted.doubt.kinds == (DOUBT_COUNT,)
    assert doubted.doubt.text == 'I count 13 cards, I expected 14.'
    assert not doubted.placed and not doubted.to_pick
    assert (doubted.pack_number, doubted.pick_number) == (1, 3)  # where it would fall
    assert draft.pool == [] and draft.pick == 'a1'  # nothing changed
    with pytest.raises(ValueError, match='No pack to pick from'):
        draft.choose('b1')

    confirmed = draft.see(look)

    assert confirmed.confirmed and confirmed.to_pick and confirmed.doubt == doubted.doubt
    assert (confirmed.pick_number, confirmed.pool) == (3, ('a1',))


def test_another_doubt_next_is_not_a_confirmation():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    assert not draft.see(pack('b', 13)).placed
    assert not draft.see(pack('b', 12)).placed
    assert draft.see(pack('b', 12)).confirmed


def test_a_card_hidden_in_the_pack_on_the_mat_is_a_doubt():
    """A hand over a card: the count alone took it for the next pick."""
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    hidden = draft.see(without(pack('b', 14), 'b9'))

    assert hidden.doubt.text == 'I count 13 cards, I expected 14.' and not hidden.placed
    assert draft.see(pack('b', 14)) == Position(pack_number=1, pick_number=2, again=True, pool=('a1',))


def test_a_full_pack_before_the_round_is_over_is_a_doubt():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    early = draft.see(pack('c'))

    assert early.doubt.text == 'I count 15 cards, I expected 13.'
    assert (early.pack_number, early.pick_number) == (2, 1)


def test_a_first_look_at_part_of_a_pack_is_a_doubt_then_counts_from_a_full_one():
    draft = DraftState(pack_size=15, players=8)
    look = pack('a', 11)
    assert draft.see(look).doubt.text == 'I count 11 cards, a new pack has 15.'
    confirmed = draft.see(look)
    assert (confirmed.pack_number, confirmed.pick_number, confirmed.confirmed) == (1, 5, True)


def test_a_pack_larger_than_a_full_one_starts_its_round_at_its_own_count_once_confirmed():
    draft = DraftState(pack_size=15, players=8)
    assert draft.see(pack('a', 16)).doubt.text == 'I count 16 cards, a new pack has 15.'
    assert draft.see(pack('a', 16)).pick_number == 1
    draft.choose('a1')
    assert draft.see(pack('b')) == Position(pack_number=1, pick_number=2, again=False, pool=('a1',))


def test_a_card_seen_in_another_pack_is_a_doubt():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see([*pack('b', 13), 'a5'])

    assert position.doubt.kinds == (DOUBT_ELSEWHERE,)
    assert position.doubt.suspects == {'a5'}
    assert position.doubt.text == 'The card in red was in another pack.'


def test_the_robot_s_own_pick_in_a_pack_back_is_a_doubt():
    draft = DraftState(pack_size=15, players=2)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    position = draft.see(without(pack('a'), 'a14', 'a15'))  # a1 still in it

    assert position.doubt.kinds == (DOUBT_DRAFTED,)
    assert position.doubt.suspects == {'a1'}
    assert position.doubt.text == 'The card in red is already in my pool.'


def test_a_card_the_pack_back_did_not_have_is_a_doubt():
    draft = DraftState(pack_size=15, players=2)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')
    back = [*without(pack('a', 13), 'a1'), 'z9']  # a14 misread as z9

    position = draft.see(back)

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK,)
    assert position.doubt.suspects == {'z9'}
    assert position.doubt.text == 'The card in red was not in this pack at pick 1.'
    assert draft.see(back).confirmed


def test_a_card_swapped_into_the_pack_after_the_pick_is_a_doubt():
    """Marco at the robot, one player: after pick 3 the pick taken out and a card added, which the count
    alone took for the same pack again, and picked again from."""
    draft = DraftState(pack_size=15, players=1)
    cards = pack('a')
    for pick in ('a1', 'a2', 'a3'):
        assert draft.see(cards).doubt is None
        draft.choose(pick)
        cards = without(cards, pick)
    swapped = [*cards, 'z1']

    position = draft.see(swapped)

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK,)
    assert position.doubt.suspects == {'z1'}
    assert position.doubt.text == 'The card in red was not in this pack at pick 3.'
    assert not position.placed
    assert draft.see(swapped).confirmed


def test_a_card_swapped_into_the_pack_on_the_mat_is_a_doubt_at_any_table():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see([*without(pack('a'), 'a7'), 'z1'])

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK,) and position.doubt.suspects == {'z1'}


def test_a_card_added_to_the_pack_on_the_mat_is_a_doubt_with_its_count():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see([*pack('a'), 'z1'])

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK, DOUBT_COUNT)
    assert (
        position.doubt.text
        == 'The card in red was not in this pack at pick 1. I count 16 cards, I expected 15.'
    )


def test_a_card_swapped_in_as_the_pick_is_taken_out_is_a_doubt():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see([*without(pack('a'), 'a1', 'a2'), 'z1'])

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK,) and position.doubt.suspects == {'z1'}
    assert draft.see([*without(pack('a'), 'a1', 'a2'), 'z1']).taken == 'a1'


def test_the_pack_on_the_mat_may_show_a_card_it_could_not_read_before():
    """Marco's first two looks at the robot: a card not read, then read."""
    draft = DraftState(pack_size=15, players=1)
    draft.see(pack('a', 14), unread=1)
    draft.choose(None)

    assert draft.see(pack('a')).doubt is None


def test_a_card_of_the_pack_s_own_taken_by_another_player_coming_back_is_a_doubt():
    draft = DraftState(pack_size=15, players=2)
    table = Table(players=2)
    play(draft, table, picks=3)  # pack 0 at picks 1 and 3: its last card went to the other player
    play(draft, table, picks=1)
    gone = 'r1s0c14'
    back = [*table.in_front()[1:], gone]

    position = draft.see(back)

    assert position.doubt.kinds == (DOUBT_NOT_IN_PACK,) and position.doubt.suspects == {gone}
    assert position.doubt.text == 'The card in red was not in this pack at pick 3.'


def test_several_doubts_come_together_the_cards_in_question_first():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')

    position = draft.see([*pack('b', 10), 'a1', 'a2'])

    assert position.doubt.kinds == (DOUBT_DRAFTED, DOUBT_ELSEWHERE, DOUBT_COUNT)
    assert position.doubt.suspects == {'a1', 'a2'}
    assert position.doubt.text == (
        'The card in red is already in my pool. The card in red was in another pack. '
        'I count 12 cards, I expected 14.'
    )


def test_a_pack_back_after_another_number_of_picks_sets_the_players_once_confirmed():
    draft = DraftState(pack_size=15, players=8)
    table = Table(players=6)
    play(draft, table, picks=6)
    back = table.in_front()

    doubted = draft.see(back)

    assert doubted.doubt.kinds == (DOUBT_PLAYERS,)
    assert doubted.doubt.text == 'This pack came back after 6 picks, not 8.'
    assert draft.players == 8
    confirmed = draft.see(back)
    assert confirmed.confirmed and confirmed.pick_number == 7 and draft.players == 6
    draft.choose(back[0])
    table.pass_on(robot_takes=back[0])
    play(draft, table, picks=8)


def test_a_pack_not_back_when_due_leaves_the_players_to_the_pack_that_comes_back():
    draft = DraftState(pack_size=15, players=8)
    table = Table(players=10)
    play(draft, table, picks=8)
    fresh = table.in_front()

    doubted = draft.see(fresh)

    assert doubted.doubt.kinds == (DOUBT_NOT_BACK,)
    assert doubted.doubt.text == 'I expected the pack from pick 1 back, with 8 players.'
    assert draft.see(fresh).confirmed and draft.players is None
    draft.choose(fresh[0])
    table.pass_on(robot_takes=fresh[0])
    play(draft, table, picks=6)  # pick 11 is the first pack back: no doubt, and it says 10
    assert draft.players == 10


# ---------------------------------------------------------------------------------------------- the rest


def test_one_player_more_or_fewer_stays_within_the_table_s_bounds():
    draft = DraftState(pack_size=15, players=2)
    assert draft.change_players(-1) == 1
    assert draft.change_players(-1) == 1
    draft.set_players(16)
    assert draft.change_players(1) == 16


def test_one_player_more_while_the_number_is_not_known_counts_from_the_last_known():
    draft = DraftState(pack_size=15, players=8)
    table = Table(players=10)
    play(draft, table, picks=8)
    draft.see(table.in_front())
    draft.see(table.in_front())
    assert draft.players is None
    assert draft.change_players(1) == 9


# ---------------------------------------------------------------------------------------------- taken back


def test_a_look_taken_back_leaves_the_draft_as_it_was_before_it():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))
    draft.choose('b1')

    taken_back = draft.undo()

    assert (taken_back.pack_number, taken_back.pick_number) == (1, 2)
    assert draft.pool == [] and draft.pick == 'a1' and draft.count == 15
    assert draft.see(pack('b', 14)) == Position(pack_number=1, pick_number=2, again=False, pool=('a1',))


def test_a_doubt_confirmed_by_mistake_taken_back_is_a_doubt_again():
    """The table looked again with the hand still over a card: taken back, the next look is judged afresh."""
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    short = pack('b', 13)
    draft.see(short)
    assert draft.see(short).confirmed
    draft.choose('b1')

    draft.undo()

    assert draft.see(short).doubt.kinds == (DOUBT_COUNT,)
    assert draft.see(pack('b', 14)).doubt is None


def test_taken_back_again_the_look_before_goes_too_back_to_the_start():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(without(pack('a'), 'a1'))  # taken out already

    assert draft.undo().taken == 'a1'
    assert draft.undo() == Position(pack_number=1, pick_number=1, again=False, pool=())
    assert not draft.started and draft.drafted == []
    assert draft.undo() is None
    assert draft.see(pack('a')).pick_number == 1


def test_players_a_look_set_are_taken_back_with_it():
    draft = DraftState(pack_size=15, players=8)
    table = Table(players=3)
    play(draft, table, picks=3)
    back = table.in_front()
    draft.see(back)  # the pack back after 3 picks, not 8: a doubt
    draft.see(back)
    assert draft.players == 3

    draft.undo()

    assert draft.players == 8


def test_there_is_nothing_to_choose_after_a_look_taken_back():
    draft = DraftState(pack_size=15, players=8)
    draft.see(pack('a'))
    draft.choose('a1')
    draft.see(pack('b', 14))

    draft.undo()

    with pytest.raises(ValueError, match='No pack to pick from'):
        draft.choose('a2')


def test_what_cannot_be_a_draft_is_refused():
    draft = DraftState(pack_size=15)
    with pytest.raises(ValueError, match='No pack to pick from'):
        draft.choose('a1')
    with pytest.raises(ValueError, match='at least one card'):
        draft.see([])
    with pytest.raises(ValueError, match='pack_size'):
        DraftState(pack_size=0)
    with pytest.raises(ValueError, match='players go from 1 to 16'):
        DraftState(pack_size=15, players=0)
    with pytest.raises(ValueError, match='players go from 1 to 16'):
        draft.set_players(17)


def test_the_shipped_config_is_a_fifteen_card_pack_at_a_table_of_eight():
    draft = DraftState.from_config()
    assert (draft.pack_size, draft.players) == (15, 8)
    assert DraftState.from_config(players=3).players == 3


# ---------------------------------------------------------------------------------------------- kept on disk


def kept(draft: DraftState) -> DraftState:
    """The draft written as the robot keeps it and read back."""
    return DraftState.from_dict(json.loads(json.dumps(draft.to_dict())))


def full_draft(players: int = 8) -> DraftState:
    draft = DraftState(pack_size=15, players=players)
    for round_number in (1, 2, 3):
        play(draft, Table(players=players, round_number=round_number), picks=15)
    return draft


def test_a_draft_read_back_is_the_draft_kept_and_goes_on_alike():
    """With all it can hold: a card it could not read, a doubt not confirmed yet, a pack with no pick, and the
    looks UNDO can take back."""
    draft = DraftState(pack_size=15, players=8)
    table = Table(players=8)
    play(draft, table, picks=3)
    draft.see(table.in_front()[:-1], unread=1)
    draft.choose(None)
    assert draft.see([*without(table.in_front(), 'r1s3c0'), 'r1s0c0']).doubt is not None  # a drafted card

    restored = kept(draft)

    assert vars(restored) == vars(draft)
    later = without(table.in_front(), 'r1s3c0')
    assert restored.see(later) == draft.see(later)
    assert restored.undo() == draft.undo() and restored.undo() == draft.undo()
    assert vars(restored) == vars(draft)


def test_a_whole_draft_kept_is_small_enough_to_write_after_every_look():
    """The looks UNDO can take back make it grow with the square of the picks: under a megabyte at the end of
    three rounds, with oracle ids as long as Scryfall's."""
    draft = DraftState(pack_size=15, players=8)
    for round_number in (1, 2, 3):
        table = Table(players=8, round_number=round_number)
        long_ids = [[f'{card}-0000-0000-0000-000000000000'[:36] for card in cards] for cards in table.packs]
        table.packs = long_ids
        play(draft, table, picks=15)
    assert len(json.dumps(draft.to_dict())) < 1_000_000


def test_a_draft_kept_in_another_format_or_not_whole_is_not_read():
    data = DraftState(pack_size=15, players=8).to_dict()
    with pytest.raises(ValueError, match='format 0'):
        DraftState.from_dict({**data, 'format': 0})
    with pytest.raises(ValueError, match='without all of its parts'):
        DraftState.from_dict({key: value for key, value in data.items() if key != '_sightings'})
    with pytest.raises(ValueError):
        DraftState.from_dict([])


def test_every_field_of_a_draft_is_kept():
    """A field added to DraftState and not to what is kept would be lost on a resume: a new format then."""
    draft = DraftState(pack_size=15, players=8)
    draft.extra = 1
    with pytest.raises(ValueError, match='other fields'):
        draft.to_dict()


# ---------------------------------------------------------------------------------------------- over


def test_a_draft_is_over_once_the_last_round_s_pack_is_down_to_its_last_card():
    draft = full_draft()
    assert draft.finished and draft.pick_number == 15 and len(draft.drafted) == 45
    unfinished = DraftState(pack_size=15, players=8)
    play(unfinished, Table(players=8), picks=15)
    assert not unfinished.finished  # the last card of round 1, not 3
    assert not DraftState(pack_size=15, players=8).finished


def test_the_rounds_come_from_the_config():
    assert DraftState.from_config().rounds == 3
    with pytest.raises(ValueError):
        DraftState(pack_size=15, rounds=0)
