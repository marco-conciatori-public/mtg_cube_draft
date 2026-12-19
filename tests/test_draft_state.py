"""The draft as the robot has seen it: pool, pack and pick, placed by the number of cards on the mat."""

import pytest

from mtg_cube_draft.runtime.draft_state import DraftState, Position


def test_the_first_full_pack_is_pack_1_pick_1_with_nothing_drafted():
    draft = DraftState(pack_size=15)
    assert draft.see(15) == Position(pack_number=1, pick_number=1, again=False, pool=())


def test_a_pick_joins_the_pool_when_the_next_pack_is_seen():
    draft = DraftState(pack_size=15)
    draft.see(15)
    draft.choose('lotus')
    assert draft.pool == [] and draft.drafted == ['lotus']

    position = draft.see(14)

    assert position == Position(pack_number=1, pick_number=2, again=False, pool=('lotus',))
    assert draft.pick is None


def test_the_same_pack_again_makes_its_pick_again_from_the_same_pool():
    """A card fixed after it could not be read, or LOOK tapped twice: never a second card from one pack."""
    draft = DraftState(pack_size=15)
    draft.see(15)
    draft.choose('lotus')
    draft.see(14)
    draft.choose('sol ring')

    again = draft.see(14)

    assert again == Position(pack_number=1, pick_number=2, again=True, pool=('lotus',))
    draft.choose('mox')
    assert draft.see(13).pool == ('lotus', 'mox')


def test_a_look_of_the_same_pack_that_could_not_pick_leaves_it_with_no_pick():
    """As the panel says: a pack's pick is its latest look's, and one that could not read a card has none."""
    draft = DraftState(pack_size=15)
    draft.see(15)
    draft.choose('lotus')
    draft.see(15)
    draft.choose(None)

    assert draft.see(14).pool == ()
    assert draft.unpicked == 1


def test_more_cards_than_the_pack_before_is_a_new_round():
    draft = DraftState(pack_size=15)
    for count, card in zip(range(15, 0, -1), 'abcdefghijklmno', strict=True):
        draft.see(count)
        draft.choose(card)

    position = draft.see(15)

    assert (position.pack_number, position.pick_number) == (2, 1)
    assert position.pool == tuple('abcdefghijklmno')


def test_the_pick_number_follows_the_count_even_with_a_pack_unseen():
    draft = DraftState(pack_size=15)
    draft.see(15)
    draft.choose('a')
    assert draft.see(12).pick_number == 4


def test_a_pack_larger_than_a_full_one_starts_its_round_at_its_own_count():
    draft = DraftState(pack_size=15)
    assert draft.see(16).pick_number == 1
    assert draft.see(15).pick_number == 2


def test_a_draft_joined_after_its_start_counts_from_a_full_pack():
    draft = DraftState(pack_size=15)
    assert draft.see(11) == Position(pack_number=1, pick_number=5, again=False, pool=())


def test_nothing_to_place_or_pick_from_is_refused():
    draft = DraftState(pack_size=15)
    with pytest.raises(ValueError, match='No pack seen'):
        draft.choose('lotus')
    with pytest.raises(ValueError, match='at least one card'):
        draft.see(0)
    with pytest.raises(ValueError, match='pack_size'):
        DraftState(pack_size=0)


def test_the_shipped_config_is_a_fifteen_card_pack():
    assert DraftState.from_config().pack_size == 15
