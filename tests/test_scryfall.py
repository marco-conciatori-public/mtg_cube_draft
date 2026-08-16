import pytest

from mtg_cube_draft.offline import cube_list, scryfall, web

POLICY = web.RequestPolicy(user_agent='mtg-cube-draft/test', delay_seconds=0.0, max_retries=1)


def downloader_for(session):
    return web.Downloader(policy=POLICY, session=session, sleep=lambda seconds: None)


# --- turning a printing into images -------------------------------------------------------


def test_a_normal_card_yields_one_image_named_by_its_scryfall_id(single_faced_printing):
    images = scryfall.images_from_printing(printing=single_faced_printing)

    assert len(images) == 1
    assert images[0].file_name == 'print-1.jpg'
    assert images[0].face == scryfall.FRONT_FACE
    assert images[0].image_url == 'https://cards.test/normal/print-1.jpg'
    assert images[0].oracle_id == 'oracle-giver'


def test_a_split_card_yields_one_image_because_it_has_one_physical_side(split_card_printing):
    """Its faces carry no images of their own, so the top-level image is the whole card."""
    images = scryfall.images_from_printing(printing=split_card_printing)

    assert len(images) == 1
    assert images[0].name == 'Life // Death'
    # The '/' in the name must never reach the filesystem.
    assert images[0].file_name == 'print-split.jpg'


def test_a_transforming_card_yields_both_faces(transforming_printing):
    """The back is free, and a card laid down back up would otherwise be unmatchable."""
    images = scryfall.images_from_printing(printing=transforming_printing)

    assert [image.face for image in images] == [scryfall.FRONT_FACE, scryfall.BACK_FACE]
    assert [image.file_name for image in images] == ['print-dfc-front.jpg', 'print-dfc-back.jpg']
    # Both faces belong to one card, so both report the card's name.
    assert {image.name for image in images} == {'Delver of Secrets // Insectile Aberration'}


def test_a_reversible_card_takes_its_identity_from_the_face(reversible_printing):
    """
    Scryfall gives this layout no top-level oracle id, so without the face fallback these
    images cannot be tied back to the card they depict.
    """
    images = scryfall.images_from_printing(printing=reversible_printing)

    assert [image.oracle_id for image in images] == ['oracle-birds', 'oracle-birds']
    # And not the doubled-up 'Birds of Paradise // Birds of Paradise'.
    assert {image.name for image in images} == {'Birds of Paradise'}


def test_a_transforming_card_keeps_the_whole_cards_name_on_both_faces(transforming_printing):
    """Its faces carry no oracle id, so the fallback must not touch it: either side is that card."""
    images = scryfall.images_from_printing(printing=transforming_printing)

    assert {image.name for image in images} == {'Delver of Secrets // Insectile Aberration'}
    assert {image.oracle_id for image in images} == {'oracle-delver'}


def test_the_png_size_gets_a_png_extension(single_faced_printing):
    images = scryfall.images_from_printing(printing=single_faced_printing, image_size='png')

    assert images[0].file_name == 'print-1.png'
    assert images[0].image_url.endswith('.png')


def test_a_size_the_printing_does_not_have_yields_no_image(single_faced_printing):
    """Better to report the card as unillustrated than to invent a URL for it."""
    assert scryfall.images_from_printing(printing=single_faced_printing, image_size='art_crop') == []


def test_an_unknown_image_size_is_rejected(single_faced_printing):
    with pytest.raises(ValueError, match='Unknown image_size'):
        scryfall.images_from_printing(printing=single_faced_printing, image_size='enormous')


# --- searching ----------------------------------------------------------------------------


def test_a_card_with_an_oracle_id_is_looked_up_by_it(session_factory, search_response, single_faced_printing):
    session = session_factory(lambda url, params: search_response([single_faced_printing]))

    scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes', oracle_id='oracle-giver'),
    )

    assert session.requests[0]['params']['q'] == 'oracleid:oracle-giver'
    assert session.requests[0]['params']['unique'] == 'art'


def test_a_card_with_only_a_name_is_looked_up_by_exact_name(
    session_factory,
    search_response,
    single_faced_printing,
):
    session = session_factory(lambda url, params: search_response([single_faced_printing]))

    scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes'),
    )

    assert session.requests[0]['params']['q'] == '!"Giver of Runes"'


def test_an_extra_search_filter_is_appended_to_the_query(
    session_factory,
    search_response,
    single_faced_printing,
):
    session = session_factory(lambda url, params: search_response([single_faced_printing]))

    scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes', oracle_id='oracle-giver'),
        extra_search_filter='game:paper',
    )

    assert session.requests[0]['params']['q'] == 'oracleid:oracle-giver game:paper'


def test_every_page_of_a_paginated_search_is_followed(session_factory, search_response, response_factory):
    first = [scryfall_print for scryfall_print in [_printing('a'), _printing('b')]]
    second = [_printing('c')]

    def handler(url, params):
        if url == scryfall.SEARCH_URL:
            return search_response(first, next_page='https://api.test/next')

        return search_response(second)

    session = session_factory(handler)

    images = scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes', oracle_id='oracle-giver'),
    )

    assert [image.scryfall_id for image in images] == ['a', 'b', 'c']
    # The next_page URL already carries the query, so resending the parameters would be wrong.
    assert session.requests[1]['params'] is None


def test_the_arts_per_card_can_be_capped(session_factory, search_response):
    session = session_factory(lambda url, params: search_response([_printing('a'), _printing('b')]))

    images = scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes', oracle_id='oracle-giver'),
        maximum_arts=1,
    )

    assert [image.scryfall_id for image in images] == ['a']


# --- the fallbacks ------------------------------------------------------------------------


def test_a_name_that_finds_nothing_falls_back_to_the_printing_on_the_cube_list(
    session_factory,
    search_response,
    response_factory,
):
    """An out of date list still has a set and collector number, which pin one printing."""

    def handler(url, params):
        if url == scryfall.SEARCH_URL and params['q'].startswith('!'):
            return response_factory(status_code=404)
        if url.endswith('/cards/mh1/13'):
            return response_factory(json_body={'oracle_id': 'oracle-giver'})

        return search_response([_printing('a')])

    session = session_factory(handler)

    images = scryfall.images_for_card(
        downloader=downloader_for(session),
        card=cube_list.CubeCard(name='Giver of Runes', set_code='mh1', collector_number='13'),
    )

    assert [image.scryfall_id for image in images] == ['a']
    assert session.requests[-1]['params']['q'] == 'oracleid:oracle-giver'


def test_a_card_nothing_can_find_is_reported_rather_than_crashing_the_run(
    session_factory,
    response_factory,
):
    session = session_factory(lambda url, params: response_factory(status_code=404))

    with pytest.raises(scryfall.CardNotFoundError, match='Fake Card'):
        scryfall.images_for_card(
            downloader=downloader_for(session),
            card=cube_list.CubeCard(name='Fake Card', oracle_id='oracle-nope'),
        )


def _printing(scryfall_id):
    return {
        'id': scryfall_id,
        'oracle_id': 'oracle-giver',
        'name': 'Giver of Runes',
        'set': 'mh1',
        'collector_number': '13',
        'image_uris': {'normal': f'https://cards.test/normal/{scryfall_id}.jpg'},
    }
