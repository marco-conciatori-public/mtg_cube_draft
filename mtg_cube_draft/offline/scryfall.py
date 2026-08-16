"""
Turn a cube card into the list of card images that belong in the hash database.

The database matches a photographed card against every art the card has ever had, because a
cube is proxied and a proxy reproduces whichever printing its owner liked
([DESIGN.md 3](../../docs/DESIGN.md#3-card-variants-and-proxies)). So the unit of work here
is not "the card" but "every distinct art of the card", which is what Scryfall's
``unique=art`` gives.

Lookup order, cheapest and most exact first:

1. **By oracle id**, when the cube list supplied one, which after 0.4 is all 540 cards. An
   oracle id names the card itself, independently of printing, so one search returns every
   art of it.
2. **By exact name**, for a plain text list. Every printing of a name shares an oracle id, so
   this reaches the same place in one request.
3. **By set and collector number**, as a fallback when a name finds nothing. That resolves
   one specific printing, whose oracle id then gets the rest of the arts.

No file I/O and no config here: this module answers questions about cards, and
``fetch_card_images.py`` decides what to do with the answers.
"""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

from mtg_cube_draft.offline import cube_list, web

API_BASE = 'https://api.scryfall.com'
SEARCH_URL = f'{API_BASE}/cards/search'

FRONT_FACE = 'front'
BACK_FACE = 'back'

# Image sizes Scryfall offers. 'normal' (488x680) is the default here: the hash runs on a
# 16x16 DCT, so anything larger is bandwidth spent on detail that is about to be thrown away,
# and 'small' is soft enough that its artefacts could plausibly reach the hash.
IMAGE_SIZES = ('small', 'normal', 'large', 'png', 'art_crop', 'border_crop')

# Only the png size is a PNG; every other size is served as JPEG.
_PNG_SIZE = 'png'

# Ordering is pinned so that two runs produce the same catalogue in the same order, which is
# what makes a regenerated artifact comparable to the previous one.
_SEARCH_ORDER = 'released'
_SEARCH_DIRECTION = 'asc'


@dataclass(frozen=True)
class CardImage:
    """One downloadable image: a single card face of a single printing."""

    name: str
    scryfall_id: str
    face: str
    image_url: str
    file_name: str
    oracle_id: str | None = None
    set_code: str | None = None
    collector_number: str | None = None

    def as_dictionary(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


class CardNotFoundError(LookupError):
    """No printing of a cube card could be found, by any of the three lookups."""


def images_for_card(
    downloader: web.Downloader,
    card: cube_list.CubeCard,
    image_size: str = 'normal',
    extra_search_filter: str = '',
    maximum_arts: int = 0,
) -> list[CardImage]:
    """
    Every image of every distinct art of one cube card.

    :param maximum_arts: cap on arts per card, for a quick partial run. 0 means no cap.
    :raises CardNotFoundError: when none of the lookups finds the card.
    """
    printings = _printings_for_card(
        downloader=downloader,
        card=card,
        extra_search_filter=extra_search_filter,
    )
    if maximum_arts > 0:
        printings = printings[:maximum_arts]

    images = []
    for printing in printings:
        images.extend(images_from_printing(printing=printing, image_size=image_size))

    return images


def images_from_printing(printing: dict[str, Any], image_size: str = 'normal') -> list[CardImage]:
    """
    The images of one printing: one per face.

    Layout decides how many. A split card such as 'Life // Death' has two faces but only one
    physical side, and Scryfall gives it a single top-level image, so the top-level image is
    preferred wherever it exists. A transforming card has no top-level image and one image per
    face, and both are kept: the back is free, and a card laid on the mat back up would
    otherwise be unmatchable rather than merely unusual.
    """
    if image_size not in IMAGE_SIZES:
        raise ValueError(f'Unknown image_size "{image_size}". Scryfall offers {IMAGE_SIZES}.')

    scryfall_id = printing.get('id')
    name = printing.get('name')
    if not scryfall_id or not name:
        raise ValueError(f'Scryfall printing has no id or no name: {printing!r}')

    shared = {
        'name': str(name),
        'scryfall_id': str(scryfall_id),
        'oracle_id': _text_or_none(printing.get('oracle_id')),
        'set_code': _text_or_none(printing.get('set')),
        'collector_number': _text_or_none(printing.get('collector_number')),
    }
    extension = 'png' if image_size == _PNG_SIZE else 'jpg'

    image_uris = printing.get('image_uris')
    if isinstance(image_uris, dict):
        url = image_uris.get(image_size)
        if not url:
            return []

        return [
            CardImage(
                face=FRONT_FACE,
                image_url=str(url),
                # Named by Scryfall id, never by card name: '/' is not legal in a Windows
                # filename and would silently lose 'Life // Death', and accented names have
                # already been seen to reach disk with their accents stripped.
                file_name=f'{scryfall_id}.{extension}',
                **shared,
            )
        ]

    images = []
    for index, face in enumerate(printing.get('card_faces') or []):
        face_uris = face.get('image_uris') if isinstance(face, dict) else None
        url = face_uris.get(image_size) if isinstance(face_uris, dict) else None
        if not url:
            continue

        face_name = FRONT_FACE if index == 0 else BACK_FACE
        images.append(
            CardImage(
                face=face_name,
                image_url=str(url),
                file_name=f'{scryfall_id}-{face_name}.{extension}',
                **{**shared, **_identity_of(face)},
            )
        )

    return images


def _identity_of(face: dict[str, Any]) -> dict[str, str]:
    """
    A face's own identity, when it has one, overriding the printing's.

    This is for **reversible cards**, the Secret Lair printings with a different card on each
    side. Scryfall gives those no top-level oracle id at all and no combined name worth having
    ('Birds of Paradise // Birds of Paradise'); the real identity sits on each face. Without
    this, 20 of the cube's images arrive with no oracle id and cannot be tied back to the card
    they depict.

    Only reversible faces carry an oracle id, so a transforming card is untouched and keeps
    the whole card's name, which is the correct thing to announce for either of its sides.
    """
    oracle_id = _text_or_none(face.get('oracle_id'))
    if oracle_id is None:
        return {}

    identity = {'oracle_id': oracle_id}
    name = _text_or_none(face.get('name'))
    if name is not None:
        identity['name'] = name

    return identity


def search(
    downloader: web.Downloader,
    query: str,
    unique: str = 'art',
) -> list[dict[str, Any]]:
    """
    Run a Scryfall search and follow its pagination to the end.

    :raises web.NotFoundError: when the search matches nothing, which is how Scryfall reports
        an empty result.
    """
    return list(_search_pages(downloader=downloader, query=query, unique=unique))


def _search_pages(downloader: web.Downloader, query: str, unique: str) -> Iterator[dict[str, Any]]:
    parameters: dict[str, Any] | None = {
        'q': query,
        'unique': unique,
        'order': _SEARCH_ORDER,
        'dir': _SEARCH_DIRECTION,
    }
    url = SEARCH_URL

    while True:
        payload = downloader.get_json(url=url, params=parameters)
        yield from (entry for entry in payload.get('data', []) if isinstance(entry, dict))

        if not payload.get('has_more'):
            return

        next_page = payload.get('next_page')
        if not next_page:
            return
        # next_page already carries the whole query string, so the parameters must not be
        # sent again on top of it.
        url, parameters = str(next_page), None


def _printings_for_card(
    downloader: web.Downloader,
    card: cube_list.CubeCard,
    extra_search_filter: str,
) -> list[dict[str, Any]]:
    query = f'oracleid:{card.oracle_id}' if card.oracle_id else f'!"{card.name}"'
    try:
        return search(downloader=downloader, query=_with_filter(query, extra_search_filter))
    except web.NotFoundError:
        pass

    # The name found nothing, which happens when a list is out of date or misspelled. A set
    # and collector number still pin one printing exactly, and its oracle id reaches the rest.
    oracle_id = _oracle_id_from_printing(downloader=downloader, card=card)
    if oracle_id is None:
        raise CardNotFoundError(
            f'Scryfall has no card matching "{card.name}" '
            f'(oracle id {card.oracle_id}, printing {card.set_code} {card.collector_number}).'
        )

    try:
        return search(
            downloader=downloader,
            query=_with_filter(f'oracleid:{oracle_id}', extra_search_filter),
        )
    except web.NotFoundError as error:
        raise CardNotFoundError(f'Scryfall has no arts for oracle id {oracle_id} ("{card.name}").') from error


def _oracle_id_from_printing(downloader: web.Downloader, card: cube_list.CubeCard) -> str | None:
    if not (card.set_code and card.collector_number):
        return None

    try:
        printing = downloader.get_json(f'{API_BASE}/cards/{card.set_code}/{card.collector_number}')
    except web.NotFoundError:
        return None

    return _text_or_none(printing.get('oracle_id')) if isinstance(printing, dict) else None


def _with_filter(query: str, extra_search_filter: str) -> str:
    extra = extra_search_filter.strip()

    return f'{query} {extra}' if extra else query


def _text_or_none(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()

    return text or None
