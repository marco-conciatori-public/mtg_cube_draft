import json

import cv2
import numpy
import pytest

from mtg_cube_draft import config, paths


@pytest.fixture
def relocate_project_root(monkeypatch, tmp_path):
    """
    Move the project root to a temporary directory, and the working directory somewhere else.

    For the tests that check a relative config path is resolved against the project root
    rather than against the working directory. Proving that means letting a script actually
    write to such a path, and pointed at the real root those writes land inside the
    repository: ``data/somewhere/mat.pdf`` sat there as a committed-looking artifact of one.

    Relocating the root keeps the write in a temporary directory while still testing the
    thing that matters. The two directories are deliberately different, so a path resolved
    against the working directory lands somewhere the assertion will not accept.

    Call it inside the test body rather than depending on it as a fixture, so that any
    fixture reading the real ``configs/`` has already done so.
    """

    def relocate():
        root = tmp_path / 'project_root'
        working_directory = tmp_path / 'working_directory'
        for directory in (root, working_directory):
            directory.mkdir(exist_ok=True)

        monkeypatch.chdir(working_directory)
        monkeypatch.setattr(paths, 'project_root', lambda: root)

        return root

    return relocate


@pytest.fixture
def card_picture():
    """
    Builds a deterministic, card-shaped test image.

    Hard-edged colour blocks, not a smooth gradient and not per-pixel noise. The reason is the
    hash: a smoothly interpolated image has almost no energy above the first few DCT
    coefficients, so the rest of the 16x16 block hovers around zero and flips sign on the
    slightest change, which would make this fixture look far less robust than a real card. A
    blocky image has energy across the spectrum, like the artwork, text and frame of an actual
    card. Measured on the real Scryfall images, a halved resolution costs 2 to 4 bits of 256
    and a brightness shift under 16, while two different cards sit ~120 apart.
    """

    def build(seed, width=488, height=680):
        generator = numpy.random.RandomState(seed)
        blocks = generator.randint(0, 256, size=(34, 24, 3)).astype(numpy.uint8)

        return cv2.resize(blocks, (width, height), interpolation=cv2.INTER_NEAREST)

    return build


@pytest.fixture
def written_card_picture(card_picture, tmp_path):
    """The same, saved to disk as a JPEG, which is what the fetch leaves behind."""

    def build(seed, file_name, folder=None, **kwargs):
        folder = folder if folder is not None else tmp_path
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name
        if not cv2.imwrite(str(path), card_picture(seed=seed, **kwargs)):
            raise OSError(f'Could not write the test image to "{path}".')

        return path

    return build


class FakeResponse:
    """The slice of a ``requests.Response`` that :mod:`mtg_cube_draft.offline.web` looks at."""

    def __init__(self, status_code=200, json_body=None, text=None, content=b'', headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.content = content
        self._json_body = json_body
        if text is not None:
            self.text = text
        elif json_body is not None:
            self.text = json.dumps(json_body)
        else:
            self.text = content.decode('utf-8', errors='replace')

    def json(self):
        if self._json_body is None:
            # Matches requests, which raises rather than returning None for a non-JSON body.
            raise ValueError('No JSON body.')

        return self._json_body


class FakeSession:
    """
    A ``requests.Session`` stand-in driven by a handler, so no test touches the network.

    The handler is called as ``handler(url, params)`` and returns a :class:`FakeResponse`, or
    raises to simulate a connection failure. Every call is recorded on ``requests``, which is
    what lets a test assert on rate limiting, retries and headers.
    """

    def __init__(self, handler):
        self._handler = handler
        self.requests = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.requests.append({'url': url, 'params': params, 'headers': headers, 'timeout': timeout})

        return self._handler(url, params)

    @property
    def urls(self):
        return [request['url'] for request in self.requests]


def scryfall_printing(scryfall_id, name='Giver of Runes', oracle_id='oracle-giver', set_code='mh1'):
    """A normal single-faced printing, with the image sizes Scryfall really returns."""
    return {
        'id': scryfall_id,
        'oracle_id': oracle_id,
        'name': name,
        'set': set_code,
        'collector_number': '13',
        'image_uris': {
            'small': f'https://cards.test/small/{scryfall_id}.jpg',
            'normal': f'https://cards.test/normal/{scryfall_id}.jpg',
            'png': f'https://cards.test/png/{scryfall_id}.png',
        },
    }


@pytest.fixture
def single_faced_printing():
    return scryfall_printing(scryfall_id='print-1')


@pytest.fixture
def split_card_printing():
    """
    'Life // Death': two faces, but one physical side.

    Scryfall gives this layout a top-level image and per-face entries that carry no images of
    their own, which is why the top-level image has to win.
    """
    return {
        'id': 'print-split',
        'oracle_id': 'oracle-life-death',
        'name': 'Life // Death',
        'set': 'apc',
        'collector_number': '130',
        'layout': 'split',
        'image_uris': {'normal': 'https://cards.test/normal/print-split.jpg'},
        'card_faces': [{'name': 'Life'}, {'name': 'Death'}],
    }


@pytest.fixture
def transforming_printing():
    """A two-sided card: no top-level image, one image per face, and both are worth having."""
    return {
        'id': 'print-dfc',
        'oracle_id': 'oracle-delver',
        'name': 'Delver of Secrets // Insectile Aberration',
        'set': 'isd',
        'collector_number': '51',
        'layout': 'transform',
        'card_faces': [
            {
                'name': 'Delver of Secrets',
                'image_uris': {'normal': 'https://cards.test/normal/print-dfc-front.jpg'},
            },
            {
                'name': 'Insectile Aberration',
                'image_uris': {'normal': 'https://cards.test/normal/print-dfc-back.jpg'},
            },
        ],
    }


@pytest.fixture
def reversible_printing():
    """
    A Secret Lair reversible card: a different card on each side.

    Scryfall gives this layout no top-level oracle id and a doubled-up name, and puts the real
    identity on each face. Ten of these are in the cube.
    """
    return {
        'id': 'print-reversible',
        'name': 'Birds of Paradise // Birds of Paradise',
        'set': 'sld',
        'collector_number': '1675',
        'layout': 'reversible_card',
        'card_faces': [
            {
                'name': 'Birds of Paradise',
                'oracle_id': 'oracle-birds',
                'image_uris': {'normal': 'https://cards.test/normal/print-reversible-front.jpg'},
            },
            {
                'name': 'Birds of Paradise',
                'oracle_id': 'oracle-birds',
                'image_uris': {'normal': 'https://cards.test/normal/print-reversible-back.jpg'},
            },
        ],
    }


@pytest.fixture
def search_response(response_factory):
    """Builds a Scryfall search reply, optionally paginated."""

    def build(cards, next_page=None):
        payload = {'object': 'list', 'has_more': next_page is not None, 'data': cards}
        if next_page is not None:
            payload['next_page'] = next_page

        return response_factory(json_body=payload)

    return build


@pytest.fixture
def response_factory():
    """The :class:`FakeResponse` class, for building replies in a handler."""
    return FakeResponse


@pytest.fixture
def session_factory():
    """The :class:`FakeSession` class, built around a ``handler(url, params)`` callable."""
    return FakeSession


@pytest.fixture
def shipped_mat_parameters():
    """
    The committed ``configs/generate_mat.toml``.

    Tests use the real config rather than a fixture of their own wherever they can, because a
    committed config that produces an undetectable mat is exactly the failure worth catching,
    and it would only show up at the printer otherwise.
    """
    return config.import_args(toml_path=paths.config_folder() / 'generate_mat.toml')


@pytest.fixture
def shipped_cube_list_parameters():
    """The committed ``configs/ingest_cube_list.toml``, exactly as the IDE Run button sees it."""
    return config.import_args(toml_path=paths.config_folder() / 'ingest_cube_list.toml')


@pytest.fixture
def cube_json_export():
    """
    A CubeCobra JSON export, shaped like the real one and trimmed to the fields that are read.

    'Life // Death' is in it because it is the one split card in the cube, and its name is the
    one that breaks anything using a card name as a filename.
    """
    return {
        'name': 'MTGO Vintage Cube',
        'shortId': 'modovintage',
        'cards': {
            'mainboard': [
                {
                    'cardID': '6681b4a5-d848-4982-a4bf-e18e15b2c1b2',
                    'name': 'Giver of Runes',
                    'collector_number': '12',
                    'details': {
                        'name': 'Giver of Runes',
                        'oracle_id': 'a1b2c3d4-0000-0000-0000-000000000001',
                        'scryfall_id': '6681b4a5-d848-4982-a4bf-e18e15b2c1b2',
                        'set': 'mh1',
                        'collector_number': '13',
                    },
                },
                {
                    'cardID': '11111111-2222-3333-4444-555555555555',
                    'name': 'Life // Death',
                    'details': {
                        'name': 'Life // Death',
                        'oracle_id': 'd476f4b3-db63-4756-ab76-4b35f63c2825',
                        'scryfall_id': '11111111-2222-3333-4444-555555555555',
                        'set': 'apc',
                        'collector_number': '130',
                    },
                },
            ],
            'maybeboard': [
                {
                    'cardID': '99999999-9999-9999-9999-999999999999',
                    'name': 'Sol Ring',
                    'details': {'name': 'Sol Ring', 'oracle_id': 'sol-ring-oracle', 'set': 'lea'},
                }
            ],
            'basics': [
                {
                    'cardID': '88888888-8888-8888-8888-888888888888',
                    'name': 'Island',
                    'details': {'name': 'Island', 'oracle_id': 'island-oracle', 'set': 'unf'},
                }
            ],
        },
    }


@pytest.fixture
def cube_csv_export():
    """The same two cards plus a maybeboard one, in the CSV export's current column set."""
    return (
        'name,CMC,Type,Color,Set,Collector Number,Rarity,board,maybeboard,Custom,Artist\n'
        '"Giver of Runes",1,"Creature - Human Cleric",W,"mh1","13",rare,mainboard,false,false,"Chris Rahn"\n'
        '"Life // Death",1,"Sorcery",BG,"apc","130",common,mainboard,false,false,"Ron Spencer"\n'
        '"Sol Ring",1,"Artifact",,"lea","270",uncommon,maybeboard,true,false,"Mark Tedin"\n'
    )


@pytest.fixture
def cube_json_path(cube_json_export, tmp_path):
    path = tmp_path / 'cube.json'
    path.write_text(json.dumps(cube_json_export), encoding='utf-8')

    return path


@pytest.fixture
def cube_csv_path(cube_csv_export, tmp_path):
    path = tmp_path / 'cube.csv'
    path.write_text(cube_csv_export, encoding='utf-8')

    return path
