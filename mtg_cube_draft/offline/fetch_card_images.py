"""
Fetch every distinct art of every cube card from Scryfall into a local image cache.

Run it from the IDE with no arguments. Everything comes from
``configs/fetch_card_images.toml``.

Two outputs:

- **the images**, under ``data/card_images/``, named by Scryfall id.
- **the catalogue**, ``data/cube/card_images.json``, listing every image with the card it
  belongs to. The hash database builder (0.6) reads that rather than the folder, so it never
  has to infer a card from a file name.

**Run once, then instant.** A rerun reuses the catalogue instead of asking Scryfall about 540
cards again, and skips every image already on disk, so the normal cost of a rerun is a few
seconds and no requests at all. Deleting the catalogue, or setting ``refresh_search``, forces
the searches to happen again; deleting an image file re-downloads just that one.

An interrupted run resumes, because both caches are checked per card and per file rather than
per run. That matters: the full fetch is thousands of requests and a laptop lid is a thing.

Imports here are absolute rather than relative on purpose: this module is launched directly
by the IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import json
from pathlib import Path
from typing import Any

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list, scryfall, web

_SUMMARY_PRINT_LEVEL = 1
_PROGRESS_PRINT_LEVEL = 1

# How many failures to name in the summary before switching to a count.
_NAMES_LISTED = 10


def main(**overrides: Any) -> dict[str, Path]:
    """Load the config, fetch everything missing, write the catalogue."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return fetch(parameters)


def fetch(
    parameters: dict[str, Any],
    api_session: web.Session | None = None,
    image_session: web.Session | None = None,
) -> dict[str, Path]:
    """
    Fetch from an already loaded config. Returns the paths written.

    :param api_session: injected in tests so that nothing here touches the network.
    :param image_session: as above, for the image CDN, which is a different host and gets its
        own rate limit.
    """
    cards, source_record = _read_cube_cards(parameters)
    catalogue_path = _resolve(parameters['catalogue_output'])
    image_folder = _resolve(parameters['image_folder'])

    cached = _cached_images(catalogue_path=catalogue_path, parameters=parameters)
    api_downloader = web.Downloader(
        policy=_policy_from_config(parameters, delay_key='api_request_delay_seconds'),
        session=api_session,
    )

    images, missing_cards = _resolve_images(
        cards=cards,
        cached=cached,
        downloader=api_downloader,
        parameters=parameters,
    )

    image_downloader = web.Downloader(
        policy=_policy_from_config(parameters, delay_key='image_request_delay_seconds'),
        session=image_session,
    )
    downloaded, failed_images = _download_images(
        images=images,
        image_folder=image_folder,
        downloader=image_downloader,
        parameters=parameters,
    )

    written = {
        'catalogue': _write_catalogue(
            path=catalogue_path,
            images=images,
            cards=cards,
            source_record=source_record,
            missing_cards=missing_cards,
            parameters=parameters,
        )
    }

    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        _print_summary(
            cards=cards,
            images=images,
            downloaded=downloaded,
            missing_cards=missing_cards,
            failed_images=failed_images,
            image_folder=image_folder,
            written=written,
        )

    # Raised only after everything that did work has been written, so a failed run is still a
    # resumable one rather than a wasted one.
    if (missing_cards or failed_images) and not parameters['allow_missing']:
        raise RuntimeError(
            f'{len(missing_cards)} card(s) could not be resolved and {len(failed_images)} image(s) '
            f'could not be downloaded. A card missing from the database is a card the robot can '
            f'never recognise, so this stops rather than reporting success. Rerun to retry only '
            f'what failed, or set allow_missing = true to accept it.'
        )

    return written


def _read_cube_cards(parameters: dict[str, Any]) -> tuple[list[cube_list.CubeCard], Any]:
    path = _resolve(parameters['cards_input'])
    if not path.is_file():
        raise FileNotFoundError(
            f'Cube card list not found: "{path}". Run ingest_cube_list.py first, which builds it '
            f'from the CubeCobra export.'
        )

    payload = json.loads(path.read_text(encoding='utf-8'))
    cards = cube_list.from_dictionaries(payload.get('cards', []))

    # A cap is for trying the pipeline out without spending thousands of requests on it. The
    # cards it leaves out are simply fetched by the next full run, since caching is per card.
    maximum_cards = parameters['maximum_cards']
    if maximum_cards > 0:
        cards = cards[:maximum_cards]

    return cards, payload.get('source')


def _cached_images(catalogue_path: Path, parameters: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """
    Previously resolved images, indexed by oracle id and by card name.

    Indexed by both because a cube list from a plain text file has no oracle id to look up
    with, while the catalogue entry built from it does.
    """
    if parameters['refresh_search'] or not catalogue_path.is_file():
        return {}

    try:
        catalogue = json.loads(catalogue_path.read_text(encoding='utf-8'))
    except ValueError:
        # A corrupt catalogue is a cache, not a source of truth. Rebuilding it costs requests,
        # not correctness.
        return {}

    # An image size change invalidates every cached URL, since the size is part of the URL.
    if catalogue.get('image_size') != parameters['image_size']:
        return {}

    cached: dict[str, list[dict[str, Any]]] = {}
    for image in catalogue.get('images', []):
        for key in _cache_keys(oracle_id=image.get('oracle_id'), name=image.get('name')):
            cached.setdefault(key, []).append(image)

    return cached


def _cache_keys(oracle_id: str | None, name: str | None) -> list[str]:
    keys = []
    if oracle_id:
        keys.append(f'oracle:{oracle_id}')
    if name:
        keys.append(f'name:{name}')

    return keys


def _resolve_images(
    cards: list[cube_list.CubeCard],
    cached: dict[str, list[dict[str, Any]]],
    downloader: web.Downloader,
    parameters: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Ask Scryfall about every card the catalogue does not already cover."""
    images: list[dict[str, Any]] = []
    missing_cards: list[str] = []
    searched = 0

    for index, card in enumerate(cards, start=1):
        from_cache = _lookup_cached(cached=cached, card=card)
        if from_cache is not None:
            images.extend(from_cache)
            continue

        searched += 1
        try:
            found = scryfall.images_for_card(
                downloader=downloader,
                card=card,
                image_size=parameters['image_size'],
                extra_search_filter=parameters['extra_search_filter'],
                maximum_arts=parameters['maximum_arts_per_card'],
            )
        except (scryfall.CardNotFoundError, web.HttpError) as error:
            missing_cards.append(f'{card.name}: {error}')
            continue

        images.extend(image.as_dictionary() for image in found)
        _print_progress(index=index, total=len(cards), searched=searched, parameters=parameters)

    return images, missing_cards


def _lookup_cached(
    cached: dict[str, list[dict[str, Any]]],
    card: cube_list.CubeCard,
) -> list[dict[str, Any]] | None:
    for key in _cache_keys(oracle_id=card.oracle_id, name=card.name):
        if key in cached:
            return cached[key]

    return None


def _download_images(
    images: list[dict[str, Any]],
    image_folder: Path,
    downloader: web.Downloader,
    parameters: dict[str, Any],
) -> tuple[int, list[str]]:
    image_folder.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    failed: list[str] = []

    for index, image in enumerate(images, start=1):
        path = image_folder / image['file_name']
        # Size rather than existence: an interrupted write leaves an empty file behind, and an
        # empty file that counts as cached would be a card silently absent from the database.
        if path.is_file() and path.stat().st_size > 0:
            continue

        try:
            body = downloader.get_bytes(url=image['image_url'], accept='image/*')
        except web.HttpError as error:
            failed.append(f'{image["name"]} ({image["file_name"]}): {error}')
            continue

        if not body:
            failed.append(f'{image["name"]} ({image["file_name"]}): empty response')
            continue

        path.write_bytes(body)
        downloaded += 1
        _print_progress(index=index, total=len(images), searched=downloaded, parameters=parameters)

    return downloaded, failed


def _write_catalogue(
    path: Path,
    images: list[dict[str, Any]],
    cards: list[cube_list.CubeCard],
    source_record: Any,
    missing_cards: list[str],
    parameters: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        # Carried through from cube_cards.json so the chain from CubeCobra export to hash
        # database can be traced from either end.
        'source': source_record,
        'image_folder': parameters['image_folder'],
        'image_size': parameters['image_size'],
        'card_count': len(cards),
        'image_count': len(images),
        'missing_cards': missing_cards,
        'images': images,
    }

    with open(path, 'w', encoding='utf-8', newline='\n') as catalogue_file:
        json.dump(payload, catalogue_file, indent=1, ensure_ascii=False)
        catalogue_file.write('\n')

    return path


def _print_progress(index: int, total: int, searched: int, parameters: dict[str, Any]) -> None:
    every = parameters['progress_every']
    if every <= 0 or parameters.get('verbose', 0) < _PROGRESS_PRINT_LEVEL:
        return

    if searched % every == 0:
        print(f'  ... {index}/{total}')


def _print_summary(
    cards: list[cube_list.CubeCard],
    images: list[dict[str, Any]],
    downloaded: int,
    missing_cards: list[str],
    failed_images: list[str],
    image_folder: Path,
    written: dict[str, Path],
) -> None:
    arts_per_card = len(images) / len(cards) if cards else 0
    print(
        f'Card images: {len(images)} for {len(cards)} cards ({arts_per_card:.1f} arts each), '
        f'{downloaded} newly downloaded into "{image_folder}".'
    )

    for label, failures in (('unresolved card', missing_cards), ('failed image', failed_images)):
        if not failures:
            continue
        print(f'  {len(failures)} {label}(s):')
        for failure in failures[:_NAMES_LISTED]:
            print(f'    {failure}')
        if len(failures) > _NAMES_LISTED:
            print(f'    ... and {len(failures) - _NAMES_LISTED} more')

    for name, path in written.items():
        print(f'  {name}: "{path}"')


def _policy_from_config(parameters: dict[str, Any], delay_key: str) -> web.RequestPolicy:
    return web.RequestPolicy(
        user_agent=parameters['user_agent'],
        timeout_seconds=parameters['timeout_seconds'],
        delay_seconds=parameters[delay_key],
        max_retries=parameters['max_retries'],
        retry_backoff_seconds=parameters['retry_backoff_seconds'],
        maximum_delay_seconds=parameters['maximum_delay_seconds'],
    )


def _resolve(value: str) -> Path:
    """Config paths are relative to the project root, never to the working directory."""
    path = Path(value)

    return path if path.is_absolute() else paths.from_root(value)


if __name__ == '__main__':
    main()
