"""
Write CubeCobra's draftbot cut down to the cube, ``data/cube/draft_model.npz`` (PLAN 4.2, DESIGN 8).

Run it from the IDE with no arguments. Everything comes from ``configs/build_draft_model.toml``;
there is deliberately no command line interface.

1. **Which model.** The version CubeCobra serves, which the site embeds in its pages as
   ``modelVersion``, unless the config pins one.
2. **Download** that version's encoder and draft decoder (TF.js graph models: a ``model.json`` and
   its binary shards, about 80 MB each), its card index and its reference outputs, into
   ``data/draft_model/<version>/``. A file already there is not fetched again, so a rebuild after
   the cube rotates costs no download while CubeCobra serves the same version, and each file lands
   whole or not at all.
3. **Read the graph**, refusing anything but the chain of dense layers DESIGN 8 describes: if
   CubeCobra changes the network, this fails here rather than writing a model that picks nonsense.
4. **Check** the whole model against the bundle's ``parity.json``, Keras's outputs for 16 cubes,
   as CubeCobra checks its own TF.js copy.
5. **Cut it down** to the cube's cards and write the file the robot reads
   (``runtime/draft_model.py``, which holds the format).

Rerun it after the cube rotates, together with the hash database, and copy the file to the robot
the same way (``docs/jetson_setup.md`` in the Jetson repo). The file is not committed: CubeCobra
publishes the weights but states no licence for them, and this repository is public.

Imports here are absolute rather than relative on purpose: this module is launched directly by the
IDE Run button, where ``__package__`` is empty and a relative import would fail.
"""

import base64
import json
import math
import os
import re
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import cube_list, web
from mtg_cube_draft.runtime import draft_model
from mtg_cube_draft.runtime.draft_model import DenseLayer

_SUMMARY_PRINT_LEVEL = 1
_NAMES_LISTED = 5

# The bundle's files, as CubeCobra lays them out (packages/utils/src/ml/modelBundle.ts in its repo).
_ENCODER = 'encoder'
_DRAFT_DECODER = 'draft_decoder'
_GRAPH_FILE = 'model.json'
_INDEX_FILE = 'indexToOracleMap.json'
_PARITY_FILE = 'parity.json'
_MANIFEST_FILE = 'manifest.json'

# How a page of the site names the version it serves, '"modelVersion":"20261111-134940"', with the quotes
# escaped where the props sit inside a string. The version's own characters are the ones CubeCobra allows.
_VERSION_PATTERN = re.compile(r'modelVersion\\?"\s*:\s*\\?"([A-Za-z0-9._-]{1,64})\\?"')

# The ops of the graph this reads: the input, one fused matrix product per dense layer, and the output.
_INPUT_OP = 'Placeholder'
_DENSE_OP = '_FusedMatMul'
_OUTPUT_OP = 'Identity'
# What a dense layer fuses into its product: the bias, then ReLU or nothing.
_FUSED_RELU = ('BiasAdd', 'Relu')
_FUSED_LINEAR = ('BiasAdd',)
_FLOAT32 = 'float32'
_FLOAT32_BYTES = 4


def main(**overrides: Any) -> Path:
    """Load the config, build the cut-down model, write it. Returns the path written."""
    parameters = config.import_args(caller_name=__file__, **overrides)

    return build(parameters)


def build(parameters: dict[str, Any], session: web.Session | None = None) -> Path:
    """
    Build the cut-down model from an already loaded config and write it.

    :param session: injected in tests so that nothing here touches the network.
    """
    cards = _read_cube_cards(_resolve(parameters['cards_input']))
    downloader = web.Downloader(policy=_policy_from_config(parameters), session=session)
    version = parameters['model_version'] or served_version(
        downloader.get_text(url=parameters['version_page'], accept='text/html')
    )
    bundle = download_bundle(
        downloader=downloader,
        url=f'{parameters["model_url"].rstrip("/")}/{version}',
        folder=_resolve(parameters['download_folder']) / version,
    )

    vocabulary = read_vocabulary(bundle / _INDEX_FILE)
    encoder = read_graph_model(bundle / _ENCODER)
    decoder = read_graph_model(bundle / _DRAFT_DECODER)
    difference = parity_difference(
        encoder=encoder,
        decoder=decoder,
        parity=json.loads((bundle / _PARITY_FILE).read_text(encoding='utf-8')),
        vocabulary_size=len(vocabulary),
    )
    tolerance = parameters['parity_tolerance']
    if difference > tolerance:
        raise ValueError(
            f'CubeCobra model {version} is {difference:.4g} off its own reference outputs (parity.json), '
            f'over parity_tolerance ({tolerance}). Either the model changed in a way this script does not '
            f'read, or the download is damaged: delete "{bundle}" and run again to tell which.'
        )

    oracle_ids, layers, _ = cut_to_cube(
        vocabulary=vocabulary,
        layers=encoder + decoder,
        oracle_ids=[card.oracle_id for card in cards if card.oracle_id],
    )
    output = _resolve(parameters['output'])
    draft_model.write_draft_model(path=output, oracle_ids=oracle_ids, layers=layers, version=version)

    if parameters.get('verbose', 0) >= _SUMMARY_PRINT_LEVEL:
        kept = set(oracle_ids)
        _print_summary(
            version=version,
            manifest=_read_manifest(bundle / _MANIFEST_FILE),
            vocabulary_size=len(vocabulary),
            kept=len(oracle_ids),
            missing=[card.name for card in cards if card.oracle_id not in kept],
            difference=difference,
            output=output,
        )

    return output


def served_version(page: str) -> str:
    """The model version a page of CubeCobra says the site serves."""
    found = _VERSION_PATTERN.search(page)
    if found is None:
        raise ValueError(
            'No modelVersion in the page from version_page: CubeCobra has changed how it names the model it '
            'serves. Pin one in model_version (the folders under https://assets.cubecobra.com/model/).'
        )

    return found.group(1)


def download_bundle(downloader: web.Downloader, url: str, folder: Path) -> Path:
    """
    The bundle's files this script reads, downloaded into ``folder`` unless already there. Returns
    ``folder``. The shards are listed in each graph's ``model.json``, so those come first.
    """
    for name in (_MANIFEST_FILE, _INDEX_FILE, _PARITY_FILE):
        _download(downloader=downloader, url=f'{url}/{name}', path=folder / name)
    for model in (_ENCODER, _DRAFT_DECODER):
        graph_path = folder / model / _GRAPH_FILE
        _download(downloader=downloader, url=f'{url}/{model}/{_GRAPH_FILE}', path=graph_path)
        for group in json.loads(graph_path.read_text(encoding='utf-8'))['weightsManifest']:
            for shard in group['paths']:
                _download(
                    downloader=downloader, url=f'{url}/{model}/{shard}', path=folder / model / _plain(shard)
                )

    return folder


def read_vocabulary(path: Path) -> list[str]:
    """The model's cards in input order, from ``indexToOracleMap.json``: ``{"0": "<oracle id>", ...}``."""
    mapping = json.loads(path.read_text(encoding='utf-8'))
    try:
        return [mapping[str(position)] for position in range(len(mapping))]
    except KeyError as error:
        raise ValueError(f'"{path}" has no card at index {error}.') from None


def read_graph_model(folder: Path) -> list[DenseLayer]:
    """
    The dense layers of a TF.js graph model, from its input to its output. Anything else in the graph, an
    op that is not a fused matrix product or one fusing more than a bias and a ReLU, is refused.
    """
    graph = json.loads((folder / _GRAPH_FILE).read_text(encoding='utf-8'))
    weights = _read_weights(folder=folder, groups=graph['weightsManifest'])
    nodes = graph['modelTopology']['node']

    inputs = [node for node in nodes if node['op'] == _INPUT_OP]
    if len(inputs) != 1:
        raise ValueError(f'"{folder}" has {len(inputs)} inputs, not one.')
    consumers: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        for name in node.get('input', []):
            consumers.setdefault(_node_name(name), []).append(node)

    layers = []
    current = inputs[0]['name']
    while True:
        following = consumers.get(current, [])
        if len(following) != 1:
            raise ValueError(
                f'In "{folder}", {len(following)} nodes read "{current}"; a chain of layers has one.'
            )
        node = following[0]
        if node['op'] == _OUTPUT_OP:
            break
        if node['op'] != _DENSE_OP:
            raise ValueError(f'"{folder}" has a {node["op"]} node ("{node["name"]}"), not a dense layer.')
        layers.append(_dense_layer(node=node, weights=weights, folder=folder))
        current = node['name']
    if not layers:
        raise ValueError(f'"{folder}" has no layers.')

    return layers


def parity_difference(
    encoder: list[DenseLayer], decoder: list[DenseLayer], parity: dict[str, Any], vocabulary_size: int
) -> float:
    """
    How far the model is from its reference outputs, the largest difference scaled as CubeCobra scales it:
    divided by the reference value where that is above 1, so large logits are not held to an absolute bound.
    About 0.007 for the version served in December 2026, the same in float64, so the difference is the
    reference's, probably TF32 on the GPU it was computed on (DESIGN 8).
    """
    rows = numpy.zeros((len(parity['inputs']), vocabulary_size), dtype=numpy.float32)
    for row, cards in enumerate(parity['inputs']):
        rows[row, cards] = 1.0
    embedding = draft_model.forward(rows, encoder)
    reference = parity['decoders'][_DRAFT_DECODER]
    logits = draft_model.forward(embedding, decoder)[:, reference['indices']]

    return max(
        _scaled_difference(values=embedding, reference=parity['encoder']),
        _scaled_difference(values=logits, reference=reference['outputs']),
    )


def cut_to_cube(
    vocabulary: list[str], layers: list[DenseLayer], oracle_ids: list[str]
) -> tuple[list[str], list[DenseLayer], list[str]]:
    """
    The cube's cards the model knows, the layers kept only for them, and the cube's cards it does not know.

    The cut is exact for any pool and pack of cube cards: every other input is zero, so its row of the first
    layer adds nothing, and every other output is never looked at, so its column of the last layer can go.
    """
    position = {oracle_id: index for index, oracle_id in enumerate(vocabulary)}
    cube = list(dict.fromkeys(oracle_ids))
    kept = [oracle_id for oracle_id in cube if oracle_id in position]
    missing = [oracle_id for oracle_id in cube if oracle_id not in position]
    if not kept:
        raise ValueError("None of the cube's cards is in the model's vocabulary.")

    rows = numpy.array([position[oracle_id] for oracle_id in kept], dtype=numpy.int64)
    cut = list(layers)
    cut[0] = replace(cut[0], kernel=cut[0].kernel[rows])
    cut[-1] = replace(cut[-1], kernel=cut[-1].kernel[:, rows], bias=cut[-1].bias[rows])

    return kept, cut, missing


def _download(downloader: web.Downloader, url: str, path: Path) -> None:
    if path.is_file():
        return
    body = downloader.get_bytes(url=url)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic, so a file that is there is whole, which is what lets a rerun skip it.
    temporary_path = path.with_name(f'{path.name}.part')
    temporary_path.write_bytes(body)
    os.replace(temporary_path, path)


def _plain(name: str) -> str:
    """A shard's name as a file name. Names come from the server, so one with a folder in it is refused."""
    if not name or name != Path(name).name or name in ('.', '..'):
        raise ValueError(f'The model lists a shard named "{name}", which is not a plain file name.')

    return name


def _read_weights(folder: Path, groups: list[dict[str, Any]]) -> dict[str, numpy.ndarray]:
    """Every weight by name. A group's weights lie one after another across its shards, joined."""
    weights = {}
    for group in groups:
        data = b''.join((folder / _plain(shard)).read_bytes() for shard in group['paths'])
        offset = 0
        for weight in group['weights']:
            if weight.get('quantization') or weight['dtype'] != _FLOAT32:
                raise ValueError(
                    f'"{weight["name"]}" in "{folder}" is not plain float32; quantized weights are not read.'
                )
            count = math.prod(weight['shape'])
            if offset + count * _FLOAT32_BYTES > len(data):
                raise ValueError(
                    f'The shards in "{folder}" end before "{weight["name"]}" does: delete them and run again.'
                )
            weights[weight['name']] = numpy.frombuffer(data, dtype='<f4', count=count, offset=offset).reshape(
                weight['shape']
            )
            offset += count * _FLOAT32_BYTES
        if offset != len(data):
            raise ValueError(
                f'The shards in "{folder}" hold {len(data) - offset} bytes more than their weights.'
            )

    return weights


def _dense_layer(node: dict[str, Any], weights: dict[str, numpy.ndarray], folder: Path) -> DenseLayer:
    attributes = node.get('attr', {})
    for transpose in ('transpose_a', 'transpose_b'):
        if attributes.get(transpose, {}).get('b', False):
            raise ValueError(f'"{node["name"]}" in "{folder}" transposes a matrix, which this does not read.')
    fused = tuple(base64.b64decode(op).decode('ascii') for op in attributes['fused_ops']['list']['s'])
    if fused not in (_FUSED_RELU, _FUSED_LINEAR):
        raise ValueError(
            f'"{node["name"]}" in "{folder}" fuses {list(fused)}, not a bias and ReLU or a bias alone.'
        )
    inputs = [_node_name(name) for name in node['input']]
    if len(inputs) != len(_FUSED_LINEAR) + 2:
        raise ValueError(
            f'"{node["name"]}" in "{folder}" has {len(inputs)} inputs, not a value, a kernel and a bias.'
        )

    return DenseLayer(kernel=weights[inputs[1]], bias=weights[inputs[2]], relu=fused == _FUSED_RELU)


def _node_name(name: str) -> str:
    """A node's name from an input reference, which may carry an output index (':0') or a control mark."""
    return name.lstrip('^').split(':')[0]


def _scaled_difference(values: numpy.ndarray, reference: Any) -> float:
    reference = numpy.asarray(reference, dtype=numpy.float64)
    if reference.shape != values.shape:
        raise ValueError(
            f'The reference outputs have shape {reference.shape}, the model gives {values.shape}.'
        )

    return float(numpy.max(numpy.abs(values - reference) / numpy.maximum(1.0, numpy.abs(reference))))


def _read_cube_cards(path: Path) -> list[cube_list.CubeCard]:
    if not path.is_file():
        raise FileNotFoundError(
            f'Cube card list not found: "{path}". Run ingest_cube_list.py first, which builds it from the '
            f'CubeCobra export.'
        )
    return cube_list.from_dictionaries(json.loads(path.read_text(encoding='utf-8')).get('cards', []))


def _read_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def _print_summary(
    version: str,
    manifest: dict[str, Any],
    vocabulary_size: int,
    kept: int,
    missing: list[str],
    difference: float,
    output: Path,
) -> None:
    exported = manifest.get('exportedAt')
    trained_to = f', trained on data to {_date(exported)}' if isinstance(exported, (int, float)) else ''
    print(
        f'CubeCobra draft model {version}: {vocabulary_size} cards{trained_to}, '
        f'{difference:.2g} off its reference.'
    )
    print(f'  Cut down to {kept} cube cards, {output.stat().st_size / 1e6:.1f} MB, written to "{output}".')
    if missing:
        hidden = len(missing) - _NAMES_LISTED
        remainder = f' and {hidden} more' if hidden > 0 else ''
        print(
            f'  {len(missing)} card(s) of the cube are not in the model, so the robot scores them from their '
            f'rating in the pick order: {", ".join(missing[:_NAMES_LISTED])}{remainder}.'
        )
    print('  Copy it to the robot as the hash database is (docs/jetson_setup.md in the Jetson repo).')


def _date(milliseconds: float) -> str:
    return datetime.fromtimestamp(milliseconds / 1000, tz=UTC).date().isoformat()


def _policy_from_config(parameters: dict[str, Any]) -> web.RequestPolicy:
    return web.RequestPolicy(
        user_agent=parameters['user_agent'],
        timeout_seconds=parameters['timeout_seconds'],
        delay_seconds=parameters['request_delay_seconds'],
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
