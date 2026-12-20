"""
The draft model builder (offline/build_draft_model.py, PLAN 4.2).

CubeCobra's bundle is imitated at a size readable in a test: six cards, an encoder 6 -> 3 -> 2 and a
decoder 2 -> 3 -> 6, written as TF.js graph models the way the real ones are, served by a fake session.
"""

import base64
import itertools
import json
from pathlib import Path

import numpy
import pytest

from mtg_cube_draft import config, paths
from mtg_cube_draft.offline import build_draft_model
from mtg_cube_draft.runtime import draft_model
from mtg_cube_draft.runtime.draft_model import DenseLayer

VERSION = '20990101-000000'
MODEL_URL = 'https://assets.example/model'
PAGE_URL = 'https://cubecobra.example/cube/list/modovintage'
PAGE = f'<script>window.reactProps = {{"user":null,"modelVersion":"{VERSION}","cube":{{}}}};</script>'
VOCABULARY = [f'oracle-{number}' for number in range(6)]
# Three cards of the vocabulary, and one the model does not know.
CUBE = [
    {'name': 'One', 'oracle_id': 'oracle-1'},
    {'name': 'Three', 'oracle_id': 'oracle-3'},
    {'name': 'Four', 'oracle_id': 'oracle-4'},
    {'name': 'Newcomer', 'oracle_id': 'oracle-new'},
]


def _layers(sizes, seed):
    rng = numpy.random.default_rng(seed)
    pairs = list(itertools.pairwise(sizes))

    return [
        DenseLayer(
            kernel=rng.normal(size=pair).astype(numpy.float32),
            bias=rng.normal(size=pair[1]).astype(numpy.float32),
            relu=number < len(pairs) - 1,
        )
        for number, pair in enumerate(pairs)
    ]


ENCODER = _layers([6, 3, 2], seed=1)
DECODER = _layers([2, 3, 6], seed=2)


def _fused(*ops):
    return {'list': {'s': [base64.b64encode(op.encode('ascii')).decode('ascii') for op in ops]}}


def graph_model(layers, shard_bytes=40, fused=None, extra_node=None, quantized=False, shard_names=None):
    """A TF.js graph model of the layers, as CubeCobra's converter writes it: model.json and its shards."""
    nodes = [{'name': 'args_0', 'op': 'Placeholder'}]
    weights = []
    data = b''
    previous = 'args_0'
    if extra_node is not None:
        nodes.append({'name': 'odd', 'op': extra_node, 'input': ['args_0']})
        previous = 'odd'
    for number, layer in enumerate(layers):
        kernel, bias = f'layer_{number}/kernel', f'layer_{number}/bias'
        for name, array in ((kernel, layer.kernel), (bias, layer.bias)):
            nodes.append({'name': name, 'op': 'Const'})
            weight = {'name': name, 'shape': list(array.shape), 'dtype': 'float32'}
            if quantized:
                weight['quantization'] = {'dtype': 'uint8', 'min': 0.0, 'scale': 1.0}
            weights.append(weight)
            data += array.astype('<f4').tobytes()
        ops = fused or (('BiasAdd', 'Relu') if layer.relu else ('BiasAdd',))
        name = f'layer_{number}/Relu' if layer.relu else f'layer_{number}/BiasAdd'
        nodes.append(
            {
                'name': name,
                'op': '_FusedMatMul',
                'input': [previous, kernel, bias],
                'attr': {'transpose_a': {'b': False}, 'transpose_b': {'b': False}, 'fused_ops': _fused(*ops)},
            }
        )
        previous = name
    nodes.append({'name': 'Identity', 'op': 'Identity', 'input': [previous]})

    shards = [data[start : start + shard_bytes] for start in range(0, len(data), shard_bytes)]
    names = shard_names or [f'group1-shard{number + 1}of{len(shards)}.bin' for number in range(len(shards))]
    manifest = {
        'format': 'graph-model',
        'modelTopology': {'node': nodes},
        'weightsManifest': [{'paths': names, 'weights': weights}],
    }

    return manifest, dict(zip(names, shards, strict=False))


def parity(encoder=ENCODER, decoder=DECODER, offset=0.0):
    inputs = [[0, 2, 5], [1, 3], [4]]
    rows = numpy.zeros((len(inputs), len(VOCABULARY)), dtype=numpy.float32)
    for row, cards in enumerate(inputs):
        rows[row, cards] = 1.0
    embedding = draft_model.forward(rows, encoder)
    indices = [0, 3, 5]
    outputs = draft_model.forward(embedding, decoder)[:, indices] + offset

    return {
        'inputs': inputs,
        'encoder': embedding.tolist(),
        'decoders': {'draft_decoder': {'indices': indices, 'outputs': outputs.tolist()}},
    }


def bundle_files(encoder_graph=None, decoder_graph=None, parity_body=None):
    """Every file of the bundle by its URL."""
    files = {
        f'{MODEL_URL}/{VERSION}/manifest.json': json.dumps({'version': VERSION, 'exportedAt': 1794369962867}),
        f'{MODEL_URL}/{VERSION}/indexToOracleMap.json': json.dumps(dict(enumerate(VOCABULARY))),
        f'{MODEL_URL}/{VERSION}/parity.json': json.dumps(parity_body or parity()),
    }
    for model, (manifest, shards) in (
        ('encoder', encoder_graph or graph_model(ENCODER)),
        ('draft_decoder', decoder_graph or graph_model(DECODER)),
    ):
        files[f'{MODEL_URL}/{VERSION}/{model}/model.json'] = json.dumps(manifest)
        for name, shard in shards.items():
            files[f'{MODEL_URL}/{VERSION}/{model}/{name}'] = shard

    return {url: body.encode('utf-8') if isinstance(body, str) else body for url, body in files.items()}


@pytest.fixture
def serve(session_factory, response_factory):
    """A session serving the page and the given bundle files; 404 for anything else."""

    def make(files=None):
        files = {PAGE_URL: PAGE.encode('utf-8'), **(files if files is not None else bundle_files())}

        def handler(url, params):
            if url not in files:
                return response_factory(status_code=404)
            return response_factory(content=files[url])

        return session_factory(handler)

    return make


@pytest.fixture
def parameters(tmp_path):
    cards_path = tmp_path / 'cube_cards.json'
    cards_path.write_text(json.dumps({'cards': CUBE}), encoding='utf-8')
    shipped = config.import_args(toml_path=paths.config_folder() / 'build_draft_model.toml')

    return {
        **shipped,
        'verbose': 0,
        'version_page': PAGE_URL,
        'model_url': MODEL_URL,
        'cards_input': str(cards_path),
        'download_folder': str(tmp_path / 'downloads'),
        'output': str(tmp_path / 'cube' / 'draft_model.npz'),
        'retry_backoff_seconds': 0.0,
        'request_delay_seconds': 0.0,
    }


def test_the_cut_down_model_gives_the_whole_models_logits_for_the_cube_cards(parameters, serve):
    output = build_draft_model.build(parameters, session=serve())

    oracle_ids, layers, version = draft_model.load_draft_model(output)
    assert oracle_ids == ['oracle-1', 'oracle-3', 'oracle-4']
    assert version == VERSION
    rows = [VOCABULARY.index(oracle_id) for oracle_id in oracle_ids]
    for pool in ([], [0], [1, 2], [0, 1, 2]):
        whole = numpy.zeros(len(VOCABULARY), dtype=numpy.float32)
        whole[[rows[card] for card in pool]] = 1.0
        cut = numpy.zeros(len(oracle_ids), dtype=numpy.float32)
        cut[pool] = 1.0
        numpy.testing.assert_allclose(
            draft_model.forward(cut, layers), draft_model.forward(whole, ENCODER + DECODER)[rows], rtol=1e-6
        )


def test_the_version_served_is_read_from_the_page(parameters, serve):
    session = serve()

    build_draft_model.build(parameters, session=session)

    assert session.urls[0] == PAGE_URL
    assert all(url.startswith(f'{MODEL_URL}/{VERSION}/') for url in session.urls[1:])


def test_a_pinned_version_is_downloaded_without_reading_the_page(parameters, serve):
    session = serve()

    build_draft_model.build({**parameters, 'model_version': VERSION}, session=session)

    assert PAGE_URL not in session.urls


def test_a_version_already_downloaded_is_not_fetched_again(parameters, serve):
    build_draft_model.build(parameters, session=serve())
    session = serve()

    build_draft_model.build(parameters, session=session)

    assert session.urls == [PAGE_URL]


def test_the_shards_are_downloaded_whole_into_the_versions_folder(parameters, serve, tmp_path):
    build_draft_model.build(parameters, session=serve())

    folder = tmp_path / 'downloads' / VERSION / 'encoder'
    assert sorted(path.name for path in folder.iterdir()) == sorted(['model.json', *graph_model(ENCODER)[1]])


def test_a_cube_card_the_model_does_not_know_is_left_out_and_named(parameters, serve, capsys):
    build_draft_model.build({**parameters, 'verbose': 1}, session=serve())

    printed = capsys.readouterr().out
    assert 'Newcomer' in printed
    assert 'trained on data to 2026-11-11' in printed


def test_a_model_off_its_reference_outputs_is_refused_and_nothing_written(parameters, serve):
    session = serve(bundle_files(parity_body=parity(offset=1.0)))

    with pytest.raises(ValueError, match='parity_tolerance'):
        build_draft_model.build(parameters, session=session)

    assert not Path(parameters['output']).exists()


def test_the_version_is_found_in_props_escaped_inside_a_string():
    page = '<script>var props = "{\\"modelVersion\\":\\"20261111-134940\\"}";</script>'

    assert build_draft_model.served_version(page) == '20261111-134940'


def test_a_page_naming_no_version_says_to_pin_one():
    with pytest.raises(ValueError, match='model_version'):
        build_draft_model.served_version('<html></html>')


def test_a_layer_fusing_anything_but_a_bias_and_relu_is_refused(parameters, serve):
    session = serve(bundle_files(encoder_graph=graph_model(ENCODER, fused=('BiasAdd', 'Sigmoid'))))

    with pytest.raises(ValueError, match='Sigmoid'):
        build_draft_model.build(parameters, session=session)


def test_a_node_that_is_not_a_dense_layer_is_refused(parameters, serve):
    session = serve(bundle_files(decoder_graph=graph_model(DECODER, extra_node='Tanh')))

    with pytest.raises(ValueError, match='Tanh'):
        build_draft_model.build(parameters, session=session)


def test_quantized_weights_are_refused(parameters, serve):
    session = serve(bundle_files(encoder_graph=graph_model(ENCODER, quantized=True)))

    with pytest.raises(ValueError, match='quantized'):
        build_draft_model.build(parameters, session=session)


def test_shards_that_end_early_are_refused(parameters, serve):
    manifest, shards = graph_model(ENCODER)
    last = sorted(shards)[-1]
    shards[last] = shards[last][:-4]

    with pytest.raises(ValueError, match='end before'):
        build_draft_model.build(parameters, session=serve(bundle_files(encoder_graph=(manifest, shards))))


def test_a_shard_named_with_a_folder_is_refused(parameters, serve):
    graph = graph_model(ENCODER, shard_bytes=10_000, shard_names=['../outside.bin'])

    with pytest.raises(ValueError, match='plain file name'):
        build_draft_model.build(parameters, session=serve(bundle_files(encoder_graph=graph)))


def test_the_robot_reads_the_file_the_builder_writes():
    built = config.import_args(toml_path=paths.config_folder() / 'build_draft_model.toml')
    engine = config.import_args(toml_path=paths.config_folder() / 'pick_engine.toml')

    assert built['output'] == engine['draft_model']
