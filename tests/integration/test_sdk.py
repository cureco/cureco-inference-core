"""Real ORT execution fixtures, shared by Python, C/C++, and .NET smoke tests."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from PIL import Image
onnx = pytest.importorskip('onnx')
from onnx import helper as H, TensorProto as T, numpy_helper
from cureco_inference_core import CurecoInference, NativeInference
from cureco_inference_core.contract import validate_contract


def write_model(path, task='classification', batched=False, empty=False, parameters=False, mutate=None,
                activation_map=False):
    inputs = [H.make_tensor_value_info('img_tensor', T.FLOAT, ['batch', 3, 8, 12])]
    if task == 'classification':
        outputs = [H.make_tensor_value_info('output', T.FLOAT, ['batch', 3])]
        nodes = [H.make_node('ReduceMean', ['img_tensor'], ['mean' if parameters else 'output'], axes=[2, 3], keepdims=0)]
        if parameters:
            inputs.append(H.make_tensor_value_info('param_tensor', T.FLOAT, ['batch', 3]))
            nodes.append(H.make_node('Add', ['mean', 'param_tensor'], ['output']))
        if activation_map:
            # Per-class map = the matching input channel on a 4x6 grid (average pooled 2x2).
            outputs.append(H.make_tensor_value_info('cam', T.FLOAT, ['batch', 3, 4, 6]))
            nodes.append(H.make_node('AveragePool', ['img_tensor'], ['cam'], kernel_shape=[2, 2], strides=[2, 2]))
    elif task == 'segmentation':
        outputs = [H.make_tensor_value_info('output', T.FLOAT, ['batch', 3, 8, 12])]
        nodes = [H.make_node('Identity', ['img_tensor'], ['output'])]
    elif task == 'instance_segmentation':
        # Three objects in the 12x8 input: two that overlap (the more confident one keeps the shared pixels)
        # and one below the default confidence threshold. Masks are 4x4 probabilities over each box.
        inputs[0] = H.make_tensor_value_info('img_tensor', T.FLOAT, [1, 3, 8, 12])
        full = np.ones((4, 4), np.float32)
        left = np.zeros((4, 4), np.float32); left[:, :2] = 1
        values = [np.array([[0, 0, 6, 8], [4, 0, 12, 8], [0, 0, 12, 8]], np.float32), np.array([1, 2, 0], np.int64),
                  np.array([0.9, 0.8, 0.1], np.float32), np.stack([full, full, left])[:, None]]
        if empty:
            values = [v[:0] for v in values]
        if batched:
            values = [v[None] for v in values[:3]] + [values[3][:, 0][None]]
        names = ['boxes', 'labels', 'scores', 'masks']
        outputs = [H.make_tensor_value_info(n, T.INT64 if i == 1 else T.FLOAT, list(v.shape)) for i, (n, v) in enumerate(zip(names, values))]
        nodes = [H.make_node('Constant', [], [n], value=numpy_helper.from_array(v)) for n, v in zip(names, values)]
    else:
        inputs[0] = H.make_tensor_value_info('img_tensor', T.FLOAT, [1, 3, 8, 12])
        values = [np.array([[1, 2, 11, 7], [0, 0, 3, 4]], np.float32), np.array([1, 2], np.int64), np.array([0.9, 0.1], np.float32)]
        if empty:
            values = [v[:0] for v in values]
        if batched:
            values = [v[None] for v in values]
        names = ['boxes', 'labels', 'scores']
        outputs = [H.make_tensor_value_info(n, T.INT64 if i == 1 else T.FLOAT, list(v.shape)) for i, (n, v) in enumerate(zip(names, values))]
        nodes = [H.make_node('Constant', [], [n], value=numpy_helper.from_array(v)) for n, v in zip(names, values)]
    model = H.make_model(H.make_graph(nodes, 'sdk-fixture', inputs, outputs), opset_imports=[H.make_opsetid('', 17)], ir_version=8)
    def sig(items):
        return [dict(name=v.name, dtype=T.DataType.Name(v.type.tensor_type.elem_type).lower(),
                     shape=[d.dim_value if d.HasField('dim_value') else d.dim_param or None for d in v.type.tensor_type.shape.dim]) for v in items]
    metadata = {'dataset_type': task, 'preprocessing': {}, 'idx_to_class': {'0': 'red', '1': 'green', '2': 'blue'},
                'parameter_names': ['weight', 'height', 'length'] if parameters else [], 'num_params': 3 if parameters else 0}
    c = dict(schema_version=1, task=task, image_layout='NCHW', inputs=sig(inputs), outputs=sig(outputs),
             preprocessing=dict(location='outside_graph', color='RGB', scale=1/255, normalization=None,
                                resize=dict(mode='stretch', size=[8, 12], interpolation='bicubic', antialias=True)),
             output_semantics={'output': 'logits', 'class_axis': 1}, mask_policy=None, nms=None)
    if task in ('detection', 'instance_segmentation'):
        c['output_semantics'] = dict(boxes='xyxy', coordinate_space='input_image_pixels', labels='zero_based_class_id', scores='confidence')
        c['nms'] = 'not_applied' if batched else 'inside_graph'
    if task == 'instance_segmentation':
        c['output_semantics']['masks'] = 'box_probability'
    if activation_map:
        c['extensions'] = {'class_activation_map': {'output': 'cam', 'layout': 'NCHW', 'class_axis': 1,
                                                    'method': 'grad_cam', 'values': 'non_negative_unnormalized'}}
    if mutate:
        mutate(c, metadata)
    metadata['cureco_contract'] = c
    for k, v in metadata.items():
        m = model.metadata_props.add(); m.key = k; m.value = json.dumps(v)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


@pytest.fixture
def engine():
    with CurecoInference() as instance:
        yield instance


def test_classification_parameters(engine, tmp_path):
    assert engine.get_current_providers() == []
    assert 'CPUExecutionProvider' in engine.get_available_providers()
    engine.load_model(str(write_model(tmp_path/'params.onnx', parameters=True)), ['CPUExecutionProvider'])
    assert engine.model_inputs[0]['type'] == 'tensor(float)'
    result = engine.inference(Image.new('RGB', (24, 16), (255, 0, 0)), [0, 3, 0])
    assert result[0]['label'] == 'green'
    assert result[0]['confidence'] == pytest.approx(np.exp(3)/(np.exp(1)+np.exp(3)+1), abs=1e-6)
    # Every class is returned, highest confidence first.
    assert [r['label'] for r in result] == ['green', 'red', 'blue']
    assert [r['class_id'] for r in result] == [1, 0, 2]
    assert sum(r['confidence'] for r in result) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises((RuntimeError, ValueError)):
        engine.inference(Image.new('RGB', (12, 8)), [1])


@pytest.mark.parametrize('batched,empty', [(False, False), (True, False), (False, True), (True, True)])
def test_detection(engine, tmp_path, batched, empty):
    engine.load_model(str(write_model(tmp_path/'det.onnx', 'detection', batched, empty)), ['CPUExecutionProvider'])
    result = engine.inference(Image.new('RGB', (24, 16)), [])
    if empty:
        assert result == []
    else:
        assert len(result) == 1
        assert result[0]['class_id'] == 1
        assert result[0]['box'] == [2, 4, 22, 14]
        assert result[0]['confidence'] == pytest.approx(0.9)


def test_segmentation(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'seg.onnx', 'segmentation')), ['CPUExecutionProvider'])
    result = engine.inference(Image.new('RGB', (25, 17), (0, 255, 0)), [])
    assert result['mask'].shape == (17, 25)
    assert result['mask'].dtype == np.int32
    assert (result['mask'] == 1).all()


@pytest.mark.parametrize('batched', [False, True])
def test_instance_segmentation(engine, tmp_path, batched):
    engine.load_model(str(write_model(tmp_path/'inst.onnx', 'instance_segmentation', batched)), ['CPUExecutionProvider'])
    assert engine.model_type == 'instance_segmentation'
    result = engine.inference(Image.new('RGB', (24, 16)), [])
    assert result['task'] == 'instance_segmentation' and (result['width'], result['height']) == (24, 16)
    mask = result['mask']
    assert mask.shape == (16, 24) and mask.dtype == np.int32
    first, second = result['instances']
    assert (first['instance_id'], first['class_id'], first['label']) == (1, 1, 'green')
    assert first['box'] == [0, 0, 12, 16] and second['box'] == [8, 0, 24, 16]
    assert first['confidence'] == pytest.approx(0.9) and second['class_id'] == 2
    # Each box is resampled onto the 24x16 image; the more confident object keeps the shared columns 8..11.
    assert (mask[:, 1:11] == 1).all() and (mask[:, 13:23] == 2).all()
    assert first['area'] == int((mask == 1).sum()) and second['area'] == int((mask == 2).sum())
    assert result['confidence'][mask > 0].min() >= 0.5 and (result['confidence'][mask == 0] == 0).all()


def test_instance_segmentation_options(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'inst.onnx', 'instance_segmentation')), ['CPUExecutionProvider'])
    image = Image.new('RGB', (12, 8))
    # The low-confidence third object lies under the other two, so it has no pixels left and is dropped.
    low = engine.inference(image, confidence_threshold=0.05)
    assert [i['class_id'] for i in low['instances']] == [1, 2]
    one = engine.inference(image, max_detections=1)
    assert len(one['instances']) == 1 and (one['mask'] == 1).sum() == one['instances'][0]['area']
    strict = engine.inference(image, mask_threshold=0.99)
    loose = engine.inference(image, mask_threshold=0.01)
    assert strict['instances'][0]['area'] <= loose['instances'][0]['area']
    for bad in (0, 1, 'x'):
        with pytest.raises((RuntimeError, ValueError)):
            engine.inference(image, mask_threshold=bad)
    with pytest.raises((RuntimeError, ValueError)):
        engine.inference(image, tiling=True)
    batch = engine.inference_batch(np.zeros((2, 8, 12, 3), np.uint8))
    single = engine.inference(np.zeros((8, 12, 3), np.uint8))
    for got in batch:
        assert got['instances'] == single['instances']
        np.testing.assert_array_equal(got['mask'], single['mask'])


def test_instance_segmentation_empty(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'inst.onnx', 'instance_segmentation', empty=True)), ['CPUExecutionProvider'])
    result = engine.inference(Image.new('RGB', (5, 3)))
    assert result['instances'] == [] and (result['mask'] == 0).all()


@pytest.mark.parametrize('case', ['semantics', 'outputs', 'mask_rank'])
def test_invalid_instance_models_rejected(engine, tmp_path, case):
    def mutate(c, m):
        if case == 'semantics': c['output_semantics']['masks'] = 'image_probability'
        elif case == 'outputs': c['outputs'] = c['outputs'][:3]
        else: c['outputs'][3]['shape'] = c['outputs'][3]['shape'][1:]
    with pytest.raises((RuntimeError, ValueError)):
        engine.load_model(str(write_model(tmp_path/'bad.onnx', 'instance_segmentation', mutate=mutate)),
                          ['CPUExecutionProvider'])


def test_mask_threshold_rejected_for_other_tasks(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'seg.onnx', 'segmentation')), ['CPUExecutionProvider'])
    with pytest.raises((RuntimeError, ValueError)):
        engine.inference(Image.new('RGB', (12, 8)), mask_threshold=0.5)


def test_classification_activation_map(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'cam.onnx', activation_map=True)), ['CPUExecutionProvider'])
    assert [o['name'] for o in engine.model_outputs] == ['output', 'cam']
    image = np.zeros((16, 24, 3), np.uint8)
    image[:8, :12, 1] = 255          # green, top-left quarter
    image[8:, 12:, 1] = 128          # weaker green, bottom-right quarter
    result = engine.inference(image)
    assert result[0]['label'] == 'green'
    heat = result[0]['activation_map']
    assert heat.dtype == np.float32 and heat.shape == (4, 6)
    assert heat.max() == pytest.approx(1.0)
    # Bicubic resizing softens the quarter borders, so compare the quarters, not single cells.
    assert heat[:2, :3].mean() > 0.9
    assert heat[2:, 3:].mean() == pytest.approx(128 / 255, abs=0.06)
    assert heat[:2, 3:].mean() < 0.1 and heat[2:, :3].mean() < 0.1


def test_activation_map_of_a_requested_class(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'cam.onnx', activation_map=True)), ['CPUExecutionProvider'])
    image = np.zeros((16, 24, 3), np.uint8)
    image[:, :, 1] = 255             # green everywhere: the top class
    image[8:, :12, 2] = 200          # some blue in the bottom-left quarter
    top = engine.inference(image)
    assert top[0]['label'] == 'green'
    blue = engine.inference(image, activation_map_class=2)
    assert blue[0]['label'] == 'green'  # ranking is unchanged; only the map differs
    heat = blue[0]['activation_map']
    assert heat.max() == pytest.approx(1.0)
    assert heat[2:, :3].mean() > 0.9 and heat[:2, :].mean() < 0.1
    assert np.allclose(engine.inference(image, activation_map_class=1)[0]['activation_map'], top[0]['activation_map'])
    assert not engine.inference(image, activation_map_class=0)[0]['activation_map'].any()  # no red: all zero
    with pytest.raises(RuntimeError):
        engine.inference(image, activation_map_class=3)


def test_activation_map_class_requires_activation_maps(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'plain.onnx')), ['CPUExecutionProvider'])
    with pytest.raises(RuntimeError):
        engine.inference(Image.new('RGB', (12, 8)), activation_map_class=0)


def test_models_without_activation_map_return_none(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'plain.onnx')), ['CPUExecutionProvider'])
    assert 'activation_map' not in engine.inference(Image.new('RGB', (12, 8), (255, 0, 0)))[0]


@pytest.mark.parametrize('case', ['undeclared', 'wrong_name', 'layout'])
def test_activation_map_must_be_declared(engine, tmp_path, case):
    def mutate(c, m):
        if case == 'undeclared': del c['extensions']
        elif case == 'wrong_name': c['extensions']['class_activation_map']['output'] = 'heat'
        else: c['extensions']['class_activation_map']['layout'] = 'NHWC'
    with pytest.raises((RuntimeError, ValueError)):
        engine.load_model(str(write_model(tmp_path/'bad-cam.onnx', activation_map=True, mutate=mutate)),
                          ['CPUExecutionProvider'])


@pytest.mark.parametrize('case', ['layout', 'names', 'normalization', 'nms', 'mask'])
def test_invalid_models_rejected(engine, tmp_path, case):
    task = 'detection' if case == 'nms' else 'segmentation' if case == 'mask' else 'classification'
    def mutate(c, m):
        if case == 'layout': c['image_layout'] = 'NHWC'
        elif case == 'names': m['parameter_names'] = ['weight']; m['num_params'] = 2
        elif case == 'normalization': c['preprocessing']['normalization'] = {'mean': [0]*3, 'std': [1]*3}
        elif case == 'nms': c['nms'] = 'unknown'
        else: c['mask_policy'] = {'background_mode': 'auto', 'ignore_index': 255}
    with pytest.raises((RuntimeError, ValueError)):
        engine.load_model(str(write_model(tmp_path/'invalid.onnx', task, mutate=mutate)), ['CPUExecutionProvider'])


@pytest.mark.parametrize('size', [(12, 8), (3, 5), (65, 49), (31, 7)])
def test_native_reference_parity(tmp_path, size):
    path = write_model(tmp_path/'rgb.onnx')
    native = NativeInference(); native.load_model(path)
    pixels = np.random.default_rng(42).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    # Independent numerical oracle in tests only, not a shipped inference backend.
    resized = np.asarray(Image.fromarray(pixels).resize((12, 8), Image.Resampling.BICUBIC), dtype=np.float32)/255
    logits = resized.mean(axis=(0, 1))
    scores = np.exp(logits - logits.max()); scores /= scores.sum()
    a = [dict(label=['red','green','blue'][scores.argmax()], confidence=float(scores.max()))]
    b = native.inference(pixels)
    assert a[0]['label'] == b[0]['label']
    assert a[0]['confidence'] == pytest.approx(b[0]['confidence'], abs=1e-6)
    # BGR and gray input conversion also share the native implementation.
    assert native.inference(pixels[..., ::-1], color='BGR') == b
    gray = np.full((5, 3), 128, np.uint8)
    assert native.inference(gray, color='GRAY')[0]['confidence'] == pytest.approx(1/3)
    native.close()
    with pytest.raises(RuntimeError): native.inference(pixels)


def test_native_mask_parity(tmp_path):
    path = write_model(tmp_path/'mask.onnx', 'segmentation')
    with NativeInference() as native:
        native.load_model(path)
        image = Image.fromarray(np.random.default_rng(42).integers(0,256,(31,49,3),dtype=np.uint8))
        expected = np.asarray(image.resize((12,8), Image.Resampling.BICUBIC)).argmax(axis=2)
        ys = ((2*np.arange(31)+1)*8)//(2*31)
        xs = ((2*np.arange(49)+1)*12)//(2*49)
        np.testing.assert_array_equal(expected[ys[:,None],xs[None,:]], native.inference(image)['mask'])


@pytest.mark.parametrize('task', ['classification', 'detection', 'segmentation', 'instance_segmentation'])
def test_c_cpp_dotnet(tmp_path, task):
    folder = os.environ.get('CURECO_EXAMPLES_DIR')
    if not folder: pytest.skip('Compiled examples not configured')
    model = write_model(tmp_path/f'{task}.onnx', task)
    suffix = '.exe' if os.name == 'nt' else ''
    image = Image.new('RGB', (2, 2), (255, 0, 0))
    raw = tmp_path/'image.rgb'
    raw.write_bytes(image.tobytes())
    arguments = [str(model), str(raw), '2', '2']
    commands = [[str(Path(folder)/(name+suffix)), *arguments] for name in ('cureco_c_example','cureco_cpp_example')]
    dotnet = os.environ.get('CURECO_DOTNET_SMOKE')
    if dotnet: commands.append(['dotnet', dotnet, *arguments])
    results = [json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout) for cmd in commands]
    assert all(r == results[0] for r in results)
    assert results[0]['task'] == task

def test_native_errors_and_failed_reload(tmp_path):
    import ctypes as ct
    path = write_model(tmp_path/'valid.onnx')
    with NativeInference() as native:
        native.load_model(path)
        with pytest.raises(RuntimeError, match='Unavailable provider'):
            native.load_model(path, providers=['NonexistentExecutionProvider'])
        assert native.inference(Image.new('RGB', (2,2), (255,0,0)))[0]['label'] == 'red'
        result = ct.c_void_p(123)
        pixels = (ct.c_uint8*1)(0)
        code = native._lib.ci_run(native._handle, pixels, 1, 2, 2, 6, 0, None, 0, 0.25, ct.byref(result))
        assert code != 0 and not result.value
        assert b'buffer too small' in native._lib.ci_last_error()
        for threshold in [-1, float('nan'), 2]:
            with pytest.raises(RuntimeError):
                native.inference(Image.new('RGB', (2,2)), confidence_threshold=threshold)


def test_symbolic_contract_dimensions_accept_resolved_shapes(engine, tmp_path):
    # Declared symbolic dimensions match whatever ONNX Runtime resolves them to.
    def symbolic(c, m):
        c['outputs'][0]['shape'] = ['num_detections', 4]
        c['outputs'][1]['shape'] = ['num_detections']
        c['outputs'][2]['shape'] = [None]
    engine.load_model(str(write_model(tmp_path/'sym.onnx', 'detection', mutate=symbolic)), ['CPUExecutionProvider'])
    assert engine.inference(Image.new('RGB', (24, 16)))[0]['class_id'] == 1
    def fixed(c, m):
        c['outputs'][0]['shape'] = [3, 4]
    with pytest.raises(RuntimeError, match='signature'):
        engine.load_model(str(write_model(tmp_path/'fixed.onnx', 'detection', mutate=fixed)), ['CPUExecutionProvider'])


def test_automatic_provider_selection(tmp_path):
    path = write_model(tmp_path/'auto.onnx')
    with NativeInference() as native:
        native.load_model(path)
        info = native.model_info
        assert info['provider_selection'] == 'auto'
        providers = native.get_current_providers()
        assert providers and providers[-1] == 'CPUExecutionProvider'
        assert set(providers) <= set(native.get_available_providers())
        native.load_model(path, providers='auto')
        assert native.inference(Image.new('RGB', (2, 2), (255, 0, 0)))[0]['label'] == 'red'
        native.load_model(path, ['CPUExecutionProvider'])
        assert native.get_current_providers() == ['CPUExecutionProvider']
        assert native.model_info['provider_selection'] == 'explicit'
        with pytest.raises(RuntimeError, match='auto'):
            native.load_model(path, providers='fastest')
        if native.get_available_providers() == ['CPUExecutionProvider']:
            with pytest.raises(RuntimeError, match='CPU fallback is disabled'):
                native.load_model(path, allow_cpu_fallback=False)


def test_named_native_parameters(tmp_path):
    with NativeInference() as native:
        native.load_model(write_model(tmp_path/'named.onnx', parameters=True))
        image = Image.new('RGB', (2, 2), (255, 0, 0))
        expected = native.inference(image, [0, 3, 0])
        assert native.inference(image, {'length': 0, 'weight': 0, 'height': 3}) == expected
        with pytest.raises(ValueError, match='names'):
            native.inference(image, {'weight': 0})


def write_sliced_detector(path, size=8, threshold=0.5):
    """Detector that reports one box around the bright pixels of its input window.

    Small bright spots vanish when a large image is shrunk to the model size but survive
    when the image is cut into model-sized windows.
    """
    inputs = [H.make_tensor_value_info('img_tensor', T.FLOAT, [1, 3, size, size])]
    names = ['boxes', 'labels', 'scores']
    outputs = [H.make_tensor_value_info('boxes', T.FLOAT, [1, 4]),
               H.make_tensor_value_info('labels', T.INT64, [1]),
               H.make_tensor_value_info('scores', T.FLOAT, [1])]
    const = lambda n, v: H.make_node('Constant', [], [n], value=numpy_helper.from_array(np.asarray(v)))
    nodes = [
        H.make_node('ReduceMax', ['img_tensor'], ['peak'], axes=[1, 2, 3], keepdims=0),
        const('half', np.array(threshold, np.float32)),
        H.make_node('Greater', ['peak', 'half'], ['hit']),
        H.make_node('Cast', ['hit'], ['hitf'], to=T.FLOAT),
        H.make_node('Mul', ['peak', 'hitf'], ['score1']),
        const('one', np.array([1], np.int64)),
        H.make_node('Reshape', ['score1', 'one'], ['scores']),
        const('labels', np.array([0], np.int64)),
        const('boxes', np.array([[0, 0, size, size]], np.float32)),
    ]
    model = H.make_model(H.make_graph(nodes, 'sliced', inputs, outputs), opset_imports=[H.make_opsetid('', 17)], ir_version=8)
    def sig(items):
        return [dict(name=v.name, dtype=T.DataType.Name(v.type.tensor_type.elem_type).lower(),
                     shape=[d.dim_value if d.HasField('dim_value') else d.dim_param or None for d in v.type.tensor_type.shape.dim]) for v in items]
    c = dict(schema_version=1, task='detection', image_layout='NCHW', inputs=sig(inputs), outputs=sig(outputs),
             preprocessing=dict(location='outside_graph', color='RGB', scale=1/255, normalization=None,
                                resize=dict(mode='stretch', size=[size, size], interpolation='bicubic', antialias=True)),
             output_semantics=dict(boxes='xyxy', coordinate_space='input_image_pixels', labels='zero_based_class_id', scores='confidence'),
             mask_policy=None, nms='inside_graph')
    metadata = {'dataset_type': 'detection', 'preprocessing': {}, 'idx_to_class': {'0': 'spot'}, 'cureco_contract': c}
    for k, v in metadata.items():
        m = model.metadata_props.add(); m.key = k; m.value = json.dumps(v)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def test_tiled_detection_finds_small_objects(engine, tmp_path):
    engine.load_model(str(write_sliced_detector(tmp_path/'spot.onnx')))
    image = np.zeros((64, 64, 3), np.uint8)
    image[41, 21] = 255  # one bright pixel; lost when 64x64 is shrunk to 8x8
    assert engine.inference(image) == []
    found = engine.inference(image, tiling={'overlap': 0})
    assert len(found) == 1
    assert found[0]['label'] == 'spot'
    x1, y1, x2, y2 = found[0]['box']
    assert x1 <= 21 < x2 and y1 <= 41 < y2 and x2 - x1 == 8 and y2 - y1 == 8
    # Overlapping windows see the same spot several times; merging keeps one box.
    merged = engine.inference(image, tiling={'tile_width': 8, 'tile_height': 8, 'overlap': 0.5},
                              merge={'threshold': 0.2})
    assert len(merged) == 1
    unmerged = engine.inference(image, tiling={'overlap': 0.5}, merge={'metric': 'iou', 'threshold': 1.0})
    assert len(unmerged) > 1
    assert engine.inference(image, tiling={'overlap': 0.5}, merge={'metric': 'iou', 'threshold': 1.0},
                            max_detections=1) == unmerged[:1]


def test_tiling_window_layout(engine, tmp_path):
    engine.load_model(str(write_sliced_detector(tmp_path/'spot.onnx', threshold=-1)))
    image = np.zeros((20, 30, 3), np.uint8)
    boxes = engine.inference(image, confidence_threshold=0, tiling={'overlap': 0, 'include_full_image': False},
                             merge={'metric': 'iou', 'threshold': 1.0})
    starts = sorted((b['box'][0], b['box'][1]) for b in boxes)
    # Last window is aligned to the far edge: x 0,8,16,22 and y 0,8,12.
    assert starts == sorted((x, y) for x in (0, 8, 16, 22) for y in (0, 8, 12))
    assert all(b['box'][2] - b['box'][0] == 8 and b['box'][3] - b['box'][1] == 8 for b in boxes)
    # An image no larger than one window is processed once.
    assert len(engine.inference(np.zeros((6, 5, 3), np.uint8), confidence_threshold=0, tiling=True)) == 1


@pytest.mark.parametrize('options', [
    {'tiling': {'overlap': 0.95}}, {'tiling': {'tile_width': 0}}, {'tiling': {'unknown': 1}},
    {'merge': {'metric': 'area'}}, {'merge': {'threshold': 0}}, {'max_detections': -1}, {'unknown': 1}])
def test_invalid_run_options(tmp_path, options):
    import ctypes as ct
    with NativeInference() as native:
        native.load_model(write_sliced_detector(tmp_path/'spot.onnx'))
        pixels = (ct.c_uint8 * 48)()
        result = ct.c_void_p(1)
        code = native._lib.ci_run_with_options(native._handle, pixels, 48, 4, 4, 12, 0, None, 0,
                                               json.dumps(options).encode(), ct.byref(result))
        assert code != 0 and not result.value


def test_nonfinite_detection_score_is_reported(tmp_path):
    path = write_model(tmp_path/'det.onnx', 'detection')
    data = path.read_bytes()
    marker = np.array([0.9, 0.1], np.float32).tobytes()
    path.write_bytes(data.replace(marker, np.array([np.nan, 0.1], np.float32).tobytes(), 1))
    with NativeInference() as native:
        native.load_model(path)
        with pytest.raises(RuntimeError, match='Non-finite score'):
            native.inference(Image.new('RGB', (24, 16)))


def test_contract_tiling_extension_sets_default_window(engine, tmp_path):
    def mutate(c, m):
        c['extensions'] = {'tiling': {'tile_width': 12, 'tile_height': 8}}
    engine.load_model(str(write_model(tmp_path/'seg.onnx', 'segmentation', mutate=mutate)))
    result = engine.inference(np.zeros((16, 24, 3), np.uint8), tiling={'overlap': 0})
    assert result['tiles'] == 4
    def broken(c, m):
        c['extensions'] = {'tiling': {'tile_width': 0, 'tile_height': 8}}
    with pytest.raises(RuntimeError, match='tiling extension'):
        engine.load_model(str(write_model(tmp_path/'bad.onnx', 'segmentation', mutate=broken)))


def test_tiling_rejected_for_classification(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'cls.onnx')))
    with pytest.raises(RuntimeError, match='Tiling'):
        engine.inference(Image.new('RGB', (24, 16)), tiling=True)


def test_segmentation_confidence_and_tiling(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'seg.onnx', 'segmentation')))
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    plain = engine.inference(image)
    assert plain['confidence'].shape == plain['mask'].shape and plain['confidence'].dtype == np.float32
    assert ((plain['confidence'] > 1/3 - 1e-6) & (plain['confidence'] <= 1)).all()
    flat = np.zeros((40, 60, 3), np.uint8); flat[..., 2] = 200
    tiled = engine.inference(flat, tiling={'tile_width': 24, 'tile_height': 16, 'overlap': 0.25})
    assert tiled['tiles'] > 1
    assert (tiled['mask'] == 2).all()
    expected = np.exp(200/255) / (np.exp(200/255) + 2)
    np.testing.assert_allclose(tiled['confidence'], expected, atol=1e-5)
    # Windows of exactly the model size and no overlap reproduce per-window inference.
    exact = engine.inference(image[:16, :24], tiling={'tile_width': 12, 'tile_height': 8, 'overlap': 0})
    quarter = engine.inference(image[:8, :12])
    np.testing.assert_array_equal(exact['mask'][:8, :12], quarter['mask'])
    np.testing.assert_allclose(exact['confidence'][:8, :12], quarter['confidence'], atol=1e-6)


def write_feature_model(path, layout='NPC', batch='batch', mutate=None):
    """Feature model. NPC: 4x4 average pooling of the 8x12 input gives a 2x3 grid of RGB vectors [B,6,3].
    NC: the mean colour of the image, one RGB vector per image [B,3]."""
    inputs = [H.make_tensor_value_info('img_tensor', T.FLOAT, [batch, 3, 8, 12])]
    const = lambda n, v: H.make_node('Constant', [], [n], value=numpy_helper.from_array(np.asarray(v)))
    if layout == 'NPC':
        shape = [batch, 6, 3]
        nodes = [H.make_node('AveragePool', ['img_tensor'], ['pooled'], kernel_shape=[4, 4], strides=[4, 4]),
                 const('flat', np.array([0, 3, 6], np.int64)),
                 H.make_node('Reshape', ['pooled', 'flat'], ['grid']),
                 H.make_node('Transpose', ['grid'], ['features'], perm=[0, 2, 1])]
        semantics = dict(features='embeddings', layout='NPC', grid=[2, 3])
    else:
        shape = [batch, 3]
        nodes = [H.make_node('ReduceMean', ['img_tensor'], ['features'], axes=[2, 3], keepdims=0)]
        semantics = dict(features='embeddings', layout='NC')
    outputs = [H.make_tensor_value_info('features', T.FLOAT, shape)]
    model = H.make_model(H.make_graph(nodes, 'features', inputs, outputs), opset_imports=[H.make_opsetid('', 17)], ir_version=8)
    c = dict(schema_version=1, task='features', image_layout='NCHW',
             inputs=[dict(name='img_tensor', dtype='float', shape=[batch, 3, 8, 12])],
             outputs=[dict(name='features', dtype='float', shape=shape)],
             preprocessing=dict(location='outside_graph', color='RGB', scale=1/255, normalization=None,
                                resize=dict(mode='stretch', size=[8, 12], interpolation='bicubic', antialias=True)),
             output_semantics=semantics)
    metadata = {'dataset_type': 'features'}
    if mutate:
        mutate(c, metadata)
    metadata['cureco_contract'] = c
    for k, v in metadata.items():
        m = model.metadata_props.add(); m.key = k; m.value = json.dumps(v)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def pooled_patches(images):
    """Test oracle: images already at the model size, so the SDK resize is an identity."""
    x = images.astype(np.float32) / 255
    return x.reshape(len(x), 2, 4, 3, 4, 3).mean(axis=(2, 4)).reshape(len(x), 6, 3)


def test_grid_features_batch(engine, tmp_path):
    engine.load_model(str(write_feature_model(tmp_path/'grid.onnx')), ['CPUExecutionProvider'])
    assert engine.model_type == 'features'
    images = np.random.default_rng(3).integers(0, 256, (5, 8, 12, 3), dtype=np.uint8)
    features = engine.extract_features(images)
    assert features.dtype == np.float32 and features.shape == (5, 6, 3)
    np.testing.assert_allclose(features, pooled_patches(images), atol=1e-6)
    # Colour conversion, a list of images and a batch of one give the same vectors.
    np.testing.assert_array_equal(engine.extract_features(images[..., ::-1], color='BGR'), features)
    np.testing.assert_array_equal(engine.extract_features(list(images[:2])), features[:2])
    single = engine.inference(images[1])
    assert single['task'] == 'features' and single['layout'] == 'NPC'
    assert single['shape'] == [6, 3] and single['grid'] == [2, 3]
    np.testing.assert_array_equal(single['features'], features[1])
    listed = engine.inference_batch(images)
    assert len(listed) == 5 and listed[1]['grid'] == [2, 3]
    np.testing.assert_array_equal(listed[4]['features'], features[4])
    gray = images[..., 0]
    expected = pooled_patches(np.repeat(gray[..., None], 3, axis=3))
    np.testing.assert_allclose(engine.extract_features(gray, color='GRAY'), expected, atol=1e-6)


def test_one_feature_vector_per_image(engine, tmp_path):
    engine.load_model(str(write_feature_model(tmp_path/'vector.onnx', layout='NC')))
    images = np.random.default_rng(6).integers(0, 256, (4, 8, 12, 3), dtype=np.uint8)
    features = engine.extract_features(images)
    assert features.shape == (4, 3)
    np.testing.assert_allclose(features, images.astype(np.float32).mean(axis=(1, 2)) / 255, atol=1e-6)
    single = engine.inference(images[2])
    assert single['layout'] == 'NC' and single['shape'] == [3] and 'grid' not in single
    np.testing.assert_allclose(single['features'], features[2], atol=1e-6)   # batch sums may round differently


def test_features_resize_other_sizes(engine, tmp_path):
    engine.load_model(str(write_feature_model(tmp_path/'grid.onnx')))
    image = np.random.default_rng(4).integers(0, 256, (16, 24, 3), dtype=np.uint8)
    resized = np.asarray(Image.fromarray(image).resize((12, 8), Image.Resampling.BICUBIC))
    np.testing.assert_allclose(engine.extract_features(image[None])[0], pooled_patches(resized[None])[0], atol=1e-6)


def test_batch_buffer_with_strides(tmp_path):
    import ctypes as ct
    with NativeInference() as native:
        native.load_model(write_feature_model(tmp_path/'grid.onnx'))
        # Two 12x8 images inside rows of 16 pixels, with a gap of two rows between images.
        buffer = np.random.default_rng(5).integers(0, 256, (2, 10, 16, 3), dtype=np.uint8)
        result = ct.c_void_p()
        code = native._lib.ci_run_batch(native._handle, buffer.ctypes.data, buffer.nbytes, 12, 8, 16 * 3, 0, 2,
                                        10 * 16 * 3, None, 0, None, ct.byref(result))
        assert code == 0, native._lib.ci_last_error()
        try:
            got = native._tensor(result, json.loads(native._lib.ci_result_json(result))['shape'])
        finally:
            native._lib.ci_result_destroy(result)
        np.testing.assert_allclose(got, pooled_patches(np.ascontiguousarray(buffer[:, :8, :12])), atol=1e-6)
        for count, image_stride, nbytes in [(2, 10 * 16 * 3, 10 * 16 * 3 + 7 * 16 * 3 + 12 * 3 - 1), (2, 100, buffer.nbytes),
                                            (0, 0, buffer.nbytes), (5000, 0, buffer.nbytes)]:
            result = ct.c_void_p(1)
            code = native._lib.ci_run_batch(native._handle, buffer.ctypes.data, nbytes, 12, 8, 16 * 3, 0, count,
                                            image_stride, None, 0, None, ct.byref(result))
            assert code != 0 and not result.value
        result = ct.c_void_p(1)
        assert native._lib.ci_run_batch(native._handle, buffer.ctypes.data, buffer.nbytes, 12, 8, 16 * 3, 0, 1, 0,
                                        None, 0, b'{"unknown": 1}', ct.byref(result)) != 0


def test_fixed_batch_feature_model_runs_each_image(engine, tmp_path):
    engine.load_model(str(write_feature_model(tmp_path/'one.onnx', batch=1)))
    images = np.random.default_rng(7).integers(0, 256, (3, 8, 12, 3), dtype=np.uint8)
    np.testing.assert_allclose(engine.extract_features(images), pooled_patches(images), atol=1e-6)


def test_batch_classification_matches_single_runs(engine, tmp_path):
    engine.load_model(str(write_model(tmp_path/'params.onnx', parameters=True)))
    images = np.random.default_rng(8).integers(0, 256, (3, 16, 24, 3), dtype=np.uint8)
    params = [[0, 3, 0], [1, 0, 0], {'weight': 0, 'height': 0, 'length': 2}]
    batch = engine.inference_batch(images, params)
    assert batch == [engine.inference(image, p) for image, p in zip(images, params)]
    with pytest.raises(ValueError, match='one parameter vector per image'):
        engine.inference_batch(images, params[:2])
    with pytest.raises(RuntimeError, match='features'):
        engine.extract_features(images)
    engine.load_model(str(write_model(tmp_path/'cam.onnx', activation_map=True)))
    batch = engine.inference_batch(images, activation_map_class=2)
    for got, image in zip(batch, images):
        expected = engine.inference(image, activation_map_class=2)
        np.testing.assert_array_equal(got[0]['activation_map'], expected[0]['activation_map'])


def test_batch_detection_and_segmentation_match_single_runs(engine, tmp_path):
    engine.load_model(str(write_sliced_detector(tmp_path/'spot.onnx')))
    images = np.zeros((3, 64, 64, 3), np.uint8)
    images[0, 41, 21] = 255
    images[2, 5, 60] = 255
    options = dict(tiling={'overlap': 0}, max_detections=5)
    assert engine.inference_batch(images, **options) == [engine.inference(i, **options) for i in images]
    engine.load_model(str(write_model(tmp_path/'seg.onnx', 'segmentation')))
    images = np.random.default_rng(9).integers(0, 256, (2, 17, 25, 3), dtype=np.uint8)
    for got, image in zip(engine.inference_batch(images, tiling=True), images):
        expected = engine.inference(image, tiling=True)
        np.testing.assert_array_equal(got['mask'], expected['mask'])
        np.testing.assert_array_equal(got['confidence'], expected['confidence'])
        assert got['task'] == 'segmentation' and got['tiles'] == expected['tiles']


@pytest.mark.parametrize('case', ['layout', 'meaning', 'grid', 'grid_on_vectors', 'rank', 'unknown', 'no_contract'])
def test_invalid_feature_models_rejected(engine, tmp_path, case):
    layout = 'NC' if case in ('grid_on_vectors', 'rank') else 'NPC'
    def mutate(c, m):
        semantics = c['output_semantics']
        if case == 'layout': semantics['layout'] = 'NCP'
        elif case == 'meaning': semantics['features'] = 'logits'
        elif case == 'grid': semantics['grid'] = [2, 2]
        elif case == 'grid_on_vectors': semantics['grid'] = [1, 1]
        elif case == 'rank': semantics['layout'] = 'NPC'
        elif case == 'unknown': semantics['scale'] = 1
    if case == 'no_contract':
        path = write_feature_model(tmp_path/'bad.onnx')
        model = onnx.load(path)
        del model.metadata_props[:]
        m = model.metadata_props.add(); m.key = 'dataset_type'; m.value = json.dumps('features')
        onnx.save(model, path)
    else:
        path = write_feature_model(tmp_path/'bad.onnx', layout=layout, mutate=mutate)
    with pytest.raises((RuntimeError, ValueError)):
        engine.load_model(str(path))


def write_anomaly_model(path, scale=0.5, stride=4, top_k=3, threshold=0.5, batch='batch', mutate=None):
    """Anomaly model over 8x8 tiles: the patch distance of each 4x4 cell is its mean brightness
    (0..1), giving a 2x2 grid per tile [B,2,2]."""
    inputs = [H.make_tensor_value_info('img_tensor', T.FLOAT, [batch, 3, 8, 8])]
    const = lambda n, v: H.make_node('Constant', [], [n], value=numpy_helper.from_array(np.asarray(v)))
    nodes = [H.make_node('ReduceMean', ['img_tensor'], ['gray'], axes=[1], keepdims=1),
             H.make_node('AveragePool', ['gray'], ['cells'], kernel_shape=[4, 4], strides=[4, 4]),
             const('shape', np.array([0, 2, 2], np.int64)),
             H.make_node('Reshape', ['cells', 'shape'], ['anomaly_map'])]
    outputs = [H.make_tensor_value_info('anomaly_map', T.FLOAT, [batch, 2, 2])]
    model = H.make_model(H.make_graph(nodes, 'anomaly', inputs, outputs), opset_imports=[H.make_opsetid('', 17)],
                         ir_version=8)
    c = dict(schema_version=1, task='anomaly', image_layout='NCHW',
             inputs=[dict(name='img_tensor', dtype='float', shape=[batch, 3, 8, 8])],
             outputs=[dict(name='anomaly_map', dtype='float', shape=[batch, 2, 2])],
             preprocessing=dict(location='outside_graph', color='RGB', scale=1/255, normalization=None,
                                resize=dict(mode='stretch', size=[8, 8], interpolation='bicubic', antialias=True)),
             output_semantics=dict(anomaly_map='patch_distance', grid=[2, 2]),
             extensions=dict(anomaly_scan=dict(image_scale=scale, tile_stride=stride, score='top_k_mean',
                                               top_k=top_k, threshold=threshold)))
    metadata = {'dataset_type': 'anomaly'}
    if mutate:
        mutate(c, metadata)
    metadata['cureco_contract'] = c
    for k, v in metadata.items():
        m = model.metadata_props.add(); m.key = k; m.value = json.dumps(v)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def anomaly_oracle(image, scale, stride, top_k, threshold, tile=8, grid=2):
    """Independent reference of the documented scan: area shrink, tiles, top-k mean, averaged map."""
    h, w = image.shape[:2]
    if scale != 1:
        k = round(1 / scale)
        sh, sw = h // k, w // k
        blocks = image[:sh * k, :sw * k].astype(np.int64).reshape(sh, k, sw, k, 3).sum(axis=(1, 3))
        image = ((blocks + k * k // 2) // (k * k)).astype(np.uint8)
    h, w = image.shape[:2]
    def starts(n):
        s = list(range(0, n - tile + 1, stride))
        return s if s[-1] == n - tile else s + [n - tile]
    xs, ys = starts(w), starts(h)
    gray = image.astype(np.float32).mean(axis=2) / 255
    maps = [gray[y:y + tile, x:x + tile].reshape(grid, tile // grid, grid, tile // grid).mean(axis=(1, 3))
            for y in ys for x in xs]
    flat = np.sort(np.concatenate([m.ravel() for m in maps]))
    score = float(flat[-top_k:].mean())
    # bilinear 2 -> 8 with pixel centers aligned, clamped at the edges
    pos = np.clip((np.arange(tile) + 0.5) * grid / tile - 0.5, 0, grid - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, grid - 1); f = pos - i0
    acc = np.zeros((h, w), np.float64); cnt = np.zeros((h, w))
    for (y, x), m in zip([(y, x) for y in ys for x in xs], maps):
        rows = m[i0] * (1 - f)[:, None] + m[i1] * f[:, None]
        up = rows[:, i0] * (1 - f)[None, :] + rows[:, i1] * f[None, :]
        acc[y:y + tile, x:x + tile] += up; cnt[y:y + tile, x:x + tile] += 1
    dense = acc / np.maximum(cnt, 1)
    lo, hi = float(np.median(dense)), max(float(dense.max()), threshold)
    return score, np.clip((dense - lo) / max(hi - lo, 1e-6), 0, 1), len(maps)


def test_anomaly_scan_matches_reference(engine, tmp_path):
    engine.load_model(str(write_anomaly_model(tmp_path/'anomaly.onnx')), ['CPUExecutionProvider'])
    assert engine.model_type == 'anomaly'
    rng = np.random.default_rng(3)
    image = rng.integers(20, 60, (40, 52, 3), dtype=np.uint8)
    image[10:18, 30:40] = 250                                   # one bright (anomalous) spot
    result = engine.inference(image)
    score, heat, tiles = anomaly_oracle(image, 0.5, 4, 3, 0.5)
    assert result['task'] == 'anomaly' and result['tiles'] == tiles
    assert result['score'] == pytest.approx(score, abs=1e-6) and result['threshold'] == 0.5
    assert result['anomalous'] is (score >= 0.5)
    assert result['anomaly_map'].dtype == np.float32 and result['anomaly_map'].shape == (20, 26)
    np.testing.assert_allclose(result['anomaly_map'], heat, atol=1e-5)
    assert np.unravel_index(result['anomaly_map'].argmax(), heat.shape)[1] >= 14   # the spot is on the right
    # BGR and GRAY give the same scan as the equivalent RGB image
    bgr = engine.inference(np.ascontiguousarray(image[..., ::-1]), color='BGR')
    assert bgr['score'] == pytest.approx(result['score'], abs=1e-7)
    gray = image[..., 0]
    expected, _, _ = anomaly_oracle(np.repeat(gray[..., None], 3, axis=2), 0.5, 4, 3, 0.5)
    assert engine.inference(gray, color='GRAY')['score'] == pytest.approx(expected, abs=1e-6)


def test_anomaly_threshold_option_and_batch(engine, tmp_path):
    engine.load_model(str(write_anomaly_model(tmp_path/'anomaly.onnx', scale=1.0, threshold=0.9)))
    calm = np.full((16, 24, 3), 40, np.uint8)
    spot = calm.copy(); spot[4:6, 4:6] = 255                         # one cell averages to 0.37
    assert engine.inference(spot)['anomalous'] is False             # below the stored threshold 0.9
    judged = engine.inference(spot, anomaly_threshold=0.3)
    assert judged['anomalous'] is True and judged['threshold'] == 0.3
    flat = engine.inference(calm)
    assert flat['anomalous'] is False and float(flat['anomaly_map'].max()) == 0.0   # no hot spot on a flat image
    both = engine.inference_batch(np.stack([calm, spot]))
    assert [b['score'] for b in both] == pytest.approx([flat['score'], engine.inference(spot)['score']], abs=1e-7)
    np.testing.assert_array_equal(both[1]['anomaly_map'], engine.inference(spot)['anomaly_map'])
    with pytest.raises(RuntimeError, match='smaller than one model tile'):
        engine.inference(np.zeros((6, 30, 3), np.uint8))


def test_anomaly_area_resize_other_factors(engine, tmp_path):
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, (37, 45, 3), dtype=np.uint8)
    # A fixed-batch model sees one tile per run; results are the same.
    engine.load_model(str(write_anomaly_model(tmp_path/'anomaly.onnx', scale=0.75, stride=3, batch=1)))
    got = engine.inference(image)
    small = cv2.resize(image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    score, heat, _ = anomaly_oracle(small, 1, 3, 3, 0.5)
    assert got['anomaly_map'].shape == small.shape[:2]
    assert got['score'] == pytest.approx(score, abs=1.5 / 255)    # within one grey level of OpenCV's rounding


@pytest.mark.parametrize('case', ['semantics', 'grid', 'no_scan', 'scale', 'stride', 'top_k', 'threshold', 'score',
                                  'unknown', 'output', 'no_contract'])
def test_invalid_anomaly_models_rejected(engine, tmp_path, case):
    def mutate(c, m):
        scan = c['extensions']['anomaly_scan']
        if case == 'semantics': c['output_semantics']['anomaly_map'] = 'embeddings'
        elif case == 'grid': c['output_semantics']['grid'] = [3, 2]
        elif case == 'no_scan': del c['extensions']
        elif case == 'scale': scan['image_scale'] = 1.5
        elif case == 'stride': scan['tile_stride'] = 9
        elif case == 'top_k': scan['top_k'] = 0
        elif case == 'threshold': scan['threshold'] = 0
        elif case == 'score': scan['score'] = 'max'
        elif case == 'unknown': scan['color'] = True
        elif case == 'output': c['outputs'][0]['name'] = 'features'
    path = write_anomaly_model(tmp_path/'bad.onnx', mutate=None if case == 'no_contract' else mutate)
    if case == 'no_contract':
        model = onnx.load(path)
        del model.metadata_props[:]
        m = model.metadata_props.add(); m.key = 'dataset_type'; m.value = json.dumps('anomaly')
        onnx.save(model, path)
    with pytest.raises((RuntimeError, ValueError)):
        engine.load_model(str(path))
    with pytest.raises(RuntimeError, match='anomaly_threshold'):
        engine.load_model(str(write_feature_model(tmp_path/'grid.onnx')))
        engine.inference(np.zeros((8, 12, 3), np.uint8), anomaly_threshold=1.0)


if __name__ == '__main__':
    import sys
    directory = Path(sys.argv[1]); directory.mkdir(parents=True, exist_ok=True)
    for task in ['classification', 'detection', 'segmentation', 'instance_segmentation']:
        write_model(directory/f'{task}.onnx', task)
    write_model(directory/'parameters.onnx', parameters=True)
    image = Image.new('RGB', (2, 2), (255, 0, 0))
    image.save(directory/'image.png')
    (directory/'image.rgb').write_bytes(image.tobytes())
