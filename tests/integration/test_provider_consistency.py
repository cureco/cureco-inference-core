"""Results must not depend on the execution provider, the run, batching or a whole-image window.

The CPU provider is the reference. Every other configuration is compared with it, for every task:
"auto" provider selection and each available accelerated provider requested explicitly (with CPU for
unsupported operators). With only the CPU provider available, "auto" is still compared with explicit CPU.

A provider that is listed by ONNX Runtime but cannot create a session (no device, missing driver or
libraries) is reported, not failed, unless it is named in CURECO_REQUIRE_PROVIDERS (comma separated).
A provider that loads and gives results outside the tolerances below fails the test.

The compared providers are printed at the end of the pytest run and, on GitHub Actions, added to the
job summary.
"""
from dataclasses import dataclass
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('onnx')
from cureco_inference_core import CurecoInference
from test_sdk import write_anomaly_model, write_feature_model, write_model, write_sliced_detector

CPU = 'CPUExecutionProvider'


@dataclass(frozen=True)
class Tolerance:
    score: float      # class confidences, detection scores, anomaly scores, feature values
    heat: float       # 0..1 maps: activation maps, anomaly maps, per-pixel confidence
    box: float        # box coordinates, in pixels of the original image
    mask: float       # least fraction of pixels with the same class or instance


# Accelerators may reorder floating point sums or use fused kernels; scores in 0..1 then differ in
# the last few digits. A pixel exactly on a class boundary may flip, so masks need not agree to 100 %.
PROVIDER = Tolerance(score=1e-4, heat=2e-3, box=1.0, mask=0.999)
# Batching and a single whole-image window take other code paths, but on one provider the
# arithmetic is the same apart from batched sums in feature models.
SAME_PROVIDER = Tolerance(score=1e-5, heat=1e-5, box=1e-3, mask=1.0)
EXACT = Tolerance(score=0, heat=0, box=0, mask=1.0)

# Provider name -> what happened: 'compared' or the load error. Filled while the tests run.
REPORT = {}


def required_providers():
    return {p.strip() for p in os.environ.get('CURECO_REQUIRE_PROVIDERS', '').split(',') if p.strip()}


def configurations(available):
    """(name, providers) of every configuration compared with explicit CPU."""
    return [('auto', 'auto')] + [(p, [p, CPU]) for p in available if p != CPU]


# --- result comparison -------------------------------------------------------------------------

def close(a, b, atol, what):
    assert abs(a - b) <= atol, f'{what}: {a} vs {b} (tolerance {atol})'


def compare_maps(a, b, atol, what):
    assert a.shape == b.shape, f'{what}: shape {a.shape} vs {b.shape}'
    if a.size:
        diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        assert diff <= atol, f'{what}: max difference {diff:.3g} (tolerance {atol})'


def compare_masks(a, b, tol, what):
    assert a.shape == b.shape, f'{what}: shape {a.shape} vs {b.shape}'
    agreement = float((a == b).mean()) if a.size else 1.0
    assert agreement >= tol.mask, f'{what}: {agreement:.5%} of pixels agree (need {tol.mask:.3%})'
    return a == b


def compare_classification(ref, got, tol, what):
    assert len(ref) == len(got), f'{what}: {len(ref)} vs {len(got)} classes'
    expected = {r['class_id']: r for r in ref}
    for item in got:
        r = expected[item['class_id']]
        assert item['label'] == r['label']
        close(item['confidence'], r['confidence'], tol.score, f"{what}: confidence of class {r['class_id']}")
    # The top class may only change when two classes are tied within the tolerance.
    if ref[0]['class_id'] != got[0]['class_id']:
        assert ref[0]['confidence'] - ref[1]['confidence'] <= 2 * tol.score, f'{what}: top class changed'
    elif 'activation_map' in ref[0]:
        compare_maps(got[0]['activation_map'], ref[0]['activation_map'], tol.heat, f'{what}: activation map')


def match_boxes(ref, got, tol, what, key='confidence'):
    """Pairs every reference object with an unused object of the same class and a box within tolerance."""
    assert len(ref) == len(got), f'{what}: {len(ref)} vs {len(got)} objects'
    unused = list(got)
    for r in ref:
        def distance(g):
            return max(abs(x - y) for x, y in zip(g['box'], r['box']))
        candidates = [g for g in unused if g['class_id'] == r['class_id'] and distance(g) <= tol.box]
        assert candidates, f"{what}: no match for class {r['class_id']} box {r['box']}"
        best = min(candidates, key=lambda g: (distance(g), abs(g[key] - r[key])))
        close(best[key], r[key], tol.score, f"{what}: confidence of box {r['box']}")
        unused.remove(best)


def compare(ref, got, tol, what):
    if isinstance(ref, list):
        assert isinstance(got, list), what
        if not ref or not got or 'box' in ref[0]:   # detections (possibly none)
            match_boxes(ref, got, tol, what)
        else:
            compare_classification(ref, got, tol, what)
        return
    assert ref['task'] == got['task'] and ref.get('tiles') == got.get('tiles'), what
    task = ref['task']
    if task == 'features':
        compare_maps(got['features'], ref['features'], tol.score, f'{what}: features')
    elif task == 'anomaly':
        close(got['score'], ref['score'], tol.score, f'{what}: anomaly score')
        if abs(ref['score'] - ref['threshold']) > tol.score:
            assert got['anomalous'] == ref['anomalous'], f'{what}: anomalous changed'
        compare_maps(got['anomaly_map'], ref['anomaly_map'], tol.heat, f'{what}: anomaly map')
    else:
        same = compare_masks(got['mask'], ref['mask'], tol, f'{what}: mask')
        compare_maps(got['confidence'][same], ref['confidence'][same], tol.heat, f'{what}: pixel confidence')
        if task == 'instance_segmentation':
            match_boxes(ref['instances'], got['instances'], tol, f'{what}: instances')
            pixels = ref['mask'].size
            for r, g in zip(ref['instances'], got['instances']):
                assert abs(r['area'] - g['area']) <= (1 - tol.mask) * pixels, f'{what}: instance area'


# --- cases -------------------------------------------------------------------------------------

def random_images(seed, count, height, width):
    return np.random.default_rng(seed).integers(0, 256, (count, height, width, 3), dtype=np.uint8)


def spots():
    images = np.zeros((3, 64, 64, 3), np.uint8)
    images[0, 41, 21] = 255
    images[1, 5, 60] = 200
    images[1, 24:40, 2:18] = 255      # large enough to be found without tiling
    images[2] = np.random.default_rng(11).integers(0, 100, (64, 64, 3), dtype=np.uint8)
    images[2, 50, 50] = 230
    return images


def anomalies():
    images = np.random.default_rng(3).integers(20, 60, (2, 40, 52, 3), dtype=np.uint8)
    images[0, 10:18, 30:40] = 250
    images[1, 25:30, 4:12] = 200
    return images


# name: (model writer, images, parameters per image or None, options, compare a whole-image window)
CASES = {
    'classification': (lambda d: write_model(d / 'params.onnx', parameters=True), random_images(1, 3, 37, 53),
                       [[0, 0.5, 0], [0.2, 0, 0], [0, 0, 0.1]], {}, False),
    'activation_map': (lambda d: write_model(d / 'cam.onnx', activation_map=True), random_images(2, 3, 16, 24),
                       None, {}, False),
    'activation_map_class': (lambda d: write_model(d / 'cam.onnx', activation_map=True),
                             random_images(3, 2, 16, 24), None, {'activation_map_class': 2}, False),
    'detection': (lambda d: write_model(d / 'det.onnx', 'detection'), random_images(4, 2, 16, 24), None, {}, True),
    'detection_spots': (lambda d: write_sliced_detector(d / 'spot.onnx'), spots(), None, {}, True),
    'segmentation': (lambda d: write_model(d / 'seg.onnx', 'segmentation'), random_images(5, 2, 40, 60),
                     None, {}, True),
    'instance_segmentation': (lambda d: write_model(d / 'inst.onnx', 'instance_segmentation'),
                              random_images(6, 2, 16, 24), None, {}, False),
    'anomaly': (lambda d: write_anomaly_model(d / 'anomaly.onnx'), anomalies(), None, {}, False),
    'features': (lambda d: write_feature_model(d / 'grid.onnx'), random_images(7, 3, 16, 24), None, {}, False),
    'tiled_detection': (lambda d: write_sliced_detector(d / 'spot.onnx'), spots(), None,
                        {'tiling': {'overlap': 0.25}, 'max_detections': 10}, False),
    'tiled_detection_unmerged': (lambda d: write_sliced_detector(d / 'spot.onnx'), spots(), None,
                                 {'tiling': {'overlap': 0.5}, 'merge': {'metric': 'iou', 'threshold': 1.0}}, False),
    'tiled_segmentation': (lambda d: write_model(d / 'seg.onnx', 'segmentation'), random_images(8, 2, 40, 60),
                           None, {'tiling': {'tile_width': 24, 'tile_height': 16, 'overlap': 0.25}}, False),
}


def run_each(engine, case):
    _, images, params, options, _ = CASES[case]
    return [engine.inference(image, params[i] if params else (), **options) for i, image in enumerate(images)]


def compare_all(ref, got, tol, what):
    assert len(ref) == len(got)
    for i, (r, g) in enumerate(zip(ref, got)):
        compare(r, g, tol, f'{what}, image {i}')


@pytest.fixture(scope='module')
def models(tmp_path_factory):
    return {case: str(CASES[case][0](tmp_path_factory.mktemp(case))) for case in CASES}


@pytest.fixture(scope='module')
def available():
    with CurecoInference() as engine:
        return engine.get_available_providers()


@pytest.fixture(scope='module', autouse=True)
def report(request, available):
    yield
    lines = [f'Execution providers available: {", ".join(available)}',
             f'Reference: {CPU} (explicit); compared with it:']
    lines += [f'  {name}: {state}' for name, state in REPORT.items()]
    reporter = request.config.pluginmanager.get_plugin('terminalreporter')
    capture = request.config.pluginmanager.get_plugin('capturemanager')
    if reporter and capture:
        with capture.global_and_fixture_disabled():
            reporter.write_line('')
            for line in lines:
                reporter.write_line(line)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as out:
            out.write('### Execution provider consistency\n\n```\n' + '\n'.join(lines) + '\n```\n')


def load(engine, model, name, providers):
    """Loads with the providers, or returns None (and reports why) when the device cannot be used."""
    try:
        engine.load_model(model, providers)
    except RuntimeError as error:
        if name in required_providers():
            raise
        REPORT[name] = f'listed but could not be loaded: {str(error).splitlines()[0][:300]}'
        return False
    info = engine.model_info
    if name == CPU:
        return True
    if name == 'auto':
        state = 'compared (auto selected ' + ' + '.join(info['providers']) + ')'
        if info['provider_failures']:
            state += '; skipped: ' + '; '.join(f[:200] for f in info['provider_failures'])
        REPORT[name] = state
    else:
        assert info['providers'] == providers
        REPORT[name] = 'compared (' + ' + '.join(providers) + ')'
    return True


def test_required_providers_are_available(available):
    missing = required_providers() - set(available)
    assert not missing, f'Required providers are not available: {sorted(missing)}'


@pytest.mark.parametrize('case', CASES)
def test_providers_match_cpu(case, models, available):
    with CurecoInference() as engine:
        engine.load_model(models[case], [CPU])
        reference = run_each(engine, case)
        for name, providers in configurations(available):
            if load(engine, models[case], name, providers):
                compare_all(reference, run_each(engine, case), PROVIDER, f'{case} on {name}')


@pytest.mark.parametrize('case', CASES)
def test_repeated_runs_match(case, models, available):
    with CurecoInference() as engine:
        for name, providers in [(CPU, [CPU])] + configurations(available):
            if load(engine, models[case], name, providers):
                first = run_each(engine, case)
                # The CPU provider is deterministic; accelerators may schedule reductions differently.
                tol = EXACT if engine.get_current_providers() == [CPU] else PROVIDER
                compare_all(first, run_each(engine, case), tol, f'{case} repeated on {name}')


@pytest.mark.parametrize('case', CASES)
def test_batch_matches_single_runs(case, models, available):
    _, images, params, options, _ = CASES[case]
    with CurecoInference() as engine:
        for name, providers in [(CPU, [CPU])] + configurations(available):
            if load(engine, models[case], name, providers):
                batch = engine.inference_batch(images, params, **options)
                compare_all(run_each(engine, case), batch, SAME_PROVIDER, f'{case} batch on {name}')


@pytest.mark.parametrize('case', [c for c in CASES if CASES[c][4]])
def test_whole_image_window_matches_untiled(case, models, available):
    _, images, params, options, _ = CASES[case]
    with CurecoInference() as engine:
        for name, providers in [(CPU, [CPU])] + configurations(available):
            if not load(engine, models[case], name, providers):
                continue
            for i, image in enumerate(images):
                height, width = image.shape[:2]
                window = {'tile_width': width, 'tile_height': height, 'overlap': 0}
                plain = engine.inference(image, **options)
                tiled = engine.inference(image, tiling=window, **options)
                if isinstance(tiled, dict):
                    assert tiled.pop('tiles') == 1
                compare(plain, tiled, EXACT, f'{case} whole-image window on {name}, image {i}')
                # A window larger than the image is clipped to the image.
                larger = engine.inference(image, tiling={'tile_width': width * 2, 'tile_height': height * 2},
                                          **options)
                if isinstance(larger, dict):
                    assert larger.pop('tiles') == 1
                compare(plain, larger, EXACT, f'{case} oversized window on {name}, image {i}')


def test_provider_failures_are_reported_unless_required(models, monkeypatch):
    with CurecoInference() as engine:
        assert load(engine, models['classification'], 'MissingExecutionProvider', ['MissingExecutionProvider']) is False
        assert REPORT.pop('MissingExecutionProvider').startswith('listed but could not be loaded')
        monkeypatch.setenv('CURECO_REQUIRE_PROVIDERS', 'MissingExecutionProvider')
        with pytest.raises(RuntimeError):
            load(engine, models['classification'], 'MissingExecutionProvider', ['MissingExecutionProvider'])


def test_comparison_detects_differences(models):
    """The tolerances are not vacuous: a difference just beyond them fails."""
    with CurecoInference() as engine:
        engine.load_model(models['tiled_segmentation'], [CPU])
        ref = run_each(engine, 'tiled_segmentation')[0]
        changed = dict(ref, confidence=ref['confidence'] + 2 * PROVIDER.heat)
        with pytest.raises(AssertionError, match='pixel confidence'):
            compare(ref, changed, PROVIDER, 'test')
        flipped = ref['mask'].copy()
        flipped.flat[:int(flipped.size * (1 - PROVIDER.mask)) + 1] += 1
        with pytest.raises(AssertionError, match='pixels agree'):
            compare(ref, dict(ref, mask=flipped), PROVIDER, 'test')
        engine.load_model(models['tiled_detection'], [CPU])
        ref = run_each(engine, 'tiled_detection')[1]
        moved = [dict(d, box=[d['box'][0] + 1.5 * PROVIDER.box] + d['box'][1:]) for d in ref]
        with pytest.raises(AssertionError, match='no match'):
            compare(ref, moved, PROVIDER, 'test')
        scored = [dict(d, confidence=d['confidence'] + 2 * PROVIDER.score) for d in ref]
        with pytest.raises(AssertionError, match='confidence'):
            compare(ref, scored, PROVIDER, 'test')
        engine.load_model(models['activation_map'], [CPU])
        ref = run_each(engine, 'activation_map')[0]
        heat = [dict(ref[0], activation_map=ref[0]['activation_map'] + 2 * PROVIDER.heat)] + ref[1:]
        with pytest.raises(AssertionError, match='activation map'):
            compare(ref, heat, PROVIDER, 'test')
        engine.load_model(models['anomaly'], [CPU])
        ref = run_each(engine, 'anomaly')[0]
        with pytest.raises(AssertionError, match='anomaly score'):
            compare(ref, dict(ref, score=ref['score'] + 2 * PROVIDER.score), PROVIDER, 'test')

def test_process_exits_cleanly_after_cpu_then_accelerator(tmp_path):
    """A process that uses the CPU and then an accelerator must end with exit code 0."""
    path = write_model(tmp_path / 'model.onnx')
    script = """
import sys
from PIL import Image
from cureco_inference_core import CurecoInference
for providers in (['CPUExecutionProvider'], 'auto'):
    with CurecoInference() as engine:
        engine.load_model(sys.argv[1], providers)
        engine.inference(Image.new('RGB', (12, 8)))
print('finished')
"""
    done = subprocess.run([sys.executable, '-c', script, str(path)], capture_output=True, text=True, errors='replace')
    assert 'finished' in done.stdout, done.stderr
    assert done.returncode == 0, f'exit code {done.returncode}: {done.stderr}'


@pytest.mark.skipif(sys.platform != 'win32', reason='DirectML is Windows only')
def test_directml_failure_falls_back_to_cpu_with_a_readable_reason(tmp_path):
    """The reason is UTF-8 in every Windows display language."""
    path = write_model(tmp_path / 'model.onnx')
    with CurecoInference() as engine:
        if 'DmlExecutionProvider' not in engine.get_available_providers():
            pytest.skip('Not a DirectML build')
        engine.load_model(path, device_id=99)
        assert engine.model_info['providers'] == [CPU]
        assert engine.model_info['provider_failures'][0].startswith('DmlExecutionProvider: ')
        with pytest.raises(RuntimeError):
            engine.load_model(path, ['DmlExecutionProvider', CPU], device_id=99)
