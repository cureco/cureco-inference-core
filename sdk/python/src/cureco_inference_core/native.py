"""C ABI v1 binding. Inference never embeds Python in the native library.

The platform wheel includes the native SDK. library_path or CURECO_NATIVE_LIBRARY
can explicitly override it. Missing libraries fail without a Python fallback.
"""
import ctypes as ct
import json
import os
import sys
from pathlib import Path
import threading

import numpy as np
from PIL import Image
from .types import InferenceResult


# CUDA libraries that the ONNX Runtime CUDA provider opens, in dependency order.
_CUDA_LIBRARIES = ('cudart', 'nvrtc', 'cublasLt', 'cublas', 'cufft', 'curand', 'cudnn')


def _preload_cuda_libraries(runtime_dir):
    """Make CUDA libraries from NVIDIA pip packages visible to a CUDA-enabled runtime.

    System CUDA installations are found by the dynamic loader as usual. Packages
    such as nvidia-cuda-runtime install under site-packages/nvidia/**/lib, which
    is not on the loader path, so load them globally before the provider opens.
    Missing libraries are ignored: the provider then reports the error, and
    automatic provider selection falls back to the next device.
    """
    if not sys.platform.startswith('linux'):
        return
    if not any(p.name.startswith('libonnxruntime_providers_cuda') for p in Path(runtime_dir).iterdir()):
        return
    roots = [Path(p) / 'nvidia' for p in sys.path if p and (Path(p) / 'nvidia').is_dir()]
    for name in _CUDA_LIBRARIES:
        for root in roots:
            found = sorted(root.glob(f'**/lib/lib{name}.so.*'), key=lambda p: len(p.name))
            if found:
                try:
                    ct.CDLL(str(found[0]), mode=ct.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def _bundled_library():
    """The runtime packaged with the wheel, next to this module.

    An editable install imports this module from the source tree while the build hook places
    the runtime under site-packages, so the package folder on each import path is checked too.
    """
    name = 'cureco_inference.dll' if sys.platform == 'win32' else 'libcureco_inference.so'
    own = Path(__file__).resolve().parent / '_native' / name
    if own.is_file():
        return own
    for entry in sys.path:
        candidate = Path(entry or '.') / 'cureco_inference_core' / '_native' / name
        if candidate.is_file():
            return candidate
    return own


class NativeInference:
    def __init__(self, library_path=None):
        path = library_path or os.environ.get('CURECO_NATIVE_LIBRARY')
        if not path:
            path = _bundled_library()
        path = Path(path).resolve()
        if not path.is_file():
            raise RuntimeError(
                f'Native Cureco SDK not found: {path}. Install a platform wheel or '
                'build/package the native SDK. Python inference fallback is not available.')
        self._lock = threading.RLock()
        self._handle = ct.c_void_p()
        self._dll_directory = os.add_dll_directory(str(path.parent)) if os.name == 'nt' else None
        self.library_path = str(path)
        _preload_cuda_libraries(path.parent)
        self._lib = ct.CDLL(self.library_path)
        lib = self._lib
        lib.ci_abi_version.restype = ct.c_uint32
        if lib.ci_abi_version() != 1:
            raise RuntimeError('Unsupported Cureco native ABI version')
        lib.ci_last_error.restype = ct.c_char_p
        lib.ci_available_providers.restype = ct.c_char_p
        lib.ci_create.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p)]
        lib.ci_create.restype = ct.c_int
        lib.ci_destroy.argtypes = [ct.c_void_p]
        lib.ci_destroy.restype = None
        lib.ci_model_info.argtypes = [ct.c_void_p]
        lib.ci_model_info.restype = ct.c_char_p
        lib.ci_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32, ct.c_int32,
                              ct.c_size_t, ct.c_int32, ct.c_void_p, ct.c_size_t, ct.c_float,
                              ct.POINTER(ct.c_void_p)]
        lib.ci_run.restype = ct.c_int
        lib.ci_result_json.argtypes = [ct.c_void_p]
        lib.ci_result_json.restype = ct.c_char_p
        lib.ci_result_mask.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        lib.ci_result_mask.restype = ct.POINTER(ct.c_int32)
        lib.ci_run_with_options.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32, ct.c_int32,
                                            ct.c_size_t, ct.c_int32, ct.c_void_p, ct.c_size_t, ct.c_char_p,
                                            ct.POINTER(ct.c_void_p)]
        lib.ci_run_with_options.restype = ct.c_int
        lib.ci_result_confidence.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        lib.ci_result_confidence.restype = ct.POINTER(ct.c_float)
        # Optional since 0.3: older native libraries simply return no activation map.
        self._has_activation_map = hasattr(lib, 'ci_result_activation_map')
        if self._has_activation_map:
            lib.ci_result_activation_map.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32)]
            lib.ci_result_activation_map.restype = ct.POINTER(ct.c_float)
        # Since 0.4.0: batch runs and feature models need ci_run_batch and ci_result_tensor.
        self._has_batch = hasattr(lib, 'ci_run_batch') and hasattr(lib, 'ci_result_tensor')
        if self._has_batch:
            lib.ci_run_batch.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32, ct.c_int32, ct.c_size_t,
                                         ct.c_int32, ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_char_p,
                                         ct.POINTER(ct.c_void_p)]
            lib.ci_run_batch.restype = ct.c_int
            lib.ci_result_tensor.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
            lib.ci_result_tensor.restype = ct.POINTER(ct.c_float)
        lib.ci_result_destroy.argtypes = [ct.c_void_p]
        lib.ci_result_destroy.restype = None
        try:
            lib.ci_read_metadata.argtypes = [ct.c_char_p, ct.POINTER(ct.c_void_p)]
            lib.ci_read_metadata.restype = ct.c_int
        except AttributeError as ex:
            raise RuntimeError('Native SDK is too old: ci_read_metadata is required') from ex

    def _read_metadata(self, model_path):
        with self._lock:
            result = ct.c_void_p()
            self._check(self._lib.ci_read_metadata(str(model_path).encode('utf-8'), ct.byref(result)))
            try:
                return json.loads(self._lib.ci_result_json(result))
            finally:
                self._lib.ci_result_destroy(result)

    def get_available_providers(self):
        raw = self._lib.ci_available_providers()
        if raw is None:
            raise RuntimeError(self._lib.ci_last_error().decode('utf-8'))
        return json.loads(raw)

    def get_current_providers(self):
        """Providers of the loaded session, in priority order (empty before loading)."""
        with self._lock:
            return self.model_info['providers'] if self._handle else []

    def _check(self, status):
        if status:
            raise RuntimeError(self._lib.ci_last_error().decode('utf-8'))

    def load_model(self, model_path, providers=None, **options):
        """Load a model. By default ("auto") the first available accelerator
        (NPU, then GPU) is used with CPU for unsupported operators, falling back
        to CPU alone when no accelerator can load the model. Pass a list of
        provider names to require specific providers instead."""
        if providers is not None:
            options['providers'] = providers
        with self._lock:
            new = ct.c_void_p()
            self._check(self._lib.ci_create(os.fsencode(model_path) if os.name != 'nt' else str(model_path).encode('utf-8'),
                                          json.dumps(options).encode('utf-8'), ct.byref(new)))
            self._lib.ci_destroy(self._handle)
            self._handle = new

    @property
    def model_info(self):
        with self._lock:
            if not self._handle:
                raise RuntimeError('Model is not loaded')
            return json.loads(self._lib.ci_model_info(self._handle))

    @property
    def model_type(self):
        return self.model_info['task']

    def inference(self, image, params=(), *, confidence_threshold=0.25, color='RGB',
                  tiling=None, merge=None, max_detections=None, activation_map_class=None,
                  mask_threshold=None, anomaly_threshold=None) -> InferenceResult:
        """Run one image.

        tiling: None, True (model input size windows) or a dict with tile_width, tile_height,
        overlap and include_full_image. Splits a large image into overlapping windows so small
        objects keep their resolution; detections are merged, segmentation probabilities averaged.
        merge: dict with metric ("ios" or "iou") and threshold for merging tiled detections.
        max_detections: keep at most this many detections, highest confidence first.
        activation_map_class: for classification models with activation maps, return the map of
        this class id instead of the top class (results[0]['activation_map'] still holds it).
        mask_threshold: for instance segmentation models, the mask probability (0..1, default 0.5)
        from which a pixel belongs to an object.
        anomaly_threshold: for anomaly models, judge with this score threshold instead of the one
        stored in the model.
        """
        with self._lock:
            return self._inference(image, params, confidence_threshold=confidence_threshold, color=color,
                                   tiling=tiling, merge=merge, max_detections=max_detections,
                                   activation_map_class=activation_map_class, mask_threshold=mask_threshold,
                                   anomaly_threshold=anomaly_threshold)

    @staticmethod
    def _image(image, color):
        if isinstance(image, Image.Image):
            return np.asarray(image.convert('RGB')), 'RGB'
        return np.asarray(image), color

    @staticmethod
    def _check_pixels(array, color, batch):
        if array.dtype != np.uint8:
            raise ValueError('Images must contain uint8 pixels')
        if color not in ('RGB', 'BGR', 'GRAY'):
            raise ValueError('color must be RGB, BGR or GRAY')
        rank = 3 + batch
        if not ((array.ndim == rank and array.shape[-1] == 3 and color != 'GRAY') or
                (array.ndim == rank - 1 and color == 'GRAY')):
            raise ValueError('Image shape does not match color format')
        if batch and array.shape[0] == 0:
            raise ValueError('At least one image is required')
        return np.ascontiguousarray(array)

    def _parameters(self, params):
        if isinstance(params, dict):
            names = self.model_info['parameter_names']
            if set(params) != set(names):
                raise ValueError('Parameter names mismatch')
            params = [params[name] for name in names]
        return np.ascontiguousarray(params, dtype=np.float32)

    @staticmethod
    def _options(confidence_threshold, tiling, merge, max_detections, activation_map_class, mask_threshold=None,
                 anomaly_threshold=None):
        options = {'confidence_threshold': confidence_threshold}
        if anomaly_threshold is not None:
            options['anomaly_threshold'] = float(anomaly_threshold)
        if tiling is not None and tiling is not False:
            options['tiling'] = {} if tiling is True else dict(tiling)
        if merge is not None:
            options['merge'] = dict(merge)
        if max_detections is not None:
            options['max_detections'] = max_detections
        if activation_map_class is not None:
            options['activation_map_class'] = int(activation_map_class)
        if mask_threshold is not None:
            options['mask_threshold'] = float(mask_threshold)
        return options

    def _inference(self, image, params=(), *, confidence_threshold=0.25, color='RGB',
                   tiling=None, merge=None, max_detections=None, activation_map_class=None, mask_threshold=None,
                   anomaly_threshold=None):
        array, color = self._image(image, color)
        array = self._check_pixels(array, color, batch=False)
        values = self._parameters(params)
        if values.ndim != 1:
            raise ValueError('Parameters must be a vector')
        with self._lock:
            if not self._handle:
                raise RuntimeError('Model is not loaded')
            result = ct.c_void_p()
            frame = (self._handle, array.ctypes.data, array.nbytes, array.shape[1], array.shape[0],
                     array.strides[0], {'RGB': 0, 'BGR': 1, 'GRAY': 2}[color], values.ctypes.data, values.size)
            if (tiling is None and merge is None and max_detections is None and activation_map_class is None
                    and mask_threshold is None and anomaly_threshold is None):
                self._check(self._lib.ci_run(*frame, confidence_threshold, ct.byref(result)))
            else:
                options = self._options(confidence_threshold, tiling, merge, max_detections, activation_map_class,
                                        mask_threshold, anomaly_threshold)
                self._check(self._lib.ci_run_with_options(*frame, json.dumps(options).encode('utf-8'),
                                                          ct.byref(result)))
            try:
                data = json.loads(self._lib.ci_result_json(result))
                if data['task'] == 'features':
                    return self._features(data, self._tensor(result, data['shape']), 0)
                return self._decode(data['task'], data, result, 0)
            finally:
                self._lib.ci_result_destroy(result)

    def _decode(self, task, data, result, index):
        """Owned Python result of one image; index selects the image's planes in a batch result."""
        if task == 'classification':
            items = [{'class_id': item['class_id'], 'label': item['label'],
                      'confidence': item['confidence']} for item in data['results']]
            activation = self._activation_map(result, index) if 'activation_map' in data else None
            if activation is not None and items:
                items[0]['activation_map'] = activation
            return items
        if task == 'detection':
            return data['detections']
        if task == 'anomaly':
            heat = self._activation_map(result, index)
            if heat is None:
                raise RuntimeError('Native SDK returned no anomaly map')
            return {'task': 'anomaly', 'score': data['score'], 'threshold': data['threshold'],
                    'anomalous': data['anomalous'], 'tiles': data['tiles'], 'anomaly_map': heat}
        # Segmentation: class ID per pixel. Instance segmentation: instance number per pixel (0 = none,
        # k = data['instances'][k - 1]); confidence is the probability of that class or instance.
        data = dict(data, task=task)
        plane = data['height'] * data['width']
        for key, read in (('mask', self._lib.ci_result_mask), ('confidence', self._lib.ci_result_confidence)):
            count = ct.c_size_t()
            ptr = read(result, ct.byref(count))
            values = np.ctypeslib.as_array(ptr, shape=(count.value,))[index * plane:(index + 1) * plane]
            data[key] = values.copy().reshape(data['height'], data['width'])
        return data

    @staticmethod
    def _features(data, tensor, index):
        item = {key: data[key] for key in ('layout', 'grid') if key in data}
        return dict(item, task='features', shape=list(data['shape'][1:]), features=tensor[index])

    def _run_batch(self, images, params, color, options):
        if isinstance(images, (list, tuple)):
            pairs = [self._image(image, color) for image in images]
            if len({c for _, c in pairs}) > 1:
                raise ValueError('Give all images in the same color format')
            array, color = np.asarray([a for a, _ in pairs]), (pairs[0][1] if pairs else color)
        else:
            array = np.asarray(images)
        array = self._check_pixels(array, color, batch=True)
        count = array.shape[0]
        if params is None:
            values = np.zeros(0, np.float32)
        else:
            values = np.ascontiguousarray([self._parameters(p) for p in params], dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != count:
                raise ValueError('Give one parameter vector per image')
        if not self._handle:
            raise RuntimeError('Model is not loaded')
        if not self._has_batch:
            raise RuntimeError('Native SDK is too old: ci_run_batch (0.4.0) is required')
        result = ct.c_void_p()
        self._check(self._lib.ci_run_batch(
            self._handle, array.ctypes.data, array.nbytes, array.shape[2], array.shape[1], array.strides[1],
            {'RGB': 0, 'BGR': 1, 'GRAY': 2}[color], count, array.strides[0], values.ctypes.data, values.size,
            json.dumps(options).encode('utf-8') if options else None, ct.byref(result)))
        return result

    def inference_batch(self, images, params=None, *, confidence_threshold=0.25, color='RGB',
                        tiling=None, merge=None, max_detections=None, activation_map_class=None,
                        mask_threshold=None, anomaly_threshold=None):
        """Run several equally sized images with the same options; returns one inference() result per image.

        images: uint8 array (N, H, W, 3) for RGB/BGR or (N, H, W) for GRAY, or a sequence of such images.
        params: None, or one parameter vector (or name -> value dict) per image.
        Feature models run all images in one session run when their batch axis is dynamic.
        """
        options = self._options(confidence_threshold, tiling, merge, max_detections, activation_map_class,
                                mask_threshold, anomaly_threshold)
        with self._lock:
            result = self._run_batch(images, params, color, options)
            try:
                data = json.loads(self._lib.ci_result_json(result))
                if data['task'] == 'features':
                    tensor = self._tensor(result, data['shape'])
                    return [self._features(data, tensor, i) for i in range(data['shape'][0])]
                return [self._decode(data['task'], item, result, i) for i, item in enumerate(data['images'])]
            finally:
                self._lib.ci_result_destroy(result)

    def extract_features(self, images, *, color='RGB'):
        """Features of a feature model (task "features") for equally sized images, as one float32 array.

        images: uint8 array (N, H, W, 3) for RGB/BGR or (N, H, W) for GRAY, or a sequence of such images.
        Returns (N, C) for layout "NC" or (N, P, C) for layout "NPC".
        """
        with self._lock:
            if self._handle and self.model_info['task'] != 'features':
                raise RuntimeError('extract_features needs a model whose task is features')
            result = self._run_batch(images, None, color, None)
            try:
                return self._tensor(result, json.loads(self._lib.ci_result_json(result))['shape'])
            finally:
                self._lib.ci_result_destroy(result)

    def _tensor(self, result, shape):
        count = ct.c_size_t()
        ptr = self._lib.ci_result_tensor(result, ct.byref(count))
        if not ptr or count.value != int(np.prod(shape)):
            raise RuntimeError('Native SDK returned no features')
        return np.ctypeslib.as_array(ptr, shape=(count.value,)).copy().reshape(shape)

    def _activation_map(self, result, index=0):
        """Activation map (top class, or activation_map_class) as an owned float32 array (height, width), 0..1.

        index selects the image in a batch result."""
        if not self._has_activation_map:
            return None
        width, height = ct.c_int32(), ct.c_int32()
        ptr = self._lib.ci_result_activation_map(result, ct.byref(width), ct.byref(height))
        if not ptr or width.value <= 0 or height.value <= 0:
            return None
        plane = height.value * width.value
        return np.ctypeslib.as_array(ptr, shape=((index + 1) * plane,))[index * plane:].copy().reshape(
            height.value, width.value)

    def close(self):
        with self._lock:
            self._lib.ci_destroy(self._handle)
            self._handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        if getattr(self, '_handle', None):
            self._lib.ci_destroy(self._handle)
        directory = getattr(self, '_dll_directory', None)
        if directory is not None:
            directory.close()
