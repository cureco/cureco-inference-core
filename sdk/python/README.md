# Cureco Inference Python SDK

Python bindings for the Cureco inference engine, the same C++ engine as the Native SDK (C/C++) and the C# SDK.
The wheels bundle the Native SDK and ONNX Runtime, with their license notices.

Requires Python 3.10 or later on Windows x64 or Linux x64 (glibc 2.28+).

```sh
python -m pip install --upgrade cureco-inference-core
```

- Windows: inference runs on DirectX 12-capable GPUs through DirectML.
- Linux: `cureco-inference-core` runs on the CPU. For NVIDIA GPUs, download the
  `cureco-inference-core-gpu` wheel (about 250 MB) from
  [GitHub Releases](https://github.com/cureco/cureco-inference-core/releases) and install it with
  `python -m pip install "<path to the downloaded .whl file>[cuda]"`. The `cuda` extra installs CUDA 13 and cuDNN 9 from NVIDIA's pip packages; install an NVIDIA driver that supports CUDA 13.
  Both distributions provide the same `cureco_inference_core` module. Install only one of them per environment.

By default the SDK selects an available accelerator and falls back to the CPU when no accelerator is available or the model cannot be loaded on it.
See [execution providers](https://github.com/cureco/cureco-inference-core/blob/main/docs/sdk/providers.md).

```python
from PIL import Image
from cureco_inference_core import CurecoInference

with CurecoInference() as engine:
    engine.load_model("model.onnx")
    result = engine.inference(Image.open("image.png").convert("RGB"))
    print(result)
```

NumPy and Pillow are installed with the package. `inference` accepts a PIL image or a NumPy uint8 array
(height × width × 3 with `color="RGB"` (default) or `color="BGR"`, or height × width with `color="GRAY"`; gray images are expanded to 3 channels).
For models with the auxiliary numeric input `param_tensor`, pass the values as the second argument:
`engine.inference(image, [0.5, 1.2])`.
One engine can be called from several threads; the calls run one at a time.

Results depend on the task:

- Classification: a list of every class with `class_id`, `label` and `confidence`, highest confidence first.
- Object detection: a list of detections with `class_id`, `label`, `confidence` and `box` (`[x1, y1, x2, y2]` in original image pixels).
- Semantic segmentation: a dictionary that includes `mask`, an int32 NumPy array (height × width) at the original image resolution.
- Instance segmentation: a dictionary with `instances` (`instance_id`, `class_id`, `label`, `confidence`, `box` and `area` in pixels for each object, highest confidence first) and `mask`, an int32 NumPy array at the original image resolution where 0 is background and k is the k-th object.

The model must contain a Cureco model contract: JSON in the ONNX metadata `cureco_contract` that describes the task,
the image input (`img_tensor`, float32 NCHW, 3 channels, fixed size), the optional auxiliary numeric input (`param_tensor`), output semantics, preprocessing and class names.
Store the weights inside the ONNX file. See the
[model contract](https://github.com/cureco/cureco-inference-core/blob/main/docs/sdk/model-contract.md).
Load model files from sources you trust.
