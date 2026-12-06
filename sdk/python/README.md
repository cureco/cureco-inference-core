# Cureco inference Python SDK

Thin Python bindings to the shared native inference SDK.
Platform wheels include the native runtime and its license notices; Python ONNX Runtime is not required.

Install with Python 3.10 or later on Windows x64 or Linux x64 (glibc 2.28+):

```sh
python -m pip install --upgrade cureco-inference-core
```

The Windows wheel uses DirectML GPUs. On Linux, the CUDA build is the separate
distribution `cureco-inference-core-gpu` (install only one of the two; add the
`cuda` extra to install CUDA 13 and cuDNN 9 from NVIDIA's pip packages).
By default the first available accelerator is used and CPU otherwise.

```python
from PIL import Image
from cureco_inference_core import CurecoInference

with CurecoInference() as engine:
    engine.load_model("model.onnx")
    result = engine.inference(Image.open("image.png").convert("RGB"))
    print(result)
```

Classification returns every class with class_id/label/confidence, highest first, detection returns detections,
and semantic segmentation returns a dictionary including an int32 mask.
Use only trusted model files. See the public repository docs for the model contract.
