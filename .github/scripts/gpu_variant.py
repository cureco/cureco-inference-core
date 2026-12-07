"""Turn sdk/python/pyproject.toml into the CUDA wheel's project definition.

The CUDA build is published as a separate distribution, cureco-inference-core-gpu,
that provides the same import package. Install only one of the two. The cuda
extra installs the CUDA and cuDNN libraries from NVIDIA's pip packages; omit it
when they are already present, for example from a CUDA container or PyTorch.
"""
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
replacements = {
    'name = "cureco-inference-core"': 'name = "cureco-inference-core-gpu"',
    'description = "Python bindings for the Cureco native ONNX inference SDK"':
        'description = "Python bindings for the Cureco native ONNX inference SDK (CUDA build)"',
    '[project.optional-dependencies]\n': '[project.optional-dependencies]\ncuda = [\n'
        '    "nvidia-cuda-runtime~=13.0",\n    "nvidia-cuda-nvrtc~=13.0",\n    "nvidia-cublas~=13.0",\n'
        '    "nvidia-cufft~=12.0",\n    "nvidia-curand~=10.0",\n    "nvidia-cudnn-cu13~=9.0",\n]\n',
}
for old, new in replacements.items():
    if text.count(old) != 1:
        raise SystemExit(f"Unexpected pyproject layout: {old!r}")
    text = text.replace(old, new)
path.write_text(text, encoding="utf-8")
print("CUDA variant:", path)
