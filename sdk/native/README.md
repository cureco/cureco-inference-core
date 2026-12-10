# Cureco Native SDK

The Native SDK is written in C++17. It provides a stable C ABI (`cureco/inference.h`) and a header-only C++ RAII
wrapper (`cureco/inference.hpp`). The C++ wrapper calls the C API, so both run the same validation, preprocessing and
postprocessing code.

Download one archive from [GitHub Releases](https://github.com/cureco/cureco-inference-core/releases):

- `NativeSDK-win-x64.zip`: Windows x64, ONNX Runtime DirectML build (DirectX 12 GPUs)
- `NativeSDK-linux-x64.zip`: Linux x64 (glibc 2.28+), ONNX Runtime CPU build
- `NativeSDK-linux-x64-gpu.zip`: Linux x64 (glibc 2.28+), ONNX Runtime CUDA build; requires CUDA 13, cuDNN 9 and an NVIDIA driver that supports CUDA 13 on the system

Each archive contains `include/`, `lib/`, `bin/` (Windows), `licenses/` and `manifest.json`.

Build with CMake 3.24 or later and a C++17 compiler. Set `CMAKE_PREFIX_PATH` to the extracted folder, call
`find_package(Cureco CONFIG REQUIRED)` and link `Cureco::cureco_inference`.
At run time, copy every DLL in `bin/` next to your executable on Windows. On Linux, add `lib/` to the executable's
rpath or to `LD_LIBRARY_PATH`.
The [C](https://github.com/cureco/cureco-inference-core/tree/main/examples/c/minimal) and
[C++](https://github.com/cureco/cureco-inference-core/tree/main/examples/cpp/minimal) minimal examples build this way.

See [building and distribution](https://github.com/cureco/cureco-inference-core/blob/main/docs/building/README.md)
and the [model contract](https://github.com/cureco/cureco-inference-core/blob/main/docs/sdk/model-contract.md).
The model must contain a Cureco model contract (JSON in the ONNX metadata `cureco_contract`) and store its weights inside the ONNX file.
Load model files from sources you trust.
