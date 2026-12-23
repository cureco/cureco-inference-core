#!/usr/bin/env bash
# Build, package and test the Linux x64 SDK. Usage: build_linux.sh <cpu|gpu>
# Runs in quay.io/pypa/manylinux_2_28_x86_64 at the repository root.
# ORT_LINUX_VERSION comes from .github/workflows/validate.yml.
set -euo pipefail
variant=$1
PY=${PY:-/opt/python/cp312-cp312/bin/python}
case "$variant" in
  cpu) package=Microsoft.ML.OnnxRuntime target=linux-x64 ;;
  gpu) package=Microsoft.ML.OnnxRuntime.Gpu.Linux target=linux-x64-gpu ;;
  *) echo "variant must be cpu or gpu" >&2; exit 1 ;;
esac
export PATH="$(dirname "$PY"):$PATH"

$PY -m pip install cmake ninja pytest onnx numpy Pillow
$PY .github/scripts/fetch_onnxruntime.py --package "$package" --version "$ORT_LINUX_VERSION" --rid linux-x64 --output deps/ort
mkdir -p deps/json/nlohmann
curl -fsSL -o deps/json/nlohmann/json.hpp https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp
curl -fsSL -o deps/json-LICENSE.MIT https://raw.githubusercontent.com/nlohmann/json/v3.12.0/LICENSE.MIT

cmake -S sdk/native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT="$PWD/deps/ort" -DCURECO_JSON_INCLUDE_DIR="$PWD/deps/json"
cmake --build build/native
$PY sdk/native/package.py --build-dir build/native --ort-root deps/ort --json-license deps/json-LICENSE.MIT --target "$target" --output sdk/native/runtime
if [ "$variant" = gpu ]; then $PY .github/scripts/gpu_variant.py sdk/python/pyproject.toml; fi
$PY -m pip wheel --no-deps ./sdk/python -w dist/wheels
$PY -m pip install --no-deps dist/wheels/*.whl

for e in c cpp; do
  cmake -S "examples/$e/minimal" -B "build/$e" -G Ninja -DCMAKE_PREFIX_PATH="$PWD/sdk/native/runtime"
  cmake --build "build/$e"
done
mkdir -p build/examples
cp build/c/cureco_c_example build/cpp/cureco_cpp_example build/examples/

export CURECO_EXAMPLES_DIR="$PWD/build/examples"
export LD_LIBRARY_PATH="$PWD/sdk/native/runtime/lib"
$PY tests/integration/test_sdk.py build/fixtures
$PY -m pytest tests/integration sdk/python/tests -q
ctest --test-dir build/native --output-on-failure
$PY examples/python/minimal/infer.py build/fixtures/classification.onnx build/fixtures/image.png
cp sdk/native/runtime.zip "dist/NativeSDK-$target.zip"
