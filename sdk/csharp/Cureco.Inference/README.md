# Cureco.Inference.Core

C# bindings for the Cureco inference engine, the same C++ engine as the Python SDK and the Native SDK (C/C++).
Requires .NET 8 or later on Windows x64. The package bundles the Native SDK and ONNX Runtime (DirectML build),
with their license notices. The namespace is `Cureco.Inference`.

By default the engine runs on DirectX 12 GPUs through DirectML and falls back to the CPU when the model cannot be loaded on the GPU.
See [execution providers](https://github.com/cureco/cureco-inference-core/blob/main/docs/sdk/providers.md).

```sh
dotnet add package Cureco.Inference.Core
```

```csharp
using Cureco.Inference;
using var engine = new Engine("model.onnx");
// rgbBytes, width, height: 8-bit RGB pixels (width * height * 3 bytes) and the size, decoded with your image library
var result = engine.Infer(rgbBytes, width, height, width * 3);
Console.WriteLine(result.Data);
```

- `Infer(image, width, height, stride, format, parameters)`: `image` holds 8-bit pixels row by row, `stride` is the number of
  bytes per row (`width * 3` for RGB/BGR without row padding), and `format` is `PixelFormat.RGB` (default),
  `PixelFormat.BGR` or `PixelFormat.Gray` (gray images are expanded to 3 channels). For models with the auxiliary numeric input `param_tensor`, pass the values as `parameters` (`float[]`).
- `result.Data` is the result JSON (`JsonElement`) with the same fields as the Python result (`class_id`, `label`, `confidence`, and `box` for detection). `result.Mask` is the segmentation mask (`int[]`, row-major, original
  image size; for instance segmentation each pixel holds the object number, 0 = none, k = the k-th entry of `instances`) and null for other tasks. Both stay valid after the engine is disposed.
- One engine can be called from several threads; the calls run one at a time.
- Dispose the engine when finished.

The model must contain a Cureco model contract (JSON in the ONNX metadata `cureco_contract`) and store its weights inside the ONNX file. See the
[model contract](https://github.com/cureco/cureco-inference-core/blob/main/docs/sdk/model-contract.md).
To build the package from source, see [building and distribution](https://github.com/cureco/cureco-inference-core/blob/main/docs/building/README.md).
Load model files from sources you trust.
