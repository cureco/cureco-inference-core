# Changelog

## 0.3.0

- Execution providers are selected automatically by default: the first available
  NPU or GPU (QNN, Vitis AI, OpenVINO, CUDA, DirectML, Core ML, MIGraphX) with CPU for
  unsupported operators, falling back to CPU alone when no accelerator loads the model.
  Model info reports the providers in use and why accelerators were skipped.
- DirectML, OpenVINO, QNN, Vitis AI, Core ML, XNNPACK and WebGPU can be requested
  explicitly, with per-provider options.
- Windows packages bundle the DirectML build of ONNX Runtime.
- Models are read by the SDK and passed to ONNX Runtime from memory, so non-ASCII
  model paths work on every Windows build. Models with external data files are not supported.
- Contract signatures: symbolic or unknown declared dimensions accept the concrete
  sizes ONNX Runtime resolves; fixed dimensions, names, dtypes and ranks must match.
- Linux x64 wheels: cureco-inference-core (CPU) and cureco-inference-core-gpu (CUDA 13).
- Classification results list every class, highest confidence first, with class_id.
- Tiled (sliced) inference for detection and segmentation: overlapping windows, class-wise merging
  of detections (IoS/IoU), probability averaging for segmentation (`ci_run_with_options`,
  Python `tiling=`/`merge=`/`max_detections=`, C# `InferWithOptions`).
- Activation maps of a chosen class: run option `activation_map_class` (Python `activation_map_class=`).
- Per-pixel segmentation confidence (`ci_result_confidence`, Python `confidence`, C# `Confidence`).
- ABI stays v1; only functions were added.
- Optional classification activation maps: models that declare the `class_activation_map`
  contract extension return the top-class map (0..1) through `ci_result_activation_map`,
  Python `activation_map` and C# `InferenceResult.ActivationMap`. ABI v1 is unchanged (function added).

## 0.2.0

- Common native inference with C, C++, Python and C# interfaces.
- Platform wheel and NuGet packaging with native runtime notices.
- Packaged-SDK minimal examples in all four languages.
- C# WPF app, Visual Studio solution, authenticated local API and headless startup.
- Public model contract, integration and build documentation.
- Compact application layout and persistent API tokens with explicit regeneration.
- Initial Windows x64 CPU distribution as an explicitly unsigned ZIP.
