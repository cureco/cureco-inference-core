# Changelog

## 0.4.1

- On a Windows PC with two or more GPUs, DirectML now uses the GPU that Windows ranks as the most powerful when
  `device_id` is not given.
- On Windows with a display language other than English, automatic provider selection now falls back to the CPU when
  a model cannot be loaded on the GPU. It used to stop with an error. Error messages are now always UTF-8.
- On Linux, a process that uses the CPU first and then CUDA now exits normally. It used to abort on exit.

## 0.4.0

- Instance segmentation (task `instance_segmentation`): models with `boxes`, `labels`, `scores` and box-relative
  `masks` (Mask R-CNN style). The SDK pastes each mask onto the original image and returns the objects
  (`instance_id`, `class_id`, `label`, `confidence`, `box`, `area`) with an int32 object-number mask and the
  per-pixel mask probability. Run option `mask_threshold` (default 0.5). ABI stays v1.
- Anomaly models (task `anomaly`): models trained on normal images only give patch distances
  per tile ([B,rows,cols], output `anomaly_map`). The SDK scans the whole image with the
  contract's `extensions.anomaly_scan` (pixel-area shrink, overlapping tiles), scores it with the
  mean of the largest distances, judges it against the model's threshold (run option
  `anomaly_threshold` to override) and returns a 0..1 anomaly map through
  `ci_result_activation_map` (Python `anomaly_map`, C# `ActivationMap`).
- Feature models (task `features`): the SDK returns the model's feature vectors as they are,
  one vector per image (layout `NC`, [B,C]) or one per cell of a grid over the image
  (layout `NPC`, [B,P,C], optional `grid`). Python `extract_features`, C# `Features`,
  C `ci_result_tensor`.
- Batch runs for every task: `ci_run_batch` (Python `inference_batch`, C# `InferBatch`) runs
  equally sized images with the same options and per-image parameters. Feature models with a
  dynamic batch axis run all images in one session run.
- Output validation runs without a per-value allocation, so large outputs are checked faster.
- The packaged runtime is found under site-packages when the Python package is installed editable.
- ABI stays v1; only functions were added.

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
