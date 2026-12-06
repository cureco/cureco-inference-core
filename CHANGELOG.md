# Changelog

## Unreleased

- Classification results list every class, highest confidence first, with class_id.
- Tiled (sliced) inference for detection and segmentation: overlapping windows, class-wise merging
  of detections (IoS/IoU), probability averaging for segmentation (`ci_run_with_options`,
  Python `tiling=`/`merge=`/`max_detections=`, C# `InferWithOptions`).
- Per-pixel segmentation confidence (`ci_result_confidence`, Python `confidence`, C# `Confidence`).
- ABI stays v1; only functions were added.

## 0.2.0

- Common native inference with C, C++, Python and C# interfaces.
- Platform wheel and NuGet packaging with native runtime notices.
- Packaged-SDK minimal examples in all four languages.
- C# WPF app, Visual Studio solution, authenticated local API and headless startup.
- Public model contract, integration and build documentation.
- Compact application layout and persistent API tokens with explicit regeneration.
- Initial Windows x64 CPU distribution as an explicitly unsigned ZIP.
