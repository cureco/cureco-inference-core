#ifndef CURECO_INFERENCE_H
#define CURECO_INFERENCE_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32)
#ifdef CURECO_BUILD
#define CI_API __declspec(dllexport)
#else
#define CI_API __declspec(dllimport)
#endif
#else
#define CI_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct ci_engine ci_engine;
typedef struct ci_result ci_result;
/* ABI v1. UTF-8 strings. Status 0 = success, 1 = error; outputs null on failure.
 * Error text belongs to the calling thread, valid until its next API operation.
 * Handles must not be destroyed while another thread uses them.
 * Engine runs are serialized. A result owns its JSON and mask until destroyed. */
CI_API uint32_t ci_abi_version(void);
CI_API const char *ci_last_error(void);
/* JSON provider list owned by library, or null on error. */
CI_API const char *ci_available_providers(void);
/* options_json: null or a JSON object. "providers" is "auto" (default: first available NPU/GPU,
 * CPU for unsupported operators, CPU alone if no accelerator loads) or a list of provider names.
 * See docs/sdk/providers.md for allow_cpu_fallback, device_id and provider_options. */
CI_API int ci_create(const char *model_path, const char *options_json, ci_engine **out);
/* Raw ONNX metadata as JSON string values. CPU session without inference
   adapter validation. Caller releases *out with ci_result_destroy. */
CI_API int ci_read_metadata(const char *model_path, ci_result **out);
CI_API void ci_destroy(ci_engine *engine);
CI_API const char *ci_model_info(const ci_engine *engine);
/* format: 0 RGB8, 1 BGR8, 2 GRAY8. Positive stride in bytes.
 * Input memory is borrowed only for this synchronous call. No file I/O or camera access.
 * params are float32 in parameter_names order. threshold applies only to detection. */
CI_API int ci_run(ci_engine *engine, const uint8_t *pixels, size_t bytes, int32_t width, int32_t height,
                  size_t stride, int32_t format, const float *params, size_t param_count, float threshold,
                  ci_result **out);
/* Same as ci_run with run options as a JSON object (null or "" = defaults):
 *   confidence_threshold  number in [0,1], default 0.25 (detection only)
 *   max_detections        integer >= 0, 0 = unlimited; detections are sorted by confidence
 *   activation_map_class  integer class id; the activation map is computed for this class instead
 *                         of the top class (classification models with activation maps only)
 *   mask_threshold        number in (0,1), default 0.5 (instance segmentation only): mask probability from
 *                         which a pixel belongs to an object
 *   anomaly_threshold     number > 0; judge with this score instead of the contract's threshold
 *                         (anomaly models only)
 *   tiling                object; enables tiled (sliced) inference for detection/segmentation:
 *     tile_width, tile_height  window size in source pixels (1..32768); default = the contract's
 *                              extensions.tiling, else the model input size
 *     overlap                  fraction of a window shared with its neighbour, [0,0.9], default 0.2
 *     include_full_image       also run on the whole image; default true for detection
 *   merge                 object; how tiled detections are merged (class-wise greedy suppression):
 *     metric     "ios" (intersection over smaller box, default) or "iou"
 *     threshold  (0,1], default 0.5
 * Tiled segmentation averages class probabilities where windows overlap.
 * Unknown keys are rejected. Result JSON has "tiles" when tiling was requested.
 * Anomaly models (task "anomaly") scan the whole image as the contract's extensions.anomaly_scan
 * describes. Result JSON: {"task", "score", "threshold", "anomalous", "tiles",
 * "anomaly_map": {"width", "height"}}; the 0..1 map is read with ci_result_activation_map. */
CI_API int ci_run_with_options(ci_engine *engine, const uint8_t *pixels, size_t bytes, int32_t width,
                               int32_t height, size_t stride, int32_t format, const float *params,
                               size_t param_count, const char *options_json, ci_result **out);
/* Runs image_count equally sized images with the same options (those of ci_run_with_options).
 * Image i starts at pixels + i * image_stride bytes; width, height, stride and format apply to every
 * image and bytes covers all of them. params holds param_count = image_count * parameter count floats,
 * image by image (0 for models without parameters).
 * Feature models (task "features") run the images in one session run when the input batch axis is
 * dynamic, otherwise one run per image. Result JSON: {"task", "shape": [image_count, ...], "layout",
 * "grid" if declared}; the values are read with ci_result_tensor.
 * Other tasks: {"task", "images": [the ci_run_with_options result of each image, without "task"]}.
 * Segmentation masks and confidences, and classification activation maps, are those of every image
 * one after another (image_count planes of the size the image's JSON gives).
 * ci_run_batch and ci_result_tensor were added in release 0.4.0 without changing the ABI version:
 * check that both symbols exist before use. */
CI_API int ci_run_batch(ci_engine *engine, const uint8_t *pixels, size_t bytes, int32_t width, int32_t height,
                        size_t stride, int32_t format, size_t image_count, size_t image_stride,
                        const float *params, size_t param_count, const char *options_json, ci_result **out);
CI_API const char *ci_result_json(const ci_result *result);
/* Features as float32, row-major in the JSON "shape"; otherwise null. Owned by the result.
 * ci_run on a feature model gives a batch of one. */
CI_API const float *ci_result_tensor(const ci_result *result, size_t *count);
/* Segmentation mask is int32, row-major, in original image coordinates; otherwise null.
 * Instance segmentation: object numbers (0 = none, k = the k-th entry of the JSON "instances"); objects
 * overlap nowhere, a shared pixel goes to the more confident object. */
CI_API const int32_t *ci_result_mask(const ci_result *result, size_t *count);
/* Segmentation per-pixel confidence of the mask class (instance segmentation: mask probability of the
 * pixel's object, 0 where none), float32 in [0,1], same layout as the mask; otherwise null. */
CI_API const float *ci_result_confidence(const ci_result *result, size_t *count);
/* Classification activation map of the top class (or of options' activation_map_class), float32 row-major, 0..1 (1 = strongest), when the
 * model declares the class_activation_map contract extension; for anomaly models the anomaly map
 * (0..1, 1 = most anomalous) over the scaled image; otherwise null. The grid covers the
 * whole input image. Owned by the result. */
CI_API const float *ci_result_activation_map(const ci_result *result, int32_t *width, int32_t *height);
CI_API void ci_result_destroy(ci_result *result);
#ifdef __cplusplus
}
#endif
#endif
