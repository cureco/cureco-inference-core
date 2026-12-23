#include "cureco/inference.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif
using json = nlohmann::json;
static thread_local std::string last_error;
// Error text as valid UTF-8. ONNX Runtime passes Windows messages on in the system code page (for
// example Japanese in CP932), which JSON and the language bindings cannot take.
static std::string error_text(const std::exception &ex) {
    std::string text = ex.what();
    try {
        (void)json(text).dump();
        return text;
    } catch (const json::type_error &) {
    }
#if defined(_WIN32)
    std::wstring wide(text.size(), L'\0'); // never more UTF-16 units than bytes
    wide.resize(MultiByteToWideChar(CP_ACP, 0, text.data(), static_cast<int>(text.size()), wide.data(),
                                    static_cast<int>(wide.size())));
    std::string utf8(wide.size() * 3, '\0');
    utf8.resize(WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), utf8.data(),
                                    static_cast<int>(utf8.size()), nullptr, nullptr));
    if (!utf8.empty())
        return utf8;
#endif
    return json::parse(json(text).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}
// The const char * overload keeps checks inside per-value loops free of string allocations.
static void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
static void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}
static void only_keys(const json &object, std::initializer_list<const char *> allowed, const std::string &where) {
    require(object.is_object(), where + " must be an object");
    for (auto &item : object.items())
        require(std::any_of(allowed.begin(), allowed.end(), [&](const char *k) { return item.key() == k; }),
                "Unknown option: " + where + "." + item.key());
}
// Kept until the process ends, so that engines released late can still use it.
static Ort::Env &environment() {
    static Ort::Env *env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "Cureco");
    return *env;
}
static size_t product(size_t a, size_t b) {
    require(!b || a <= std::numeric_limits<size_t>::max() / b, "Image size overflow");
    return a * b;
}
struct ci_result {
    std::string text;
    std::vector<int32_t> mask;
    std::vector<float> confidence;
    std::vector<float> activation;
    int32_t activation_width = 0, activation_height = 0;
    std::vector<Ort::Value> outputs;  // features of one session run stay in its output tensor
    std::vector<float> owned_tensor;  // features gathered from several session runs
    const float *tensor = nullptr;
    size_t tensor_size = 0;
};
struct ci_engine {
    std::unique_ptr<Ort::Session> session;
    json metadata, contract, classes;
    std::string task, info, provider_selection;
    std::vector<std::string> providers, provider_failures;
    std::vector<std::string> inputs, outputs;
    std::string activation_output;
    std::vector<int64_t> image_shape;
    int64_t param_dim = 0;
    bool has_params = false;
    bool batch_dynamic = false;
    int tile_width = 0, tile_height = 0;
    // Anomaly models (task "anomaly"): how a whole image is scanned with the model's tiles.
    double anomaly_scale = 1.0, anomaly_threshold = 0.0;
    int anomaly_stride = 0;
    int64_t anomaly_top_k = 1, grid_rows = 0, grid_cols = 0;
    std::array<float, 3> mean{0, 0, 0}, stddev{1, 1, 1};
    std::mutex mutex;
};
static json signature(Ort::Session &s, bool input) {
    Ort::AllocatorWithDefaultOptions allocator;
    json items = json::array();
    size_t count = input ? s.GetInputCount() : s.GetOutputCount();
    for (size_t i = 0; i < count; ++i) {
        auto name = input ? s.GetInputNameAllocated(i, allocator) : s.GetOutputNameAllocated(i, allocator);
        auto type = input ? s.GetInputTypeInfo(i) : s.GetOutputTypeInfo(i);
        auto tensor = type.GetTensorTypeAndShapeInfo();
        auto shape = tensor.GetShape();
        std::vector<const char *> symbols(shape.size());
        tensor.GetSymbolicDimensions(symbols.data(), symbols.size());
        json dims = json::array();
        for (size_t d = 0; d < shape.size(); ++d) {
            if (shape[d] >= 0)
                dims.push_back(shape[d]);
            else if (symbols[d] && *symbols[d])
                dims.push_back(symbols[d]);
            else
                dims.push_back(nullptr);
        }
        auto dt = tensor.GetElementType();
        std::string dtype = dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT   ? "float"
                            : dt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? "int64"
                                                                        : "unsupported";
        items.push_back({{"name", name.get()}, {"shape", dims}, {"dtype", dtype}});
    }
    return items;
}
// Models are read here and passed to ONNX Runtime as bytes: some Windows builds
// convert file paths to the ANSI code page and reject non-ASCII names.
// Models with external data files are therefore not supported.
static std::vector<char> read_model(const char *path) {
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    require(file.good(), std::string("Cannot open model file: ") + path);
    auto size = static_cast<std::streamsize>(file.tellg());
    require(size > 0, std::string("Model file is empty: ") + path);
    std::vector<char> data(static_cast<size_t>(size));
    file.seekg(0);
    require(static_cast<bool>(file.read(data.data(), size)), std::string("Cannot read model file: ") + path);
    return data;
}
// Accelerated providers tried by "auto", most specific first. TensorRT is left
// out because building its engines can take minutes; request it explicitly.
static const std::vector<std::string> &auto_order() {
    static const std::vector<std::string> order{
        "QNNExecutionProvider",    "VitisAIExecutionProvider", "OpenVINOExecutionProvider",
        "CUDAExecutionProvider",   "DmlExecutionProvider",     "CoreMLExecutionProvider",
        "MIGraphXExecutionProvider"};
    return order;
}
// Providers appended through the generic ONNX Runtime registration API.
static bool generic_provider(const std::string &provider) {
    static const std::vector<std::string> names{
        "OpenVINOExecutionProvider", "QNNExecutionProvider",  "VitisAIExecutionProvider",
        "CoreMLExecutionProvider",   "XnnpackExecutionProvider", "WebGpuExecutionProvider"};
    return std::find(names.begin(), names.end(), provider) != names.end();
}
// DirectML is appended through its provider API, looked up at run time so the
// SDK builds against any ONNX Runtime package without DirectML headers.
static void append_directml(Ort::SessionOptions &opts, int device_id) {
    struct DmlApi {
        OrtStatus *(ORT_API_CALL *append)(OrtSessionOptions *, int);
    };
    const void *api = nullptr;
    Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, &api));
    require(api != nullptr, "DirectML provider API is unavailable");
    Ort::ThrowOnError(static_cast<const DmlApi *>(api)->append(opts, device_id));
}
// ONNX Runtime numbers DirectML devices in DXGI order, where 0 is the GPU of the primary display:
// often the slow integrated one on a PC that also has a graphics card. Without a device_id, use the
// GPU Windows ranks first for performance. Returns 0, the ONNX Runtime default, if that is unknown.
static int default_directml_device() {
#if defined(_WIN32)
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory6> factory;
    ComPtr<IDXGIAdapter1> best, adapter;
    DXGI_ADAPTER_DESC1 wanted{}, desc{};
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) ||
        FAILED(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&best))) ||
        FAILED(best->GetDesc1(&wanted)))
        return 0;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf())); ++i)
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.AdapterLuid.LowPart == wanted.AdapterLuid.LowPart &&
            desc.AdapterLuid.HighPart == wanted.AdapterLuid.HighPart)
            return static_cast<int>(i);
#endif
    return 0;
}
static std::unordered_map<std::string, std::string> provider_options(const json &config,
                                                                     const std::string &provider) {
    std::unordered_map<std::string, std::string> values;
    auto all = config.value("provider_options", json::object());
    require(all.is_object(), "provider_options must be an object");
    auto own = all.value(provider, json::object());
    require(own.is_object(), "provider_options entries must be objects");
    for (auto &[key, value] : own.items())
        values[key] = value.is_string() ? value.get<std::string>() : value.dump();
    if (provider == "QNNExecutionProvider" && !values.count("backend_path"))
#if defined(_WIN32)
        values["backend_path"] = "QnnHtp.dll";
#else
        values["backend_path"] = "libQnnHtp.so";
#endif
    return values;
}
static std::unique_ptr<Ort::Session> open_session(const json &config, const char *path,
                                                  const std::vector<std::string> &providers, bool allow_cpu) {
    environment(); // Providers log while being appended, so the environment must exist first.
    Ort::SessionOptions opts;
    if (!allow_cpu)
        opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    std::string cache = config.value("engine_cache_path", std::string());
    for (auto &provider : providers) {
        if (provider == "CPUExecutionProvider")
            require(allow_cpu, "CPU provider conflicts with disabled fallback");
        else if (provider == "CUDAExecutionProvider") {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = config.value("device_id", 0);
            cuda.gpu_mem_limit = std::numeric_limits<size_t>::max();
            cuda.do_copy_in_default_stream = 1;
            opts.AppendExecutionProvider_CUDA(cuda);
        } else if (provider == "TensorrtExecutionProvider") {
            OrtTensorRTProviderOptions trt{};
            trt.device_id = config.value("device_id", 0);
            trt.trt_max_workspace_size = config.value("trt_max_workspace_size", size_t(1) << 30);
            trt.trt_max_partition_iterations = 1000;
            trt.trt_min_subgraph_size = 1;
            trt.trt_fp16_enable = config.value("fp16", false);
            trt.trt_engine_cache_enable = !cache.empty();
            trt.trt_engine_cache_path = cache.c_str();
            opts.AppendExecutionProvider_TensorRT(trt);
        } else if (provider == "DmlExecutionProvider") {
            // DirectML does not support memory patterns or parallel execution.
            opts.DisableMemPattern();
            opts.SetExecutionMode(ORT_SEQUENTIAL);
            append_directml(opts, config.contains("device_id") ? config.value("device_id", 0)
                                                               : default_directml_device());
        } else if (generic_provider(provider))
            opts.AppendExecutionProvider(provider, provider_options(config, provider));
        else
            throw std::runtime_error("Provider not yet supported by native SDK: " + provider);
    }
    auto model = read_model(path);
    return std::make_unique<Ort::Session>(environment(), model.data(), model.size(), opts);
}
// A declared signature matches the session when names, dtypes and ranks agree and
// every fixed dimension is equal. A symbolic or unknown declared dimension accepts
// any value: ONNX Runtime may resolve it to a constant through shape inference.
static bool compatible(const json &declared, const json &actual) {
    if (!declared.is_array() || declared.size() != actual.size())
        return false;
    for (size_t i = 0; i < actual.size(); ++i) {
        auto &d = declared[i], &a = actual[i];
        if (!d.is_object() || d.value("name", json()) != a["name"] || d.value("dtype", json()) != a["dtype"])
            return false;
        auto shape = d.value("shape", json());
        if (!shape.is_array() || shape.size() != a["shape"].size())
            return false;
        for (size_t k = 0; k < shape.size(); ++k)
            if (shape[k].is_number_integer() && shape[k] != a["shape"][k])
                return false;
    }
    return true;
}
static void load(ci_engine &e, const char *path, const char *options) {
    auto config = json::parse(options ? options : "{}");
    require(config.is_object(), "Options must be a JSON object");
    auto available = Ort::GetAvailableProviders();
    bool allow_cpu = config.value("allow_cpu_fallback", true);
    json requested = config.value("providers", json("auto"));
    std::vector<std::vector<std::string>> attempts;
    std::string selection;
    std::vector<std::string> failures;
    if (requested.is_string()) {
        require(requested == "auto", "providers must be \"auto\" or a list of provider names");
        selection = "auto";
        // One accelerator at a time with CPU for unsupported nodes, then CPU alone.
        for (auto &provider : auto_order())
            if (std::find(available.begin(), available.end(), provider) != available.end())
                attempts.push_back(allow_cpu ? std::vector<std::string>{provider, "CPUExecutionProvider"}
                                             : std::vector<std::string>{provider});
        if (allow_cpu)
            attempts.push_back({"CPUExecutionProvider"});
        require(!attempts.empty(), "No accelerated provider is available and CPU fallback is disabled");
    } else {
        require(requested.is_array() && !requested.empty(), "At least one execution provider is required");
        selection = "explicit";
        std::vector<std::string> list;
        for (auto &item : requested) {
            require(item.is_string(), "Provider names must be strings");
            auto provider = item.get<std::string>();
            require(std::find(available.begin(), available.end(), provider) != available.end(),
                    "Unavailable provider: " + provider);
            list.push_back(provider);
        }
        attempts.push_back(list);
    }
    for (auto &providers : attempts) {
        try {
            e.session = open_session(config, path, providers, allow_cpu);
            e.providers = providers;
            break;
        } catch (const std::exception &ex) {
            // Explicit requests fail loudly; auto moves on to the next device.
            if (selection == "explicit")
                throw;
            failures.push_back(providers.front() + ": " + error_text(ex));
        }
    }
    if (!e.session) {
        std::string message = "No execution provider could load the model";
        for (auto &f : failures)
            message += "; " + f;
        throw std::runtime_error(message);
    }
    e.provider_selection = selection;
    e.provider_failures = failures;
    Ort::AllocatorWithDefaultOptions allocator;
    auto meta = e.session->GetModelMetadata();
    e.metadata = json::object();
    for (auto &key : meta.GetCustomMetadataMapKeysAllocated(allocator)) {
        auto raw = meta.LookupCustomMetadataMapAllocated(key.get(), allocator);
        auto value = json::parse(raw.get(), nullptr, false);
        if (value.is_discarded())
            value = std::string(raw.get());
        e.metadata[key.get()] = value;
    }
    auto ins = signature(*e.session, true), outs = signature(*e.session, false);
    e.contract = e.metadata.value("cureco_contract", json());
    e.task = e.metadata.value("dataset_type", std::string("classification"));
    if (!e.contract.is_null()) {
        auto &c = e.contract;
        require(c.is_object() && c.contains("schema_version") && c["schema_version"].is_number_integer() &&
                    c["schema_version"] == 1,
                "Unsupported Cureco contract version");
        e.task = c.at("task").get<std::string>();
        require(!e.metadata.contains("dataset_type") || e.metadata["dataset_type"] == e.task,
                "Task metadata mismatch");
        require(c.value("image_layout", "") == "NCHW", "Only NCHW is supported");
        require(compatible(c.at("inputs"), ins) && compatible(c.at("outputs"), outs), "ONNX signature mismatch");
    } else
        require(e.task == "classification" || e.task.empty(), "Detection/segmentation require a v1 contract");
    if (e.task.empty())
        e.task = "classification";
    require(e.task == "classification" || e.task == "detection" || e.task == "segmentation" ||
                e.task == "instance_segmentation" || e.task == "features" || e.task == "anomaly",
            "Unsupported task");
    bool image_found = false;
    for (size_t i = 0; i < ins.size(); ++i) {
        auto name = ins[i]["name"].get<std::string>();
        e.inputs.push_back(name);
        auto shape = e.session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        require(ins[i]["dtype"] == "float", "Inputs must be float32");
        if (name == "img_tensor") {
            require(shape.size() == 4 && (shape[0] == 1 || shape[0] < 0) && shape[1] == 3 && shape[2] > 0 &&
                        shape[3] > 0,
                    "Expected single-image RGB NCHW input");
            require(shape[2] <= 32768 && shape[3] <= 32768, "Model image dimensions exceed SDK limit");
            e.image_shape = {1, 3, shape[2], shape[3]};
            e.batch_dynamic = shape[0] < 0;
            image_found = true;
        } else {
            require(e.task == "classification" && name == "param_tensor" && shape.size() == 2 &&
                        (shape[0] == 1 || shape[0] < 0) && shape[1] >= 0,
                    "Unsupported auxiliary input");
            e.has_params = true;
            e.param_dim = shape[1];
        }
    }
    require(image_found, "Missing img_tensor");
    for (auto &o : outs)
        e.outputs.push_back(o["name"]);
    json normalization = nullptr;
    auto legacy = e.metadata.value("preprocessing", json::object());
    if (legacy.is_object() && !legacy.value("normalize_mean", json()).is_null() &&
        !legacy.value("normalize_std", json()).is_null())
        normalization = {{"mean", legacy["normalize_mean"]}, {"std", legacy["normalize_std"]}};
    if (!e.contract.is_null() && !e.contract.value("preprocessing", json()).is_null()) {
        auto p = e.contract["preprocessing"], r = p.at("resize");
        require(p.value("location", "") == "outside_graph" && p.value("color", "") == "RGB" &&
                    p.at("scale") == 1.0 / 255 && r.value("mode", "") == "stretch" &&
                    r.value("interpolation", "") == "bicubic" && r.value("antialias", false),
                "Unsupported preprocessing");
        require(r.at("size") == json::array({e.image_shape[2], e.image_shape[3]}), "Resize size mismatch");
        require(p.value("normalization", json()) == normalization, "Normalization metadata mismatch");
    }
    if (!normalization.is_null()) {
        require(normalization["mean"].size() == 3 && normalization["std"].size() == 3,
                "Expected three normalization channels");
        for (size_t i = 0; i < 3; ++i) {
            e.mean[i] = normalization["mean"][i];
            e.stddev[i] = normalization["std"][i];
            require(std::isfinite(e.mean[i]) && std::isfinite(e.stddev[i]) && e.stddev[i] > 0,
                    "Invalid normalization");
        }
    }
    if (e.metadata.contains("parameter_names")) {
        auto names = e.metadata["parameter_names"];
        require(names.is_array(), "parameter_names must be an array");
        std::vector<std::string> unique;
        for (auto &n : names) {
            require(n.is_string() && !n.get<std::string>().empty(), "Invalid parameter name");
            unique.push_back(n);
        }
        std::sort(unique.begin(), unique.end());
        require(std::adjacent_find(unique.begin(), unique.end()) == unique.end(),
                "Duplicate parameter names");
        require(!e.has_params || names.size() == static_cast<size_t>(e.param_dim),
                "Parameter names/dimension mismatch");
        require(!e.metadata.contains("num_params") || e.metadata["num_params"] == names.size(),
                "num_params mismatch");
    }
    auto semantics = e.contract.is_null() ? json() : e.contract.value("output_semantics", json());
    if (e.task == "features") {
        // Embeddings straight from the model: one vector per image ([B,C], layout "NC") or one vector per
        // cell of a grid over the image ([B,P,C], layout "NPC", optionally with the grid's [rows, cols]).
        require(e.outputs == std::vector<std::string>{"features"} && outs[0]["dtype"] == "float",
                "Feature models need one float output named features");
        auto shape = e.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        require(semantics.is_object() && semantics.value("features", json()) == "embeddings",
                "Unsupported feature semantics");
        auto layout = semantics.value("layout", json());
        require(layout == "NC" || layout == "NPC", "Feature layout must be NC or NPC");
        require(shape.size() == (layout == "NC" ? 2u : 3u), "Feature output rank does not match the layout");
        for (auto &item : semantics.items())
            require(item.key() == "features" || item.key() == "layout" || (item.key() == "grid" && layout == "NPC"),
                    "Unknown feature semantics: " + item.key());
        if (semantics.contains("grid")) {
            auto grid = semantics["grid"];
            require(grid.is_array() && grid.size() == 2 && grid[0].is_number_integer() &&
                        grid[1].is_number_integer() && grid[0].get<int64_t>() > 0 && grid[1].get<int64_t>() > 0,
                    "Invalid feature grid");
            require(shape[1] < 0 || grid[0].get<int64_t>() * grid[1].get<int64_t>() == shape[1],
                    "Feature grid does not match the number of vectors");
        }
    } else if (e.task == "anomaly") {
        // Patch distances to a memory of normal images: [B,rows,cols] per input tile. The contract's
        // extensions.anomaly_scan tells how a whole image is scanned and scored (see run_anomaly).
        require(!e.has_params, "Anomaly models take no auxiliary input");
        require(e.outputs == std::vector<std::string>{"anomaly_map"} && outs[0]["dtype"] == "float",
                "Anomaly models need one float output named anomaly_map");
        auto shape = e.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 3, "anomaly_map must be [batch, rows, cols]");
        require(semantics.is_object() && semantics.size() == 2 &&
                    semantics.value("anomaly_map", json()) == "patch_distance" && semantics.contains("grid"),
                "Unsupported anomaly semantics");
        auto grid = semantics["grid"];
        require(grid.is_array() && grid.size() == 2 && grid[0].is_number_integer() && grid[1].is_number_integer() &&
                    grid[0].get<int64_t>() > 0 && grid[1].get<int64_t>() > 0 && grid[0].get<int64_t>() <= 4096 &&
                    grid[1].get<int64_t>() <= 4096,
                "Invalid anomaly grid");
        e.grid_rows = grid[0].get<int64_t>();
        e.grid_cols = grid[1].get<int64_t>();
        require((shape[1] < 0 || shape[1] == e.grid_rows) && (shape[2] < 0 || shape[2] == e.grid_cols),
                "Anomaly grid does not match anomaly_map");
        auto extensions = e.contract.value("extensions", json::object());
        require(extensions.is_object() && extensions.contains("anomaly_scan"), "Anomaly models need extensions.anomaly_scan");
        auto scan = extensions["anomaly_scan"];
        only_keys(scan, {"image_scale", "tile_stride", "score", "top_k", "threshold"}, "anomaly_scan");
        require(scan.value("score", json()) == "top_k_mean", "anomaly_scan.score must be top_k_mean");
        require(scan.contains("image_scale") && scan["image_scale"].is_number() &&
                    scan["image_scale"].get<double>() > 0 && scan["image_scale"].get<double>() <= 1,
                "anomaly_scan.image_scale must be in (0,1]");
        e.anomaly_scale = scan["image_scale"].get<double>();
        int tile = static_cast<int>(std::min(e.image_shape[2], e.image_shape[3]));
        require(scan.contains("tile_stride") && scan["tile_stride"].is_number_integer() &&
                    scan["tile_stride"].get<int64_t>() >= 1 && scan["tile_stride"].get<int64_t>() <= tile,
                "anomaly_scan.tile_stride must be an integer in [1, tile size]");
        e.anomaly_stride = scan["tile_stride"].get<int>();
        require(scan.contains("top_k") && scan["top_k"].is_number_integer() && scan["top_k"].get<int64_t>() >= 1,
                "anomaly_scan.top_k must be a positive integer");
        e.anomaly_top_k = scan["top_k"].get<int64_t>();
        require(scan.contains("threshold") && scan["threshold"].is_number() &&
                    std::isfinite(scan["threshold"].get<double>()) && scan["threshold"].get<double>() > 0,
                "anomaly_scan.threshold must be a positive number");
        e.anomaly_threshold = scan["threshold"].get<double>();
    } else if (e.task == "detection") {
        require(e.outputs == std::vector<std::string>{"boxes", "labels", "scores"},
                "Unsupported detection outputs");
        require(outs[0]["dtype"] == "float" && outs[1]["dtype"] == "int64" && outs[2]["dtype"] == "float",
                "Unsupported detection dtypes");
        require(semantics == json({{"boxes", "xyxy"},
                                   {"coordinate_space", "input_image_pixels"},
                                   {"labels", "zero_based_class_id"},
                                   {"scores", "confidence"}}),
                "Unsupported detection semantics");
        auto nms = e.contract.value("nms", std::string());
        require(nms == "inside_graph" || nms == "not_applied", "Unknown NMS policy");
    } else if (e.task == "instance_segmentation") {
        // Detections with one mask per object: masks [N,1,h,w] (or [1,N,h,w] with batched boxes), each the
        // object's probability over its own box, as Mask R-CNN style heads produce them.
        require(e.outputs == std::vector<std::string>{"boxes", "labels", "scores", "masks"},
                "Unsupported instance segmentation outputs");
        require(outs[0]["dtype"] == "float" && outs[1]["dtype"] == "int64" && outs[2]["dtype"] == "float" &&
                    outs[3]["dtype"] == "float",
                "Unsupported instance segmentation dtypes");
        require(semantics == json({{"boxes", "xyxy"},
                                   {"coordinate_space", "input_image_pixels"},
                                   {"labels", "zero_based_class_id"},
                                   {"scores", "confidence"},
                                   {"masks", "box_probability"}}),
                "Unsupported instance segmentation semantics");
        auto nms = e.contract.value("nms", std::string());
        require(nms == "inside_graph" || nms == "not_applied", "Unknown NMS policy");
        auto shape = e.session->GetOutputTypeInfo(3).GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 4, "Instance masks must have rank 4");
    } else {
        // Optional declared extension: per-class activation maps [B,C,h,w] next to classification logits.
        // An output is never interpreted unless the contract declares it.
        auto extensions = e.contract.is_null() ? json::object() : e.contract.value("extensions", json::object());
        require(extensions.is_object(), "Invalid contract extensions");
        std::vector<std::string> expected{"output"};
        if (e.task == "classification" && extensions.contains("class_activation_map")) {
            auto cam = extensions["class_activation_map"];
            require(cam.is_object() && cam.value("output", json()).is_string() &&
                        cam.value("layout", std::string()) == "NCHW" && cam.value("class_axis", json()) == 1 &&
                        cam.value("values", std::string()) == "non_negative_unnormalized",
                    "Unsupported class activation map");
            e.activation_output = cam["output"].get<std::string>();
            require(!e.activation_output.empty() && e.activation_output != "output",
                    "Invalid class activation map output");
            expected.push_back(e.activation_output);
        }
        require(e.outputs == expected && outs[0]["dtype"] == "float", "Unsupported output");
        if (!e.activation_output.empty()) {
            auto shape = e.session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
            require(outs[1]["dtype"] == "float" && shape.size() == 4, "Unsupported class activation map shape");
        }
        require(e.contract.is_null() || semantics == json({{"output", "logits"}, {"class_axis", 1}}),
                "Expected class logits");
        auto shape = e.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == (e.task == "classification" ? 2u : 4u), "Unsupported output rank");
    }
    auto policy = e.contract.is_null() ? json() : e.contract.value("mask_policy", json());
    if (!policy.is_null())
        require(policy.is_object() &&
                    (policy.value("background_mode", "") == "implicit" ||
                     policy.value("background_mode", "") == "explicit") &&
                    policy.value("ignore_index", 0) == 255,
                "Unsupported mask policy");
    auto extensions = e.contract.is_null() ? json() : e.contract.value("extensions", json());
    auto tiling = extensions.is_object() ? extensions.value("tiling", json()) : json();
    if (!tiling.is_null()) {
        require(tiling.is_object() && (e.task == "detection" || e.task == "segmentation"),
                "Invalid tiling extension");
        for (auto key : {"tile_width", "tile_height"}) {
            require(tiling.contains(key) && tiling[key].is_number_integer() && tiling[key].get<int64_t>() >= 1 &&
                        tiling[key].get<int64_t>() <= 32768,
                    "Invalid tiling extension");
            (std::string(key) == "tile_width" ? e.tile_width : e.tile_height) = tiling[key].get<int>();
        }
    }
    e.classes = e.metadata.value("idx_to_class", json::object());
    require(e.classes.is_object(), "Invalid class mapping");
    e.info = json({{"task", e.task},
                   {"inputs", ins},
                   {"outputs", outs},
                   {"contract", e.contract},
                   {"classes", e.classes},
                   {"parameter_names", e.metadata.value("parameter_names", json::array())},
                   {"configured_providers", e.providers},
                   {"providers", e.providers},
                   {"provider_selection", e.provider_selection},
                   {"provider_failures", e.provider_failures},
                   {"allow_cpu_fallback", allow_cpu},
                   {"onnxruntime_version", Ort::GetVersionString()}})
                 .dump();
}
// Separable cubic convolution with scale-aware antialiasing. Quantized 22-bit
// coefficients and uint8 intermediate rounding preserve Pillow RGB resize behavior.
struct Filter {
    int start;
    std::vector<int32_t> weights;
};
static double cubic(double x) {
    x = std::abs(x);
    if (x < 1)
        return ((1.5 * x - 2.5) * x) * x + 1;
    if (x < 2)
        return ((-0.5 * x + 2.5) * x - 4) * x + 2;
    return 0;
}
static std::vector<Filter> filters(int from, int to) {
    double scale = double(from) / to, widen = std::max(1.0, scale), support = 2 * widen;
    std::vector<Filter> result;
    for (int i = 0; i < to; ++i) {
        double center = (i + 0.5) * scale;
        int begin = std::max(0, int(center - support + 0.5)),
            end = std::min(from, int(center + support + 0.5));
        std::vector<double> ws;
        double sum = 0;
        for (int j = begin; j < end; ++j) {
            double w = cubic((j - center + 0.5) / widen);
            ws.push_back(w);
            sum += w;
        }
        Filter f{begin, {}};
        for (double w : ws)
            f.weights.push_back(static_cast<int32_t>(std::round(w / sum * (1 << 22))));
        result.push_back(std::move(f));
    }
    return result;
}
static uint8_t rounded(int64_t sum) {
    return static_cast<uint8_t>(std::clamp<int64_t>((sum + (1 << 21)) >> 22, 0, 255));
}
static std::vector<float> preprocess(ci_engine &e, const uint8_t *src, int w, int h, size_t stride,
                                     int format) {
    int tw = static_cast<int>(e.image_shape[3]), th = static_cast<int>(e.image_shape[2]);
    auto fx = filters(w, tw), fy = filters(h, th);
    std::vector<uint8_t> horizontal(product(product(tw, h), 3));
    int channels = format == 2 ? 1 : 3;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < tw; ++x)
            for (int c = 0; c < 3; ++c) {
                int sc = format == 2 ? 0 : format == 1 ? 2 - c : c;
                int64_t sum = 0;
                auto &f = fx[x];
                for (size_t j = 0; j < f.weights.size(); ++j)
                    sum +=
                        int64_t(src[size_t(y) * stride + size_t(f.start + j) * channels + sc]) * f.weights[j];
                horizontal[(size_t(y) * tw + x) * 3 + c] = rounded(sum);
            }
    size_t plane = product(tw, th);
    std::vector<float> tensor(product(plane, 3));
    for (int y = 0; y < th; ++y)
        for (int x = 0; x < tw; ++x)
            for (int c = 0; c < 3; ++c) {
                int64_t sum = 0;
                auto &f = fy[y];
                for (size_t j = 0; j < f.weights.size(); ++j)
                    sum += int64_t(horizontal[((f.start + j) * size_t(tw) + x) * 3 + c]) * f.weights[j];
                tensor[c * plane + size_t(y) * tw + x] = (rounded(sum) / 255.0f - e.mean[c]) / e.stddev[c];
            }
    return tensor;
}
static std::string label(ci_engine &e, int64_t id) {
    return e.classes.value(std::to_string(id), std::string("unknown"));
}
// Activation map of one class, scaled by its own maximum to 0..1. Covers the whole input image
// (stretch resize), so callers can draw it over the original image at any resolution.
static json activation_map(ci_result &result, const Ort::Value &value, int64_t id, int64_t classes) {
    auto shape = value.GetTensorTypeAndShapeInfo().GetShape();
    require(shape.size() == 4 && shape[0] == 1 && shape[1] == classes && shape[2] > 0 && shape[3] > 0 &&
                shape[2] <= 32768 && shape[3] <= 32768,
            "Invalid class activation map shape");
    size_t plane = product(static_cast<size_t>(shape[2]), static_cast<size_t>(shape[3]));
    auto source = value.GetTensorData<float>() + static_cast<size_t>(id) * plane;
    result.activation.assign(plane, 0.0f);
    float peak = 0;
    for (size_t i = 0; i < plane; ++i) {
        require(std::isfinite(source[i]), "Non-finite class activation map");
        result.activation[i] = std::max(source[i], 0.0f);
        peak = std::max(peak, result.activation[i]);
    }
    if (peak > 0)
        for (auto &v : result.activation)
            v /= peak;
    result.activation_width = static_cast<int32_t>(shape[3]);
    result.activation_height = static_cast<int32_t>(shape[2]);
    return {{"class_id", id}, {"width", shape[3]}, {"height", shape[2]}};
}
struct Tiling {
    bool enabled = false;
    int tile_width = 0, tile_height = 0;
    double overlap = 0.2;
    bool include_full_image = false;
};
struct RunOptions {
    float threshold = 0.25f;
    Tiling tiling;
    bool ios = true;
    double merge_threshold = 0.5;
    size_t max_detections = 0;
    bool sorted = false;
    int64_t activation_class = -1;  // -1: the top class
    double anomaly_threshold = -1;  // < 0: the threshold in the model's contract
    float mask_threshold = 0.5f;    // instance segmentation: mask probability that counts as the object
};
static RunOptions parse_options(const ci_engine &e, const char *text) {
    RunOptions o;
    o.sorted = true;
    auto config = json::parse(text && *text ? text : "{}");
    only_keys(config,
              {"confidence_threshold", "tiling", "merge", "max_detections", "activation_map_class",
               "mask_threshold", "anomaly_threshold"},
              "options");
    if (config.contains("anomaly_threshold")) {
        require(e.task == "anomaly", "anomaly_threshold applies only to anomaly models");
        require(config["anomaly_threshold"].is_number() && std::isfinite(config["anomaly_threshold"].get<double>()) &&
                    config["anomaly_threshold"].get<double>() > 0,
                "anomaly_threshold must be a positive number");
        o.anomaly_threshold = config["anomaly_threshold"].get<double>();
    }
    if (config.contains("mask_threshold")) {
        require(e.task == "instance_segmentation", "mask_threshold applies only to instance segmentation");
        require(config["mask_threshold"].is_number(), "mask_threshold must be a number");
        o.mask_threshold = config["mask_threshold"].get<float>();
        require(std::isfinite(o.mask_threshold) && o.mask_threshold > 0 && o.mask_threshold < 1,
                "mask_threshold must be in (0,1)");
    }
    if (config.contains("activation_map_class")) {
        require(e.task == "classification" && !e.activation_output.empty(),
                "activation_map_class requires a model with class activation maps");
        require(config["activation_map_class"].is_number_integer() && config["activation_map_class"].get<int64_t>() >= 0,
                "activation_map_class must be a non-negative integer");
        o.activation_class = config["activation_map_class"].get<int64_t>();
    }
    if (config.contains("confidence_threshold")) {
        require(config["confidence_threshold"].is_number(), "confidence_threshold must be a number");
        o.threshold = config["confidence_threshold"].get<float>();
    }
    if (config.contains("max_detections")) {
        require(config["max_detections"].is_number_integer() && config["max_detections"].get<int64_t>() >= 0,
                "max_detections must be a non-negative integer");
        o.max_detections = config["max_detections"].get<size_t>();
    }
    auto tiling = config.value("tiling", json());
    if (!tiling.is_null()) {
        only_keys(tiling, {"tile_width", "tile_height", "overlap", "include_full_image"}, "tiling");
        require(e.task == "detection" || e.task == "segmentation",
                "Tiling applies only to detection and segmentation");
        auto &t = o.tiling;
        t.enabled = true;
        t.tile_width = e.tile_width ? e.tile_width : static_cast<int>(e.image_shape[3]);
        t.tile_height = e.tile_height ? e.tile_height : static_cast<int>(e.image_shape[2]);
        t.include_full_image = e.task == "detection";
        for (auto key : {"tile_width", "tile_height"})
            if (tiling.contains(key)) {
                require(tiling[key].is_number_integer() && tiling[key].get<int64_t>() >= 1 &&
                            tiling[key].get<int64_t>() <= 32768,
                        std::string(key) + " must be an integer in [1,32768]");
                (std::string(key) == "tile_width" ? t.tile_width : t.tile_height) = tiling[key].get<int>();
            }
        if (tiling.contains("overlap")) {
            require(tiling["overlap"].is_number(), "overlap must be a number");
            t.overlap = tiling["overlap"].get<double>();
        }
        require(std::isfinite(t.overlap) && t.overlap >= 0 && t.overlap <= 0.9, "overlap must be in [0,0.9]");
        if (tiling.contains("include_full_image")) {
            require(tiling["include_full_image"].is_boolean(), "include_full_image must be a boolean");
            t.include_full_image = tiling["include_full_image"].get<bool>();
        }
    }
    auto merge = config.value("merge", json());
    if (!merge.is_null()) {
        only_keys(merge, {"metric", "threshold"}, "merge");
        auto metric = merge.value("metric", std::string("ios"));
        require(metric == "ios" || metric == "iou", "merge.metric must be ios or iou");
        o.ios = metric == "ios";
        if (merge.contains("threshold")) {
            require(merge["threshold"].is_number(), "merge.threshold must be a number");
            o.merge_threshold = merge["threshold"].get<double>();
        }
        require(std::isfinite(o.merge_threshold) && o.merge_threshold > 0 && o.merge_threshold <= 1,
                "merge.threshold must be in (0,1]");
    }
    return o;
}
// Overlapping windows; the last window is aligned to the far edge so every pixel is covered.
static std::vector<int> window_starts(int length, int tile, double overlap) {
    if (length <= tile)
        return {0};
    int step = std::max(1, static_cast<int>(std::lround(tile * (1.0 - overlap))));
    std::vector<int> starts;
    for (int s = 0; s + tile < length; s += step)
        starts.push_back(s);
    starts.push_back(length - tile);
    starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
    return starts;
}
struct Region {
    int x, y, w, h;
};
static std::vector<Region> regions_for(const RunOptions &o, int w, int h) {
    if (!o.tiling.enabled)
        return {{0, 0, w, h}};
    int tw = std::min(o.tiling.tile_width, w), th = std::min(o.tiling.tile_height, h);
    std::vector<Region> regions;
    for (int y : window_starts(h, th, o.tiling.overlap))
        for (int x : window_starts(w, tw, o.tiling.overlap))
            regions.push_back({x, y, tw, th});
    bool whole = regions.size() == 1 && regions[0].w == w && regions[0].h == h;
    if (o.tiling.include_full_image && !whole)
        regions.push_back({0, 0, w, h});
    require(regions.size() <= 4096, "Too many tiles; increase tile size or reduce overlap");
    return regions;
}
struct Detection {
    int64_t id;
    float score;
    std::array<double, 4> box;
};
static double overlap_ratio(const Detection &a, const Detection &b, bool ios) {
    double iw = std::min(a.box[2], b.box[2]) - std::max(a.box[0], b.box[0]);
    double ih = std::min(a.box[3], b.box[3]) - std::max(a.box[1], b.box[1]);
    if (iw <= 0 || ih <= 0)
        return 0;
    double inter = iw * ih;
    double aa = (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]), ab = (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]);
    double denominator = ios ? std::min(aa, ab) : aa + ab - inter;
    return denominator > 0 ? inter / denominator : 0;
}
// Class-wise greedy suppression in confidence order.
static std::vector<Detection> suppress(std::vector<Detection> items, bool ios, double threshold) {
    std::stable_sort(items.begin(), items.end(),
                     [](const Detection &a, const Detection &b) { return a.score > b.score; });
    std::vector<Detection> kept;
    for (auto &item : items) {
        bool duplicate = std::any_of(kept.begin(), kept.end(), [&](const Detection &k) {
            return k.id == item.id && overlap_ratio(k, item, ios) > threshold;
        });
        if (!duplicate)
            kept.push_back(item);
    }
    return kept;
}
static std::vector<Ort::Value> infer(ci_engine &e, const uint8_t *src, int w, int h, size_t stride, int format,
                                     const float *params, size_t count) {
    auto tensor = preprocess(e, src, w, h, stride, format);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> values;
    std::vector<const char *> names, output_names;
    std::array<int64_t, 2> ps{1, e.param_dim};
    float dummy = 0;
    for (auto &name : e.inputs) {
        names.push_back(name.c_str());
        if (name == "img_tensor")
            values.push_back(Ort::Value::CreateTensor<float>(memory, tensor.data(), tensor.size(),
                                                             e.image_shape.data(), 4));
        else
            values.push_back(Ort::Value::CreateTensor<float>(
                memory, count ? const_cast<float *>(params) : &dummy, count, ps.data(), 2));
    }
    for (auto &name : e.outputs)
        output_names.push_back(name.c_str());
    return e.session->Run(Ort::RunOptions{nullptr}, names.data(), values.data(), values.size(),
                          output_names.data(), output_names.size());
}
static void detections(ci_engine &e, std::vector<Ort::Value> &output, const Region &r, float threshold,
                       std::vector<Detection> &found) {
    auto shape = output[0].GetTensorTypeAndShapeInfo().GetShape();
    require((shape.size() == 2 && shape[1] == 4) || (shape.size() == 3 && shape[0] == 1 && shape[2] == 4),
            "Invalid boxes shape");
    size_t n = static_cast<size_t>(shape[shape.size() - 2]);
    auto expected = shape.size() == 2 ? std::vector<int64_t>{static_cast<int64_t>(n)}
                                      : std::vector<int64_t>{1, static_cast<int64_t>(n)};
    require(output[1].GetTensorTypeAndShapeInfo().GetShape() == expected &&
                output[2].GetTensorTypeAndShapeInfo().GetShape() == expected,
            "Detection output shape mismatch");
    auto boxes = output[0].GetTensorData<float>();
    auto labels = output[1].GetTensorData<int64_t>();
    auto scores = output[2].GetTensorData<float>();
    for (size_t i = 0; i < n; ++i) {
        require(std::isfinite(scores[i]), "Non-finite score");
        require(scores[i] >= 0 && scores[i] <= 1 && labels[i] >= 0, "Invalid detection result");
        for (int c = 0; c < 4; ++c)
            require(std::isfinite(boxes[i * 4 + c]), "Non-finite box");
        if (scores[i] < threshold)
            continue;
        Detection d{labels[i], scores[i], {}};
        for (int c = 0; c < 4; ++c) {
            double limit = c % 2 ? r.h : r.w;
            double size = static_cast<double>(c % 2 ? e.image_shape[2] : e.image_shape[3]);
            d.box[c] = std::clamp(boxes[i * 4 + c] * limit / size, 0.0, limit) + (c % 2 ? r.y : r.x);
        }
        found.push_back(d);
    }
}
// Instances of one image: detections above the threshold, highest confidence first, each mask resampled
// from its box onto the original image. A pixel belongs to the most confident instance whose mask probability
// reaches the threshold there. mask holds instance numbers (0 = none, k = the k-th listed instance) and
// confidence the mask probability of that instance. Instances left without pixels are dropped.
static json instances(ci_engine &e, std::vector<Ort::Value> &output, int w, int h, const RunOptions &o,
                      ci_result &result) {
    auto box_shape = output[0].GetTensorTypeAndShapeInfo().GetShape();
    bool batched = box_shape.size() == 3;
    require((box_shape.size() == 2 && box_shape[1] == 4) || (batched && box_shape[0] == 1 && box_shape[2] == 4),
            "Invalid boxes shape");
    auto n = box_shape[box_shape.size() - 2];
    auto expected = batched ? std::vector<int64_t>{1, n} : std::vector<int64_t>{n};
    require(output[1].GetTensorTypeAndShapeInfo().GetShape() == expected &&
                output[2].GetTensorTypeAndShapeInfo().GetShape() == expected,
            "Instance output shape mismatch");
    auto mask_shape = output[3].GetTensorTypeAndShapeInfo().GetShape();
    require(mask_shape.size() == 4 && (batched ? mask_shape[0] == 1 && mask_shape[1] == n
                                               : mask_shape[0] == n && mask_shape[1] == 1) &&
                mask_shape[2] > 0 && mask_shape[3] > 0 && mask_shape[2] <= 4096 && mask_shape[3] <= 4096,
            "Invalid instance mask shape");
    int mh = static_cast<int>(mask_shape[2]), mw = static_cast<int>(mask_shape[3]);
    size_t mask_plane = product(size_t(mh), size_t(mw));
    auto boxes = output[0].GetTensorData<float>();
    auto labels = output[1].GetTensorData<int64_t>();
    auto scores = output[2].GetTensorData<float>();
    auto masks = output[3].GetTensorData<float>();
    for (size_t i = 0, total = product(size_t(n), mask_plane); i < total; ++i)
        require(std::isfinite(masks[i]) && masks[i] >= -1e-4f && masks[i] <= 1.0001f, "Invalid instance mask values");
    struct Found {
        int64_t id;
        float score;
        std::array<double, 4> box;
        size_t index;
    };
    std::vector<Found> found;
    double sx = double(w) / double(e.image_shape[3]), sy = double(h) / double(e.image_shape[2]);
    for (int64_t i = 0; i < n; ++i) {
        require(std::isfinite(scores[i]), "Non-finite score");
        require(scores[i] >= 0 && scores[i] <= 1 && labels[i] >= 0, "Invalid detection result");
        for (int c = 0; c < 4; ++c)
            require(std::isfinite(boxes[i * 4 + c]), "Non-finite box");
        if (scores[i] < o.threshold)
            continue;
        Found f{labels[i], scores[i], {}, static_cast<size_t>(i)};
        for (int c = 0; c < 4; ++c)
            f.box[c] = std::clamp(boxes[i * 4 + c] * (c % 2 ? sy : sx), 0.0, double(c % 2 ? h : w));
        found.push_back(f);
    }
    std::stable_sort(found.begin(), found.end(), [](const Found &a, const Found &b) { return a.score > b.score; });
    if (o.max_detections && found.size() > o.max_detections)
        found.resize(o.max_detections);
    size_t pixels_out = product(w, h);
    result.mask.assign(pixels_out, 0);
    result.confidence.assign(pixels_out, 0.0f);
    std::vector<size_t> areas(found.size(), 0);
    // Bilinear sample of a box-relative mask; the mask is zero outside its grid (half a cell past the box edge
    // fades to zero), so objects do not end in a hard step at the box border.
    auto sample = [&](const float *m, double u, double v) {
        int x0 = static_cast<int>(std::floor(u)), y0 = static_cast<int>(std::floor(v));
        double fx = u - x0, fy = v - y0;
        auto at = [&](int x, int y) -> double {
            return x < 0 || y < 0 || x >= mw || y >= mh ? 0.0 : double(m[size_t(y) * mw + x]);
        };
        return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) +
               (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
    };
    for (size_t k = 0; k < found.size(); ++k) {
        auto &f = found[k];
        double bw = f.box[2] - f.box[0], bh = f.box[3] - f.box[1];
        if (bw <= 0 || bh <= 0)
            continue;
        const float *m = masks + f.index * mask_plane;
        int x_begin = std::max(0, static_cast<int>(std::floor(f.box[0]))),
            x_end = std::min(w, static_cast<int>(std::ceil(f.box[2]))),
            y_begin = std::max(0, static_cast<int>(std::floor(f.box[1]))),
            y_end = std::min(h, static_cast<int>(std::ceil(f.box[3])));
        for (int y = y_begin; y < y_end; ++y) {
            double v = (y + 0.5 - f.box[1]) / bh * mh - 0.5;
            for (int x = x_begin; x < x_end; ++x) {
                size_t target = size_t(y) * w + x;
                if (result.mask[target])
                    continue;
                double p = sample(m, (x + 0.5 - f.box[0]) / bw * mw - 0.5, v);
                if (p >= o.mask_threshold) {
                    result.mask[target] = static_cast<int32_t>(k + 1);
                    result.confidence[target] = static_cast<float>(std::min(p, 1.0));
                    ++areas[k];
                }
            }
        }
    }
    std::vector<int32_t> number(found.size() + 1, 0);
    json list = json::array();
    for (size_t k = 0; k < found.size(); ++k) {
        if (!areas[k])
            continue;
        number[k + 1] = static_cast<int32_t>(list.size() + 1);
        auto &f = found[k];
        list.push_back({{"instance_id", number[k + 1]},
                        {"class_id", f.id},
                        {"label", label(e, f.id)},
                        {"confidence", f.score},
                        {"box", f.box},
                        {"area", areas[k]}});
    }
    for (auto &value : result.mask)
        value = number[static_cast<size_t>(value)];
    return list;
}
static void check_buffer(const uint8_t *pixels, size_t bytes, int w, int h, size_t stride, int format) {
    require(pixels && w > 0 && h > 0 && w <= 32768 && h <= 32768 && format >= 0 && format <= 2,
            "Invalid image buffer/format");
    size_t row = product(w, format == 2 ? 1 : 3), offset = product(h - 1, stride);
    require(stride >= row && offset <= bytes && row <= bytes - offset, "Image buffer too small");
}
// Checks a buffer of count equally sized images; image i starts at pixels + i * image_stride.
static void check_images(const uint8_t *pixels, size_t bytes, int w, int h, size_t stride, int format, size_t count,
                         size_t image_stride) {
    require(count >= 1 && count <= 4096, "Image count must be in [1,4096]");
    check_buffer(pixels, bytes, w, h, stride, format);
    size_t last = product(count - 1, image_stride);
    require(count == 1 || image_stride >= product(h - 1, stride) + product(w, format == 2 ? 1 : 3),
            "Images overlap");
    require(last <= bytes, "Image buffer too small");
    check_buffer(pixels + last, bytes - last, w, h, stride, format);
}
// Features of equally sized images: one session run when the batch axis is dynamic, else one per image.
static std::unique_ptr<ci_result> run_features(ci_engine &e, const uint8_t *pixels, size_t bytes, int w, int h,
                                               size_t stride, int format, size_t count, size_t image_stride) {
    check_images(pixels, bytes, w, h, stride, format, count, image_stride);
    size_t per_run = e.batch_dynamic ? count : 1;
    size_t plane = product(product(size_t(e.image_shape[2]), size_t(e.image_shape[3])), 3);
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char *in_name = e.inputs[0].c_str(), *out_name = e.outputs[0].c_str();
    auto result = std::make_unique<ci_result>();
    std::vector<int64_t> dims;
    for (size_t first = 0; first < count; first += per_run) {
        std::vector<float> batch(product(plane, per_run));
        for (size_t i = 0; i < per_run; ++i) {
            auto tensor = preprocess(e, pixels + (first + i) * image_stride, w, h, stride, format);
            std::copy(tensor.begin(), tensor.end(), batch.begin() + i * plane);
        }
        std::array<int64_t, 4> shape{static_cast<int64_t>(per_run), 3, e.image_shape[2], e.image_shape[3]};
        auto input = Ort::Value::CreateTensor<float>(memory, batch.data(), batch.size(), shape.data(), 4);
        auto output = e.session->Run(Ort::RunOptions{nullptr}, &in_name, &input, 1, &out_name, 1);
        auto got = output[0].GetTensorTypeAndShapeInfo().GetShape();
        bool valid = got.size() >= 2 && got[0] == static_cast<int64_t>(per_run) &&
                     (dims.empty() || got.size() == dims.size());
        for (size_t k = 1; valid && k < got.size(); ++k)
            valid = got[k] > 0 && (dims.empty() || got[k] == dims[k]);
        require(valid, "Invalid feature shape");
        size_t n = per_run;
        for (size_t k = 1; k < got.size(); ++k)
            n = product(n, size_t(got[k]));
        auto values = output[0].GetTensorData<float>();
        for (size_t i = 0; i < n; ++i)
            require(std::isfinite(values[i]), "Non-finite features");
        if (per_run == count) {
            result->tensor = values;
            result->tensor_size = n;
            result->outputs = std::move(output);
        } else
            result->owned_tensor.insert(result->owned_tensor.end(), values, values + n);
        dims = got;
    }
    if (per_run != count) {
        result->tensor = result->owned_tensor.data();
        result->tensor_size = result->owned_tensor.size();
    }
    dims[0] = static_cast<int64_t>(count);
    auto semantics = e.contract.value("output_semantics", json());
    json data = {{"task", e.task}, {"shape", dims}, {"layout", semantics["layout"]}};
    if (semantics.contains("grid"))
        data["grid"] = semantics["grid"];
    result->text = data.dump();
    return result;
}
// ---- Anomaly models (task "anomaly") ----
// The image is converted to RGB, shrunk by anomaly_scan.image_scale with pixel-area averaging, and
// covered by model-sized tiles every tile_stride pixels (the last row and column of tiles are aligned
// to the far edges). Each tile gives a grid of patch distances. The image score is the mean of the
// top_k largest distances of all tiles; the image is anomalous when the score reaches the threshold.
// The anomaly map is the per-pixel average of the tile grids (bilinear, pixel centers aligned), shown
// on a 0..1 scale from the image's median distance to the larger of its maximum and the threshold.
static std::vector<uint8_t> to_rgb(const uint8_t *src, int w, int h, size_t stride, int format) {
    std::vector<uint8_t> rgb(product(product(w, h), 3));
    int channels = format == 2 ? 1 : 3;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) {
                int sc = format == 2 ? 0 : format == 1 ? 2 - c : c;
                rgb[(size_t(y) * w + x) * 3 + c] = src[size_t(y) * stride + size_t(x) * channels + sc];
            }
    return rgb;
}
struct AreaTap {
    int index;
    double weight;
};
// Source pixels covering each target pixel, weighted by covered length (normalized at the borders).
static std::vector<std::vector<AreaTap>> area_taps(int from, int to, double scale) {
    std::vector<std::vector<AreaTap>> taps(static_cast<size_t>(to));
    for (int d = 0; d < to; ++d) {
        double a = d * scale, b = std::min((d + 1) * scale, static_cast<double>(from));
        double cell = b - a;
        require(cell > 0, "Invalid area resize");
        for (int s = static_cast<int>(std::floor(a)); s < from && s < b; ++s) {
            double covered = std::min<double>(s + 1, b) - std::max<double>(s, a);
            if (covered > 1e-9)
                taps[d].push_back({s, covered / cell});
        }
    }
    return taps;
}
// Pixel-area downscaling of RGB pixels by factor (0,1]. An integer reduction averages whole blocks with
// rounding half up; other factors weight the covered source pixels and round to nearest.
static std::vector<uint8_t> resize_area(const std::vector<uint8_t> &src, int w, int h, double factor, int &tw,
                                        int &th) {
    tw = std::max(1, static_cast<int>(std::lrint(w * factor)));
    th = std::max(1, static_cast<int>(std::lrint(h * factor)));
    if (tw == w && th == h)
        return src;
    double scale = 1.0 / factor;
    int k = static_cast<int>(std::lround(scale));
    std::vector<uint8_t> out(product(product(tw, th), 3));
    if (std::abs(scale - k) < 1e-9 && size_t(tw) * k <= size_t(w) && size_t(th) * k <= size_t(h)) {
        int area = k * k;
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < tw; ++x)
                for (int c = 0; c < 3; ++c) {
                    int sum = 0;
                    for (int dy = 0; dy < k; ++dy)
                        for (int dx = 0; dx < k; ++dx)
                            sum += src[((size_t(y) * k + dy) * w + size_t(x) * k + dx) * 3 + c];
                    out[(size_t(y) * tw + x) * 3 + c] = static_cast<uint8_t>((sum + area / 2) / area);
                }
        return out;
    }
    auto tx = area_taps(w, tw, scale), ty = area_taps(h, th, scale);
    std::vector<double> row(product(tw, 3));
    for (int y = 0; y < th; ++y) {
        std::fill(row.begin(), row.end(), 0.0);
        for (auto &vy : ty[y])
            for (int x = 0; x < tw; ++x)
                for (auto &vx : tx[x])
                    for (int c = 0; c < 3; ++c)
                        row[size_t(x) * 3 + c] +=
                            vy.weight * vx.weight * src[(size_t(vy.index) * w + vx.index) * 3 + c];
        for (size_t i = 0; i < row.size(); ++i)
            out[size_t(y) * tw * 3 + i] = static_cast<uint8_t>(std::clamp<long>(std::lrint(row[i]), 0, 255));
    }
    return out;
}
static std::vector<int> scan_starts(int length, int tile, int stride) {
    std::vector<int> starts;
    for (int s = 0; s <= length - tile; s += stride)
        starts.push_back(s);
    if (starts.back() != length - tile)
        starts.push_back(length - tile);
    return starts;
}
// Bilinear sampling positions (pixel centers aligned, clamped at the edges) of a grid of n cells over size pixels.
static void linear_taps(int n, int size, std::vector<int> &index, std::vector<float> &frac) {
    index.resize(static_cast<size_t>(size));
    frac.resize(static_cast<size_t>(size));
    double scale = static_cast<double>(n) / size;
    for (int d = 0; d < size; ++d) {
        double f = (d + 0.5) * scale - 0.5;
        int s = static_cast<int>(std::floor(f));
        double t = f - s;
        if (s < 0) {
            s = 0;
            t = 0;
        }
        if (s >= n - 1) {
            s = n - 1;
            t = 0;
        }
        index[d] = s;
        frac[d] = static_cast<float>(t);
    }
}
static std::unique_ptr<ci_result> run_anomaly(ci_engine &e, const uint8_t *pixels, int w, int h, size_t stride,
                                              int format, const RunOptions &options) {
    int sw = 0, sh = 0;
    auto image = resize_area(to_rgb(pixels, w, h, stride, format), w, h, e.anomaly_scale, sw, sh);
    int tw = static_cast<int>(e.image_shape[3]), th = static_cast<int>(e.image_shape[2]);
    require(sw >= tw && sh >= th, "Image is smaller than one model tile after scaling");
    auto xs = scan_starts(sw, tw, e.anomaly_stride), ys = scan_starts(sh, th, e.anomaly_stride);
    size_t tiles = product(xs.size(), ys.size());
    size_t rows = static_cast<size_t>(e.grid_rows), cols = static_cast<size_t>(e.grid_cols);
    size_t cells = rows * cols, plane = product(size_t(tw), size_t(th));
    std::vector<float> maps(product(tiles, cells));
    size_t per_run = e.batch_dynamic ? 16 : 1;
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char *in_name = e.inputs[0].c_str(), *out_name = e.outputs[0].c_str();
    for (size_t first = 0; first < tiles; first += per_run) {
        size_t n = std::min(per_run, tiles - first);
        std::vector<float> batch(product(plane * 3, n));
        for (size_t i = 0; i < n; ++i) {
            size_t t = first + i;
            int ox = xs[t % xs.size()], oy = ys[t / xs.size()];
            float *dst = batch.data() + i * plane * 3;
            for (int y = 0; y < th; ++y)
                for (int x = 0; x < tw; ++x)
                    for (int c = 0; c < 3; ++c)
                        dst[c * plane + size_t(y) * tw + x] =
                            (image[((size_t(oy) + y) * sw + size_t(ox) + x) * 3 + c] / 255.0f - e.mean[c]) /
                            e.stddev[c];
        }
        std::array<int64_t, 4> shape{static_cast<int64_t>(n), 3, th, tw};
        auto input = Ort::Value::CreateTensor<float>(memory, batch.data(), batch.size(), shape.data(), 4);
        auto output = e.session->Run(Ort::RunOptions{nullptr}, &in_name, &input, 1, &out_name, 1);
        auto got = output[0].GetTensorTypeAndShapeInfo().GetShape();
        require(got == std::vector<int64_t>{static_cast<int64_t>(n), e.grid_rows, e.grid_cols},
                "Invalid anomaly_map shape");
        auto values = output[0].GetTensorData<float>();
        for (size_t i = 0; i < n * cells; ++i)
            require(std::isfinite(values[i]) && values[i] >= 0, "Invalid anomaly_map values");
        std::copy(values, values + n * cells, maps.begin() + first * cells);
    }
    // Image score: mean of the top_k largest patch distances.
    size_t k = static_cast<size_t>(std::min<int64_t>(e.anomaly_top_k, static_cast<int64_t>(maps.size())));
    std::vector<float> sorted = maps;
    std::nth_element(sorted.begin(), sorted.end() - k, sorted.end());
    double score = 0;
    for (auto it = sorted.end() - k; it != sorted.end(); ++it)
        score += *it;
    score /= static_cast<double>(k);
    double threshold = options.anomaly_threshold > 0 ? options.anomaly_threshold : e.anomaly_threshold;
    // Anomaly map over the scaled image: tile grids resized to the tile and averaged where tiles overlap.
    size_t pixels_out = product(sw, sh);
    require(pixels_out <= (size_t(1) << 28), "Image too large for an anomaly map");
    std::vector<float> sum(pixels_out, 0.0f);
    std::vector<uint16_t> hits(pixels_out, 0);
    std::vector<int> ix, iy;
    std::vector<float> fx, fy;
    linear_taps(static_cast<int>(cols), tw, ix, fx);
    linear_taps(static_cast<int>(rows), th, iy, fy);
    for (size_t t = 0; t < tiles; ++t) {
        int ox = xs[t % xs.size()], oy = ys[t / xs.size()];
        const float *m = maps.data() + t * cells;
        for (int y = 0; y < th; ++y) {
            size_t r0 = size_t(iy[y]), r1 = std::min(r0 + 1, rows - 1);
            for (int x = 0; x < tw; ++x) {
                size_t c0 = size_t(ix[x]), c1 = std::min(c0 + 1, cols - 1);
                float top = m[r0 * cols + c0] + (m[r0 * cols + c1] - m[r0 * cols + c0]) * fx[x];
                float bottom = m[r1 * cols + c0] + (m[r1 * cols + c1] - m[r1 * cols + c0]) * fx[x];
                size_t p = (size_t(oy) + y) * sw + size_t(ox) + x;
                sum[p] += top + (bottom - top) * fy[y];
                ++hits[p];
            }
        }
    }
    for (size_t i = 0; i < pixels_out; ++i)
        sum[i] /= std::max<uint16_t>(hits[i], 1);
    std::vector<float> order = sum;
    size_t mid = order.size() / 2;
    std::nth_element(order.begin(), order.begin() + mid, order.end());
    double median = order[mid];
    if (order.size() % 2 == 0)
        median = (median + *std::max_element(order.begin(), order.begin() + mid)) / 2;
    double peak = *std::max_element(sum.begin(), sum.end());
    double low = median, high = std::max(peak, threshold), range = std::max(high - low, 1e-6);
    auto result = std::make_unique<ci_result>();
    result->activation.resize(pixels_out);
    for (size_t i = 0; i < pixels_out; ++i)
        result->activation[i] = static_cast<float>(std::clamp((sum[i] - low) / range, 0.0, 1.0));
    result->activation_width = sw;
    result->activation_height = sh;
    json data = {{"task", e.task},
                 {"score", score},
                 {"threshold", threshold},
                 {"anomalous", score >= threshold},
                 {"tiles", tiles},
                 {"anomaly_map", {{"width", sw}, {"height", sh}}}};
    result->text = data.dump();
    return result;
}
static std::unique_ptr<ci_result> run(ci_engine &e, const uint8_t *pixels, size_t bytes, int w, int h,
                                      size_t stride, int format, const float *params, size_t count,
                                      const RunOptions &options) {
    check_buffer(pixels, bytes, w, h, stride, format);
    int channels = format == 2 ? 1 : 3;
    if (e.task == "features") {
        require(!count, "Parameter count mismatch");
        return run_features(e, pixels, bytes, w, h, stride, format, 1, 0);
    }
    if (e.task == "anomaly") {
        require(!count, "Parameter count mismatch");
        return run_anomaly(e, pixels, w, h, stride, format, options);
    }
    require((!e.has_params || count == static_cast<size_t>(e.param_dim)) && (!count || params),
            "Parameter count mismatch");
    for (size_t i = 0; i < count; ++i)
        require(std::isfinite(params[i]), "Non-finite parameter");
    float threshold = options.threshold;
    require(std::isfinite(threshold) && threshold >= 0 && threshold <= 1, "Threshold must be in [0,1]");
    auto regions = regions_for(options, w, h);
    auto result = std::make_unique<ci_result>();
    json data = {{"task", e.task}};
    if (e.task == "classification") {
        auto output = infer(e, pixels, w, h, stride, format, params, count);
        auto shape = output[0].GetTensorTypeAndShapeInfo().GetShape();
        require(shape.size() == 2 && shape[0] == 1 && shape[1] > 0, "Invalid classification output shape");
        auto p = output[0].GetTensorData<float>();
        size_t n = static_cast<size_t>(shape[1]);
        for (size_t i = 0; i < n; ++i)
            require(std::isfinite(p[i]), "Non-finite logits");
        auto best = std::max_element(p, p + n);
        double sum = 0;
        std::vector<double> probs(n);
        for (size_t i = 0; i < n; ++i)
            sum += probs[i] = std::exp(double(p[i] - *best));
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i)
            order[i] = i;
        // All classes, highest confidence first; ties keep class order.
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
        data["results"] = json::array();
        for (size_t i : order) {
            auto id = static_cast<int64_t>(i);
            data["results"].push_back({{"class_id", id}, {"label", label(e, id)}, {"confidence", probs[i] / sum}});
        }
        if (!e.activation_output.empty()) {
            int64_t id = options.activation_class >= 0 ? options.activation_class : best - p;
            require(id < static_cast<int64_t>(n), "activation_map_class out of range");
            data["activation_map"] = activation_map(*result, output[1], id, static_cast<int64_t>(n));
        }
    } else if (e.task == "detection") {
        std::vector<Detection> found;
        for (auto &r : regions) {
            auto output = infer(e, pixels + size_t(r.y) * stride + size_t(r.x) * channels, r.w, r.h, stride,
                                format, params, count);
            detections(e, output, r, threshold, found);
        }
        if (regions.size() > 1)
            found = suppress(std::move(found), options.ios, options.merge_threshold);
        else if (options.sorted)
            std::stable_sort(found.begin(), found.end(),
                             [](const Detection &a, const Detection &b) { return a.score > b.score; });
        if (options.max_detections && found.size() > options.max_detections)
            found.resize(options.max_detections);
        data["detections"] = json::array();
        for (auto &d : found)
            data["detections"].push_back({{"class_id", d.id},
                                          {"label", label(e, d.id)},
                                          {"confidence", d.score},
                                          {"box", d.box}});
        data["coordinate_space"] = "original_image_pixels";
    } else if (e.task == "instance_segmentation") {
        auto output = infer(e, pixels, w, h, stride, format, params, count);
        data["instances"] = instances(e, output, w, h, options, *result);
        data["width"] = w;
        data["height"] = h;
        data["classes"] = e.classes;
        data["coordinate_space"] = "original_image_pixels";
    } else {
        size_t pixels_out = product(w, h);
        int64_t classes = 0;
        // Per-class probability sums are only needed when windows overlap.
        std::vector<float> sums;
        std::vector<uint16_t> hits;
        result->mask.resize(pixels_out);
        result->confidence.resize(pixels_out);
        for (auto &r : regions) {
            auto output = infer(e, pixels + size_t(r.y) * stride + size_t(r.x) * channels, r.w, r.h, stride,
                                format, params, count);
            auto shape = output[0].GetTensorTypeAndShapeInfo().GetShape();
            require(shape.size() == 4 && shape[0] == 1 && shape[1] > 0 && shape[1] <= INT32_MAX &&
                        shape[2] > 0 && shape[3] > 0,
                    "Invalid segmentation shape");
            require(!classes || classes == shape[1], "Segmentation class count changed between tiles");
            classes = shape[1];
            auto logits = output[0].GetTensorData<float>();
            size_t plane = product(static_cast<size_t>(shape[2]), static_cast<size_t>(shape[3]));
            std::vector<int32_t> mask(plane);
            std::vector<float> probability(regions.size() > 1 ? product(plane, size_t(classes)) : 0);
            std::vector<float> confidence(plane);
            for (size_t i = 0; i < plane; ++i) {
                float best = -std::numeric_limits<float>::infinity();
                for (int64_t c = 0; c < classes; ++c) {
                    float v = logits[c * plane + i];
                    require(std::isfinite(v), "Non-finite logits");
                    if (v > best) {
                        best = v;
                        mask[i] = static_cast<int32_t>(c);
                    }
                }
                double sum = 0;
                for (int64_t c = 0; c < classes; ++c)
                    sum += std::exp(double(logits[c * plane + i] - best));
                confidence[i] = static_cast<float>(1.0 / sum);
                if (!probability.empty())
                    for (int64_t c = 0; c < classes; ++c)
                        probability[c * plane + i] = static_cast<float>(std::exp(double(logits[c * plane + i] - best)) / sum);
            }
            if (regions.size() > 1 && sums.empty()) {
                require(product(pixels_out, size_t(classes)) <= (size_t(1) << 28),
                        "Image too large for tiled segmentation");
                sums.assign(product(pixels_out, size_t(classes)), 0.0f);
                hits.assign(pixels_out, 0);
            }
            for (int y = 0; y < r.h; ++y)
                for (int x = 0; x < r.w; ++x) {
                    size_t sy = std::min<size_t>(
                        shape[2] - 1, static_cast<size_t>(((2 * int64_t(y) + 1) * shape[2]) / (2 * r.h)));
                    size_t sx = std::min<size_t>(
                        shape[3] - 1, static_cast<size_t>(((2 * int64_t(x) + 1) * shape[3]) / (2 * r.w)));
                    size_t source = sy * shape[3] + sx, target = size_t(r.y + y) * w + (r.x + x);
                    if (sums.empty()) {
                        result->mask[target] = mask[source];
                        result->confidence[target] = confidence[source];
                    } else {
                        for (int64_t c = 0; c < classes; ++c)
                            sums[c * pixels_out + target] += probability[c * plane + source];
                        ++hits[target];
                    }
                }
        }
        if (!sums.empty())
            for (size_t i = 0; i < pixels_out; ++i) {
                float best = -1;
                for (int64_t c = 0; c < classes; ++c)
                    if (sums[c * pixels_out + i] > best) {
                        best = sums[c * pixels_out + i];
                        result->mask[i] = static_cast<int32_t>(c);
                    }
                result->confidence[i] = best / std::max<uint16_t>(hits[i], 1);
            }
        data["width"] = w;
        data["height"] = h;
        data["classes"] = e.classes;
        data["mask_policy"] = e.contract.value("mask_policy", json());
    }
    if (options.tiling.enabled)
        data["tiles"] = regions.size();
    result->text = data.dump();
    return result;
}
// Several equally sized images with the same options. Feature models run them together (see
// run_features); other tasks run each image as ci_run_with_options would and the results are joined.
static std::unique_ptr<ci_result> run_batch(ci_engine &e, const uint8_t *pixels, size_t bytes, int w, int h,
                                            size_t stride, int format, size_t count, size_t image_stride,
                                            const float *params, size_t param_count, const RunOptions &options) {
    check_images(pixels, bytes, w, h, stride, format, count, image_stride);
    if (e.task == "features") {
        require(!param_count, "Parameter count mismatch");
        return run_features(e, pixels, bytes, w, h, stride, format, count, image_stride);
    }
    size_t per_image = e.has_params ? static_cast<size_t>(e.param_dim) : 0;
    require(param_count == product(per_image, count) && (!param_count || params), "Parameter count mismatch");
    auto joined = std::make_unique<ci_result>();
    json images = json::array();
    for (size_t i = 0; i < count; ++i) {
        size_t offset = product(i, image_stride);
        auto one = run(e, pixels + offset, bytes - offset, w, h, stride, format,
                       per_image ? params + i * per_image : nullptr, per_image, options);
        auto data = json::parse(one->text);
        data.erase("task");
        images.push_back(std::move(data));
        joined->mask.insert(joined->mask.end(), one->mask.begin(), one->mask.end());
        joined->confidence.insert(joined->confidence.end(), one->confidence.begin(), one->confidence.end());
        if (!one->activation.empty()) {
            require(joined->activation.empty() || (one->activation_width == joined->activation_width &&
                                                   one->activation_height == joined->activation_height),
                    "Activation map size changed between images");
            joined->activation_width = one->activation_width;
            joined->activation_height = one->activation_height;
            joined->activation.insert(joined->activation.end(), one->activation.begin(), one->activation.end());
        }
    }
    joined->text = json({{"task", e.task}, {"images", images}}).dump();
    return joined;
}
uint32_t ci_abi_version(void) { return 1; }
const char *ci_last_error(void) { return last_error.c_str(); }
const char *ci_available_providers(void) {
    try {
        static const std::string text = json(Ort::GetAvailableProviders()).dump();
        return text.c_str();
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return nullptr;
    } catch (...) {
        last_error = "Unknown native error";
        return nullptr;
    }
}
int ci_create(const char *path, const char *options, ci_engine **out) {
    if (out)
        *out = nullptr;
    try {
        last_error.clear();
        require(path && out, "Null create argument");
        auto e = std::make_unique<ci_engine>();
        load(*e, path, options);
        *out = e.release();
        return 0;
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return 1;
    } catch (...) {
        last_error = "Unknown native error";
        return 1;
    }
}
int ci_read_metadata(const char *path, ci_result **out) {
    if (out)
        *out = nullptr;
    try {
        last_error.clear();
        require(path && out, "Null metadata argument");
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        auto model = read_model(path);
        Ort::Session session(environment(), model.data(), model.size(), opts);
        Ort::AllocatorWithDefaultOptions allocator;
        auto metadata = session.GetModelMetadata();
        json values = json::object();
        for (auto &key : metadata.GetCustomMetadataMapKeysAllocated(allocator)) {
            auto value = metadata.LookupCustomMetadataMapAllocated(key.get(), allocator);
            values[key.get()] = value.get();
        }
        auto result = std::make_unique<ci_result>();
        result->text = values.dump();
        *out = result.release();
        return 0;
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return 1;
    } catch (...) {
        last_error = "Unknown native error";
        return 1;
    }
}
void ci_destroy(ci_engine *e) { delete e; }
const char *ci_model_info(const ci_engine *e) { return e ? e->info.c_str() : nullptr; }
int ci_run(ci_engine *e, const uint8_t *pixels, size_t bytes, int32_t w, int32_t h, size_t stride,
           int32_t format, const float *params, size_t count, float threshold, ci_result **out) {
    if (out)
        *out = nullptr;
    try {
        last_error.clear();
        require(e && out, "Null run argument");
        std::lock_guard<std::mutex> lock(e->mutex);
        RunOptions options;
        options.threshold = threshold;
        *out = run(*e, pixels, bytes, w, h, stride, format, params, count, options).release();
        return 0;
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return 1;
    } catch (...) {
        last_error = "Unknown native error";
        return 1;
    }
}
int ci_run_with_options(ci_engine *e, const uint8_t *pixels, size_t bytes, int32_t w, int32_t h, size_t stride,
                        int32_t format, const float *params, size_t count, const char *options_json,
                        ci_result **out) {
    if (out)
        *out = nullptr;
    try {
        last_error.clear();
        require(e && out, "Null run argument");
        std::lock_guard<std::mutex> lock(e->mutex);
        auto options = parse_options(*e, options_json);
        *out = run(*e, pixels, bytes, w, h, stride, format, params, count, options).release();
        return 0;
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return 1;
    } catch (...) {
        last_error = "Unknown native error";
        return 1;
    }
}
int ci_run_batch(ci_engine *e, const uint8_t *pixels, size_t bytes, int32_t w, int32_t h, size_t stride,
                 int32_t format, size_t count, size_t image_stride, const float *params, size_t param_count,
                 const char *options_json, ci_result **out) {
    if (out)
        *out = nullptr;
    try {
        last_error.clear();
        require(e && out, "Null run argument");
        std::lock_guard<std::mutex> lock(e->mutex);
        auto options = parse_options(*e, options_json);
        *out = run_batch(*e, pixels, bytes, w, h, stride, format, count, image_stride, params, param_count, options)
                   .release();
        return 0;
    } catch (const std::exception &ex) {
        last_error = error_text(ex);
        return 1;
    } catch (...) {
        last_error = "Unknown native error";
        return 1;
    }
}
const char *ci_result_json(const ci_result *r) { return r ? r->text.c_str() : nullptr; }
const float *ci_result_tensor(const ci_result *r, size_t *count) {
    if (count)
        *count = r && r->tensor ? r->tensor_size : 0;
    return r ? r->tensor : nullptr;
}
const int32_t *ci_result_mask(const ci_result *r, size_t *count) {
    if (count)
        *count = r ? r->mask.size() : 0;
    return r && !r->mask.empty() ? r->mask.data() : nullptr;
}
const float *ci_result_confidence(const ci_result *r, size_t *count) {
    if (count)
        *count = r ? r->confidence.size() : 0;
    return r && !r->confidence.empty() ? r->confidence.data() : nullptr;
}
const float *ci_result_activation_map(const ci_result *r, int32_t *width, int32_t *height) {
    bool present = r && !r->activation.empty();
    if (width)
        *width = present ? r->activation_width : 0;
    if (height)
        *height = present ? r->activation_height : 0;
    return present ? r->activation.data() : nullptr;
}
void ci_result_destroy(ci_result *r) { delete r; }
