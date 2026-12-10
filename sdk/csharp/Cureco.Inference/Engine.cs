using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Win32.SafeHandles;

namespace Cureco.Inference;

internal static class Native
{
    const string Library = "cureco_inference";
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern uint ci_abi_version();
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_last_error();
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern int ci_create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, [MarshalAs(UnmanagedType.LPUTF8Str)] string options, out IntPtr handle);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern void ci_destroy(IntPtr handle);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_model_info(EngineHandle handle);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern unsafe int ci_run(
        EngineHandle handle, byte* pixels, nuint bytes, int width, int height, nuint stride, int format,
        float* parameters, nuint count, float threshold, out IntPtr result);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern unsafe int ci_run_with_options(
        EngineHandle handle, byte* pixels, nuint bytes, int width, int height, nuint stride, int format,
        float* parameters, nuint count, [MarshalAs(UnmanagedType.LPUTF8Str)] string? options, out IntPtr result);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern unsafe int ci_run_batch(
        EngineHandle handle, byte* pixels, nuint bytes, int width, int height, nuint stride, int format,
        nuint imageCount, nuint imageStride, float* parameters, nuint count,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? options, out IntPtr result);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_result_json(ResultHandle handle);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_result_tensor(ResultHandle handle, out nuint count);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_result_confidence(ResultHandle handle, out nuint count);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_result_mask(ResultHandle handle, out nuint count);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern IntPtr ci_result_activation_map(ResultHandle handle, out int width, out int height);
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)] internal static extern void ci_result_destroy(IntPtr handle);
    internal static void Check(int status) { if (status != 0) throw new InvalidOperationException(Marshal.PtrToStringUTF8(ci_last_error())); }
}
internal sealed class EngineHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    internal EngineHandle(IntPtr value) : base(true) => SetHandle(value);
    protected override bool ReleaseHandle() { Native.ci_destroy(handle); return true; }
}
internal sealed class ResultHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    internal ResultHandle(IntPtr value) : base(true) => SetHandle(value);
    protected override bool ReleaseHandle() { Native.ci_result_destroy(handle); return true; }
}
public enum PixelFormat { RGB = 0, BGR = 1, Gray = 2 }
public sealed record InferenceResult(JsonElement Data, int[]? Mask)
{
    /// <summary>Segmentation per-pixel confidence of the mask class; null for other tasks.</summary>
    public float[]? Confidence { get; init; }
    /// <summary>Top-class activation map, or the anomaly map of an anomaly model, row-major, 0..1 (1 = strongest), over the whole input image; null when the model has none.</summary>
    public float[]? ActivationMap { get; init; }
    public int ActivationMapWidth { get; init; }
    public int ActivationMapHeight { get; init; }
    /// <summary>Features of a feature model (task "features"), row-major in Data's "shape"; null for other tasks.</summary>
    public float[]? Features { get; init; }
}
public sealed class Engine : IDisposable
{
    private readonly EngineHandle handle;
    private readonly object gate = new();
    public Engine(string modelPath, string optionsJson = "{}")
    {
        if (Native.ci_abi_version() != 1) throw new NotSupportedException("Unsupported native ABI");
        Native.Check(Native.ci_create(modelPath, optionsJson, out var value));
        handle = new EngineHandle(value);
    }
    public JsonElement ModelInfo { get { lock (gate) { ObjectDisposedException.ThrowIf(handle.IsClosed, this); return JsonSerializer.Deserialize<JsonElement>(Marshal.PtrToStringUTF8(Native.ci_model_info(handle))!); } } }
    public InferenceResult Infer(byte[] image, int width, int height, int stride,
                                 PixelFormat format = PixelFormat.RGB, float[]? parameters = null, float threshold = 0.25f)
        => Run(image, width, height, stride, format, parameters, threshold, null);
    /// <summary>Run with an options JSON object (tiling, merge, max_detections, confidence_threshold);
    /// see ci_run_with_options in inference.h.</summary>
    public InferenceResult InferWithOptions(byte[] image, int width, int height, int stride, string optionsJson,
                                            PixelFormat format = PixelFormat.RGB, float[]? parameters = null)
    {
        ArgumentNullException.ThrowIfNull(optionsJson);
        return Run(image, width, height, stride, format, parameters, 0, optionsJson);
    }
    /// <summary>Run imageCount equally sized images with the same options; image i starts at byte
    /// i * imageStride of images, and parameters holds one parameter vector per image, one after another.
    /// Feature models return Features with shape [imageCount, ...]; other tasks return Data "images" with
    /// each image's result and Mask, Confidence and ActivationMap of every image one after another.
    /// See ci_run_batch in inference.h.</summary>
    public InferenceResult InferBatch(byte[] images, int width, int height, int stride, int imageCount, int imageStride,
                                      string? optionsJson = null, PixelFormat format = PixelFormat.RGB,
                                      float[]? parameters = null)
    {
        if (imageCount < 1) throw new ArgumentOutOfRangeException(nameof(imageCount));
        if (imageStride < 0) throw new ArgumentOutOfRangeException(nameof(imageStride));
        return Run(images, width, height, stride, format, parameters, 0, optionsJson, imageCount, imageStride);
    }
    private unsafe InferenceResult Run(byte[] image, int width, int height, int stride, PixelFormat format,
                                       float[]? parameters, float threshold, string? options,
                                       int imageCount = 0, int imageStride = 0)
    {
        lock (gate)
        {
        ObjectDisposedException.ThrowIf(handle.IsClosed, this);
        ArgumentNullException.ThrowIfNull(image);
        if (stride < 0) throw new ArgumentOutOfRangeException(nameof(stride));
        parameters ??= Array.Empty<float>();
        IntPtr value;
        fixed (byte* pixels = image)
        fixed (float* values = parameters)
            Native.Check(imageCount > 0
                ? Native.ci_run_batch(handle, pixels, (nuint)image.Length, width, height, (nuint)stride, (int)format,
                                      (nuint)imageCount, (nuint)imageStride, values, (nuint)parameters.Length, options,
                                      out value)
                : options is null
                ? Native.ci_run(handle, pixels, (nuint)image.Length, width, height, (nuint)stride,
                                (int)format, values, (nuint)parameters.Length, threshold, out value)
                : Native.ci_run_with_options(handle, pixels, (nuint)image.Length, width, height, (nuint)stride,
                                             (int)format, values, (nuint)parameters.Length, options, out value));
        using var result = new ResultHandle(value);
        var data = JsonSerializer.Deserialize<JsonElement>(Marshal.PtrToStringUTF8(Native.ci_result_json(result))!);
        var ptr = Native.ci_result_mask(result, out var count);
        int[]? mask = null;
        if (count > 0) { mask = new int[checked((int)count)]; Marshal.Copy(ptr, mask, 0, mask.Length); }
        ptr = Native.ci_result_confidence(result, out count);
        float[]? confidence = null;
        if (count > 0) { confidence = new float[checked((int)count)]; Marshal.Copy(ptr, confidence, 0, confidence.Length); }
        float[]? activation = null;
        var activationPtr = Native.ci_result_activation_map(result, out var activationWidth, out var activationHeight);
        if (activationPtr != IntPtr.Zero && activationWidth > 0 && activationHeight > 0)
        {
            int maps = imageCount > 0 ? imageCount : 1;
            activation = new float[checked(maps * activationWidth * activationHeight)];
            Marshal.Copy(activationPtr, activation, 0, activation.Length);
        }
        float[]? features = null;
        ptr = Native.ci_result_tensor(result, out count);
        if (ptr != IntPtr.Zero && count > 0) { features = new float[checked((int)count)]; Marshal.Copy(ptr, features, 0, features.Length); }
        return new InferenceResult(data, mask)
        {
            Features = features,
            Confidence = confidence,
            ActivationMap = activation,
            ActivationMapWidth = activation is null ? 0 : activationWidth,
            ActivationMapHeight = activation is null ? 0 : activationHeight,
        };
        }
    }
    public void Dispose() { lock (gate) handle.Dispose(); }
}
