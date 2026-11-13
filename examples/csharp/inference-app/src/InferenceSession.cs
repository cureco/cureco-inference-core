using System.IO;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Cureco.Inference;

namespace Cureco.InferenceApp;
public sealed record DecodedImage(byte[] Pixels, int Width, int Height, BitmapSource Preview);
public sealed class InferenceSession : IDisposable
{
    public const int MaxPixels = 16 * 1024 * 1024;
    public const int MaxBytes = 20 * 1024 * 1024;
    readonly Engine engine;
    public IReadOnlyList<string> ParameterNames { get; }
    public InferenceSession(string path)
    {
        engine = new Engine(path);
        try
        {
            var info = engine.ModelInfo;
            int count = info.GetProperty("inputs").EnumerateArray()
                .Where(input => input.GetProperty("shape").GetArrayLength() == 2)
                .Sum(input => input.GetProperty("shape")[1].GetInt32());
            var names = info.GetProperty("parameter_names").EnumerateArray().Select(name => name.GetString()!).ToArray();
            ParameterNames = Array.AsReadOnly(Enumerable.Range(0, count)
                .Select(i => i < names.Length ? names[i] : $"パラメータ {i + 1}").ToArray());
        }
        catch { engine.Dispose(); throw; }
    }
    public string Info => engine.ModelInfo.GetRawText();
    public static DecodedImage Decode(byte[] bytes)
    {
        if (bytes.Length == 0 || bytes.Length > MaxBytes) throw new InvalidDataException("Image must be 1 byte–20 MiB");
        using var stream = new MemoryStream(bytes, false);
        var frame = BitmapDecoder.Create(stream, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnDemand).Frames[0];
        if ((long)frame.PixelWidth * frame.PixelHeight > MaxPixels) throw new InvalidDataException("Image exceeds 16 megapixels");
        var bitmap = new FormatConvertedBitmap(frame, PixelFormats.Bgr24, null, 0);
        bitmap.Freeze();
        byte[] pixels = new byte[checked(bitmap.PixelWidth * bitmap.PixelHeight * 3)];
        bitmap.CopyPixels(pixels, bitmap.PixelWidth * 3, 0);
        var preview = BitmapSource.Create(bitmap.PixelWidth, bitmap.PixelHeight, 96, 96, PixelFormats.Bgr24, null, pixels, bitmap.PixelWidth * 3);
        preview.Freeze();
        return new DecodedImage(pixels, bitmap.PixelWidth, bitmap.PixelHeight, preview);
    }
    public float[] ValidateParameters(float[]? parameters)
    {
        var values = parameters?.ToArray() ?? Array.Empty<float>();
        if (values.Length != ParameterNames.Count || values.Any(value => !float.IsFinite(value)))
            throw new ArgumentException($"このモデルには有限の数値を {ParameterNames.Count} 個指定してください。補助パラメータを確認してください。");
        return values;
    }
    public InferenceResult Infer(DecodedImage image, float[]? parameters = null) => engine.Infer(
        image.Pixels, image.Width, image.Height, image.Width * 3, Cureco.Inference.PixelFormat.BGR, ValidateParameters(parameters));
    public void Dispose() => engine.Dispose();
}
