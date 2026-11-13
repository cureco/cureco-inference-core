using System.IO;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Text.Json;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Cureco.InferenceApp;

static void Check(bool value, string message) { if (!value) throw new Exception(message); }
if (args.Length is < 1 or > 2) throw new ArgumentException("Pass generated ONNX fixtures and optionally the published app executable");
string? originalSettingsDirectory = Environment.GetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR");
string tokenTestDirectory = Path.Combine(Path.GetFullPath(args[0]), "token-settings-" + Guid.NewGuid().ToString("N"));
try
{
    Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", tokenTestDirectory);
    var initial = Settings.Load().EnsureToken();
    string firstToken = initial.Token();
    Check(firstToken.Length == 64, "Initial token missing");
    Check(Settings.Load().EnsureToken().Token() == firstToken, "Token changed after restart");
    Check(!File.ReadAllText(Path.Combine(tokenTestDirectory, "settings.json")).Contains(firstToken), "Token saved as plaintext");
    var configured = initial with { ModelPath = "example.onnx", Parameters = new float[] { 1, 2, 3 }, Port = 9000, StartMinimized = true };
    configured.Save();
    var rotated = Settings.Load().RegenerateToken();
    Check(rotated.Token() != firstToken && rotated.Token().Length == 64, "Token was not regenerated");
    Check(Settings.Load().EnsureToken().Token() == rotated.Token(), "Regenerated token was not persisted");
    Check(rotated.ModelPath == configured.ModelPath && rotated.Port == 9000 && rotated.StartMinimized, "Token rotation changed startup settings");
    Check(rotated.Parameters.SequenceEqual(configured.Parameters), "Parameter settings not preserved");
    Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", Path.Combine(tokenTestDirectory, "settings.json", "invalid"));
    try { rotated.RegenerateToken(); throw new Exception("Saved token to invalid directory"); }
    catch (IOException) { }
    Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", tokenTestDirectory);
    Check(Settings.Load().Token() == rotated.Token(), "Failed save changed persisted token");
    Console.WriteLine("PASS: automatic token persistence, explicit regeneration, settings preservation and save failure");
}
finally { Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", originalSettingsDirectory); }
var bitmap = BitmapSource.Create(2, 2, 96, 96, PixelFormats.Rgb24, null,
    new byte[] { 255,0,0, 255,0,0, 255,0,0, 255,0,0 }, 6);
var encoder = new PngBitmapEncoder(); encoder.Frames.Add(BitmapFrame.Create(bitmap));
using var stream = new MemoryStream(); encoder.Save(stream);
byte[] png = stream.ToArray();
var image = InferenceSession.Decode(png);
string exportDirectory = Path.Combine(Path.GetFullPath(args[0]), "exports-" + Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(exportDirectory);
foreach (string task in new[] { "classification", "detection", "segmentation" })
{
    using var session = new InferenceSession(Path.Combine(args[0], task + ".onnx"));
    Check(session.ParameterNames.Count == 0, "Image-only model requires parameters");
    var output = session.Infer(image);
    Check(output.Data.GetProperty("task").GetString() == task, "Wrong task");
    if (task == "segmentation") Check(output.Mask?.Length == 4, "Wrong mask size");
    var rendered = ResultRenderer.Render(image, output);
    Check(rendered.PixelWidth == 2, "Rendering failed");
    string jsonPath = Path.Combine(exportDirectory, task + ".json");
    string pngPath = Path.Combine(exportDirectory, task + ".png");
    await ResultExporter.SaveJsonAsync(jsonPath, output);
    await ResultExporter.SavePngAsync(pngPath, rendered);
    using (var saved = JsonDocument.Parse(await File.ReadAllTextAsync(jsonPath)))
    {
        Check(saved.RootElement.GetProperty("result").GetProperty("task").GetString() == task, "Saved task mismatch");
        if (task == "segmentation")
            Check(saved.RootElement.GetProperty("mask").EnumerateArray().Select(value => value.GetInt32()).SequenceEqual(output.Mask!), "Saved mask mismatch");
    }
    Check(InferenceSession.Decode(await File.ReadAllBytesAsync(pngPath)).Width == 2, "Saved PNG cannot be reopened");
    foreach (var path in new[] { jsonPath, pngPath })
    {
        byte[] original = await File.ReadAllBytesAsync(path);
        using (var locked = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None))
        {
            try
            {
                if (path == jsonPath) await ResultExporter.SaveJsonAsync(path, output);
                else await ResultExporter.SavePngAsync(path, rendered);
                throw new Exception("Overwrote locked output");
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException) { }
        }
        Check(original.SequenceEqual(await File.ReadAllBytesAsync(path)), "Failed export modified existing output");
    }
    Check(!Directory.EnumerateFiles(exportDirectory, "*.tmp").Any(), "Temporary export left behind");
}
Console.WriteLine("PASS: JSON/PNG roundtrip for three tasks and existing-file protection on save failure");
using (var parameterSession = new InferenceSession(Path.Combine(args[0], "parameters.onnx")))
{
    Check(parameterSession.ParameterNames.SequenceEqual(new[] { "weight", "height", "length" }), "Parameter names/order mismatch");
    foreach (var invalidParameters in new float[]?[] { null, Array.Empty<float>(), new float[] { 1 }, new float[] { 1, 2, float.NaN }, new float[] { float.PositiveInfinity, 2, 3 } })
    {
        try { parameterSession.Infer(image, invalidParameters); throw new Exception("Accepted missing/invalid parameters"); }
        catch (ArgumentException) { }
    }
    var baseline = parameterSession.Infer(image, new float[] { 0, 0, 0 });
    var changed = parameterSession.Infer(image, new float[] { 0, 20, 0 });
    Check(baseline.Data.GetRawText() != changed.Data.GetRawText(), "Parameters did not affect inference");
    using var parameterListener = new TcpListener(IPAddress.Loopback, 0);
    parameterListener.Start(); int parameterPort = ((IPEndPoint)parameterListener.LocalEndpoint).Port; parameterListener.Stop();
    string parameterToken = new('B', 64);
    try { await using var invalidServer = await ApiServer.StartAsync(parameterSession, parameterPort, parameterToken); throw new Exception("API started without required parameters"); }
    catch (ArgumentException) { }
    float[] fixedValues = { 0, 20, 0 };
    await using var parameterServer = await ApiServer.StartAsync(parameterSession, parameterPort, parameterToken, parameters: fixedValues);
    fixedValues[1] = 0;
    using var parameterClient = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{parameterPort}"), Timeout = TimeSpan.FromSeconds(10) };
    parameterClient.DefaultRequestHeaders.Authorization = new("Bearer", parameterToken);
    using var content = new ByteArrayContent(png); content.Headers.ContentType = new("image/png");
    using var response = await parameterClient.PostAsync("/infer", content);
    Check(response.IsSuccessStatusCode, "Parameter API inference failed");
    using var body = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
    Check(body.RootElement.GetProperty("result").GetRawText() == changed.Data.GetRawText(), "API did not retain a parameter snapshot");
}
Console.WriteLine("PASS: named auxiliary parameters, required values, finite validation, inference and API snapshot");
try { InferenceSession.Decode(new byte[0]); throw new Exception("Accepted empty image"); }
catch (InvalidDataException) { }
string token = new('A', 64);
Check(new Settings().WithToken(token).Token() == token, "Protected token roundtrip failed");
using var listener = new TcpListener(IPAddress.Loopback, 0);
listener.Start(); int port = ((IPEndPoint)listener.LocalEndpoint).Port; listener.Stop();
using var active = new InferenceSession(Path.Combine(args[0], "classification.onnx"));
await using var server = await ApiServer.StartAsync(active, port, token);
using var client = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}"), Timeout = TimeSpan.FromSeconds(10) };
using (var unauthorized = await client.GetAsync("/health")) Check(unauthorized.StatusCode == HttpStatusCode.Unauthorized, "Authentication missing");
client.DefaultRequestHeaders.Authorization = new("Bearer", token);
using (var health = await client.GetAsync("/health")) Check(health.IsSuccessStatusCode, "Health failed");
using (var invalid = await client.PostAsync("/infer", new StringContent("invalid"))) Check((int)invalid.StatusCode == 415, "Content type not checked");
using (var content = new ByteArrayContent(png))
{
    content.Headers.ContentType = new("image/png");
    using var response = await client.PostAsync("/infer", content);
    Check(response.IsSuccessStatusCode, "API inference failed");
    using var json = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
    Check(json.RootElement.GetProperty("result").GetProperty("task").GetString() == "classification", "API result mismatch");
}
client.DefaultRequestHeaders.Add("Origin", "https://example.com");
using (var origin = await client.GetAsync("/health")) Check(origin.StatusCode == HttpStatusCode.Forbidden, "Origin not rejected");
client.DefaultRequestHeaders.Remove("Origin");
client.DefaultRequestHeaders.Host = "example.com";
using (var host = await client.GetAsync("/health")) Check(host.StatusCode == HttpStatusCode.Forbidden, "Host not rejected");
Console.WriteLine("PASS: three tasks, renderer, auxiliary inputs, protected settings, API authentication/inference/origin/host");
Exception? windowError = null;
var ui = new Thread(() =>
{
    try
    {
        var application = new System.Windows.Application();
        var window = new MainWindow(new Settings().WithToken(token));
        window.Loaded += async (_, _) =>
        {
            try
            {
                var load = typeof(MainWindow).GetMethod("LoadModel", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                var read = typeof(MainWindow).GetMethod("ReadParameters", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!;
                var panel = (System.Windows.Controls.StackPanel)window.FindName("ParameterPanel");
                var fields = (System.Windows.Controls.StackPanel)window.FindName("ParameterFields");
                await (Task)load.Invoke(window, new object[] { Path.Combine(args[0], "parameters.onnx"), false })!;
                Check(panel.Visibility == System.Windows.Visibility.Visible, "Parameter panel hidden");
                var boxes = fields.Children.OfType<System.Windows.Controls.TextBox>().ToArray();
                Check(boxes.Length == 3 && boxes.All(box => box.Text == ""), "Parameter fields/defaults incorrect");
                try { read.Invoke(window, null); throw new Exception("Blank parameter accepted"); }
                catch (System.Reflection.TargetInvocationException error) when (error.InnerException is ArgumentException) { }
                for (int i = 0; i < boxes.Length; i++) boxes[i].Text = (i + 1).ToString();
                Check(((float[])read.Invoke(window, null)!).SequenceEqual(new float[] { 1, 2, 3 }), "GUI parameter order incorrect");
                await (Task)load.Invoke(window, new object[] { Path.Combine(args[0], "parameters.onnx"), false })!;
                Check(fields.Children.OfType<System.Windows.Controls.TextBox>().All(box => box.Text == ""), "New model reused parameter values");
                await (Task)load.Invoke(window, new object[] { Path.Combine(args[0], "classification.onnx"), false })!;
                Check(panel.Visibility == System.Windows.Visibility.Collapsed && fields.Children.Count == 0, "Image-only model retained parameter fields");
            }
            catch (Exception error) { windowError = error; }
            finally { window.Close(); }
        };
        application.Run(window);
    }
    catch (Exception error) { windowError = error; }
});
ui.SetApartmentState(ApartmentState.STA);
ui.Start();
if (!ui.Join(TimeSpan.FromSeconds(10))) throw new Exception("GUI shutdown timed out");
if (windowError != null) throw new Exception("GUI lifecycle failed", windowError);
Console.WriteLine("PASS: GUI conditional parameter fields, validation, model switch reset and asynchronous shutdown");
if (args.Length == 2)
{
    string settingDirectory = Path.Combine(Path.GetFullPath(args[0]), "settings-" + Guid.NewGuid().ToString("N"));
    string? previous = Environment.GetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR");
    listener.Start(); int headlessPort = ((IPEndPoint)listener.LocalEndpoint).Port; listener.Stop();
    try
    {
        Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", settingDirectory);
        var saved = new Settings { ModelPath = Path.GetFullPath(Path.Combine(args[0], "parameters.onnx")), Parameters = new float[] { 0, 20, 0 }, Port = headlessPort }.WithToken(token);
        saved.Save();
        Check(Settings.Load().ModelPath == saved.ModelPath, "Settings roundtrip failed");
        var start = new System.Diagnostics.ProcessStartInfo(Path.GetFullPath(args[1]), "--serve")
        { UseShellExecute = false, CreateNoWindow = true, WindowStyle = System.Diagnostics.ProcessWindowStyle.Hidden };
        using (var process = System.Diagnostics.Process.Start(start)!)
        {
            try
            {
                using var probe = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{headlessPort}"), Timeout = TimeSpan.FromSeconds(1) };
                probe.DefaultRequestHeaders.Authorization = new("Bearer", token);
                bool ready = false;
                for (int i = 0; i < 50 && !process.HasExited; i++)
                {
                    try { using var reply = await probe.GetAsync("/health"); ready = reply.IsSuccessStatusCode; }
                    catch (HttpRequestException) { }
                    catch (TaskCanceledException) { }
                    if (ready) break;
                    await Task.Delay(100);
                }
                Check(ready && process.MainWindowHandle == IntPtr.Zero, "Headless automatic startup failed");
                using var content = new ByteArrayContent(png); content.Headers.ContentType = new("image/png");
                using var inferenceReply = await probe.PostAsync("/infer", content);
                Check(inferenceReply.IsSuccessStatusCode, "Headless parameter inference failed");
            }
            finally { if (!process.HasExited) process.Kill(); await process.WaitForExitAsync(); }
        }
        (saved with { ModelPath = Path.Combine(settingDirectory, "missing.onnx") }).Save();
        using var failed = System.Diagnostics.Process.Start(start)!;
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        try { await failed.WaitForExitAsync(timeout.Token); }
        finally { if (!failed.HasExited) failed.Kill(); }
        Check(failed.ExitCode == 1 && File.Exists(Path.Combine(settingDirectory, "startup-error.log")), "Startup failure not reported");
        Console.WriteLine("PASS: saved settings, published headless API autostart, invalid model exit code");
    }
    finally { Environment.SetEnvironmentVariable("CURECO_INFERENCE_SETTINGS_DIR", previous); }
}
