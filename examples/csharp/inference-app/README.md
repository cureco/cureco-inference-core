# Inference app

C# WPFによるSDK利用例です。InferenceApp.slnをVisual Studioで開いてください。
Cureco.Inference.Core NuGetを参照し、SDKソースを直接参照しません。

ONNX・画像読み込み、推論、検出枠/マスク表示、JSON/PNG保存、認証付きローカルAPI、
起動設定保存、API自動開始、GUI最小化、--serveによるGUIなし起動に対応します。
カメラ・PLC接続は含みません。補助パラメータの入力欄は、必要なモデルを読み込んだときだけ表示します。

[利用手順](../../../docs/inference-app/README.md) / [ビルド](../../../docs/building/README.md)
