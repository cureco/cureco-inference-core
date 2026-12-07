# C#

.NET 8以降・Windows x64。Cureco.Inference.Coreは共通ネイティブSDKを呼ぶバインディングです。

```xml
<PackageReference Include="Cureco.Inference.Core" Version="0.3.0" />
```

NuGet.orgからインストールできます。プロジェクトのフォルダーで実行します。

```sh
dotnet add package Cureco.Inference.Core
```

Visual Studioでは「NuGetパッケージの管理」で `Cureco.Inference.Core` を検索します。
ネイティブランタイムはパッケージに含まれます。最小サンプルの実行例:

```sh
dotnet restore examples/csharp/minimal/Minimal.csproj -r win-x64
dotnet run --project examples/csharp/minimal/Minimal.csproj -c Release -r win-x64 -- model.onnx image.rgb 640 480
```

```csharp
using Cureco.Inference;
using var engine = new Engine("model.onnx");
InferenceResult result = engine.Infer(rgbBytes, width, height, width * 3);
Console.WriteLine(result.Data.GetRawText());
int[]? mask = result.Mask;
```

PixelFormatでRGB/BGR/Grayを指定できます。ストライドはバイト単位です。
Dataは所有されたJSON、Maskは入力画像解像度のint32配列です。エンジン破棄後も結果は有効です。
タイル推論などはInferWithOptions(image, width, height, stride, optionsJson)で指定します。
領域分割ではConfidenceに画素ごとの信頼度（float）が入ります。
判定根拠マップを持つ分類モデルでは、ActivationMap（行優先のfloat配列、0〜1）とActivationMapWidth・ActivationMapHeightが入ります。持たないモデルではnullです。
補助入力はparametersで渡します。同一エンジンの推論・破棄は直列化されます。
同じ大きさの複数画像は、InferBatch(images, width, height, stride, imageCount, imageStride)でまとめて推論できます。i番目の画像はimagesのi × imageStrideバイト目から始まります。Dataのimagesには、1枚ずつ推論したときのDataと同じ内容が画像ごとに入ります。Mask・Confidence・ActivationMapは全画像分を画像の順に並べた配列になります。
特徴量モデル（features）ではFeaturesに特徴（行優先のfloat配列）が入り、形はDataのshapeです。
[簡易アプリ](../inference-app/README.md)が画像デコード・可視化・APIの応用例です。
SDK自体はGUIやHTTPに依存しません。
