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
セグメンテーションではConfidenceに画素ごとの信頼度（float）が入ります。
インスタンスセグメンテーションでは、Dataのinstancesに物体ごとの結果が入り、Maskは物体番号のint32配列（0は物体なし、それ以外はその画素の物体の、instancesにあるinstance_id）、Confidenceは画素ごとの配列で、物体のある画素にはその物体のマスク確率、物体なしの画素には0が入ります。
判定根拠マップを持つ分類モデルでは、ActivationMap（行優先のfloat配列、0〜1）とActivationMapWidth・ActivationMapHeightが入ります。持たないモデルではnullです。
補助入力はparametersで渡します。同一エンジンの推論・破棄は直列化されます。
同じ大きさの複数画像は、InferBatch(images, width, height, stride, imageCount, imageStride, optionsJson)でまとめて推論できます。どのタスクでも使えます。optionsJsonには1枚ずつ推論するときと同じ設定を書き、その設定が全画像に適用されます。先頭を0として、i番目の画像は引数imagesの先頭からi × imageStrideバイト進んだ位置から始まります。imageStrideは、ある画像の先頭から次の画像の先頭までのバイト数です。隙間なく並べた場合はheight × strideです。補助入力を使う分類モデルでは、parametersに画像ごとの値を画像の順に並べて渡します。
分類・物体検出・セマンティックセグメンテーション・インスタンスセグメンテーションでは、InferBatchの結果のDataは`{"task": タスク名, "images": [...]}`の形のJSONで、"images"には1枚ずつ推論したときのDataと同じ内容が画像ごとに入ります。InferBatchでは、セマンティックセグメンテーション・インスタンスセグメンテーションのMask・Confidenceと分類のActivationMapも、全画像分を画像の順に続けて並べた1つの配列になります。
異常検知モデル（anomaly）では、Dataにscore・threshold・anomalous・tilesが入り、ActivationMap（ActivationMapWidth×ActivationMapHeight）に0〜1の異常マップが入ります。
特徴量の抽出モデル（features）では、Featuresに特徴ベクトル（行優先のfloat配列）が入ります。形はDataのshape（先頭が画像数）に入っています。バッチ軸が可変のモデルは全画像を1回のモデル実行でまとめて推論し、1に固定したモデルは1枚ずつ順に推論します。Inferで1枚を推論した場合も、形の先頭は1（画像数1）です。
[簡易アプリ](../inference-app/README.md)が画像デコード・可視化・APIの応用例です。
SDK自体はGUIやHTTPに依存しません。
