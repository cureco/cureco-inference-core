# Cureco Inference SDK

ONNXモデルで画像の分類・物体検出・セマンティックセグメンテーション・インスタンスセグメンテーションと特徴量の抽出を実行する推論SDK（Python・C/C++・C#）と、ダウンロードしてすぐ使えるWindows用の簡易推論アプリです。

| 目的 | ドキュメント |
| --- | --- |
| プログラムを書かずにアプリで推論する | [簡易推論アプリ](docs/inference-app/README.md) |
| Pythonのプログラムに組み込む | [Python SDK](docs/sdk/python.md) |
| C/C++のプログラムに組み込む | [Native SDK](docs/sdk/native.md) |
| C#のプログラムに組み込む | [C# SDK](docs/sdk/csharp.md) |
| ソースからビルドする | [ビルドと配布](docs/building/README.md) |

## 入手

| 配布物 | 入手先 |
| --- | --- |
| Python wheel `cureco-inference-core`（Windows x64・Linux x64） | PyPI（`pip install cureco-inference-core`）、GitHub Releases |
| Python wheel `cureco-inference-core-gpu`（Linux x64・CUDA版、約250 MB） | GitHub Releases（PyPIのファイルサイズ上限を超えるため） |
| NuGetパッケージ `Cureco.Inference.Core`（Windows x64） | NuGet.org、GitHub Releases |
| Native SDK（`NativeSDK-win-x64.zip`・`NativeSDK-linux-x64.zip`・`NativeSDK-linux-x64-gpu.zip`） | GitHub Releases |
| 簡易推論アプリのZIP（`InferenceApp-win-x64-unsigned.zip`） | GitHub Releases |

配布物は[GitHub Releases](https://github.com/cureco/cureco-inference-core/releases)にまとめています。同じバージョンなら、どこから入手しても中身は同じです。
対応環境はWindows x64とLinux x64（glibc 2.28以降）です。

## アクセラレータ

既定では、同梱のONNX Runtimeで使えるアクセラレータを自動で選びます。選んだアクセラレータでモデルを読み込めないときは、CPUで実行します。

| 配布物 | 同梱のONNX Runtime | 自動で使うアクセラレータ |
| --- | --- | --- |
| Windows x64（wheel・NuGetパッケージ・Native SDK） | DirectML版 | DirectX 12対応GPU（DirectML） |
| Linux x64 CPU版（wheel `cureco-inference-core`・`NativeSDK-linux-x64.zip`） | CPU版 | CPUのみ |
| Linux x64 CUDA版（wheel `cureco-inference-core-gpu`・`NativeSDK-linux-x64-gpu.zip`） | CUDA版 | NVIDIA GPU（CUDA 13・cuDNN 9が必要） |

CUDA版のwheelは、GitHub Releasesからダウンロードしたファイルを`python -m pip install "<ダウンロードした.whlファイルのパス>[cuda]"`でインストールすると、CUDA 13とcuDNN 9もpipで一緒に入ります。NVIDIAドライバーはCUDA 13に対応したものをインストールしておきます。CPU版とCUDA版のwheelは、同じ環境にどちらか1つだけ入れます。
CUDA版のNative SDKを使うときは、CUDA 13対応のNVIDIAドライバー、CUDA 13、cuDNN 9をシステムにインストールしておきます。
アクセラレータ（ONNX Runtimeの実行プロバイダ）を選ぶ順番と指定方法は[実行プロバイダ](docs/sdk/providers.md)にあります。

## 使えるモデル

使えるのは、モデルの入出力の仕様を書いたJSON（モデル契約）を、ONNXのメタデータ`cureco_contract`に書き込んだモデルです。
モデル契約には次の内容を書きます。

- タスク（分類・物体検出・セマンティックセグメンテーション・インスタンスセグメンテーション・特徴量の抽出）
- 画像入力`img_tensor`の型と形
- 画像のほかに数値も受け取るモデルでは、補助入力`param_tensor`の型と形
- 出力の意味、前処理、クラス名

モデル側の条件は次のとおりです。

- 画像入力の名前が`img_tensor`で、float32・NCHW・3チャネル・高さと幅が固定であること
- 出力がタスクごとの形であること（分類：ロジット[B,C]、物体検出：`boxes`・`labels`・`scores`、セマンティックセグメンテーション：ロジット[B,C,H,W]、インスタンスセグメンテーション：`boxes`・`labels`・`scores`・`masks`（物体ごとの枠内マスク確率）、特徴量の抽出：`features`[B,C]（画像ごと）または[B,P,C]（画像を格子に分けた区画ごと））
- 重みも含めて1つのONNXファイルにまとまっていること

インスタンスセグメンテーションでは、物体を1個ずつ見分け、物体ごとのマスクを返します。接している物体も別々に数え、物体ごとの面積（画素数）を返します。
特徴量の抽出では、モデルが出力する特徴ベクトルをそのまま受け取れます。類似画像の検索や、良品画像との比較による異常検知などに使えます。
同じ大きさの複数画像は、どのタスクでもまとめて推論できます（[まとめて推論](docs/sdk/model-contract.md#まとめて推論)）。

手持ちのONNXモデルは、この条件に合っていれば、モデル契約を書き込むと使えます。入力名や出力の形は、ONNXに書き出すとき（PyTorchなら`torch.onnx.export`の`input_names`・`output_names`）に合わせます。書き方は[モデル契約](docs/sdk/model-contract.md)にあります。

## 構成

```text
sdk/
  native/                  C++の推論処理、C ABI、C++ラッパー
  python/                  Pythonバインディング、wheelのビルド
  csharp/                  C#バインディング、NuGetパッケージのビルド
examples/
  python/minimal/          Pythonの最小サンプル
  c/minimal/               Cの最小サンプル
  cpp/minimal/             C++の最小サンプル
  csharp/minimal/          C#の最小サンプル
  csharp/inference-app/    簡易推論アプリ（Visual Studioソリューション、テスト、インストーラー定義）
tests/integration/         合成モデルで各言語の結果が一致するかを確かめるテスト
docs/                      利用・組み込み・ビルドの手順
.github/                   公開ソースの検査とビルドCI
```

推論処理は`sdk/native`の1か所にまとめ、PythonとC#からは同じNative SDKを呼びます。
簡易推論アプリは、NuGetパッケージ`Cureco.Inference.Core`を使ったSDKの組み込み例でもあります。

ソースコードは[MITライセンス](LICENSE)で公開しています。依存ライブラリのライセンス文書は各配布物に同梱しています。
モデルファイルは信頼できる入手元のものだけを使ってください。詳しくは[セキュリティ方針](SECURITY.md)にあります。
