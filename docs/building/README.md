# ビルドと配布

ビルド定義は次の4つです。

| 成果物 | ビルド定義 |
| --- | --- |
| Native SDK | `sdk/native/package.py` |
| Python wheel | `sdk/python/pyproject.toml` |
| NuGetパッケージ | `sdk/csharp/Cureco.Inference/Cureco.Inference.csproj` |
| 簡易推論アプリのインストーラー | `examples/csharp/inference-app/installer/InferenceApp.iss` |

## Native SDK

CMake 3.24以降、C++17コンパイラ、対象OS・CPU用のONNX Runtime（ORT）、nlohmann/jsonのヘッダーを使います。
CIでは、Windows x64版をORTのDirectML版で、Linux x64版をmanylinux_2_28コンテナでORTのCPU版・CUDA版でビルドします。
`.github/scripts/fetch_onnxruntime.py`は、ORTのNuGetパッケージを`-DONNXRUNTIME_ROOT`に指定できる構成（`include/`・`lib/`）に展開します。展開先にはORTのLICENSEとThirdPartyNoticesも入ります。

バージョンの値は、CIと同じく`.github/workflows/validate.yml`の`ORT_LINUX_VERSION`・`ORT_DIRECTML_VERSION`・`DIRECTML_VERSION`を使います。

Linux x64（CPU版）の例：

```sh
python .github/scripts/fetch_onnxruntime.py --package Microsoft.ML.OnnxRuntime --version <ORT_LINUX_VERSION> --rid linux-x64 --output deps/ort
cmake -S sdk/native -B build/native -DONNXRUNTIME_ROOT=$PWD/deps/ort -DCURECO_JSON_INCLUDE_DIR=<nlohmann/jsonのincludeフォルダ>
cmake --build build/native --config Release
python sdk/native/package.py --build-dir build/native --ort-root deps/ort --json-license <nlohmann/jsonのLICENSE.MIT> --target linux-x64 --output sdk/native/runtime
```

Linux x64（CUDA版）の例：

```sh
python .github/scripts/fetch_onnxruntime.py --package Microsoft.ML.OnnxRuntime.Gpu.Linux --version <ORT_LINUX_VERSION> --rid linux-x64 --output deps/ort-gpu
cmake -S sdk/native -B build/native-gpu -DONNXRUNTIME_ROOT=$PWD/deps/ort-gpu -DCURECO_JSON_INCLUDE_DIR=<nlohmann/jsonのincludeフォルダ>
cmake --build build/native-gpu --config Release
python sdk/native/package.py --build-dir build/native-gpu --ort-root deps/ort-gpu --json-license <nlohmann/jsonのLICENSE.MIT> --target linux-x64-gpu --output build/native-gpu-sdk
```

Windows x64（DirectML版、PowerShell）の例：

```powershell
python .github/scripts/fetch_onnxruntime.py --package Microsoft.ML.OnnxRuntime.DirectML --version <ORT_DIRECTML_VERSION> --directml-version <DIRECTML_VERSION> --rid win-x64 --output deps/ort
cmake -S sdk/native -B build/native -A x64 "-DONNXRUNTIME_ROOT=$pwd/deps/ort" "-DCURECO_JSON_INCLUDE_DIR=<nlohmann/jsonのincludeフォルダ>"
cmake --build build/native --config Release
python sdk/native/package.py --build-dir build/native --ort-root deps/ort --json-license <nlohmann/jsonのLICENSE.MIT> --notice DirectML-LICENSE.txt=deps/ort/notices/DirectML-LICENSE.txt --notice DirectML-ThirdPartyNotices.txt=deps/ort/notices/DirectML-ThirdPartyNotices.txt --target win-x64 --output sdk/native/runtime
```

`package.py`の`--output`には、まだ存在しないフォルダを指定します（既にあるとエラーで終了します）。生成物は`.gitignore`でGitの管理から外しています。
GitHub Releasesで配布しているのは`win-x64`・`linux-x64`・`linux-x64-gpu`の3種類で、CIでビルド・テストしているのもこの3種類です。`--target linux-arm64`でもビルドできますが、配布とCIテストの対象外です。
DirectMLなど追加ランタイムのライセンス文書は、上の例のように`--notice <名前>=<パス>`で同梱します。

## Python

```sh
python -m pip wheel --no-deps ./sdk/python -w dist/wheels
python -m pip install <dist/wheelsにできた.whlファイルのパス>
```

wheelには`sdk/native/runtime`のNative SDKを同梱します。別の場所のNative SDKを使うときは、環境変数`CURECO_NATIVE_SDK_DIR`で指定します。
ビルド時に、ABIとCPUアーキテクチャが対象と一致するか、ライセンス文書が入っているかを検査し、そのOS・CPU用のwheelを作ります。
sdist（ソース配布）からビルドするときも、ビルド済みのNative SDKを用意します。

CUDA版のwheel（`cureco-inference-core-gpu`）は、次の順に作ります。

1. 元に戻せるよう、`sdk/python/pyproject.toml`を別の場所にコピーしておきます。
2. `python .github/scripts/gpu_variant.py sdk/python/pyproject.toml`を実行し、`sdk/python/pyproject.toml`のパッケージ名と依存をCUDA版に書き換えます。
3. 環境変数`CURECO_NATIVE_SDK_DIR`にCUDA版のNative SDK（例：`build/native-gpu-sdk`）を指定し、上の`pip wheel`を実行します。
4. コピーしておいたファイルで`pyproject.toml`を元に戻します（Gitで取得した場合は`git checkout sdk/python/pyproject.toml`でも戻せます）。

## C#と簡易推論アプリ

.NET SDK 8以降を使います。WPFアプリのビルドにはWindowsが必要です。

```powershell
dotnet pack sdk/csharp/Cureco.Inference/Cureco.Inference.csproj -c Release -o dist/nuget -p:RuntimeIdentifier=win-x64 -p:CurecoNativeRuntimeDir=<Windows版Native SDKのbinフォルダ（例：sdk/native/runtime/bin）>
dotnet restore examples/csharp/inference-app/InferenceApp.sln -r win-x64 --source ./dist/nuget --source https://api.nuget.org/v3/index.json
dotnet publish examples/csharp/inference-app/src/InferenceApp.csproj -c Release -r win-x64 --self-contained true -o dist/app
```

簡易推論アプリとC#の最小サンプルは、NuGetパッケージ`Cureco.Inference.Core`を通してSDKを使います。
NuGet.orgに公開済みのバージョンを参照している間は、Visual Studioで`InferenceApp.sln`を開けばそのままビルドできます。
自分でビルドしたNuGetパッケージをVisual Studioで試すときは、パッケージソースに`dist/nuget`を追加します（上のコマンドでは`--source`で指定しています）。
同じバージョン番号でNuGetパッケージを作り直して試すときは、上の`dotnet restore`と`dotnet publish`に`-p:RestorePackagesPath=<専用フォルダ>`を付けます。指定しないと、NuGetのキャッシュに残った古いパッケージが使われます。

`dotnet publish`は、`dist/app`にアプリ本体とライセンス文書（`licenses`フォルダ）を出力します。配布用ZIPは`dist/app`の中身をまとめて作ります。
GitHub Releasesで配布しているのはZIPです。インストーラーが必要なときは、Inno Setupで作ります（`ISCC /DPublishDir=<dist/appの絶対パス> examples/csharp/inference-app/installer/InferenceApp.iss`）。

## 検証

```sh
python -m pip install pytest onnx numpy Pillow
python tests/integration/test_sdk.py build/fixtures          # C#テスト用の合成モデルを作る（pytestは実行時に自分で作る）
python -m pytest tests/integration sdk/python/tests -q
dotnet run --project examples/csharp/inference-app/tests/InferenceApp.Tests.csproj -c Release -r win-x64 -- build/fixtures
python .github/scripts/public_source.py                      # 公開ソースの検査
```

次の環境変数を設定すると、その言語でもPythonと同じ結果になるかを確かめるテストを実行します。設定していない言語のテストはスキップされます。

- `CURECO_EXAMPLES_DIR`（C・C++）：ビルドしたC/C++最小サンプルの実行ファイルを集めたフォルダ
- `CURECO_DOTNET_SMOKE`（C#）：ビルドしたC#最小サンプルの`Minimal.dll`のパス

`tests/integration/test_provider_consistency.py`は、すべてのタスク（分類・活性化マップ・検出・セグメンテーション・
インスタンスセグメンテーション・異常検知・特徴量・タイル推論）で、CPUの結果と自動選択（"auto"）および利用可能な
各アクセラレータ（明示指定）の結果が許容誤差内で一致するかを確かめます。許容誤差はファイル冒頭のToleranceにあります
（信頼度・スコア1e-4、0〜1のマップ2e-3、ボックス1ピクセル、マスクの一致99.9%以上）。同じプロバイダでの再実行、
バッチと1枚ずつの推論、画像全体を覆う1枚のタイルとタイルなしの結果も比べます。
比べたプロバイダは実行の最後に表示されます。一覧にあっても読み込めないプロバイダ（GPUのない環境のCUDAなど）は
失敗にせず理由を表示します。環境変数`CURECO_REQUIRE_PROVIDERS`（カンマ区切り）に指定したプロバイダは、
読み込めないとテストが失敗します。

リリース前には、ソース・Gitの全履歴・依存物・ライセンス・生成したアーカイブを監査します。
そのうえで、.NETやONNX Runtimeを入れていないPCで、Python・C・C++・C#の最小サンプル（C#は自己完結型で発行したもの）と簡易推論アプリが、SDKだけで動くことを確かめます。
確かめる内容は、分類・物体検出・セマンティックセグメンテーションの推論と、簡易推論アプリの保存・起動設定・APIです。

## 公開

1. リリースノート`.github/release-notes/v<バージョン>.md`と`CHANGELOG.md`に変更点を書き、[パッケージの公開](publishing.md)に挙げた全ファイルのバージョンを上げて、1つのコミットで`main`に入れます。
2. `.github/workflows/release.yml`が全配布物をビルド・テストし、GitHub Releasesに下書きを作ります。`SHA256SUMS.txt`も自動で添付されます。公開前に`main`へもう一度pushすると、下書きは作り直されます。
3. 下書きの配布物を確認し、`SHA256SUMS.txt`のSHA-256をメッセージに書いた注釈付きタグ`v<バージョン>`を、下書きの元になったコミットに付けてpushします。リリースが公開され、続けてPyPI（`publish-pypi.yml`）とNuGet.org（`publish-nuget.yml`）にも公開されます。

Linux x64のCUDA版wheelは、GitHub Releasesだけで配布します。
`InferenceApp.exe`にはコード署名がないため、ZIPのファイル名に`unsigned`が付きます。リリースノートにも「コード署名なし」と書きます。
タグの書式とPyPI・NuGet.orgの設定は[パッケージの公開](publishing.md)にあります。

ソースZIPもリリースのときに自動で作られます。手元で作るときは次のコマンドを使います。検査済みのファイルだけが入ります。

```sh
python .github/scripts/public_source.py --archive dist/cureco-inference-source.zip
```
