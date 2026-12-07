# 簡易推論アプリ（ソース）

C# WPFで作った簡易推論アプリのソースです。`InferenceApp.sln`をVisual Studioで開いてください。
SDKはNuGetパッケージ`Cureco.Inference.Core`として参照します。参照しているバージョンがNuGet.orgに公開済みなら、そのままビルドできます。未公開のバージョンを使う手順は[ビルドと配布](../../../docs/building/README.md)にあります。

このアプリでは次の操作ができます。

- ONNXモデルと画像（PNG/JPEG/BMP）を開いて推論する
- 検出枠とマスクを画像に重ねて表示する
- 推論結果をJSON、表示画像をPNGで保存する
- トークン認証付きのローカルAPIで推論リクエストを受け付ける
- 起動設定に応じて、起動時にAPIを自動で開始したり、GUIを最小化して起動したりする
- `--serve`を付けて、ウィンドウを表示せずにAPIだけを起動する

アプリで実行できるのは、画像入力`img_tensor`だけを持つモデルです。補助入力`param_tensor`も持つモデルは、SDKで数値を渡して実行します（[Python SDK](../../../docs/sdk/python.md)、[C# SDK](../../../docs/sdk/csharp.md)）。

使い方は[簡易推論アプリ](../../../docs/inference-app/README.md)、ビルド手順は[ビルドと配布](../../../docs/building/README.md)にあります。
