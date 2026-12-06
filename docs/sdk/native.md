# C / C++

公開ABIはsdk/native/include/cureco/inference.h、
C++用RAIIラッパーはinference.hppです。

展開した配布SDKを参照してビルドします。

```sh
cmake -S examples/c/minimal -B build/c -DCMAKE_PREFIX_PATH=/path/to/native-sdk
cmake --build build/c --config Release
cmake -S examples/cpp/minimal -B build/cpp -DCMAKE_PREFIX_PATH=/path/to/native-sdk
cmake --build build/cpp --config Release
```

最小サンプルはデコーダ依存を避けるため、ヘッダーなしRGB8を受け取ります。

```text
cureco_c_example model.onnx image.rgb width height
cureco_cpp_example model.onnx image.rgb width height
```

image.rgbはwidth × height × 3バイト、行順RGBです。PNG/JPEGをそのまま渡せません。
実際の組み込みでは利用中の画像ライブラリでデコードしたバッファをci_runへ渡します。
WindowsではSDKのbin内のDLLを実行ファイルと同じフォルダに置きます。
Linuxではlibをライブラリ探索パスへ追加するかRPATHを設定します。

ci_create → ci_run → ci_result_destroy → ci_destroyの順で使用します。
タイル推論・検出件数の上限などはci_run_with_optionsにJSONで指定します（キーはinference.hを参照）。
領域分割の画素ごとの信頼度はci_result_confidenceで取得します（float32、maskと同じ並び）。
入力バッファはci_run完了まで有効に保ちます。
結果JSONとint32 maskはci_result_destroyまで有効で、保持する場合はコピーします。
判定根拠マップを持つ分類モデルでは、ci_result_activation_mapが1位クラスのfloat32格子（行優先、0〜1）と幅・高さを返します。
結果JSONにはactivation_map（class_id、width、height）が入ります。持たないモデルではnullと0を返します。
戻り値でエラーを確認し、同じスレッドでci_last_errorを読みます。文字列はUTF-8です。
C++のEngineとResultは破棄時にリソースを解放します。詳細は公開ヘッダーを参照してください。
