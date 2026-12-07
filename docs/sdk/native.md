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
パッチ特徴モデル（patch_features）のうちバッチ軸が可変のモデルでは、ci_run_batchに同じ大きさの画像をimage_count枚並べたバッファを渡すと、1回の呼び出しでまとめて推論できます。
bytesには全画像分のバイト数を指定します。
先頭を0として、i番目の画像はpixelsからi × image_strideバイト進んだ位置から始まります。image_strideは、ある画像の先頭から次の画像の先頭までのバイト数です。隙間なく並べた場合はheight × stride（strideは1行のバイト数）です。
バッチ軸を1に固定したモデルでは、ci_run、またはimage_countを1にしたci_run_batchを使います。
特徴はci_result_tensorで取得します。戻り値はfloat32・行優先の配列で、形は結果JSONのshapeに入っています。要素数はcountが指す変数に書き込まれます。このポインターはci_result_destroyを呼ぶまで有効です。破棄後も使う場合はコピーしてください。
ci_run_batchとci_result_tensorは0.3.0より後のリリースで追加されましたが、ABIのバージョン（v1）は変わっていません。アプリを0.3.0以前のSDKライブラリと組み合わせて使う可能性がある場合は、GetProcAddress（Windows）またはdlsym（Linux）で両方のシンボルがあることを確認してから呼び出してください。
戻り値でエラーを確認し、同じスレッドでci_last_errorを読みます。文字列はUTF-8です。
C++のEngineとResultは破棄時にリソースを解放します。詳細は公開ヘッダーを参照してください。
