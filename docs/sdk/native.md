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
セグメンテーションの画素ごとの信頼度はci_result_confidenceで取得します（float32、maskと同じ並び）。
インスタンスセグメンテーションでは、ci_result_maskが物体番号のint32マスク（0は物体なし、それ以外はその画素の物体の、結果JSONのinstancesにあるinstance_id）を返し、ci_result_confidenceがその画素の物体のマスク確率を返します。
入力バッファはci_run完了まで有効に保ちます。
結果JSONとint32 maskはci_result_destroyまで有効で、保持する場合はコピーします。
判定根拠マップを持つ分類モデルでは、ci_result_activation_mapが1位クラスのfloat32格子（行優先、0〜1）と幅・高さを返します。
結果JSONにはactivation_map（class_id、width、height）が入ります。持たないモデルではnullと0を返します。
異常検知モデル（anomaly）では、結果JSONにscore（異常スコア）・threshold（判定に使ったしきい値）・anomalous（異常と判定したかどうか）・tiles（モデルに渡したタイルの数）・anomaly_map（異常マップの幅width・高さheight）が入ります。ci_result_activation_mapは、契約のimage_scaleで縮小した後の画像と同じ大きさで、値が0〜1の異常マップ（行優先）と、その幅・高さを返します。値が大きいほど異常の度合いが高いことを表します。0〜1への変換方法は[モデル契約と拡張](model-contract.md)の「異常検知（anomaly）」を参照してください。ci_run_with_optionsの"anomaly_threshold"（0より大きい数）で、判定と異常マップの0〜1への変換に使うしきい値を指定できます（指定しないときは契約のthreshold）。
同じ大きさの画像をimage_count枚並べたバッファをci_run_batchに渡すと、全画像に同じ設定を適用してまとめて推論します。どのタスクでも使え、設定のJSONはci_run_with_optionsと同じです。
bytesには全画像分のバイト数を指定します。
先頭を0として、i番目の画像はpixelsからi × image_strideバイト進んだ位置から始まります。image_strideは、ある画像の先頭から次の画像の先頭までのバイト数です。隙間なく並べた場合はheight × stride（strideは1行のバイト数）です。
補助入力を使う分類モデルでは、paramsに画像ごとの値を画像の順に並べ、param_countに全画像分の個数を指定します。
ci_run_batchで推論した場合、分類・物体検出・セマンティックセグメンテーション・インスタンスセグメンテーション・異常検知の結果JSONは`{"task": タスク名, "images": [...]}`で、imagesには、ci_run_with_optionsで1枚ずつ推論したときの結果JSONと同じ内容が画像ごとに入ります。このとき、セマンティックセグメンテーション・インスタンスセグメンテーションのmaskと信頼度、分類の判定根拠マップ、異常検知の異常マップは、ci_result_mask・ci_result_confidence・ci_result_activation_mapから、全画像分を画像の順に続けて並べた配列で取得します。画像はすべて同じ大きさなので、1枚分の要素数はどの画像も同じです（マスクと信頼度は入力画像の幅×高さ、判定根拠マップ・異常マップはci_result_activation_mapが返す幅×高さ。異常マップは縮小後の大きさです）。
特徴量の抽出モデル（features）では、バッチ軸が可変なら全画像を1回のモデル実行でまとめて推論し、1に固定したモデルなら1枚ずつ順に推論します。特徴ベクトルはci_result_tensorで取得します。戻り値はfloat32・行優先の配列で、形は結果JSONのshape（先頭が画像数）に入っています。要素数はcountが指す変数に書き込まれます。ci_runで1枚を推論した場合も、ci_result_tensorは先頭が1（画像数1）の形で特徴ベクトルを返します。
ci_result_tensorのポインターはci_result_destroyを呼ぶまで有効です。破棄後も使う場合はコピーします。
ci_run_batchとci_result_tensorは0.4.0で追加した関数です。ABIのバージョンはv1のまま変わりません。0.3.0以前のSDKライブラリと組み合わせて動く可能性があるアプリでは、GetProcAddress（Windows）またはdlsym（Linux）で両方のシンボルがあることを確かめてから呼び出します。
戻り値でエラーを確認し、同じスレッドでci_last_errorを読みます。文字列はUTF-8です。
C++のEngineとResultは破棄時にリソースを解放します。詳細は公開ヘッダーを参照してください。
