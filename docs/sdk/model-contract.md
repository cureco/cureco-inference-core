# モデル契約と拡張

現在の契約はschema_version=1、C ABIはv1です。
ONNXメタデータcureco_contractにJSONで保存します。
グラフと契約のシグネチャが不一致の場合は拒否し、不明な出力を推測で解釈しません。

| タスク | グラフ出力 | 結果 |
| --- | --- | --- |
| classification | output: float32 [B,C] logits（任意でcam: float32 [B,C,h,w]） | 全クラスのラベル・信頼度（降順。任意で1位の判定根拠マップ） |
| detection | boxes: float32、labels: int64、scores: float32 | 元画像座標xyxy・ラベル・信頼度 |
| segmentation | output: float32 [B,C,H,W] logits | 元画像解像度のint32クラスIDマスク |
| patch_features | features: float32 [B,P,C] | パッチごとのC次元特徴ベクトル（画像あたりP個） |

ONNXは1ファイルで完結している必要があります（外部データファイルには非対応）。
画像入力はimg_tensor、float32 NCHW、3チャネル、固定のモデル入力高さ・幅です。
1回の呼び出しは画像1枚です。ただし、バッチ軸を可変にしたpatch_featuresモデルでは、同じ大きさの複数画像を1回の呼び出しで推論できます。分類の補助入力にはparam_tensorを使いSDKからfloat配列を渡します。
簡易アプリは補助入力が必要なモデルを拒否します。

前処理はSDKでRGB、bicubic/antialias stretch resize、1/255スケール、
指定時に3チャネルmean/std正規化を行います。
検出はモデル入力画像ピクセルxyxy、0始まりクラスID、confidenceを受け取ります。
NMS=inside_graphなら再適用せず、not_appliedならSDK内NMSを使用します。
セグメンテーションはクラス軸argmax後に元画像へ最近傍リサイズします。
mask_policyを指定する場合background_modeはimplicit/explicit、ignore_indexは255です。

任意のextensions.tilingに{"tile_width": 幅, "tile_height": 高さ}（元画像ピクセル）を書くと、
タイル推論で窓の大きさを省略したときの既定値になります。学習時に同じ大きさで切り出したモデルに使います。
## 判定根拠マップ（任意の拡張）

分類モデルは、ロジットに加えてクラスごとの判定根拠マップ（Grad-CAMなど）を出力できます。
グラフ出力を ["output", "cam"] のように2つにし、契約のextensionsで宣言します。

```json
"extensions": {"class_activation_map": {"output": "cam", "layout": "NCHW", "class_axis": 1,
                                        "method": "grad_cam", "values": "non_negative_unnormalized"}}
```

出力はfloat32 [B,C,h,w]で、Cはクラス数、h・wはモデル入力全体を覆う格子です（入力のstretch resizeにより元画像全体へ線形に対応します）。
値は0以上で正規化しません。SDKは1位クラスの面を取り出し、その最大値で割って0〜1にして返します。
宣言されていない追加出力、宣言と名前・並びが違う出力は拒否します。宣言のないモデルは従来どおり動作します。

## パッチ特徴（patch_features）

モデルが画像を格子状のパッチに分け、パッチごとの特徴ベクトルを返すタスクです。
たとえば異常検知で、良品画像の特徴と比べるための特徴抽出をSDKで実行するときに使います。
出力はfeatures（float32 [B,P,C]）の1つだけです。契約のoutput_semanticsには次のように書きます。

```json
"output_semantics": {"features": "patch_embeddings", "layout": "NPC", "grid": [16, 16]}
```

layoutにはNPC（画像・パッチ・チャネルの順）を指定します。
gridはパッチ格子の行数・列数で、省略できます。指定する場合、行数×列数はPと一致させます。
前処理は他のタスクと同じです（SDKでRGB化、bicubic/antialias stretch resize、1/255スケール、指定時はmean/std正規化）。
入力画像がモデル入力と同じ大きさなら、resizeで画素値は変わりません（1/255スケールと、指定時の正規化は適用されます）。
SDKの前処理の後に必要な処理（モデル内部の解像度への拡大など）は、ONNXグラフに含めてください。
img_tensorの先頭次元（バッチ軸）を固定値ではなく次元名（例："batch"）で宣言したモデルは、複数画像を1回の呼び出しで推論できます（Cはci_run_batch、Pythonはextract_features）。
バッチ軸を1に固定したモデルでは、1回の呼び出しに画像を1枚だけ渡します（Cはci_runまたは画像数1のci_run_batch、Pythonはinferenceまたは画像数1のextract_features）。2枚以上を渡すとエラーになります。

具体例はtests/integration/test_sdk.pyのwrite_modelとwrite_patch_modelで生成できます。
入力名・dtype・shape、output_semantics、preprocessing、idx_to_classなどを確認できます。
既存形式の受け付けは限定的です。新しいモデルにはv1契約を明示してください。

## アルゴリズムの追加

既存契約へ正規化できる新しいネットワークは、言語バインディングやアプリの変更を不要にします。
意味が異なる出力は、識別可能なタスク・契約バージョンを定義し、sdk/nativeに検証・前後処理、
合成モデルの横断テストを追加します。ABI変更は別途バージョン管理し既存ABIを破壊しません。
不明な契約は明示的な未対応エラーにします。汎用プラグイン機構の先行公開はしません。
