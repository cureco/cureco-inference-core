# モデル契約と拡張

現在の契約はschema_version=1、C ABIはv1です。
ONNXメタデータcureco_contractにJSONで保存します。
グラフと契約のシグネチャが不一致の場合は拒否し、不明な出力を推測で解釈しません。

| タスク | グラフ出力 | 結果 |
| --- | --- | --- |
| classification | output: float32 [B,C] logits（任意でcam: float32 [B,C,h,w]） | 全クラスのラベル・信頼度（降順。任意で1位の判定根拠マップ） |
| detection | boxes: float32、labels: int64、scores: float32 | 元画像座標xyxy・ラベル・信頼度 |
| segmentation | output: float32 [B,C,H,W] logits | 元画像解像度のint32クラスIDマスク |
| instance_segmentation | boxes: float32、labels: int64、scores: float32、masks: float32 [N,1,h,w] 枠内マスク確率 | 物体ごとの結果（元画像座標のbox（xyxy）・ラベル・信頼度・面積）と、元画像と同じ大きさのint32物体番号マスク |
| features | features: float32 [B,C]、または [B,P,C] | 画像1枚につき1本のC次元特徴ベクトル、または画像を格子に分けた区画ごとのC次元特徴ベクトル（画像1枚につきP本） |

ONNXは1ファイルで完結している必要があります（外部データファイルには非対応）。
画像入力はimg_tensor、float32 NCHW、3チャネル、固定のモデル入力高さ・幅です。
画像は1枚ずつ渡すほか、同じ大きさの複数画像をまとめて渡せます（[まとめて推論](#まとめて推論)）。分類の補助入力にはparam_tensorを使いSDKからfloat配列を渡します。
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

## インスタンスセグメンテーション（instance_segmentation）

物体を1個ずつ見分け、物体ごとのマスクを返すタスクです。接している物体も別々に数え、物体ごとの面積（画素数）を返します。
モデルが出力するのは、物体ごとの枠内マスク確率（グラフ出力masks）です。SDKはこれを、元画像と同じ大きさの物体番号マスク（結果のmask）にして返します。
モデルのグラフ出力には、boxes・labels・scores・masksの4つをこの順に定義します。boxes・labels・scoresは物体検出と同じ形と意味です（[N,4]・[N]・[N]、またはバッチ軸付きの[1,N,4]・[1,N]・[1,N]）。
masksはfloat32 [N,1,h,w]（バッチ軸付きなら[1,N,h,w]）で、物体ごとの枠の内側を覆う確率（0〜1）の格子です（N：物体の数、h・w：格子の行数・列数）。Mask R-CNNのマスクヘッドが出す[N,1,h,w]の確率を、変換せずそのままmasksとして出力できます。

```json
"output_semantics": {"boxes": "xyxy", "coordinate_space": "input_image_pixels", "labels": "zero_based_class_id",
                     "scores": "confidence", "masks": "box_probability"},
"nms": "inside_graph"
```

nmsは物体検出と同じです。inside_graphなら、重複した検出を除くNMS（非最大抑制）をモデルのグラフ内で済ませておきます。

SDKは、信頼度がしきい値（confidence_threshold、既定0.25）以上の物体を信頼度の高い順に並べ、各マスクをboxesの枠の大きさへ双線形補間で拡大し、元画像上の枠の位置に置きます。
マスク確率がmask_threshold（既定0.5）以上の画素に、その物体の番号を割り当てます。2つの物体が重なる画素には、信頼度の高い物体の番号を割り当てます。
次のいずれかに当てはまる物体は、結果に含めません。
- mask_threshold以上の画素が1つもない物体
- mask_threshold以上の画素がすべて、信頼度のより高い別の物体の画素になった物体

結果は、物体のリストinstancesと、元画像と同じ大きさのint32物体番号マスクです。instancesの各要素には、物体番号instance_id（画像ごとに、信頼度の高い順に1、2、…と付く番号）・class_id・label・confidence・box（元画像座標xyxy）・area（画素数）が入ります。物体番号マスクの値は、0が物体なし、それ以外がその画素の物体のinstance_idです。画素ごとの信頼度（ci_result_confidence、Pythonのconfidence）には、物体のある画素にはその物体のマスク確率、物体なしの画素には0が入ります。
max_detectionsを指定すると、しきい値以上の物体のうち信頼度の高いものから最大max_detections個を結果に含めます（既定は上限なし）。タイル推論（tiling）を指定できるのは物体検出とセマンティックセグメンテーションです。インスタンスセグメンテーションは画像全体を1回で推論します。

## 特徴量の抽出（features）

モデルが出力する特徴ベクトルを、SDKがそのまま返すタスクです。類似画像の検索、良品画像との比較による異常検知、クラスタリングなどに使う特徴量を、SDKで抽出するときに使います。
出力はfeatures（float32）の1つだけです。featuresの形は、契約のoutput_semanticsのlayoutで指定します。

| layout | featuresの形 | 内容 |
| --- | --- | --- |
| NC | [B,C] | 画像1枚につき1本のC次元特徴ベクトル |
| NPC | [B,P,C] | 画像を格子に分けた区画ごとのC次元特徴ベクトル（画像1枚につきP本） |

契約のoutput_semanticsには、layoutに応じてどちらか一方を書きます。

NCの場合：

```json
"output_semantics": {"features": "embeddings", "layout": "NC"}
```

NPCの場合：

```json
"output_semantics": {"features": "embeddings", "layout": "NPC", "grid": [16, 16]}
```

output_semanticsのfeaturesには、出力が特徴ベクトルであることを表す"embeddings"を指定します。

layoutがNPCのときは、gridに格子の行数・列数を書けます（省略可）。書く場合は、行数×列数をPと一致させます。
前処理は他のタスクと同じです（SDKでRGB化、bicubic/antialias stretch resize、1/255スケール、指定時はmean/std正規化）。
入力画像がモデル入力と同じ大きさなら、resizeで画素値は変わりません（1/255スケールと、指定時の正規化は適用されます）。
SDKの前処理の後に必要な処理（モデル内部の解像度への拡大、出力する特徴ベクトルのL2正規化など）は、ONNXグラフに含めます。

## まとめて推論

同じ大きさの複数画像を1回の呼び出しでまとめて推論できます（Cはci_run_batch、Pythonはinference_batchとextract_features、C#はInferBatch）。どのタスクでも使え、設定は全画像に共通です。

- 分類・物体検出・セマンティックセグメンテーション・インスタンスセグメンテーション：1枚ずつ推論するときと同じ設定（信頼度のしきい値、タイル推論など）で順に推論し、画像ごとの結果を返します。補助入力を使う分類モデルには、画像ごとに補助入力の値を渡します。
- 特徴量の抽出：img_tensorの先頭次元（バッチ軸）を次元名（例："batch"）で宣言したモデルは、全画像を1回のモデル実行でまとめて推論します。バッチ軸を1に固定したモデルは、1枚ずつ順に推論します。どちらの場合も、全画像の特徴ベクトルを、先頭の次元が画像数の1つの配列で返します。

具体例はtests/integration/test_sdk.pyのwrite_modelとwrite_feature_modelで生成できます。
入力名・dtype・shape、output_semantics、preprocessing、idx_to_classなどを確認できます。
既存形式の受け付けは限定的です。新しいモデルにはv1契約を明示してください。

## アルゴリズムの追加

既存契約へ正規化できる新しいネットワークは、言語バインディングやアプリの変更を不要にします。
意味が異なる出力は、識別可能なタスク・契約バージョンを定義し、sdk/nativeに検証・前後処理、
合成モデルの横断テストを追加します。ABI変更は別途バージョン管理し既存ABIを破壊しません。
不明な契約は明示的な未対応エラーにします。汎用プラグイン機構の先行公開はしません。
