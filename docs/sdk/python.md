# Python

Python 3.10以降・Windows x64 / Linux x64（glibc 2.28以降）。PyPIからインストールできます。
ネイティブランタイムはパッケージに含まれます。

```sh
python -m pip install --upgrade cureco-inference-core
python examples/python/minimal/infer.py model.onnx image.png
```

```python
from PIL import Image
from cureco_inference_core import CurecoInference

with CurecoInference() as engine:
    engine.load_model("model.onnx")
    with Image.open("image.png") as image:
        result = engine.inference(image.convert("RGB"))
    print(result)
```

分類は全クラスのclass_id・ラベル・信頼度を信頼度の高い順に並べたリスト（先頭が1位）、検出は検出結果リスト、
セグメンテーションはmask（numpy.int32）などを含む辞書です。
maskは入力画像解像度です。保存時にクラスIDを8bitへ無条件に縮めないでください。
インスタンスセグメンテーションの結果は、物体のリストinstances、物体番号のmask（numpy.int32、0は物体なし、それ以外はその画素の物体のinstance_id）、画素ごとのマスク確率confidence（numpy.float32、物体なしの画素は0）を含む辞書です。instance_idは、信頼度の高い順に1、2、…と付く番号です。
instancesの各要素には、instance_id・class_id・label・confidence・box（元画像座標xyxy）・area（画素数）が入ります。

```python
result = engine.inference(image, mask_threshold=0.5)
for item in result["instances"]:
    print(item["label"], item["area"])
if result["instances"]:
    outline = result["mask"] == result["instances"][0]["instance_id"]  # 信頼度が最も高い物体の画素
```

mask_thresholdは、物体の画素とみなすマスク確率です。0より大きく1未満の値を指定します（既定0.5）。

## 小さな対象を拾うタイル推論

大きな画像を1回でモデル入力サイズへ縮めると、小さな対象が数ピクセルに潰れて見えなくなります。
tilingを指定すると、画像を重なりのある窓に切って窓ごとに推論し、元画像座標へ戻して結合します。
物体検出とセグメンテーションで使えます。

```python
found = engine.inference(image, tiling={"tile_width": 640, "tile_height": 640, "overlap": 0.2})
segments = engine.inference(image, tiling=True)  # 窓 = モデル入力サイズ
```

| キー | 既定 | 内容 |
| --- | --- | --- |
| tile_width / tile_height | 契約のextensions.tiling、無ければモデル入力サイズ | 窓の大きさ（元画像ピクセル） |
| overlap | 0.2 | 隣の窓と重ねる割合（0〜0.9） |
| include_full_image | 検出はTrue、セグメンテーションはFalse | 画像全体での推論も加える（大きな対象の取りこぼし防止） |

検出は窓の境目で重複した枠を、クラスごとに信頼度の高い順で1つにまとめます。
merge={"metric": "ios", "threshold": 0.5}で基準を変えられます。
iosは小さい方の枠に対する重なり、iouは和集合に対する重なりです。
max_detectionsを指定すると信頼度の高い順に件数を絞ります。
セグメンテーションは窓が重なる画素でクラス確率を平均します。窓の数だけ推論するので処理時間は増えます。
結果にはtilesに実行した窓の数が入ります。

セグメンテーションの結果にはconfidence（numpy.float32、maskと同じ形）が入り、各画素のmaskクラスの確率です。

判定根拠マップを持つ分類モデルでは、先頭の結果にactivation_map（numpy.float32、形は(h, w)、0〜1で1が最も強い）が入ります。既定は最上位クラスのマップで、activation_map_class=クラスIDを指定するとそのクラスのマップになります。
格子は入力画像全体を覆うので、画像サイズへ拡大して重ねます。持たないモデルではキーがありません。

```python
heat = result[0].get("activation_map")
if heat is not None:
    overlay = Image.fromarray((heat * 255).astype("uint8")).resize(image.size, Image.BILINEAR)
```

## まとめて推論

inference_batchに同じ大きさの画像を(N, H, W, 3)のuint8配列、または画像のリストで渡すと、まとめて推論します。戻り値は、1枚ずつinferenceを呼んだときの結果を画像の順に並べたリストです。どのタスクでも使えます。しきい値やタイル推論などはinferenceと同じ引数で指定でき、その指定が全画像に適用されます。グレースケール画像は(N, H, W)の配列で渡し、color="GRAY"を指定します。補助入力を使う分類モデルでは、paramsに画像ごとの値を画像の順にリストで渡します。

```python
results = engine.inference_batch(images, confidence_threshold=0.5)   # 画像ごとの結果のリスト
```

## 特徴量の抽出

特徴量の抽出モデル（features）では、全画像の特徴ベクトルを1つのnumpy配列で受け取れるextract_featuresを使えます。extract_featuresに同じ大きさの画像を(N, H, W, 3)のuint8配列で渡します。グレースケール画像は(N, H, W)の配列で渡し、color="GRAY"を指定します。同じ大きさの画像のリストでも渡せます。バッチ軸が可変のモデルは全画像を1回のモデル実行でまとめて推論し、1に固定したモデルは1枚ずつ順に推論します。
戻り値はfloat32のnumpy配列で、形はモデルのlayoutに従います。NCなら(画像数, チャネル数)、NPCなら(画像数, 区画数, チャネル数)です。

```python
crops = np.stack(windows)  # windows: 同じ大きさに切り出した画像のリスト → (N, H, W, 3) uint8
features = engine.extract_features(crops, color="BGR")      # NPC なら (N, P, C) float32
```

異常検知モデル（anomaly）では、inference(image)がAnomalyResult型の辞書を返します。辞書にはscore（異常スコア）・threshold（判定に使ったしきい値）・anomalous（異常と判定したかどうか）・tiles（モデルに渡したタイルの数）・anomaly_map（異常マップのnumpy配列。dtypeはfloat32、形は(高さ, 幅)、値は0〜1。契約のimage_scaleで縮小した後の画像と同じ大きさ）が入ります。値が大きいほど異常の度合いが高いことを表します。0〜1への変換方法は[モデル契約と拡張](model-contract.md)の「異常検知（anomaly）」を参照してください。inference(image, anomaly_threshold=0.5)のように0より大きい値を指定すると、契約のthresholdの代わりにその値を、判定と異常マップの0〜1への変換に使います。

```python
result = engine.inference(image, color="BGR")   # OpenCVで読んだBGR画像
print(result["anomalous"], result["score"], result["threshold"])
heat = result["anomaly_map"]   # 縮小後の画像の大きさ。重ねるときは元画像の大きさに拡大する
```

inference(image)で画像1枚を推論すると、featuresを含む辞書（FeaturesResult）が返ります。featuresの形はNCなら(チャネル数,)、NPCなら(区画数, チャネル数)です。辞書にはlayoutも入ります。モデルがgridを宣言している場合はgridも入ります。

補助入力にはinference(image, params=[...])を使用します。名前が定義されたモデルは辞書でも指定できます。
NumPy画像はuint8、BGR入力はcolor="BGR"を指定します。
コンテキストマネージャーまたはclose()で解放します。同一エンジンの処理は直列化されます。
CURECO_NATIVE_LIBRARYまたはlibrary_pathはカスタムビルド用の明示的な上書きであり、通常不要です。
ライブラリ不足時に別の推論実装へフォールバックすることはありません。

load_modelは既定でGPU/NPUを自動選択します（providers="auto"）。
実際に使われた実行プロバイダはget_current_providers()で確認できます。
特定のプロバイダに固定する場合はリストを渡します。

```python
engine.load_model("model.onnx")                                # 自動選択
engine.load_model("model.onnx", ["CPUExecutionProvider"])      # CPUに固定
engine.load_model("model.onnx", ["CUDAExecutionProvider", "CPUExecutionProvider"], device_id=1)
```

Linux x64のCUDA版はcureco-inference-core-gpuです。[GitHub Releases](https://github.com/cureco/cureco-inference-core/releases)からwheelをダウンロードします。`cureco-inference-core`と同じ環境に入れると競合するため、別の仮想環境（venvなど）に入れます。CUDA 13に対応したNVIDIAドライバーが必要です。次のどちらか一方を実行します。

```sh
python -m pip install "./cureco_inference_core_gpu-0.4.1-py3-none-manylinux_2_28_x86_64.whl[cuda]"   # CUDA 13・cuDNN 9もpipで導入
python -m pip install ./cureco_inference_core_gpu-0.4.1-py3-none-manylinux_2_28_x86_64.whl           # CUDA 13・cuDNN 9が導入済みの環境
```

詳細は[実行プロバイダ](providers.md)を参照してください。
