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

判定根拠マップを持つ分類モデルでは、先頭の結果にactivation_map（numpy.float32、形は(h, w)、0〜1で1が最も強い）が入ります。
格子は入力画像全体を覆うので、画像サイズへ拡大して重ねます。持たないモデルではキーがありません。

```python
heat = result[0].get("activation_map")
if heat is not None:
    overlay = Image.fromarray((heat * 255).astype("uint8")).resize(image.size, Image.BILINEAR)
```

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

Linux x64のCUDA版はcureco-inference-core-gpuです。両方を同じ環境に入れないでください。

```sh
python -m pip install "cureco-inference-core-gpu[cuda]"   # CUDA/cuDNNもpipで導入
python -m pip install cureco-inference-core-gpu           # CUDA/cuDNNが導入済みの環境
```

詳細は[実行プロバイダ](providers.md)を参照してください。
