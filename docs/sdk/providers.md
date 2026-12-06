# 実行プロバイダ（GPU / NPU）

既定ではGPU・NPUを自動選択します。オプションproviders（C ABIではci_createのoptions_json）
を省略するか"auto"を指定すると、次の順で利用可能なものを1つ選び、未対応の演算だけCPUで実行します。

1. QNNExecutionProvider（Qualcomm NPU）
2. VitisAIExecutionProvider（AMD NPU）
3. OpenVINOExecutionProvider（Intel）
4. CUDAExecutionProvider（NVIDIA GPU）
5. DmlExecutionProvider（DirectX 12対応GPU）
6. CoreMLExecutionProvider（Apple）
7. MIGraphXExecutionProvider（AMD GPU）

どのプロバイダが使えるかは同梱のONNX Runtimeで決まります（ci_available_providers）。
選んだアクセラレータでモデルを読み込めない場合（ドライバ・CUDAライブラリ不足など）は
次の候補を試し、最後はCPUだけで動きます。理由はmodel_infoのprovider_failuresに残ります。
実際に使われたプロバイダはmodel_infoのprovidersです。
TensorRTはエンジン生成に時間がかかるため自動選択しません。必要なら明示してください。

## 明示指定

providersにリストを渡すと、その順でセッションを作ります。読み込めない場合はエラーになり、
別のプロバイダへは切り替えません。

```json
{"providers": ["DmlExecutionProvider", "CPUExecutionProvider"], "device_id": 0}
```

| キー | 意味 |
| --- | --- |
| providers | "auto"（既定）またはプロバイダ名のリスト |
| allow_cpu_fallback | falseで未対応演算のCPU実行を禁止（既定true） |
| device_id | CUDA・TensorRT・DirectMLのデバイス番号（既定0） |
| provider_options | {"プロバイダ名": {"キー": "値"}}。OpenVINO・QNN・VitisAI・CoreML・XNNPACK・WebGPUへ渡します |
| fp16, trt_max_workspace_size, engine_cache_path | TensorRTの設定 |

QNNのbackend_pathは省略時QnnHtp.dll（LinuxはlibQnnHtp.so）です。

## 結果の差

GPU・NPUでは演算順序や精度の違いで、CPUと信頼度がわずかに異なることがあります。
判定のしきい値付近で結果が変わらないか、利用するモデルと装置で確認してください。
CPUに固定する場合は["CPUExecutionProvider"]を指定します。

## 配布物ごとの同梱ランタイム

| 配布物 | ONNX Runtime | 自動選択の対象 |
| --- | --- | --- |
| Windows x64 | DirectML版 | DirectML、CPU |
| Linux x64 cureco-inference-core | CPU版 | CPU |
| Linux x64 cureco-inference-core-gpu | CUDA版 | CUDA（CUDA 13・cuDNN 9が必要）、CPU |

Linux CUDA版はcudaエクストラでNVIDIAのpipパッケージからCUDA・cuDNNを導入できます。
システムやコンテナに導入済みの場合は不要です。pipパッケージのライブラリはSDKが自動で読み込みます。
NPU用のONNX Runtime（QNN・OpenVINO・Vitis AI）は同梱していません。
それらのONNX RuntimeでネイティブSDKをビルドすると同じ自動選択が働きます。
