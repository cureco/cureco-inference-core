"""Public input signatures and task result types for the native SDK bindings."""
from typing import Any, Literal, TypeAlias, TypedDict
import numpy as np
from numpy.typing import NDArray

IMG_TENSOR_NAME = "img_tensor"
PARAM_TENSOR_NAME = "param_tensor"
OUTPUT_TENSOR_NAME = "output"


class ModelInputInfo(TypedDict):
    name: str
    shape: list[Any]
    type: str


class ModelOutputInfo(TypedDict):
    name: str
    shape: list[Any]
    type: str


class _ClassificationFields(TypedDict):
    class_id: int
    label: str
    confidence: float


class ClassificationResult(_ClassificationFields, total=False):
    # Top result only, when the model declares the class_activation_map extension:
    # float32 (height, width) grid over the whole input image, 0..1 (1 = strongest).
    activation_map: NDArray[np.float32]


class DetectionResult(TypedDict):
    class_id: int
    label: str
    confidence: float
    box: list[float]


class SegmentationResult(TypedDict):
    task: Literal["segmentation"]
    width: int
    height: int
    classes: dict[str, str]
    mask_policy: dict[str, Any] | None
    mask: NDArray[np.int32]
    confidence: NDArray[np.float32]


class PatchFeaturesResult(TypedDict, total=False):
    task: Literal["patch_features"]
    shape: list[int]                 # [patches, channels]
    grid: list[int]                  # [rows, cols] of the patch grid, when the model declares it
    features: NDArray[np.float32]    # (patches, channels)


InferenceResult: TypeAlias = (list[ClassificationResult] | list[DetectionResult] | SegmentationResult |
                              PatchFeaturesResult)
