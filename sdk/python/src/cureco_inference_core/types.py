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


class InstanceResult(TypedDict):
    instance_id: int        # the number marking this object's pixels in the instance mask
    class_id: int
    label: str
    confidence: float
    box: list[float]        # xyxy in original image pixels
    area: int               # pixels that belong to this object (overlaps go to the more confident object)


class InstanceSegmentationResult(TypedDict):
    task: Literal["instance_segmentation"]
    width: int
    height: int
    classes: dict[str, str]
    coordinate_space: str
    instances: list[InstanceResult]   # highest confidence first
    mask: NDArray[np.int32]           # (height, width): 0 = no object, k = instances[k - 1]
    confidence: NDArray[np.float32]   # mask probability of the object at each pixel, 0 where none


class FeaturesResult(TypedDict, total=False):
    task: Literal["features"]
    layout: Literal["NC", "NPC"]     # one vector per image, or one per cell of a grid over the image
    shape: list[int]                 # [channels] or [vectors, channels]
    grid: list[int]                  # [rows, cols] of the grid, when the model declares it
    features: NDArray[np.float32]    # (channels,) or (vectors, channels)


class AnomalyResult(TypedDict):
    task: Literal["anomaly"]
    score: float                     # mean of the largest patch distances over the whole image
    threshold: float                 # score at which the image counts as anomalous
    anomalous: bool                  # score >= threshold
    tiles: int                       # model tiles the image was scanned with
    anomaly_map: NDArray[np.float32]  # (height, width) over the scanned (scaled) image, 0..1 (1 = most anomalous)


InferenceResult: TypeAlias = (list[ClassificationResult] | list[DetectionResult] | SegmentationResult |
                              InstanceSegmentationResult | FeaturesResult | AnomalyResult)
