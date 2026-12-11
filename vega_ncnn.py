"""Frigate 0.15 detector plugin for the Vulkan SSD runtime."""

from pydantic import Field
from typing_extensions import Literal

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import BaseDetectorConfig


DETECTOR_KEY = "vega_ncnn"


class VegaDetectorConfig(BaseDetectorConfig):
    type: Literal[DETECTOR_KEY]
    output_dir: str = Field(default="/opt/vega/model", title="Converted ncnn model directory")
    fp16_storage: bool = Field(default=False, title="Use reduced precision storage on Vulkan")


class VegaDetector(DetectionApi):
    type_key = DETECTOR_KEY

    def __init__(self, detector_config: VegaDetectorConfig):
        from .vega import Vega

        model = detector_config.model
        model_path = model.path if model is not None else None
        self.runtime = Vega(
            model_path or detector_config.model_path or "/cpu_model.tflite",
            detector_config.output_dir,
            fp16_storage=detector_config.fp16_storage,
        )

    def detect_raw(self, tensor_input):
        return self.runtime.detect_raw(tensor_input)
