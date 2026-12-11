"""Run the converted Frigate SSD backbone on Vulkan and its original TFLite NMS."""

import json
from pathlib import Path
import struct

import cv2
import numpy as np


def _postprocess_model(model_path, expected_inputs):
    """Keep the custom op, its options, tensor IDs, quantizers and constant anchors."""
    import tflite

    data = bytearray(Path(model_path).read_bytes())
    model = tflite.Model.GetRootAsModel(data, 0)
    if model.SubgraphsLength() != 1:
        raise ValueError("Expected a single-subgraph SSD model")
    graph = model.Subgraphs(0)
    if graph.InputsLength() != 1 or graph.OperatorsLength() == 0:
        raise ValueError("Expected an SSD model with one image input")
    image = graph.Tensors(graph.Inputs(0))
    shape = tuple(int(v) for v in image.ShapeAsNumpy())
    quant = image.Quantization()
    if (image.Type() != tflite.TensorType.UINT8 or len(shape) != 4
            or shape[0] != 1 or shape[3] != 3 or quant is None
            or quant.ScaleLength() != 1 or quant.ZeroPointLength() != 1):
        raise ValueError("Expected a per-tensor quantized NHWC uint8 RGB input")
    image_scale, image_zero = quant.Scale(0), quant.ZeroPoint(0)

    op = graph.Operators(graph.OperatorsLength() - 1)
    if model.OperatorCodes(op.OpcodeIndex()).CustomCode() != b"TFLite_Detection_PostProcess":
        raise ValueError("Expected TFLite_Detection_PostProcess as the final operator")
    inputs = op.InputsAsNumpy().tolist()
    if len(inputs) != 3 or inputs != expected_inputs:
        raise ValueError("Postprocess tensor IDs differ from the converted model")
    if op.OutputsLength() != 4 or op.OutputsAsNumpy().tolist() != graph.OutputsAsNumpy().tolist():
        raise ValueError("Expected SSD boxes, classes, scores and count as graph outputs")

    # SubGraph.operators (schema field 3) is a vector of relative offsets. Make
    # its first entry refer to the original final operator, then shorten it.
    table = graph._tab
    operators = table.Vector(table.Offset(10))
    struct.pack_into("<I", data, operators, op._tab.Pos - operators)
    struct.pack_into("<I", data, operators - 4, 1)

    # SubGraph.inputs (field 1) needs two entries in place of its original one.
    # Append a new aligned vector, leaving the operator's own three inputs intact.
    input_field = table.Pos + table.Offset(6)
    data.extend(b"\0" * (-len(data) % 4))
    vector = len(data)
    data.extend(struct.pack("<Iii", 2, inputs[0], inputs[1]))
    struct.pack_into("<I", data, input_field, vector - input_field)
    return bytes(data), shape, np.float32(image_scale), image_zero


def _network(output_dir, fp16_storage):
    from vega_runtime import ncnn

    if not hasattr(ncnn, "get_gpu_count") or ncnn.get_gpu_count() == 0:
        raise RuntimeError("vega_ncnn requires a Vulkan-enabled ncnn build and a GPU")
    device = ncnn.get_default_gpu_index()
    # ncnn classifies discrete, integrated and virtual GPUs as types 0, 1, 2.
    if device < 0 or ncnn.get_gpu_info(device).type() not in (0, 1, 2):
        raise RuntimeError("vega_ncnn requires a hardware Vulkan device")
    net = ncnn.Net()
    net.set_vulkan_device(device)
    opt = net.opt
    opt.use_vulkan_compute = True
    opt.use_fp16_packed = fp16_storage
    opt.use_fp16_storage = fp16_storage
    opt.use_fp16_arithmetic = False
    opt.use_bf16_storage = False
    for filename, load in (("model.param", net.load_param), ("model.bin", net.load_model)):
        path = output_dir / filename
        if load(str(path)) != 0:
            raise RuntimeError(f"ncnn could not load {path}")
    if not net.opt.use_vulkan_compute:
        raise RuntimeError("ncnn disabled Vulkan while loading the detector")
    if any(not layer.support_vulkan for layer in net.layers()):
        raise RuntimeError('Fused SSD requires Vulkan for every layer')
    return net


def _lookup(head, detail, sigmoid):
    # Each head has its own uint8 range. Requantize all 256 possibilities
    # once so we can apply a byte lookup directly to the rounded GPU output.
    scale, zero = detail['quantization']
    values = (np.arange(256, dtype=np.float32) - head['zero']) * np.float32(head['scale'])
    if sigmoid:
        with np.errstate(over="ignore"):
            values = 1.0 / (1.0 + np.exp(-values))
    # TFLite rounds the scaled real value to nearest, ties away from zero,
    # then adds the integer zero point and saturates to the storage type.
    fraction, units = np.modf(values / scale)
    units += fraction >= 0.5
    units -= fraction <= -0.5
    units += zero
    return np.clip(units, 0, 255).astype(np.uint8)


class Vega:
    def __init__(self, model_path, output_dir, fp16_storage=False):
        from tflite_runtime.interpreter import Interpreter

        output_dir = Path(output_dir)
        manifest = json.loads((output_dir / "manifest.json").read_text())
        if not manifest.get('fused_rounding'):
            raise ValueError('Reconvert the model with the fused Vulkan converter')
        self.input_name = manifest["input"]
        self.output_name = manifest['output']
        model, shape, self.scale, self.zero = _postprocess_model(
            model_path, manifest["postprocess_inputs"]
        )
        self.input_shape = shape
        _, height, width, channels = shape
        self.image = np.empty((channels, height, width), dtype=np.float32)
        self.post = Interpreter(model_content=model, num_threads=1)
        self.post.allocate_tensors()
        self.box_input, self.score_input = self.post.get_input_details()
        box_shape = tuple(self.box_input["shape"])
        score_shape = tuple(self.score_input["shape"])
        if (len(box_shape) != 3 or box_shape[0] != 1 or box_shape[2] != 4
                or score_shape != (1, box_shape[1], manifest["num_classes"])):
            raise ValueError(f"Unexpected postprocess input shapes {box_shape}, {score_shape}")
        for detail in (self.box_input, self.score_input):
            if detail["quantization"][0] <= 0 or detail["dtype"] != np.uint8:
                raise ValueError(f"Expected per-tensor uint8 quantization on {detail['name']}")
        self.outputs = [d["index"] for d in self.post.get_output_details()]
        self.net = _network(output_dir, fp16_storage)
        self.boxes = self._layout(manifest['boxes'], self.box_input, False)
        self.scores = self._layout(manifest['scores'], self.score_input, True)
        self.output_size = int(np.prod(box_shape) + np.prod(score_shape))

    @staticmethod
    def _layout(heads, detail, sigmoid):
        layout = []
        _, count, width = detail['shape']
        total = 0
        for head in heads:
            cells, channels = head['cells'], head['channels']
            if channels % width:
                raise ValueError(f"Invalid channel count for {detail['name']}")
            total += cells * channels
            scratch = np.empty((channels, cells), dtype=np.uint8)
            layout.append((scratch, head['zero'], _lookup(head, detail, sigmoid)))
        if total != count * width:
            raise ValueError(f"Unexpected element count for {detail['name']}")
        return layout

    def _fill_input(self, layout, detail, raw, offset):
        # Release the TFLite view before invoke(). Flattened CHW heads must
        # be interleaved as HWC to match the original anchor ordering.
        dest = self.post.tensor(detail['index'])().reshape(-1)
        start = 0
        for scratch, zero, table in layout:
            end = offset + scratch.size
            np.add(raw[offset:end], zero, out=scratch.reshape(-1), casting='unsafe')
            cv2.LUT(scratch, table, dst=scratch)
            target = dest[start:start + scratch.size].reshape(scratch.shape[::-1])
            cv2.transpose(scratch, dst=target)
            start += scratch.size
            offset = end
        return offset

    def detect_raw(self, tensor_input):
        from vega_runtime import ncnn

        if tensor_input.shape != self.input_shape or tensor_input.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB input of shape {self.input_shape}")
        np.copyto(self.image, tensor_input[0].transpose(2, 0, 1))
        self.image -= self.zero
        self.image *= self.scale
        with self.net.create_extractor() as extractor:
            if extractor.input(self.input_name, ncnn.Mat(self.image)) != 0:
                raise RuntimeError("ncnn could not bind the image input")
            status, packed = extractor.extract(self.output_name)
            if status != 0:
                raise RuntimeError(f"Could not extract SSD output (status {status})")
            raw = np.asarray(packed)
            if raw.shape != (self.output_size,):
                raise ValueError(f"Unexpected packed SSD shape {raw.shape}")
            offset = self._fill_input(self.boxes, self.box_input, raw, 0)
            self._fill_input(self.scores, self.score_input, raw, offset)
        self.post.invoke()
        boxes, classes, scores, count = (self.post.tensor(i)()[0] for i in self.outputs)
        detections = np.zeros((20, 6), dtype=np.float32)
        for i in range(min(int(count), len(detections))):
            if scores[i] < 0.4:
                break
            detections[i, 0] = classes[i]
            detections[i, 1] = scores[i]
            detections[i, 2:] = boxes[i]
        return detections
