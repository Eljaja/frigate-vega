#!/usr/bin/env python3
"""Convert Frigate's quantized SSD to an ncnn float32 backbone and feature heads.

Usage: python convert.py INPUT.tflite OUTPUT_DIR (requires numpy and tflite).
The single packed output contains flattened CHW heads in manifest order.
Each value is rounded and centered on the source tensor's zero point.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tflite


BUILTIN = tflite.BuiltinOperator
DTYPES = {
    tflite.TensorType.UINT8: np.dtype('u1'),
    tflite.TensorType.INT8: np.dtype('i1'),
    tflite.TensorType.INT32: np.dtype('<i4'),
    tflite.TensorType.FLOAT32: np.dtype('<f4'),
}


def options(op, cls):
    table = op.BuiltinOptions()
    result = cls()
    result.Init(table.Bytes, table.Pos)
    return result


def shape(tensor):
    return tuple(int(tensor.Shape(i)) for i in range(tensor.ShapeLength()))


def inputs(op):
    return [int(i) for i in op.InputsAsNumpy()]


def real_constant(model, tensor):
    """Apply per-tensor or per-axis affine quantization in TFLite storage order."""
    data = model.Buffers(tensor.Buffer()).DataAsNumpy()
    dtype = DTYPES[tensor.Type()]
    values = np.frombuffer(data, dtype=dtype).reshape(shape(tensor)).astype(np.float32)
    if dtype.kind == 'f':
        return values
    quant = tensor.Quantization()
    if quant is None or quant.ScaleLength() == 0:
        raise ValueError(f'Missing quantization for {tensor.Name()!r}')
    axis = quant.QuantizedDimension()
    dims = [1] * values.ndim
    dims[axis] = -1
    scales = quant.ScaleAsNumpy().reshape(dims)
    zeros = quant.ZeroPointAsNumpy().astype(np.float32).reshape(dims)
    values -= zeros
    values *= scales
    return values


def activation_range(tensor, fused=tflite.ActivationFunctionType.NONE):
    # The Frigate file stores ReLU6 as NONE with output range [0, ~6].
    # Quantized linear and residual outputs also saturate at their own limits.
    dtype = DTYPES[tensor.Type()]
    quant = tensor.Quantization()
    if dtype.kind not in 'iu' or quant is None or quant.ScaleLength() != 1:
        raise ValueError(f'Expected a per-tensor quantized activation: {tensor.Name()!r}')
    limits = np.iinfo(dtype)
    zero = quant.ZeroPoint(0)
    scale = quant.Scale(0)
    lower, upper = (limits.min - zero) * scale, (limits.max - zero) * scale
    funcs = tflite.ActivationFunctionType
    if fused == funcs.RELU:
        lower = max(lower, 0.0)
    elif fused == funcs.RELU6:
        lower, upper = max(lower, 0.0), min(upper, 6.0)
    elif fused == funcs.RELU_N1_TO_1:
        lower, upper = max(lower, -1.0), min(upper, 1.0)
    elif fused != funcs.NONE:
        raise ValueError(f'Unsupported fused activation {fused}')
    return float(lower), float(upper)


class Source:
    def __init__(self, path):
        self.model = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
        if self.model.SubgraphsLength() != 1:
            raise ValueError('Expected one SSD subgraph')
        self.graph = self.model.Subgraphs(0)
        self.ops = [self.graph.Operators(i) for i in range(self.graph.OperatorsLength())]
        self.producer = {op.Outputs(i): op for op in self.ops for i in range(op.OutputsLength())}
        if self.graph.InputsLength() != 1:
            raise ValueError('Expected one RGB image input')
        self.image = self.graph.Inputs(0)
        image = self.tensor(self.image)
        self.image_shape = shape(image)
        q = image.Quantization()
        if (len(self.image_shape) != 4 or self.image_shape[0] != 1 or self.image_shape[3] != 3
                or image.Type() != tflite.TensorType.UINT8 or q is None or q.ScaleLength() != 1
                or q.Scale(0) != 1 / 128 or q.ZeroPoint(0) != 128):
            raise ValueError('Expected an NHWC uint8 image dequantized as (image - 128) / 128')

    def tensor(self, tensor_id):
        return self.graph.Tensors(tensor_id)

    def code(self, op):
        return self.model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()

    def expect(self, tensor_id, code):
        op = self.producer.get(tensor_id)
        if op is None or self.code(op) != code:
            raise ValueError(f'Expected operator {code} producing tensor {tensor_id}')
        return op

    def heads(self, combined, row_size):
        # The box side has a final squeeze encoded as RESHAPE after CONCATENATION.
        while self.code(self.producer[combined]) == BUILTIN.RESHAPE:
            combined = self.producer[combined].Inputs(0)
        concat = self.expect(combined, BUILTIN.CONCATENATION)
        opts = options(concat, tflite.ConcatenationOptions)
        if opts.Axis() != 1:
            raise ValueError('Expected SSD heads to concatenate on the anchor axis')
        limits = activation_range(self.tensor(combined), opts.FusedActivationFunction())
        heads = []
        rows = []
        for tensor_id in inputs(concat):
            before = self.expect(tensor_id, BUILTIN.RESHAPE).Inputs(0)
            before_shape, after_shape = shape(self.tensor(before)), shape(self.tensor(tensor_id))
            if (len(before_shape) != 4 or before_shape[0] != 1 or before_shape[3] % row_size
                    or len(after_shape) < 3 or after_shape[0] != 1
                    or np.prod(after_shape[2:]) != row_size
                    or np.prod(before_shape) != np.prod(after_shape)):
                raise ValueError(f'Incompatible SSD head reshape {before_shape} -> {after_shape}')
            heads.append(before)
            rows.append(after_shape[1])
        return heads, rows, limits

    def outputs(self):
        post_ops = [op for op in self.ops if self.model.OperatorCodes(op.OpcodeIndex()).CustomCode()
                    == b'TFLite_Detection_PostProcess']
        if len(post_ops) != 1:
            raise ValueError('Expected exactly one TFLite_Detection_PostProcess')
        box_input, score_input, anchors = inputs(post_ops[0])
        logits = self.expect(score_input, BUILTIN.LOGISTIC).Inputs(0)
        score_shape = shape(self.tensor(logits))
        if len(score_shape) != 3 or score_shape[0] != 1:
            raise ValueError(f'Expected [1, anchors, classes] logits, found {score_shape}')
        _, num_anchors, num_classes = score_shape
        boxes, box_rows, box_limits = self.heads(box_input, 4)
        scores, score_rows, score_limits = self.heads(logits, num_classes)
        if (box_rows != score_rows or sum(box_rows) != num_anchors
                or shape(self.tensor(anchors)) != (num_anchors, 4)
                or shape(self.tensor(box_input)) != (1, num_anchors, 4)):
            raise ValueError('SSD feature heads and anchors do not align')

        def layout(head):
            tensor = self.tensor(head)
            if tensor.Type() != tflite.TensorType.UINT8:
                raise ValueError('Packed SSD heads must use uint8 quantization')
            _, h, w, channels = shape(tensor)
            q = tensor.Quantization()
            return {'cells': h * w, 'channels': channels, 'scale': q.Scale(0), 'zero': q.ZeroPoint(0)}

        manifest = {
            'input': 'image',
            'fused_rounding': True,
            'output': 'packed',
            'boxes': [layout(i) for i in boxes],
            'scores': [layout(i) for i in scores],
            'num_classes': num_classes,
            'postprocess_inputs': [box_input, score_input, anchors],
        }
        head_limits = dict.fromkeys(boxes, box_limits)
        head_limits.update(dict.fromkeys(scores, score_limits))
        return manifest, head_limits

    def backbone(self, heads):
        pending = list(heads)
        required = set()
        while pending:
            tensor_id = pending.pop()
            if tensor_id == self.image or tensor_id in required:
                continue
            op = self.producer[tensor_id]
            code = self.code(op)
            if code in (BUILTIN.CONV_2D, BUILTIN.DEPTHWISE_CONV_2D):
                pending.append(op.Inputs(0))
            elif code == BUILTIN.ADD:
                pending.extend(inputs(op))
            else:
                raise ValueError(f'Unsupported backbone operator {code} producing tensor {tensor_id}')
            required.add(tensor_id)
        return [op for op in self.ops if op.Outputs(0) in required]


class NcnnGraph:
    def __init__(self, weights):
        self.weights = weights
        self.layers = []
        self.blobs = 0

    def layer(self, kind, name, bottoms, tops, params=()):
        tokens = [kind, name, str(len(bottoms)), str(len(tops)), *bottoms, *tops, *params]
        self.layers.append(' '.join(tokens))
        self.blobs += len(tops)

    def convolution(self, source, op, bottom, output, limits, input_scale, output_scale):
        depthwise = source.code(op) == BUILTIN.DEPTHWISE_CONV_2D
        opts = options(op, tflite.DepthwiseConv2DOptions if depthwise else tflite.Conv2DOptions)
        kernel = real_constant(source.model, source.tensor(op.Inputs(1)))
        # TFLite OHWI -> OIHW. Depthwise [1,H,W,C*multiplier] -> [C*multiplier,1,H,W].
        weights = kernel.transpose(3, 0, 1, 2) if depthwise else kernel.transpose(0, 3, 1, 2)
        weights = weights * (input_scale / output_scale)
        channels, _, kh, kw = weights.shape
        if opts.Padding() == tflite.Padding.SAME:
            pad = -233  # ncnn SAME_UPPER assigns odd excess padding to bottom/right.
        elif opts.Padding() == tflite.Padding.VALID:
            pad = 0
        else:
            raise ValueError(f'Unexpected padding mode {opts.Padding()}')
        has_bias = op.InputsLength() > 2 and op.Inputs(2) >= 0
        # Activation 103 in vega.patch clamps and rounds in the same shader.
        params = [f'0={channels}', f'1={kw}', f'11={kh}', f'2={opts.DilationWFactor()}',
                  f'12={opts.DilationHFactor()}', f'3={opts.StrideW()}', f'13={opts.StrideH()}',
                  f'4={pad}', f'5={int(has_bias)}', f'6={weights.size}',
                  '9=103', f'-23310=2,{limits[0]},{limits[1]}']
        if depthwise:
            groups = shape(source.tensor(op.Inputs(0)))[3]
            if channels != groups * opts.DepthMultiplier():
                raise ValueError(f'Inconsistent depthwise convolution shape at {output}')
            params.append(f'7={groups}')
        self.layer('ConvolutionDepthWise' if depthwise else 'Convolution',
                   f'conv_{output}', [bottom], [output], params)
        self.weights.write(b'\x00' * 4)  # ncnn float32 weight tag. Bias follows without a tag.
        self.weights.write(weights.astype('<f4', copy=False).tobytes())
        if has_bias:
            bias = real_constant(source.model, source.tensor(op.Inputs(2)))
            if bias.shape != (channels,):
                raise ValueError(f'Inconsistent bias shape at {output}')
            self.weights.write((bias / output_scale).astype('<f4', copy=False).tobytes())

    def param_text(self):
        return '\n'.join(['7767517', f'{len(self.layers)} {self.blobs}', *self.layers, ''])


def export(source, manifest, head_limits, directory):
    ops = source.backbone(head_limits)
    uses = Counter()
    for op in ops:
        uses.update(inputs(op) if source.code(op) == BUILTIN.ADD else [op.Inputs(0)])

    with (directory / 'model.bin').open('wb') as weights:
        graph = NcnnGraph(weights)
        branches = {}
        # Blobs carry quantized values minus their zero point. Each shader
        # scales its result into the output tensor's units before rounding.
        scales = {source.image: 1.0}  # The public input is already normalized.

        def publish(tensor_id, name):
            # ncnn light mode can release an input or reuse it in place. Every
            # consumer therefore needs its own top from an explicit Split.
            if uses[tensor_id] > 1:
                tops = [f'{name}_s{i}' for i in range(uses[tensor_id])]
                graph.layer('Split', f'split_{name}', [name], tops)
                branches[tensor_id] = iter(tops)
            else:
                branches[tensor_id] = iter([name])

        _, height, width, channels = source.image_shape
        graph.layer('Input', 'input_image', [], ['image'], [f'0={width}', f'1={height}', f'2={channels}'])
        publish(source.image, 'image')
        for op in ops:
            tensor_id = op.Outputs(0)
            name = f't{tensor_id}'
            code = source.code(op)
            cls = {BUILTIN.ADD: tflite.AddOptions, BUILTIN.CONV_2D: tflite.Conv2DOptions,
                   BUILTIN.DEPTHWISE_CONV_2D: tflite.DepthwiseConv2DOptions}[code]
            fused = options(op, cls).FusedActivationFunction()
            lower, upper = activation_range(source.tensor(tensor_id), fused)
            if tensor_id in head_limits:
                concat_lower, concat_upper = head_limits[tensor_id]
                lower, upper = max(lower, concat_lower), min(upper, concat_upper)
            scale = float(source.tensor(tensor_id).Quantization().Scale(0))
            scales[tensor_id] = scale
            limits = (lower / scale, upper / scale)
            if code == BUILTIN.ADD:
                if any(shape(source.tensor(i)) != shape(source.tensor(tensor_id)) for i in inputs(op)):
                    raise ValueError(f'Broadcast ADD is unsupported at {name}')
                bottoms = [next(branches[i]) for i in inputs(op)]
                coeff = ','.join(str(scales[i] / scale) for i in inputs(op))
                # Our Eltwise op 101 takes two scale factors and two clip limits.
                graph.layer('Eltwise', f'add_{name}', bottoms, [name],
                            ['0=101', f'-23301=4,{coeff},{limits[0]},{limits[1]}'])
            else:
                input_id = op.Inputs(0)
                graph.convolution(source, op, next(branches[input_id]), name, limits, scales[input_id], scale)
            publish(tensor_id, name)
        # Keep the heads on Vulkan until all branches are ready. Power would
        # force a CPU readback for every head on the target ncnn build.
        flat = []
        for tensor_id in head_limits:  # Box heads followed by score heads.
            name = f'flat_{tensor_id}'
            graph.layer('Flatten', name, [f't{tensor_id}'], [name])
            flat.append(name)
        graph.layer('Concat', 'gather', flat, [manifest['output']], ['0=0'])
    (directory / 'model.param').write_text(graph.param_text(), encoding='ascii')
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    source = Source(args.input)
    manifest, head_limits = source.outputs()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as stage:
        stage = Path(stage)
        export(source, manifest, head_limits, stage)
        for filename in ('model.bin', 'model.param', 'manifest.json'):
            (stage / filename).replace(args.output_dir / filename)


if __name__ == '__main__':
    main()
