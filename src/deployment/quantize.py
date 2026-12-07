"""int8 dynamic quantization for the browser.

Only MatMul/Gemm are quantized: ONNX Runtime Web has no ConvInteger kernel, so quantized convolutions fail to load.
Convolutions stay float32; most bytes sit in the fully connected layers anyway.
"""
import os

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def quantize(src, dst):
    prep = src.replace(".onnx", "_prep.onnx")
    quant_pre_process(src, prep, skip_symbolic_shape=True)
    quantize_dynamic(model_input=prep, model_output=dst, weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"], extra_options={"EnableSubgraph": True})
    os.remove(prep)
    print(f"quantized {src} ({os.path.getsize(src) / 1e6:.1f} MB) → {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
