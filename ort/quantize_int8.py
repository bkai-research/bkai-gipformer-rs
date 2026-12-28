"""int8 quantisation (dynamic, MatMul/Gemm only):  uv run --with onnx --with onnxruntime ort/quantize_int8.py model model-int8"""
import shutil, sys
from pathlib import Path
from onnxruntime.quantization import QuantType, quantize_dynamic

src, dst = map(Path, sys.argv[1:3])
dst.mkdir(exist_ok=True)
for n in ("encoder", "joiner"):
    quantize_dynamic(src / f"{n}.onnx", dst / f"{n}.onnx", op_types_to_quantize=["MatMul", "Gemm"], weight_type=QuantType.QInt8)
for p in [src / "decoder.onnx", src / "tokens.txt", *src.glob("libonnxruntime*")]:
    shutil.copy(p, dst)
