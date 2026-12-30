"""Dynamic INT8 quantization for portable edge deployment (Raspberry Pi / CPU)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image


def quantize_model(
    fp32_path: Path = Path("models/skin_classifier.onnx"),
    int8_path: Path = Path("models/skin_classifier.int8.onnx"),
) -> None:
    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found at {fp32_path}")

    print(f"Quantizing {fp32_path} -> {int8_path} (QUInt8 dynamic)...")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Size: FP32={fp32_mb:.2f} MB -> INT8={int8_mb:.2f} MB ({fp32_mb / max(0.1, int8_mb):.2f}x smaller)")

    # Parity & latency check on sample image
    sample = Path("oily_skin.jpg")
    if sample.exists():
        img = Image.open(sample).convert("RGB").resize((224, 224))
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = np.expand_dims(np.transpose(arr, (2, 0, 1)), axis=0)

        s_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        s_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

        t0 = time.perf_counter()
        out_fp32 = s_fp32.run(None, {s_fp32.get_inputs()[0].name: inp})[0]
        ms_fp32 = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        out_int8 = s_int8.run(None, {s_int8.get_inputs()[0].name: inp})[0]
        ms_int8 = (time.perf_counter() - t1) * 1000

        top_fp32 = int(np.argmax(out_fp32[0]))
        top_int8 = int(np.argmax(out_int8[0]))
        print(f"Parity on {sample.name}: FP32 top_idx={top_fp32} ({ms_fp32:.1f} ms) | INT8 top_idx={top_int8} ({ms_int8:.1f} ms)")


if __name__ == "__main__":
    quantize_model()
