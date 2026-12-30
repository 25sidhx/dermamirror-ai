"""Semantic 19-class face parsing using SegFormer-B0 ONNX.

Separates pure facial skin from hair, beard/occlusions, eyeglasses, eyebrows,
eyes, lips, hat, clothing, and background so biomarker analysis is not
contaminated by non-skin pixels.

Class indices (CelebAMask-HQ / yakhyo/face-parsing):
  0: background   1: skin        2: l_brow     3: r_brow     4: l_eye
  5: r_eye        6: eye_g       7: l_ear      8: r_ear      9: ear_r
 10: nose        11: mouth      12: u_lip     13: l_lip     14: neck
 15: neck_l      16: cloth      17: hair      18: hat
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Pure facial skin classes (skin + nose bridge/tip; excludes eyes, brows, lips, glasses, hair, bg)
SKIN_CLASSES = (1, 10)
GLASSES_CLASS = 6
HAIR_CLASS = 17


def _try_preload_cuda_dlls() -> None:
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass


def _select_providers() -> Tuple[list[str], str]:
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDA"
    return ["CPUExecutionProvider"], "CPU"


class SkinParserEngine:
    """Runs SegFormer-B0 ONNX face parsing to produce clean binary skin masks."""

    def __init__(
        self,
        model_path: Path = Path("models/segformer_b0_face_parsing.onnx"),
        input_size: int = 512,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Face parsing ONNX model not found at {model_path}."
            )
        _try_preload_cuda_dlls()
        providers, label = _select_providers()
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=providers,
        )
        active = self.session.get_providers()
        self.provider = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self._lock = threading.Lock()
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        with self._lock:
            self.session.run(None, {self.input_name: dummy})

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def parse(self, pil_img: Image.Image) -> Dict[str, object]:
        """Return resized binary skin mask and semantic occlusion statistics."""
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        h_orig, w_orig = rgb.shape[:2]

        inp = self._preprocess(rgb)
        with self._lock:
            logits = self.session.run(None, {self.input_name: inp})[0]  # (1, 19, 512, 512)

        class_map_512 = np.argmax(logits[0], axis=0).astype(np.uint8)
        class_map = cv2.resize(
            class_map_512, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST
        )

        skin_mask = np.isin(class_map, SKIN_CLASSES).astype(np.uint8) * 255
        # Remove isolated 1-2px noise and slightly erode border away from hair/background
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        skin_mask = cv2.erode(skin_mask, kernel, iterations=1)

        glasses_detected = bool(np.mean(class_map == GLASSES_CLASS) > 0.005)
        hair_coverage = float(np.mean(class_map == HAIR_CLASS))
        skin_coverage = float(np.mean(skin_mask > 0))

        return {
            "skin_mask": skin_mask,
            "class_map": class_map,
            "skin_coverage": round(skin_coverage, 4),
            "hair_coverage": round(hair_coverage, 4),
            "glasses_detected": glasses_detected,
        }


def intersect_mask(
    base_mask: Optional[np.ndarray],
    semantic_skin_mask: Optional[np.ndarray],
    min_pixels: int = 40,
) -> Optional[np.ndarray]:
    """Intersect a polygon mask with the semantic skin mask, falling back safely."""
    if semantic_skin_mask is None:
        return base_mask
    if base_mask is None:
        return semantic_skin_mask if np.count_nonzero(semantic_skin_mask) >= min_pixels else None
    if base_mask.shape[:2] != semantic_skin_mask.shape[:2]:
        return base_mask
    combined = cv2.bitwise_and(base_mask, semantic_skin_mask)
    if np.count_nonzero(combined) >= min_pixels:
        return combined
    return base_mask
