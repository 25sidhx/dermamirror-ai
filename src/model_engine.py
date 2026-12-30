"""Portable ONNX Runtime inference engine for skin condition classification.

Automatically prefers CUDAExecutionProvider (RTX 3050 FP32) when available and
falls back cleanly to CPUExecutionProvider (INT8 quantized) for edge devices.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from src.cv_biomarkers import apply_gray_world_wb, compute_skin_biomarkers

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _try_preload_cuda_dlls() -> None:
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass


class SkinModelEngine:
    """Runs fast GPU (CUDA FP32) or CPU/Edge (INT8) inference via ONNX Runtime.

    Automatically upgrades to the calibrated multi-label ConvNeXt-Tiny model
    (`models/skin_multilabel.onnx` + `models/skin_multilabel_meta.json`) when
    present, falling back to legacy `skin_classifier.onnx` otherwise.
    """

    def __init__(
        self,
        onnx_path: Path = Path("models/skin_classifier.onnx"),
        labels_path: Path = Path("models/labels.json"),
    ) -> None:
        _try_preload_cuda_dlls()
        available = ort.get_available_providers()
        cuda_available = "CUDAExecutionProvider" in available

        models_dir = onnx_path.parent
        ml_onnx = models_dir / "skin_multilabel.onnx"
        ml_meta = models_dir / "skin_multilabel_meta.json"
        int8_candidate = onnx_path.with_name(onnx_path.stem + ".int8.onnx")

        self.is_multilabel = False
        self.temperature = 1.0
        self.thresholds: List[float] = []
        self.model_mode = "legacy_softmax"
        self.meta: dict = {}

        if ml_onnx.exists() and ml_meta.exists():
            chosen_path = ml_onnx
            self.meta = json.loads(ml_meta.read_text(encoding="utf-8"))
            self.labels = list(self.meta["labels"])
            self.temperature = float(self.meta.get("temperature", 1.0))
            self.thresholds = [float(t) for t in self.meta.get("thresholds", [0.5] * len(self.labels))]
            self.is_multilabel = True
            self.model_mode = "multilabel_calibrated"
            self.precision = "FP32"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_available else ["CPUExecutionProvider"]
        elif cuda_available and onnx_path.exists():
            chosen_path = onnx_path
            self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
            self.precision = "FP32"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif int8_candidate.exists():
            chosen_path = int8_candidate
            self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
            self.precision = "INT8"
            providers = ["CPUExecutionProvider"]
        elif onnx_path.exists():
            chosen_path = onnx_path
            self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
            self.precision = "FP32"
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_available else ["CPUExecutionProvider"]
        else:
            raise FileNotFoundError(
                f"ONNX model not found at {onnx_path}. Run `python scripts/export_onnx.py` first."
            )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(chosen_path),
            sess_options=sess_opts,
            providers=providers,
        )
        active = self.session.get_providers()
        self.provider = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        self.input_name = self.session.get_inputs()[0].name
        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    @staticmethod
    def preprocess(
        pil_img: Image.Image, size: int = 224, apply_wb: bool = True
    ) -> np.ndarray:
        img = pil_img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        rgb = np.asarray(img, dtype=np.uint8)
        if apply_wb:
            wb_bgr = apply_gray_world_wb(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            rgb = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
        return arr

    def predict_batch(
        self, images: List[Image.Image], apply_wb: bool = False
    ) -> List[Dict[str, float]]:
        batch = np.stack(
            [self.preprocess(img, apply_wb=apply_wb) for img in images], axis=0
        )
        logits = self.session.run(None, {self.input_name: batch})[0]
        if self.is_multilabel:
            probs_batch = _sigmoid(logits / max(self.temperature, 1e-3))
        else:
            probs_batch = _softmax(logits)
        results: List[Dict[str, float]] = []
        for probs in probs_batch:
            results.append(
                {
                    label: round(float(prob), 4)
                    for label, prob in sorted(
                        zip(self.labels, probs), key=lambda kv: kv[1], reverse=True
                    )
                }
            )
        return results

    def predict_probs(self, pil_img: Image.Image) -> Dict[str, float]:
        return self.predict_batch([pil_img], apply_wb=True)[0]

    def analyze_zones(
        self,
        zones: Dict[str, Image.Image],
        top_k: int = 5,
        cv_biomarkers: Optional[dict] = None,
    ) -> Tuple[List[dict], Dict[str, List[dict]]]:
        """Run batched inference across full_face + anatomical zones and fuse with CV priors."""
        if cv_biomarkers is None:
            cv_biomarkers = compute_skin_biomarkers(zones)
        condition_priors: Dict[str, float] = cv_biomarkers.get("condition_priors", {})

        zone_results: Dict[str, List[dict]] = {}
        aggregated_scores: Dict[str, float] = {label: 0.0 for label in self.labels}

        zone_weights = {
            "full_face": 0.55,
            "forehead": 0.15,
            "under_eye": 0.15,
            "lower_face": 0.15,
        }

        zone_names = list(zones.keys())
        # Single-pass WB: balance full_face only; avoid per-crop WB over mean-filled regions
        batch_probs = self.predict_batch([zones[name] for name in zone_names], apply_wb=False)

        total_weight = 0.0
        for zone_name, probs in zip(zone_names, batch_probs):
            top_zone = [
                {"condition": k, "confidence": v}
                for k, v in list(probs.items())[:3]
            ]
            zone_results[zone_name] = top_zone

            w = zone_weights.get(zone_name, 0.15)
            total_weight += w
            for label, p in probs.items():
                aggregated_scores[label] += w * p

        if total_weight > 0:
            for label in aggregated_scores:
                onnx_prob = aggregated_scores[label] / total_weight
                if label in condition_priors:
                    fused = 0.70 * onnx_prob + 0.30 * float(condition_priors[label]) if self.is_multilabel else 0.55 * onnx_prob + 0.45 * float(condition_priors[label])
                else:
                    fused = onnx_prob
                aggregated_scores[label] = round(max(0.0, min(1.0, fused)), 4)

        # In multi-label mode, also surface physics-based CV optical biomarkers
        # for conditions the CNN was not directly labeled on (dark circles, wrinkles, spots).
        if self.is_multilabel:
            for label, prior_val in condition_priors.items():
                if label not in aggregated_scores:
                    aggregated_scores[label] = round(max(0.0, min(1.0, float(prior_val))), 4)

        overall_top = [
            {
                "condition": k,
                "confidence": v,
                "severity": "High" if v >= 0.55 else ("Moderate" if v >= 0.28 else "Mild")
                if self.is_multilabel
                else ("High" if v >= 0.35 else ("Moderate" if v >= 0.15 else "Mild")),
            }
            for k, v in sorted(
                aggregated_scores.items(), key=lambda kv: kv[1], reverse=True
            )[:top_k]
        ]
        return overall_top, zone_results
