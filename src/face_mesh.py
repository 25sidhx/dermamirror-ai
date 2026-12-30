"""MediaPipe 468-landmark Face Mesh, dynamic polygon masking, pose, and proportions."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from PIL import Image

# Canonical MediaPipe 468-landmark polygon indices
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
FOREHEAD_IDX = [
    10, 338, 297, 332, 284, 251, 301, 293, 334, 296, 336, 9,
    107, 66, 105, 63, 70, 21, 54, 103, 67, 109,
]
LEFT_UNDER_EYE_IDX = [130, 25, 110, 24, 23, 22, 26, 112, 243, 245, 128, 121, 120, 119, 118, 117, 111]
RIGHT_UNDER_EYE_IDX = [359, 255, 339, 254, 253, 252, 256, 341, 463, 465, 357, 350, 349, 348, 347, 346, 340]
LEFT_CHEEK_IDX = [116, 117, 118, 119, 120, 47, 126, 209, 49, 131, 134, 220, 45, 216, 207, 187, 147, 123]
RIGHT_CHEEK_IDX = [345, 346, 347, 348, 349, 277, 355, 429, 279, 360, 363, 440, 275, 436, 427, 411, 376, 352]

# Non-skin exclusion polygons (eyes, brows, lips)
LEFT_EYE_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_IDX = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
LEFT_BROW_IDX = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW_IDX = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]


@dataclass
class MeshAnalysis:
    face_detected: bool
    landmark_count: int
    points_px: Optional[np.ndarray]  # (N, 2) int32
    face_box: Optional[List[int]]  # [x, y, w, h]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    proportions: dict
    overlay_polygons: dict


def _rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert 3x3 rotation matrix to (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(float(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        pitch = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = math.atan2(float(-R[2, 0]), sy)
        roll = 0.0
    return (
        round(math.degrees(yaw), 2),
        round(math.degrees(pitch), 2),
        round(math.degrees(roll), 2),
    )


def _poly_mask(shape_hw: Tuple[int, int], pts: np.ndarray, indices: List[int]) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    valid = [i for i in indices if i < len(pts)]
    if len(valid) >= 3:
        cv2.fillPoly(mask, [pts[valid]], 255)
    return mask


def _crop_masked_region(
    rgb: np.ndarray, mask: np.ndarray, pad: int = 8
) -> Tuple[Image.Image, np.ndarray]:
    """Crop bounding box of mask; fill non-mask pixels with region mean color for clean CNN input."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return Image.fromarray(rgb), np.full(rgb.shape[:2], 255, dtype=np.uint8)

    h_img, w_img = rgb.shape[:2]
    x1 = max(0, int(xs.min()) - pad)
    y1 = max(0, int(ys.min()) - pad)
    x2 = min(w_img, int(xs.max()) + pad)
    y2 = min(h_img, int(ys.max()) + pad)

    crop_rgb = rgb[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2]

    skin_pixels = crop_rgb[crop_mask > 0]
    if len(skin_pixels) > 0:
        mean_color = np.mean(skin_pixels, axis=0).astype(np.uint8)
        crop_rgb[crop_mask == 0] = mean_color

    return Image.fromarray(crop_rgb), crop_mask


class FaceMeshEngine:
    """MediaPipe 468-landmark detector, polygon masker, and geometric extractor."""

    def __init__(self, model_path: Path = Path("models/face_landmarker.task")) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"MediaPipe model missing at {model_path}")
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._lock = threading.Lock()

    def analyze(self, pil_img: Image.Image) -> MeshAnalysis:
        rgb = np.array(pil_img.convert("RGB"))
        h_img, w_img = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            res = self.landmarker.detect(mp_img)

        if not res.face_landmarks:
            return MeshAnalysis(
                face_detected=False,
                landmark_count=0,
                points_px=None,
                face_box=None,
                yaw_deg=0.0,
                pitch_deg=0.0,
                roll_deg=0.0,
                proportions={},
                overlay_polygons={},
            )

        lms = res.face_landmarks[0]
        pts = np.array(
            [[int(lm.x * w_img), int(lm.y * h_img)] for lm in lms],
            dtype=np.int32,
        )
        x1 = max(0, int(pts[:, 0].min()))
        y1 = max(0, int(pts[:, 1].min()))
        x2 = min(w_img, int(pts[:, 0].max()))
        y2 = min(h_img, int(pts[:, 1].max()))
        face_box = [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]

        yaw, pitch, roll = 0.0, 0.0, 0.0
        if res.facial_transformation_matrixes:
            mat = np.array(res.facial_transformation_matrixes[0], dtype=np.float64)
            yaw, pitch, roll = _rotation_matrix_to_euler(mat[:3, :3])

        proportions = self._compute_proportions(pts, w_img, h_img)
        overlay = {
            "face_oval": pts[FACE_OVAL_IDX].tolist(),
            "forehead": pts[FOREHEAD_IDX].tolist(),
            "left_under_eye": pts[LEFT_UNDER_EYE_IDX].tolist(),
            "right_under_eye": pts[RIGHT_UNDER_EYE_IDX].tolist(),
            "left_cheek": pts[LEFT_CHEEK_IDX].tolist(),
            "right_cheek": pts[RIGHT_CHEEK_IDX].tolist(),
        }

        return MeshAnalysis(
            face_detected=True,
            landmark_count=len(pts),
            points_px=pts,
            face_box=face_box,
            yaw_deg=yaw,
            pitch_deg=pitch,
            roll_deg=roll,
            proportions=proportions,
            overlay_polygons=overlay,
        )

    @staticmethod
    def _compute_proportions(pts: np.ndarray, w_img: int, h_img: int) -> dict:
        def dist(a: int, b: int) -> float:
            return float(np.linalg.norm(pts[a].astype(np.float32) - pts[b].astype(np.float32)))

        # Face height (forehead top 10 -> chin 152) and bizygomatic width (234 -> 454)
        face_h = max(1.0, dist(10, 152))
        face_w = max(1.0, dist(234, 454))
        # Outer eye corners (33, 263) & inner eye corners (133, 362)
        left_eye_cx = (pts[33] + pts[133]) / 2.0
        right_eye_cx = (pts[263] + pts[362]) / 2.0
        ipd = float(np.linalg.norm(left_eye_cx - right_eye_cx))

        # Facial thirds: upper (10 -> 9 glabella), middle (9 -> 2 subnasale), lower (2 -> 152 chin)
        upper = dist(10, 9)
        middle = dist(9, 2)
        lower = dist(2, 152)
        thirds_sum = max(1.0, upper + middle + lower)

        # Geometric bilateral symmetry (compare left vs right distances to midline 1 nose tip)
        mid_x = float(pts[1][0])
        pairs = [(33, 263), (133, 362), (234, 454), (123, 352), (58, 288)]
        diffs = []
        for l_idx, r_idx in pairs:
            dl = abs(float(pts[l_idx][0]) - mid_x)
            dr = abs(float(pts[r_idx][0]) - mid_x)
            denom = max(1.0, (dl + dr) / 2.0)
            diffs.append(abs(dl - dr) / denom)
        symmetry = max(0.0, min(1.0, 1.0 - float(np.mean(diffs))))

        return {
            "width_height_ratio": round(face_w / face_h, 3),
            "ipd_face_width_ratio": round(ipd / face_w, 3),
            "facial_thirds": {
                "upper": round(upper / thirds_sum, 3),
                "middle": round(middle / thirds_sum, 3),
                "lower": round(lower / thirds_sum, 3),
            },
            "geometric_symmetry": round(symmetry, 3),
            "face_area_ratio": round((face_w * face_h) / float(w_img * h_img), 3),
        }

    def extract_masked_zones(
        self,
        pil_img: Image.Image,
        mesh: MeshAnalysis,
        semantic_skin_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, Image.Image], Dict[str, np.ndarray]]:
        """Extract skin-only polygon-masked crops and binary masks for each zone.

        When `semantic_skin_mask` is provided (from SegFormer-B0 face parsing),
        each MediaPipe polygon is intersected with the semantic skin class to
        exclude hair, beards, eyeglasses, clothing, and background pixels.
        """
        rgb = np.array(pil_img.convert("RGB"))
        hw = rgb.shape[:2]

        has_sem = (
            semantic_skin_mask is not None
            and semantic_skin_mask.shape[:2] == hw
            and np.count_nonzero(semantic_skin_mask) >= 120
        )

        if not mesh.face_detected or mesh.points_px is None:
            full_mask = semantic_skin_mask if has_sem else np.full(hw, 255, dtype=np.uint8)
            return {"full_face": Image.fromarray(rgb)}, {"full_face": full_mask}

        pts = mesh.points_px

        # Exclusion mask: eyes, eyebrows, lips
        excl = (
            _poly_mask(hw, pts, LEFT_EYE_IDX)
            | _poly_mask(hw, pts, RIGHT_EYE_IDX)
            | _poly_mask(hw, pts, LEFT_BROW_IDX)
            | _poly_mask(hw, pts, RIGHT_BROW_IDX)
            | _poly_mask(hw, pts, LIPS_IDX)
        )
        not_excl = cv2.bitwise_not(excl)

        def _intersect_sem(poly_m: np.ndarray) -> np.ndarray:
            clean = cv2.bitwise_and(poly_m, not_excl)
            if has_sem:
                inter = cv2.bitwise_and(clean, semantic_skin_mask)
                if np.count_nonzero(inter) >= 40:
                    return inter
            return clean

        face_oval_mask = _intersect_sem(_poly_mask(hw, pts, FACE_OVAL_IDX))
        forehead_mask = _intersect_sem(_poly_mask(hw, pts, FOREHEAD_IDX))
        left_ue_mask = _intersect_sem(_poly_mask(hw, pts, LEFT_UNDER_EYE_IDX))
        right_ue_mask = _intersect_sem(_poly_mask(hw, pts, RIGHT_UNDER_EYE_IDX))
        under_eye_mask = cv2.bitwise_or(left_ue_mask, right_ue_mask)
        left_cheek_mask = _intersect_sem(_poly_mask(hw, pts, LEFT_CHEEK_IDX))
        right_cheek_mask = _intersect_sem(_poly_mask(hw, pts, RIGHT_CHEEK_IDX))
        cheeks_mask = cv2.bitwise_or(left_cheek_mask, right_cheek_mask)

        raw_masks = {
            "full_face": face_oval_mask,
            "forehead": forehead_mask,
            "under_eye": under_eye_mask,
            "lower_face": cheeks_mask,
            "left_cheek": left_cheek_mask,
            "right_cheek": right_cheek_mask,
        }

        crops: Dict[str, Image.Image] = {}
        crop_masks: Dict[str, np.ndarray] = {}
        for name, m in raw_masks.items():
            if np.count_nonzero(m) < 40:
                continue
            crop_img, crop_m = _crop_masked_region(rgb, m)
            crops[name] = crop_img
            crop_masks[name] = crop_m

        if "full_face" not in crops:
            crops["full_face"] = Image.fromarray(rgb)
            crop_masks["full_face"] = np.full(hw, 255, dtype=np.uint8)

        return crops, crop_masks
