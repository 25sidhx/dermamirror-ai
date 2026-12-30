"""Dedicated 3-stage Snapchat-style face capture guidance agent."""

from __future__ import annotations

from typing import Dict, List, Literal

import cv2
import numpy as np
from PIL import Image

from src.face_mesh import FaceMeshEngine, MeshAnalysis

CaptureStage = Literal["front", "left", "right"]


class CaptureGuideAgent:
    """Evaluates live frames for lighting, focus, face visibility, and target head pose."""

    STAGE_TARGETS: Dict[str, dict] = {
        "front": {
            "label": "Stage 1: Front Face",
            "instruction": "Look straight at the camera",
            "yaw_min": -12.0,
            "yaw_max": 12.0,
            "max_pitch": 16.0,
            "max_roll": 14.0,
        },
        "left": {
            "label": "Stage 2: Left Profile",
            "instruction": "Turn your head gently to your LEFT (~20°-35°)",
            "yaw_min": 14.0,
            "yaw_max": 48.0,
            "max_pitch": 18.0,
            "max_roll": 16.0,
        },
        "right": {
            "label": "Stage 3: Right Profile",
            "instruction": "Turn your head gently to your RIGHT (~20°-35°)",
            "yaw_min": -48.0,
            "yaw_max": -14.0,
            "max_pitch": 18.0,
            "max_roll": 16.0,
        },
    }

    def __init__(self, mesh_engine: FaceMeshEngine) -> None:
        self.mesh_engine = mesh_engine

    def evaluate_frame(
        self,
        pil_img: Image.Image,
        stage: CaptureStage = "front",
        mirrored: bool = True,
    ) -> dict:
        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h_img, w_img = bgr.shape[:2]

        mesh: MeshAnalysis = self.mesh_engine.analyze(pil_img)
        warnings: List[str] = []

        if mesh.face_detected and mesh.face_box is not None:
            x, y, w, h = mesh.face_box
            roi = bgr[max(0, y) : min(h_img, y + h), max(0, x) : min(w_img, x + w)]
            face_area_ratio = float(w * h) / float(w_img * h_img)
        else:
            roi = bgr
            face_area_ratio = 0.0
            warnings.append("No face detected — center your face inside the frame.")

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray_roi))
        sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        if brightness < 60:
            warnings.append("Too dark — increase front lighting.")
        elif brightness > 220:
            warnings.append("Overexposed — reduce direct glare.")

        if sharpness < 40:
            warnings.append("Blurry image — hold steady.")

        if mesh.face_detected and face_area_ratio < 0.05:
            warnings.append("Move closer to the camera.")

        # Evaluate head pose against target stage
        # Note: in unmirrored camera space, turning user's head left produces +yaw (or -yaw if mirrored).
        # We evaluate raw yaw from MediaPipe and flip sign for guidance if mirrored.
        effective_yaw = -mesh.yaw_deg if mirrored else mesh.yaw_deg
        target = self.STAGE_TARGETS.get(stage, self.STAGE_TARGETS["front"])
        angle_ok = False

        if mesh.face_detected:
            yaw_ok = target["yaw_min"] <= effective_yaw <= target["yaw_max"]
            pitch_ok = abs(mesh.pitch_deg) <= target["max_pitch"]
            roll_ok = abs(mesh.roll_deg) <= target["max_roll"]

            if not yaw_ok:
                if stage == "front":
                    warnings.append("Center your face straight ahead.")
                elif stage == "left":
                    if effective_yaw < target["yaw_min"]:
                        warnings.append("Turn slightly more to your LEFT.")
                    else:
                        warnings.append("Turned too far left — ease back slightly.")
                elif stage == "right":
                    if effective_yaw > target["yaw_max"]:
                        warnings.append("Turn slightly more to your RIGHT.")
                    else:
                        warnings.append("Turned too far right — ease back slightly.")

            if not pitch_ok:
                warnings.append("Keep your chin level (avoid tilting up/down).")
            if not roll_ok:
                warnings.append("Keep your head upright.")

            angle_ok = yaw_ok and pitch_ok and roll_ok

        is_ready = mesh.face_detected and angle_ok and len(warnings) == 0
        guidance = (
            f"{target['label']}: Hold steady — ready to capture!"
            if is_ready
            else (warnings[0] if warnings else target["instruction"])
        )

        return {
            "stage": stage,
            "stage_label": target["label"],
            "instruction": target["instruction"],
            "face_detected": mesh.face_detected,
            "landmark_count": mesh.landmark_count,
            "face_box": mesh.face_box,
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
            "face_area_ratio": round(face_area_ratio, 3),
            "pose": {
                "yaw_deg": round(effective_yaw, 1),
                "pitch_deg": mesh.pitch_deg,
                "roll_deg": mesh.roll_deg,
            },
            "angle_ok": angle_ok,
            "is_good": is_ready,
            "is_ready": is_ready,
            "guidance": guidance,
            "warnings": warnings,
            "overlay_polygons": mesh.overlay_polygons,
        }
