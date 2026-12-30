"""Face detection, image quality assessment, and multi-zone ROI cropping."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class QualityReport:
    face_detected: bool
    face_box: Optional[List[int]]  # [x, y, w, h] in original image coordinates
    brightness: float
    sharpness: float
    face_area_ratio: float
    is_good: bool
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


class FaceAnalyzerPreprocessor:
    """Detects primary face, checks lighting/blur/framing, and extracts facial zones."""

    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def detect_primary_face(self, bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )
        if len(faces) == 0:
            return None
        # Pick the largest detected face (closest person to the kiosk/mirror)
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return int(x), int(y), int(w), int(h)

    def assess_quality(self, pil_img: Image.Image) -> Tuple[QualityReport, Optional[Tuple[int, int, int, int]]]:
        rgb = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h_img, w_img = bgr.shape[:2]

        face_box = self.detect_primary_face(bgr)
        warnings: List[str] = []

        if face_box is not None:
            x, y, w, h = face_box
            roi = bgr[max(0, y):min(h_img, y + h), max(0, x):min(w_img, x + w)]
            face_area_ratio = float(w * h) / float(w_img * h_img)
        else:
            roi = bgr
            face_area_ratio = 0.0
            warnings.append("No clear face detected — look directly at the camera.")

        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray_roi))
        sharpness = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        if brightness < 65:
            warnings.append("Lighting is too dim — turn on front/ring light.")
        elif brightness > 215:
            warnings.append("Image is overexposed — reduce direct glare.")

        if sharpness < 45:
            warnings.append("Image looks blurry — hold steady for a moment.")

        if face_box is not None and face_area_ratio < 0.06:
            warnings.append("Move closer to the camera for accurate skin analysis.")

        report = QualityReport(
            face_detected=face_box is not None,
            face_box=list(face_box) if face_box is not None else None,
            brightness=round(brightness, 1),
            sharpness=round(sharpness, 1),
            face_area_ratio=round(face_area_ratio, 3),
            is_good=(face_box is not None and len(warnings) == 0),
            warnings=warnings,
        )
        return report, face_box

    def extract_zones(
        self, pil_img: Image.Image, face_box: Optional[Tuple[int, int, int, int]]
    ) -> Dict[str, Image.Image]:
        """Return full-face and anatomical sub-zone crops for multi-region analysis."""
        rgb = pil_img.convert("RGB")
        w_img, h_img = rgb.size

        if face_box is None:
            return {"full_face": rgb}

        x, y, w, h = face_box
        pad_x = int(w * 0.08)
        pad_y = int(h * 0.08)
        fx1 = max(0, x - pad_x)
        fy1 = max(0, y - pad_y)
        fx2 = min(w_img, x + w + pad_x)
        fy2 = min(h_img, y + h + pad_y)

        zones: Dict[str, Image.Image] = {
            "full_face": rgb.crop((fx1, fy1, fx2, fy2)),
            # Forehead: upper 35% of face box
            "forehead": rgb.crop((
                max(0, x + int(w * 0.12)),
                max(0, y),
                min(w_img, x + int(w * 0.88)),
                min(h_img, y + int(h * 0.36)),
            )),
            # Under-eye / mid-upper region
            "under_eye": rgb.crop((
                max(0, x + int(w * 0.10)),
                max(0, y + int(h * 0.28)),
                min(w_img, x + int(w * 0.90)),
                min(h_img, y + int(h * 0.56)),
            )),
            # Cheeks / lower face (acne, pores, oiliness, razor bumps)
            "lower_face": rgb.crop((
                max(0, x + int(w * 0.08)),
                max(0, y + int(h * 0.45)),
                min(w_img, x + int(w * 0.92)),
                min(h_img, y + h),
            )),
        }
        return zones
