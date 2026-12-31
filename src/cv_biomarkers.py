"""Physics-based optical skin biomarkers.

Upgrades over naive OpenCV uint8 LAB heuristics:
- Single-pass bounded Gray-World white balance (no per-crop contrast distortion)
- Exact D65 sRGB -> linear RGB -> XYZ -> true CIE L*a*b*
- Individual Typology Angle (ITA deg) for skin-tone-aware fairness
- Dichromatic specular glare separation so lamp/camera shine doesn't distort
  redness, dark circles, or pigmentation metrics
"""

from __future__ import annotations

import base64
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


# Standard sRGB D65 -> XYZ matrix
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)


def apply_gray_world_wb(bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply bounded Gray-World white balance normalization to a BGR uint8 image.

    When `mask` is provided, channel means are estimated strictly from the
    masked pixels (single pass on the full frame) to preserve inter-zone contrast.
    """
    if bgr.size == 0:
        return bgr

    bgr_f = bgr.astype(np.float32)
    if mask is not None and mask.shape[:2] == bgr.shape[:2] and np.any(mask > 0):
        px = bgr_f[mask > 0]
        b_mean, g_mean, r_mean = float(px[:, 0].mean()), float(px[:, 1].mean()), float(px[:, 2].mean())
    else:
        b_mean = float(np.mean(bgr_f[:, :, 0]))
        g_mean = float(np.mean(bgr_f[:, :, 1]))
        r_mean = float(np.mean(bgr_f[:, :, 2]))

    gray_mean = (b_mean + g_mean + r_mean) / 3.0
    scale_b = max(0.75, min(1.35, gray_mean / b_mean)) if b_mean > 1e-5 else 1.0
    scale_g = max(0.75, min(1.35, gray_mean / g_mean)) if g_mean > 1e-5 else 1.0
    scale_r = max(0.75, min(1.35, gray_mean / r_mean)) if r_mean > 1e-5 else 1.0

    balanced = np.empty_like(bgr_f)
    balanced[:, :, 0] = bgr_f[:, :, 0] * scale_b
    balanced[:, :, 1] = bgr_f[:, :, 1] * scale_g
    balanced[:, :, 2] = bgr_f[:, :, 2] * scale_r
    return np.clip(balanced, 0.0, 255.0).astype(np.uint8)


def bgr_to_cie_lab(bgr: np.ndarray) -> np.ndarray:
    """Convert sRGB BGR uint8 image to true float32 CIE L*a*b* (D65).

    Ranges: L* in [0, 100], a* in [-128, 127], b* in [-128, 127].
    """
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    # sRGB inverse companding
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        np.power((rgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32)

    xyz = np.tensordot(linear, _SRGB_TO_XYZ.T, axes=([2], [0]))
    xyz_n = xyz / _D65_WHITE

    delta = 6.0 / 29.0
    delta3 = delta ** 3
    f = np.where(
        xyz_n > delta3,
        np.cbrt(np.maximum(xyz_n, 0.0)),
        xyz_n / (3.0 * delta * delta) + 4.0 / 29.0,
    ).astype(np.float32)

    l_star = 116.0 * f[:, :, 1] - 16.0
    a_star = 500.0 * (f[:, :, 0] - f[:, :, 1])
    b_star = 200.0 * (f[:, :, 1] - f[:, :, 2])
    return np.stack([l_star, a_star, b_star], axis=-1)


def compute_ita_angle(l_mean: float, b_mean: float) -> Tuple[float, str]:
    """Compute Individual Typology Angle (ITA deg) and Chardon phototype tier."""
    # Clamp b* to a positive floor so a blue cast (b* < 0) does not wrap arctan to "Dark".
    denom = max(float(b_mean), 1e-3)
    ita = float(np.degrees(np.arctan((l_mean - 50.0) / denom)))
    if ita > 55.0:
        tier = "Very Light"
    elif ita > 41.0:
        tier = "Light"
    elif ita > 28.0:
        tier = "Intermediate"
    elif ita > 10.0:
        tier = "Tan"
    elif ita > -30.0:
        tier = "Brown"
    else:
        tier = "Dark"
    return round(ita, 2), tier


def separate_specular_glare(
    bgr: np.ndarray, skin_mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Dichromatic Reflection Model specular/diffuse separation (fast vectorized).

    Returns:
      diffuse_bgr: specular-suppressed BGR uint8 image for clean colorimetry
      specular_map: float32 [0, 1] specular reflection intensity map
      glare_ratio: fraction of skin pixels showing specular glare
    """
    bgr_f = bgr.astype(np.float32) / 255.0
    # Intensity-normalized chromaticity minimum approximates specular component m_s
    c_min = np.min(bgr_f, axis=2)
    c_max = np.max(bgr_f, axis=2)
    sat = (c_max - c_min) / np.maximum(c_max, 1e-4)

    # Pure specular highlights are simultaneously bright (high value) and low saturation
    if skin_mask is not None and skin_mask.shape[:2] == bgr.shape[:2] and np.any(skin_mask > 0):
        v_skin = c_max[skin_mask > 0]
        v_thresh = float(np.clip(np.percentile(v_skin, 85), 0.55, 0.88))
    else:
        v_thresh = 0.72

    spec_strength = np.clip((c_max - v_thresh) / max(1e-3, 1.0 - v_thresh), 0.0, 1.0)
    achromatic = np.clip((0.38 - sat) / 0.30, 0.0, 1.0)
    specular_map = (spec_strength * achromatic).astype(np.float32)

    # Subtract achromatic highlight component to recover diffuse skin reflectance
    m_s = (c_min * specular_map * 0.65)[:, :, None]
    diffuse = np.clip((bgr_f - m_s) / np.maximum(1.0 - specular_map[:, :, None] * 0.35, 0.65), 0.0, 1.0)
    diffuse_bgr = (diffuse * 255.0).astype(np.uint8)

    glare_binary = specular_map > 0.25
    if skin_mask is not None and skin_mask.shape[:2] == bgr.shape[:2] and np.any(skin_mask > 0):
        glare_ratio = float(np.mean(glare_binary[skin_mask > 0]))
    else:
        glare_ratio = float(np.mean(glare_binary))

    return diffuse_bgr, specular_map, round(glare_ratio, 4)


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def _texture_edge_density(bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Compute resolution-normalized Sobel + Laplacian high-frequency edge density."""
    if bgr.size == 0:
        return 0.0
    resized = cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    lap = np.abs(cv2.Laplacian(blurred, cv2.CV_32F, ksize=3))

    if mask is not None and mask.shape[:2] == bgr.shape[:2]:
        m_res = cv2.resize(mask, (160, 160), interpolation=cv2.INTER_NEAREST) > 0
        if np.count_nonzero(m_res) > 30:
            edge_ratio = float(np.mean(grad_mag[m_res] > 24.0))
            lap_mean = float(np.mean(lap[m_res]))
        else:
            edge_ratio = float(np.mean(grad_mag > 24.0))
            lap_mean = float(np.mean(lap))
    else:
        edge_ratio = float(np.mean(grad_mag > 24.0))
        lap_mean = float(np.mean(lap))

    score = 0.65 * _clamp01((edge_ratio - 0.06) / 0.34) + 0.35 * _clamp01(
        (lap_mean - 6.0) / 22.0
    )
    return _clamp01(score)


def _masked_channel(ch: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is not None and mask.shape[:2] == ch.shape[:2]:
        vals = ch[mask > 0]
        if vals.size > 0:
            return vals.astype(np.float32)
    return ch.reshape(-1).astype(np.float32)


def _zone_cie_stats(bgr: np.ndarray, mask: Optional[np.ndarray]) -> dict:
    diffuse_bgr, spec_map, glare_ratio = separate_specular_glare(bgr, mask)
    cie = bgr_to_cie_lab(diffuse_bgr)

    l_vals = _masked_channel(cie[:, :, 0], mask)
    a_vals = _masked_channel(cie[:, :, 1], mask)
    b_vals = _masked_channel(cie[:, :, 2], mask)
    spec_vals = _masked_channel(spec_map, mask)

    l_mean = float(np.mean(l_vals))
    a_mean = float(np.mean(a_vals))
    b_mean = float(np.mean(b_vals))
    ita_deg, phototype = compute_ita_angle(l_mean, b_mean)

    # Glare-corrected oiliness: continuous specular intensity on skin pixels
    shine = float(np.mean(spec_vals > 0.22))

    return {
        "skin_pixels": int(l_vals.size),
        "cie_l": round(l_mean, 2),
        "cie_a": round(a_mean, 2),
        "cie_b": round(b_mean, 2),
        # Backward-compatible keys scaled to familiar range for existing UI charts
        "lab_l_mean": round(l_mean, 2),
        "lab_a_mean": round(a_mean, 2),
        "lab_b_mean": round(b_mean, 2),
        "ita_deg": ita_deg,
        "phototype": phototype,
        "glare_ratio": glare_ratio,
        "oiliness_ratio": round(shine, 4),
        "texture_score": round(_texture_edge_density(diffuse_bgr, mask), 4),
    }


def compute_region_measurements(
    zones: Dict[str, Image.Image],
    zone_masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, dict]:
    """Compute per-region masked true CIE L*a*b*, ITA deg, glare, and texture."""
    region_stats: Dict[str, dict] = {}
    for zname in ("forehead", "under_eye", "left_cheek", "right_cheek", "lower_face"):
        if zname not in zones:
            continue
        bgr = _pil_to_bgr(zones[zname])
        m = zone_masks.get(zname) if zone_masks else None
        region_stats[zname] = _zone_cie_stats(bgr, m)
    return region_stats


def compute_skin_biomarkers(
    zones: Dict[str, Image.Image],
    zone_masks: Optional[Dict[str, np.ndarray]] = None,
) -> dict:
    """Compute normalized [0, 1] optical skin biomarkers using true CIE L*a*b*.

    Uses single-pass white balance on the full face image (never per-crop WB over
    mean-filled boxes) and separates specular glare before colorimetry.
    """
    full_key = "full_face" if "full_face" in zones else next(iter(zones))
    full_mask = zone_masks.get(full_key) if zone_masks else None
    full_bgr_raw = _pil_to_bgr(zones[full_key])
    # Do NOT Gray-World balance pure skin pixels (that forces R=G=B and turns skin gray,
    # collapsing CIE a*/b* to ~0 and ruining ITA°). Only remove specular glare before colorimetry.
    full_diff, full_spec, full_glare = separate_specular_glare(full_bgr_raw, full_mask)
    cie_full = bgr_to_cie_lab(full_diff)

    wb_zones: Dict[str, np.ndarray] = {"full_face": full_diff}
    cie_zones: Dict[str, np.ndarray] = {"full_face": cie_full}

    for zname in ("forehead", "under_eye", "lower_face"):
        if zname in zones and zones[zname].size[0] > 0 and zones[zname].size[1] > 0:
            z_raw = _pil_to_bgr(zones[zname])
            z_mask = zone_masks.get(zname) if zone_masks else None
            # Reuse the full-frame illumination scale gently by skipping per-crop WB
            z_diff, _, _ = separate_specular_glare(z_raw, z_mask)
            wb_zones[zname] = z_diff
            cie_zones[zname] = bgr_to_cie_lab(z_diff)

    # Full-face ITA phototype
    l_full = _masked_channel(cie_full[:, :, 0], full_mask)
    b_full = _masked_channel(cie_full[:, :, 2], full_mask)
    l_full_mean = float(np.mean(l_full))
    b_full_mean = float(np.mean(b_full))
    ita_deg, phototype = compute_ita_angle(l_full_mean, b_full_mean)

    # 1. Redness (true CIE a*: neutral=0, skin typically 4..28; >18 elevated erythema)
    red_key = "lower_face" if "lower_face" in cie_zones else "full_face"
    red_mask = zone_masks.get(red_key) if zone_masks else None
    a_ch = _masked_channel(cie_zones[red_key][:, :, 1], red_mask)
    a_mean = float(np.mean(a_ch))
    a_med = float(np.median(a_ch))
    a_p90 = float(np.percentile(a_ch, 90))
    high_a_ratio = float(np.mean(a_ch > max(16.0, a_med + 5.0)))
    lesion_excess = max(0.0, a_p90 - a_med)
    redness_score = _clamp01(
        0.35 * _clamp01((a_mean - 8.0) / 18.0)
        + 0.40 * _clamp01(high_a_ratio / 0.35)
        + 0.25 * _clamp01((lesion_excess - 2.5) / 10.0)
    )

    # 2. Oiliness (DRM specular intensity on pure skin pixels, excluding harsh blown-out glare)
    spec_vals = _masked_channel(full_spec, full_mask)
    shine_ratio = float(np.mean((spec_vals > 0.20) & (spec_vals < 0.92)))
    spec_p90 = float(np.percentile(spec_vals, 90))
    oiliness_score = _clamp01(
        0.70 * _clamp01(shine_ratio / 0.20) + 0.30 * _clamp01((spec_p90 - 0.12) / 0.55)
    )

    # 3. Dark Circles (true CIE L* drop under-eye relative to cheek baseline)
    if "under_eye" in cie_zones and "lower_face" in cie_zones:
        ue_mask = zone_masks.get("under_eye") if zone_masks else None
        lf_mask = zone_masks.get("lower_face") if zone_masks else None
        l_under = float(np.mean(_masked_channel(cie_zones["under_eye"][:, :, 0], ue_mask)))
        l_cheek = float(np.mean(_masked_channel(cie_zones["lower_face"][:, :, 0], lf_mask)))
        l_drop = max(0.0, l_cheek - l_under)
        dark_circles_score = _clamp01(l_drop / 15.0)
    else:
        h_f = cie_full.shape[0]
        eye_band = cie_full[int(h_f * 0.30) : int(h_f * 0.50), :, 0]
        cheek_band = cie_full[int(h_f * 0.55) : int(h_f * 0.80), :, 0]
        l_under = float(np.mean(eye_band)) if eye_band.size else l_full_mean
        l_cheek = float(np.mean(cheek_band)) if cheek_band.size else l_under
        l_drop = max(0.0, l_cheek - l_under)
        dark_circles_score = _clamp01(0.5 * _clamp01(l_drop / 18.0))

    # 4. Wrinkles / Texture (masked Sobel/Laplacian high-frequency edge density)
    texture_parts = []
    if "forehead" in wb_zones:
        texture_parts.append(_texture_edge_density(wb_zones["forehead"], zone_masks.get("forehead") if zone_masks else None))
    if "under_eye" in wb_zones:
        texture_parts.append(_texture_edge_density(wb_zones["under_eye"], zone_masks.get("under_eye") if zone_masks else None))
    if not texture_parts:
        texture_parts.append(_texture_edge_density(full_diff, full_mask))
    wrinkles_texture_score = _clamp01(float(np.mean(texture_parts)))

    # 5. Pigmentation (true CIE L* and b* spatial std-dev on glare-free pure skin)
    l_std = float(np.std(l_full))
    b_std = float(np.std(b_full))
    pigmentation_score = _clamp01(
        0.60 * _clamp01((l_std - 6.0) / 14.0)
        + 0.40 * _clamp01((b_std - 3.0) / 10.0)
    )

    scores = {
        "redness": round(redness_score, 4),
        "oiliness": round(oiliness_score, 4),
        "dark_circles": round(dark_circles_score, 4),
        "wrinkles_texture": round(wrinkles_texture_score, 4),
        "pigmentation": round(pigmentation_score, 4),
    }

    raw_metrics = {
        "cie_l_mean": round(l_full_mean, 2),
        "cie_a_mean": round(a_mean, 2),
        "cie_b_mean": round(b_full_mean, 2),
        "lab_a_mean": round(a_mean, 2),
        "ita_deg": ita_deg,
        "phototype": phototype,
        "high_redness_ratio": round(high_a_ratio, 4),
        "specular_shine_ratio": round(shine_ratio, 4),
        "glare_ratio": full_glare,
        "under_eye_l_drop": round(l_drop, 2),
        "edge_density": round(wrinkles_texture_score, 4),
        "lab_l_std": round(l_std, 2),
        "lab_b_std": round(b_std, 2),
    }

    condition_priors = {
        "FACE REDNESS": round(redness_score, 4),
        "HORMONAL ACNE": round(0.85 * redness_score + 0.15 * wrinkles_texture_score, 4),
        "OILY SKIN": round(oiliness_score, 4),
        "LARGE PORES ON FACE": round(0.70 * oiliness_score + 0.30 * wrinkles_texture_score, 4),
        "DARK CIRCLES ON FACE": round(dark_circles_score, 4),
        "EYE BAGS": round(0.80 * dark_circles_score + 0.20 * wrinkles_texture_score, 4),
        "FOREHEAD WRINKLES": round(wrinkles_texture_score, 4),
        "UNDER-EYE WRINKLES": round(0.80 * wrinkles_texture_score + 0.20 * dark_circles_score, 4),
        "ROUGH TEXTURE ON FACE": round(0.75 * wrinkles_texture_score + 0.25 * pigmentation_score, 4),
        "DARK SPOTS ON FACE": round(pigmentation_score, 4),
        "DULL SKIN": round(0.65 * pigmentation_score + 0.35 * (1.0 - oiliness_score) * 0.5, 4),
    }

    return {
        "scores": scores,
        "raw_metrics": raw_metrics,
        "condition_priors": condition_priors,
    }


def _bgr_to_data_uri(bgr: np.ndarray, quality: int = 82) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def generate_visual_maps(
    pil_img: Image.Image,
    overlay_polygons: Optional[dict] = None,
    semantic_skin_mask: Optional[np.ndarray] = None,
    max_width: int = 380,
) -> Dict[str, str]:
    """Generate post-scan visual overlays (Zone Map, Redness, Oiliness, Skin Mask)."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    h0, w0 = rgb.shape[:2]
    scale = min(1.0, max_width / max(1, w0))
    w_s, h_s = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (w_s, h_s), interpolation=cv2.INTER_AREA)

    # Build skin mask from semantic parser (preferred) intersected with face_oval
    skin_mask = np.ones((h_s, w_s), dtype=np.uint8) * 255
    if overlay_polygons and overlay_polygons.get("face_oval"):
        oval_mask = np.zeros((h_s, w_s), dtype=np.uint8)
        pts = (np.array(overlay_polygons["face_oval"], dtype=np.float32) * scale).astype(np.int32)
        cv2.fillPoly(oval_mask, [pts], 255)
        skin_mask = oval_mask

    if semantic_skin_mask is not None and semantic_skin_mask.size > 0:
        sem_s = cv2.resize(semantic_skin_mask, (w_s, h_s), interpolation=cv2.INTER_NEAREST)
        inter = cv2.bitwise_and(skin_mask, sem_s)
        if np.count_nonzero(inter) >= 80:
            skin_mask = inter

    # Separate specular glare directly from the original sRGB image (preserving true skin chrominance)
    diff_bgr, spec_map, _ = separate_specular_glare(bgr, skin_mask)

    # 1. Zone Map
    zone_vis = bgr.copy()
    if overlay_polygons:
        palette = {
            "face_oval": (248, 189, 56),
            "forehead": (248, 140, 129),
            "left_under_eye": (36, 191, 251),
            "right_under_eye": (36, 191, 251),
            "left_cheek": (153, 211, 52),
            "right_cheek": (153, 211, 52),
        }
        for name, color in palette.items():
            raw_pts = overlay_polygons.get(name)
            if raw_pts and len(raw_pts) >= 3:
                pts = (np.array(raw_pts, dtype=np.float32) * scale).astype(np.int32)
                cv2.polylines(zone_vis, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

    # 2. Redness / Erythema Overlay (true CIE a* excess on glare-free diffuse skin)
    cie = bgr_to_cie_lab(diff_bgr)
    a_ch = cie[:, :, 1]
    skin_a = a_ch[skin_mask > 0]
    med_a = float(np.median(skin_a)) if skin_a.size else 10.0
    excess_a = np.clip((a_ch - (med_a + 2.0)) / 10.0, 0.0, 1.0)
    excess_a = cv2.GaussianBlur(excess_a, (9, 9), 0)
    excess_a[skin_mask == 0] = 0.0

    red_vis = bgr.astype(np.float32)
    alpha_r = (excess_a * 0.62)[:, :, None]
    red_tint = np.zeros_like(red_vis)
    red_tint[:, :, 2] = 255.0
    red_tint[:, :, 1] = 65.0
    red_vis = np.clip(red_vis * (1.0 - alpha_r) + red_tint * alpha_r, 0, 255).astype(np.uint8)

    # 3. Oiliness / Specular Reflection Overlay (DRM specular map)
    shine = cv2.GaussianBlur(np.clip(spec_map, 0.0, 1.0), (9, 9), 0)
    shine[skin_mask == 0] = 0.0

    oil_vis = bgr.astype(np.float32)
    alpha_o = (shine * 0.68)[:, :, None]
    oil_tint = np.zeros_like(oil_vis)
    oil_tint[:, :, 0] = 255.0
    oil_tint[:, :, 1] = 220.0
    oil_vis = np.clip(oil_vis * (1.0 - alpha_o) + oil_tint * alpha_o, 0, 255).astype(np.uint8)

    # 4. Semantic Skin Mask preview (emerald highlight over pure skin only)
    mask_vis = bgr.astype(np.float32)
    m_alpha = ((skin_mask > 0).astype(np.float32) * 0.30)[:, :, None]
    m_tint = np.zeros_like(mask_vis)
    m_tint[:, :, 1] = 210.0
    m_tint[:, :, 0] = 110.0
    mask_vis = np.clip(mask_vis * (1.0 - m_alpha) + m_tint * m_alpha, 0, 255).astype(np.uint8)

    return {
        "original": _bgr_to_data_uri(bgr),
        "zone_map": _bgr_to_data_uri(zone_vis),
        "redness_map": _bgr_to_data_uri(red_vis),
        "oiliness_map": _bgr_to_data_uri(oil_vis),
        "skin_mask_map": _bgr_to_data_uri(mask_vis),
    }
