//! Face detection fallback, image quality assessment, and multi-zone ROI cropping.
//!
//! Pure-Rust port of `src/face_quality.py`.

use std::collections::HashMap;

use image::imageops::crop_imm;
use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::cv_biomarkers::round_dp;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityReport {
    pub face_detected: bool,
    /// `[x, y, w, h]` in original image coordinates.
    pub face_box: Option<[u32; 4]>,
    pub brightness: f64,
    pub sharpness: f64,
    pub face_area_ratio: f64,
    pub is_good: bool,
    pub warnings: Vec<String>,
}

/// Convert RGB pixel to ITU-R BT.601 grayscale luma `[0, 255]`.
#[inline]
fn rgb_to_gray(r: u8, g: u8, b: u8) -> f64 {
    0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64
}

/// Compute mean brightness `[0, 255]` on the ROI (or full image if no box).
pub fn compute_brightness(img: &RgbImage, face_box: Option<[u32; 4]>) -> f64 {
    let (w_img, h_img) = img.dimensions();
    if w_img == 0 || h_img == 0 {
        return 0.0;
    }
    let (x0, y0, x1, y1) = clamp_box(face_box, w_img, h_img);
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            sum += rgb_to_gray(p[0], p[1], p[2]);
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f64 }
}

/// Compute Laplacian variance (sharpness metric) matching `cv2.Laplacian(gray, CV_64F).var()`.
pub fn compute_sharpness(img: &RgbImage, face_box: Option<[u32; 4]>) -> f64 {
    let (w_img, h_img) = img.dimensions();
    let (x0, y0, x1, y1) = clamp_box(face_box, w_img, h_img);
    let rw = (x1 - x0) as usize;
    let rh = (y1 - y0) as usize;
    if rw < 3 || rh < 3 {
        return 0.0;
    }

    let mut gray = Vec::with_capacity(rw * rh);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.get_pixel(x, y);
            gray.push(rgb_to_gray(p[0], p[1], p[2]));
        }
    }

    let mut laps = Vec::with_capacity((rw - 2) * (rh - 2));
    let mut sum = 0.0_f64;
    for y in 1..(rh - 1) {
        for x in 1..(rw - 1) {
            let c = gray[y * rw + x];
            let l = gray[(y - 1) * rw + x]
                + gray[(y + 1) * rw + x]
                + gray[y * rw + (x - 1)]
                + gray[y * rw + (x + 1)]
                - 4.0 * c;
            laps.push(l);
            sum += l;
        }
    }
    if laps.is_empty() {
        return 0.0;
    }
    let mean = sum / laps.len() as f64;
    laps.iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / laps.len() as f64
}

/// Pure-Rust heuristic primary face detector using YCbCr skin-tone density.
///
/// Used when no external landmark detector (e.g. MediaPipe) provides a face box.
pub fn detect_primary_face_heuristic(img: &RgbImage) -> Option<[u32; 4]> {
    let (w, h) = img.dimensions();
    if w < 40 || h < 40 {
        return None;
    }
    // Sample every 2px for speed
    let step = 2u32;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut skin_hits = 0usize;
    let mut sampled = 0usize;

    let mut y = 0;
    while y < h {
        let mut x = 0;
        while x < w {
            let p = img.get_pixel(x, y);
            let r = p[0] as f32;
            let g = p[1] as f32;
            let b = p[2] as f32;
            // BT.601 YCbCr
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
            let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
            if luma > 40.0 && (77.0..=127.0).contains(&cb) && (133.0..=173.0).contains(&cr) {
                skin_hits += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            sampled += 1;
            x += step;
        }
        y += step;
    }

    if sampled == 0 || (skin_hits as f64 / sampled as f64) < 0.04 {
        return None;
    }
    let bw = max_x.saturating_sub(min_x) + 1;
    let bh = max_y.saturating_sub(min_y) + 1;
    if bw < 40 || bh < 40 {
        return None;
    }
    Some([min_x, min_y, bw, bh])
}

fn clamp_box(face_box: Option<[u32; 4]>, w_img: u32, h_img: u32) -> (u32, u32, u32, u32) {
    if let Some([x, y, w, h]) = face_box {
        let x0 = x.min(w_img);
        let y0 = y.min(h_img);
        let x1 = x.saturating_add(w).min(w_img);
        let y1 = y.saturating_add(h).min(h_img);
        if x1 > x0 && y1 > y0 {
            return (x0, y0, x1, y1);
        }
    }
    (0, 0, w_img, h_img)
}

/// Assess lighting, sharpness, framing, and return `(QualityReport, face_box)`.
///
/// If `face_box` is `None`, runs the pure-Rust YCbCr heuristic detector.
pub fn assess_quality(
    img: &RgbImage,
    face_box_override: Option<[u32; 4]>,
) -> (QualityReport, Option<[u32; 4]>) {
    let (w_img, h_img) = img.dimensions();
    let img_area = (w_img as f64 * h_img as f64).max(1.0);
    let face_box = face_box_override.or_else(|| detect_primary_face_heuristic(img));
    let mut warnings = Vec::new();

    let face_area_ratio = if let Some([_, _, w, h]) = face_box {
        (w as f64 * h as f64) / img_area
    } else {
        warnings.push("No clear face detected — look directly at the camera.".to_string());
        0.0
    };

    let brightness = compute_brightness(img, face_box);
    let sharpness = compute_sharpness(img, face_box);

    if brightness < 65.0 {
        warnings.push("Lighting is too dim — turn on front/ring light.".to_string());
    } else if brightness > 215.0 {
        warnings.push("Image is overexposed — reduce direct glare.".to_string());
    }

    if sharpness < 45.0 {
        warnings.push("Image looks blurry — hold steady for a moment.".to_string());
    }

    if face_box.is_some() && face_area_ratio < 0.06 {
        warnings.push("Move closer to the camera for accurate skin analysis.".to_string());
    }

    let is_good = face_box.is_some() && warnings.is_empty();
    let report = QualityReport {
        face_detected: face_box.is_some(),
        face_box,
        brightness: round_dp(brightness, 1),
        sharpness: round_dp(sharpness, 1),
        face_area_ratio: round_dp(face_area_ratio, 3),
        is_good,
        warnings,
    };
    (report, face_box)
}

fn crop_clamped(img: &RgbImage, x0: u32, y0: u32, x1: u32, y1: u32) -> RgbImage {
    let (w_img, h_img) = img.dimensions();
    let cx0 = x0.min(w_img.saturating_sub(1));
    let cy0 = y0.min(h_img.saturating_sub(1));
    let cx1 = x1.min(w_img).max(cx0 + 1);
    let cy1 = y1.min(h_img).max(cy0 + 1);
    crop_imm(img, cx0, cy0, cx1 - cx0, cy1 - cy0).to_image()
}

/// Return full-face and anatomical sub-zone crops (`full_face`, `forehead`, `under_eye`, `lower_face`).
pub fn extract_zones(img: &RgbImage, face_box: Option<[u32; 4]>) -> HashMap<String, RgbImage> {
    let mut zones = HashMap::new();
    let (w_img, h_img) = img.dimensions();

    let Some([x, y, w, h]) = face_box else {
        zones.insert("full_face".to_string(), img.clone());
        return zones;
    };

    let pad_x = (w as f64 * 0.08) as u32;
    let pad_y = (h as f64 * 0.08) as u32;
    let fx1 = x.saturating_sub(pad_x);
    let fy1 = y.saturating_sub(pad_y);
    let fx2 = (x + w + pad_x).min(w_img);
    let fy2 = (y + h + pad_y).min(h_img);

    zones.insert("full_face".to_string(), crop_clamped(img, fx1, fy1, fx2, fy2));
    // Forehead: upper 36% of face box
    zones.insert(
        "forehead".to_string(),
        crop_clamped(
            img,
            x + (w as f64 * 0.12) as u32,
            y,
            x + (w as f64 * 0.88) as u32,
            y + (h as f64 * 0.36) as u32,
        ),
    );
    // Under-eye / mid-upper region
    zones.insert(
        "under_eye".to_string(),
        crop_clamped(
            img,
            x + (w as f64 * 0.10) as u32,
            y + (h as f64 * 0.28) as u32,
            x + (w as f64 * 0.90) as u32,
            y + (h as f64 * 0.56) as u32,
        ),
    );
    // Cheeks / lower face (acne, pores, oiliness, razor bumps)
    zones.insert(
        "lower_face".to_string(),
        crop_clamped(
            img,
            x + (w as f64 * 0.08) as u32,
            y + (h as f64 * 0.45) as u32,
            x + (w as f64 * 0.92) as u32,
            y + h,
        ),
    );
    zones
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn test_assess_quality_flags_dark_and_blurry() {
        let dark = RgbImage::from_pixel(100, 100, Rgb([20, 20, 20]));
        let (report, _) = assess_quality(&dark, Some([10, 10, 80, 80]));
        assert!(report.face_detected);
        assert!(!report.is_good);
        assert!(report.brightness < 65.0);
        assert!(report.sharpness < 45.0);
        assert!(report.warnings.iter().any(|w| w.contains("dim")));
        assert!(report.warnings.iter().any(|w| w.contains("blurry")));
    }

    #[test]
    fn test_extract_zones_dimensions() {
        let img = RgbImage::from_pixel(200, 200, Rgb([180, 140, 120]));
        let zones = extract_zones(&img, Some([50, 40, 100, 120]));
        assert!(zones.contains_key("full_face"));
        assert!(zones.contains_key("forehead"));
        assert!(zones.contains_key("under_eye"));
        assert!(zones.contains_key("lower_face"));
        assert!(zones["forehead"].height() > 30);
        assert!(zones["lower_face"].height() > 50);
    }
}
