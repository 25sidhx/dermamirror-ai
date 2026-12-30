//! Physics-based optical skin biomarkers.
//!
//! Pure-Rust port of `src/cv_biomarkers.py`:
//! - Exact D65 sRGB -> linear RGB -> XYZ -> true CIE L*a*b*
//! - Individual Typology Angle (ITA deg) and Chardon phototype tier
//! - Dichromatic Reflection Model (DRM) specular glare separation
//! - Sobel + Laplacian masked texture edge density
//! - Per-region masked statistics (`compute_region_measurements`)
//! - Full biomarker scoring (`compute_skin_biomarkers`) — NO Gray-World WB on pure skin pixels
//! - Post-scan visual overlay maps (`generate_visual_maps`) as base64 JPEG data URIs

use std::collections::HashMap;
use std::io::Cursor;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{resize, FilterType};
use image::{GrayImage, Luma, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

/// Standard sRGB D65 -> XYZ matrix (row-major).
const SRGB_TO_XYZ: [[f32; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

/// D65 reference white point.
const D65_WHITE: [f32; 3] = [0.95047, 1.00000, 1.08883];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionStats {
    pub skin_pixels: usize,
    pub cie_l: f64,
    pub cie_a: f64,
    pub cie_b: f64,
    pub lab_l_mean: f64,
    pub lab_a_mean: f64,
    pub lab_b_mean: f64,
    pub ita_deg: f64,
    pub phototype: String,
    pub glare_ratio: f64,
    pub oiliness_ratio: f64,
    pub texture_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomarkerScores {
    pub redness: f64,
    pub oiliness: f64,
    pub dark_circles: f64,
    pub wrinkles_texture: f64,
    pub pigmentation: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomarkerRawMetrics {
    pub cie_l_mean: f64,
    pub cie_a_mean: f64,
    pub cie_b_mean: f64,
    pub lab_a_mean: f64,
    pub ita_deg: f64,
    pub phototype: String,
    pub high_redness_ratio: f64,
    pub specular_shine_ratio: f64,
    pub glare_ratio: f64,
    pub under_eye_l_drop: f64,
    pub edge_density: f64,
    pub lab_l_std: f64,
    pub lab_b_std: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkinBiomarkers {
    pub scores: BiomarkerScores,
    pub raw_metrics: BiomarkerRawMetrics,
    pub condition_priors: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualMaps {
    pub original: String,
    pub zone_map: String,
    pub redness_map: String,
    pub oiliness_map: String,
    pub skin_mask_map: String,
}

#[inline]
pub fn round_dp(val: f64, dp: i32) -> f64 {
    let factor = 10_f64.powi(dp);
    (val * factor).round() / factor
}

#[inline]
fn clamp01(val: f32) -> f32 {
    val.clamp(0.0, 1.0)
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    const DELTA3: f32 = DELTA * DELTA * DELTA;
    if t > DELTA3 {
        t.max(0.0).cbrt()
    } else {
        t / (3.0 * DELTA * DELTA) + 4.0 / 29.0
    }
}

/// Convert a single sRGB pixel `[r, g, b]` in `0..=255` to true CIE `[L*, a*, b*]` (D65).
///
/// Ranges: `L*` in `[0, 100]`, `a*` in `[-128, 127]`, `b*` in `[-128, 127]`.
pub fn srgb_pixel_to_cie_lab(r: u8, g: u8, b: u8) -> [f32; 3] {
    let rl = srgb_to_linear(r as f32 / 255.0);
    let gl = srgb_to_linear(g as f32 / 255.0);
    let bl = srgb_to_linear(b as f32 / 255.0);

    let x = SRGB_TO_XYZ[0][0] * rl + SRGB_TO_XYZ[0][1] * gl + SRGB_TO_XYZ[0][2] * bl;
    let y = SRGB_TO_XYZ[1][0] * rl + SRGB_TO_XYZ[1][1] * gl + SRGB_TO_XYZ[1][2] * bl;
    let z = SRGB_TO_XYZ[2][0] * rl + SRGB_TO_XYZ[2][1] * gl + SRGB_TO_XYZ[2][2] * bl;

    let fx = lab_f(x / D65_WHITE[0]);
    let fy = lab_f(y / D65_WHITE[1]);
    let fz = lab_f(z / D65_WHITE[2]);

    let l_star = 116.0 * fy - 16.0;
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);
    [l_star, a_star, b_star]
}

/// Convert an entire sRGB image to row-major float32 CIE L*a*b* pixels.
pub fn rgb_to_cie_lab(rgb: &RgbImage) -> Vec<[f32; 3]> {
    rgb.pixels()
        .map(|p| srgb_pixel_to_cie_lab(p[0], p[1], p[2]))
        .collect()
}

/// Apply bounded Gray-World white balance normalization.
///
/// NOTE: Do NOT call this on pure skin-masked pixels in `compute_skin_biomarkers`,
/// because forcing R=G=B turns skin gray and collapses CIE a*/b* and ITA°.
pub fn apply_gray_world_wb(rgb: &RgbImage, mask: Option<&GrayImage>) -> RgbImage {
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return rgb.clone();
    }
    let use_mask = mask
        .filter(|m| m.dimensions() == (w, h) && m.pixels().any(|p| p[0] > 0));

    let (mut r_sum, mut g_sum, mut b_sum, mut count) = (0.0_f64, 0.0_f64, 0.0_f64, 0usize);
    for (idx, p) in rgb.pixels().enumerate() {
        if let Some(m) = use_mask {
            let x = (idx as u32) % w;
            let y = (idx as u32) / w;
            if m.get_pixel(x, y)[0] == 0 {
                continue;
            }
        }
        r_sum += p[0] as f64;
        g_sum += p[1] as f64;
        b_sum += p[2] as f64;
        count += 1;
    }

    if count == 0 {
        return rgb.clone();
    }
    let r_mean = r_sum / count as f64;
    let g_mean = g_sum / count as f64;
    let b_mean = b_sum / count as f64;
    let gray_mean = (r_mean + g_mean + b_mean) / 3.0;

    let scale_r = if r_mean > 1e-5 { (gray_mean / r_mean).clamp(0.75, 1.35) } else { 1.0 };
    let scale_g = if g_mean > 1e-5 { (gray_mean / g_mean).clamp(0.75, 1.35) } else { 1.0 };
    let scale_b = if b_mean > 1e-5 { (gray_mean / b_mean).clamp(0.75, 1.35) } else { 1.0 };

    let mut out = RgbImage::new(w, h);
    for (x, y, p) in rgb.enumerate_pixels() {
        let r = (p[0] as f64 * scale_r).clamp(0.0, 255.0) as u8;
        let g = (p[1] as f64 * scale_g).clamp(0.0, 255.0) as u8;
        let b = (p[2] as f64 * scale_b).clamp(0.0, 255.0) as u8;
        out.put_pixel(x, y, Rgb([r, g, b]));
    }
    out
}

/// Compute Individual Typology Angle (ITA deg) and Chardon phototype tier.
pub fn compute_ita_angle(l_mean: f64, b_mean: f64) -> (f64, &'static str) {
    let denom = if b_mean.abs() > 1e-3 {
        b_mean
    } else if b_mean >= 0.0 {
        1e-3
    } else {
        -1e-3
    };
    let ita = ((l_mean - 50.0) / denom).atan().to_degrees();
    let tier = if ita > 55.0 {
        "Very Light"
    } else if ita > 41.0 {
        "Light"
    } else if ita > 28.0 {
        "Intermediate"
    } else if ita > 10.0 {
        "Tan"
    } else if ita > -30.0 {
        "Brown"
    } else {
        "Dark"
    };
    (round_dp(ita, 2), tier)
}

fn percentile_sorted(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (q.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn percentile(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut copy = vals.to_vec();
    copy.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile_sorted(&copy, q)
}

/// Dichromatic Reflection Model (DRM) specular/diffuse separation.
///
/// Returns `(diffuse_rgb, specular_map, glare_ratio)`.
/// `specular_map` is row-major `Vec<f32>` in `[0, 1]` of length `width * height`.
pub fn separate_specular_glare(
    rgb: &RgbImage,
    skin_mask: Option<&GrayImage>,
) -> (RgbImage, Vec<f32>, f64) {
    let (w, h) = rgb.dimensions();
    let total = (w as usize) * (h as usize);
    if total == 0 {
        return (rgb.clone(), Vec::new(), 0.0);
    }

    let valid_mask = skin_mask
        .filter(|m| m.dimensions() == (w, h) && m.pixels().any(|p| p[0] > 0));

    let v_thresh: f32 = if let Some(m) = valid_mask {
        let mut v_skin = Vec::with_capacity(total);
        for (x, y, p) in rgb.enumerate_pixels() {
            if m.get_pixel(x, y)[0] > 0 {
                let r = p[0] as f32 / 255.0;
                let g = p[1] as f32 / 255.0;
                let b = p[2] as f32 / 255.0;
                v_skin.push(r.max(g).max(b));
            }
        }
        v_skin.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        percentile_sorted(&v_skin, 85.0).clamp(0.55, 0.88)
    } else {
        0.72
    };

    let denom_v = (1.0 - v_thresh).max(1e-3);
    let mut diffuse = RgbImage::new(w, h);
    let mut spec_map = vec![0.0_f32; total];
    let mut glare_count = 0usize;
    let mut skin_count = 0usize;

    for (x, y, p) in rgb.enumerate_pixels() {
        let r = p[0] as f32 / 255.0;
        let g = p[1] as f32 / 255.0;
        let b = p[2] as f32 / 255.0;

        let c_min = r.min(g).min(b);
        let c_max = r.max(g).max(b);
        let sat = (c_max - c_min) / c_max.max(1e-4);

        let spec_strength = clamp01((c_max - v_thresh) / denom_v);
        let achromatic = clamp01((0.38 - sat) / 0.30);
        let spec = spec_strength * achromatic;

        let idx = (y as usize) * (w as usize) + (x as usize);
        spec_map[idx] = spec;

        let m_s = c_min * spec * 0.65;
        let d_denom = (1.0 - spec * 0.35).max(0.65);
        let dr = clamp01((r - m_s) / d_denom);
        let dg = clamp01((g - m_s) / d_denom);
        let db = clamp01((b - m_s) / d_denom);
        diffuse.put_pixel(
            x,
            y,
            Rgb([
                (dr * 255.0) as u8,
                (dg * 255.0) as u8,
                (db * 255.0) as u8,
            ]),
        );

        let in_region = valid_mask
            .map(|m| m.get_pixel(x, y)[0] > 0)
            .unwrap_or(true);
        if in_region {
            skin_count += 1;
            if spec > 0.25 {
                glare_count += 1;
            }
        }
    }

    let glare_ratio = if skin_count > 0 {
        glare_count as f64 / skin_count as f64
    } else {
        0.0
    };
    (diffuse, spec_map, round_dp(glare_ratio, 4))
}

#[inline]
fn sample_clamped_f32(buf: &[f32], w: usize, h: usize, x: isize, y: isize) -> f32 {
    let cx = x.clamp(0, (w as isize) - 1) as usize;
    let cy = y.clamp(0, (h as isize) - 1) as usize;
    buf[cy * w + cx]
}

fn gaussian_blur_3x3(gray: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; w * h];
    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let sum = sample_clamped_f32(gray, w, h, xi - 1, yi - 1)
                + 2.0 * sample_clamped_f32(gray, w, h, xi, yi - 1)
                + sample_clamped_f32(gray, w, h, xi + 1, yi - 1)
                + 2.0 * sample_clamped_f32(gray, w, h, xi - 1, yi)
                + 4.0 * sample_clamped_f32(gray, w, h, xi, yi)
                + 2.0 * sample_clamped_f32(gray, w, h, xi + 1, yi)
                + sample_clamped_f32(gray, w, h, xi - 1, yi + 1)
                + 2.0 * sample_clamped_f32(gray, w, h, xi, yi + 1)
                + sample_clamped_f32(gray, w, h, xi + 1, yi + 1);
            out[y * w + x] = sum / 16.0;
        }
    }
    out
}

/// Resolution-normalized Sobel + Laplacian high-frequency edge density on masked skin.
pub fn texture_edge_density(rgb: &RgbImage, mask: Option<&GrayImage>) -> f64 {
    let (w0, h0) = rgb.dimensions();
    if w0 == 0 || h0 == 0 {
        return 0.0;
    }
    let size = 160u32;
    let s = size as usize;
    let resized = resize(rgb, size, size, FilterType::Triangle);

    let mut gray = Vec::with_capacity(s * s);
    for p in resized.pixels() {
        gray.push(0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32);
    }
    let blurred = gaussian_blur_3x3(&gray, s, s);

    let m_res = mask
        .filter(|m| m.dimensions() == (w0, h0))
        .map(|m| resize(m, size, size, FilterType::Nearest));

    let use_mask = m_res
        .as_ref()
        .map(|m| m.pixels().filter(|p| p[0] > 0).count() > 30)
        .unwrap_or(false);

    let mut edge_hits = 0usize;
    let mut lap_sum = 0.0_f64;
    let mut count = 0usize;

    for y in 0..s {
        let yi = y as isize;
        for x in 0..s {
            if use_mask {
                if let Some(ref m) = m_res {
                    if m.get_pixel(x as u32, y as u32)[0] == 0 {
                        continue;
                    }
                }
            }
            let xi = x as isize;
            let tl = sample_clamped_f32(&blurred, s, s, xi - 1, yi - 1);
            let tc = sample_clamped_f32(&blurred, s, s, xi, yi - 1);
            let tr = sample_clamped_f32(&blurred, s, s, xi + 1, yi - 1);
            let ml = sample_clamped_f32(&blurred, s, s, xi - 1, yi);
            let mc = sample_clamped_f32(&blurred, s, s, xi, yi);
            let mr = sample_clamped_f32(&blurred, s, s, xi + 1, yi);
            let bl = sample_clamped_f32(&blurred, s, s, xi - 1, yi + 1);
            let bc = sample_clamped_f32(&blurred, s, s, xi, yi + 1);
            let br = sample_clamped_f32(&blurred, s, s, xi + 1, yi + 1);

            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let grad_mag = (gx * gx + gy * gy).sqrt();
            if grad_mag > 24.0 {
                edge_hits += 1;
            }

            let lap = (tc + ml + mr + bc - 4.0 * mc).abs();
            lap_sum += lap as f64;
            count += 1;
        }
    }

    if count == 0 {
        return 0.0;
    }
    let edge_ratio = edge_hits as f32 / count as f32;
    let lap_mean = (lap_sum / count as f64) as f32;
    let score = 0.65 * clamp01((edge_ratio - 0.06) / 0.34) + 0.35 * clamp01((lap_mean - 6.0) / 22.0);
    clamp01(score) as f64
}

fn masked_lab_channel(
    cie: &[[f32; 3]],
    w: u32,
    h: u32,
    channel: usize,
    mask: Option<&GrayImage>,
) -> Vec<f32> {
    if let Some(m) = mask.filter(|m| m.dimensions() == (w, h)) {
        let mut vals = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if m.get_pixel(x, y)[0] > 0 {
                    vals.push(cie[(y as usize) * (w as usize) + (x as usize)][channel]);
                }
            }
        }
        if !vals.is_empty() {
            return vals;
        }
    }
    cie.iter().map(|px| px[channel]).collect()
}

fn masked_f32(vals: &[f32], w: u32, h: u32, mask: Option<&GrayImage>) -> Vec<f32> {
    if let Some(m) = mask.filter(|m| m.dimensions() == (w, h)) {
        let mut out = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if m.get_pixel(x, y)[0] > 0 {
                    out.push(vals[(y as usize) * (w as usize) + (x as usize)]);
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    vals.to_vec()
}

fn mean_f32(vals: &[f32]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().map(|&v| v as f64).sum::<f64>() / vals.len() as f64
}

fn std_f32(vals: &[f32], mean: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let var = vals
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / vals.len() as f64;
    var.sqrt()
}

fn zone_cie_stats(rgb: &RgbImage, mask: Option<&GrayImage>) -> RegionStats {
    let (w, h) = rgb.dimensions();
    let (diffuse, spec_map, glare_ratio) = separate_specular_glare(rgb, mask);
    let cie = rgb_to_cie_lab(&diffuse);

    let l_vals = masked_lab_channel(&cie, w, h, 0, mask);
    let a_vals = masked_lab_channel(&cie, w, h, 1, mask);
    let b_vals = masked_lab_channel(&cie, w, h, 2, mask);
    let spec_vals = masked_f32(&spec_map, w, h, mask);

    let l_mean = mean_f32(&l_vals);
    let a_mean = mean_f32(&a_vals);
    let b_mean = mean_f32(&b_vals);
    let (ita_deg, phototype) = compute_ita_angle(l_mean, b_mean);

    let shine = if spec_vals.is_empty() {
        0.0
    } else {
        spec_vals.iter().filter(|&&v| v > 0.22).count() as f64 / spec_vals.len() as f64
    };

    let l_r = round_dp(l_mean, 2);
    let a_r = round_dp(a_mean, 2);
    let b_r = round_dp(b_mean, 2);

    RegionStats {
        skin_pixels: l_vals.len(),
        cie_l: l_r,
        cie_a: a_r,
        cie_b: b_r,
        lab_l_mean: l_r,
        lab_a_mean: a_r,
        lab_b_mean: b_r,
        ita_deg,
        phototype: phototype.to_string(),
        glare_ratio,
        oiliness_ratio: round_dp(shine, 4),
        texture_score: round_dp(texture_edge_density(&diffuse, mask), 4),
    }
}

/// Compute per-region masked true CIE L*a*b*, ITA deg, glare, and texture.
pub fn compute_region_measurements(
    zones: &HashMap<String, RgbImage>,
    zone_masks: Option<&HashMap<String, GrayImage>>,
) -> HashMap<String, RegionStats> {
    let mut region_stats = HashMap::new();
    for zname in ["forehead", "under_eye", "left_cheek", "right_cheek", "lower_face"] {
        if let Some(img) = zones.get(zname) {
            if img.width() == 0 || img.height() == 0 {
                continue;
            }
            let mask = zone_masks.and_then(|zm| zm.get(zname));
            region_stats.insert(zname.to_string(), zone_cie_stats(img, mask));
        }
    }
    region_stats
}

/// Compute normalized `[0, 1]` optical skin biomarkers using true CIE L*a*b*.
///
/// Explicitly does NOT apply Gray-World white balance on pure skin pixels
/// (that forces R=G=B and collapses CIE a*/b* to ~0, ruining ITA°).
/// Only Dichromatic Reflection Model specular glare separation is applied before colorimetry.
pub fn compute_skin_biomarkers(
    zones: &HashMap<String, RgbImage>,
    zone_masks: Option<&HashMap<String, GrayImage>>,
) -> SkinBiomarkers {
    let full_key = if zones.contains_key("full_face") {
        "full_face"
    } else {
        zones
            .keys()
            .next()
            .map(|s| s.as_str())
            .unwrap_or("full_face")
    };

    let full_img = match zones.get(full_key) {
        Some(img) if img.width() > 0 && img.height() > 0 => img,
        _ => {
            return SkinBiomarkers {
                scores: BiomarkerScores {
                    redness: 0.0,
                    oiliness: 0.0,
                    dark_circles: 0.0,
                    wrinkles_texture: 0.0,
                    pigmentation: 0.0,
                },
                raw_metrics: BiomarkerRawMetrics {
                    cie_l_mean: 0.0,
                    cie_a_mean: 0.0,
                    cie_b_mean: 0.0,
                    lab_a_mean: 0.0,
                    ita_deg: 0.0,
                    phototype: "Intermediate".to_string(),
                    high_redness_ratio: 0.0,
                    specular_shine_ratio: 0.0,
                    glare_ratio: 0.0,
                    under_eye_l_drop: 0.0,
                    edge_density: 0.0,
                    lab_l_std: 0.0,
                    lab_b_std: 0.0,
                },
                condition_priors: HashMap::new(),
            };
        }
    };

    let full_mask = zone_masks.and_then(|zm| zm.get(full_key));
    let (full_diff, full_spec, full_glare) = separate_specular_glare(full_img, full_mask);
    let cie_full = rgb_to_cie_lab(&full_diff);

    let mut diff_zones: HashMap<&str, RgbImage> = HashMap::new();
    let mut cie_zones: HashMap<&str, Vec<[f32; 3]>> = HashMap::new();
    let mut zone_dims: HashMap<&str, (u32, u32)> = HashMap::new();

    zone_dims.insert("full_face", full_diff.dimensions());
    diff_zones.insert("full_face", full_diff);
    cie_zones.insert("full_face", cie_full);

    for zname in ["forehead", "under_eye", "lower_face"] {
        if let Some(z_img) = zones.get(zname) {
            if z_img.width() > 0 && z_img.height() > 0 {
                let z_mask = zone_masks.and_then(|zm| zm.get(zname));
                let (z_diff, _, _) = separate_specular_glare(z_img, z_mask);
                let z_cie = rgb_to_cie_lab(&z_diff);
                zone_dims.insert(zname, z_diff.dimensions());
                diff_zones.insert(zname, z_diff);
                cie_zones.insert(zname, z_cie);
            }
        }
    }

    // Full-face ITA phototype
    let (fw, fh) = zone_dims["full_face"];
    let l_full = masked_lab_channel(&cie_zones["full_face"], fw, fh, 0, full_mask);
    let b_full = masked_lab_channel(&cie_zones["full_face"], fw, fh, 2, full_mask);
    let l_full_mean = mean_f32(&l_full);
    let b_full_mean = mean_f32(&b_full);
    let (ita_deg, phototype) = compute_ita_angle(l_full_mean, b_full_mean);

    // 1. Redness (true CIE a*: neutral=0, skin typically 4..28; >18 elevated erythema)
    let red_key = if cie_zones.contains_key("lower_face") {
        "lower_face"
    } else {
        "full_face"
    };
    let (rw, rh) = zone_dims[red_key];
    let red_mask = zone_masks.and_then(|zm| zm.get(red_key));
    let a_ch = masked_lab_channel(&cie_zones[red_key], rw, rh, 1, red_mask);
    let a_mean = mean_f32(&a_ch);
    let mut a_sorted = a_ch.clone();
    a_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let a_med = percentile_sorted(&a_sorted, 50.0) as f64;
    let a_p90 = percentile_sorted(&a_sorted, 90.0) as f64;
    let a_thresh = 16.0_f64.max(a_med + 5.0);
    let high_a_ratio = if a_ch.is_empty() {
        0.0
    } else {
        a_ch.iter().filter(|&&v| (v as f64) > a_thresh).count() as f64 / a_ch.len() as f64
    };
    let lesion_excess = (a_p90 - a_med).max(0.0);
    let redness_score = clamp01(
        0.35 * clamp01(((a_mean - 8.0) / 18.0) as f32)
            + 0.40 * clamp01((high_a_ratio / 0.35) as f32)
            + 0.25 * clamp01(((lesion_excess - 2.5) / 10.0) as f32),
    ) as f64;

    // 2. Oiliness (DRM specular intensity on pure skin pixels, excluding harsh blown-out glare)
    let spec_vals = masked_f32(&full_spec, fw, fh, full_mask);
    let shine_ratio = if spec_vals.is_empty() {
        0.0
    } else {
        spec_vals
            .iter()
            .filter(|&&v| v > 0.20 && v < 0.92)
            .count() as f64
            / spec_vals.len() as f64
    };
    let spec_p90 = percentile(&spec_vals, 90.0) as f64;
    let oiliness_score = clamp01(
        0.70 * clamp01((shine_ratio / 0.20) as f32)
            + 0.30 * clamp01(((spec_p90 - 0.12) / 0.55) as f32),
    ) as f64;

    // 3. Dark Circles (true CIE L* drop under-eye relative to cheek baseline)
    let (l_drop, dark_circles_score) =
        if cie_zones.contains_key("under_eye") && cie_zones.contains_key("lower_face") {
            let (uw, uh) = zone_dims["under_eye"];
            let (lw, lh) = zone_dims["lower_face"];
            let ue_mask = zone_masks.and_then(|zm| zm.get("under_eye"));
            let lf_mask = zone_masks.and_then(|zm| zm.get("lower_face"));
            let l_under = mean_f32(&masked_lab_channel(&cie_zones["under_eye"], uw, uh, 0, ue_mask));
            let l_cheek = mean_f32(&masked_lab_channel(&cie_zones["lower_face"], lw, lh, 0, lf_mask));
            let drop = (l_cheek - l_under).max(0.0);
            (drop, clamp01((drop / 15.0) as f32) as f64)
        } else {
            let full_cie = &cie_zones["full_face"];
            let y_e1 = (fh as f64 * 0.30) as u32;
            let y_e2 = (fh as f64 * 0.50) as u32;
            let y_c1 = (fh as f64 * 0.55) as u32;
            let y_c2 = (fh as f64 * 0.80) as u32;

            let (mut e_sum, mut e_cnt) = (0.0_f64, 0usize);
            for y in y_e1..y_e2.min(fh) {
                for x in 0..fw {
                    e_sum += full_cie[(y * fw + x) as usize][0] as f64;
                    e_cnt += 1;
                }
            }
            let (mut c_sum, mut c_cnt) = (0.0_f64, 0usize);
            for y in y_c1..y_c2.min(fh) {
                for x in 0..fw {
                    c_sum += full_cie[(y * fw + x) as usize][0] as f64;
                    c_cnt += 1;
                }
            }
            let l_under = if e_cnt > 0 { e_sum / e_cnt as f64 } else { l_full_mean };
            let l_cheek = if c_cnt > 0 { c_sum / c_cnt as f64 } else { l_under };
            let drop = (l_cheek - l_under).max(0.0);
            (drop, clamp01(0.5 * clamp01((drop / 18.0) as f32)) as f64)
        };

    // 4. Wrinkles / Texture (masked Sobel/Laplacian high-frequency edge density)
    let mut texture_parts = Vec::new();
    if let Some(fh_img) = diff_zones.get("forehead") {
        let m = zone_masks.and_then(|zm| zm.get("forehead"));
        texture_parts.push(texture_edge_density(fh_img, m));
    }
    if let Some(ue_img) = diff_zones.get("under_eye") {
        let m = zone_masks.and_then(|zm| zm.get("under_eye"));
        texture_parts.push(texture_edge_density(ue_img, m));
    }
    if texture_parts.is_empty() {
        texture_parts.push(texture_edge_density(&diff_zones["full_face"], full_mask));
    }
    let wrinkles_texture_score =
        clamp01((texture_parts.iter().sum::<f64>() / texture_parts.len() as f64) as f32) as f64;

    // 5. Pigmentation (true CIE L* and b* spatial std-dev on glare-free pure skin)
    let l_std = std_f32(&l_full, l_full_mean);
    let b_std = std_f32(&b_full, b_full_mean);
    let pigmentation_score = clamp01(
        0.60 * clamp01(((l_std - 6.0) / 14.0) as f32)
            + 0.40 * clamp01(((b_std - 3.0) / 10.0) as f32),
    ) as f64;

    let scores = BiomarkerScores {
        redness: round_dp(redness_score, 4),
        oiliness: round_dp(oiliness_score, 4),
        dark_circles: round_dp(dark_circles_score, 4),
        wrinkles_texture: round_dp(wrinkles_texture_score, 4),
        pigmentation: round_dp(pigmentation_score, 4),
    };

    let raw_metrics = BiomarkerRawMetrics {
        cie_l_mean: round_dp(l_full_mean, 2),
        cie_a_mean: round_dp(a_mean, 2),
        cie_b_mean: round_dp(b_full_mean, 2),
        lab_a_mean: round_dp(a_mean, 2),
        ita_deg,
        phototype: phototype.to_string(),
        high_redness_ratio: round_dp(high_a_ratio, 4),
        specular_shine_ratio: round_dp(shine_ratio, 4),
        glare_ratio: full_glare,
        under_eye_l_drop: round_dp(l_drop, 2),
        edge_density: round_dp(wrinkles_texture_score, 4),
        lab_l_std: round_dp(l_std, 2),
        lab_b_std: round_dp(b_std, 2),
    };

    let mut condition_priors = HashMap::new();
    condition_priors.insert("FACE REDNESS".to_string(), round_dp(redness_score, 4));
    condition_priors.insert(
        "HORMONAL ACNE".to_string(),
        round_dp(0.85 * redness_score + 0.15 * wrinkles_texture_score, 4),
    );
    condition_priors.insert("OILY SKIN".to_string(), round_dp(oiliness_score, 4));
    condition_priors.insert(
        "LARGE PORES ON FACE".to_string(),
        round_dp(0.70 * oiliness_score + 0.30 * wrinkles_texture_score, 4),
    );
    condition_priors.insert(
        "DARK CIRCLES ON FACE".to_string(),
        round_dp(dark_circles_score, 4),
    );
    condition_priors.insert(
        "EYE BAGS".to_string(),
        round_dp(0.80 * dark_circles_score + 0.20 * wrinkles_texture_score, 4),
    );
    condition_priors.insert(
        "FOREHEAD WRINKLES".to_string(),
        round_dp(wrinkles_texture_score, 4),
    );
    condition_priors.insert(
        "UNDER-EYE WRINKLES".to_string(),
        round_dp(0.80 * wrinkles_texture_score + 0.20 * dark_circles_score, 4),
    );
    condition_priors.insert(
        "ROUGH TEXTURE ON FACE".to_string(),
        round_dp(0.75 * wrinkles_texture_score + 0.25 * pigmentation_score, 4),
    );
    condition_priors.insert(
        "DARK SPOTS ON FACE".to_string(),
        round_dp(pigmentation_score, 4),
    );
    condition_priors.insert(
        "DULL SKIN".to_string(),
        round_dp(0.65 * pigmentation_score + 0.35 * (1.0 - oiliness_score) * 0.5, 4),
    );

    SkinBiomarkers {
        scores,
        raw_metrics,
        condition_priors,
    }
}

fn rgb_to_jpeg_data_uri(img: &RgbImage, quality: u8) -> String {
    let mut buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(Cursor::new(&mut buf), quality);
    if encoder.encode_image(img).is_err() {
        return String::new();
    }
    let b64 = BASE64_STANDARD.encode(&buf);
    format!("data:image/jpeg;base64,{b64}")
}

fn fill_polygon_mask(mask: &mut GrayImage, pts: &[[f32; 2]]) {
    if pts.len() < 3 {
        return;
    }
    let (w, h) = mask.dimensions();
    let min_y = pts
        .iter()
        .map(|p| p[1])
        .fold(f32::INFINITY, f32::min)
        .floor()
        .max(0.0) as u32;
    let max_y = pts
        .iter()
        .map(|p| p[1])
        .fold(f32::NEG_INFINITY, f32::max)
        .ceil()
        .min((h as f32) - 1.0) as u32;

    let mut nodes = Vec::with_capacity(pts.len());
    for y in min_y..=max_y {
        let yf = y as f32 + 0.5;
        nodes.clear();
        let mut j = pts.len() - 1;
        for i in 0..pts.len() {
            let yi = pts[i][1];
            let yj = pts[j][1];
            if (yi < yf && yj >= yf) || (yj < yf && yi >= yf) {
                let x = pts[i][0] + (yf - yi) / (yj - yi) * (pts[j][0] - pts[i][0]);
                nodes.push(x);
            }
            j = i;
        }
        nodes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        for pair in nodes.chunks_exact(2) {
            let x0 = pair[0].floor().max(0.0) as u32;
            let x1 = pair[1].ceil().min((w as f32) - 1.0) as u32;
            for x in x0..=x1 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }
}

fn draw_line_thick(img: &mut RgbImage, p0: [f32; 2], p1: [f32; 2], color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let steps = dx.abs().max(dy.abs()).ceil() as i32;
    if steps == 0 {
        return;
    }
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = (p0[0] + dx * t).round() as i32;
        let cy = (p0[1] + dy * t).round() as i32;
        for oy in -1..=0 {
            for ox in -1..=0 {
                let px = cx + ox;
                let py = cy + oy;
                if px >= 0 && py >= 0 && (px as u32) < w && (py as u32) < h {
                    img.put_pixel(px as u32, py as u32, color);
                }
            }
        }
    }
}

fn draw_closed_polyline(img: &mut RgbImage, pts: &[[f32; 2]], color: Rgb<u8>) {
    if pts.len() < 3 {
        return;
    }
    for i in 0..pts.len() {
        let p0 = pts[i];
        let p1 = pts[(i + 1) % pts.len()];
        draw_line_thick(img, p0, p1, color);
    }
}

/// Fast separable Gaussian blur approximating OpenCV `(9, 9)` kernel.
fn gaussian_blur_9x9(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    const KERNEL: [f32; 9] = [
        0.028532, 0.067234, 0.124009, 0.179044, 0.20236, 0.179044, 0.124009, 0.067234, 0.028532,
    ];
    let mut tmp = vec![0.0_f32; w * h];
    let mut out = vec![0.0_f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for k in 0..9 {
                let sx = (x as isize + k as isize - 4).clamp(0, w as isize - 1) as usize;
                acc += data[y * w + sx] * KERNEL[k];
            }
            tmp[y * w + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for k in 0..9 {
                let sy = (y as isize + k as isize - 4).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * KERNEL[k];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Generate post-scan visual overlay maps (original, zone_map, redness_map, oiliness_map, skin_mask_map)
/// as base64 JPEG data URIs.
pub fn generate_visual_maps(
    img: &RgbImage,
    overlay_polygons: Option<&HashMap<String, Vec<[f32; 2]>>>,
    semantic_skin_mask: Option<&GrayImage>,
    max_width: u32,
) -> VisualMaps {
    let (w0, h0) = img.dimensions();
    let scale = (max_width as f32 / w0.max(1) as f32).min(1.0);
    let w_s = ((w0 as f32 * scale) as u32).max(1);
    let h_s = ((h0 as f32 * scale) as u32).max(1);
    let rgb = resize(img, w_s, h_s, FilterType::Triangle);

    // Build skin mask from semantic parser (preferred) intersected with face_oval
    let mut skin_mask = GrayImage::from_pixel(w_s, h_s, Luma([255]));
    if let Some(polys) = overlay_polygons {
        if let Some(oval) = polys.get("face_oval") {
            if oval.len() >= 3 {
                let mut oval_mask = GrayImage::from_pixel(w_s, h_s, Luma([0]));
                let scaled: Vec<[f32; 2]> =
                    oval.iter().map(|p| [p[0] * scale, p[1] * scale]).collect();
                fill_polygon_mask(&mut oval_mask, &scaled);
                skin_mask = oval_mask;
            }
        }
    }

    if let Some(sem) = semantic_skin_mask {
        if sem.width() > 0 && sem.height() > 0 {
            let sem_s = resize(sem, w_s, h_s, FilterType::Nearest);
            let mut inter = GrayImage::from_pixel(w_s, h_s, Luma([0]));
            let mut nz = 0usize;
            for y in 0..h_s {
                for x in 0..w_s {
                    if skin_mask.get_pixel(x, y)[0] > 0 && sem_s.get_pixel(x, y)[0] > 0 {
                        inter.put_pixel(x, y, Luma([255]));
                        nz += 1;
                    }
                }
            }
            if nz >= 80 {
                skin_mask = inter;
            }
        }
    }

    // Separate specular glare directly from sRGB image (preserving true skin chrominance)
    let (diff_rgb, spec_map, _) = separate_specular_glare(&rgb, Some(&skin_mask));

    // 1. Zone Map
    let mut zone_vis = rgb.clone();
    if let Some(polys) = overlay_polygons {
        // Palette matched to Python BGR -> RGB
        let palette: [(&str, Rgb<u8>); 6] = [
            ("face_oval", Rgb([56, 189, 248])),
            ("forehead", Rgb([129, 140, 248])),
            ("left_under_eye", Rgb([251, 191, 36])),
            ("right_under_eye", Rgb([251, 191, 36])),
            ("left_cheek", Rgb([52, 211, 153])),
            ("right_cheek", Rgb([52, 211, 153])),
        ];
        for (name, color) in palette {
            if let Some(raw_pts) = polys.get(name) {
                if raw_pts.len() >= 3 {
                    let scaled: Vec<[f32; 2]> = raw_pts
                        .iter()
                        .map(|p| [p[0] * scale, p[1] * scale])
                        .collect();
                    draw_closed_polyline(&mut zone_vis, &scaled, color);
                }
            }
        }
    }

    // 2. Redness / Erythema Overlay (true CIE a* excess on glare-free diffuse skin)
    let cie = rgb_to_cie_lab(&diff_rgb);
    let mut skin_a = Vec::new();
    for y in 0..h_s {
        for x in 0..w_s {
            if skin_mask.get_pixel(x, y)[0] > 0 {
                skin_a.push(cie[(y * w_s + x) as usize][1]);
            }
        }
    }
    let med_a = if skin_a.is_empty() {
        10.0_f32
    } else {
        percentile(&skin_a, 50.0)
    };
    let excess_raw: Vec<f32> = cie
        .iter()
        .map(|px| clamp01((px[1] - (med_a + 2.0)) / 10.0))
        .collect();
    let excess_blur = gaussian_blur_9x9(&excess_raw, w_s as usize, h_s as usize);

    let mut red_vis = RgbImage::new(w_s, h_s);
    for y in 0..h_s {
        for x in 0..w_s {
            let p = rgb.get_pixel(x, y);
            let idx = (y * w_s + x) as usize;
            let ex = if skin_mask.get_pixel(x, y)[0] > 0 {
                excess_blur[idx]
            } else {
                0.0
            };
            let alpha = ex * 0.62;
            let r = (p[0] as f32 * (1.0 - alpha) + 255.0 * alpha).clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * (1.0 - alpha) + 65.0 * alpha).clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * (1.0 - alpha)).clamp(0.0, 255.0) as u8;
            red_vis.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    // 3. Oiliness / Specular Reflection Overlay (DRM specular map)
    let spec_clamped: Vec<f32> = spec_map.iter().map(|&v| clamp01(v)).collect();
    let shine_blur = gaussian_blur_9x9(&spec_clamped, w_s as usize, h_s as usize);

    let mut oil_vis = RgbImage::new(w_s, h_s);
    for y in 0..h_s {
        for x in 0..w_s {
            let p = rgb.get_pixel(x, y);
            let idx = (y * w_s + x) as usize;
            let sh = if skin_mask.get_pixel(x, y)[0] > 0 {
                shine_blur[idx]
            } else {
                0.0
            };
            let alpha = sh * 0.68;
            let r = (p[0] as f32 * (1.0 - alpha)).clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * (1.0 - alpha) + 220.0 * alpha).clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * (1.0 - alpha) + 255.0 * alpha).clamp(0.0, 255.0) as u8;
            oil_vis.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    // 4. Semantic Skin Mask preview (emerald highlight over pure skin only)
    let mut mask_vis = RgbImage::new(w_s, h_s);
    for y in 0..h_s {
        for x in 0..w_s {
            let p = rgb.get_pixel(x, y);
            let alpha = if skin_mask.get_pixel(x, y)[0] > 0 {
                0.30_f32
            } else {
                0.0
            };
            let r = (p[0] as f32 * (1.0 - alpha)).clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * (1.0 - alpha) + 210.0 * alpha).clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * (1.0 - alpha) + 110.0 * alpha).clamp(0.0, 255.0) as u8;
            mask_vis.put_pixel(x, y, Rgb([r, g, b]));
        }
    }

    VisualMaps {
        original: rgb_to_jpeg_data_uri(&rgb, 82),
        zone_map: rgb_to_jpeg_data_uri(&zone_vis, 82),
        redness_map: rgb_to_jpeg_data_uri(&red_vis, 82),
        oiliness_map: rgb_to_jpeg_data_uri(&oil_vis, 82),
        skin_mask_map: rgb_to_jpeg_data_uri(&mask_vis, 82),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_srgb_to_cie_lab_reference_colors() {
        // Pure white D65 -> L* = 100, a* = 0, b* = 0
        let white = srgb_pixel_to_cie_lab(255, 255, 255);
        assert!((white[0] - 100.0).abs() < 0.05, "white L*={}", white[0]);
        assert!(white[1].abs() < 0.05, "white a*={}", white[1]);
        assert!(white[2].abs() < 0.05, "white b*={}", white[2]);

        // Pure black -> L* = 0, a* = 0, b* = 0
        let black = srgb_pixel_to_cie_lab(0, 0, 0);
        assert!(black[0].abs() < 0.05);
        assert!(black[1].abs() < 0.05);
        assert!(black[2].abs() < 0.05);

        // Pure red -> high positive a*
        let red = srgb_pixel_to_cie_lab(255, 0, 0);
        assert!((red[0] - 53.24).abs() < 0.5, "red L*={}", red[0]);
        assert!((red[1] - 80.09).abs() < 0.5, "red a*={}", red[1]);
        assert!((red[2] - 67.20).abs() < 0.5, "red b*={}", red[2]);
    }

    #[test]
    fn test_compute_ita_angle_tiers() {
        assert_eq!(compute_ita_angle(75.0, 12.0).1, "Very Light");
        assert_eq!(compute_ita_angle(65.0, 15.0).1, "Light");
        assert_eq!(compute_ita_angle(60.0, 15.0).1, "Intermediate");
        assert_eq!(compute_ita_angle(55.0, 15.0).1, "Tan");
        assert_eq!(compute_ita_angle(45.0, 15.0).1, "Brown");
        assert_eq!(compute_ita_angle(30.0, 15.0).1, "Dark");
    }

    #[test]
    fn test_separate_specular_glare_suppresses_bright_achromatic_spot() {
        let mut img = RgbImage::from_pixel(20, 20, Rgb([190, 140, 115]));
        // Add a bright achromatic specular highlight patch
        for y in 8..12 {
            for x in 8..12 {
                img.put_pixel(x, y, Rgb([250, 248, 245]));
            }
        }
        let (diffuse, spec_map, glare_ratio) = separate_specular_glare(&img, None);
        assert!(glare_ratio > 0.0, "expected positive glare_ratio");
        let center_spec = spec_map[10 * 20 + 10];
        let skin_spec = spec_map[0];
        assert!(center_spec > 0.5, "highlight spec={center_spec}");
        assert!(skin_spec < 0.05, "matte skin spec={skin_spec}");
        // Diffuse highlight pixel must be darker than the raw specular pixel
        assert!(diffuse.get_pixel(10, 10)[0] < img.get_pixel(10, 10)[0]);
    }

    #[test]
    fn test_compute_skin_biomarkers_preserves_skin_chrominance() {
        // Warm skin patch — without Gray-World WB, a* and b* MUST remain distinctly positive!
        let skin = RgbImage::from_pixel(64, 64, Rgb([205, 150, 120]));
        let mut zones = HashMap::new();
        zones.insert("full_face".to_string(), skin);

        let bio = compute_skin_biomarkers(&zones, None);
        assert!(
            bio.raw_metrics.cie_a_mean > 10.0,
            "expected preserved CIE a* > 10, got {}",
            bio.raw_metrics.cie_a_mean
        );
        assert!(
            bio.raw_metrics.cie_b_mean > 10.0,
            "expected preserved CIE b* > 10, got {}",
            bio.raw_metrics.cie_b_mean
        );
        assert!(bio.condition_priors.contains_key("FACE REDNESS"));
    }

    #[test]
    fn test_generate_visual_maps_returns_jpeg_data_uris() {
        let skin = RgbImage::from_pixel(80, 80, Rgb([198, 148, 122]));
        let maps = generate_visual_maps(&skin, None, None, 120);
        for uri in [
            &maps.original,
            &maps.zone_map,
            &maps.redness_map,
            &maps.oiliness_map,
            &maps.skin_mask_map,
        ] {
            assert!(uri.starts_with("data:image/jpeg;base64,"));
            assert!(uri.len() > 100);
        }
    }
}
