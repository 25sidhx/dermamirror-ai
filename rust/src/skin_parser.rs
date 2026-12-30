//! Semantic 19-class face parsing using SegFormer-B0 ONNX.
//!
//! Separates pure facial skin from hair, eyeglasses, eyebrows, eyes, lips, hat,
//! clothing, and background so biomarker analysis is not contaminated by
//! non-skin pixels.
//!
//! Class indices (CelebAMask-HQ / yakhyo/face-parsing):
//!   0: background   1: skin        2: l_brow     3: r_brow     4: l_eye
//!   5: r_eye        6: eye_g       7: l_ear      8: r_ear      9: ear_r
//!  10: nose        11: mouth      12: u_lip     13: l_lip     14: neck
//!  15: neck_l      16: cloth      17: hair      18: hat

use std::path::Path;
use std::sync::Mutex;

use image::imageops::FilterType;
use image::DynamicImage;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

use crate::model_engine::build_session;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DEFAULT_INPUT_SIZE: usize = 512;

/// Pure facial skin classes (skin + nose bridge/tip).
const SKIN_CLASS_FACE: u8 = 1;
const SKIN_CLASS_NOSE: u8 = 10;
const GLASSES_CLASS: u8 = 6;
const HAIR_CLASS: u8 = 17;

fn round4(v: f32) -> f32 {
    (v * 10000.0).round() / 10000.0
}

/// Output of semantic face parsing resized back to original image dimensions.
#[derive(Debug, Clone)]
pub struct SkinParseResult {
    pub skin_mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub skin_coverage: f32,
    pub hair_coverage: f32,
    pub glasses_detected: bool,
}

/// Runs SegFormer-B0 ONNX face parsing to produce clean binary skin masks.
pub struct SkinParserEngine {
    session: Mutex<Session>,
    provider: String,
    input_name: String,
    input_size: usize,
}

impl SkinParserEngine {
    /// Load `segformer_b0_face_parsing.onnx` from `model_path`.
    pub fn load(model_path: &Path) -> Result<Self, String> {
        if !model_path.exists() {
            return Err(format!(
                "Face parsing ONNX model not found at '{}'.",
                model_path.display()
            ));
        }

        let (mut session, provider) = build_session(model_path)?;
        let input_name = session
            .inputs()
            .first()
            .map(|inp| inp.name().to_string())
            .ok_or_else(|| format!("Face parser '{}' has no inputs", model_path.display()))?;

        let input_size = DEFAULT_INPUT_SIZE;
        let dummy = Array4::<f32>::zeros((1, 3, input_size, input_size));
        let dummy_tensor = Tensor::from_array(dummy)
            .map_err(|e| format!("Failed to construct skin parser warmup tensor: {e}"))?;
        let _ = session
            .run(ort::inputs![input_name.as_str() => dummy_tensor])
            .map_err(|e| format!("Skin parser warmup failed: {e}"))?;

        tracing::info!(
            model = %model_path.display(),
            provider = %provider,
            input_size = input_size,
            "Loaded SkinParserEngine"
        );

        Ok(Self {
            session: Mutex::new(session),
            provider,
            input_name,
            input_size,
        })
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn input_size(&self) -> usize {
        self.input_size
    }

    fn preprocess(&self, img: &DynamicImage) -> Array4<f32> {
        let rgb = img.to_rgb8();
        let sz = self.input_size as u32;
        let resized = if rgb.width() == sz && rgb.height() == sz {
            rgb
        } else {
            image::imageops::resize(&rgb, sz, sz, FilterType::Triangle)
        };
        let raw = resized.into_raw();
        let s = self.input_size;
        let mut arr = Array4::<f32>::zeros((1, 3, s, s));
        for y in 0..s {
            for x in 0..s {
                let base = (y * s + x) * 3;
                for c in 0..3 {
                    let val = raw[base + c] as f32 / 255.0;
                    arr[[0, c, y, x]] = (val - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                }
            }
        }
        arr
    }

    /// Run face parsing and return a resized binary skin mask + occlusion stats.
    pub fn parse(&self, img: &DynamicImage) -> Result<SkinParseResult, String> {
        let orig_w = img.width();
        let orig_h = img.height();
        let inp = self.preprocess(img);
        let tensor = Tensor::from_array(inp)
            .map_err(|e| format!("Failed to build skin parser input tensor: {e}"))?;

        let (shape, data) = {
            let mut session = self
                .session
                .lock()
                .map_err(|_| "Skin parser session mutex poisoned".to_string())?;
            let outputs = session
                .run(ort::inputs![self.input_name.as_str() => tensor])
                .map_err(|e| format!("Skin parser inference failed: {e}"))?;
            let (s, d) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Failed to extract face parsing logits: {e}"))?;
            (s.clone(), d.to_vec())
        };

        // Expected shape: (1, 19, H, W)
        if shape.len() != 4 {
            return Err(format!("Unexpected face parsing output shape: {shape:?}"));
        }
        let num_classes = shape[1] as usize;
        let map_h = shape[2] as usize;
        let map_w = shape[3] as usize;
        let plane = map_h * map_w;

        if data.len() < num_classes * plane {
            return Err("Face parsing output tensor shorter than expected shape".to_string());
        }

        // Argmax across class dimension (dim 1)
        let mut class_map_small = vec![0u8; plane];
        for idx in 0..plane {
            let mut best_c = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..num_classes {
                let v = data[c * plane + idx];
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            class_map_small[idx] = best_c as u8;
        }

        // Nearest-neighbor resize back to original (orig_w, orig_h)
        let w = orig_w as usize;
        let h = orig_h as usize;
        let total = w.saturating_mul(h);
        let mut class_map = vec![0u8; total];
        let mut raw_skin = vec![0u8; total];
        let mut glasses_count = 0usize;
        let mut hair_count = 0usize;

        for y in 0..h {
            let sy = (y * map_h / h.max(1)).min(map_h - 1);
            for x in 0..w {
                let sx = (x * map_w / w.max(1)).min(map_w - 1);
                let cls = class_map_small[sy * map_w + sx];
                let out_idx = y * w + x;
                class_map[out_idx] = cls;
                if cls == SKIN_CLASS_FACE || cls == SKIN_CLASS_NOSE {
                    raw_skin[out_idx] = 255;
                }
                if cls == GLASSES_CLASS {
                    glasses_count += 1;
                }
                if cls == HAIR_CLASS {
                    hair_count += 1;
                }
            }
        }

        // Clean border using 3x3 cross structuring element (matches cv2.MORPH_ELLIPSE (3,3)):
        // MORPH_OPEN (erode -> dilate) followed by ERODE.
        let opened = dilate_3x3_cross(&erode_3x3_cross(&raw_skin, w, h), w, h);
        let skin_mask = erode_3x3_cross(&opened, w, h);

        let skin_count = skin_mask.iter().filter(|&&v| v > 0).count();
        let denom = total.max(1) as f32;
        let skin_coverage = round4(skin_count as f32 / denom);
        let hair_coverage = round4(hair_count as f32 / denom);
        let glasses_detected = (glasses_count as f32 / denom) > 0.005;

        Ok(SkinParseResult {
            skin_mask,
            width: orig_w,
            height: orig_h,
            skin_coverage,
            hair_coverage,
            glasses_detected,
        })
    }
}

/// 3x3 cross erosion on a binary 0/255 mask.
fn erode_3x3_cross(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    if w == 0 || h == 0 {
        return dst;
    }
    for y in 0..h {
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);
        for x in 0..w {
            let x_lt = x.saturating_sub(1);
            let x_rt = (x + 1).min(w - 1);
            let idx = y * w + x;
            if src[idx] > 0
                && src[y_up * w + x] > 0
                && src[y_dn * w + x] > 0
                && src[y * w + x_lt] > 0
                && src[y * w + x_rt] > 0
            {
                dst[idx] = 255;
            }
        }
    }
    dst
}

/// 3x3 cross dilation on a binary 0/255 mask.
fn dilate_3x3_cross(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; src.len()];
    if w == 0 || h == 0 {
        return dst;
    }
    for y in 0..h {
        let y_up = y.saturating_sub(1);
        let y_dn = (y + 1).min(h - 1);
        for x in 0..w {
            let x_lt = x.saturating_sub(1);
            let x_rt = (x + 1).min(w - 1);
            let idx = y * w + x;
            if src[idx] > 0
                || src[y_up * w + x] > 0
                || src[y_dn * w + x] > 0
                || src[y * w + x_lt] > 0
                || src[y * w + x_rt] > 0
            {
                dst[idx] = 255;
            }
        }
    }
    dst
}

/// Intersect a polygon mask with the semantic skin mask, falling back safely.
pub fn intersect_mask(
    base_mask: Option<&[u8]>,
    semantic_skin_mask: Option<&[u8]>,
    min_pixels: usize,
) -> Option<Vec<u8>> {
    let sem = match semantic_skin_mask {
        Some(m) => m,
        None => return base_mask.map(|b| b.to_vec()),
    };
    let base = match base_mask {
        Some(b) => b,
        None => {
            let nz = sem.iter().filter(|&&v| v > 0).count();
            return if nz >= min_pixels {
                Some(sem.to_vec())
            } else {
                None
            };
        }
    };
    if base.len() != sem.len() {
        return Some(base.to_vec());
    }
    let combined: Vec<u8> = base
        .iter()
        .zip(sem.iter())
        .map(|(&b, &s)| if b > 0 && s > 0 { 255 } else { 0 })
        .collect();
    let nz = combined.iter().filter(|&&v| v > 0).count();
    if nz >= min_pixels {
        Some(combined)
    } else {
        Some(base.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_morph_open_removes_isolated_pixel() {
        let w = 5;
        let h = 5;
        let mut mask = vec![0u8; w * h];
        mask[2 * w + 2] = 255; // isolated single pixel
        let opened = dilate_3x3_cross(&erode_3x3_cross(&mask, w, h), w, h);
        assert!(opened.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_intersect_mask_fallback() {
        let base = vec![255u8; 10];
        let sem = vec![0u8; 10];
        let out = intersect_mask(Some(&base), Some(&sem), 5).unwrap();
        assert_eq!(out, base);
    }
}
