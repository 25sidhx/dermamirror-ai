//! Portable ONNX Runtime inference engine for skin condition classification.
//!
//! Automatically loads the calibrated multi-label ConvNeXt-Tiny model
//! (`skin_multilabel.onnx` + `skin_multilabel_meta.json`) when present, and
//! falls back cleanly to legacy `skin_classifier.int8.onnx` or
//! `skin_classifier.onnx` + `labels.json` otherwise.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use image::imageops::FilterType;
use image::DynamicImage;
use ndarray::Array4;
use ort::ep;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use serde_json::{json, Map, Value};

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const DEFAULT_IMG_SIZE: u32 = 224;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Initialize and return the single process-wide ONNX Runtime environment.
///
/// When built with `ort`'s `load-dynamic` feature and `ORT_DYLIB_PATH` is not
/// set, falls back to the repo's `.venv` ONNX Runtime DLL if present so both
/// `main.rs` and standalone library tests work cleanly.
pub(crate) fn get_ort_env() -> Result<&'static Environment, String> {
    match ORT_ENV.get_or_init(|| {
        let builder = if std::env::var_os("ORT_DYLIB_PATH").is_some() {
            ort::init()
        } else {
            let candidates = [
                Path::new("../.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
                Path::new(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"),
            ];
            if let Some(found) = candidates.iter().find(|p| p.exists()) {
                ort::init_from(found).map_err(|e| {
                    format!(
                        "Failed to load ONNX Runtime library from '{}': {e}",
                        found.display()
                    )
                })?
            } else {
                ort::init()
            }
        };
        builder
            .with_name("dermamirror")
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))
    }) {
        Ok(env) => Ok(env),
        Err(err) => Err(err.clone()),
    }
}

/// Build an optimized ONNX Runtime session.
///
/// Prefers CUDA when `ort` is compiled with the `cuda` feature and available at
/// runtime; gracefully falls back to CPU execution provider otherwise.
pub(crate) fn build_session(model_path: &Path) -> Result<(Session, String), String> {
    let env = get_ort_env()?;
    let requested_cuda = false;
    // In default `ort` builds (without the optional `cuda` crate feature),
    // only CPUExecutionProvider is compiled in.
    let providers = vec![ep::CPU::default().build()];

    let mut builder = Session::builder(env)
        .map_err(|e| format!("Failed to create ONNX SessionBuilder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| format!("Failed to set ORT optimization level: {e}"))?
        .with_execution_providers(providers)
        .map_err(|e| format!("Failed to register execution providers: {e}"))?;

    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| format!("Failed to load ONNX model '{}': {e}", model_path.display()))?;

    let provider = if requested_cuda {
        "CUDA".to_string()
    } else {
        "CPU".to_string()
    };
    Ok((session, provider))
}

#[derive(Debug, Deserialize)]
struct MultiLabelMeta {
    labels: Vec<String>,
    #[serde(default = "default_img_size_usize")]
    img_size: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
    #[serde(default)]
    thresholds: Vec<f32>,
}

fn default_img_size_usize() -> usize {
    DEFAULT_IMG_SIZE as usize
}

fn default_temperature() -> f32 {
    1.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        return vec![0.0; logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

fn sigmoid_calibrated(logits: &[f32], temperature: f32) -> Vec<f32> {
    let temp = temperature.max(1e-3);
    logits
        .iter()
        .map(|&x| {
            let scaled = (x / temp).clamp(-40.0, 40.0);
            1.0 / (1.0 + (-scaled).exp())
        })
        .collect()
}

/// Apply bounded Gray-World white balance normalization directly in RGB order.
/// Scales are clamped to [0.75, 1.35] matching `src/cv_biomarkers.py`.
fn apply_gray_world_wb_rgb(rgb: &mut [u8]) {
    let n_pixels = rgb.len() / 3;
    if n_pixels == 0 {
        return;
    }
    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut sum_b = 0.0_f64;
    for px in rgb.chunks_exact(3) {
        sum_r += px[0] as f64;
        sum_g += px[1] as f64;
        sum_b += px[2] as f64;
    }
    let n = n_pixels as f64;
    let r_mean = sum_r / n;
    let g_mean = sum_g / n;
    let b_mean = sum_b / n;
    let gray_mean = (r_mean + g_mean + b_mean) / 3.0;

    let scale_r = if r_mean > 1e-5 {
        (gray_mean / r_mean).clamp(0.75, 1.35)
    } else {
        1.0
    };
    let scale_g = if g_mean > 1e-5 {
        (gray_mean / g_mean).clamp(0.75, 1.35)
    } else {
        1.0
    };
    let scale_b = if b_mean > 1e-5 {
        (gray_mean / b_mean).clamp(0.75, 1.35)
    } else {
        1.0
    };

    for px in rgb.chunks_exact_mut(3) {
        px[0] = (px[0] as f64 * scale_r).clamp(0.0, 255.0) as u8;
        px[1] = (px[1] as f64 * scale_g).clamp(0.0, 255.0) as u8;
        px[2] = (px[2] as f64 * scale_b).clamp(0.0, 255.0) as u8;
    }
}

/// Runs fast ONNX Runtime inference for skin condition classification.
pub struct SkinModelEngine {
    session: Mutex<Session>,
    provider: String,
    precision: String,
    model_mode: String,
    labels: Vec<String>,
    temperature: f32,
    thresholds: Vec<f32>,
    is_multilabel: bool,
    img_size: u32,
    input_name: String,
}

impl SkinModelEngine {
    /// Load the best available ONNX classifier from `models_dir`.
    ///
    /// Priority:
    /// 1. `skin_multilabel.onnx` + `skin_multilabel_meta.json` (calibrated multi-label sigmoid)
    /// 2. `skin_classifier.int8.onnx` + `labels.json` (legacy INT8 softmax)
    /// 3. `skin_classifier.onnx` + `labels.json` (legacy FP32 softmax)
    pub fn load(models_dir: &Path) -> Result<Self, String> {
        let ml_onnx = models_dir.join("skin_multilabel.onnx");
        let ml_meta = models_dir.join("skin_multilabel_meta.json");
        let legacy_onnx = models_dir.join("skin_classifier.onnx");
        let legacy_int8 = models_dir.join("skin_classifier.int8.onnx");
        let labels_path = models_dir.join("labels.json");

        let (chosen_path, labels, temperature, thresholds, is_multilabel, model_mode, precision, img_size) =
            if ml_onnx.exists() && ml_meta.exists() {
                let raw_meta = fs::read_to_string(&ml_meta)
                    .map_err(|e| format!("Failed to read '{}': {e}", ml_meta.display()))?;
                let meta: MultiLabelMeta = serde_json::from_str(&raw_meta)
                    .map_err(|e| format!("Failed to parse '{}': {e}", ml_meta.display()))?;
                let n_labels = meta.labels.len();
                let thresholds = if meta.thresholds.len() == n_labels {
                    meta.thresholds
                } else {
                    vec![0.5; n_labels]
                };
                (
                    ml_onnx,
                    meta.labels,
                    meta.temperature,
                    thresholds,
                    true,
                    "multilabel_calibrated".to_string(),
                    "FP32".to_string(),
                    meta.img_size.max(1) as u32,
                )
            } else if legacy_int8.exists() {
                let labels = Self::read_labels(&labels_path)?;
                (
                    legacy_int8,
                    labels,
                    1.0,
                    Vec::new(),
                    false,
                    "legacy_softmax".to_string(),
                    "INT8".to_string(),
                    DEFAULT_IMG_SIZE,
                )
            } else if legacy_onnx.exists() {
                let labels = Self::read_labels(&labels_path)?;
                (
                    legacy_onnx,
                    labels,
                    1.0,
                    Vec::new(),
                    false,
                    "legacy_softmax".to_string(),
                    "FP32".to_string(),
                    DEFAULT_IMG_SIZE,
                )
            } else {
                return Err(format!(
                    "ONNX model not found in '{}'. Expected skin_multilabel.onnx or skin_classifier.onnx.",
                    models_dir.display()
                ));
            };

        let (mut session, provider) = build_session(&chosen_path)?;
        let input_name = session
            .inputs()
            .first()
            .map(|inp| inp.name().to_string())
            .ok_or_else(|| format!("ONNX model '{}' has no inputs", chosen_path.display()))?;

        // Warmup with a single dummy tensor
        let sz = img_size as usize;
        let dummy = Array4::<f32>::zeros((1, 3, sz, sz));
        let dummy_tensor = Tensor::from_array(dummy)
            .map_err(|e| format!("Failed to construct warmup tensor: {e}"))?;
        let _ = session
            .run(ort::inputs![input_name.as_str() => dummy_tensor])
            .map_err(|e| format!("Model warmup failed: {e}"))?;

        tracing::info!(
            model = %chosen_path.display(),
            mode = %model_mode,
            precision = %precision,
            provider = %provider,
            labels = labels.len(),
            temperature = temperature,
            "Loaded SkinModelEngine"
        );

        Ok(Self {
            session: Mutex::new(session),
            provider,
            precision,
            model_mode,
            labels,
            temperature,
            thresholds,
            is_multilabel,
            img_size,
            input_name,
        })
    }

    fn read_labels(labels_path: &Path) -> Result<Vec<String>, String> {
        let raw = fs::read_to_string(labels_path)
            .map_err(|e| format!("Failed to read '{}': {e}", labels_path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse '{}': {e}", labels_path.display()))
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn precision(&self) -> &str {
        &self.precision
    }

    pub fn model_mode(&self) -> &str {
        &self.model_mode
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    pub fn is_multilabel(&self) -> bool {
        self.is_multilabel
    }

    /// Preprocess a batch of images into an NCHW `Array4<f32>` tensor.
    fn preprocess_batch(&self, images: &[DynamicImage], apply_wb: bool) -> Array4<f32> {
        let n = images.len();
        let sz = self.img_size as usize;
        let mut batch = Array4::<f32>::zeros((n, 3, sz, sz));

        for (b, img) in images.iter().enumerate() {
            let resized = img
                .to_rgb8();
            let resized = if resized.width() == self.img_size && resized.height() == self.img_size {
                resized
            } else {
                image::imageops::resize(&resized, self.img_size, self.img_size, FilterType::Triangle)
            };
            let mut raw = resized.into_raw();
            if apply_wb {
                apply_gray_world_wb_rgb(&mut raw);
            }
            for y in 0..sz {
                for x in 0..sz {
                    let base = (y * sz + x) * 3;
                    for c in 0..3 {
                        let val = raw[base + c] as f32 / 255.0;
                        batch[[b, c, y, x]] = (val - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
                    }
                }
            }
        }
        batch
    }

    /// Run batched inference (default `apply_wb = false` matching Python `analyze_zones`).
    pub fn predict_batch(&self, images: &[DynamicImage]) -> Result<Vec<HashMap<String, f64>>, String> {
        self.predict_batch_with_wb(images, false)
    }

    /// Run batched inference with optional Gray-World white balance.
    pub fn predict_batch_with_wb(
        &self,
        images: &[DynamicImage],
        apply_wb: bool,
    ) -> Result<Vec<HashMap<String, f64>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let batch_arr = self.preprocess_batch(images, apply_wb);
        let tensor = Tensor::from_array(batch_arr)
            .map_err(|e| format!("Failed to build input tensor: {e}"))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| "Model session mutex poisoned".to_string())?;
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract logits tensor: {e}"))?;

        let n_classes = if shape.len() >= 2 {
            shape[shape.len() - 1] as usize
        } else {
            self.labels.len()
        };

        let mut results = Vec::with_capacity(images.len());
        for i in 0..images.len() {
            let start = i * n_classes;
            let end = (start + n_classes).min(data.len());
            let logits_row = &data[start..end];
            let probs = if self.is_multilabel {
                sigmoid_calibrated(logits_row, self.temperature)
            } else {
                softmax(logits_row)
            };

            let mut map = HashMap::with_capacity(self.labels.len());
            for (label, prob) in self.labels.iter().zip(probs.iter()) {
                map.insert(label.clone(), round4(*prob as f64));
            }
            results.push(map);
        }
        Ok(results)
    }

    /// Run single-image inference with Gray-World white balance enabled.
    pub fn predict_probs(&self, img: &DynamicImage) -> Result<HashMap<String, f64>, String> {
        let mut batch = self.predict_batch_with_wb(std::slice::from_ref(img), true)?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Run batched inference across full_face + anatomical zones and fuse with CV priors.
    ///
    /// Returns `(overall_top, zone_results)` matching `src/model_engine.py:analyze_zones`.
    pub fn analyze_zones(
        &self,
        zones: &HashMap<String, DynamicImage>,
        top_k: usize,
        cv_biomarkers: Option<&Value>,
    ) -> Result<(Vec<Value>, Value), String> {
        let mut condition_priors: HashMap<String, f64> = HashMap::new();
        if let Some(bio) = cv_biomarkers {
            if let Some(priors_obj) = bio.get("condition_priors").and_then(Value::as_object) {
                for (k, v) in priors_obj {
                    if let Some(val) = v.as_f64() {
                        condition_priors.insert(k.clone(), val);
                    }
                }
            }
        }

        let mut zone_results = Map::new();
        let mut aggregated_scores: HashMap<String, f64> =
            self.labels.iter().map(|l| (l.clone(), 0.0)).collect();

        if zones.is_empty() {
            return Ok((Vec::new(), Value::Object(zone_results)));
        }

        // Deterministic ordering of zone names
        let preferred_order = ["full_face", "forehead", "under_eye", "lower_face"];
        let mut zone_names: Vec<String> = Vec::with_capacity(zones.len());
        for name in preferred_order {
            if zones.contains_key(name) {
                zone_names.push(name.to_string());
            }
        }
        for name in zones.keys() {
            if !zone_names.iter().any(|z| z == name) {
                zone_names.push(name.clone());
            }
        }

        let images: Vec<DynamicImage> = zone_names.iter().map(|n| zones[n].clone()).collect();
        // Single-pass WB: balance full_face only; avoid per-crop WB over mean-filled regions
        let batch_probs = self.predict_batch_with_wb(&images, false)?;

        let mut total_weight = 0.0_f64;
        for (zone_name, probs) in zone_names.iter().zip(batch_probs.into_iter()) {
            let mut sorted: Vec<(String, f64)> = probs.into_iter().collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let top_zone: Vec<Value> = sorted
                .iter()
                .take(3)
                .map(|(k, v)| json!({ "condition": k, "confidence": *v }))
                .collect();
            zone_results.insert(zone_name.clone(), Value::Array(top_zone));

            let w = match zone_name.as_str() {
                "full_face" => 0.55,
                "forehead" | "under_eye" | "lower_face" => 0.15,
                _ => 0.15,
            };
            total_weight += w;
            for (label, p) in sorted {
                *aggregated_scores.entry(label).or_insert(0.0) += w * p;
            }
        }

        if total_weight > 0.0 {
            for (label, score) in aggregated_scores.iter_mut() {
                let onnx_prob = *score / total_weight;
                let fused = if let Some(&prior) = condition_priors.get(label) {
                    if self.is_multilabel {
                        0.70 * onnx_prob + 0.30 * prior
                    } else {
                        0.55 * onnx_prob + 0.45 * prior
                    }
                } else {
                    onnx_prob
                };
                *score = round4(fused.clamp(0.0, 1.0));
            }
        }

        // In multi-label mode, also surface physics-based CV optical biomarkers
        // for conditions the CNN was not directly labeled on (dark circles, wrinkles, spots).
        if self.is_multilabel {
            for (label, prior_val) in condition_priors {
                aggregated_scores
                    .entry(label)
                    .or_insert_with(|| round4(prior_val.clamp(0.0, 1.0)));
            }
        }

        let mut ranked: Vec<(String, f64)> = aggregated_scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let overall_top: Vec<Value> = ranked
            .into_iter()
            .take(top_k)
            .map(|(k, v)| {
                let severity = if self.is_multilabel {
                    if v >= 0.55 {
                        "High"
                    } else if v >= 0.28 {
                        "Moderate"
                    } else {
                        "Mild"
                    }
                } else if v >= 0.35 {
                    "High"
                } else if v >= 0.15 {
                    "Moderate"
                } else {
                    "Mild"
                };
                json!({
                    "condition": k,
                    "confidence": v,
                    "severity": severity,
                })
            })
            .collect();

        Ok((overall_top, Value::Object(zone_results)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid_calibrated_bounds_and_temperature() {
        let logits = [-100.0_f32, 0.0, 1.7959, 100.0];
        let probs = sigmoid_calibrated(&logits, 1.7959);
        assert!(probs[0] > 0.0 && probs[0] < 1e-6);
        assert!((probs[1] - 0.5).abs() < 1e-5);
        assert!((probs[2] - 0.7310586).abs() < 1e-4);
        assert!(probs[3] <= 1.0 && probs[3] > 0.999999);
    }

    #[test]
    fn test_softmax_sums_to_one() {
        let probs = softmax(&[1.0, 2.0, 3.0]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs[2] > probs[1] && probs[1] > probs[0]);
    }
}
