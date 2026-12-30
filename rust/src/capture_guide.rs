//! Dedicated 3-stage face capture guidance agent (front / left / right).
//!
//! Pure-Rust port of `src/capture_guide.py` with exact JSON contract parity.

use std::collections::HashMap;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::cv_biomarkers::round_dp;
use crate::face_quality::{compute_brightness, compute_sharpness, detect_primary_face_heuristic};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CaptureStage {
    Front,
    Left,
    Right,
}

impl CaptureStage {
    pub fn as_str(self) -> &'static str {
        match self {
            CaptureStage::Front => "front",
            CaptureStage::Left => "left",
            CaptureStage::Right => "right",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "left" => CaptureStage::Left,
            "right" => CaptureStage::Right,
            _ => CaptureStage::Front,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StageTarget {
    pub label: &'static str,
    pub instruction: &'static str,
    pub yaw_min: f64,
    pub yaw_max: f64,
    pub max_pitch: f64,
    pub max_roll: f64,
}

pub fn stage_target(stage: CaptureStage) -> StageTarget {
    match stage {
        CaptureStage::Front => StageTarget {
            label: "Stage 1: Front Face",
            instruction: "Look straight at the camera",
            yaw_min: -12.0,
            yaw_max: 12.0,
            max_pitch: 16.0,
            max_roll: 14.0,
        },
        CaptureStage::Left => StageTarget {
            label: "Stage 2: Left Profile",
            instruction: "Turn your head gently to your LEFT (~20°-35°)",
            yaw_min: 14.0,
            yaw_max: 48.0,
            max_pitch: 18.0,
            max_roll: 16.0,
        },
        CaptureStage::Right => StageTarget {
            label: "Stage 3: Right Profile",
            instruction: "Turn your head gently to your RIGHT (~20°-35°)",
            yaw_min: -48.0,
            yaw_max: -14.0,
            max_pitch: 18.0,
            max_roll: 16.0,
        },
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct HeadPose {
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    pub roll_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureGuideResult {
    pub stage: String,
    pub stage_label: String,
    pub instruction: String,
    pub face_detected: bool,
    pub landmark_count: usize,
    pub face_box: Option<[u32; 4]>,
    pub brightness: f64,
    pub sharpness: f64,
    pub face_area_ratio: f64,
    pub pose: HeadPose,
    pub angle_ok: bool,
    pub is_good: bool,
    pub is_ready: bool,
    pub guidance: String,
    pub warnings: Vec<String>,
    pub overlay_polygons: HashMap<String, Vec<[f32; 2]>>,
}

/// Evaluate a live camera frame for lighting, focus, face visibility, and target head pose.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_frame(
    img: &RgbImage,
    stage: CaptureStage,
    mirrored: bool,
    face_box_override: Option<[u32; 4]>,
    pose_override: Option<HeadPose>,
    landmark_count: usize,
    overlay_polygons: Option<HashMap<String, Vec<[f32; 2]>>>,
) -> CaptureGuideResult {
    let (w_img, h_img) = img.dimensions();
    let img_area = (w_img as f64 * h_img as f64).max(1.0);
    let face_box = face_box_override.or_else(|| detect_primary_face_heuristic(img));
    let face_detected = face_box.is_some();

    let mut warnings = Vec::new();
    let face_area_ratio = if let Some([_, _, w, h]) = face_box {
        (w as f64 * h as f64) / img_area
    } else {
        warnings.push("No face detected — center your face inside the frame.".to_string());
        0.0
    };

    let brightness = compute_brightness(img, face_box);
    let sharpness = compute_sharpness(img, face_box);

    if brightness < 60.0 {
        warnings.push("Too dark — increase front lighting.".to_string());
    } else if brightness > 220.0 {
        warnings.push("Overexposed — reduce direct glare.".to_string());
    }

    if sharpness < 40.0 {
        warnings.push("Blurry image — hold steady.".to_string());
    }

    if face_detected && face_area_ratio < 0.05 {
        warnings.push("Move closer to the camera.".to_string());
    }

    let raw_pose = pose_override.unwrap_or_default();
    let effective_yaw = if mirrored {
        -raw_pose.yaw_deg
    } else {
        raw_pose.yaw_deg
    };
    let target = stage_target(stage);
    let mut angle_ok = false;

    if face_detected {
        let yaw_ok = effective_yaw >= target.yaw_min && effective_yaw <= target.yaw_max;
        let pitch_ok = raw_pose.pitch_deg.abs() <= target.max_pitch;
        let roll_ok = raw_pose.roll_deg.abs() <= target.max_roll;

        if !yaw_ok {
            match stage {
                CaptureStage::Front => {
                    warnings.push("Center your face straight ahead.".to_string());
                }
                CaptureStage::Left => {
                    if effective_yaw < target.yaw_min {
                        warnings.push("Turn slightly more to your LEFT.".to_string());
                    } else {
                        warnings.push("Turned too far left — ease back slightly.".to_string());
                    }
                }
                CaptureStage::Right => {
                    if effective_yaw > target.yaw_max {
                        warnings.push("Turn slightly more to your RIGHT.".to_string());
                    } else {
                        warnings.push("Turned too far right — ease back slightly.".to_string());
                    }
                }
            }
        }

        if !pitch_ok {
            warnings.push("Keep your chin level (avoid tilting up/down).".to_string());
        }
        if !roll_ok {
            warnings.push("Keep your head upright.".to_string());
        }

        angle_ok = yaw_ok && pitch_ok && roll_ok;
    }

    let is_ready = face_detected && angle_ok && warnings.is_empty();
    let guidance = if is_ready {
        format!("{}: Hold steady — ready to capture!", target.label)
    } else if let Some(first) = warnings.first() {
        first.clone()
    } else {
        target.instruction.to_string()
    };

    CaptureGuideResult {
        stage: stage.as_str().to_string(),
        stage_label: target.label.to_string(),
        instruction: target.instruction.to_string(),
        face_detected,
        landmark_count,
        face_box,
        brightness: round_dp(brightness, 1),
        sharpness: round_dp(sharpness, 1),
        face_area_ratio: round_dp(face_area_ratio, 3),
        pose: HeadPose {
            yaw_deg: round_dp(effective_yaw, 1),
            pitch_deg: round_dp(raw_pose.pitch_deg, 1),
            roll_deg: round_dp(raw_pose.roll_deg, 1),
        },
        angle_ok,
        is_good: is_ready,
        is_ready,
        guidance,
        warnings,
        overlay_polygons: overlay_polygons.unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn textured_midtone_image() -> RgbImage {
        let mut img = RgbImage::new(160, 160);
        for y in 0..160 {
            for x in 0..160 {
                let checker = if (x + y) % 2 == 0 { 16 } else { 0 };
                img.put_pixel(x, y, Rgb([140 + checker, 120 + checker, 100 + checker]));
            }
        }
        img
    }

    #[test]
    fn test_front_stage_ready() {
        let img = textured_midtone_image();
        let res = evaluate_frame(
            &img,
            CaptureStage::Front,
            true,
            Some([20, 20, 120, 120]),
            Some(HeadPose {
                yaw_deg: 2.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            }),
            468,
            None,
        );
        assert!(res.is_ready, "warnings: {:?}", res.warnings);
        assert!(res.guidance.contains("Hold steady"));
    }

    #[test]
    fn test_left_stage_wrong_yaw_feedback() {
        let img = textured_midtone_image();
        let res = evaluate_frame(
            &img,
            CaptureStage::Left,
            false,
            Some([20, 20, 120, 120]),
            Some(HeadPose {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            }),
            0,
            None,
        );
        assert!(!res.is_ready);
        assert!(res.warnings.iter().any(|w| w.contains("LEFT")));
    }
}
