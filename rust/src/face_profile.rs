//! Multi-view (Front + Left + Right) structured FaceProfile merger and symmetry analyzer.
//!
//! Pure-Rust port of `src/face_profile.py`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::capture_guide::HeadPose;
use crate::cv_biomarkers::{
    round_dp, BiomarkerRawMetrics, BiomarkerScores, RegionStats, SkinBiomarkers,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewLandmarkMeta {
    pub face_detected: bool,
    pub landmark_count: usize,
    pub pose: HeadPose,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymmetryReport {
    pub geometric_symmetry: f64,
    pub bilateral_skin_symmetry: f64,
    pub overall_symmetry: f64,
    pub left_right_redness_delta_a: f64,
    pub left_right_lightness_delta_l: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticSkinMeta {
    pub skin_coverage: f64,
    pub hair_coverage: f64,
    pub glasses_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceProfile {
    pub views_captured: Vec<String>,
    pub landmarks_per_view: HashMap<String, ViewLandmarkMeta>,
    pub proportions: HashMap<String, f64>,
    pub symmetry: SymmetryReport,
    pub region_measurements: HashMap<String, RegionStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub semantic_skin: Option<SemanticSkinMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionScore {
    pub condition: String,
    pub confidence: f64,
    pub severity: String,
}

/// Merge normalized optical biomarkers and condition priors across views.
///
/// Averages numeric metrics while preserving the categorical `phototype`
/// from the front/first view.
pub fn merge_biomarkers(view_biomarkers: &[SkinBiomarkers]) -> SkinBiomarkers {
    if view_biomarkers.is_empty() {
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

    let n = view_biomarkers.len() as f64;
    let avg = |f: fn(&SkinBiomarkers) -> f64| -> f64 {
        round_dp(view_biomarkers.iter().map(f).sum::<f64>() / n, 4)
    };

    let merged_scores = BiomarkerScores {
        redness: avg(|b| b.scores.redness),
        oiliness: avg(|b| b.scores.oiliness),
        dark_circles: avg(|b| b.scores.dark_circles),
        wrinkles_texture: avg(|b| b.scores.wrinkles_texture),
        pigmentation: avg(|b| b.scores.pigmentation),
    };

    // Preserve categorical phototype from first/front view
    let phototype = view_biomarkers[0].raw_metrics.phototype.clone();

    let merged_raw = BiomarkerRawMetrics {
        cie_l_mean: avg(|b| b.raw_metrics.cie_l_mean),
        cie_a_mean: avg(|b| b.raw_metrics.cie_a_mean),
        cie_b_mean: avg(|b| b.raw_metrics.cie_b_mean),
        lab_a_mean: avg(|b| b.raw_metrics.lab_a_mean),
        ita_deg: avg(|b| b.raw_metrics.ita_deg),
        phototype,
        high_redness_ratio: avg(|b| b.raw_metrics.high_redness_ratio),
        specular_shine_ratio: avg(|b| b.raw_metrics.specular_shine_ratio),
        glare_ratio: avg(|b| b.raw_metrics.glare_ratio),
        under_eye_l_drop: avg(|b| b.raw_metrics.under_eye_l_drop),
        edge_density: avg(|b| b.raw_metrics.edge_density),
        lab_l_std: avg(|b| b.raw_metrics.lab_l_std),
        lab_b_std: avg(|b| b.raw_metrics.lab_b_std),
    };

    let mut merged_priors = HashMap::new();
    for key in view_biomarkers[0].condition_priors.keys() {
        let sum: f64 = view_biomarkers
            .iter()
            .filter_map(|vb| vb.condition_priors.get(key))
            .sum();
        let cnt = view_biomarkers
            .iter()
            .filter(|vb| vb.condition_priors.contains_key(key))
            .count() as f64;
        if cnt > 0.0 {
            merged_priors.insert(key.clone(), round_dp(sum / cnt, 4));
        }
    }

    SkinBiomarkers {
        scores: merged_scores,
        raw_metrics: merged_raw,
        condition_priors: merged_priors,
    }
}

/// Compute bilateral skin symmetry deltas from left_cheek vs right_cheek.
pub fn compute_symmetry(
    front_regs: &HashMap<String, RegionStats>,
    left_regs: Option<&HashMap<String, RegionStats>>,
    right_regs: Option<&HashMap<String, RegionStats>>,
    geom_symmetry: f64,
) -> SymmetryReport {
    let l_cheek = front_regs
        .get("left_cheek")
        .or_else(|| left_regs.and_then(|r| r.get("left_cheek")));
    let r_cheek = front_regs
        .get("right_cheek")
        .or_else(|| right_regs.and_then(|r| r.get("right_cheek")));

    let (redness_diff, pigment_diff, skin_symmetry) = match (l_cheek, r_cheek) {
        (Some(l), Some(r)) => {
            let rd = round_dp((l.lab_a_mean - r.lab_a_mean).abs(), 2);
            let pd = round_dp((l.lab_l_mean - r.lab_l_mean).abs(), 2);
            let sym = round_dp(
                (1.0 - (rd / 25.0 + pd / 40.0) / 2.0).clamp(0.0, 1.0),
                3,
            );
            (rd, pd, sym)
        }
        _ => (0.0, 0.0, 1.0),
    };

    let overall_sym = round_dp((geom_symmetry + skin_symmetry) / 2.0, 3);
    SymmetryReport {
        geometric_symmetry: geom_symmetry,
        bilateral_skin_symmetry: skin_symmetry,
        overall_symmetry: overall_sym,
        left_right_redness_delta_a: redness_diff,
        left_right_lightness_delta_l: pigment_diff,
    }
}

/// Combine 3 views (`front`, `left`, `right`) into a structured `FaceProfile` and merged `SkinBiomarkers`.
pub fn merge_multiview_profile(
    views_captured: Vec<String>,
    view_biomarkers: &[SkinBiomarkers],
    view_region_stats: &HashMap<String, HashMap<String, RegionStats>>,
    landmarks_per_view: HashMap<String, ViewLandmarkMeta>,
    proportions: HashMap<String, f64>,
    semantic_skin: Option<SemanticSkinMeta>,
) -> (FaceProfile, SkinBiomarkers) {
    let empty = HashMap::new();
    let front_regs = view_region_stats
        .get("front")
        .or_else(|| view_region_stats.values().next())
        .unwrap_or(&empty);
    let left_regs = view_region_stats.get("left");
    let right_regs = view_region_stats.get("right");
    let geom_sym = proportions.get("geometric_symmetry").copied().unwrap_or(0.0);

    let symmetry = compute_symmetry(front_regs, left_regs, right_regs, geom_sym);
    let merged_bio = merge_biomarkers(view_biomarkers);

    let profile = FaceProfile {
        views_captured,
        landmarks_per_view,
        proportions,
        symmetry,
        region_measurements: front_regs.clone(),
        semantic_skin,
    };
    (profile, merged_bio)
}

/// Aggregate condition probabilities across `front` (0.50), `left` (0.25), `right` (0.25).
pub fn aggregate_multiview_conditions(
    view_conditions: &HashMap<String, Vec<ConditionScore>>,
) -> Vec<ConditionScore> {
    let mut agg: HashMap<String, f64> = HashMap::new();
    let mut total_w = 0.0_f64;

    for (view_name, preds) in view_conditions {
        let w = match view_name.as_str() {
            "front" => 0.50,
            "left" => 0.25,
            "right" => 0.25,
            _ => 0.25,
        };
        total_w += w;
        for item in preds {
            *agg.entry(item.condition.clone()).or_insert(0.0) += w * item.confidence;
        }
    }

    if total_w > 0.0 {
        for v in agg.values_mut() {
            *v = round_dp(*v / total_w, 4);
        }
    }

    let mut ranked: Vec<(String, f64)> = agg.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    ranked.truncate(5);

    ranked
        .into_iter()
        .map(|(condition, confidence)| {
            let severity = if confidence >= 0.35 {
                "High"
            } else if confidence >= 0.15 {
                "Moderate"
            } else {
                "Mild"
            };
            ConditionScore {
                condition,
                confidence,
                severity: severity.to_string(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bio(redness: f64, l: f64, phototype: &str) -> SkinBiomarkers {
        let mut priors = HashMap::new();
        priors.insert("FACE REDNESS".to_string(), redness);
        SkinBiomarkers {
            scores: BiomarkerScores {
                redness,
                oiliness: 0.2,
                dark_circles: 0.1,
                wrinkles_texture: 0.3,
                pigmentation: 0.2,
            },
            raw_metrics: BiomarkerRawMetrics {
                cie_l_mean: l,
                cie_a_mean: 12.0,
                cie_b_mean: 15.0,
                lab_a_mean: 12.0,
                ita_deg: 35.0,
                phototype: phototype.to_string(),
                high_redness_ratio: 0.1,
                specular_shine_ratio: 0.05,
                glare_ratio: 0.02,
                under_eye_l_drop: 3.0,
                edge_density: 0.25,
                lab_l_std: 7.0,
                lab_b_std: 4.0,
            },
            condition_priors: priors,
        }
    }

    fn sample_region(l: f64, a: f64) -> RegionStats {
        RegionStats {
            skin_pixels: 500,
            cie_l: l,
            cie_a: a,
            cie_b: 14.0,
            lab_l_mean: l,
            lab_a_mean: a,
            lab_b_mean: 14.0,
            ita_deg: 30.0,
            phototype: "Intermediate".to_string(),
            glare_ratio: 0.01,
            oiliness_ratio: 0.05,
            texture_score: 0.2,
        }
    }

    #[test]
    fn test_merge_biomarkers_averages_numerics_and_preserves_phototype() {
        let views = vec![
            sample_bio(0.2, 60.0, "Light"),
            sample_bio(0.4, 54.0, "Intermediate"),
            sample_bio(0.6, 51.0, "Tan"),
        ];
        let merged = merge_biomarkers(&views);
        assert!((merged.scores.redness - 0.4).abs() < 1e-4);
        assert!((merged.raw_metrics.cie_l_mean - 55.0).abs() < 1e-4);
        // Categorical phototype preserved from first/front view
        assert_eq!(merged.raw_metrics.phototype, "Light");
        assert!((merged.condition_priors["FACE REDNESS"] - 0.4).abs() < 1e-4);
    }

    #[test]
    fn test_symmetry_deltas_from_cheeks() {
        let mut front = HashMap::new();
        front.insert("left_cheek".to_string(), sample_region(62.0, 14.0));
        front.insert("right_cheek".to_string(), sample_region(58.0, 11.5));

        let sym = compute_symmetry(&front, None, None, 0.9);
        assert!((sym.left_right_redness_delta_a - 2.5).abs() < 1e-2);
        assert!((sym.left_right_lightness_delta_l - 4.0).abs() < 1e-2);
        assert!(sym.bilateral_skin_symmetry < 1.0 && sym.bilateral_skin_symmetry > 0.8);
    }

    #[test]
    fn test_aggregate_multiview_conditions_weighted() {
        let mut vc = HashMap::new();
        vc.insert(
            "front".to_string(),
            vec![ConditionScore {
                condition: "OILY SKIN".to_string(),
                confidence: 0.6,
                severity: "High".to_string(),
            }],
        );
        vc.insert(
            "left".to_string(),
            vec![ConditionScore {
                condition: "OILY SKIN".to_string(),
                confidence: 0.2,
                severity: "Moderate".to_string(),
            }],
        );
        vc.insert(
            "right".to_string(),
            vec![ConditionScore {
                condition: "OILY SKIN".to_string(),
                confidence: 0.2,
                severity: "Moderate".to_string(),
            }],
        );
        let top = aggregate_multiview_conditions(&vc);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].condition, "OILY SKIN");
        // 0.50*0.6 + 0.25*0.2 + 0.25*0.2 = 0.40
        assert!((top[0].confidence - 0.4).abs() < 1e-4);
        assert_eq!(top[0].severity, "High");
    }
}
