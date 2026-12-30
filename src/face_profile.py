"""Multi-view (Front + Left + Right) structured FaceProfile extractor and analyzer."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from PIL import Image

from src.cv_biomarkers import compute_region_measurements, compute_skin_biomarkers
from src.face_mesh import FaceMeshEngine, MeshAnalysis
from src.model_engine import SkinModelEngine


def _merge_biomarkers(view_biomarkers: List[dict]) -> dict:
    """Average normalized optical biomarkers and condition priors across 3 views."""
    score_keys = list(view_biomarkers[0]["scores"].keys())
    prior_keys = list(view_biomarkers[0]["condition_priors"].keys())
    raw_keys = list(view_biomarkers[0]["raw_metrics"].keys())

    merged_scores = {
        k: round(float(np.mean([vb["scores"][k] for vb in view_biomarkers])), 4)
        for k in score_keys
    }
    merged_priors = {
        k: round(float(np.mean([vb["condition_priors"][k] for vb in view_biomarkers])), 4)
        for k in prior_keys
    }
    merged_raw = {}
    for k in raw_keys:
        vals = [vb["raw_metrics"][k] for vb in view_biomarkers]
        if isinstance(vals[0], (int, float)):
            merged_raw[k] = round(float(np.mean(vals)), 4)
        else:
            # Categorical fields (e.g. phototype): keep front/first view value
            merged_raw[k] = vals[0]
    return {
        "scores": merged_scores,
        "raw_metrics": merged_raw,
        "condition_priors": merged_priors,
    }


def extract_view_mesh_and_zones(
    pil_img: Image.Image,
    mesh_engine: FaceMeshEngine,
    skin_parser=None,
) -> dict:
    """Extract 468-point face mesh, optional semantic skin mask, and zone crops."""
    mesh = mesh_engine.analyze(pil_img)
    sem_result = skin_parser.parse(pil_img) if skin_parser is not None else None
    sem_mask = sem_result["skin_mask"] if sem_result is not None else None
    crops, crop_masks = mesh_engine.extract_masked_zones(
        pil_img, mesh, semantic_skin_mask=sem_mask
    )
    cnn_zones = {
        k: v
        for k, v in crops.items()
        if k in ("full_face", "forehead", "under_eye", "lower_face")
    }
    return {
        "mesh": mesh,
        "crops": crops,
        "crop_masks": crop_masks,
        "cnn_zones": cnn_zones,
        "skin_parser_meta": (
            {
                "skin_coverage": sem_result["skin_coverage"],
                "hair_coverage": sem_result["hair_coverage"],
                "glasses_detected": sem_result["glasses_detected"],
            }
            if sem_result is not None
            else None
        ),
        "semantic_skin_mask": sem_mask,
    }


def compute_multiview_biomarkers_and_profile(
    views: Dict[str, Image.Image],
    view_data: Dict[str, dict],
) -> dict:
    """Compute optical CV biomarkers, per-region measurements, symmetry, and FaceProfile."""
    view_meshes: Dict[str, MeshAnalysis] = {}
    view_biomarkers: Dict[str, dict] = {}
    view_region_stats: Dict[str, dict] = {}

    for view_name in views.keys():
        data = view_data[view_name]
        mesh: MeshAnalysis = data["mesh"]
        view_meshes[view_name] = mesh

        bio = compute_skin_biomarkers(data["cnn_zones"], zone_masks=data["crop_masks"])
        view_biomarkers[view_name] = bio

        reg_stats = compute_region_measurements(data["crops"], zone_masks=data["crop_masks"])
        view_region_stats[view_name] = reg_stats

    front_mesh = view_meshes.get("front") or next(iter(view_meshes.values()))
    front_regs = view_region_stats.get("front") or next(iter(view_region_stats.values()))

    # Compute bilateral skin symmetry from left_cheek vs right_cheek
    l_cheek = front_regs.get("left_cheek") or view_region_stats.get("left", {}).get("left_cheek")
    r_cheek = front_regs.get("right_cheek") or view_region_stats.get("right", {}).get("right_cheek")

    redness_diff = 0.0
    pigment_diff = 0.0
    skin_symmetry = 1.0
    if l_cheek and r_cheek:
        redness_diff = round(abs(l_cheek["lab_a_mean"] - r_cheek["lab_a_mean"]), 2)
        pigment_diff = round(abs(l_cheek["lab_l_mean"] - r_cheek["lab_l_mean"]), 2)
        skin_symmetry = round(
            max(0.0, min(1.0, 1.0 - (redness_diff / 25.0 + pigment_diff / 40.0) / 2.0)),
            3,
        )

    geom_sym = front_mesh.proportions.get("geometric_symmetry", 0.0)
    overall_sym = round((geom_sym + skin_symmetry) / 2.0, 3)

    face_profile = {
        "views_captured": list(views.keys()),
        "landmarks_per_view": {
            k: {
                "face_detected": m.face_detected,
                "landmark_count": m.landmark_count,
                "pose": {"yaw_deg": m.yaw_deg, "pitch_deg": m.pitch_deg, "roll_deg": m.roll_deg},
            }
            for k, m in view_meshes.items()
        },
        "proportions": front_mesh.proportions,
        "symmetry": {
            "geometric_symmetry": geom_sym,
            "bilateral_skin_symmetry": skin_symmetry,
            "overall_symmetry": overall_sym,
            "left_right_redness_delta_a": redness_diff,
            "left_right_lightness_delta_l": pigment_diff,
        },
        "region_measurements": front_regs,
    }

    merged_bio = _merge_biomarkers(list(view_biomarkers.values()))
    return {
        "face_profile": face_profile,
        "cv_biomarkers": merged_bio,
        "view_biomarkers": view_biomarkers,
    }


def run_multiview_onnx_inference(
    view_cnn_zones: Dict[str, Dict[str, Image.Image]],
    view_biomarkers: Dict[str, dict],
    model_engine: SkinModelEngine,
) -> dict:
    """Run ONNX inference per view and aggregate into weighted top-5 conditions & zone map."""
    view_overall_preds: Dict[str, List[dict]] = {}
    merged_zone_analysis: Dict[str, List[dict]] = {}

    for view_name, cnn_zones in view_cnn_zones.items():
        overall_top, zone_res = model_engine.analyze_zones(
            cnn_zones, top_k=15, cv_biomarkers=view_biomarkers[view_name]
        )
        view_overall_preds[view_name] = overall_top
        for z_k, z_v in zone_res.items():
            merged_zone_analysis[f"{view_name}_{z_k}"] = z_v

    # Aggregate condition probabilities across front (0.50), left (0.25), right (0.25)
    view_weights = {"front": 0.50, "left": 0.25, "right": 0.25}
    agg_cond: Dict[str, float] = {}
    total_w = 0.0
    for view_name, preds in view_overall_preds.items():
        w = view_weights.get(view_name, 0.25)
        total_w += w
        for item in preds:
            c = item["condition"]
            agg_cond[c] = agg_cond.get(c, 0.0) + w * float(item["confidence"])

    if total_w > 0:
        for c in agg_cond:
            agg_cond[c] = round(agg_cond[c] / total_w, 4)

    overall_top_5 = [
        {
            "condition": k,
            "confidence": v,
            "severity": "High" if v >= 0.35 else ("Moderate" if v >= 0.15 else "Mild"),
        }
        for k, v in sorted(agg_cond.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    return {
        "overall_conditions": overall_top_5,
        "zone_analysis": merged_zone_analysis,
    }


def build_multiview_face_profile(
    views: Dict[str, Image.Image],
    mesh_engine: FaceMeshEngine,
    model_engine: SkinModelEngine,
    skin_parser=None,
) -> dict:
    """Combine front, left, and right captures into one structured FaceProfile."""
    view_data = {
        view_name: extract_view_mesh_and_zones(pil_img, mesh_engine, skin_parser=skin_parser)
        for view_name, pil_img in views.items()
    }
    bio_profile = compute_multiview_biomarkers_and_profile(views, view_data)
    view_cnn_zones = {
        view_name: data["cnn_zones"]
        for view_name, data in view_data.items()
    }
    onnx_result = run_multiview_onnx_inference(
        view_cnn_zones, bio_profile["view_biomarkers"], model_engine
    )

    front_meta = view_data.get("front", {}).get("skin_parser_meta")
    if front_meta:
        bio_profile["face_profile"]["semantic_skin"] = front_meta

    return {
        "face_profile": bio_profile["face_profile"],
        "overall_conditions": onnx_result["overall_conditions"],
        "cv_biomarkers": bio_profile["cv_biomarkers"],
        "zone_analysis": onnx_result["zone_analysis"],
        "front_semantic_mask": view_data.get("front", {}).get("semantic_skin_mask"),
    }
