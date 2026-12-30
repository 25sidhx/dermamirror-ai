use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Query, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use image::{DynamicImage, GrayImage, RgbImage};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};

use crate::capture_guide::{self, CaptureStage};
use crate::cv_biomarkers::{self, RegionStats, SkinBiomarkers};
use crate::face_profile::{
    self, ConditionScore as ProfileConditionScore, FaceProfile, SemanticSkinMeta, ViewLandmarkMeta,
};
use crate::face_quality;
use crate::recommender::{ConditionScore, RecommendationBundle};
use crate::skin_parser::SkinParseResult;
use crate::state::AppState;

const VISUAL_MAP_MAX_WIDTH: u32 = 640;

pub fn build_router(state: AppState) -> Router {
    let static_dir = state.static_dir.clone();
    let index_file = state.index_path();

    Router::new()
        .route_service("/", ServeFile::new(index_file))
        .nest_service("/static", ServeDir::new(static_dir))
        .route("/api/health", get(health))
        .route("/api/products", get(list_products))
        .route("/api/quality-check", post(quality_check))
        .route("/api/recommend", post(re_recommend))
        .route("/api/analyze", post(analyze))
        .route("/api/analyze-multiview", post(analyze_multiview))
        .route(
            "/api/analyze-multiview/stream",
            post(analyze_multiview_stream_ndjson),
        )
        .route(
            "/api/analyze-multiview-stream",
            post(analyze_multiview_stream_sse),
        )
        .layer(DefaultBodyLimit::max(50 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(json!({ "detail": detail.into() }))).into_response()
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn decode_rgb_image(bytes: &[u8], label: &str) -> Result<RgbImage, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("Invalid {label} image: {e}"))?;
    Ok(img.to_rgb8())
}

fn zones_to_dynamic(zones: &HashMap<String, RgbImage>) -> HashMap<String, DynamicImage> {
    zones
        .iter()
        .map(|(k, v)| (k.clone(), DynamicImage::ImageRgb8(v.clone())))
        .collect()
}

fn sem_to_gray(sem: &SkinParseResult) -> Option<GrayImage> {
    GrayImage::from_raw(sem.width, sem.height, sem.skin_mask.clone())
}

fn sem_to_meta(sem: &SkinParseResult) -> SemanticSkinMeta {
    SemanticSkinMeta {
        skin_coverage: sem.skin_coverage as f64,
        hair_coverage: sem.hair_coverage as f64,
        glasses_detected: sem.glasses_detected,
    }
}

fn attach_qr_to_bundle(state: &AppState, rec_bundle: &mut RecommendationBundle) {
    state.qr_cache.attach_qr(&mut rec_bundle.recommendations);
}

fn values_to_condition_scores(values: &[Value]) -> Vec<ConditionScore> {
    values
        .iter()
        .filter_map(|v| {
            let condition = v.get("condition")?.as_str()?.to_string();
            let confidence = v.get("confidence")?.as_f64().unwrap_or(0.0);
            Some(ConditionScore {
                condition,
                confidence,
            })
        })
        .collect()
}

fn values_to_profile_conditions(values: &[Value]) -> Vec<ProfileConditionScore> {
    values
        .iter()
        .filter_map(|v| {
            let condition = v.get("condition")?.as_str()?.to_string();
            let confidence = v.get("confidence")?.as_f64().unwrap_or(0.0);
            let severity = v
                .get("severity")
                .and_then(Value::as_str)
                .map(|s| s.to_string())
                .unwrap_or_else(|| {
                    if confidence >= 0.35 {
                        "High".to_string()
                    } else if confidence >= 0.15 {
                        "Moderate".to_string()
                    } else {
                        "Mild".to_string()
                    }
                });
            Some(ProfileConditionScore {
                condition,
                confidence,
                severity,
            })
        })
        .collect()
}

fn build_single_view_profile(
    region_stats: HashMap<String, RegionStats>,
    semantic_meta: Option<SemanticSkinMeta>,
) -> Value {
    let geom_sym = 0.0;
    let sym = face_profile::compute_symmetry(&region_stats, None, None, geom_sym);
    let mut landmarks = HashMap::new();
    landmarks.insert(
        "front".to_string(),
        ViewLandmarkMeta {
            face_detected: false,
            landmark_count: 0,
            pose: capture_guide::HeadPose {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
        },
    );
    let fp = FaceProfile {
        views_captured: vec!["front".to_string()],
        landmarks_per_view: landmarks,
        proportions: HashMap::new(),
        symmetry: sym,
        region_measurements: region_stats,
        semantic_skin: semantic_meta,
    };
    serde_json::to_value(&fp).unwrap_or_else(|_| json!({}))
}

fn build_multiview_payload(
    fp: &FaceProfile,
    overall_conditions: &[ProfileConditionScore],
    cv_bio: &SkinBiomarkers,
    visual_maps: &cv_biomarkers::VisualMaps,
    zone_analysis: &Value,
    rec_bundle: &RecommendationBundle,
    inference_ms: f64,
    total_ms: f64,
    precision: &str,
) -> Value {
    let zones_evaluated = zone_analysis.as_object().map(|m| m.len()).unwrap_or(0);
    let mesh_landmarks = fp
        .landmarks_per_view
        .get("front")
        .map(|m| m.landmark_count)
        .unwrap_or(0);

    json!({
        "face_profile": fp,
        "overall_conditions": overall_conditions,
        "cv_biomarkers": cv_bio,
        "visual_maps": visual_maps,
        "zone_analysis": zone_analysis,
        "routine": rec_bundle.routine,
        "am_routine": rec_bundle.am_routine,
        "pm_routine": rec_bundle.pm_routine,
        "conflict_notes": rec_bundle.conflict_notes,
        "key_actives": rec_bundle.key_actives,
        "recommendations": rec_bundle.recommendations,
        "metrics": {
            "inference_ms": inference_ms,
            "total_ms": total_ms,
            "zones_evaluated": zones_evaluated,
            "mesh_landmarks": mesh_landmarks,
            "precision": precision,
        }
    })
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(state.health_snapshot())
}

#[derive(Debug, Deserialize)]
struct ProductsQuery {
    condition: Option<String>,
    budget: Option<String>,
}

async fn list_products(
    State(state): State<AppState>,
    Query(query): Query<ProductsQuery>,
) -> Json<Value> {
    let budget = query.budget.unwrap_or_else(|| "all".to_string());
    let items = state
        .recommender
        .list_products(query.condition.as_deref(), &budget);
    Json(json!({ "products": items }))
}

async fn quality_check(mut multipart: Multipart) -> Response {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut stage = "front".to_string();
    let mut mirrored = true;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                if let Ok(data) = field.bytes().await {
                    file_bytes = Some(data.to_vec());
                }
            }
            "stage" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        stage = txt.trim().to_string();
                    }
                }
            }
            "mirrored" => {
                if let Ok(txt) = field.text().await {
                    let lower = txt.trim().to_lowercase();
                    mirrored = matches!(lower.as_str(), "true" | "1" | "yes" | "on");
                }
            }
            _ => {}
        }
    }

    let Some(raw) = file_bytes else {
        return json_error(StatusCode::BAD_REQUEST, "Missing file field");
    };

    let rgb = match decode_rgb_image(&raw, "capture") {
        Ok(i) => i,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let stage_enum = CaptureStage::from_str_lossy(&stage);
    let res = tokio::task::spawn_blocking(move || {
        capture_guide::evaluate_frame(&rgb, stage_enum, mirrored, None, None, 0, None)
    })
    .await;

    match res {
        Ok(payload) => Json(serde_json::to_value(payload).unwrap_or_else(|_| json!({}))).into_response(),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Task failed: {e}")),
    }
}

#[derive(Debug, Deserialize)]
struct RecommendRequest {
    conditions: Vec<Value>,
    #[serde(default = "default_all")]
    skin_type: String,
    #[serde(default = "default_all")]
    budget_tier: String,
    #[serde(default = "default_standard")]
    safety_mode: String,
    #[serde(default = "default_all")]
    ingredient: String,
}

fn default_all() -> String {
    "all".to_string()
}

fn default_standard() -> String {
    "standard".to_string()
}

async fn re_recommend(
    State(state): State<AppState>,
    Json(req): Json<RecommendRequest>,
) -> Json<Value> {
    let scores = values_to_condition_scores(&req.conditions[..req.conditions.len().min(3)]);
    let mut rec_bundle = state.recommender.recommend(
        &scores,
        &req.skin_type,
        &req.budget_tier,
        &req.safety_mode,
        &req.ingredient,
        8,
    );
    attach_qr_to_bundle(&state, &mut rec_bundle);
    Json(serde_json::to_value(&rec_bundle).unwrap_or_else(|_| json!({})))
}

async fn analyze(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    let t0 = Instant::now();
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut skin_type = "all".to_string();
    let mut budget_tier = "all".to_string();
    let mut safety_mode = "standard".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "file" => {
                if let Ok(data) = field.bytes().await {
                    file_bytes = Some(data.to_vec());
                }
            }
            "skin_type" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        skin_type = txt.trim().to_string();
                    }
                }
            }
            "budget_tier" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        budget_tier = txt.trim().to_string();
                    }
                }
            }
            "safety_mode" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        safety_mode = txt.trim().to_string();
                    }
                }
            }
            _ => {}
        }
    }

    let Some(raw) = file_bytes else {
        return json_error(StatusCode::BAD_REQUEST, "Missing file field");
    };

    let rgb = match decode_rgb_image(&raw, "input") {
        Ok(i) => i,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let state_clone = state.clone();
    let task_res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (report, face_box) = face_quality::assess_quality(&rgb, None);
        let rgb_zones = face_quality::extract_zones(&rgb, face_box);
        let cnn_zones = zones_to_dynamic(&rgb_zones);

        let parser = state_clone.get_skin_parser();
        let dyn_img = DynamicImage::ImageRgb8(rgb.clone());
        let sem_res = parser.as_ref().and_then(|p| p.parse(&dyn_img).ok());
        let sem_gray = sem_res.as_ref().and_then(sem_to_gray);

        let mut zone_masks: HashMap<String, GrayImage> = HashMap::new();
        if let Some(ref g) = sem_gray {
            zone_masks.insert("full_face".to_string(), g.clone());
        }
        let masks_opt = if zone_masks.is_empty() {
            None
        } else {
            Some(&zone_masks)
        };

        let biomarkers = cv_biomarkers::compute_skin_biomarkers(&rgb_zones, masks_opt);
        let biomarkers_val = serde_json::to_value(&biomarkers).unwrap_or_else(|_| json!({}));
        let region_stats = cv_biomarkers::compute_region_measurements(&rgb_zones, masks_opt);
        let semantic_meta = sem_res.as_ref().map(sem_to_meta);
        let fp_val = build_single_view_profile(region_stats, semantic_meta);

        let t_inf = Instant::now();
        let engine = state_clone.get_model()?;
        let (overall_top, zone_results) =
            engine.analyze_zones(&cnn_zones, 5, Some(&biomarkers_val))?;
        let inference_ms = round1(t_inf.elapsed().as_secs_f64() * 1000.0);

        let top_scores = values_to_condition_scores(&overall_top[..overall_top.len().min(3)]);
        let mut rec_bundle = state_clone.recommender.recommend(
            &top_scores,
            &skin_type,
            &budget_tier,
            &safety_mode,
            "all",
            6,
        );
        attach_qr_to_bundle(&state_clone, &mut rec_bundle);

        let visual_maps = cv_biomarkers::generate_visual_maps(
            &rgb,
            None,
            sem_gray.as_ref(),
            VISUAL_MAP_MAX_WIDTH,
        );
        let total_ms = round1(t0.elapsed().as_secs_f64() * 1000.0);

        Ok(json!({
            "quality": report,
            "face_profile": fp_val,
            "overall_conditions": overall_top,
            "cv_biomarkers": biomarkers,
            "visual_maps": visual_maps,
            "zone_analysis": zone_results,
            "routine": rec_bundle.routine,
            "am_routine": rec_bundle.am_routine,
            "pm_routine": rec_bundle.pm_routine,
            "conflict_notes": rec_bundle.conflict_notes,
            "key_actives": rec_bundle.key_actives,
            "recommendations": rec_bundle.recommendations,
            "metrics": {
                "inference_ms": inference_ms,
                "total_ms": total_ms,
                "zones_evaluated": cnn_zones.len(),
                "mesh_landmarks": 0,
                "precision": engine.precision(),
                "provider": engine.provider(),
                "model_mode": engine.model_mode(),
                "skin_parser_active": sem_res.is_some(),
            }
        }))
    })
    .await;

    match task_res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err(e)) => json_error(StatusCode::INTERNAL_SERVER_ERROR, e),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Task failed: {e}")),
    }
}

struct MultiviewForm {
    front: Vec<u8>,
    left: Vec<u8>,
    right: Vec<u8>,
    skin_type: String,
    budget_tier: String,
    safety_mode: String,
}

async fn parse_multiview_form(mut multipart: Multipart) -> Result<MultiviewForm, String> {
    let mut front = None;
    let mut left = None;
    let mut right = None;
    let mut skin_type = "all".to_string();
    let mut budget_tier = "all".to_string();
    let mut safety_mode = "standard".to_string();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "front" => front = field.bytes().await.ok().map(|b| b.to_vec()),
            "left" => left = field.bytes().await.ok().map(|b| b.to_vec()),
            "right" => right = field.bytes().await.ok().map(|b| b.to_vec()),
            "skin_type" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        skin_type = txt.trim().to_string();
                    }
                }
            }
            "budget_tier" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        budget_tier = txt.trim().to_string();
                    }
                }
            }
            "safety_mode" => {
                if let Ok(txt) = field.text().await {
                    if !txt.trim().is_empty() {
                        safety_mode = txt.trim().to_string();
                    }
                }
            }
            _ => {}
        }
    }

    Ok(MultiviewForm {
        front: front.ok_or_else(|| "Missing front image".to_string())?,
        left: left.ok_or_else(|| "Missing left image".to_string())?,
        right: right.ok_or_else(|| "Missing right image".to_string())?,
        skin_type,
        budget_tier,
        safety_mode,
    })
}

fn empty_landmarks(views: &[&str]) -> HashMap<String, ViewLandmarkMeta> {
    views
        .iter()
        .map(|name| {
            (
                (*name).to_string(),
                ViewLandmarkMeta {
                    face_detected: false,
                    landmark_count: 0,
                    pose: capture_guide::HeadPose {
                        yaw_deg: 0.0,
                        pitch_deg: 0.0,
                        roll_deg: 0.0,
                    },
                },
            )
        })
        .collect()
}

fn run_multiview_core(
    state: &AppState,
    form: &MultiviewForm,
    t0: Instant,
    max_products: usize,
    mut on_progress: impl FnMut(&str, u32, u32, &str),
) -> Result<Value, (u16, String)> {
    let front_img = decode_rgb_image(&form.front, "front").map_err(|e| (400, e))?;
    let left_img = decode_rgb_image(&form.left, "left").map_err(|e| (400, e))?;
    let right_img = decode_rgb_image(&form.right, "right").map_err(|e| (400, e))?;
    on_progress("decoding", 1, 10, "Validating & decoding 3-view captures");

    let parser = state.get_skin_parser();
    let views = [("front", front_img), ("left", left_img), ("right", right_img)];
    let mut view_cnn_zones: HashMap<String, HashMap<String, DynamicImage>> = HashMap::new();
    let mut view_biomarkers_vec: Vec<SkinBiomarkers> = Vec::with_capacity(3);
    let mut view_biomarkers_val: HashMap<String, Value> = HashMap::new();
    let mut view_region_stats: HashMap<String, HashMap<String, RegionStats>> = HashMap::new();
    let mut front_sem_gray: Option<GrayImage> = None;
    let mut front_sem_meta: Option<SemanticSkinMeta> = None;

    let stage_meta = [
        ("front_mesh", 2, 22, "Extracting Front zones & semantic skin mask"),
        ("left_mesh", 3, 35, "Extracting Left profile zones & skin mask"),
        ("right_mesh", 4, 48, "Extracting Right profile zones"),
    ];

    for (idx, (name, rgb)) in views.iter().enumerate() {
        let (_rep, face_box) = face_quality::assess_quality(rgb, None);
        let rgb_zones = face_quality::extract_zones(rgb, face_box);
        let dyn_img = DynamicImage::ImageRgb8(rgb.clone());
        let sem_res = parser.as_ref().and_then(|p| p.parse(&dyn_img).ok());
        let sem_gray = sem_res.as_ref().and_then(sem_to_gray);

        let mut zone_masks: HashMap<String, GrayImage> = HashMap::new();
        if let Some(ref g) = sem_gray {
            zone_masks.insert("full_face".to_string(), g.clone());
        }
        if *name == "front" {
            front_sem_gray = sem_gray;
            front_sem_meta = sem_res.as_ref().map(sem_to_meta);
        }
        let masks_opt = if zone_masks.is_empty() {
            None
        } else {
            Some(&zone_masks)
        };

        let bio = cv_biomarkers::compute_skin_biomarkers(&rgb_zones, masks_opt);
        let bio_val = serde_json::to_value(&bio).unwrap_or_else(|_| json!({}));
        let reg = cv_biomarkers::compute_region_measurements(&rgb_zones, masks_opt);

        view_cnn_zones.insert((*name).to_string(), zones_to_dynamic(&rgb_zones));
        view_biomarkers_vec.push(bio);
        view_biomarkers_val.insert((*name).to_string(), bio_val);
        view_region_stats.insert((*name).to_string(), reg);

        let (stage, step, pct, label) = stage_meta[idx];
        on_progress(stage, step, pct, label);
    }

    let (fp, merged_bio) = face_profile::merge_multiview_profile(
        vec!["front".into(), "left".into(), "right".into()],
        &view_biomarkers_vec,
        &view_region_stats,
        empty_landmarks(&["front", "left", "right"]),
        HashMap::new(),
        front_sem_meta,
    );
    on_progress(
        "biomarkers",
        5,
        62,
        "Computing optical CV biomarkers & region measurements",
    );

    let t_inf = Instant::now();
    let engine = state.get_model().map_err(|e| (500, e))?;
    let mut view_conditions: HashMap<String, Vec<ProfileConditionScore>> = HashMap::new();
    let mut merged_zone_map = serde_json::Map::new();
    for (name, _) in &views {
        let (top, zres) = engine
            .analyze_zones(&view_cnn_zones[*name], 15, Some(&view_biomarkers_val[*name]))
            .map_err(|e| (500, e))?;
        view_conditions.insert((*name).to_string(), values_to_profile_conditions(&top));
        if let Some(obj) = zres.as_object() {
            for (zk, zv) in obj {
                merged_zone_map.insert(format!("{name}_{zk}"), zv.clone());
            }
        }
    }
    let overall_top_5 = face_profile::aggregate_multiview_conditions(&view_conditions);
    let merged_zones = Value::Object(merged_zone_map);
    let inference_ms = round1(t_inf.elapsed().as_secs_f64() * 1000.0);
    on_progress(
        "onnx_inference",
        6,
        78,
        "Running ONNX multi-view skin inference",
    );

    let visual_maps = cv_biomarkers::generate_visual_maps(
        &views[0].1,
        None,
        front_sem_gray.as_ref(),
        VISUAL_MAP_MAX_WIDTH,
    );
    on_progress(
        "visual_maps",
        7,
        90,
        "Generating facial zone, redness & oiliness maps",
    );

    let top_scores: Vec<ConditionScore> = overall_top_5
        .iter()
        .take(3)
        .map(|c| ConditionScore {
            condition: c.condition.clone(),
            confidence: c.confidence,
        })
        .collect();
    let mut rec_bundle = state.recommender.recommend(
        &top_scores,
        &form.skin_type,
        &form.budget_tier,
        &form.safety_mode,
        "all",
        max_products,
    );
    attach_qr_to_bundle(state, &mut rec_bundle);
    on_progress(
        "recommendations",
        8,
        96,
        "Building personalized AM/PM skincare routine",
    );

    let total_ms = round1(t0.elapsed().as_secs_f64() * 1000.0);
    Ok(build_multiview_payload(
        &fp,
        &overall_top_5,
        &merged_bio,
        &visual_maps,
        &merged_zones,
        &rec_bundle,
        inference_ms,
        total_ms,
        engine.precision(),
    ))
}

async fn analyze_multiview(State(state): State<AppState>, multipart: Multipart) -> Response {
    let t0 = Instant::now();
    let form = match parse_multiview_form(multipart).await {
        Ok(f) => f,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let task_res = tokio::task::spawn_blocking(move || {
        run_multiview_core(&state, &form, t0, 6, |_, _, _, _| {})
    })
    .await;

    match task_res {
        Ok(Ok(payload)) => Json(payload).into_response(),
        Ok(Err((code, e))) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            json_error(status, e)
        }
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Task failed: {e}")),
    }
}

async fn analyze_multiview_stream_ndjson(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Response {
    let form = match parse_multiview_form(multipart).await {
        Ok(f) => f,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(32);
    let send_line = |tx: &mpsc::Sender<Result<String, Infallible>>, val: Value| {
        let mut line = val.to_string();
        line.push('\n');
        let _ = tx.blocking_send(Ok(line));
    };

    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let res = run_multiview_core(&state, &form, t0, 6, |stage, step, pct, label| {
            send_line(
                &tx,
                json!({
                    "type": "progress",
                    "stage": stage,
                    "step": step,
                    "total_steps": 8,
                    "percent": pct,
                    "label": label,
                }),
            );
        });
        match res {
            Ok(payload) => send_line(
                &tx,
                json!({
                    "type": "complete",
                    "percent": 100,
                    "result": payload,
                }),
            ),
            Err((status_code, detail)) => send_line(
                &tx,
                json!({
                    "type": "error",
                    "status_code": status_code,
                    "detail": detail,
                }),
            ),
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut resp = Response::new(Body::from_stream(stream));
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    resp
}

async fn analyze_multiview_stream_sse(
    State(state): State<AppState>,
    multipart: Multipart,
) -> Response {
    let form = match parse_multiview_form(multipart).await {
        Ok(f) => f,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e),
    };

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);
    let send_evt = |tx: &mpsc::Sender<Result<Event, Infallible>>, val: Value| {
        let _ = tx.blocking_send(Ok(Event::default().data(val.to_string())));
    };

    let state = Arc::new(state);
    tokio::task::spawn_blocking(move || {
        let t0 = Instant::now();
        let res = run_multiview_core(&state, &form, t0, 8, |_stage, step, pct, label| {
            let mapped = match step {
                1 => Some((1, 20, "Decoding 3 facial captures & extracting zones...")),
                5 => Some((
                    2,
                    50,
                    "Parsing skin mask, computing CIE L*a*b* biomarkers & running ONNX...",
                )),
                7 => Some((
                    3,
                    80,
                    "Generating optical overlays & personalizing AM/PM regimen...",
                )),
                _ => {
                    let _ = (pct, label);
                    None
                }
            };
            if let Some((s, p, msg)) = mapped {
                send_evt(&tx, json!({ "step": s, "progress": p, "message": msg }));
            }
        });
        match res {
            Ok(payload) => send_evt(
                &tx,
                json!({
                    "step": 4,
                    "progress": 100,
                    "message": "Analysis complete.",
                    "result": payload,
                }),
            ),
            Err((status_code, detail)) => send_evt(
                &tx,
                json!({ "error": detail, "status_code": status_code }),
            ),
        }
    });

    Sse::new(ReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
