"""Local FastAPI server for the Smart Mirror / Kiosk Face Skin Analyzer."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import anyio
import qrcode
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from src.capture_guide import CaptureGuideAgent, CaptureStage
from src.cv_biomarkers import (
    compute_region_measurements,
    compute_skin_biomarkers,
    generate_visual_maps,
)
from src.face_mesh import FaceMeshEngine
from src.face_profile import (
    build_multiview_face_profile,
    compute_multiview_biomarkers_and_profile,
    extract_view_mesh_and_zones,
    run_multiview_onnx_inference,
)
from src.face_quality import FaceAnalyzerPreprocessor
from src.model_engine import SkinModelEngine
from src.recommender import SkincareRecommender
from src.skin_parser import SkinParserEngine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Smart Skin Analyzer Kiosk", version="3.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

preprocessor = FaceAnalyzerPreprocessor()
mesh_engine = FaceMeshEngine(BASE_DIR / "models" / "face_landmarker.task")
capture_guide = CaptureGuideAgent(mesh_engine)
recommender = SkincareRecommender(BASE_DIR / "data" / "products.json")
model_engine: Optional[SkinModelEngine] = None
skin_parser_engine: Optional[SkinParserEngine] = None
_model_lock = threading.Lock()
_parser_lock = threading.Lock()


def get_model() -> SkinModelEngine:
    global model_engine
    if model_engine is None:
        with _model_lock:
            if model_engine is None:
                model_engine = SkinModelEngine(
                    onnx_path=BASE_DIR / "models" / "skin_classifier.onnx",
                    labels_path=BASE_DIR / "models" / "labels.json",
                )
    return model_engine


def get_skin_parser() -> Optional[SkinParserEngine]:
    global skin_parser_engine
    parser_path = BASE_DIR / "models" / "segformer_b0_face_parsing.onnx"
    if not parser_path.exists():
        return None
    if skin_parser_engine is None:
        with _parser_lock:
            if skin_parser_engine is None:
                skin_parser_engine = SkinParserEngine(model_path=parser_path)
    return skin_parser_engine


def _make_qr_data_uri(url: str) -> str:
    qr = qrcode.QRCode(box_size=4, border=1)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


QR_CACHE: Dict[str, str] = {
    p["id"]: _make_qr_data_uri(p["product_url"]) for p in recommender.products
}


def _attach_qr(recommendations: list[dict]) -> None:
    for prod in recommendations:
        prod["qr_data_uri"] = QR_CACHE.get(prod["id"]) or _make_qr_data_uri(prod["product_url"])


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict:
    int8_exists = (BASE_DIR / "models" / "skin_classifier.int8.onnx").exists()
    fp32_exists = (BASE_DIR / "models" / "skin_classifier.onnx").exists()
    ml_exists = (
        (BASE_DIR / "models" / "skin_multilabel.onnx").exists()
        and (BASE_DIR / "models" / "skin_multilabel_meta.json").exists()
    )
    onnx_exists = ml_exists or int8_exists or fp32_exists
    mesh_exists = (BASE_DIR / "models" / "face_landmarker.task").exists()
    parser_exists = (BASE_DIR / "models" / "segformer_b0_face_parsing.onnx").exists()
    provider = model_engine.provider if model_engine is not None else "PENDING"
    model_mode = (
        model_engine.model_mode
        if model_engine is not None
        else ("multilabel_calibrated" if ml_exists else "legacy_softmax")
    )
    precision = (
        model_engine.precision
        if model_engine is not None
        else ("FP32" if ml_exists else ("INT8" if int8_exists else ("FP32" if fp32_exists else "NONE")))
    )
    return {
        "status": "ok",
        "onnx_model_ready": onnx_exists,
        "model_mode": model_mode,
        "model_precision": precision,
        "execution_provider": provider,
        "mediapipe_mesh_ready": mesh_exists,
        "skin_parser_ready": parser_exists,
        "product_count": len(recommender.products),
    }


@app.get("/api/products")
def list_products(condition: Optional[str] = None, budget: str = "all") -> dict:
    items = recommender.products
    if condition:
        cond_up = condition.upper()
        items = [p for p in items if cond_up in p["target_conditions"]]
    if budget != "all":
        items = [p for p in items if p["budget_tier"] == budget]
    return {"products": items}


@app.post("/api/quality-check")
async def quality_check(
    file: UploadFile = File(...),
    stage: CaptureStage = Form("front"),
    mirrored: bool = Form(True),
) -> JSONResponse:
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    guide_result = capture_guide.evaluate_frame(pil_img, stage=stage, mirrored=mirrored)
    return JSONResponse(guide_result)


class RecommendRequest(BaseModel):
    conditions: list[dict]
    skin_type: str = "all"
    budget_tier: str = "all"
    safety_mode: str = "standard"
    ingredient: str = "all"


@app.post("/api/recommend")
def re_recommend(req: RecommendRequest) -> JSONResponse:
    rec_bundle = recommender.recommend(
        detected_conditions=req.conditions[:3],
        skin_type=req.skin_type,
        budget_tier=req.budget_tier,
        safety_mode=req.safety_mode,
        ingredient=req.ingredient,
        max_products=8,
    )
    _attach_qr(rec_bundle["recommendations"])
    return JSONResponse(rec_bundle)


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    skin_type: str = Form("all"),
    budget_tier: str = Form("all"),
    safety_mode: str = Form("standard"),
) -> JSONResponse:
    t0 = time.perf_counter()
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    report, face_box = preprocessor.assess_quality(pil_img)
    mesh = mesh_engine.analyze(pil_img)
    parser = get_skin_parser()
    sem_res = parser.parse(pil_img) if parser is not None else None
    sem_mask = sem_res["skin_mask"] if sem_res is not None else None

    if mesh.face_detected:
        crops, crop_masks = mesh_engine.extract_masked_zones(
            pil_img, mesh, semantic_skin_mask=sem_mask
        )
        cnn_zones = {
            k: v
            for k, v in crops.items()
            if k in ("full_face", "forehead", "under_eye", "lower_face")
        }
        biomarkers = compute_skin_biomarkers(cnn_zones, zone_masks=crop_masks)
        region_stats = compute_region_measurements(crops, zone_masks=crop_masks)
        face_profile = {
            "views_captured": ["front"],
            "landmarks_per_view": {
                "front": {
                    "face_detected": True,
                    "landmark_count": mesh.landmark_count,
                    "pose": {"yaw_deg": mesh.yaw_deg, "pitch_deg": mesh.pitch_deg, "roll_deg": mesh.roll_deg},
                }
            },
            "proportions": mesh.proportions,
            "symmetry": {
                "geometric_symmetry": mesh.proportions.get("geometric_symmetry", 0.0),
            },
            "region_measurements": region_stats,
        }
        if sem_res is not None:
            face_profile["semantic_skin"] = {
                "skin_coverage": sem_res["skin_coverage"],
                "hair_coverage": sem_res["hair_coverage"],
                "glasses_detected": sem_res["glasses_detected"],
            }
    else:
        cnn_zones = preprocessor.extract_zones(pil_img, face_box)
        zone_masks = {"full_face": sem_mask} if sem_mask is not None else None
        biomarkers = compute_skin_biomarkers(cnn_zones, zone_masks=zone_masks)
        face_profile = None

    t_inf = time.perf_counter()
    engine = get_model()
    overall_top, zone_results = engine.analyze_zones(
        cnn_zones, top_k=5, cv_biomarkers=biomarkers
    )
    inference_ms = round((time.perf_counter() - t_inf) * 1000, 1)

    target_conditions = [
        c for c in overall_top if str(c.get("condition", "")).upper() != "HEALTHY SKIN"
    ][:3]
    rec_bundle = recommender.recommend(
        detected_conditions=target_conditions,
        skin_type=skin_type,
        budget_tier=budget_tier,
        safety_mode=safety_mode,
        max_products=6,
    )
    _attach_qr(rec_bundle["recommendations"])
    visual_maps = generate_visual_maps(
        pil_img,
        mesh.overlay_polygons if mesh.face_detected else None,
        semantic_skin_mask=sem_mask,
    )

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return JSONResponse(
        {
            "quality": report.to_dict(),
            "face_profile": face_profile,
            "overall_conditions": overall_top,
            "cv_biomarkers": biomarkers,
            "visual_maps": visual_maps,
            "zone_analysis": zone_results,
            "routine": rec_bundle["routine"],
            "am_routine": rec_bundle["am_routine"],
            "pm_routine": rec_bundle["pm_routine"],
            "conflict_notes": rec_bundle["conflict_notes"],
            "key_actives": rec_bundle["key_actives"],
            "recommendations": rec_bundle["recommendations"],
            "metrics": {
                "inference_ms": inference_ms,
                "total_ms": total_ms,
                "zones_evaluated": len(cnn_zones),
                "mesh_landmarks": mesh.landmark_count,
                "precision": engine.precision,
                "provider": engine.provider,
                "model_mode": engine.model_mode,
                "skin_parser_active": sem_res is not None,
            },
        }
    )


def _decode_multiview_bytes(raw_bytes: Dict[str, bytes]) -> Dict[str, Image.Image]:
    views: Dict[str, Image.Image] = {}
    for name in ("front", "left", "right"):
        raw = raw_bytes[name]
        try:
            views[name] = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid {name} image: {exc}") from exc
    return views


def _build_multiview_payload(
    face_profile: dict,
    overall_conditions: list[dict],
    cv_biomarkers: dict,
    visual_maps: dict,
    zone_analysis: dict,
    rec_bundle: dict,
    inference_ms: float,
    total_ms: float,
    precision: str,
) -> dict:
    return {
        "face_profile": face_profile,
        "overall_conditions": overall_conditions,
        "cv_biomarkers": cv_biomarkers,
        "visual_maps": visual_maps,
        "zone_analysis": zone_analysis,
        "routine": rec_bundle["routine"],
        "am_routine": rec_bundle["am_routine"],
        "pm_routine": rec_bundle["pm_routine"],
        "conflict_notes": rec_bundle["conflict_notes"],
        "key_actives": rec_bundle["key_actives"],
        "recommendations": rec_bundle["recommendations"],
        "metrics": {
            "inference_ms": inference_ms,
            "total_ms": total_ms,
            "zones_evaluated": len(zone_analysis),
            "mesh_landmarks": face_profile["landmarks_per_view"]["front"]["landmark_count"],
            "precision": precision,
        },
    }


@app.post("/api/analyze-multiview")
async def analyze_multiview(
    front: UploadFile = File(...),
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    skin_type: str = Form("all"),
    budget_tier: str = Form("all"),
    safety_mode: str = Form("standard"),
) -> JSONResponse:
    t0 = time.perf_counter()
    raw_bytes = {
        name: await up.read()
        for name, up in (("front", front), ("left", left), ("right", right))
    }
    try:
        views = _decode_multiview_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t_inf = time.perf_counter()
    engine = get_model()
    parser = get_skin_parser()
    mv_result = build_multiview_face_profile(
        views, mesh_engine, engine, skin_parser=parser
    )
    inference_ms = round((time.perf_counter() - t_inf) * 1000, 1)

    front_mesh = mesh_engine.analyze(views["front"])
    visual_maps = generate_visual_maps(
        views["front"],
        front_mesh.overlay_polygons if front_mesh.face_detected else None,
        semantic_skin_mask=mv_result.get("front_semantic_mask"),
    )

    target_conditions = [
        c
        for c in mv_result["overall_conditions"]
        if str(c.get("condition", "")).upper() != "HEALTHY SKIN"
    ][:3]
    rec_bundle = recommender.recommend(
        detected_conditions=target_conditions,
        skin_type=skin_type,
        budget_tier=budget_tier,
        safety_mode=safety_mode,
        max_products=6,
    )
    _attach_qr(rec_bundle["recommendations"])

    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    payload = _build_multiview_payload(
        face_profile=mv_result["face_profile"],
        overall_conditions=mv_result["overall_conditions"],
        cv_biomarkers=mv_result["cv_biomarkers"],
        visual_maps=visual_maps,
        zone_analysis=mv_result["zone_analysis"],
        rec_bundle=rec_bundle,
        inference_ms=inference_ms,
        total_ms=total_ms,
        precision=engine.precision,
    )
    return JSONResponse(payload)


@app.post("/api/analyze-multiview/stream")
async def analyze_multiview_stream_ndjson(
    front: UploadFile = File(...),
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    skin_type: str = Form("all"),
    budget_tier: str = Form("all"),
    safety_mode: str = Form("standard"),
) -> StreamingResponse:
    """Additive NDJSON endpoint streaming real 8-stage pipeline progress."""
    raw_bytes = {
        name: await up.read()
        for name, up in (("front", front), ("left", left), ("right", right))
    }

    def _run_onnx_stage(
        view_cnn_zones: Dict[str, Dict[str, Image.Image]],
        view_biomarkers: Dict[str, dict],
    ) -> tuple[SkinModelEngine, dict, float]:
        t_inf = time.perf_counter()
        engine = get_model()
        onnx_res = run_multiview_onnx_inference(view_cnn_zones, view_biomarkers, engine)
        inf_ms = round((time.perf_counter() - t_inf) * 1000, 1)
        return engine, onnx_res, inf_ms

    def _run_recommendations_stage(conditions: list[dict]) -> dict:
        rec_bundle = recommender.recommend(
            detected_conditions=conditions,
            skin_type=skin_type,
            budget_tier=budget_tier,
            safety_mode=safety_mode,
            max_products=6,
        )
        _attach_qr(rec_bundle["recommendations"])
        return rec_bundle

    async def event_stream():
        t0 = time.perf_counter()
        try:
            # Stage 1: Decoding
            views = await anyio.to_thread.run_sync(_decode_multiview_bytes, raw_bytes)
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "decoding",
                    "step": 1,
                    "total_steps": 8,
                    "percent": 10,
                    "label": "Validating & decoding 3-view captures",
                }
            ) + "\n"

            # Stage 2: Front Mesh + Semantic Skin Parsing
            parser = get_skin_parser()
            front_data = await anyio.to_thread.run_sync(
                extract_view_mesh_and_zones, views["front"], mesh_engine, parser
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "front_mesh",
                    "step": 2,
                    "total_steps": 8,
                    "percent": 22,
                    "label": "Extracting Front 468-point mesh & semantic skin mask",
                }
            ) + "\n"

            # Stage 3: Left Mesh
            left_data = await anyio.to_thread.run_sync(
                extract_view_mesh_and_zones, views["left"], mesh_engine, parser
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "left_mesh",
                    "step": 3,
                    "total_steps": 8,
                    "percent": 35,
                    "label": "Extracting Left profile mesh & skin mask",
                }
            ) + "\n"

            # Stage 4: Right Mesh
            right_data = await anyio.to_thread.run_sync(
                extract_view_mesh_and_zones, views["right"], mesh_engine, parser
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "right_mesh",
                    "step": 4,
                    "total_steps": 8,
                    "percent": 48,
                    "label": "Extracting Right profile mesh",
                }
            ) + "\n"

            # Stage 5: Biomarkers & FaceProfile
            view_data = {"front": front_data, "left": left_data, "right": right_data}
            bio_profile = await anyio.to_thread.run_sync(
                compute_multiview_biomarkers_and_profile, views, view_data
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "biomarkers",
                    "step": 5,
                    "total_steps": 8,
                    "percent": 62,
                    "label": "Computing optical CV biomarkers & region measurements",
                }
            ) + "\n"

            # Stage 6: ONNX Inference
            view_cnn_zones = {k: v["cnn_zones"] for k, v in view_data.items()}
            engine, onnx_result, inference_ms = await anyio.to_thread.run_sync(
                _run_onnx_stage, view_cnn_zones, bio_profile["view_biomarkers"]
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "onnx_inference",
                    "step": 6,
                    "total_steps": 8,
                    "percent": 78,
                    "label": "Running INT8 ONNX multi-view skin inference",
                }
            ) + "\n"

            # Stage 7: Visual Maps (reusing front_data["mesh"] & semantic skin mask)
            front_mesh = front_data["mesh"]
            visual_maps = await anyio.to_thread.run_sync(
                generate_visual_maps,
                views["front"],
                front_mesh.overlay_polygons if front_mesh.face_detected else None,
                front_data.get("semantic_skin_mask"),
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "visual_maps",
                    "step": 7,
                    "total_steps": 8,
                    "percent": 90,
                    "label": "Generating facial zone, redness & oiliness maps",
                }
            ) + "\n"

            # Stage 8: Recommendations
            target_conditions = [
                c
                for c in onnx_result["overall_conditions"]
                if str(c.get("condition", "")).upper() != "HEALTHY SKIN"
            ][:3]
            rec_bundle = await anyio.to_thread.run_sync(
                _run_recommendations_stage, target_conditions
            )
            yield json.dumps(
                {
                    "type": "progress",
                    "stage": "recommendations",
                    "step": 8,
                    "total_steps": 8,
                    "percent": 96,
                    "label": "Building personalized AM/PM skincare routine",
                }
            ) + "\n"

            total_ms = round((time.perf_counter() - t0) * 1000, 1)
            payload = _build_multiview_payload(
                face_profile=bio_profile["face_profile"],
                overall_conditions=onnx_result["overall_conditions"],
                cv_biomarkers=bio_profile["cv_biomarkers"],
                visual_maps=visual_maps,
                zone_analysis=onnx_result["zone_analysis"],
                rec_bundle=rec_bundle,
                inference_ms=inference_ms,
                total_ms=total_ms,
                precision=engine.precision,
            )
            yield json.dumps({"type": "complete", "percent": 100, "result": payload}) + "\n"
        except ValueError as exc:
            yield json.dumps({"type": "error", "status_code": 400, "detail": str(exc)}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "status_code": 500, "detail": str(exc)}) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze-multiview-stream")
async def analyze_multiview_stream(
    front: UploadFile = File(...),
    left: UploadFile = File(...),
    right: UploadFile = File(...),
    skin_type: str = Form("all"),
    budget_tier: str = Form("all"),
    safety_mode: str = Form("standard"),
) -> StreamingResponse:
    """Additive SSE endpoint streaming real pipeline progress across 3-view analysis."""
    raw_views: Dict[str, bytes] = {}
    for name, up in (("front", front), ("left", left), ("right", right)):
        raw_views[name] = await up.read()

    def event_stream():
        t0 = time.perf_counter()
        yield f"data: {json.dumps({'step': 1, 'progress': 20, 'message': 'Decoding 3 facial captures & running 468-landmark mesh...'})}\n\n"

        views: Dict[str, Image.Image] = {}
        for name, raw in raw_views.items():
            views[name] = Image.open(io.BytesIO(raw)).convert("RGB")

        yield f"data: {json.dumps({'step': 2, 'progress': 50, 'message': 'Parsing skin mask, computing CIE L*a*b* biomarkers & running CUDA ONNX...'})}\n\n"
        t_inf = time.perf_counter()
        engine = get_model()
        parser = get_skin_parser()
        mv_result = build_multiview_face_profile(
            views, mesh_engine, engine, skin_parser=parser
        )
        inference_ms = round((time.perf_counter() - t_inf) * 1000, 1)

        yield f"data: {json.dumps({'step': 3, 'progress': 80, 'message': 'Generating optical overlays & personalizing AM/PM regimen...'})}\n\n"
        front_mesh = mesh_engine.analyze(views["front"])
        visual_maps = generate_visual_maps(
            views["front"],
            front_mesh.overlay_polygons if front_mesh.face_detected else None,
            semantic_skin_mask=mv_result.get("front_semantic_mask"),
        )
        target_conditions = [
            c
            for c in mv_result["overall_conditions"]
            if str(c.get("condition", "")).upper() != "HEALTHY SKIN"
        ][:3]
        rec_bundle = recommender.recommend(
            detected_conditions=target_conditions,
            skin_type=skin_type,
            budget_tier=budget_tier,
            safety_mode=safety_mode,
            max_products=8,
        )
        _attach_qr(rec_bundle["recommendations"])
        total_ms = round((time.perf_counter() - t0) * 1000, 1)

        payload = {
            "step": 4,
            "progress": 100,
            "message": "Analysis complete.",
            "result": {
                "face_profile": mv_result["face_profile"],
                "overall_conditions": mv_result["overall_conditions"],
                "cv_biomarkers": mv_result["cv_biomarkers"],
                "visual_maps": visual_maps,
                "zone_analysis": mv_result["zone_analysis"],
                "routine": rec_bundle["routine"],
                "am_routine": rec_bundle["am_routine"],
                "pm_routine": rec_bundle["pm_routine"],
                "conflict_notes": rec_bundle["conflict_notes"],
                "key_actives": rec_bundle["key_actives"],
                "recommendations": rec_bundle["recommendations"],
                "metrics": {
                    "inference_ms": inference_ms,
                    "total_ms": total_ms,
                    "zones_evaluated": len(mv_result["zone_analysis"]),
                    "mesh_landmarks": mv_result["face_profile"]["landmarks_per_view"]["front"]["landmark_count"],
                    "precision": engine.precision,
                },
            },
        }
        yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app_local:app", host="0.0.0.0", port=8000, reload=False)
