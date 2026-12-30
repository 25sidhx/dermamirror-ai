# DermaMirror AI — Architecture & AI/CV Redesign Proposal

> **Scope & Evidence Policy:** This proposal is a pure architectural, computer-vision, and engineering design specification based strictly on direct inspection of the `face_problems_analyzer` codebase and verified primary external sources (papers, official framework documentation, and manufacturer hardware specifications). **No application code has been modified**, and **zero unmeasured latency, FPS, or accuracy projections are presented as benchmark facts**—all target performance metrics are explicitly separated into empirical verification benchmarks to run in Phase 1 (`trtexec` and ONNX Runtime test harnesses).

---

## 1. Executive Overview

**DermaMirror AI** currently exists as a two-generation repository:
1. An untracked **v3.0.0 FastAPI Smart Mirror prototype** (`app_local.py`, `src/*`, `static/index.html`, `scripts/*`, `data/products.json`, `wiki/*`) offering guided 3-stage webcam capture (`front`, `left`, `right`), MediaPipe 468-landmark anatomical zone masking, OpenCV colorimetry/texture heuristics, ONNX Runtime inference, and QR-linked skincare recommendations.
2. A tracked **legacy Gradio / fastai Hugging Face Space** (`app.py`, `export.pkl`, `Face Problems.ipynb`, `recommendation.xlsx`, `requirements.txt`) from which the current classifier weights originate.

While the v3.0.0 prototype demonstrates a compelling end-to-end Smart Mirror user experience, deep inspection reveals structural bottlenecks that prevent reliable clinical-grade skin analysis, hardware acceleration, and multi-session tracking:
- **Runtime & Concurrency:** Synchronous PIL/OpenCV/MediaPipe/ONNX work executes inside `async def` FastAPI routes (`app_local.py:99-243`), `get_model()` initializes without thread locking (`app_local.py:38-45`), live webcam guidance polls HTTP `multipart/form-data` every `700 ms` (`static/index.html:529`), and `SkinModelEngine` hardcodes `providers=["CPUExecutionProvider"]` (`src/model_engine.py:51`) while preferring dynamically quantized `QUInt8` weights (`scripts/quantize_onnx.py:22-26`)—completely bypassing the host RTX 3050 GPU.
- **Computer Vision & Colorimetry:** Redundant face detection runs both OpenCV Haar cascades (`src/face_quality.py`) and MediaPipe `FaceLandmarker` (`src/face_mesh.py`); Gray-World white balancing runs up to three times per image, including independent per-crop white balance over mean-filled polygon bounding boxes (`src/cv_biomarkers.py:137`, `src/face_mesh.py:97-100`) that distorts inter-zone luminance contrast; OpenCV `uint8` LAB values are used without true CIE scaling or $\text{ITA}^\circ$ skin-tone normalization; specular glare is unseparated; and static 468-point polygons leak beards, eyeglasses, and bangs.
- **AI Classifier & Calibration:** `export.pkl` (`models/skin_classifier.onnx`) is a fastai ResNet-50 trained on 4,779 DuckDuckGo images (`Face Problems.ipynb` Cells 2, 5, 11, 12) with **`error_rate = 0.486373` (51.36% validation accuracy)**, no healthy-skin class, uncalibrated softmax over co-occurring skin conditions, train/inference white-balance shift, and asymmetric 11-of-15-class heuristic fusion (`src/model_engine.py:126-130`).
- **Recommender, Privacy & Persistence:** Zero database or longitudinal history exists; `data/products.json` has 15 items with empty tier categories (e.g., 0 `premium` cleansers/serums/eye care), ignores `avoid_if` active-ingredient contraindications, mixes AM/PM actives, and `static/index.html:7-9` loads external Google Fonts that break strict offline kiosk operation.

---

## 2. Hardware Priority Matrix

Architecture and model choices prioritize **Phase 1 (Laptop/PC RTX 3050 Prototype)** first, while establishing clean execution seams so **Phase 2 (Wall-Mounted Smart Mirror Kiosk)** deploys cleanly without rewriting business logic—all under strict **privacy-first, offline-capable local operation**.

| Dimension | Phase 1: Primary Prototype Target | Phase 2A: Kiosk Edge CPU / NPU Target | Phase 2B: Kiosk Edge GPU Target |
|---|---|---|---|
| **Hardware Platform** | **NVIDIA RTX 3050** Laptop (4 GB / 6 GB GDDR6, Ampere SM 8.6, 35–80W TGP; 3050 A Ada variant) or Desktop (6 GB / 8 GB GDDR6, up to 224 GB/s) | **Raspberry Pi 4B** (BCM2711 Cortex-A72 @ 1.8 GHz, CPU-only) or **Raspberry Pi 5** (BCM2712 Cortex-A76 @ 2.4 GHz) + optional **AI Kit (Hailo-8L, 13 TOPS)** or **AI HAT+ (Hailo-8, 26 TOPS)** | **NVIDIA Jetson Orin Nano** (4 GB / 8 GB LPDDR5; 6-core Cortex-A78AE; 512 / 1,024 Ampere CUDA cores; **40–67 sparse INT8 TOPS** in Super Mode up to 25W) |
| **OS & Serving Runtime** | Windows/Linux single-process FastAPI + `lifespan` + `anyio.to_thread.run_sync` + `asyncio.Semaphore(1)` GPU gate (avoids Triton's Windows server removal in 26.06 and Ray Serve's ~300–600 MB RAM overhead) | Linux ARM64 single-process FastAPI + bounded CPU/NPU worker | Linux JetPack single-process FastAPI + bounded GPU worker |
| **Inference Backend** | `onnxruntime-gpu` (`TensorrtExecutionProvider` FP16 + versioned `trt_engine_cache` + `trt_max_workspace_size <= 512 MiB` + `CUDAExecutionProvider` fallback + `IOBinding`) | ORT `CPUExecutionProvider` (ARM64 NEON/MLAS) or source-built `ACLExecutionProvider`; **HailoRT `.hef`** runner for Pi 5 AI Kit / AI HAT+ (Note: `OpenVINOExecutionProvider` is Intel-only) | `onnxruntime-gpu` (`TensorrtExecutionProvider` FP16/INT8 + `CUDAExecutionProvider`; engine cache rebuilt on SM 8.7) |
| **Quantization & Precision** | **FP16** (TensorRT EP / CUDA EP) with bounded batch size (`<= 4` zones on 4 GB VRAM) | **Static QDQ INT8** (`CalibrationDataReader`, per-channel `Conv`) for CPU/ARM determinism; x86 Hailo DFC `.hef` compilation for Hailo-8L/8 | **FP16** or **Static QDQ INT8** calibrated for TensorRT |
| **Live Alignment Path** | Browser `@mediapipe/tasks-vision` WebGL `VIDEO` mode (avoids Windows Python MediaPipe missing GPU delegate) **or** binary WebSocket (`drop-oldest` 1-slot buffer) | Browser WebGL `VIDEO` (if GPU-capable kiosk browser) or binary WebSocket throttled to Pi CPU/NPU budget | Browser WebGL or Python `FaceLandmarker` `VIDEO` mode / CUDA-backed preprocessing |
| **Local Storage & Privacy** | Local **SQLite WAL + `sqlcipher3`** (AES-256) + **AES-256-GCM** encrypted image/heatmap blobs + local bundled fonts/JS | Same `sqlcipher3` + AES-256-GCM storage on local NVMe/SD (never NFS/SMB for WAL) with strict retention pruning | Same `sqlcipher3` + AES-256-GCM storage on local NVMe with retention pruning |

---

## 3. Key Findings Summary

1. **Deep-Module Refactoring Beats Monolithic Scripts:** Separating `app_local.py` into thin boundary routers (Pydantic v2 `strict=True`, RFC 9457 errors) backed by deep domain modules (`CaptureQualityGate`, `VisionPipeline`, `OpticalBiomarkerEngine`, `InferenceSessionPort` / `InferenceOrchestrator`, `RegimenPlanner`, `EncryptedSQLCipherStore` / `BlobCipherPort`) eliminates duplicated Haar/MediaPipe quality checks, triple Gray-World WB, and unguarded singletons.
2. **True Colorimetry & Semantic Masking Fix Systemic Biomarker Bugs:** Fixing OpenCV `uint8` LAB scaling to true CIE $L^*a^*b^*$ + $\text{ITA}^\circ$, separating specular glare (Dichromatic Reflection Model / optional cross-polarized ring-light) from diffuse skin before Tsumura ICA chromophore decomposition, and replacing 468-point static polygons with **EasyPortrait** (`CC BY-SA 4.0`, `92.05` skin mIoU with SegFormer-B0) or **SegFace MobileNetV3** prevents beard, eyewear, bangs, and oil-glare corruption.
3. **Multi-Label Backbone + Mathematical Abstention Replaces 51.36% ResNet-50:** Moving from web-scraped single-label ResNet-50 softmax to a multi-label **ConvNeXt-Tiny** / **EfficientNetV2-S** classifier (Phase 1 RTX 3050) distilled to **MobileNetV4** QDQ INT8 (Phase 2) and wrapped in **Temperature Scaling + Energy OOD + $\text{ITA}^\circ$-stratified (Mondrian) Split Conformal Prediction** directly resolves co-occurring condition suppression and overconfident false positives on healthy or poorly framed faces.
4. **Canonical UV Multi-View Alignment Unlocks Honest 3-View & Longitudinal Tracking:** Projecting `front`, `left`, and `right` views onto `canonical_face_model.obj` UV space with angle-based visibility weighting prevents cross-view lesion double-counting and provides aligned coordinates for encrypted local `Δa*`, `ΔITA°`, and wrinkle/pore trend tracking.
5. **Safe Active-Ingredient Routine Scheduling:** Converting `data/products.json` into a normalized SQLite + FTS5 catalog with a deterministic AM/PM contraindication graph (e.g., separating Retinoids from AHA/BHA, Benzoyl Peroxide, and L-Ascorbic Acid; enforcing pregnancy/barrier rules) fixes silent unsafe stacking in `src/recommender.py`.

---

## 4. Document Navigation Index

| Document | Requirement | Contents |
|---|---|---|
| [**01 — Backend Architecture Analysis & Redesign**](./01-backend-architecture-analysis.md) | **R1** | Line-cited audit of all 13+ codebase files, concurrency/inference/colorimetry/UI flaws, and redesigned modular FastAPI + ORT + WebSocket/SSE + SQLCipher + FTS5 architecture |
| [**02 — AI & Computer Vision Pipeline**](./02-ai-cv-pipeline.md) | **R2** | End-to-end CV/AI critique and multi-approach comparisons across face alignment/UV unwrapping, semantic skin segmentation, optical biomarkers, classification/uncertainty/OOD, and 10 open-source datasets |
| [**03 — 10 Innovative Practical Features**](./03-innovative-features.md) | **R3** | 10 implementable smart-mirror, CV, skincare-safety, longitudinal, and edge-AI features with user value, architecture hooks, and feasibility rationale |
| [**04 — Technical Evaluation & Final Architecture**](./04-technical-evaluation-and-architecture.md) | **R4 (Parts 1 & 2)** | Mandatory 7-point evaluation matrix for every major recommendation + complete module tree, Mermaid diagrams, REST/WS/SSE contracts, SQLCipher/blob schema, inference pipeline, and phased roadmap |
| [**05 — Ranked Top 5 Highest-Impact Improvements**](./05-ranked-top-5.md) | **R4 (Part 3)** | Top 5 improvements ranked #1–#5 by Technical Value, Implementation Feasibility, and Final-Year Project Demo Potential |
