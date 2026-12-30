# 04 — Technical Evaluation & Complete Final Architecture (Requirement R4)

This document fulfills **Requirement R4 (Parts 1 & 2)**:
- **Part A** provides the mandatory **7-point technical evaluation** for every major recommendation across R1 (Backend), R2 (AI/CV), and all 10 R3 Innovative Features.
- **Part B** specifies the complete target backend architecture, module/folder structure, Mermaid system architecture diagram, REST/WebSocket/SSE API contracts, SQLCipher + encrypted blob storage strategy, end-to-end AI inference pipeline, and phased roadmap.

---

## Part A — 7-Point Technical Evaluation Matrix

Every recommendation below explicitly addresses: (1) Problem solved, (2) How it works, (3) Technologies required, (4) Expected benefits, (5) Implementation complexity, (6) Hardware & performance impact (RTX 3050 Phase 1 first, RPi 4B/5 & Jetson Orin Nano Phase 2), and (7) Limitations & risks.

### A.1 Backend & Serving Recommendations (R1)

#### Rec R1.1 — FastAPI `lifespan`, `anyio.to_thread.run_sync`, Bounded GPU Worker (`asyncio.Semaphore(1)`) & SSE Progress
1. **What problem it solves:** Eliminates asyncio event-loop freezes caused by synchronous PIL/OpenCV/MediaPipe/ONNX work inside `async def` routes (`app_local.py:99-243`), fixes the unlocked `get_model()` race (`app_local.py:38-45`) and arbitrary upload memory exhaustion, and replaces opaque long-running `POST` blocking during 3-view scans.
2. **How it works:** Initializes all engines, caches, and DB pools once during FastAPI `lifespan` startup on `app.state`. Route handlers validate input boundaries asynchronously, return `202 Accepted` (`ScanJobResponse`) for async multi-view scans, stream real-time pipeline stage progress via **Server-Sent Events (`GET /api/v1/scans/{scan_id}/events` using `EventSourceResponse`)**, offload CPU CV work via `anyio.to_thread.run_sync`, and serialize the GPU `InferenceSession` calls (`SegFormer-B0` and `ConvNeXt-Tiny`) through an `asyncio.Semaphore(1)` queue.
3. **Technologies required:** FastAPI `lifespan`, `EventSourceResponse` (SSE), AnyIO `to_thread` / `CapacityLimiter`, `asyncio.Semaphore`, Python `threading.Lock` (or single-owner executor).
4. **Expected benefits:** Non-blocking `/api/v1/health` and UI responsiveness even during heavy 3-view scans; progressive stage feedback (`segmenting` $\to$ `colorimetry` $\to$ `inferring` $\to$ `recommending` $\to$ `completed`); eliminates duplicate model loading and CUDA OOM spikes.
5. **Implementation complexity:** **Low** (pure Python orchestration refactor).
6. **Hardware & performance impact:** *RTX 3050 (Phase 1):* Prevents duplicate ~300–500 MB CUDA contexts on 4 GB Laptop VRAM without Ray Serve's ~300–600 MB RAM overhead or Triton (Windows support removed in 26.06). *RPi 4/5 & Jetson (Phase 2):* Predictable bounded RAM and CPU/GPU saturation without thrashing.
7. **Limitations & risks:** `Semaphore(1)` serializes concurrent GPU requests (acceptable for single-user smart mirror kiosks; multi-user cloud deployments would need queued worker scaling).

#### Rec R1.2 — Hardware-Aware Inference Seam (`InferenceSessionPort`: ORT TRT/CUDA FP16 vs. Static QDQ INT8 vs. Hailo `.hef`)
1. **What problem it solves:** Replaces hardcoded `CPUExecutionProvider` (`src/model_engine.py:51`) and blind dynamic `QUInt8` preference (`scripts/quantize_onnx.py:22-26`) that ignore RTX 3050 Tensor Cores and break TensorRT / ARM QDQ acceleration.
2. **How it works:** Defines a narrow `InferenceSessionPort` seam with hardware-selected adapters: `onnxruntime-gpu` (`TensorrtExecutionProvider` FP16 + versioned `trt_engine_cache` + `trt_max_workspace_size <= 536870912` [256–512 MiB] + `CUDAExecutionProvider` + `IOBinding`) on RTX 3050/Jetson; `CPUExecutionProvider` / source-built `ACLExecutionProvider` with static QDQ INT8 (`CalibrationDataReader`, per-channel `Conv`) on RPi 4/5 CPU; and `HailoRunner` (`.hef`) on RPi 5 AI Kit/HAT+.
3. **Technologies required:** `onnxruntime-gpu` (never co-installed with `onnxruntime`), TensorRT EP, `onnxruntime.quantization.quantize_static` (`QuantFormat.QDQ`), Hailo Dataflow Compiler & HailoRT (Phase 2).
4. **Expected benefits:** Unlocks Ampere Tensor Cores on RTX 3050, enables deterministic ARM INT8 execution in Phase 2, and isolates hardware differences behind one adapter.
5. **Implementation complexity:** **Medium** (adapter factory + static QDQ calibration script + version-keyed TRT cache).
6. **Hardware & performance impact:** *RTX 3050 (Phase 1):* Uses FP16 Tensor Cores and zero-copy `IOBinding`, capping `trt_max_workspace_size <= 512 MiB` per session (overriding ORT's 1 GB default) and using serialized engine cold-builds or pre-built `trtexec` caches so 4 GB laptops running concurrent Windows DWM + browser WebGL `FaceLandmarker` avoid cold-build CUDA OOM (exact ms gains measured via `trtexec` / ORT harness). *Jetson Orin Nano (Phase 2):* Native TRT FP16/INT8 (rebuild `.engine` on SM 8.7). *RPi 5 + Hailo-8L (Phase 2):* Offloads CNN backbone to 13/26 TOPS NPU.
7. **Limitations & risks:** First TensorRT engine build incurs a cold-start delay (mitigated by pre-building via `trtexec` or serializing into `trt_engine_cache_path` keyed by `(model_hash, ort_ver, trt_ver, gpu_arch)`); Hailo `.hef` compilation requires an x86 Linux build host; `OpenVINOExecutionProvider` cannot run on ARM RPi.

#### Rec R1.3 — Boundary Validation (Pydantic v2 `strict=True`), RFC 9457 Errors & Idempotency Keys
1. **What problem it solves:** Replaces raw `Form(...)` strings, unbounded `file.read()`, inconsistent `HTTPException` payloads, and unescaped `innerHTML` error handling (`static/index.html:629, 674, 698, 722-804`).
2. **How it works:** Validates uploads (byte limit, magic bytes, image dimensions) and JSON payloads at API boundaries using pre-compiled Pydantic v2 `TypeAdapter`s (`ConfigDict(strict=True)`), enforces `Idempotency-Key` uniqueness in SQLite for `POST /api/v1/scans`, and maps all failures via a central RFC 9457 `application/problem+json` exception handler.
3. **Technologies required:** Pydantic v2 (`pydantic-core`), Starlette/FastAPI exception handlers, `python-magic` / header byte checks, SQLite unique index.
4. **Expected benefits:** Uniform, machine-parseable error semantics across every endpoint; eliminates duplicate scan persistence on retry storms and stops oversized-image DoS.
5. **Implementation complexity:** **Low**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Negligible Rust-backed validation overhead; prevents wasted GPU/CPU cycles on malformed payloads.
7. **Limitations & risks:** Strict validation rejects malformed legacy clients; all UI callers must update to read RFC 9457 `detail`/`code` safely via `textContent`.

---

### A.2 AI & Computer Vision Recommendations (R2)

#### Rec R2.1 — Unified `FaceLandmarker` (`VIDEO` + Blendshapes) & `YuNet` Detector (Retiring Haar Cascade)
1. **What problem it solves:** Eliminates duplicate Haar + MediaPipe detection (`app_local.py:128-129`), conflicting quality thresholds (`face_quality.py` vs `capture_guide.py`), and profile detection failures above ~15°–20° yaw.
2. **How it works:** Replaces `haarcascade_frontalface_default.xml` with `OpenCV YuNet` (MIT, ~0.88/0.86/0.75 WIDER FACE AP) as coarse fallback and runs unified `FaceLandmarker` (`RUNNING_MODE.VIDEO`, `output_face_blendshapes=True`, `output_facial_transformation_matrixes=True`) for 478 landmarks, pose, and 52 expression blendshapes.
3. **Technologies required:** `mediapipe.tasks.python.vision.FaceLandmarker` (or browser `@mediapipe/tasks-vision`), `cv2.FaceDetectorYN` (`YuNet`).
4. **Expected benefits:** Single source of truth for quality gating, temporal tracking stability, and expression/blink filtering.
5. **Implementation complexity:** **Low**.
6. **Hardware & performance impact:** *RTX 3050:* Browser WebGL offloads live tracking entirely off Python (avoiding Windows Python MediaPipe's missing GPU delegate). *RPi 4/5 & Jetson:* Lower CPU load than running Haar + MediaPipe in parallel.
7. **Limitations & risks:** Windows Python MediaPipe pip wheels lack GPU delegate (`NotImplementedError`), so server-side fallback uses CPU `VIDEO` mode; because `RUNNING_MODE.VIDEO` requires strictly monotonic `timestamp_ms` per stream, `vision/detector.py` must isolate per-WebSocket `VIDEO` handles from the stateless `IMAGE` handle used by `POST /api/v1/scans`; `FaceLandmarker` degrades past ~80° yaw or >8° severe roll.

#### Rec R2.2 — `EasyPortrait` Semantic Skin Segmentation (`SegFormer-B0` / `BiSeNetV2`)
1. **What problem it solves:** Fixes `src/face_mesh.py:219-272` static 468-point polygons that leak beards, mustaches, bangs, and eyeglasses frames into skin crops and colorimetry.
2. **How it works:** Runs `EasyPortrait` (`CC BY-SA 4.0`, `384×384`, 9 classes where `skin` excludes beard) in ONNX Runtime and intersects the `skin` mask with anatomical landmark ROIs before colorimetry or classifier cropping.
3. **Technologies required:** `EasyPortrait` `SegFormer-B0` (`92.05` skin mIoU, `14.19 MB`) for RTX 3050/Jetson, or `BiSeNetV2` (`91.47` skin mIoU, `56.5 MB`, pure CNN) for RPi 5 QDQ INT8 / Hailo `.hef`.
4. **Expected benefits:** Clean skin-only measurements for bearded users and users with bangs/glasses; removes synthetic mean-color padding artifacts (`_crop_masked_region`).
5. **Implementation complexity:** **Medium** (ONNX export + mask intersection + coverage threshold fallback).
6. **Hardware & performance impact:** *RTX 3050:* Fast single-pass FP16 on capture (not every live frame). *RPi 5:* `BiSeNetV2` (56.5 MB FP32, smaller in INT8) runs once per captured view.
7. **Limitations & risks:** Unlike `CC BY-NC-*`, `EasyPortrait`'s `CC BY-SA 4.0` permits commercial use, but **ShareAlike** applies if derivative datasets or trained weights are distributed (proprietary closed-source commercial weights would require internal or permissive-licensed data); eyeglasses rims not explicitly labeled in EasyPortrait may require pairing with an auxiliary eye-region/glasses heuristic or academic `SegFace` evaluation.

#### Rec R2.3 — True CIE $L^*a^*b^*$ + $\text{ITA}^\circ$, DRM Glare Separation, Tsumura ICA & Native Gabor/Hessian/GLCM
1. **What problem it solves:** Fixes OpenCV `uint8` LAB scaling error, triple/per-crop Gray-World WB distortion (`cv_biomarkers.py:12-37, 137, 181-183`), unseparated oil glare corrupting $a^*$/$L^*$, skin-tone bias, and coarse `160×160` Sobel wrinkle proxies.
2. **How it works:** Linearizes sRGB $\to$ CIE XYZ (D65) $\to$ true float CIE $L^*a^*b^*$; computes $\text{ITA}^\circ$ per cheek reference; separates specular $m_s$ (`OILY SKIN`) from diffuse $m_d\mathbf{c}_d$ via DRM; decomposes diffuse skin via Tsumura ICA into hemoglobin & melanin maps; extracts Gabor + Hessian/Frangi + GLCM texture at native ROI resolution.
3. **Technologies required:** NumPy, SciPy, OpenCV, `scikit-image` (or pure-NumPy Gabor/GLCM).
4. **Expected benefits:** Phototype-fair erythema ($\Delta a^*$) and periorbital contrast ($\Delta L^*$, $\Delta\text{ITA}^\circ$); eliminates sebum-glare false positives in pigmentation/redness; crisp wrinkle/pore quantification.
5. **Implementation complexity:** **Medium** (exact colorimetric math + ICA calibration + unit tests against reference color patches).
6. **Hardware & performance impact:** *RTX 3050 & RPi 4/5 / Jetson:* Pure vectorized CPU math executed once per captured view; zero GPU VRAM consumption.
7. **Limitations & risks:** Without a physical cross-polarized light or color-checker card, extreme colored ambient lighting (e.g., warm yellow bathroom bulbs) still shifts absolute white point; relative cheek-vs-zone deltas ($\Delta a^*, \Delta L^*$) mitigate this best.

#### Rec R2.4 — Multi-Label `ConvNeXt-Tiny` / `MobileNetV4` + Temperature Scaling + Energy OOD + Mondrian Split Conformal
1. **What problem it solves:** Replaces the 51.36%-accuracy DuckDuckGo ResNet-50 (`Face Problems.ipynb`), eliminates mutually-exclusive softmax suppression across co-occurring conditions, adds a healthy baseline, and fixes overconfident hallucinations and asymmetric 11/15 fusion (`src/model_engine.py:20-23, 126-130`).
2. **How it works:** Trains a multi-label (`BCEWithLogitsLoss` / asymmetric focal) **ConvNeXt-Tiny** (~28.6M params, MIT) on **SCIN + ACNE04 + SkinCon + EasyPortrait healthy crops**, distills to **MobileNetV4-Conv-M** (~9.2M–9.72M params, Apache 2.0) for Phase 2 RPi/Hailo, applies per-head **Temperature Scaling**, **Energy OOD** gating, and **$\text{ITA}^\circ$-stratified (Mondrian) Split Conformal Prediction** sets $\mathcal{C}(x)$ for equitable coverage across FST I–VI.
3. **Technologies required:** PyTorch, `timm`, `onnxruntime-gpu` / `quantize_static(QDQ)`, SciPy/NumPy calibration scripts.
4. **Expected benefits:** Supports co-occurring conditions + healthy skin; mathematically guarantees finite-sample coverage ($1-\alpha$) per phototype group; safely rejects blurry/non-skin frames.
5. **Implementation complexity:** **High** (data curation, cosmetic-to-clinical label mapping, training, calibration, and QDQ INT8 validation).
6. **Hardware & performance impact:** *RTX 3050 (Phase 1):* ConvNeXt-Tiny FP16 runs cleanly in 4–6 GB VRAM alongside SegFormer-B0 with `trt_max_workspace_size <= 512 MiB`. *RPi 5 (Phase 2):* Distilled MobileNetV4 QDQ INT8 / Hailo `.hef` fits tight ARM/NPU memory and thermal limits.
7. **Limitations & risks:** Public datasets require careful cosmetic label harmonization, mirror-lighting recalibration (bridging `EasyPortrait` webcam / `SCIN` smartphone domain shift), and skin-tone fairness auditing; datasets like Fitzpatrick17k/DermNet carry Non-Commercial licenses and must remain audit-only or isolated from commercial weights.

---

### A.3 Innovative Features Evaluation (All 10 R3 Features)

> *Note:* Features 3, 4, and 5 overlap technically with Recs R2.3, R2.2, and R2.4 above; each of the 10 R3 features is evaluated explicitly below on all 7 sub-points for complete traceability.

#### R3-F1 — Pose- & Blendshape-Gated Hands-Free Mirror Capture (WebGL Pre-Gating + WS Fallback + SSE Progress)
1. **Problem solved:** Eliminates HTTP `700 ms` polling overhead (`static/index.html:529`), mid-blink/talking captures, motion blur, and silent waiting during multi-view analysis.
2. **How it works:** Runs `@mediapipe/tasks-vision` WebGL `VIDEO` mode in browser (or `WS /api/v1/stream/guidance` 1-slot `drop-oldest` fallback on headless kiosks), checking 52 blendshapes (`eyeBlink*`, `jawOpen`), Euler pose, and Laplacian sharpness before triggering capture, then streams scan progress (`segmenting` $\to$ `completed`) over `GET /api/v1/scans/{scan_id}/events` (SSE).
3. **Technologies required:** `@mediapipe/tasks-vision` (self-hosted WASM/GPU), FastAPI WebSockets, `EventSourceResponse` (SSE), `FaceLandmarker`.
4. **Expected benefits:** Zero redundant HTTP multipart framing; crisp, neutral-expression captures across `front`, `left`, `right`; live progress feedback during scan processing.
5. **Implementation complexity:** **Medium**.
6. **Hardware & performance impact:** *RTX 3050:* Offloads live tracking to browser WebGL GPU. *RPi 4/5 & Jetson:* 1-slot `drop-oldest` WS queue prevents RAM bloat and TCP stalls when kiosk CPU lags.
7. **Limitations & risks:** Browser WebGL performance varies on low-end ARM kiosk browsers (necessitating the WebSocket fallback).

#### R3-F2 — Canonical UV 3-View Skin Stitching & Cross-View Lesion Deduplication
1. **Problem solved:** Stops double-counting acne/spots visible in both frontal and 30°-yaw views (`src/face_profile.py:52-89`).
2. **How it works:** Projects vertices `0–467` of `front`, `left`, and `right` frames onto MediaPipe `canonical_face_model.obj` UV space via `cv2.remap`, weighting pixel fusion by surface-normal view cosine ($\cos\theta$).
3. **Technologies required:** OpenCV `cv2.remap`, NumPy, `canonical_face_model.obj` UV topology (or `3DDFA_V2` for >35° angles).
4. **Expected benefits:** Single unified facial skin texture atlas; accurate cheek/jawline coverage without inflated condition counts.
5. **Implementation complexity:** **Medium**.
6. **Hardware & performance impact:** *RTX 3050 & RPi 4/5 / Jetson:* Fast deterministic CPU matrix/remap step executed once per 3-view scan.
7. **Limitations & risks:** Rapid head movement or inconsistent expression between the 3 shots causes seam ghosting (mitigated by R3-F1 blendshape gating).

#### R3-F3 — Phototype-Calibrated ($\text{ITA}^\circ$) Chromophore & Glare-Separated Imaging (+ Optional Cross-Polarized Mode)
1. **Problem solved:** Eliminates skin-tone bias in redness/dark-circle thresholds and prevents oil shine from distorting colorimetry.
2. **How it works:** Applies DRM specular separation ($m_s$ vs diffuse $m_d\mathbf{c}_d$), converts diffuse skin to true CIE $L^*a^*b^*$ + $\text{ITA}^\circ$, runs Tsumura ICA (hemoglobin/melanin), and supports a kiosk cross-polarized ring-light calibration toggle.
3. **Technologies required:** NumPy/SciPy ICA & DRM solver, CIE D65 transforms, optional linear polarizer hardware sheets.
4. **Expected benefits:** Fair multi-phototype biomarkers ($\Delta a^*, \Delta L^*, \Delta\text{ITA}^\circ$) and clinical-looking chromophore separation.
5. **Implementation complexity:** **Medium**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Pure CPU array math; optional polarizer reduces raw sensor brightness slightly (compensated by LED ring intensity).
7. **Limitations & risks:** Software DRM struggles on saturated blown-out sensor pixels (`255,255,255`); exposure gating in R3-F1 prevents highlight clipping.

#### R3-F4 — Beard-, Bangs- & Eyewear-Aware Semantic Skin Masking (`EasyPortrait`)
1. **Problem solved:** Prevents facial hair, bangs, and frames from corrupting `lower_face` / `forehead` / `under_eye` biomarkers (`src/face_mesh.py:219-272`).
2. **How it works:** Intersects `EasyPortrait` semantic `skin` mask (beard-free) with landmark polygons prior to biomarker and CNN crop extraction.
3. **Technologies required:** ONNX `SegFormer-B0` (Phase 1) / `BiSeNetV2` (Phase 2).
4. **Expected benefits:** Accurate skin-only scores regardless of grooming style or accessories; surfaces `valid_skin_coverage` quality signal.
5. **Implementation complexity:** **Medium**.
6. **Hardware & performance impact:** *RTX 3050:* Runs in FP16 on capture. *RPi 5:* Uses `BiSeNetV2` QDQ INT8 / Hailo `.hef` once per scan.
7. **Limitations & risks:** Heavy full beards leave minimal `lower_face` skin pixels; pipeline must report `"insufficient_skin_area"` instead of guessing on tiny masks.

#### R3-F5 — Calibrated Confidence, Energy OOD Rejection & Mondrian Conformal Uncertainty Abstention
1. **Problem solved:** Prevents uncalibrated false alarms on healthy faces, blurry frames, or non-skin inputs (`src/model_engine.py:20-23`).
2. **How it works:** Applies Temperature Scaling, Energy OOD scoring $E(x)$, and $\text{ITA}^\circ$-stratified (Mondrian) Split Conformal set generation $\mathcal{C}(x)$ on classifier logits, returning explicit `"Retake"` or `"Consult Clinician"` states when uncertain.
3. **Technologies required:** NumPy/SciPy calibration metadata JSON bundled beside ONNX weights.
4. **Expected benefits:** Reliable probability calibration (lower ECE), equitable coverage across FST I–VI, and safe clinical/educational abstention behavior.
5. **Implementation complexity:** **Low–Medium**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Zero extra neural forward passes; sub-millisecond post-processing.
7. **Limitations & risks:** Conformal coverage guarantees hold under exchangeability; drastic camera hardware or mirror-lighting changes require recalibrating $T$ and per-stratum $\hat{q}_g$.

#### R3-F6 — Encrypted Local Longitudinal Skin Trajectory & Regimen Efficacy Tracker
1. **Problem solved:** Existing app has zero persistence, making multi-week skincare progress impossible to measure.
2. **How it works:** Persists UV-aligned zone biomarkers ($\Delta a^*$, $\Delta\text{ITA}^\circ$, wrinkle/pore trends), calibrated predictions, and active routines in local **SQLite WAL + `sqlcipher3`**, storing thumbnails/heatmaps as **AES-256-GCM** encrypted blobs with TTL purge.
3. **Technologies required:** `sqlcipher3`, `cryptography` (`AESGCM`), local OS keystore / PIN-derived key (`PBKDF2-SHA512`).
4. **Expected benefits:** Privacy-first longitudinal trend charts on-device without cloud accounts or plaintext biometric photo storage.
5. **Implementation complexity:** **Medium**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Minimal disk/CPU overhead (local storage only; WAL forbidden on network SMB/NFS shares).
7. **Limitations & risks:** Single-writer SQLite WAL contention must be serialized via a DB writer lock/`busy_timeout`; losing the user PIN/key makes encrypted history unrecoverable.

#### R3-F7 — Active-Ingredient Contraindication Graph & AM/PM Routine Scheduler
1. **Problem solved:** `src/recommender.py` ignores `avoid_if` (`data/products.json`), returns all 3 conflicting actives together in `recommendations` (`top_products[:6]`), allows `routine` to pair `cerave-sa-cleanser` with `ordinary-retinol-05` or `ordinary-glycolic-7` without AM/PM separation, and drops sunscreens when top-3 conditions miss sunscreen's `target_conditions`.
2. **How it works:** Queries normalized SQLite ingredient/product tables through a deterministic compatibility graph (Retinoid vs AHA/BHA/BP/Vit-C, pregnancy/barrier hard-blocks), assigning safe AM, PM-A, and PM-B slots plus human-readable exclusion explanations.
3. **Technologies required:** SQLite relational schema, Python deterministic scheduler module.
4. **Expected benefits:** Safe, explainable skincare schedules; eliminates dangerous active stacking and catalog gaps once catalog is expanded.
5. **Implementation complexity:** **Low–Medium**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Sub-millisecond graph evaluation; zero ML load.
7. **Limitations & risks:** Rule quality depends on accurate ingredient tagging in the product catalog; medical disclaimers must state the schedule is educational, not clinical prescription.

#### R3-F8 — Explainable Mirror Heatmap Overlays (Tsumura Chromophores + Grad-CAM)
1. **Problem solved:** Raw percentage bars give users no spatial intuition for *why* a redness, spot, or acne score was produced.
2. **How it works:** Exports final convolutional feature maps (`conv_features`) as a second ONNX output to compute single-pass Grad-CAM maps, combined with Tsumura hemoglobin/melanin and Gabor wrinkle masks rendered onto the mirror overlay.
3. **Technologies required:** ONNX dual-output export, NumPy bilinear upsampling, HTML5 Canvas alpha blending.
4. **Expected benefits:** High visual clarity and trust in live demonstrations; aligns directly with clinical explainability literature.
5. **Implementation complexity:** **Low–Medium**.
6. **Hardware & performance impact:** *RTX 3050:* Negligible overhead on already-computed conv features. *RPi 5 / Hailo:* Optional toggle (Hailo `.hef` output count/dequantization overhead may disable Grad-CAM in eco mode while keeping Tsumura maps).
7. **Limitations & risks:** Grad-CAM spatial resolution on `224×224` crops is coarse (`7×7`), so pairing it with pixel-resolution Tsumura/Gabor overlays is essential for crisp visuals.

#### R3-F9 — Perceptual-Hash Cache & Thermal/Power-Aware Execution Profiles
1. **Problem solved:** Continuous mirror polling heats 35W–80W RTX 3050 laptops and throttles fanless/compact RPi & Jetson kiosks; repeat budget/filter adjustments unnecessarily re-run inference.
2. **How it works:** Uses `imagehash` (`phash`/`dhash`) to skip near-identical frames, `diskcache.FanoutCache` (SHA-256 config-keyed) to cache inference outputs across restarts, and decouples read-only startup `hardware_profile` (`rtx3050_fp16 | jetson_trt | rpi_qdq | rpi_hailo`) from runtime `power_profile` (`performance | eco`) via `PUT /api/v1/system/power-profile`, dynamically bounding FPS and micro-batch size.
3. **Technologies required:** `diskcache.FanoutCache`, `imagehash`, `Pillow`.
4. **Expected benefits:** Instant responses on re-filtered queries, bounded disk usage (`size_limit`), and reduced thermal throttling on laptops/kiosks.
5. **Implementation complexity:** **Low**.
6. **Hardware & performance impact:** *RTX 3050 Laptop:* Prevents sustained high-TGP GPU drain during idle mirror display. *RPi 4/5 & Jetson:* Essential thermal protection under 25W/5V limits.
7. **Limitations & risks:** Aggressive `phash` thresholds could mask subtle expression changes if not bypassed when user explicitly requests a fresh scan.

#### R3-F10 — Offline-First Local Catalog Search (SQLite FTS5) & Zero-Cloud Mobile QR Routine Companion
1. **Problem solved:** Replaces import-time `QR_CACHE` (`app_local.py:59-61`) and naive substring matching (`app_local.py:92-95`), while removing Google Fonts CDN reliance (`static/index.html:7-9`) and enabling phone takeaway without cloud servers.
2. **How it works:** Indexes ingredients, concerns, and usage notes in SQLite FTS5 (`porter unicode61`, `bm25()`, strict query sanitization) and generates on-demand QR codes containing either a self-contained non-PII JSON/HTML routine payload or a local LAN URL.
3. **Technologies required:** Python `sqlite3` (FTS5 built-in), `qrcode`, self-hosted fonts/WASM assets under `static/vendor/`.
4. **Expected benefits:** 100% air-gapped offline operation; instant ingredient/concern search; zero facial image or PII leakage to external servers.
5. **Implementation complexity:** **Low**.
6. **Hardware & performance impact:** *RTX 3050 & RPi/Jetson:* Eliminates import-time QR startup overhead and network wait states.
7. **Limitations & risks:** Unsanitized FTS5 operators (`-`, `AND`, quotes) throw syntax errors unless tokenized/quoted strictly; LAN QR links require phone and mirror on the same local Wi-Fi when not using inline payload QR.

---

## Part B — Complete Final Architecture

### B.1 Recommended Backend Architecture & Design Principles

Applying **`codebase-design`** (deep modules behind narrow seams) and **`api-and-interface-design`** (contract-first schemas, boundary-only validation, consistent RFC 9457 errors, idempotency):
- **Thin Boundary Routers (`api/`):** HTTP, WebSocket, and SSE handlers contain zero CV/ML logic; they validate inputs at the boundary (`Pydantic v2 strict=True`), enforce idempotency, invoke deep domain modules, and return typed schemas.
- **Deep Domain Modules (`capture/`, `vision/`, `inference/`, `recommender/`, `storage/`):** Complex pipelines (`CaptureQualityGate`, `VisionPipeline`, `OpticalBiomarkerEngine`, `InferenceOrchestrator`, `RegimenPlanner`, `EncryptedSQLCipherStore`) sit behind compact interfaces accepting injected dependencies for clean unit/integration testing.
- **Explicit Hardware Seams:** `InferenceSessionPort` (ORT TRT/CUDA FP16 vs. RPi CPU QDQ INT8 vs. Hailo `.hef`) and `BlobCipherPort` (AES-256-GCM local files) isolate hardware- and OS-specific concerns from core dermatological logic.

---

### B.2 Complete Target Module & Folder Structure

```text
face_problems_analyzer/
├── pyproject.toml                       # Ruff, pytest, mypy, strict dependency groups (gpu vs edge-cpu)
├── config/
│   ├── settings.py                      # Pydantic-settings (hardware_profile: rtx3050_fp16 | jetson_trt | rpi_qdq | rpi_hailo; power_profile: performance | eco)
│   └── profiles.yaml                    # Thermal/FPS/micro-batch limits per hardware_profile & power_profile
├── src/
│   └── dermamirror/
│       ├── __init__.py
│       ├── main.py                      # FastAPI app factory, lifespan startup/shutdown, RFC 9457 handlers
│       ├── api/
│       │   ├── schemas.py               # Pydantic v2 ConfigDict(strict=True) request/response models
│       │   ├── errors.py                # RFC 9457 application/problem+json mapper
│       │   ├── routes_health.py         # GET /api/v1/health, GET/PUT /api/v1/system/power-profile
│       │   ├── routes_scans.py          # POST /api/v1/scans, GET/DELETE /api/v1/scans/{scan_id}, SSE events, GET blobs/{blob_id}
│       │   ├── routes_products.py       # GET /api/v1/products (FTS5), GET /api/v1/routines/{scan_id}/qr
│       │   ├── routes_profiles.py       # POST/GET/PATCH/DELETE /api/v1/profiles, GET /api/v1/profiles/{id}/history
│       │   └── ws_guidance.py           # WS /api/v1/stream/guidance (1-slot drop-oldest binary frame buffer)
│       ├── capture/
│       │   ├── quality_gate.py          # CaptureQualityGate: brightness, Laplacian sharpness, exposure, blendshape gate
│       │   └── frame_dedup.py           # imagehash (phash/dhash) near-duplicate frame suppressor
│       ├── vision/
│       │   ├── detector.py              # Unified FaceLandmarker (isolated per-WS VIDEO handles w/ monotonic timestamp_ms vs stateless IMAGE handle for scans) + YuNet fallback
│       │   ├── segmenter.py             # EasyPortrait ONNX parser (SegFormer-B0 / BiSeNetV2) -> beard-free mask
│       │   ├── uv_stitcher.py           # CanonicalUVStitcher: canonical_face_model.obj 3-view UV unwrapping & angle-weighted blend
│       │   ├── colorimetry.py           # OpticalBiomarkerEngine: DRM glare separation, true CIE L*a*b*, ITA°, Tsumura ICA Hb/Melanin
│       │   └── texture.py               # Native-res Gabor, Hessian/Frangi, GLCM wrinkle/pore morphology
│       ├── inference/
│       │   ├── port.py                  # InferenceSessionPort protocol, HardwareProfile & PowerProfile enums
│       │   ├── ort_runner.py            # onnxruntime-gpu (TRT FP16 + trt_max_workspace_size<=512MiB + cache + CUDA + IOBinding) & CPU QDQ INT8
│       │   ├── hailo_runner.py          # Phase 2 HailoRT .hef adapter (RPi 5 AI Kit / AI HAT+)
│       │   ├── calibration.py           # Temperature Scaling, Energy OOD gate, ITA°-stratified (Mondrian) Split Conformal
│       │   └── pipeline.py              # InferenceOrchestrator: bounded asyncio.Semaphore(1) + Grad-CAM + diskcache
│       ├── recommender/
│       │   ├── catalog_repo.py          # SQLite FTS5 catalog repository (bm25 + safe query escaping)
│       │   ├── contraindications.py     # Active-ingredient conflict & pregnancy/barrier safety graph
│       │   └── planner.py               # RegimenPlanner: AM / PM-A / PM-B schedule builder + exclusion explanations
│       └── storage/
│           ├── db.py                    # EncryptedSQLCipherStore: sqlcipher3 WAL + single-writer queue + schema migrations
│           ├── blob_store.py            # BlobCipherPort: AES-256-GCM encrypted thumbnail/heatmap blob store + TTL purge
│           └── cache.py                 # diskcache.FanoutCache (SHA-256 config-keyed inference cache)
├── scripts/
│   ├── train_multilabel.py              # ConvNeXt-Tiny / MobileNetV4 training + SCIN/ACNE04/EasyPortrait loaders
│   ├── export_onnx.py                   # Dual-output (logits + conv_features) export + onnx.checker + parity check
│   ├── calibrate_model.py               # Temperature T, Energy tau_OOD, and Mondrian Split Conformal q_hat_g fitting
│   ├── quantize_qdq.py                  # Static QDQ INT8 quantization with multi-phototype CalibrationDataReader
│   ├── benchmark_runtime.py             # trtexec / ORT EP empirical latency & VRAM harness
│   └── seed_catalog.py                  # Expanded product & ingredient graph seeder -> SQLite FTS5
├── static/
│   ├── index.html                       # Safe DOM builder (no innerHTML XSS), ObjectURL cleanup, aspect-accurate overlay
│   └── vendor/                          # Self-hosted fonts & @mediapipe/tasks-vision WASM/model assets (100% offline)
├── models/                              # ONNX FP32/FP16/QDQ, TRT engine cache dir, calibration.json, EasyPortrait ONNX
├── data/                                # Encrypted SQLCipher DB, AES-GCM blobs, FanoutCache dir (gitignored)
└── tests/
    ├── unit/                            # Colorimetry, ITA°, contraindication graph, Mondrian conformal math, FTS5 escaping
    ├── contract/                        # Pydantic v2 schemas, RFC 9457 responses, idempotency races
    └── integration/                     # End-to-end mocked/real ONNX & SQLCipher pipeline tests
```

---

### B.3 System Architecture Diagram

```mermaid
flowchart TB
    subgraph Client ["Smart Mirror Client (Offline Browser / Kiosk UI)"]
        CAM["Webcam / Cross-Polarized Camera"]
        WEBGL["@mediapipe/tasks-vision WebGL VIDEO<br/>478 Landmarks + 52 Blendshapes"]
        UI["Mirror Canvas & Safe DOM UI<br/>Self-Hosted Fonts & Assets"]
        CAM --> WEBGL
        WEBGL --> UI
    end

    subgraph EdgeAPI ["FastAPI Boundary Layer (lifespan + Pydantic v2 strict + RFC 9457)"]
        WS["WS /api/v1/stream/guidance<br/>1-Slot Drop-Oldest Fallback"]
        REST_SCAN["POST /api/v1/scans<br/>Idempotency-Key + Upload Guard"]
        SSE["GET /api/v1/scans/{id}/events<br/>SSE Progress"]
        REST_PROD["GET /api/v1/products &<br/>Longitudinal / QR Routes"]
    end

    subgraph DeepCore ["Deep Domain Core (Offloaded via anyio.to_thread.run_sync)"]
        GATE["CaptureQualityGate &<br/>imagehash Frame Dedup"]
        VIS["VisionPipeline<br/>YuNet/FaceLandmarker (VIDEO/IMAGE) +<br/>EasyPortrait Perspective Skin Mask"]
        OPT["OpticalBiomarkerEngine<br/>DRM Glare + True CIE Lab/ITA° + Tsumura ICA<br/>+ Gabor/Frangi/GLCM + CanonicalUVStitcher"]
        INF["InferenceOrchestrator<br/>Semaphore(1) (2 Sessions) + Mondrian Conformal<br/>+ Energy OOD + Grad-CAM"]
        REC["RegimenPlanner<br/>Contraindication Graph + AM/PM-A/PM-B"]
    end

    subgraph HardwarePort ["InferenceSessionPort (Hardware Adapter Seam)"]
        ORT_GPU["Phase 1 & Jetson: onnxruntime-gpu<br/>TRT FP16 (<=512MiB WS, Cached) -> CUDA EP + IOBinding"]
        ORT_ARM["Phase 2 RPi CPU: ORT Static QDQ INT8<br/>(ARM NEON / source-built ACL)"]
        HAILO["Phase 2 RPi 5 AI HAT+: HailoRT (.hef)"]
    end

    subgraph Storage ["Privacy-First Local Persistence (Zero Cloud)"]
        CACHE["diskcache.FanoutCache<br/>SHA-256 Config-Keyed"]
        SQLCIPHER["EncryptedSQLCipherStore (sqlcipher3 WAL)<br/>Profiles, Scans, Biomarkers, FTS5 Catalog"]
        BLOBS["BlobCipherPort (AES-256-GCM)<br/>Heatmaps & UV Atlas Blobs + TTL Purge"]
    end

    UI -->|"Headless fallback binary frames"| WS
    UI -->|"Gated Front/Left/Right views"| REST_SCAN
    REST_SCAN --> SSE
    UI --> REST_PROD

    WS --> GATE --> VIS
    REST_SCAN --> GATE
    VIS -->|"Perspective Skin Masks"| OPT
    OPT -->|"Un-WB Perspective Diffuse Crops"| INF
    OPT -->|"UV Optical Maps & Biomarkers"| SQLCIPHER
    INF --> HardwarePort
    INF <--> CACHE
    INF --> REC
    REC <--> SQLCIPHER
    REST_SCAN --> SQLCIPHER
    INF --> BLOBS
    REST_PROD <--> SQLCIPHER
```

---

### B.4 Complete API, WebSocket & SSE Endpoint Design

All endpoints enforce `ConfigDict(strict=True)` at boundaries, return UTC ISO-8601 timestamps, paginate list responses, and emit RFC 9457 `application/problem+json` errors (`type`, `title`, `status`, `detail`, `instance`, `code`).

| Endpoint | Method / Proto | Request Contract | Response / Stream Contract | Notes / Idempotency |
|---|---|---|---|---|
| `/api/v1/health` | `GET` | — | `HealthResponse`: `status`, `hardware_profile` (read-only startup target), `power_profile`, `active_ep`, `models_loaded[]`, `trt_cache_ready`, `db_encrypted` | Verifies initialized `InferenceSessionPort` & DB, not file existence. |
| `/api/v1/system/power-profile` | `GET` / `PUT` | `PowerProfileUpdateRequest`: `power_profile` (`performance \| eco`) | `SystemProfileResponse`: `hardware_profile` (read-only), `power_profile`, `max_batch_size`, `guidance_fps_cap` | Adjusts thermal/batch/FPS limits dynamically without altering hardware EP. |
| `/api/v1/stream/guidance` | `WS` | Binary JPEG/WebP frame + optional JSON control (`stage`, `mirrored`) | JSON `GuidanceFrame`: `is_ready`, `pose`, `blendshapes_ok`, `brightness`, `sharpness`, `guidance`, `warnings[]` | 1-slot `drop-oldest` buffer; dedicated per-WS `VIDEO` `FaceLandmarker`; fallback when browser WebGL is unavailable. |
| `/api/v1/scans` | `POST` | Multipart: `mode` (`single \| multiview`), `front` (+ `left`, `right`), `profile_id?`, `skin_type`, `budget_tier`, `is_pregnant_or_nursing`, `sensitive_barrier`, `polarized_light`; Query `?wait=true\|false`; Header `Idempotency-Key` | Default (`?wait=false`): `202 Accepted` `ScanJobResponse` (`scan_id`, `status`, `events_url`, `result_url`); Sync (`?wait=true`): `201 Created` `ScanAnalysisResponse` | Atomic `UNIQUE(idempotency_key)` claim; `422` on key reuse with mismatched payload hash; upload cap `<= 10 MB`/file. |
| `/api/v1/scans/{scan_id}/events` | `GET` (`SSE`) | Path `scan_id` | `text/event-stream` (`segmenting`, `colorimetry`, `inferring`, `recommending`, `completed`, `failed`) | Uses FastAPI `EventSourceResponse`. |
| `/api/v1/scans/{scan_id}` | `GET` | Path `scan_id` | `200 OK` `ScanAnalysisResponse`: `status` (`ok \| uncertain \| ood_rejected`), `abstention_reason?`, `conformal_set[]`, `conditions[]`, `biomarkers` (`ita_deg`, `fitzpatrick_est`, `erythema_a_star`, `periorbital_delta_l`, `hemoglobin_idx`, `melanin_idx`, `specular_oil_idx`, `gabor_wrinkle_idx`, `glcm_pore_idx`), `uv_atlas_url?`, `heatmaps`, `routine` | Returns full scan result once completed (`409` or `202` state indicator if still running). |
| `/api/v1/scans/{scan_id}` | `DELETE` | Path `scan_id` | `204 No Content` | Hard-deletes scan rows and unlinks/zeroizes associated `.enc` blobs. |
| `/api/v1/scans/{scan_id}/blobs/{blob_id}` | `GET` | Path `scan_id`, `blob_id` | `200 OK` decrypted image stream (`image/png` or `image/webp`) with `Cache-Control: no-store` | Decrypts AES-256-GCM `.enc` blob on demand via `BlobCipherPort`; never writes plaintext to disk. |
| `/api/v1/profiles` | `POST` | JSON `ProfileCreateRequest`: `display_alias`, `skin_type`, `is_pregnant_or_nursing`, `sensitive_barrier`, `retention_days` (default `90`) | `201 Created` `ProfileResponse` (`profile_id`, `baseline_ita_deg?`, `phototype_tier?`, `created_at`) | Creates local `sqlcipher3` profile for longitudinal tracking & safety rules. |
| `/api/v1/profiles/{profile_id}` | `GET` / `PATCH` | Path `profile_id`; `PATCH` JSON `ProfileUpdateRequest` (optional `display_alias`, `skin_type`, `is_pregnant_or_nursing`, `sensitive_barrier`, `retention_days`) | `200 OK` `ProfileResponse` | Retrieves or updates safety flags & TTL retention policy. |
| `/api/v1/profiles/{profile_id}/history` | `GET` | Query: `page`, `pageSize`, `zone?`, `fromDate?` | `PaginatedHistoryResponse`: `data[]`, `trajectory_deltas` (`delta_a_star`, `delta_ita_deg`, `wrinkle_trend`), `pagination` | Paginated longitudinal query over `sqlcipher3`. |
| `/api/v1/profiles/{profile_id}` | `DELETE` | Path `profile_id` | `204 No Content` | Hard-deletes profile rows + zeroizes/unlinks AES-GCM blobs. |
| `/api/v1/products` | `GET` | Query: `q?` (FTS5), `condition?`, `budget_tier?`, `skin_type?`, `page`, `pageSize` | `PaginatedProductResponse` (`bm25` ranked) | Strict FTS5 query token escaping. |
| `/api/v1/routines/{scan_id}/qr` | `GET` | Path `scan_id` | `QRPayloadResponse`: `qr_data_uri`, `non_pii_routine_summary` | Generated on demand; contains zero facial images or PII. |

---

### B.5 Database & Data-Storage Strategy

1. **Primary Relational Store (`sqlcipher3` + SQLite WAL):**
   - Stored strictly on local disk (NVMe/SSD/SD, never SMB/NFS due to WAL `-shm` requirements), encrypted with AES-256-CBC (`PRAGMA cipher_page_size = 4096; PRAGMA kdf_iter = 256000;`), WAL mode enabled, and writes serialized through a single async writer lock (`busy_timeout=5000`).
   - **Core Tables:**
     - `profiles(id, display_alias, baseline_ita_deg, phototype_tier, skin_type, is_pregnant_or_nursing, sensitive_barrier, retention_days, created_at)`
     - `scans(id, profile_id, idempotency_key UNIQUE, payload_hash, mode, pipeline_version, status, energy_ood_score, valid_skin_coverage, polarized_mode, created_at)`
     - `zone_biomarkers(scan_id, zone_name, cie_l_mean, cie_a_mean, cie_b_mean, ita_deg, erythema_a_star, periorbital_delta_l, hemoglobin_idx, melanin_idx, specular_oil_idx, gabor_wrinkle_idx, glcm_pore_idx)`
     - `scan_predictions(scan_id, condition_label, calibrated_prob, in_conformal_set, severity_tier)`
     - `products(id, brand, name, category, budget_tier, price_inr, usage_tip, product_url)` + `product_ingredients(product_id, ingredient_name, concentration, role, pregnancy_safe)` + `ingredient_conflicts(ingredient_a, ingredient_b, conflict_type, resolution_rule)` + `products_fts` (`VIRTUAL TABLE USING fts5(..., tokenize='porter unicode61')`).
     - `routine_logs(scan_id, slot ['AM'|'PM_A'|'PM_B'], product_id, excluded_reason)`
     - `blob_manifest(blob_id, scan_id, kind ['uv_atlas'|'heatmap_hb'|'heatmap_mel'|'gradcam'], file_path, nonce_hex, expires_at)`
2. **Encrypted Binary Blobs (`AES-256-GCM`):**
   - Generated UV texture atlases and chromophore/Grad-CAM overlays are never saved as plaintext JPEGs/PNGs. Each blob is encrypted with a unique 96-bit nonce via `AESGCM` using a DEK wrapped by the local master key, written under `data/blobs/<uuid>.enc`, and served exclusively through `GET /api/v1/scans/{scan_id}/blobs/{blob_id}` with `Cache-Control: no-store`.
3. **Retention & Purge Policy:**
   - Default 90-day configurable `retention_days` per profile; a background `lifespan` sweeper unlinks expired `.enc` blobs and prunes old `blob_manifest` rows, while `DELETE /api/v1/scans/{scan_id}` and `DELETE /api/v1/profiles/{profile_id}` trigger immediate cascading deletion.
4. **Inference Cache (`diskcache.FanoutCache`):**
   - Non-PII derived result cache (8 SQLite shards, bounded e.g. `size_limit=512 MiB`, TTL 24h) keyed by `SHA-256(diffuse_crop_hash + model_sha256 + pipeline_version + filter_params)`.

---

### B.6 End-to-End AI Inference Pipeline

```mermaid
flowchart LR
    IN["Validated RGB Views<br/>(Front, Left, Right)"] --> DET["YuNet + Isolated FaceLandmarker<br/>Stateless IMAGE (Scans) / Per-WS VIDEO"]
    DET --> SEG["EasyPortrait Parser (ONNX Session 1)<br/>SegFormer-B0 (RTX) / BiSeNetV2 (RPi)<br/>Beard/Hair/Eye/Lip-Free Skin Mask"]
    SEG --> DRM["DRM Specular Separation<br/>on Perspective Views (or Cross-Polarized)"]
    DRM -->|"Perspective Diffuse Crops<br/>(4 Zones x 3 Views <= 4 Micro-Batch)"| CLS["Multi-Label Classifier (ONNX Session 2)<br/>Phase 1: ConvNeXt-Tiny FP16 (RTX 3050)<br/>Phase 2: MobileNetV4 QDQ INT8 / Hailo"]
    CLS -->|"Logits + conv_features"| CAL["Temp Scaling + Energy OOD<br/>+ Mondrian Split Conformal C(x)<br/>+ Single-Pass Grad-CAM"]
    DRM -->|"Specular m_s"| OIL["Perspective Sebum Map m_s"]
    DRM -->|"Perspective Diffuse m_d*c_d"| LAB["True CIE L*a*b* + ITA°<br/>Tsumura ICA (Hb / Melanin)<br/>Native Gabor/Frangi/GLCM"]
    OIL --> UV["CanonicalUVStitcher<br/>canonical_face_model.obj<br/>Cosine-Weighted 3-View Atlas"]
    LAB --> UV
    UV --> FUSE["Calibrated Feature Combiner<br/>Cross-View Dedup & Longitudinal Delta"]
    CAL --> FUSE
```

- **Perspective-First Branching (Zero UV Domain Shift):** `EasyPortrait` skin parsing (`SEG`) and `DRM` specular separation run on the **perspective** views (`front`, `left`, `right`) first, then split cleanly into:
  - **(a) Perspective Classification & XAI branch:** Perspective diffuse anatomical zone crops (`full_face`, `forehead`, `under_eye`, `lower_face` across 3 views in `<= 4` micro-batches) feed `ConvNeXt-Tiny` / `MobileNetV4` (`CLS`), single-pass `Grad-CAM`, Temperature Scaling, Energy OOD, and $\text{ITA}^\circ$-stratified (Mondrian) Split Conformal Calibration (`CAL`)—never exposing the perspective-trained classifier (`SCIN + ACNE04 + SkinCon`) to geometrically warped UV-atlas patches.
  - **(b) UV Optical & Longitudinal branch:** `CanonicalUVStitcher` (`UV`) projects perspective diffuse albedo, Tsumura hemoglobin/melanin maps, specular sebum `m_s`, and Gabor/Frangi/GLCM maps onto `canonical_face_model.obj` UV space for cross-view lesion deduplication and aligned longitudinal $\Delta a^* / \Delta \text{ITA}^\circ$ tracking.
- **Phase 1 Execution (RTX 3050 Laptop/PC):** Uses **two sequential `onnxruntime-gpu` `InferenceSession` instances** (`EasyPortrait SegFormer-B0` and `ConvNeXt-Tiny`) serialized inside the bounded `asyncio.Semaphore(1)` GPU worker with `TensorrtExecutionProvider` (`trt_fp16_enable=True`, version-keyed engine cache) + `CUDAExecutionProvider` fallback + `IOBinding` and micro-batches `<= 4`. Because ORT TRT EP defaults `trt_max_workspace_size` to `1 GB` per session, Phase 1 explicitly sets **`trt_max_workspace_size <= 536870912` (256–512 MiB)** and enforces serialized engine cold-builds or pre-built `trtexec` caches so 4 GB RTX 3050 Windows laptops running concurrent Windows DWM + browser WebGL `FaceLandmarker` never trigger cold-build CUDA OOM.
- **Phase 2 Execution (Kiosk Portability):**
  - *Jetson Orin Nano (4/8 GB):* Same ONNX graphs via JetPack `TensorrtExecutionProvider` (rebuilding `.engine` on SM 8.7 with bounded workspace).
  - *Raspberry Pi 4B / 5 CPU:* `MobileNetV4` + `BiSeNetV2` exported via `quantize_static(QuantFormat.QDQ, per_channel=True)` using a real multi-phototype `CalibrationDataReader`.
  - *Raspberry Pi 5 + AI Kit (13 TOPS) / AI HAT+ (26 TOPS):* Compiled offline on x86 via Hailo DFC to `.hef` and dispatched through `HailoRunner`, keeping Temperature Scaling, Energy OOD, and Mondrian Conformal calibration in FP32 on the Cortex-A76 host.

---

### B.7 Phased Development Roadmap

| Phase | Target Hardware & Milestone | Key Engineering Deliverables | Exit Criteria & Empirical Verification |
|---|---|---|---|
| **Phase 0: Stabilization & Contracts** | RTX 3050 Dev PC/Laptop | Package layout (`pyproject.toml`, `src/dermamirror/`), `lifespan`, `anyio.to_thread.run_sync`, `Semaphore(1)`, isolated `IMAGE`/`VIDEO` landmarker handles, Pydantic v2 `strict=True`, RFC 9457 errors, self-hosted `static/vendor/` assets, `pytest` suite | Zero blocking calls on event loop; `pytest` unit & contract tests pass offline with zero external network calls. |
| **Phase 1: RTX 3050 Pipeline & Colorimetry** | RTX 3050 (4–8 GB VRAM) | `onnxruntime-gpu` TRT FP16 (`trt_max_workspace_size <= 512 MiB`, serialized/pre-built cache) + `IOBinding`, WebGL `@mediapipe/tasks-vision` + blendshape gate + WS fallback, `EasyPortrait SegFormer-B0`, perspective `DRM` $\to$ `CanonicalUVStitcher`, true CIE $L^*a^*b^*$/$\text{ITA}^\circ$/Tsumura ICA/Gabor, `trtexec` benchmark harness | Empirical `trtexec` & ORT warmup benchmarks (including 4 GB Laptop VRAM peak with WebGL active) recorded on RTX 3050; beard/glasses/specular-glare unit invariance tests pass. |
| **Phase 2: Clinical Model & Safety Stack** | RTX 3050 Training & Calibration | Curate SCIN + ACNE04 + SkinCon + EasyPortrait splits; train multi-label `ConvNeXt-Tiny`; fit Temperature Scaling, Energy OOD, Mondrian Split Conformal $\hat{q}_g$; dual-output Grad-CAM; `sqlcipher3` + AES-GCM + FTS5 contraindication planner | ECE, per-phototype ($\text{ITA}^\circ$) macro-F1, OOD AUROC, and per-stratum conformal empirical coverage ($\approx 1-\alpha$) verified on held-out mirror-lighting split; zero active-stacking failures. |
| **Phase 3: Longitudinal Mirror UX** | RTX 3050 Mirror Prototype | Multi-week trajectory API & dashboard ($\Delta a^*$, $\Delta\text{ITA}^\circ$), Tsumura/Grad-CAM mirror canvas overlays, `diskcache.FanoutCache` + `imagehash`, on-demand non-PII QR companion, optional cross-polarized ring-light calibration | Full end-to-end offline demo (`front`/`left`/`right` $\to$ UV atlas $\to$ overlays $\to$ AM/PM schedule $\to$ Week-N delta $\to$ profile purge). |
| **Phase 4: Edge Kiosk Porting** | Jetson Orin Nano & RPi 4B/5 (+ Hailo-8L/8) | Distill `ConvNeXt-Tiny` $\to$ `MobileNetV4`; static QDQ INT8 calibration (`BiSeNetV2` + `MobileNetV4`); Jetson SM 8.7 TRT build; x86 Hailo `.hef` compile + `HailoRunner`; thermal profile tuning | Static QDQ vs FP32 accuracy delta verified; thermal/FPS stability verified across 30-minute kiosk soak test. |
