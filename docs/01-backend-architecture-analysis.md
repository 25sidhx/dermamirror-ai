# 01 — Backend Architecture Analysis & Redesign (Requirement R1)

This document evaluates the current **DermaMirror AI** backend across all existing source, script, data, UI, and documentation artifacts, catalogs verified architectural defects, and specifies a redesigned privacy-first, offline-capable backend optimized for **Phase 1 (RTX 3050 laptop/PC)** with clean portability seams for **Phase 2 (Raspberry Pi 4B/5 and NVIDIA Jetson Orin Nano kiosks)**.

---

## 1. Deep Audit of Existing Codebase

### 1.1 File-by-File Architectural Inventory

| Artifact | Current Role & Key Symbols | Verified Architectural Findings |
|---|---|---|
| `app_local.py` (249 lines) | FastAPI v3.0.0 server (`"Smart Skin Analyzer Kiosk"`): `get_model()` (`:38-45`), `_make_qr_data_uri()` / `QR_CACHE` (`:48-61`), `index()` (`:69-71`), `health()` (`:74-85`), `list_products()` (`:88-96`), `quality_check()` (`:99-112`), `analyze()` (`:115-193`), `analyze_multiview()` (`:196-243`). | Heavy CV/ONNX routes (`quality_check`, `analyze`, `analyze_multiview`) are `async def` executing blocking CPU/ML work directly on the asyncio event loop; global `FaceAnalyzerPreprocessor`, `FaceMeshEngine`, `CaptureGuideAgent`, `SkincareRecommender`, and `QR_CACHE` initialize synchronously at module import; `get_model()` has an unlocked lazy-init race; `/api/health` checks file existence only; zero upload byte/MIME guardrails. |
| `src/face_mesh.py` (272 lines) | `FaceMeshEngine` (`:105-272`), `MeshAnalysis` (`:40-50`), `_rotation_matrix_to_euler()` (`:53-69`), `_poly_mask()` (`:72-77`), `_crop_masked_region()` (`:80-102`), `_compute_proportions()` (`:177-217`), `extract_masked_zones()` (`:219-272`). | Instantiates `vision.FaceLandmarker` in default `IMAGE` running mode (`:111-118`) without `output_face_blendshapes=True`; shared unsynchronized across live polling and analysis; static 468-landmark polygons (`FACE_OVAL_IDX`, `FOREHEAD_IDX`, etc., `:18-37`) exclude only eyes/brows/lips (`:233-248`), leaving beards, mustaches, glasses, and bangs inside skin masks; `_crop_masked_region()` (`:97-100`) fills non-skin bounding-box pixels with the crop's mean RGB; `lower_face` (`:254`) only covers `left_cheek \| right_cheek` (omits chin/jawline); `_compute_proportions()` (`:178-217`) computes 2D pixel distances without pose/roll rectification. |
| `src/capture_guide.py` (147 lines) | `CaptureStage` (`:13`), `CaptureGuideAgent` (`:16-147`), `STAGE_TARGETS` (`:19-44`), `evaluate_frame()` (`:49-147`). | Re-runs full `IMAGE`-mode face detection every `700 ms` poll; computes brightness/Laplacian-sharpness/area checks (`:71-85`) duplicating `src/face_quality.py` with different thresholds; checks yaw/pitch/roll only—no blink/mouth-open/expression blendshape gating. |
| `src/face_quality.py` (134 lines) | `QualityReport` (`:13-24`), `FaceAnalyzerPreprocessor` (`:27-134`), `detect_primary_face()` (`:34-47`), `assess_quality()` (`:49-90`), `extract_zones()` (`:92-134`). | Loads `haarcascade_frontalface_default.xml` (`:30-32`), duplicating face detection on every `POST /api/analyze` call (`app_local.py:128-129`); uses mismatched thresholds (`brightness <65/>215, sharpness <45, area <0.06` vs `capture_guide.py`'s `<60/>220, <40, <0.05`); heuristic rectangular fallback crops (`:92-134`) are never used by `analyze_multiview`. |
| `src/cv_biomarkers.py` (249 lines) | `apply_gray_world_wb()` (`:12-37`), `_pil_to_wb_bgr()` (`:40-43`), `_texture_edge_density()` (`:50-70`), `_masked_channel()` (`:73-78`), `compute_region_measurements()` (`:81-110`), `compute_skin_biomarkers()` (`:113-249`). | Runs Gray-World WB independently per cropped zone (`:137`) **including mean-filled background pixels** (`face_mesh.py:97-100`), distorting inter-zone luminance contrast (`l_cheek - l_under` at `:181-183`); `compute_region_measurements()` repeats WB + LAB + HSV + `_texture_edge_density()` on the same crops; relies on OpenCV `uint8` LAB (`L∈[0,255]`, `a,b∈[0,255]`) without $\text{ITA}^\circ$ skin-tone normalization; fails to remove specular glare (`v>=195`) before redness/pigmentation; downsamples texture to `160×160` Sobel+Laplacian; maps 5 biomarkers to only 11 of 15 `condition_priors` (`:231-243`). |
| `src/model_engine.py` (142 lines) | `SkinModelEngine` (`:26-142`), `_softmax()` (`:20-23`), `preprocess()` (`:55-64`), `predict_batch()` (`:66-80`), `analyze_zones()` (`:85-142`). | Unconditionally loads `skin_classifier.int8.onnx` if present (`:34-40`), even on RTX 3050 GPU hosts; hardcodes `providers=["CPUExecutionProvider"]` (`:51`) with no thread tuning or `IOBinding`; re-runs `apply_gray_world_wb()` (`:59`) on crops despite training lacking WB; applies uncalibrated `_softmax()` (`:20-23`) forcing co-occurring conditions to sum to 1; applies asymmetric `0.55 * onnx + 0.45 * prior` fusion (`:126-130`) only to 11 classes. |
| `src/face_profile.py` (147 lines) | `_merge_biomarkers()` (`:15-37`), `build_multiview_face_profile()` (`:40-147`). | Loops sequentially over `front`, `left`, `right` (`:52-74`), executing 3 separate `session.run()` calls of batch 4 instead of 1 batched call of 12; runs frontal zone extraction on 30°-yaw views without occlusion/angle filtering; discards `left`/`right` `region_measurements` (`:139`); merges biomarkers by unweighted arithmetic mean; omits quality diagnostics present in `/api/analyze`. |
| `src/recommender.py` (74 lines) | `SkincareRecommender` (`:10-74`), `recommend()` (`:16-74`). | Linear in-memory scan over JSON; never parses `avoid_if`, allowing `recommendations` (`top_products[:6]`) to return all 3 conflicting actives (`ordinary-retinol-05` + `ordinary-glycolic-7` + `minimalist-salicylic-2`) together while `routine` (1 item per category) can still pair `cerave-sa-cleanser` with `ordinary-retinol-05` or `ordinary-glycolic-7` without AM/PM separation; drops Sunscreen if top-3 conditions miss sunscreen's `target_conditions` (e.g., acne + oily + blackheads). |
| `data/products.json` (212 lines) | Static JSON array of 15 products (`price_inr`, `budget_tier`, `avoid_if`, etc.). | Severe tier imbalance (`budget`: 7, `mid`: 6, `premium`: 2): `premium` has 0 Cleansers, 0 Treatments/Serums, 0 Eye Care; `mid` has 0 Sunscreens; `budget` has 0 Eye Care. No structured ingredient conflict metadata or AM/PM flags. |
| `scripts/export_onnx.py` (50 lines) | `export_model()` (`:21-46`) with `PosixPath`/`fcntl` Windows shims (`:12-15`). | Exports fastai `export.pkl` with `opset_version=17` and dynamic `batch_size`, but lacks `onnx.checker.check_model()`, static shape profile options for TensorRT, and PyTorch-vs-ONNX numerical tolerance verification (`rtol`/`atol`). |
| `scripts/quantize_onnx.py` (56 lines) | `quantize_model()` (`:14-52`). | Calls `quantize_dynamic(..., weight_type=QuantType.QUInt8)` (`:22-26`) instead of static QDQ INT8 with `CalibrationDataReader`; parity check (`:33-52`) omits `apply_gray_world_wb()` (contradicting `model_engine.py:59`) and verifies only `argmax` on a single image (`oily_skin.jpg`). |
| `static/index.html` (823 lines) | Single-file HTML/CSS/JS Smart Mirror UI (`startCamera`, `drawMeshOverlay`, `runLiveQualityCheck`, `renderResults`). | Loads external Google Fonts (`fonts.googleapis.com` at `:7-9`) breaking offline kiosk styling; polls `POST /api/quality-check` every `700 ms` (`:529`); silently swallows polling errors (`catch {}` at `:629`); omits `!res.ok` error display (`:674, 698`); interpolates server/telemetry strings via unescaped `innerHTML` (`:722-804`); leaks `URL.createObjectURL` blobs (`:648, 689`); uses `object-fit: cover` causing landmark overlay drift vs `<video>` (`:83, 570-577`). |
| `Face Problems.ipynb` (35 cells) & `app.py` (39 lines) | Legacy fastai ResNet-50 training notebook + Gradio HF Space (`recommendation.xlsx`). | `Face Problems.ipynb` Cells 2, 5, 11, 12 confirm `export.pkl` was trained on 4,779 DuckDuckGo images (`search_images_ddg`) reaching `valid_loss = 1.523211` and **`error_rate = 0.486373` (51.36% val accuracy)** with zero healthy-skin class; `app.py` & `recommendation.xlsx` are legacy Gradio/affiliate artifacts coexisting alongside v3.0.0. |
| `wiki/research-papers.md` (77 lines) | Curated 8-paper literature survey. | Cites CIE $L^*a^*b^*$ + $\text{ITA}^\circ$, longitudinal $\Delta a^*$, `ACNE04` LDL, `EfficientNet-B0 + Grad-CAM`, `U-Net` morphology, `QDQ` INT8 ARM determinism, and `RPi 5 + Hailo-8L`, **none of which are implemented in code**. **Audit note:** `wiki/research-papers.md:17-34` also contains 3 PMCID/author attribution errors (`Chien et al.` mapped to `PMC8049083` [actually Frew et al. 2021]; `van der Kleij et al.` mapped to `PMC7317765` [actually a Yellowstone elk ecology paper]; and `PMC7898348` misattributed to `Kasraee et al.`)—all 3 are corrected to verified primary sources (`Ly et al. 2020 doi:10.1016/j.jid.2019.11.003`, `Logger et al. 2020`, `O'Mahony et al. 2021 PMC7898348`) in `docs/02` and `docs/03`. *(The three `arXiv:2607.*` papers—`2607.26461`, `2607.23227`, `2607.18101`—are noted strictly as existing wiki entries.)* |

---

## 2. Categorized Architectural Bottlenecks & Risks

1. **Event-Loop Blocking & Concurrency Hazards:**
   - FastAPI runs `async def` handlers directly on the single-threaded `asyncio` event loop. Because `quality_check`, `analyze`, and `analyze_multiview` perform synchronous PIL decoding, OpenCV filtering, MediaPipe inference, and ONNX `session.run()`, any single request stalls health checks, static asset serving, and overlapping `700 ms` polling frames.
   - `get_model()` (`app_local.py:38-45`) has a classic check-then-act race on first boot, allowing concurrent requests to load multiple ~25–102 MB ONNX sessions simultaneously.
   - Conversely, lightweight sync `def` routes (`index`, `health`, `list_products`) unnecessarily consume tokens from AnyIO's default 40-thread pool.
2. **Hardware-Blind Inference & Packaging Hazards:**
   - `requirements-local.txt:1` pins CPU `onnxruntime>=1.19.0`. Installing `onnxruntime-gpu` alongside `onnxruntime` in the same Python environment causes namespace/DLL collisions or silent fallback to CPU.
   - `SkinModelEngine` hardcodes `CPUExecutionProvider` and unconditionally prefers `skin_classifier.int8.onnx` (dynamic `QUInt8` weights), leaving the RTX 3050's Ampere Tensor Cores unused while feeding TensorRT-incompatible dynamic integer ops.
   - `build_multiview_face_profile()` executes 3 sequential batch-4 inference calls instead of 1 batched inference call (and leaves GPU `IOBinding` unutilized).
3. **Duplicated Logic & Broken Data Flow:**
   - Single-image analysis runs two separate face detectors (Haar cascade + MediaPipe) and two separate brightness/sharpness evaluators with divergent thresholds.
   - Colorimetric preprocessing runs Gray-World WB twice in `cv_biomarkers.py` (once in `compute_skin_biomarkers`, once in `compute_region_measurements`) and a third time in `SkinModelEngine.preprocess()`—on crops already padded with bounding-box mean RGB, corrupting `under_eye` vs `lower_face` luminance deltas.
4. **Scalability, Privacy, Offline & Security Gaps:**
   - **Zero persistence:** No user profile, encrypted scan history, or trend tracking.
   - **No input hardening:** `await file.read()` reads unbounded payloads into RAM; no magic-byte or maximum resolution enforcement; unescaped `innerHTML` creates stored/reflected XSS exposure if external metadata enters product/error fields.
   - **Offline leakage:** `static/index.html` requests Google Fonts over HTTPS, failing cleanly offline styling in air-gapped kiosk deployments.

---

## 3. Redesigned Modular Backend Architecture (R1)

Guided by **deep-module design** (`codebase-design`) and **contract-first interfaces** (`api-and-interface-design`), the backend isolates complexity behind narrow seams (`CaptureQualityGate`, `VisionPipeline`, `OpticalBiomarkerEngine`, `InferenceSessionPort` / `InferenceOrchestrator`, `RegimenPlanner`, `EncryptedSQLCipherStore` / `BlobCipherPort`) so routers stay thin (~20–40 lines per endpoint) and hardware targets swap at explicit adapters.

### 3.1 Lifecycle, Concurrency & Inference Serving Strategy

- **FastAPI `lifespan` Initialization:** Replace import-time globals and `get_model()` with an async `lifespan` context manager (`app.state.container`) that initializes and warms up the inference engine, `sqlcipher3` connection pool, `diskcache.FanoutCache`, and pre-compiled Pydantic v2 `TypeAdapter` instances before serving traffic, and cleanly closes sessions/caches on shutdown.
- **Explicit Offloading & Bounded GPU Gate:**
  - All synchronous CV (OpenCV, Tsumura ICA, colorimetry) and ONNX inference calls execute via `anyio.to_thread.run_sync(...)` (never blocking the event loop), while pure I/O or in-memory read endpoints (`/api/v1/health`, `/api/v1/products`) are `async def` or non-blocking async SQLite reads.
  - On **RTX 3050 (especially 4 GB Laptop VRAM)**, GPU inference passes through a bounded `asyncio.Semaphore(1)` worker inside `InferenceOrchestrator` serializing two distinct `InferenceSession` instances (`EasyPortrait SegFormer-B0` and `ConvNeXt-Tiny`) so concurrent scans never allocate duplicate CUDA contexts (~300–500 MB each) or trigger VRAM OOM.
  - **Why in-process bounded worker over Triton / Ray Serve?** NVIDIA Triton officially deprecated and removed Windows server support in Triton 26.06 (requiring Linux/WSL2), and Ray Serve adds ~300–600 MB+ baseline RAM (GCS, Plasma store, proxy actors)—excessive for a 4 GB VRAM laptop prototype or 4–8 GB Raspberry Pi / Jetson kiosk. A `ProcessPoolExecutor` remains reserved strictly for multi-core CPU tasks if needed, never for duplicating CUDA GPU sessions.

### 3.2 Hardware-Aware Inference Runtime Seam (`InferenceSessionPort` Adapter)

We introduce a single deep seam (`InferenceSessionPort`) with three concrete adapters selected by startup `hardware_profile` config:

| Deployment Target | Runtime & Execution Providers | Quantization / Precision | Memory & Execution Optimizations |
|---|---|---|---|
| **Phase 1: RTX 3050 (Windows/Linux)** | `onnxruntime-gpu` (exclusive—never co-installed with `onnxruntime`): `["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]` | **FP16** (`trt_fp16_enable=True`) | Explicit `trt_max_workspace_size <= 536870912` (256–512 MiB; overriding ORT's 1 GB/session default) + serialized engine cold-builds or pre-built `trtexec` caches so 4 GB laptops running Windows DWM + browser WebGL `FaceLandmarker` avoid cold-build CUDA OOM; version-keyed `trt_engine_cache_path` `(model_sha256, ort_ver, trt_ver, gpu_arch)`; CUDA `IOBinding`; batched `(12, 3, H, W)` multiview tensor capped to micro-batches (`<= 4`). |
| **Phase 2A: Jetson Orin Nano (4/8 GB)** | Same `onnxruntime-gpu` TRT + CUDA EP stack on Linux JetPack | **FP16** or **Static QDQ INT8** | Engine cache rebuilt natively on Orin SM 8.7 (`trt_engine_cache` isolated per arch); strict workspace cap (`trt_max_workspace_size`) on 4 GB unified RAM. |
| **Phase 2B: RPi 4B / 5 CPU** | `onnxruntime` `CPUExecutionProvider` (ARM64 NEON/MLAS) or source-built `ACLExecutionProvider` *(note: `OpenVINOExecutionProvider` is Intel-only and excluded)* | **Static QDQ INT8** (`CalibrationDataReader`, per-channel `Conv` weights) | `intra_op_num_threads=4`, `inter_op_num_threads=1`, `GraphOptimizationLevel.ORT_ENABLE_ALL`. |
| **Phase 2C: RPi 5 + Hailo-8L / AI HAT+** | `HailoRunner` adapter via HailoRT | **HEF** compiled offline on x86 host via Hailo Dataflow Compiler | Backbone INT8 on Hailo NPU (13 or 26 TOPS), lightweight calibration/classification heads on CPU FP32. |

> **Empirical Benchmarking Mandate:** Relative hierarchy (`Standalone TRT >= ORT-TRT FP16 > ORT CUDA EP > PyTorch FP16`) is documented from TensorRT/ORT architecture specs; actual millisecond latencies and peak VRAM on the target RTX 3050 host will be measured in Phase 1 using `trtexec --fp16 --useCudaGraph` and an ORT warmup harness rather than assumed.

### 3.3 Real-Time Capture & Streaming Architecture

Eliminate `700 ms` `multipart/form-data` polling via a **dual-mode real-time transport**:
1. **Primary Mode (Client WebGL Pre-Gating):** Browser runs `@mediapipe/tasks-vision` (`FaceLandmarker`, `delegate: "GPU"`, `runningMode: "VIDEO"`) locally at display cadence—critical because Windows Python MediaPipe pip wheels raise `NotImplementedError` for `BaseOptions.Delegate.GPU`. Only frames passing local pose, blendshape (eyes open, neutral mouth), and brightness gates are submitted for full analysis.
2. **Fallback / Headless Kiosk Mode (Binary WebSocket `WS /api/v1/stream/guidance`):** Streams binary JPEG/WebP frames into a **1-slot `drop-oldest` ring buffer** (preventing TCP head-of-line queue buildup and OOM) backed by Python `FaceLandmarker` in `RUNNING_MODE.VIDEO`.
3. **Analysis Progress (`GET /api/v1/scans/{scan_id}/events`):** Uses FastAPI `EventSourceResponse` (Server-Sent Events) to push stage milestones (`segmenting` -> `colorimetry` -> `inferring` -> `recommending` -> `completed`) cleanly during multi-view analysis.

### 3.4 Single-Pass CV Data Flow

Replace duplicated Haar + triple-WB processing with one linear deterministic pipeline:
1. **Decode & Guard:** Verify size (`<= 10 MB`), magic bytes (`JPEG`/`PNG`/`WebP`), and max resolution (`<= 4096×4096`) at the API boundary; convert EXIF-oriented RGB once.
2. **Detect & Segment Once:** Run unified `FaceLandmarker` (`VIDEO` or `IMAGE`) + semantic skin parser (**EasyPortrait**) to produce skin-only masks (excluding beard, brows, eyes, lips, glasses, bangs).
3. **Single-Pass Colorimetry & Specular Separation:** Optional global illuminant normalization strictly inside the valid skin mask (never including background fill), specular separation (DRM / cross-polarized input), then compute true float CIE $L^*a^*b^*$, $\text{ITA}^\circ$, Tsumura hemoglobin/melanin maps, and native-resolution texture features once—shared across biomarkers, zone metrics, and `face_profile` symmetry.
4. **Batched Inference & Calibration:** Feed un-white-balanced (or training-matched) perspective diffuse skin crops as `(N, 3, H, W)` micro-batches (`<= 4`) into `InferenceSessionPort`, apply Temperature Scaling, Energy OOD, and $\text{ITA}^\circ$-stratified (Mondrian) Split Conformal set generation.

### 3.5 Caching, Boundary Validation, Error Handling & Offline Privacy

- **Storage & Caching Approach Comparison:**

| Concern | Selected Approach | Alternatives Compared & Rejected | Key Rationale |
|---|---|---|---|
| **Local Encrypted Persistence (`EncryptedSQLCipherStore`)** | **`sqlcipher3` (SQLite WAL + AES-256-CBC) + AES-256-GCM blobs** | **Plaintext SQLite**, **DuckDB**, **PostgreSQL** | Plaintext SQLite leaves longitudinal facial biomarkers unprotected at rest; DuckDB is OLAP-oriented rather than concurrent-read OLTP/FTS5; PostgreSQL adds a background daemon unsuitable for single-binary offline Windows/RPi kiosks. `sqlcipher3` WAL + FTS5 runs embedded with zero server overhead (never placed on SMB/NFS shares). |
| **Inference & Frame Caching (`diskcache.FanoutCache` + `imagehash`)** | **`diskcache.FanoutCache` (8 shards) + `imagehash` (`phash`/`dhash`)** | **`@functools.lru_cache`**, **Redis** | `@functools.lru_cache` on instance methods leaks `self` and pins large tensors in process RAM without disk persistence or byte caps; Redis requires an external daemon. `diskcache.FanoutCache` provides bounded (`size_limit`), persistent, sharded SQLite caching across restarts. |

- **Multi-Tier Cache (`diskcache.FanoutCache` + `imagehash`):**
  - **Near-duplicate gate:** `imagehash` (`phash`/`dhash`) Hamming distance check suppresses redundant live frames.
  - **Config-keyed result cache:** `diskcache.FanoutCache` (8 SQLite shards, bounded `size_limit`, TTL) keyed by `SHA-256(diffuse_crop_hash + model_sha256 + pipeline_version + skin_type + budget_tier)`.
- **Contract-First Validation (`api-and-interface-design`):**
  - All REST/WS payloads use Pydantic v2 `BaseModel` with `ConfigDict(strict=True)` and pre-compiled `TypeAdapter`s at system boundaries only.
  - Mutating scan endpoints (`POST /api/v1/scans`) accept an `Idempotency-Key` header, claimed atomically via SQLite `UNIQUE` constraint to prevent duplicate scan records on client retries.
- **RFC 9457 Error Envelope (`application/problem+json`):**
  - Global FastAPI exception handlers map domain errors (`QualityGateError`, `OODFrameRejectedError`, `ValidationError`, `PayloadTooLargeError`) to consistent RFC 9457 JSON (`type`, `title`, `status`, `detail`, `instance`, plus structured `code` and `errors[]` extensions), never leaking stack traces or unescaped HTML.
- **Privacy-First Offline Operation:**
  - Self-host fonts (`Plus Jakarta Sans`, `JetBrains Mono`) and `@mediapipe/tasks-vision` WASM/model bundles under `static/vendor/` (zero external CDN calls).
  - Persist user scan profiles and longitudinal biomarkers in **`sqlcipher3`** (SQLite WAL + AES-256-CBC + PBKDF2-SHA512) with **AES-256-GCM** encrypted local thumbnail/heatmap blobs (`BlobCipherPort`), user-configurable TTL purge, and zero telemetry egress.
  - Upgrade `static/index.html` DOM rendering to `textContent` / safe DOM builders (eliminating `innerHTML` XSS vectors), revoke `URL.createObjectURL` handles immediately on load, and map landmark overlays against video intrinsic aspect ratios rather than `object-fit: cover` CSS guesses.
