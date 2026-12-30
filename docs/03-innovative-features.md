# 03 — 10 Innovative, Practical Differentiating Features (Requirement R3)

Each feature below is designed specifically to elevate **DermaMirror AI** from a generic single-photo classifier into a cohesive, privacy-first Smart Mirror system—directly hooked into our redesigned architecture and realistic for a final-year engineering team to build and demonstrate.

---

## Feature 1: Pose- & Blendshape-Gated Hands-Free Mirror Capture
- **User Value:** Eliminates awkward smartphone buttons and motion-blurred or mid-blink scans in front of a physical mirror. Users simply look naturally at the mirror (`front`, `left`, `right`), and the capture triggers automatically only when lighting, sharpness, pose, and neutral facial expression converge.
- **Exact Technical Hook:** Enables `output_face_blendshapes=True` on MediaPipe `FaceLandmarker` (currently omitted in `src/face_mesh.py:111-118`). On Phase 1 RTX 3050 laptops/browsers, `@mediapipe/tasks-vision` runs locally via WebGL `RunningMode.VIDEO` (`detectForVideo`), checking `eyeBlinkLeft/Right < 0.35`, `jawOpen < 0.25`, `mouthSmileLeft/Right < 0.4`, Euler pose targets, and Laplacian sharpness before posting high-res frames. Headless kiosks use the `WS /api/v1/stream/guidance` 1-slot `drop-oldest` WebSocket fallback.
- **Why Realistic for a Final-Year Project:** `FaceLandmarker` already ships `models/face_landmarker.task` in the repo; enabling blendshape gating and migrating the existing `readyStreak` logic (`static/index.html:620-625`) to WebGL `VIDEO` mode requires no new model training.

---

## Feature 2: Canonical UV 3-View Skin Stitching & Cross-View Lesion Deduplication
- **User Value:** Prevents misleading severity inflation where an acne cluster or dark spot visible in both `front` and `left`/`right` views is counted twice (`src/face_profile.py:52-89`), while capturing lateral cheek and jawline areas invisible from straight-on selfies.
- **Exact Technical Hook:** Replaces independent 2D zone averaging in `src/face_profile.py` with a `CanonicalUVStitcher` module that maps vertices `0–467` from `front`, `left`, and `right` frames onto MediaPipe's static `canonical_face_model.obj` UV atlas via piecewise affine `cv2.remap`, blending pixels by surface-normal view cosine ($\cos\theta$) so oblique foreshortened skin is downweighted and each facial coordinate appears once in the stitched texture map.
- **Why Realistic for a Final-Year Project:** `canonical_face_model.obj` UV topology is standardized and publicly shipped in MediaPipe; rasterizing a 512×512 UV atlas in OpenCV/NumPy is pure deterministic geometry that produces an immediately striking demo visual ("3D unwrapped skin map").

---

## Feature 3: Phototype-Calibrated ($\text{ITA}^\circ$) Chromophore & Glare-Separated Imaging
- **User Value:** Fixes skin-tone bias where fixed $a^*/V$ thresholds (`src/cv_biomarkers.py:150-175`) misclassify deeper skin tones (FST IV–VI) or mistake forehead oil shine for pigmentation variance. Users receive fair, reproducible erythema, dark-circle, and sebum scores across all skin tones.
- **Exact Technical Hook:** Converts diffuse skin pixels to true float CIE $L^*a^*b^*$ + $\text{ITA}^\circ$ (`Ly, Dyer, Feig, Chien, & Del Bino, 2020, doi:10.1016/j.jid.2019.11.003`), separates specular reflection $m_s(\mathbf{x})$ (`OILY SKIN`) from diffuse skin $m_d(\mathbf{x})\mathbf{c}_d$ via Dichromatic Reflection Model (DRM), and decomposes diffuse skin via **Tsumura ICA** into independent **hemoglobin** and **melanin** channels. Includes a **"Cross-Polarized Ring-Light Mode"** calibration toggle in kiosk settings when orthogonal linear polarizers are mounted on the mirror's LED ring and camera lens.
- **Why Realistic for a Final-Year Project:** Linear-algebraic color transforms, DRM/NMF, and 2×2/3×3 ICA unmixing run in pure NumPy/SciPy in milliseconds without GPU VRAM overhead, and adding low-cost linear polarizer film sheets over a webcam + LED ring makes an unforgettable live hardware-software EXTC demo.

---

## Feature 4: Beard-, Bangs- & Eyewear-Aware Semantic Skin Masking (`EasyPortrait`)
- **User Value:** Stops facial hair, eyeglasses frames, and forehead bangs from triggering false `"ROUGH TEXTURE ON FACE"`, `"DARK CIRCLES ON FACE"`, or `"HORMONAL ACNE"` alerts—a major flaw of the current 468-point static polygons (`src/face_mesh.py:219-272`).
- **Exact Technical Hook:** Inserts an `EasyPortrait` (`CC BY-SA 4.0`) semantic segmentation stage (`SegFormer-B0` on RTX 3050 FP16, `BiSeNetV2` QDQ INT8 / Hailo `.hef` on RPi 5) inside `VisionPipeline`, intersecting the semantic `skin` mask (which explicitly excludes beards) with anatomical landmark ROIs before any colorimetry, texture, or classifier crop is computed. Users also see the clean skin-only mask percentage (`valid_skin_coverage`) in diagnostics.
- **Why Realistic for a Final-Year Project:** Pretrained EasyPortrait weights (`hukenovs/easyportrait`) are open-source and directly exportable to ONNX—no custom pixel-annotation campaign is required.

---

## Feature 5: Calibrated Confidence, Energy OOD Rejection & Conformal Uncertainty Abstention
- **User Value:** Rather than hallucinating `"HORMONAL ACNE: 42%"` on a blurry image, heavy makeup, an occluded face, or healthy clear skin (`src/model_engine.py:20-23`), the mirror explicitly communicates calibrated certainty or abstains safely with actionable advice (*"Retake under even lighting"* or *"Ambiguous lesion — consult a dermatologist"*).
- **Exact Technical Hook:** Wraps the multi-label classifier logits in **Temperature Scaling** (zero extra inference cost), computes the **Energy OOD score** $E(x) = -T \log \sum_i e^{f_i(x)/T}$ against a threshold $\tau_{\text{OOD}}$ calibrated on non-face/glare/blur samples, and outputs an **$\text{ITA}^\circ$-stratified (Mondrian) Split Conformal Prediction** set $\mathcal{C}(x)$ guaranteeing $1-\alpha$ coverage equitably across FST I–VI. If $E(x) > \tau_{\text{OOD}}$ or $|\mathcal{C}(x)|$ exceeds the ambiguity budget, the response returns an explicit `abstention_reason` alongside `status="uncertain"`.
- **Why Realistic for a Final-Year Project:** Temperature scaling and split conformal calibration are ~30 lines of NumPy/SciPy fitting on a held-out validation split and add sub-millisecond runtime overhead.

---

## Feature 6: Encrypted Local Longitudinal Skin Trajectory & Regimen Efficacy Tracker
- **User Value:** Skincare products take weeks to work; a single static snapshot cannot tell a user whether niacinamide or azelaic acid is actually calming redness or fading post-acne marks. Users track objective multi-week **$\Delta a^*$ (redness)**, **$\Delta\text{ITA}^\circ$**, **sebum shine**, and **wrinkle/pore density** curves locally on their mirror without uploading face photos to any cloud.
- **Exact Technical Hook:** Stores per-scan UV-aligned zone metrics, calibrated condition probabilities, and active-routine snapshots in local **SQLite WAL + `sqlcipher3`** (AES-256-CBC), while saving cropped heatmaps/thumbnails as **AES-256-GCM** encrypted blobs on disk with user-controlled retention TTL and instant one-click purge (`DELETE /api/v1/profiles/{id}`). Longitudinal comparisons align to identical canonical UV coordinates (`Feature 2`) and track baseline deltas per zone.
- **Why Realistic for a Final-Year Project:** Standard `sqlcipher3` + Python `cryptography` (`AESGCM`) require zero external database servers and power an impressive "Week 1 vs. Week 4 Progress" dashboard tab in the UI.

---

## Feature 7: Active-Ingredient Contraindication Graph & AM/PM Routine Scheduler
- **User Value:** Prevents skin-barrier damage caused by `src/recommender.py`, where `recommendations` (`top_products[:6]`) can return all three conflicting actives (`ordinary-retinol-05` + `ordinary-glycolic-7` + `minimalist-salicylic-2`) together and `routine` (picking 1 item per category) can still pair `cerave-sa-cleanser` with `ordinary-retinol-05` or `ordinary-glycolic-7` without AM/PM separation—or recommend retinoids during pregnancy (`data/products.json:125`). Users get a safe, conflict-free **Morning (AM)** and **Evening (PM / Alternating Nights)** schedule with clear explanations of why an item was separated or excluded.
- **Exact Technical Hook:** Replaces the JSON loop in `src/recommender.py` with a normalized SQLite ingredient-interaction graph (`Retinoid <-> AHA/BHA`, `Retinoid <-> Benzoyl Peroxide`, `Retinoid <-> L-Ascorbic Acid`, `L-Ascorbic Acid <-> Benzoyl Peroxide`, plus `is_pregnant_or_nursing` and `barrier_compromised` hard exclusions) that partitions selected treatments across AM, PM-A, and PM-B slots, guarantees daily **Sunscreen** inclusion in AM when actives are prescribed, and returns structured `excluded_reasons[]` and `conflict_resolutions[]`.
- **Why Realistic for a Final-Year Project:** Dermatological active-compatibility rules form a compact ~15–25 edge directed graph in Python/SQLite—100% deterministic, zero ML training needed, and immediately demonstrable by toggling `"Pregnant / Sensitive Barrier"` in the UI.

---

## Feature 8: Explainable Mirror Heatmap Overlays (Tsumura Chromophores + Grad-CAM)
- **User Value:** Transforms opaque percentage bars into an intuitive Smart Mirror visual overlay showing *where* vascular inflammation (hemoglobin map), hyperpigmentation (melanin map), surface oiliness (specular map), and classifier attention (Grad-CAM) reside on the user's own face.
- **Exact Technical Hook:** Exposes intermediate spatial maps from the ONNX classifier's final convolutional block (via an auxiliary ONNX output tensor `conv_features` + linear head weights on RTX 3050, or cached per-zone Grad-CAM) alongside Tsumura ICA hemoglobin/melanin overlays and Gabor wrinkle line masks, aligned directly onto the live/captured mirror canvas.
- **Why Realistic for a Final-Year Project:** Adding `conv_features` as a second output in `torch.onnx.export` makes Grad-CAM a single matrix multiply (`weights @ features`) at inference time—no backward pass required in production.

---

## Feature 9: Perceptual-Hash Cache & Thermal/Power-Aware Execution Profiles
- **User Value:** Prevents redundant GPU/CPU heating during continuous mirror use (critical for 35W–80W RTX 3050 laptops and fan-limited Raspberry Pi / Jetson kiosks) while delivering instant responses for unchanged frames or re-queried budget/skin-type filter changes.
- **Exact Technical Hook:** Combines **`imagehash` (`phash`/`dhash`)** near-duplicate frame gating with **`diskcache.FanoutCache`** keyed by `SHA-256(diffuse_crop_hash + model_sha256 + pipeline_version)`—plus decoupled **`hardware_profile`** (`rtx3050_fp16 | jetson_trt | rpi_qdq | rpi_hailo`, read-only at startup) and runtime **`power_profile`** (`performance | eco`) selectable via config or `PUT /api/v1/system/power-profile`, dynamically bounding ONNX batch size and guidance FPS.
- **Why Realistic for a Final-Year Project:** `imagehash` and `diskcache` are lightweight pip packages, and cleanly separating `InferenceSessionPort` profiles directly demonstrates Phase 1 $\to$ Phase 2 hardware engineering discipline.

---

## Feature 10: Offline-First Local Catalog Search (SQLite FTS5) & Zero-Cloud Mobile QR Routine Companion
- **User Value:** Users standing at a bathroom or retail kiosk can search ingredients/concerns offline in milliseconds (e.g., *"ceramides no fragrance"*) and scan a QR code on their phone to carry home a clean, self-contained **AM/PM routine summary**—without sending facial photos, health conditions, or telemetry to any cloud server.
- **Exact Technical Hook:** Indexes the expanded product catalog in **SQLite FTS5** (`tokenize='porter unicode61'`, weighted `bm25()`, strict query token escaping) exposed via `GET /api/v1/products`, and replaces the import-time `QR_CACHE` (`app_local.py:59-61`) with on-demand QR generation (`GET /api/v1/routines/{scan_id}/qr`) encoding an offline-friendly compressed routine card (or local LAN deep-link URL when kiosk hotspot mode is enabled) containing strictly the non-PII product steps and AM/PM instructions.
- **Why Realistic for a Final-Year Project:** Python's standard `sqlite3` ships FTS5 built-in, and `qrcode` is already in `requirements-local.txt:9`.
