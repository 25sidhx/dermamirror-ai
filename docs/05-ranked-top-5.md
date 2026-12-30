# 05 — Ranked Top 5 Highest-Impact Improvements (Requirement R4 Part 3)

This concluding synthesis ranks the **top 5 improvements** from across R1, R2, and R3 by **Technical Value**, **Implementation Feasibility**, and **Final-Year Project Demonstration Potential**—sequenced to maximize reliability and impact on the primary **RTX 3050 prototype** while laying clean foundations for **Phase 2 kiosk deployment**.

---

## Evaluation Rubric

- **Technical Value (1–5):** Depth of structural/scientific defect fixed (accuracy, concurrency, colorimetric fairness, clinical safety).
- **Implementation Feasibility (1–5):** Realistic effort for a final-year engineering team using verified open-source tools without requiring custom hardware fabrication or massive private clinical datasets.
- **Demo Potential (1–5):** How visibly and persuasively the improvement shines in a live Smart Mirror faculty/industry evaluation.

| Rank | Improvement | Technical Value | Feasibility | Demo Potential | Combined Score |
|:---:|---|:---:|:---:|:---:|:---:|
| **#1** | **Multi-Label Backbone (`ConvNeXt-Tiny`) + Calibration, Energy OOD & Mondrian Split Conformal Abstention** | 5 / 5 | 4 / 5 | 5 / 5 | **14 / 15** |
| **#2** | **True CIE $L^*a^*b^*$ + $\text{ITA}^\circ$ + Specular Glare Separation + Tsumura ICA + `EasyPortrait` Skin Masking** | 5 / 5 | 4 / 5 | 5 / 5 | **14 / 15** |
| **#3** | **Async-Safe FastAPI + `onnxruntime-gpu` (TRT FP16 / CUDA) + WebGL Blendshape Capture & Binary WS** | 5 / 5 | 5 / 5 | 4 / 5 | **14 / 15** |
| **#4** | **Canonical UV 3-View Skin Stitching + Encrypted Local Longitudinal Trajectory (`sqlcipher3`)** | 4 / 5 | 4 / 5 | 5 / 5 | **13 / 15** |
| **#5** | **Active-Ingredient Contraindication Graph + AM/PM Scheduler & Offline FTS5 QR Companion** | 4 / 5 | 5 / 5 | 4 / 5 | **13 / 15** |

*(Tie-breaking order reflects foundational dependency: fixing the 51.36% classifier and colorimetric pipeline unlocks trustworthy predictions and measurements before multi-view longitudinal persistence and routine scheduling consume them.)*

---

## #1 — Multi-Label Classifier (`ConvNeXt-Tiny` $\to$ `MobileNetV4`) with Temperature Scaling, Energy OOD & Mondrian Split Conformal Abstention
- **Why #1:** The single largest credibility blocker in the current repository is `export.pkl`—a ResNet-50 trained on 4,779 DuckDuckGo images with **`error_rate = 0.486373` (51.36% val accuracy)**, no healthy class, and uncalibrated softmax (`src/model_engine.py:20-23`, `Face Problems.ipynb` Cell 12). No amount of UI polish can compensate for random-guessing predictions on a healthy or multi-condition face.
- **What Changes:** Train a multi-label `ConvNeXt-Tiny` (RTX 3050 Phase 1, distilled later to `MobileNetV4` QDQ INT8 for Phase 2) on curated facial/consumer splits (**SCIN + ACNE04 + SkinCon + EasyPortrait healthy crops**), paired with zero-overhead **Temperature Scaling**, **Energy OOD rejection**, and **$\text{ITA}^\circ$-stratified (Mondrian) Split Conformal Prediction** sets $\mathcal{C}(x)$ + single-pass **Grad-CAM** attribution.
- **Dependencies:** Clean diffuse crops from #2 and non-blocking GPU serving from #3.
- **Demo Impact:** Judges can test a clear face, a real skin condition, and an occluded/non-face object in front of the mirror and immediately see calibrated multi-label bars, Grad-CAM heatmaps, or a principled *"Uncertain — Retake Frame"* abstention instead of a fabricated 40% diagnosis.

---

## #2 — `EasyPortrait` Semantic Skin Masking + True CIE $L^*a^*b^*$ ($\text{ITA}^\circ$), DRM Glare Separation & Tsumura ICA
- **Why #2:** Currently `src/cv_biomarkers.py` and `src/face_mesh.py` suffer from three compounding physics/CV bugs: OpenCV `uint8` LAB scaling without $\text{ITA}^\circ$, triple/per-crop Gray-World white balancing over mean-filled boxes (`cv_biomarkers.py:137`, `face_mesh.py:97-100`) that corrupts inter-zone contrast, unremoved oil glare, and static polygons that include beards, bangs, and eyeglasses.
- **What Changes:** Intersect `EasyPortrait` (`CC BY-SA 4.0`, `SegFormer-B0` `92.05` skin mIoU) with facial ROIs; separate specular shine ($m_s$) from diffuse skin ($m_d\mathbf{c}_d$) via DRM (with optional low-cost cross-polarized ring-light toggle); compute true CIE $L^*a^*b^*$ + $\text{ITA}^\circ$ phototype tiers, **Tsumura ICA** hemoglobin/melanin maps, and native-resolution **Gabor/Hessian/GLCM** wrinkle/pore features.
- **Dependencies:** Single-pass pipeline orchestration from #3.
- **Demo Impact:** Toggling the **Hemoglobin / Melanin / Specular Oiliness / Beard-Free Skin Mask** layers directly on the mirror canvas—and testing with glasses or a beard—creates an unmistakable engineering and optical-physics showcase.

---

## #3 — Async-Safe FastAPI + `onnxruntime-gpu` (TRT FP16 / CUDA) + WebGL Blendshape-Gated Capture
- **Why #3:** Currently `app_local.py` stalls the asyncio event loop on every `700 ms` poll and analysis request, locks `SkinModelEngine` onto `CPUExecutionProvider` with dynamic `QUInt8` weights (`src/model_engine.py:34-51`), and duplicates Haar + MediaPipe detection.
- **What Changes:** Refactor into FastAPI `lifespan` + `anyio.to_thread.run_sync` + `asyncio.Semaphore(1)` GPU gate; deploy exclusive `onnxruntime-gpu` (`TensorrtExecutionProvider` FP16 + versioned engine cache + `CUDAExecutionProvider` + `IOBinding`) on RTX 3050 behind `InferenceSessionPort`; move live landmarking/blendshape gating (`eyeBlink`, `jawOpen`, pose) to browser `@mediapipe/tasks-vision` WebGL `VIDEO` mode (with 1-slot `drop-oldest` WebSocket fallback and SSE analysis progress).
- **Dependencies:** Foundational runtime substrate for #1, #2, and #4; establishes the exact seam needed for Phase 2 RPi 5 QDQ INT8 / Hailo `.hef` / Jetson TRT.
- **Demo Impact:** Eliminates UI lag during live mirror alignment, demonstrates full RTX 3050 Tensor Core utilization (`trtexec` / ORT benchmark telemetry tab), and enables crisp hands-free auto-capture.

---

## #4 — Canonical UV 3-View Skin Stitching + Encrypted Local Longitudinal Trajectory (`sqlcipher3`)
- **Why #4:** Single-snapshot skin apps lack memory, and current `src/face_profile.py` naively averages frontal crops over 30°-yaw views—double-counting lesions while discarding history on refresh.
- **What Changes:** Unwrap `front`, `left`, and `right` views onto MediaPipe `canonical_face_model.obj` UV coordinates weighted by view-normal cosine ($\cos\theta$), then persist per-zone CIE $\Delta a^*$, $\Delta\text{ITA}^\circ$, wrinkle/pore trends, and **AES-256-GCM** encrypted heatmap blobs inside local **SQLite WAL + `sqlcipher3`** with one-click profile purge.
- **Dependencies:** Clean segmented views from #2 and Pydantic/DB lifecycle from #3.
- **Demo Impact:** Displaying the unwrapped **Canonical 2D Facial Skin Atlas** alongside a multi-session **"Baseline vs. Follow-Up $\Delta a^* / \Delta\text{ITA}^\circ$ Efficacy Chart"** stored strictly offline hits the sweet spot between computer graphics, privacy engineering, and practical user value.

---

## #5 — Active-Ingredient Contraindication Graph + AM/PM Routine Scheduler & Offline FTS5 QR Companion
- **Why #5:** `src/recommender.py` currently returns incompatible exfoliants and retinoids together in `recommendations` (`top_products[:6]` can include `ordinary-retinol-05` + `ordinary-glycolic-7` + `minimalist-salicylic-2`) while `routine` can pair `cerave-sa-cleanser` with `ordinary-retinol-05` or `ordinary-glycolic-7` without AM/PM separation, ignores `avoid_if` pregnancy/barrier warnings (`data/products.json:125`), fails when `budget_tier="premium"` has zero cleansers/serums, and relies on external Google Fonts (`static/index.html:7-9`).
- **What Changes:** Replace the JSON loop with a normalized **SQLite FTS5** catalog (`bm25()` search) + deterministic **active-ingredient compatibility graph** separating **AM** (antioxidants + mandatory Sunscreen) from **PM-A / PM-B** alternating nights, enforcing pregnancy/barrier exclusions with explicit rationale strings, self-hosting UI fonts/assets, and generating on-demand non-PII **mobile QR routine cards**.
- **Dependencies:** SQLite database layer from #4 (or standalone SQLite catalog).
- **Demo Impact:** High feasibility, immediate practical safety win: toggling *"Pregnant / Sensitive Barrier"* in the live demo dynamically swaps out Retinol/AHA and explains *why*—then lets any evaluator scan the QR code onto their phone completely offline.
