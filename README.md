# DermaMirror AI

> **⚠️ Educational & Research Prototype — NOT a Medical Device**
>
> DermaMirror AI is an open-source, experimental computer-vision and smart-mirror prototype released to the community under Apache-2.0. **It does not diagnose skin conditions, provide medical advice, or replace a dermatologist.** Output labels and scores are unvalidated educational estimates; product entries in `data/products.json` are static demo data.

**Local, privacy-first Smart Skin Mirror prototype** — originally built as an EXTC (Electronics & Telecommunication) student project and now open-sourced for community iteration.

Runs **100% locally** with zero cloud image uploads (external Google Fonts have been removed from `static/index.html`): combines a multi-label **`ConvNeXt-Tiny`** classifier, **`SegFormer-B0`** 19-class semantic skin parsing, **MediaPipe 468-landmark** facial meshing, **D65 CIE $L^*a^*b^*$ + $\text{ITA}^\circ$** colorimetry equations, a **Curated Apothecary Shelf** demo recommender, a partial **Rust (Axum + ONNX Runtime)** port, and an early-stage **3D-printable smart mirror CAD draft** (`.STEP` / `.STL`).

---

## Reported Results (Author Runs — Weights Not Included in Git)

> **Reproducibility note:** `.onnx` / `.pt` model binaries are gitignored and `export.pkl` is an unfetched Git LFS pointer (`103 MB`). The metrics below come from the committed metadata file ([models/skin_multilabel_meta.json](models/skin_multilabel_meta.json)) and **cannot be re-run from a fresh clone** until weights are published via Releases / Hugging Face or retrained via the Colab notebook.

| Metric | Legacy `export.pkl` (ResNet-50) | `ConvNeXt-Tiny` (`skin_multilabel_meta.json`) |
|---|---|---|
| **Architecture** | Single-label softmax (no healthy class) | Multi-label sigmoid + `HEALTHY SKIN` class |
| **Calibration** | Uncalibrated softmax | Temperature scaling (`T = 1.7959`) — Val ECE `0.0263 → 0.0146`, Test ECE `0.0124` (pooled) |
| **Held-Out Test Metrics** | `51.36%` val acc (`error_rate=0.486`) | Macro AUROC `0.9919` \| Macro F1 `0.9459` |
| **Inference Speed (Author RTX 3050 6GB)** | `228.1 ms` (`batch=4`, CPU INT8) | `7.6 ms` warm CUDA FP32 (`290.6 ms` full pipeline) |
| **Semantic Skin Parsing** | Landmark polygons only | `SegFormer-B0` 19-class ONNX (`48.7 ms` CUDA; no separate beard class) |
| **ONNX Parity** | — | `max_abs_diff = 1.43e-6` |

### Per-Class Held-Out Test Scores (`models/skin_multilabel_meta.json`)
| Class | AUROC | F1 | Precision | Recall | Test Support (pos/obs) |
|---|---:|---:|---:|---:|---:|
| `HEALTHY SKIN` | `0.9999` | `0.9970` | `1.000` | `0.994` | `165 / 367` |
| `HORMONAL ACNE` | `0.9928` | `0.9307` | `0.913` | `0.950` | `99 / 367` |
| `FACE REDNESS` | `0.9919` | `0.9268` | `0.931` | `0.922` | `103 / 367` |
| `OILY SKIN` | `0.9962` | `0.9706` | `0.952` | `0.990` | `100 / 150` |
| `DRY SKIN` | `0.9785` | `0.9043` | `0.966` | `0.850` | `100 / 150` |

---

## Known Limitations (Honest Open-Source Status)

Please read before deploying or building on this repo:

1. **Datasets, splits & shortcut risk:** Training merges two **disjoint** partial-label datasets (`support_obs` is `367` for the first 3 classes and `150` for oily/dry — no test image has all 5 labels). Deduplication uses exact re-encoded JPEG byte SHA-256 (not perceptual hashing or subject-ID grouping), `combination` maps to both `oily=1` and `dry=1`, and `HEALTHY SKIN` AUROC `0.9999` strongly warrants a shortcut/leakage audit (e.g., Grad-CAM + external datasets). Both Hugging Face datasets are live (verified Dec 2026) but declare **no license** (`license: None`) — see **Datasets & Third-Party Model Licenses** below.
2. **Calibration & heuristic scores:** `src/model_engine.py` blends `0.70 × CNN + 0.30 × CV heuristic priors` at runtime and does not apply the saved `thresholds` (`[0.25, 0.25, 0.725, 0.25, 0.625]`, 3 of which hit the `0.25` search floor). Extra UI scores (dark circles, wrinkles, pores, dull skin, etc.) are **heuristic estimates**, not trained CNN predictions.
3. **Uncalibrated colorimetry & domain shift:** `src/cv_biomarkers.py` applies exact IEC 61966-2-1 sRGB → XYZ (D65) → CIE $L^*a^*b^*$ math, **but** consumer webcams have uncalibrated AWB/AE/tone-mapping with no ColorChecker 3×3 CCM. Expect noticeable color/$\text{ITA}^\circ$ drift under varying room light and across skin tones (especially South Asian / Fitzpatrick III–VI). Physical cross-polarization and controlled high-CRI (`Ra ≥ 95, R9 ≥ 90`) lighting are recommended for real hardware builds.
4. **Rust backend is partial:** `rust/` provides Axum endpoints, ONNX CPU-only inference (`requested_cuda = false`), YCbCr face box heuristics, and 25 unit tests — it **does not** load MediaPipe 468-landmark face meshing or head-pose estimation (`mediapipe_mesh_ready` now truthfully returns `false`).
5. **Hardware CAD is a draft, not ready to print:** `hardware/dermamirror_kiosk.py` (`254 × 448 × 56 mm`) has **no custom PCB, MCU firmware, LED driver, or sensors yet** and has known mechanical gaps before fabrication:
   - `448 mm` height exceeds standard desktop FDM beds (`220–256 mm`) and needs split joints.
   - The `216 × 342 × 8 mm` display pocket is smaller than typical bare 15.6″ IPS panels (e.g., `350.66 × 216.15–223.6 mm`).
   - `camera_bracket` (`21 × 12.5 mm` RPi Cam 3 pattern) lacks mounting holes attaching it to the enclosure.
   - The LED ring channel (`1.5 mm` diffuser clearance) needs a deeper mixing cavity and wire pass-through hole.
   - Rear cavity clearance and side-only ventilation are insufficient for a Raspberry Pi 5 + Active Cooler under sustained load.
6. **Platform assumptions:** Several helper scripts (`tests/conftest.py`, `rust/src/main.rs`) assume Windows paths (`.venv/Scripts/python.exe`, `onnxruntime.dll`), and no real Raspberry Pi 5 CPU/thermal benchmarks have been measured yet.
7. **Docs lag code:** `docs/04-technical-evaluation-and-architecture.md` describes aspirational ideas (`EasyPortrait`, `MobileNetV4`, `Tsumura ICA`, `Mondrian Conformal`, `sqlcipher3`) that are not implemented in `src/`.

---

## System Architecture

```mermaid
flowchart LR
  CAM["Camera / 3-Angle Scan<br/>(Front, Left, Right)"] --> MESH["MediaPipe 468-pt Mesh<br/>+ SegFormer-B0 Skin Mask"]
  MESH --> BIO["D65 CIE L*a*b*<br/>+ ITA° + Specular Heuristic"]
  MESH --> CNN["ConvNeXt-Tiny ONNX<br/>(Multi-Label Sigmoid)"]
  BIO --> FUSE["Heuristic Blend +<br/>Plain-English Summary"]
  CNN --> FUSE
  FUSE --> REC["Demo AM/PM Shelf<br/>+ Conflict Notes + QR"]
```

---

## Key Features
- **Scan-First 5-Screen UI (`static/`):** Initial mirror → Guided 3-angle capture → Streaming progress → Results (Before/After slider with `Zones` / `Redness` / `Oiliness` / `Skin Mask`, plain-English summary, CIE $L^*a^*b^*$ zone stats) → **Curated Apothecary Shelf** demo routine with night-mode transition, live filters, and QR codes.
- **Physics-Inspired Biomarkers (`src/cv_biomarkers.py`):** Exact sRGB → linear RGB → XYZ (D65) → CIE $L^*a^*b^*$, Chardon phototype ($\text{ITA}^\circ$), and fast specular-glare thresholding heuristic.
- **Partial Rust Backend Port (`rust/`):** Axum + Tokio + `ort` CPU EP port with 25 unit tests and JSON contract scaffolding.
- **Draft 3D Smart Mirror Enclosure (`hardware/`):** Parametric `Build123d` 4-part CAD draft (`rear_housing`, `front_bezel`, `led_diffuser`, `camera_bracket`) — see Known Limitations before printing.

---

## Quick Start

### 1. Python Server (RTX 3050 CUDA / CPU)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-local.txt
python app_local.py
```
Open `http://localhost:8000`. *(Place trained `skin_multilabel.onnx` and optional `segformer_b0_face_parsing.onnx` inside `models/` first.)*

### 2. Rust Server (`rust/`)
```powershell
cd rust
$env:PORT = "8000"
cargo run --release
```
*(Uses `ort` `load-dynamic` against `onnxruntime.dll`; runs CPU EP on `x86_64-pc-windows-gnu`.)*

### 3. Train Your Own Model (Free Google Colab T4)
Upload [notebooks/train_dermamirror_multilabel_colab.ipynb](notebooks/train_dermamirror_multilabel_colab.ipynb) to Google Colab → **Runtime → T4 GPU → Run all**. Download the exported `skin_multilabel.onnx` and `skin_multilabel_meta.json` into `models/`.

### 4. Fetch Optional Face-Parsing Weights (`SegFormer-B0`)
```bash
python scripts/download_models.py
```
This downloads `segformer_b0.onnx` (`15.7 MB`) directly from upstream [`yakhyo/face-parsing`](https://github.com/yakhyo/face-parsing/releases/tag/weights) into `models/segformer_b0_face_parsing.onnx` (and prints its license notice).

---

## Datasets & Third-Party Model Licenses

### Training Datasets (Verified Live, Dec 2026)
| Dataset | Files | Pinned Revision (SHA) | Last Modified | License |
|---|---:|---|---|---|
| [Neperl/skin-disease-acne-rosacea-normal](https://huggingface.co/datasets/Neperl/skin-disease-acne-rosacea-normal) | 2,440 | `5455eac047bdb07f2248d6c8cc5c191c357712bc` | `2026-07-10` | Unspecified (`None`) |
| [Prajantha/skintype2](https://huggingface.co/datasets/Prajantha/skintype2) | 901 | `c63944e6ec8a9a1fa2f586cb50d8b52b6ce28a63` | `2026-06-28` | Unspecified (`None`) |

### Model Weights (Separate From Repo Apache-2.0 License)
- **`models/skin_multilabel.onnx`** *(not in git)* — Attach to the GitHub Release (once uploaded by the author) or regenerate via the Colab notebook.
- **`models/segformer_b0_face_parsing.onnx`** *(optional)* — Download from [`yakhyo/face-parsing` releases (`segformer_b0.onnx`, 15.7 MB)](https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b0.onnx) via `python scripts/download_models.py`. **License note:** Trained on CelebAMask-HQ and NVIDIA MiT weights (**non-commercial research only** — NOT covered by Apache-2.0).
- **`models/face_landmarker.task`** — Included in repo (`3.6 MB`, MediaPipe).

---

## Repository Layout
```
├── app_local.py              # FastAPI server (ONNX + SegFormer-B0 + NDJSON/SSE)
├── src/                      # Python CV, MediaPipe mesh, parser, model & recommender
├── rust/                     # Partial Axum + ort Rust port (25 unit tests)
├── static/                   # 5-screen offline frontend (HTML/CSS/JS)
├── hardware/                 # Draft 3D CAD (.step, .stl, .py, .svg, section renders)
├── models/                   # labels.json, skin_multilabel_meta.json (ONNX gitignored)
├── notebooks/                # Colab T4 multi-label training notebook
├── scripts/                  # Data prep, training, ONNX export & quantization
├── data/products.json        # 15 static demo skincare products with INR pricing
├── docs/                     # Architecture notes & improvement roadmap
├── wiki/                     # Literature notes
├── tests/                    # Smoke / E2E test harness (Windows-oriented)
├── CONTRIBUTING.md           # Ground rules & Good First Issues roadmap
└── LICENSE                   # Apache-2.0
```

## Contributing
Contributions are welcome — especially on the hardware/PCB design, CAD fixes, clean perceptual-dedup datasets, ColorChecker calibration, and Linux/RPi benchmarks. See [CONTRIBUTING.md](CONTRIBUTING.md) for the roadmap and ground rules.

## License
[Apache-2.0](LICENSE)
