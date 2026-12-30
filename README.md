# DermaMirror AI

**Local, privacy-first Smart Skin Mirror & skincare analysis kiosk** — built as an EXTC (Electronics & Telecommunication) final-year major project.

Runs **100% locally** with zero cloud image uploads: combines a calibrated multi-label **`ConvNeXt-Tiny`** classifier, **`SegFormer-B0`** 19-class semantic skin parsing, **MediaPipe 468-landmark** facial meshing, **true D65 CIE $L^*a^*b^*$ + $\text{ITA}^\circ$** colorimetry, a **Curated Apothecary Shelf** AM/PM skincare recommender, a **Rust (Axum + ONNX Runtime)** backend port, and a **4-part 3D-printable smart mirror enclosure** (`.STEP` / `.STL`).

---

## Measured Results (Verified)

| Metric | Legacy `export.pkl` (ResNet-50) | New `ConvNeXt-Tiny` (`skin_multilabel.onnx`) |
|---|---|---|
| **Architecture** | Single-label softmax (no healthy class) | **Multi-label sigmoid + `HEALTHY SKIN` class** |
| **Calibration** | Uncalibrated softmax | **Temperature scaling (`T = 1.7959`)** — Val ECE `0.0263 → 0.0146`, Test ECE **`0.0124`** |
| **Held-Out Test Metrics** | `51.36%` val acc (`error_rate=0.486`) | **Macro AUROC `0.9919` \| Macro F1 `0.9459`** |
| **Inference Speed** | `228.1 ms` (`batch=4`, CPU INT8) | **`7.6 ms` warm CUDA FP32** (`290.6 ms` full pipeline on RTX 3050 6GB) |
| **Semantic Skin Parsing** | Landmark polygons only | **`SegFormer-B0` 19-class ONNX** (`48.7 ms` CUDA; excludes hair, glasses, eyes, brows, lips, background) |
| **ONNX Parity** | — | `max_abs_diff = 1.43e-6` |

### Per-Class Held-Out Test Scores (`models/skin_multilabel_meta.json`)
| Class | AUROC | F1 | Precision | Recall | Test Support (pos/obs) |
|---|---:|---:|---:|---:|---:|
| `HEALTHY SKIN` | `0.9999` | `0.9970` | `1.000` | `0.994` | `165 / 367` |
| `HORMONAL ACNE` | `0.9928` | `0.9307` | `0.913` | `0.950` | `99 / 367` |
| `FACE REDNESS` | `0.9919` | `0.9268` | `0.931` | `0.922` | `103 / 367` |
| `OILY SKIN` | `0.9962` | `0.9706` | `0.952` | `0.990` | `100 / 150` |
| `DRY SKIN` | `0.9785` | `0.9043` | `0.966` | `0.850` | `100 / 150` |

> **Honest note:** Benchmark scores reflect the deduplicated held-out test splits of `Neperl/skin-disease-acne-rosacea-normal` and `Prajantha/skintype2`. Live webcam/kiosk faces under varying room lighting experience domain shift and benefit from controlled `5600K` high-CRI illumination.

---

## System Architecture

```mermaid
flowchart LR
  CAM["Camera / 3-Angle Scan<br/>(Front, Left, Right)"] --> MESH["MediaPipe 468-pt Mesh<br/>+ SegFormer-B0 Skin Mask"]
  MESH --> BIO["True D65 CIE L*a*b*<br/>+ ITA° + DRM Glare Sep."]
  MESH --> CNN["ConvNeXt-Tiny ONNX<br/>(Calibrated Multi-Label)"]
  BIO --> FUSE["Hybrid Fusion +<br/>Plain-English Summary"]
  CNN --> FUSE
  FUSE --> REC["AM/PM Apothecary Shelf<br/>+ Conflict Notes + QR"]
```

---

## Key Features
- **Scan-First 5-Screen UI (`static/`):** Initial mirror → Guided 3-angle capture → Real streaming progress → Results (Before/After slider with `Zones` / `Redness` / `Oiliness` / `Skin Mask`, plain-English summary, CIE $L^*a^*b^*$ zone stats) → **Curated Apothecary Shelf** AM/PM routine with night-mode transition, live filters, and QR codes.
- **Physics-Based Biomarkers (`src/cv_biomarkers.py`):** Exact sRGB → linear RGB → XYZ (D65) → CIE $L^*a^*b^*$, Chardon phototype ($\text{ITA}^\circ$), and Dichromatic Reflection Model specular glare separation (no Gray-World WB applied on pure skin pixels, avoiding $a^*/b^*$ neutralization).
- **Rust Backend Port (`rust/`):** Axum + Tokio + `ort` rewrite with **25/25 passing unit tests** and verified REST/JSON contract parity (`GET /api/health`, `/api/products`, `POST /api/recommend`, `/api/analyze`, `/api/analyze-multiview`, SSE/NDJSON streaming).
- **3D Wall-Mounted Smart Mirror Enclosure (`hardware/`):** Parametric `Build123d` / OpenCASCADE 4-part assembly (`254 × 448 × 56 mm`, **0 collisions**, `is_valid_brep: True`):
  - `rear_housing` — `4 mm` walls, 6 side cooling slots, bottom USB-C/IO slot, **Raspberry Pi 5 standoffs (`58 × 49 mm`)**, **VESA `75 × 75 mm`** mount pad
  - `front_bezel` — recessed `15.6"` portrait two-way mirror pocket, `Ø24 mm` optical camera bore, `Ø72 / Ø46 mm` LED ring-light collar
  - `led_diffuser` — `3 mm` frosted opal acrylic diffuser ring
  - `camera_bracket` — `38 × 30 × 4 mm` carrier (`4 × M2` pattern)

---

## Quick Start

### 1. Python Server (RTX 3050 CUDA / CPU)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-local.txt
python app_local.py
```
Open `http://localhost:8000`.

### 2. Rust Server (`rust/`)
```powershell
cd rust
$env:PORT = "8000"
cargo run --release
```
*(Uses `ort` `load-dynamic` against `onnxruntime.dll`; runs on CPU EP on `x86_64-pc-windows-gnu`.)*

### 3. Train Your Own Model (Free Google Colab T4)
Upload [notebooks/train_dermamirror_multilabel_colab.ipynb](notebooks/train_dermamirror_multilabel_colab.ipynb) to Google Colab → **Runtime → T4 GPU → Run all**. Download the exported `skin_multilabel.onnx` and `skin_multilabel_meta.json` into `models/`.

---

## Repository Layout
```
├── app_local.py              # FastAPI server (CUDA ONNX + SegFormer-B0 + SSE/NDJSON)
├── src/                      # Python CV, MediaPipe mesh, parser, model & recommender
├── rust/                     # Axum + ort Rust rewrite (25/25 unit tests)
├── static/                   # 5-screen luxury editorial frontend (HTML/CSS/JS)
├── hardware/                 # 3D CAD (.step, .stl, .py, .svg, section renders)
├── models/                   # labels.json, skin_multilabel_meta.json (ONNX gitignored)
├── notebooks/                # Colab T4 multi-label training notebook
├── scripts/                  # Data prep, training, ONNX export & quantization
├── data/products.json        # 15 curated skincare products with INR pricing
├── docs/                     # Architecture analysis & ranked improvement roadmap
└── tests/                    # Smoke / E2E test harness
```

## License
Apache-2.0
