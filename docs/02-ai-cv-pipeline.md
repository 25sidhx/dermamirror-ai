# 02 — AI & Computer Vision Pipeline Redesign (Requirement R2)

This document critiques the existing CV/AI pipeline and compares verified, open-source technical alternatives across five sub-areas—(1) Face Detection, Landmarking & Multi-View UV Alignment, (2) Semantic Skin Segmentation & Face Parsing, (3) Dermatological Measurements & Optical Biomarkers, (4) Skin-Condition Classification & Uncertainty/OOD Estimation, and (5) Open-Source Datasets—prioritizing **Phase 1 (RTX 3050 laptop/PC)** first and **Phase 2 (Raspberry Pi 4B/5 & Jetson Orin Nano)** second.

---

## 1. End-to-End Critique of the Current CV/AI Pipeline

1. **Weak Baseline Classifier (`Face Problems.ipynb` Cells 2, 5, 11, 12; `export.pkl`):**
   - `models/skin_classifier.onnx` is a ResNet-50 (~25.6M params, ~4.1G GMACs / ~8.2G FLOPs at `224×224`) trained via `search_images_ddg` on **4,779 web-scraped images** across 15 problem folders (`learn.fine_tune(5)`), reaching `valid_loss = 1.523211` and **`error_rate = 0.486373` (51.36% validation accuracy)**.
   - No **"Healthy / Normal Skin"** class exists in `models/labels.json`. Because `SkinModelEngine._softmax()` (`src/model_engine.py:20-23`) forces logits across 15 problem classes to sum to 1.0, co-occurring conditions (`OILY SKIN` + `LARGE PORES ON FACE` + `BLACKHEADS`) suppress one another, and healthy faces are forced into positive problem labels with uncalibrated confidence.
2. **Train/Inference Domain Shift (`src/model_engine.py:56-64`, `src/face_mesh.py:97-100`):**
   - Training (`Face Problems.ipynb` Cell 11) used raw RGB `RandomResizedCrop(224, min_scale=0.5)`. Runtime `SkinModelEngine.preprocess()` runs `apply_gray_world_wb()` on polygon crops whose non-skin bounding-box pixels were filled with the crop's mean RGB (`_crop_masked_region`), introducing synthetic color patches and lighting shifts absent during training.
3. **Colorimetric & Geometric Defects (`src/cv_biomarkers.py`, `src/face_mesh.py`, `src/face_profile.py`):**
   - **OpenCV `uint8` LAB bug:** `cv2.cvtColor(..., cv2.COLOR_BGR2LAB)` outputs `uint8` scaled values ($L \in [0, 255]$, $a, b \in [0, 255]$ with $+128$ offset), not CIE $L^* \in [0, 100]$, $a^*, b^* \in [-128, 127]$. No **$\text{ITA}^\circ$** skin-tone normalization exists, so fixed thresholds (`a_mean > 131`, `a > 142`, `v >= 195`) exhibit skin-tone bias.
   - **Per-crop WB distortion:** Calling `_pil_to_wb_bgr()` independently on `under_eye` and `lower_face` (`cv_biomarkers.py:137`) shifts each zone's brightness independently before computing `l_cheek - l_under` (`:181-183`), distorting dark-circle contrast.
   - **Glare contamination & coarse texture:** Specular highlights (`v >= 195`) are not separated before measuring redness/pigmentation; `_texture_edge_density()` downsamples crops to `160×160` Sobel+Laplacian, discarding fine wrinkle/pore detail.
   - **Occlusion leaks & cross-view double-counting:** Static 468-point polygons leak beards, bangs, and eyeglasses; `build_multiview_face_profile()` evaluates frontal zone masks on 30°-yaw views without occlusion filtering or UV alignment.
   - **Asymmetric fusion & dynamic quantization:** `0.55 * onnx + 0.45 * prior` applies to only 11 of 15 classes (`src/model_engine.py:126-130`); `scripts/quantize_onnx.py:22-26` uses `quantize_dynamic(..., QuantType.QUInt8)` instead of static QDQ INT8.

*(Literature audit note: `wiki/research-papers.md:17-34` contains three corrupted PMCID/author entries—`Chien et al.` mapped to `PMC8049083` [actually Frew et al. 2021], `van der Kleij et al.` mapped to `PMC7317765` [actually a Yellowstone wolf-killed elk paper], and `PMC7898348` misattributed to `Kasraee et al.`—all three were detected and corrected to verified primary sources in Section 4 below. In addition, the three `arXiv:2607.*` papers—`2607.26461`, `2607.23227`, and `2607.18101`—are noted strictly as existing wiki citations while primary architectural decisions rely on verified primary sources.)*

---

## 2. Sub-Area A: Face Detection, Landmarking & Multi-View / 3D UV Alignment

### 2.1 Candidate Comparison

| Approach | Inputs & Outputs | Verified Primary-Source Benchmarks | License | Hardware Fit (RTX 3050 vs RPi/Jetson) |
|---|---|---|---|---|
| **OpenCV YuNet (`cv::FaceDetectorYN`)** | Dynamic RGB/BGR (`setInputSize`) → Bounding boxes, confidence, 5 landmarks | WIDER FACE AP: **~0.88 (Easy), ~0.86 (Medium), ~0.75 (Hard)**; millisecond-level CPU/GPU inference *(param count not reported in OpenCV Zoo README)* | **MIT** (`opencv/opencv_zoo`) | Replaces `haarcascade_frontalface_default.xml` (`src/face_quality.py`) on both RTX 3050 and RPi 4/5 CPU. |
| **BlazeFace** (inside MediaPipe) | Fixed selfie crop → Bbox + 6 keypoints | Optimized for front-facing close-range; lower WIDER FACE Hard AP vs YuNet | **Apache 2.0** (Google MediaPipe) | Built into `FaceLandmarker` `.task` bundle; fast on WebGL & CPU. |
| **MediaPipe `FaceLandmarker` (`VIDEO` + Blendshapes)** | Image/video stream → **478 3D landmarks** (0–467 + 10 iris), **52 ARKit blendshapes** `[0,1]`, **4×4 pose matrix** | Upright faces (`<~8°` roll, `<80°` yaw); legacy `mp.solutions.face_mesh` deprecated; matches `canonical_face_model.obj` UVs (`0–467`) | **Apache 2.0** (Google AI Edge) | **RTX 3050:** WebGL GPU in browser (`@mediapipe/tasks-vision`) or CPU `VIDEO` mode in Python (Windows Python pip lacks GPU delegate); **RPi/Jetson:** CPU/GPU respectively. |
| **3DDFA_V2** (`cleardusk/3DDFA_V2`, ECCV 2020) | Cropped face (`FaceBoxes`) → 3DMM shape/expr/pose, 68 3D landmarks, **>38,000 dense vertices**, depth | **AFLW2000-3D NME:** `[0°,30°]` **2.63%**, `[30°,60°]` **3.42%**, `[60°,90°]` **4.48%**, **Mean 3.51%**; regression **~1–2 ms/face on CPU** | **MIT** (`arXiv:2009.09960`) | Runs fast on both RTX 3050 and RPi 5 CPU; ideal when steeper profile yaw (`>35°`) exceeds MediaPipe accuracy. |
| **SynergyNet** (`choyingw/SynergyNet`, 3DV 2021) | Facial image → Refined 3DMM + 68 3D landmarks + Euler pose + dense 3D mesh | **AFLW2000-3D NME:** `[0°,30°]` **2.65%**, `[30°,60°]` **3.30%**, `[60°,90°]` **4.27%**, **Mean 3.41%**; Head pose **MAE 3.35**; up to **3000 FPS (RTX 2080)** | **MIT** (`arXiv:2110.09772`) | **RTX 3050:** Negligible GPU cost; **RPi 4/5:** Heavier than 3DDFA_V2 CPU path. |

### 2.2 Selected Design
- **Eliminate Haar Cascade (`src/face_quality.py`):** Use **OpenCV YuNet** as the lightweight fallback detector (for extreme angles/distant frames) and standardize live tracking on **`FaceLandmarker` (`RUNNING_MODE.VIDEO` + `output_face_blendshapes=True`)**.
- **Canonical UV 3-View Texture Unwrapping:** Project `front`, `left` (`14°–48°`), and `right` (`-48°–-14°`) images onto MediaPipe's static `canonical_face_model.obj` UV atlas (vertices `0–467`) using piecewise affine / `cv2.remap` triangle warping weighted by per-triangle surface-normal dot-product ($\cos\theta$ toward camera). Optionally upgrade the 3D mesh fitter to **`3DDFA_V2`** (MIT) if >35° profile stability is needed. This produces a single stitched, foreshortening-aware 2D UV skin atlas that eliminates cross-view lesion double-counting.

---

## 3. Sub-Area B: Semantic Skin Segmentation & Face Parsing

Static 468-landmark polygons fail whenever a user has a beard, mustache, bangs, glasses, or scarf. We compare six real face-parsing models:

| Model | Backbone / Architecture | Input Res & Classes | Verified Primary-Source Benchmarks | License | Hardware Fit |
|---|---|---|---|---|---|
| **SegFormer-B0 (EasyPortrait)** (`arXiv:2304.13509`) | MiT-B0 hierarchical Transformer + all-MLP decoder | `384×384` RGB → **9 classes** (`skin` **explicitly excludes beard**) | **EasyPortrait Table 2:** Model size **14.19 MB**, **Skin mIoU 92.05**, Face Parsing mIoU **81.38**, Portrait mIoU **98.61** *(FPS not reported in Table 2)* | **CC BY-SA 4.0** (Dataset); SegFormer MIT/Apache | **RTX 3050:** Fast ONNX FP16; **Jetson:** Fast TRT; **RPi 5:** Run once per captured frame (not live loop). |
| **BiSeNetV2 (EasyPortrait)** (`arXiv:2304.13509`) | Real-time bilateral CNN | `384×384` RGB → **9 classes** (`skin` excludes beard) | **EasyPortrait Table 2:** Model size **56.5 MB**, **Skin mIoU 91.47**, Face Parsing mIoU **76.72**, Portrait mIoU **97.95** | **CC BY-SA 4.0** (Dataset) | Pure CNN—quantizes cleanly to **Static QDQ INT8** & Hailo `.hef` for **RPi 5** Phase 2. |
| **SegFace (MobileNetV3 / Full)** (`arXiv:2412.08647`) | Class-specific token Transformer decoder + MobileNetV3 / Swin / ResNet | `224²`–`512²` → 19-class (CelebAMask-HQ) or 11-class (LaPa) | **CelebAMask-HQ:** Mean F1 **88.96**, mIoU **81.55** (`512²`); **LaPa:** Mean F1 **93.03**; **MobileNetV3 variant:** **Mean F1 87.91 @ 95.96 FPS** | Academic / CelebAMask-HQ & LaPa weights are **Non-Commercial** | Strongest speed/accuracy ratio on edge hardware, but weights trained on CelebAMask-HQ/LaPa inherit NC restrictions unless retrained on EasyPortrait. |
| **BiSeNet (`zllrunning/face-parsing.PyTorch`)** | ResNet-18 context path + `res3b1` spatial path | `512×512` → 19-class CelebAMask-HQ (`eye_g` glasses, `hat`, `hair`, `skin`) | Official README does not report exact mIoU/F1/params; PyTorch → ONNX (`opset 11+`) exportable | Code **MIT**; CelebAMask-HQ weights **Non-Commercial** | Good for `eye_g` (eyeglasses) mask reference during R&D, though beard is not separated from `skin`. |
| **SegFormer-B5 (`jonathandinu/face-parsing`)** | `nvidia/mit-b5` | `512×512` → 19-class CelebAMask-HQ | **~84.6M params** *(HF card does not list mIoU)* | **Non-Commercial** | Too heavy for RPi CPU; feasible on RTX 3050 only as offline pseudo-labeler. |
| **MediaPipe `selfie_multiclass_256x256.tflite`** | Lightweight ViT segmenter | `256×256` → 6 classes (`face-skin`, `hair`, `body-skin`, etc.) | **~16.4 MB FP32**; Pixel 6: **217.76 ms CPU / 71.24 ms GPU** | **Apache 2.0** | Coarse `256×256` grid misses fine beard/glasses boundaries; insufficient alone. |

### 3.1 Selected Design
- **Phase 1 (RTX 3050) & Open/Commercial-Permissible (`CC BY-SA 4.0`) Path:** Train/deploy **EasyPortrait SegFormer-B0** (`92.05` skin mIoU, `CC BY-SA 4.0`) to produce a crisp beard-, brow-, eye-, lip-, and background-free `skin` mask, optionally intersecting with a lightweight eyeglasses detector or `SegFace MobileNetV3` (if kept academic/non-commercial) before cropping anatomical zones. *(Licensing caveat: unlike `CC BY-NC-*`, `EasyPortrait`'s `CC BY-SA 4.0` permits commercial use, but triggers **ShareAlike** obligations if derivative datasets or trained weights are distributed; proprietary closed-source commercial weights would require internal or permissive-licensed data.)*
- **Phase 2 (RPi 5 / Hailo-8L):** Swap via the segmentation adapter to **EasyPortrait BiSeNetV2** (`91.47` skin mIoU, pure CNN) compiled to **QDQ INT8 / Hailo `.hef`**.

---

## 4. Sub-Area C: Dermatological Measurements & Optical Biomarkers

Every optical defect identified in `src/cv_biomarkers.py` has a mathematically grounded replacement:

1. **True CIE $L^*a^*b^*$ + $\text{ITA}^\circ$ Phototype Normalization** *(Chardon et al. 1991; Del Bino et al. 2013; Ly, Dyer, Feig, Chien, & Del Bino, J. Invest. Dermatol. 2020, 140(1):3–12.e1, `doi:10.1016/j.jid.2019.11.003`)*:
   - Replace OpenCV `uint8` LAB with exact float sRGB $\to$ linear RGB $\to$ CIE XYZ (D65) $\to$ CIE $L^*a^*b^*$ ($L^* \in [0, 100]$, $a^*, b^* \in [-128, 127]$), computed strictly on valid skin-mask pixels **after** specular removal and **without** per-crop white balance.
   - Compute Individual Typology Angle:
     $$\text{ITA}^\circ = \arctan\!\left(\frac{L^* - 50}{b^*}\right) \times \frac{180}{\pi}$$
     mapping each user's healthy cheek reference ROI into the 6 standard tiers (Very Light $>55^\circ$, Light $41^\circ\text{–}55^\circ$, Intermediate $28^\circ\text{–}41^\circ$, Tan $10^\circ\text{–}28^\circ$, Brown $-30^\circ\text{–}10^\circ$, Dark $<-30^\circ$).
   - Express **erythema ($\Delta a^*$)** and **periorbital dark circles ($\Delta L^*$, $\Delta E$, $\Delta\text{ITA}^\circ$)** relative to the user's own healthy cheek baseline *(Logger, de Jong, Driessen, & van Erp, Skin Res. Technol. 2020, interobserver $R^2 = 0.82$; O'Mahony, Allen, Bell, & Marlow, Int. J. Cosmet. Sci. 2021, `PMC7898348`)*.
2. **Specular Glare Separation: Dichromatic Reflection Model (DRM) vs. Cross-Polarized Ring Light:**
   - *Software DRM:* Decompose $\mathbf{I}(\mathbf{x}) = m_d(\mathbf{x})\mathbf{c}_d + m_s(\mathbf{x})\mathbf{c}_s$ via skin-color-constrained Non-Negative Matrix Factorization / specular highlight detection so **specular component $m_s(\mathbf{x})$ feeds the `OILY SKIN` / sebum shine biomarker**, while **clean diffuse skin $m_d(\mathbf{x})\mathbf{c}_d$ feeds CIE $L^*a^*b^*$, Tsumura ICA, and the CNN**.
   - *Hardware Kiosk Option (Phase 2 / R3):* Pair a linear polarizer film on the mirror LED ring-light with an orthogonal ($90^\circ$) polarizer over the camera lens for physical cross-polarization (and optional dual-shot polarized/unpolarized toggle).
3. **Tsumura ICA Chromophore Separation (Hemoglobin vs. Melanin)** *(Tsumura et al., JOSA A 1999 & ACM SIGGRAPH/TOG 2003)*:
   - Apply Independent Component Analysis in the optical density domain ($-\log I_{\text{diffuse}}$) to unmix independent **hemoglobin** (erythema, rosacea, active acne inflammation) and **melanin** (dark spots, post-inflammatory hyperpigmentation) maps while discounting shading vectors. This solves $a^*/b^*$ cross-talk on deeper skin tones (FST IV–VI).
4. **Native-Resolution Wrinkle & Pore Morphology: Gabor + Hessian/Frangi + GLCM vs. Lightweight U-Net** *(Batool et al., Pattern Recognition 2015; Yoon et al., Diagnostics 2023)*:
   - *Option 1 (Zero extra model weights — Phase 1/2 baseline):* Operate at **native ROI resolution** (never `160×160`) on the green/luminance diffuse channel using multi-orientation **Gabor filter banks** + **Hessian/Frangi vesselness/line-ness** for curvilinear forehead and crow's-feet wrinkles, blob/DoG filtering for pores, and **GLCM** (contrast, homogeneity, entropy) for micro-relief roughness.
   - *Option 2 (Learned morphological mask — Phase 1 RTX 3050):* Add a lightweight **U-Net** wrinkle/pore segmentation head on forehead and periorbital ROIs when clinical pixel masks are curated.

---

## 5. Sub-Area D: Skin-Condition Classification, Calibration & OOD Estimation

### 5.1 Backbone Comparison (RTX 3050 Prototype vs. RPi 5 / Jetson Kiosk)

*(Compute units standardized as `GMACs / FLOPs` using `1 GMAC ≈ 2 FLOPs`, with exact evaluation input resolution stated per row.)*

| Backbone / Model | Input Resolution | Params & Compute (`GMACs / FLOPs`) | Primary-Source Accuracy / Domain | License | Phase 1 (RTX 3050) vs. Phase 2 (Kiosk) Fit |
|---|---|---|---|---|---|
| *Current:* **ResNet-50** (`export.pkl`) | `224×224` | ~25.6M params, ~4.1G GMACs / ~8.2G FLOPs | ImageNet ~76.2–76.8%; **51.36% val acc** on 4,779 DuckDuckGo images | fastai/PyTorch | Retire completely. |
| **ConvNeXt-Tiny** (`timm`) | `224×224` | **~28.6M params**, ~4.5G GMACs / ~9.0G FLOPs | ImageNet-1K Top-1: **~82.1%** | **MIT** (Liu et al., CVPR 2022) | **Primary Phase 1 choice:** Pure Conv/LayerNorm/GELU ops accelerate cleanly in **ORT TensorRT FP16** on RTX 3050 and **Jetson Orin Nano**. |
| **EfficientNetV2-S** (`timm`) | `384×384` *(vs `300²` / `224²`)* | **~21.5M params**, **~8.4G–8.8G GMACs / ~16.8G–17.6G FLOPs** @ `384²` *(Tan & Le MAdds = GMACs; `timm`: ~5.4G GMACs / ~10.8G FLOPs @ `300²`; ~2.9G–3.0G GMACs / ~5.8G–6.0G FLOPs @ `224²`)* | ImageNet-1K Top-1: **~83.9%–84.2%** @ `384²` | **Apache 2.0** (Tan & Le, ICML 2021) | **Strong Phase 1 teacher/ensemble partner:** Higher ImageNet accuracy at `384²`, Fused-MBConv works well in FP16 CUDA/TRT. |
| **DINOv2 (`ViT-S/14` / `ViT-B/14`)** | `224×224` *(linear eval)* | S/14: **21M** (384-d); B/14: **86M** (768-d) | ImageNet-1K Linear: **~81.1%** (S/14), **~84.6%** (B/14) | **Apache 2.0** (Meta AI, 2023) | **RTX 3050:** Excellent frozen/LoRA feature extractor for few-shot cosmetic classes (`DARK CIRCLES`, `SEBACEOUS FILAMENTS`). Too heavy for RPi 5 CPU without distillation. |
| **Swin-Tiny** (`timm`) | `224×224` | **~28.3M params**, ~4.5G GMACs / ~9.0G FLOPs | ImageNet-1K Top-1: **~81.2%–81.5%** | **MIT** (Liu et al., ICCV 2021) | Shifted-window attention quantizes less cleanly on ARM INT8/Hailo NPU than pure CNNs. |
| **MobileNetV4** (`timm`, Conv-S / Conv-M / Hybrid-M / Hybrid-L) | `224²` / `256²` / `384²` / `448²` test | **Conv-S (`224²`):** 3.8M, 0.2G GMACs (~0.4G FLOPs)<br/>**Conv-M (`256²`/`224²`):** 9.2M–9.72M, 1.0G GMACs (~2.0G FLOPs)<br/>**Hybrid-M:** `timm` (`448²` test on `384²`-trained ckpt): 11.1M, 3.0G GMACs (~6.0G FLOPs); ECCV 2024 (`256²`): 10.5M, 1.2G GMACs (~2.4G FLOPs)<br/>**Hybrid-L (`384²`):** 35.9M, 7.2G GMACs (~14.4G FLOPs) | ImageNet-1K Top-1:<br/>**Conv-S:** 73.8%<br/>**Conv-M:** 79.1%–80.8% (`79.9%` paper)<br/>**Hybrid-M:** `timm` **83.4%** (`83.39%` @ `448²` test; **82.97%** @ `384²`); ECCV 2024 **80.7%** @ `256²`<br/>**Hybrid-L (`384²`):** **83.4%** | **Apache 2.0** (Qin et al., ECCV 2024) | **Primary Phase 2 Kiosk Student (`Conv-M`):** Distilled from ConvNeXt-Tiny/DINOv2; exports cleanly to **Static QDQ INT8** (RPi 4/5 CPU) and **Hailo-8L `.hef`** (`Hybrid-M` optional on Jetson). |
| **PanDerm** (`PanDerm_Base`) | `224×224` | **ViT-B/16** (~86M) | SOTA across clinical skin tasks (*Nature Medicine*, 2025; SSL on >2M images) | **CC-BY-NC-ND-4.0** (`arXiv:2410.15038`) | Academic research benchmark only on RTX 3050; **Non-Commercial & No-Derivatives** bars commercial product use. |
| **Google Derm Foundation** | `448×448` | BiT-M **ResNet101×3**, 6144-d embedding *(param count not in HF card)* | Clinical dermatology embeddings | **HAI-DEF** (gated; **marked legacy** by Google) | Avoid for new architectures; heavy TF dependency and legacy status. |

### 5.2 Multi-Label Formulation, Calibration & OOD Safety

1. **Multi-Label BCE/Focal Loss + Explicit Healthy Baseline:** Replace 15-way mutually-exclusive softmax with **15 independent sigmoid heads** (`BCEWithLogitsLoss` / asymmetric focal loss) trained with a dedicated `"HEALTHY / CLEAR SKIN"` baseline negative regime (all condition logits low) plus an auxiliary **ACNE04** Hayashi ordinal severity head.
2. **Post-Hoc Calibration — Temperature Scaling** *(Guo et al., ICML 2017, `arXiv:1706.04599`)*: Fit a per-head scalar temperature $T_c$ on a held-out validation split to minimize Expected Calibration Error (ECE) with **zero runtime latency cost**.
3. **Uncertainty & OOD Comparison — MC Dropout / Deep Ensembles vs. Energy OOD + $\text{ITA}^\circ$-Stratified (Mondrian) Split Conformal Prediction:**
   - *MC Dropout* ($K=5$ passes, Gal & Ghahramani 2016) and *Deep Ensembles* ($M=3$ models, Lakshminarayanan et al. 2017) capture epistemic uncertainty on RTX 3050 FP16, but multiply latency $K\times$ / $M\times$ on RPi 5.
   - *Selected Zero-Overhead Primary Pair:* **Energy-Based OOD Scoring** ($E(x) = -T \log \sum_i e^{f_i(x)/T}$, Liu et al., NeurIPS 2020) to reject out-of-distribution inputs (hands, heavy occlusion, extreme glare, non-skin crops) **+ $\text{ITA}^\circ$-Stratified (Mondrian) Split Conformal Prediction** (Angelopoulos & Bates 2021/2023). Computing separate conformal quantiles $\hat{q}_g$ across $\text{ITA}^\circ$ / FST I–VI strata guarantees finite-sample coverage ($1 - \alpha$) equitably across light and dark skin tones—preventing higher false-abstention rates on FST IV–VI—and triggers an explicit `"Uncertain / Retake or Consult Clinician"` state when $|\mathcal{C}(x)|$ exceeds an ambiguity threshold. *(Optionally pair with $M=2\text{–}3$ ensemble distillation during RTX 3050 training, and recalibrate $\hat{q}_g$ and $\tau_{\text{OOD}}$ on a held-out mirror-lighting validation split to close the domain gap from indoor webcams in `EasyPortrait` and crowdsourced US smartphone photos in `SCIN`.)*

---

## 6. Sub-Area E: Open-Source Datasets & Cosmetic-Class Mapping

| Dataset | Exact Image Count | Classes / Labels | License | Documented Biases / Limitations | Role in DermaMirror AI |
|---|---|---|---|---|---|
| **EasyPortrait** (`arXiv:2304.13509`) | **20,000** initial → **40,000** Full-HD indoor | 9 classes (beard excluded from `skin`) | **CC BY-SA 4.0** | Indoor webcam/meeting framing | Train/fine-tune semantic skin parser (`SegFormer-B0` / `BiSeNetV2`). |
| **CelebAMask-HQ** (Lee et al., CVPR 2020) | **30,000** (`512×512`) | 19 semantic classes (`eye_g`, `hair`, `hat`, `skin`) | **Non-Commercial Research** | Studio makeup bias; lacks beard mask | Academic-only eyeglasses/hair evaluation; exclude from commercial weights. |
| **LaPa** (Liu et al., AAAI 2020) | **22,176** (18,176 train / 4,000 test) | 11 classes + 106 landmarks | **Non-Commercial / Academic** | Celebrity/in-the-wild mix | Reference benchmark for SegFace parsing. |
| **SCIN** (Ward et al., *JAMA Netw. Open* 2024) | **10,000+** (>5,000 contributors) | Multi-label dermatologist conditions + confidence + **FST & Monk Skin Tone** | Code **Apache 2.0**; Data **SCIN Public License** | Crowdsourced US smartphone photos | Primary consumer-camera multi-label skin condition + skin-tone fairness validation set. |
| **ACNE04** (Wu et al., ICCV 2019) | **1,457** (`acne04v2`: 1,204) | 4 Hayashi severity grades + lesion boxes | Academic / **CC BY 4.0** mirrors | Small N; primarily East Asian cohort | Acne detection/severity grading (`HORMONAL ACNE`) & cross-view lesion tracking. |
| **Fitzpatrick17k** (Groh et al., CVPRW 2021) | **16,577** | 114 conditions + FST I–VI | **CC BY-NC-SA 3.0** | FST I–III skewed; atlas label noise | Academic-only cross-phototype robustness audit (must verify license before any commercial export). |
| **SkinCon** (Daneshjou et al., NeurIPS 2022) | **3,230** (Fitzpatrick17k subset) | **48** dermatologist concepts (e.g., erythema, scale, plaque) | Annotations **MIT**; images **CC BY-NC-SA 3.0** | Inherits Fitzpatrick17k domain | Concept bottleneck / explainability alignment (`FACE REDNESS`, `ROUGH TEXTURE`). |
| **PAD-UFES-20** (Pacheco et al., 2020) | **2,298** (1,641 lesions) | 6 lesion/cancer classes (ACK, BCC, MEL, NEV, SCC, SEK) | **CC BY 4.0** | Lesion/cancer focus, not cosmetic face | Auxiliary OOD/red-flag lesion referral detector (`DARK SPOTS` vs suspicious lesion alert). |
| **SD-198** (Sun et al., ECCV 2016) | **6,584** | 198 skin diseases | Academic / Research | Long-tail imbalance; close-ups | Auxiliary representation pretraining only. |
| **DermNet (Kaggle / NZ)** | **~19,500** (~15.5k / ~4k) | 23 categories | **CC BY-NC-ND 4.0** (Kaggle); Paid commercial | Watermarks/compression on web mirrors | Academic reference only; avoid in commercial pipelines. |

### 6.1 Bridging Clinical Datasets to DermaMirror's 15 Cosmetic Classes
No single public dermatology dataset labels cosmetic concerns like `EYE BAGS`, `DARK CIRCLES ON FACE`, `LARGE PORES ON FACE`, `SEBACEOUS FILAMENTS`, or `DULL SKIN`. Therefore, DermaMirror AI splits its target space cleanly into:
1. **Optical / Geometric CV Measures (Deterministic):** `DARK CIRCLES` ($\Delta L^*$, $\Delta\text{ITA}^\circ$), `EYE BAGS` (infraorbital shadow/contour + texture), `OILY SKIN` (DRM specular $m_s$), `DULL SKIN` (low $L^*$ + specular micro-contrast), `FOREHEAD WRINKLES` / `UNDER-EYE WRINKLES` (Gabor + Hessian/Frangi), and `FACE REDNESS` ($\Delta a^*$ + Tsumura hemoglobin).
2. **Learned Multi-Label Vision Classifier:** Trained on curated facial/consumer crops from **SCIN + ACNE04 + SkinCon** (for acne, erythema/rosacea, hyperpigmentation/dark spots, texture/scaling, plus healthy negative crops from **EasyPortrait**), with **calibrated meta-fusion** (logistic/stacking calibration over learned logits + deterministic $\text{ITA}^\circ$-normalized biomarkers) replacing the arbitrary 11-of-15 `0.55/0.45` formula.
