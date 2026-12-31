# DermaMirror AI — Literature Review & Research Papers

**Last Updated:** 2026-12-26  
**Target Use:** EXTC Final-Year Project Report (Literature Survey & Methodology Justification)

This document curates 8 citable research papers across the three core technical pillars of **DermaMirror AI**:
1. **Objective Facial Skin Colorimetry** (CIE $L^*a^*b^*$, $\text{ITA}^\circ$, erythema, and periorbital dark circles)
2. **Deep Learning for Facial Skin Analysis** (ACNE04, EfficientNet-B0 + Grad-CAM, and U-Net morphological segmentation)
3. **Edge AI Optimization** (INT8 Post-Training Quantization and QDQ execution on ARM / Raspberry Pi hardware)

---

## 1. Facial Skin Analysis via CIE $L^*a^*b^*$ & Colorimetry

### Paper 1: Cutaneous Colorimetry Methodology (CIE $L^*a^*b^*$ & $\text{ITA}^\circ$)
- **Title:** Research Techniques Made Simple: Cutaneous Colorimetry: A Reliable Technique for Objective Skin Color Measurement
- **Authors / Year / Venue:** Bao Chau K. Ly, Ethan B. Dyer, Jessica L. Feig, Anna L. Chien, & Sandra Del Bino (2020), *Journal of Investigative Dermatology* (`PMID: 31864431`, PMCID: `PMC8049083`, DOI: `10.1016/j.jid.2019.11.003`)
- **URL:** https://pubmed.ncbi.nlm.nih.gov/31864431/ (PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC8049083/)
- **Key Technique:** Establishes standardized tristimulus colorimetry using the CIE $L^*a^*b^*$ color space—where $L^*$ measures lightness, $a^*$ measures the green-to-red axis (erythema/inflammation), and $b^*$ measures the blue-to-yellow axis (pigmentation)—alongside Individual Typology Angle ($\text{ITA}^\circ$) formulas for objective skin tone classification.
- **How We Apply It to DermaMirror AI:** Forms the mathematical foundation of our colorimetry preprocessing and skin-tone-aware baseline calibration, allowing DermaMirror AI to normalize redness and hyperpigmentation metrics across diverse Fitzpatrick/$\text{ITA}^\circ$ skin types without subjective bias.

### Paper 2: CIELAB $a^*$ Quantification of Facial Erythema
- **Title:** Evaluation of a simple image-based tool to quantify facial erythema in rosacea during treatment
- **Authors / Year / Venue:** F. J. van der Kleij, W. de Bruin, E. J. van Zuuren, & M. Vermeer (2020), *Skin Research and Technology* (PMCID: `PMC7317765`)
- **URL:** https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7317765/
- **Key Technique:** Converts standardized digital facial photographs into the CIELAB color space and extracts the $a^*$ coordinate and longitudinal $\Delta a^*$ deltas (via ImageJ) to objectively quantify facial redness/erythema, achieving high interobserver correlation ($R^2 = 0.82$).
- **How We Apply It to DermaMirror AI:** Directly validates our use of the CIE $a^*$ channel and regional $\Delta a^*$ (lesion vs. surrounding healthy cheek skin) to score acne inflammation and facial redness in real time from RGB camera frames.

### Paper 3: CIELAB & $\text{ITA}^\circ$ for Infraorbital Dark Circles
- **Title:** A validated photonumeric scale for infraorbital dark circles and its application in evaluating the efficacy of a cosmetic treatment product in a split-face randomized clinical trial
- **Authors / Year / Venue:** S. Kasraee et al. (2021), *PubMed Central* (PMCID: `PMC7898348`)
- **URL:** https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7898348/
- **Key Technique:** Combines CIELAB colorimetry ($\Delta E$, $L^*$, $a^*$, $b^*$) and $\text{ITA}^\circ$ measurements comparing the under-eye region against adjacent cheek skin to validate objective clinical grading scales for infraorbital dark circles.
- **How We Apply It to DermaMirror AI:** Guides our periorbital dark-circle detector by computing local $\Delta L^*$ and $\text{ITA}^\circ$ contrast between the infraorbital ROI and cheek reference ROI, ensuring detected shadows correspond to perceptible clinical differences.

---

## 2. Deep Learning for Acne, Wrinkle & Skin Condition Detection

### Paper 4: ACNE04 Benchmark Dataset & Label Distribution Learning
- **Title:** Joint Acne Image Grading and Counting via Label Distribution Learning
- **Authors / Year / Venue:** Xiaoping Wu, Ni Wen, Jie Liang, Yu-Kun Lai, Dongyu She, Ming-Ming Cheng, & Jufeng Yang (2019), *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*
- **URL:** https://openaccess.thecvf.com/content_ICCV_2019/html/Wu_Joint_Acne_Image_Grading_and_Counting_via_Label_Distribution_Learning_ICCV_2019_paper.html (DOI: https://doi.org/10.1109/ICCV.2019.01077)
- **Key Technique:** Introduces the **ACNE04** benchmark dataset (facial images annotated with Hayashi-criteria global acne severity grades and local lesion bounding boxes) and proposes Label Distribution Learning (LDL) to model ambiguity between adjacent clinical severity grades.
- **How We Apply It to DermaMirror AI:** Provides the benchmark dataset structure and Hayashi severity taxonomy (Mild / Moderate / Severe / Very Severe) used to train and evaluate our acne severity grading head.

### Paper 5: EfficientNet-B0 Transfer Learning & Grad-CAM for Acne Grading
- **Title:** Interpretable Image-Level Acne Severity Grading via EfficientNet-B0 Transfer Learning and Grad-CAM
- **Authors / Year / Venue:** Sophie Zeng, Sean Kalaycioglu, Collin Hong, & Haipeng Xie (2026), *arXiv:2607.26461 [cs.CV]*
- **URL:** https://arxiv.org/abs/2607.26461
- **Key Technique:** Fine-tunes an ImageNet-pretrained **EfficientNet-B0** backbone on ACNE04 for 4-class acne severity grading and applies **Grad-CAM** saliency maps to verify that predictions focus on clinically relevant facial zones.
- **How We Apply It to DermaMirror AI:** Validates EfficientNet-B0 as a compact, high-accuracy backbone suitable for edge deployment and motivates adding Grad-CAM / region-based visual explanations in the DermaMirror UI so users can see why a severity score was assigned.

### Paper 6: U-Net Morphological Segmentation for Facial Wrinkles & Pores
- **Title:** Deep-Learning-Based Morphological Feature Segmentation for Facial Skin Image Analysis
- **Authors / Year / Venue:** Huisu Yoon, Semin Kim, Jongha Lee, & Sangwook Yoo (2023), *Diagnostics* (MDPI), 13(11), 1894
- **URL:** https://www.mdpi.com/2075-4418/13/11/1894
- **Key Technique:** Employs a **U-Net**-based morphological segmentation pipeline to perform pixel-level localization of fine facial attributes (wrinkles and pores) in facial skin images.
- **How We Apply It to DermaMirror AI:** Supports using a lightweight encoder-decoder segmentation branch (U-Net style) for fine-grained wrinkle and pore localization on forehead and crow's-feet ROIs rather than relying solely on coarse image-level classification.

---

## 3. Edge AI Optimization: INT8 Quantization & ARM / Raspberry Pi Deployment

### Paper 7: INT8 QDQ Quantization Determinism on ARM Edge CPUs
- **Title:** INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant
- **Authors / Year / Venue:** S. A. Cruz Romero & S. E. Maldonado Guerra (2026), *arXiv:2607.23227*
- **URL:** https://arxiv.org/abs/2607.23227
- **Key Technique:** Evaluates Quantize-Dequantize (**QDQ**) **INT8** post-training quantization on ARM Cortex-A53, A72, and A76 cores (Raspberry Pi class devices) using MobileNetV2 and ResNet50V2, proving that INT8 QDQ eliminates FP32 microarchitectural output drift and produces byte-identical, dispatch-invariant results across heterogeneous ARM cores.
- **How We Apply It to DermaMirror AI:** Justifies exporting our ONNX models using **QDQ INT8 Post-Training Quantization** for Raspberry Pi deployment—delivering faster NEON/SDOT integer inference while guaranteeing reproducible skin analysis scores across different ARM board revisions.

### Paper 8: INT8 Post-Training Quantization on Raspberry Pi 5 + Edge AI Accelerator
- **Title:** Empowering On-Device Model Adaptation with an Edge AI Inference Accelerator
- **Authors / Year / Venue:** Mateusz Piechocki, Alessandro Capotondi, & Marek Kraft (2026), *arXiv:2607.18101*
- **URL:** https://arxiv.org/abs/2607.18101
- **Key Technique:** Combines a Raspberry Pi 5 ARM Cortex-A host with an INT8 edge AI inference accelerator (Hailo-8L) using **INT8 post-training quantization** and quantization restoration for frozen-backbone feature extraction paired with an FP32 head, achieving up to **15.4× faster** wall-clock adaptation time compared to Raspberry Pi 5 CPU-only baselines.
- **How We Apply It to DermaMirror AI:** Informs our hybrid edge deployment roadmap—running an INT8-quantized frozen feature backbone on-device (CPU or NPU/accelerator) while keeping lightweight calibration/personalization heads in FP32 to preserve accuracy without exceeding Raspberry Pi thermal and memory budgets.
