# Contributing to DermaMirror AI

Thanks for helping improve **DermaMirror AI**! This project is released to the community under the **Apache-2.0** license as an experimental, **non-diagnostic** local skin-imaging and computer-vision prototype.

## Ground Rules

1. **No medical claims:** Do not frame outputs as diagnoses, clinical accuracy guarantees, or prescription advice. Keep language cosmetic/educational.
2. **Privacy first:** No cloud image uploads, no external CDN tracking/fonts, and no committed personal face photos. Any human-subject testing must use explicit consent (and Institutional Ethics Committee approval where applicable).
3. **Honest benchmarks:** Report perceptual-hash deduplicated splits, per-class metrics, confidence intervals, and real lighting/skin-tone limitations. Do not report shortcut-inflated scores without diagnostics (e.g., Grad-CAM, external test sets).
4. **Reproducibility:** Pin dataset revisions, script versions, and model checksums. Never check in large binary weights directly to git; use GitHub Releases or Hugging Face links with SHA-256 hashes.

## Good First Issues (Open Community Roadmap)

### Hardware, Optics & CAD (`hardware/`)
- [ ] **Split CAD for desktop FDM printers:** The current enclosure (`254 × 448 × 56 mm`) exceeds standard `220×220 mm` / `256×256 mm` print beds. Add dovetail/bolted split joints or an alternative 2020 aluminum extrusion + acrylic frame.
- [ ] **Fix 15.6″ LCD pocket & internal Z-stack:** Current pocket (`216 × 342 × 8 mm`) is smaller than standard bare 15.6″ panels (e.g., AUO `B156HAN02.1`, `350.66 × 216.15–223.6 mm`), and the rear cavity lacks height for a Raspberry Pi 5 Active Cooler.
- [ ] **Mount `camera_bracket` properly:** Add enclosure mounting tabs/holes, LED wire pass-through hole, diffuser retention lip, and top/bottom chimney vents.
- [ ] **Open-source KiCad PCB & illumination:** Design a 2-layer carrier PCB with `ESP32`/`STM32`, analog-dimmed constant-current LED driver (`AL8860`/`LM3409`) for flicker-free CRI 95+ / R9 ≥ 90 illumination, `AS7341` spectral sensor, `VL53L5CX` ToF distance gate, and dual-mode cross-polarized/unpolarized switching.

### ML, Colorimetry & Fairness (`scripts/`, `src/`)
- [ ] **Publish `skin_multilabel.onnx`:** Attach `skin_multilabel.onnx` to the GitHub Release (with SHA-256 hash) and clean up the legacy LFS pointer `export.pkl`. (`scripts/download_models.py` already fetches upstream `segformer_b0.onnx`.)
- [ ] **Audit dataset licenses & deduplication:** URLs/SHAs are pinned in `README.md`, but both datasets declare `license: None`; verify reuse terms and replace exact-byte SHA-256 dedup in `scripts/prepare_multilabel_data.py` with perceptual hashing (`phash`/`dhash`) and subject-level splitting.
- [ ] **Audit calibration & heuristics:** Run ablations comparing CNN-only vs. blended `0.70/0.30` priors, use calibrated `thresholds` cleanly (instead of leaving them unused), and evaluate `EfficientNet-B0` / `MobileNetV3/V4` baselines on identical splits.
- [ ] **ColorChecker calibration pipeline:** Add optional `RAW12` / locked-WB capture and a 3×3 Color Correction Matrix (`ΔE₀₀` evaluation script) so colorimetry is actually grounded under controlled illumination.
- [ ] **Diverse skin-tone testing:** Evaluate fairness and segmentation (including beards/glasses) across Fitzpatrick I–VI, especially South Asian skin types III–V.

### Software & Cross-Platform Support (`app_local.py`, `rust/`, `tests/`)
- [ ] **Linux / macOS / Raspberry Pi 5 benchmarks:** Replace Windows-only paths in `tests/conftest.py` and `rust/src/main.rs`, and publish real p50/p95 CPU/NPU latency measurements.
- [ ] **Rust backend parity:** Integrate facial landmark detection and head-pose estimation in `rust/` so left/right capture guidance works without Python.
- [ ] **Unit tests:** Add Python unit tests covering `src/cv_biomarkers.py` (including `ITA°` edge cases), `src/recommender.py`, and API validation limits.
- [ ] **Docs alignment:** Sync `docs/04-technical-evaluation-and-architecture.md` with what is actually implemented vs. aspirational roadmap items.

## Submitting a Pull Request

1. Fork the repository and create a feature branch.
2. Keep changes focused and note what you actually tested (hardware/OS/Python or Rust versions).
3. Include real output logs or screenshots for UI/CAD/model changes — never fabricate benchmark numbers.
4. For any change under `src/` or `rust/`, run the corresponding tests where available:
   - Python: `pytest`
   - Rust: `cd rust && cargo test`
