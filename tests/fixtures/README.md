# Test Fixtures (`tests/fixtures/`)

## Provenance & License
- **Source Portrait (`front.jpg`):** US Public Domain official portrait (`Eileen_Higgins_(Miami–Dade_County_Commissioner)_official_headshot_with_white_background.jpg`, Wikimedia Commons, `Public domain`), cropped upper-center `4:3` and resized to `640x480` RGB JPEG (quality 92).
- **Profile Views (`left.jpg`, `right.jpg`):** Deterministic 3D-landmark Delaunay piecewise-affine yaw rotation (`cv2.Subdiv2D` + `cv2.warpAffine`) using MediaPipe `FaceLandmarker` 478 3D landmarks on `front.jpg` (`-40°` -> `left.jpg`, `+40°` -> `right.jpg`), `640x480` RGB JPEG.
- **Negative Quality Fixtures:**
  - `dark.jpg`: `front * 0.30` with mild unsharp mask so `face_detected=True` and `sharpness >= 40` while `brightness < 60` (`"Too dark — increase front lighting."`).
  - `blurry.jpg`: `cv2.GaussianBlur(front, (25, 25), 8.0)` so `face_detected=True` and `brightness in [60, 220]` while `sharpness < 40` (`"Blurry image — hold steady."`).

## Empirically Verified `CaptureGuideAgent` Metrics (`mirrored=False`, `640x480`)
| Fixture | Stage | `face_detected` | `landmark_count` | `brightness` | `sharpness` | `pose (yaw, pitch, roll)` | `angle_ok` | `is_good` / `is_ready` | `warnings` |
|---|---|---|---|---|---|---|---|---|---|
| `front.jpg` | `front` | `True` | `478` | `157.1` | `563.9` | `(2.6, 2.5, 7.0)` | `True` | `True` / `True` | `[]` |
| `left.jpg` | `left` | `True` | `478` | `140.4` | `900.0` | `(36.2, -3.35, 1.45)` | `True` | `True` / `True` | `[]` |
| `right.jpg` | `right` | `True` | `478` | `150.2` | `874.1` | `(-24.9, -0.41, 8.43)` | `True` | `True` / `True` | `[]` |
| `dark.jpg` | `front` | `True` | `478` | `46.8` | `215.8` | `(2.2, 2.77, 7.02)` | `True` | `False` / `False` | `['Too dark — increase front lighting.']` |
| `blurry.jpg` | `front` | `True` | `478` | `155.6` | `2.8` | `(2.9, 10.17, 8.17)` | `True` | `False` / `False` | `['Blurry image — hold steady.']` |

> Note: Existing root close-up samples (`forehead_wrinkles.jpg`, `harmonal_acne.jpg`, `oily_skin.jpg`) remain untouched in the repository root for `/api/analyze` close-up regression tests.
