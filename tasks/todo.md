# Task Breakdown: Editorial Skincare Recommendations Redesign

## Task 1: Enrich `data/products.json` with Verified Product Photography & Split Categories
**Description:** Inspect the official `product_url` pages (and `recommendation.xlsx` where applicable) to add verified `image_url`s for all 15 existing products in `data/products.json`, and refine `"Treatment / Serum"` into distinct `"Serum"` and `"Treatment"` categories so all 6 requested categories (`Cleanser`, `Treatment`, `Serum`, `Eye Care`, `Moisturizer`, `Sunscreen`) are represented.
**Acceptance criteria:**
- [ ] Every item in `data/products.json` has a verified, non-placeholder `image_url` that returns HTTP 200.
- [ ] Categories cleanly map to `Cleanser`, `Treatment`, `Serum`, `Eye Care`, `Moisturizer`, and `Sunscreen`.
- [ ] No existing `id`, `brand`, `product_name`, `price_inr`, or `product_url` is fabricated or altered.
**Verification:**
- [ ] Python script checks all 15 `image_url`s return HTTP 200 and valid JSON schema.
**Dependencies:** None
**Files likely touched:**
- `data/products.json`

---

## Task 2: Add Ingredient Filtering, Essentiality & AM/PM Placement to Recommender & API
**Description:** Extend `SkincareRecommender.recommend()` in `src/recommender.py` and `RecommendRequest` in `app_local.py` to support optional `ingredient` filtering and attach `is_essential` (`True` for Cleanser, Moisturizer, Sunscreen; `False` for Treatment, Serum, Eye Care) and `routine_time` (`"AM"`, `"PM"`, or `"AM & PM"`) to every recommended product while keeping all existing API fields intact.
**Acceptance criteria:**
- [ ] `POST /api/recommend` accepts `ingredient` alongside `skin_type`, `budget_tier`, and `safety_mode`.
- [ ] Every returned product includes `is_essential` (bool) and `routine_time` (`AM` / `PM` / `AM & PM`).
- [ ] `am_routine` and `pm_routine` work seamlessly with both `Treatment` and `Serum` categories.
**Verification:**
- [ ] `TestClient` / `requests` test verifies `/api/analyze`, `/api/recommend` with `ingredient="Niacinamide"`, and `/api/recommend` with `budget_tier="budget"`.
**Dependencies:** Task 1
**Files likely touched:**
- `src/recommender.py`
- `app_local.py`

---

## Task 3: Redesign Recommendations Theme to Luxury Editorial Palette & Beginner Routine Guide
**Description:** Update the recommendations & post-scan editorial surfaces in `static/index.html` to use warm ivory (`#FAF7F2`), soft cream (`#F3EDE4`), and subtle beige (`#E6DDD0`) backgrounds, refined serif headings (`Cormorant Garamond`) paired with clean sans-serif body text (`Plus Jakarta Sans`), generous whitespace, and a beginner-friendly **Essential (3-Step Core)** vs. **Optional (Targeted Boosters)** routine guide.
**Acceptance criteria:**
- [ ] Warm ivory/cream/beige editorial palette with minimal borders, subtle shadows, and restrained transitions.
- [ ] Serif headings + clean sans-serif body typography loaded cleanly.
- [ ] Beginners immediately see which steps are **Essential** (Cleanse, Moisturize, Protect) vs. **Optional** (Treat, Serum, Eye Care).
**Verification:**
- [ ] Manual browser check at `http://localhost:8000` confirms editorial typography, contrast, and responsive spacing.
**Dependencies:** Task 2
**Files likely touched:**
- `static/index.html`

---

## Task 4: Build Editorial Product Cards & Category/Ingredient/Budget Filters
**Description:** Replace the compact product cards in `static/index.html` with spacious editorial product cards displaying the actual product photo, brand & product name, category badge, `Essential` / `Optional` pill, key active ingredients, *Why it was recommended*, INR price, usage instructions, AM/PM routine placement, product link, and scannable QR code—organized by `Cleanser`, `Treatment`, `Serum`, `Eye Care`, `Moisturizer`, and `Sunscreen` with live ingredient and budget filters.
**Acceptance criteria:**
- [ ] All 10 required fields render on every product card using real `data/products.json` data.
- [ ] Products can be filtered live by category, active ingredient, and budget tier via `/api/recommend`.
- [ ] No generic ecommerce clutter or excessive animations.
**Verification:**
- [ ] Automated check confirms `GET /` serves all new filter controls and card fields; manual browser check verifies QR codes, product images, and live filtering after a scan.
**Dependencies:** Task 3
**Files likely touched:**
- `static/index.html`

---

## Task 5: End-to-End Verification & Live Server Restart
**Description:** Restart `app_local.py`, run full automated verification against `/api/health`, `/api/products`, `/api/analyze`, and `/api/recommend`, and confirm all product images, filters, and editorial cards render cleanly.
**Acceptance criteria:**
- [ ] Server starts cleanly with HTTP 200 on `/`, `/api/health`, `/api/analyze`, and `/api/recommend`.
- [ ] All 15 product image URLs load cleanly.
**Verification:**
- [ ] Automated verification script passes with exit code 0.
**Dependencies:** Task 4
**Files likely touched:**
- None (verification only)
