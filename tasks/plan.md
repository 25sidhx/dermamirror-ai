# Plan: Luxury Editorial Skincare Recommendations Experience

## Overview & Existing Codebase Findings
Inspecting `data/products.json`, `src/recommender.py`, `app_local.py`, and `static/index.html` revealed four gaps between the current prototype and the requested editorial experience:
1. **Missing Product Photography (`data/products.json`)**: The 15 real products in `data/products.json` currently lack `image_url` fields (unlike the original `recommendation.xlsx`). We must enrich `data/products.json` with verified product image URLs (scraped/verified from the existing `product_url`s or `recommendation.xlsx`) with zero invented/placeholder URLs.
2. **Category & Essentiality Metadata (`src/recommender.py`)**: `data/products.json` groups `Treatment / Serum` together, and `recommender.py` does not yet tag `routine_time` (`AM`, `PM`, `AM & PM`) or `is_essential` (`Essential` = Cleanser, Moisturizer, Sunscreen; `Optional / Targeted` = Treatment, Serum, Eye Care).
3. **Ingredient Filtering (`src/recommender.py`, `app_local.py`)**: `RecommendRequest` and `/api/recommend` support `skin_type`, `budget_tier`, and `safety_mode`, but do not yet support filtering by active `ingredient` (e.g., `Niacinamide`, `Salicylic Acid`, `Retinol`, `Vitamin C`, `Ceramides`, `Caffeine`, `Azelaic Acid`, `Glycolic Acid`).
4. **Editorial Design System (`static/index.html`)**: The results & recommendations section currently uses a dark tech theme (`#05080e` / `#38bdf8`) instead of the requested **warm ivory / soft cream / subtle beige** luxury skincare editorial palette with refined serif headings (`Cormorant Garamond` / `Playfair Display`) and clean sans-serif body text.

---

## Dependency Graph

```
data/products.json (verified image_url + category split: Treatment vs Serum)
        │
        ├── src/recommender.py (ingredient filter, is_essential, routine_time)
        │       │
        │       └── app_local.py (RecommendRequest + /api/recommend + /api/products)
        │               │
        │               └── static/index.html (Editorial ivory/cream CSS + Product Cards + Filters)
        │
        └── Preserves existing /api/analyze & /api/analyze-multiview contracts
```

---

## Vertical Slices (Implementation Order)

1. **Task 1 — Enrich `data/products.json` with Verified Product Images & Split Categories**: Add real `image_url`s for all 15 products and distinguish `Treatment` vs. `Serum` while preserving all existing IDs, brands, prices, and URLs.
2. **Task 2 — Upgrade `src/recommender.py` & `app_local.py` with Ingredient Filter, Essentiality & AM/PM Metadata**: Add `ingredient` filtering, `is_essential` (`Essential` vs. `Optional`), and `routine_time` (`AM`, `PM`, `AM & PM`) without breaking existing API contracts.
3. **Task 3 — Luxury Editorial Styling & Beginner-Friendly Routine Header (`static/index.html`)**: Introduce the warm ivory (`#FAF7F2`), soft cream (`#F3EDE4`), and subtle beige (`#E6DDD0`) editorial palette with refined serif headings, generous whitespace, and a beginner-friendly **Essential vs. Optional** routine guide.
4. **Task 4 — Editorial Product Cards & Category/Ingredient/Budget Filters (`static/index.html`)**: Render each product card with actual product photography, brand, name, category, key actives, "Why it was recommended", INR price, usage instructions, AM/PM placement, product link, and scannable QR code—grouped by `Cleanser`, `Treatment`, `Serum`, `Eye Care`, `Moisturizer`, and `Sunscreen`.
5. **Task 5 — End-to-End Verification**: Verify all 15 product images load (`HTTP 200`), `/api/analyze` and `/api/recommend` (with `ingredient` & `budget_tier` filters) pass, and manually inspect the editorial UI at `http://localhost:8000`.
