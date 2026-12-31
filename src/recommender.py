"""Smart skincare product & AM/PM routine recommendation engine with safety guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


class SkincareRecommender:
    """Ranks products, enforces active-ingredient safety, and builds AM/PM routines."""

    PREGNANCY_RESTRICTED_KEYWORDS = ("retinol", "salicylic", "glycolic")
    ESSENTIAL_CATEGORIES = {"Cleanser", "Moisturizer", "Sunscreen"}

    def __init__(self, catalog_path: Path = Path("data/products.json")) -> None:
        self.products: List[dict] = json.loads(catalog_path.read_text(encoding="utf-8"))

    @classmethod
    def _has_restricted_active(cls, product: dict) -> bool:
        ings = " ".join(product.get("key_ingredients", [])).lower()
        return any(kw in ings for kw in cls.PREGNANCY_RESTRICTED_KEYWORDS)

    @staticmethod
    def _is_pm_only(product: dict) -> bool:
        ings = " ".join(product.get("key_ingredients", [])).lower()
        return any(kw in ings for kw in ("retinol", "glycolic", "salicylic", "azelaic"))

    @classmethod
    def _routine_time(cls, product: dict) -> str:
        cat = product.get("category", "")
        if cat == "Sunscreen":
            return "AM"
        if cls._is_pm_only(product) or "evening" in product.get("usage_tip", "").lower() or "pm only" in product.get("usage_tip", "").lower():
            return "PM"
        if "every morning" in product.get("usage_tip", "").lower():
            return "AM"
        return "AM & PM"

    def recommend(
        self,
        detected_conditions: List[dict],
        skin_type: str = "all",
        budget_tier: str = "all",
        safety_mode: str = "standard",
        ingredient: str = "all",
        max_products: int = 8,
    ) -> dict:
        condition_weights: Dict[str, float] = {
            item["condition"]: float(item["confidence"])
            for item in detected_conditions
            if str(item.get("condition", "")).upper() != "HEALTHY SKIN"
        }

        scored: List[dict] = []
        skipped_for_safety: List[str] = []
        ing_filter = ingredient.strip().lower()

        for p in self.products:
            if budget_tier != "all" and p["budget_tier"] != budget_tier:
                continue

            if skin_type != "all":
                suitable = [s.lower() for s in p["suitable_skin_types"]]
                if "all" not in suitable and skin_type.lower() not in suitable:
                    continue

            if ing_filter != "all" and ing_filter:
                ings_text = " ".join(p.get("key_ingredients", [])).lower()
                if ing_filter not in ings_text:
                    continue

            matched = [c for c in p["target_conditions"] if c in condition_weights]
            if not matched:
                continue

            if safety_mode == "gentle_pregnancy_safe" and self._has_restricted_active(p):
                skipped_for_safety.append(f"{p['brand']} {p['product_name']}")
                continue

            score = sum(condition_weights[c] for c in matched)
            score += 0.05 * (len(matched) - 1)

            item = dict(p)
            item["match_score"] = round(score, 4)
            item["matched_conditions"] = matched
            item["is_essential"] = p["category"] in self.ESSENTIAL_CATEGORIES
            item["routine_time"] = self._routine_time(p)
            item["why_recommended"] = (
                f"Targets {', '.join(m.title() for m in matched)} using "
                f"{', '.join(p['key_ingredients'][:2])}."
            )
            item.setdefault("benefits", [f"Helps improve {m.lower()}" for m in matched])
            scored.append(item)

        scored.sort(key=lambda x: x["match_score"], reverse=True)
        top_products = scored[:max_products]

        # Legacy flat routine (backward-compatible)
        routine: Dict[str, Optional[dict]] = {
            "Cleanser": None,
            "Treatment / Serum": None,
            "Eye Care": None,
            "Moisturizer": None,
            "Sunscreen": None,
        }
        for p in scored:
            cat = p["category"]
            mapped = "Treatment / Serum" if cat in ("Treatment", "Serum", "Treatment / Serum") else cat
            if mapped in routine and routine[mapped] is None:
                routine[mapped] = p

        am_routine: Dict[str, Optional[dict]] = {
            "Cleanser": None,
            "AM Serum": None,
            "Eye Care": None,
            "Moisturizer": None,
            "Sunscreen": None,
        }
        pm_routine: Dict[str, Optional[dict]] = {
            "Cleanser": None,
            "PM Treatment": None,
            "Eye Care": None,
            "Moisturizer": None,
        }

        for p in scored:
            cat = p["category"]
            if cat == "Cleanser":
                if am_routine["Cleanser"] is None and not self._has_restricted_active(p):
                    am_routine["Cleanser"] = p
                if pm_routine["Cleanser"] is None:
                    pm_routine["Cleanser"] = p
            elif cat in ("Treatment", "Serum", "Treatment / Serum"):
                if am_routine["AM Serum"] is None and not self._is_pm_only(p):
                    am_routine["AM Serum"] = p
                if pm_routine["PM Treatment"] is None:
                    pm_routine["PM Treatment"] = p
            elif cat == "Eye Care":
                if am_routine["Eye Care"] is None:
                    am_routine["Eye Care"] = p
                if pm_routine["Eye Care"] is None:
                    pm_routine["Eye Care"] = p
            elif cat == "Moisturizer":
                if am_routine["Moisturizer"] is None:
                    am_routine["Moisturizer"] = p
                if pm_routine["Moisturizer"] is None:
                    pm_routine["Moisturizer"] = p
            elif cat == "Sunscreen":
                if am_routine["Sunscreen"] is None:
                    am_routine["Sunscreen"] = p

        conflict_notes: List[str] = []
        top_ings = " ".join(
            " ".join(p.get("key_ingredients", [])) for p in top_products
        ).lower()
        if "retinol" in top_ings and ("salicylic" in top_ings or "glycolic" in top_ings):
            conflict_notes.append(
                "Do not layer Retinol and AHA/BHA acids on the same night — alternate evenings to protect your skin barrier."
            )
        if "retinol" in top_ings or "glycolic" in top_ings:
            conflict_notes.append(
                "Use photosensitizing actives (Retinol / Glycolic Acid) only at night and wear SPF 50+ every morning."
            )
        if safety_mode == "gentle_pregnancy_safe" and skipped_for_safety:
            conflict_notes.append(
                f"Gentle / Pregnancy-Safe Mode active: excluded {len(skipped_for_safety)} product(s) containing Retinol or strong AHA/BHA."
            )

        seen_ings: List[str] = []
        for p in top_products:
            for ing in p.get("key_ingredients", []):
                clean_ing = ing.split(" (")[0]
                if clean_ing not in seen_ings:
                    seen_ings.append(clean_ing)
                if len(seen_ings) >= 5:
                    break
            if len(seen_ings) >= 5:
                break

        return {
            "recommendations": top_products,
            "routine": {k: v for k, v in routine.items() if v is not None},
            "am_routine": {k: v for k, v in am_routine.items() if v is not None},
            "pm_routine": {k: v for k, v in pm_routine.items() if v is not None},
            "conflict_notes": conflict_notes,
            "key_actives": seen_ings,
        }
