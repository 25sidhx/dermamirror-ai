//! Smart skincare product & AM/PM routine recommendation engine with safety guard.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

const PREGNANCY_RESTRICTED_KEYWORDS: &[&str] = &["retinol", "salicylic", "glycolic"];
const PM_ONLY_KEYWORDS: &[&str] = &["retinol", "glycolic", "salicylic", "azelaic"];
const ESSENTIAL_CATEGORIES: &[&str] = &["Cleanser", "Moisturizer", "Sunscreen"];

/// Input condition with confidence weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionScore {
    pub condition: String,
    pub confidence: f64,
}

/// Strongly typed product catalog entry loaded from `data/products.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Product {
    pub id: String,
    pub brand: String,
    pub product_name: String,
    pub category: String,
    pub target_conditions: Vec<String>,
    pub suitable_skin_types: Vec<String>,
    pub key_ingredients: Vec<String>,
    #[serde(default)]
    pub benefits: Vec<String>,
    pub price_inr: u32,
    pub budget_tier: String,
    pub usage_tip: String,
    pub avoid_if: String,
    pub product_url: String,
    pub image_url: String,
}

/// Product enriched with scoring, routine placement, explanation, and optional QR code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendedProduct {
    #[serde(flatten)]
    pub product: Product,
    pub match_score: f64,
    pub matched_conditions: Vec<String>,
    pub is_essential: bool,
    pub routine_time: String,
    pub why_recommended: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qr_data_uri: Option<String>,
}

/// Full recommendation payload matching the Python backend JSON contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecommendationBundle {
    pub recommendations: Vec<RecommendedProduct>,
    pub routine: BTreeMap<String, RecommendedProduct>,
    pub am_routine: BTreeMap<String, RecommendedProduct>,
    pub pm_routine: BTreeMap<String, RecommendedProduct>,
    pub conflict_notes: Vec<String>,
    pub key_actives: Vec<String>,
}

/// Ranks products, enforces active-ingredient safety, and builds AM/PM routines.
#[derive(Debug, Clone)]
pub struct SkincareRecommender {
    pub products: Vec<Product>,
}

impl SkincareRecommender {
    /// Load product catalog from a JSON file path (e.g. `../data/products.json`).
    pub fn from_path(catalog_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = catalog_path.as_ref();
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read catalog '{}': {e}", path.display()))?;
        let products: Vec<Product> = serde_json::from_str(&raw)
            .map_err(|e| format!("Failed to parse catalog '{}': {e}", path.display()))?;
        Ok(Self { products })
    }

    /// Filter catalog products by optional condition and budget tier (for `GET /api/products`).
    pub fn list_products(&self, condition: Option<&str>, budget: &str) -> Vec<Product> {
        let cond_up = condition
            .map(|c| c.trim().to_uppercase())
            .filter(|c| !c.is_empty());
        self.products
            .iter()
            .filter(|p| {
                if let Some(ref c) = cond_up {
                    if !p.target_conditions.iter().any(|tc| tc == c) {
                        return false;
                    }
                }
                if budget != "all" && p.budget_tier != budget {
                    return false;
                }
                true
            })
            .cloned()
            .collect()
    }

    pub fn has_restricted_active(product: &Product) -> bool {
        let ings = product.key_ingredients.join(" ").to_lowercase();
        PREGNANCY_RESTRICTED_KEYWORDS
            .iter()
            .any(|kw| ings.contains(kw))
    }

    pub fn is_pm_only(product: &Product) -> bool {
        let ings = product.key_ingredients.join(" ").to_lowercase();
        PM_ONLY_KEYWORDS.iter().any(|kw| ings.contains(kw))
    }

    pub fn routine_time(product: &Product) -> &'static str {
        if product.category == "Sunscreen" {
            return "AM";
        }
        let tip = product.usage_tip.to_lowercase();
        if Self::is_pm_only(product) || tip.contains("evening") || tip.contains("pm only") {
            return "PM";
        }
        if tip.contains("every morning") {
            return "AM";
        }
        "AM & PM"
    }

    fn is_essential(category: &str) -> bool {
        ESSENTIAL_CATEGORIES.contains(&category)
    }

    /// Match Python's `str.title()` behavior (uppercase first alpha char of each word).
    fn title_case(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut new_word = true;
        for ch in input.chars() {
            if ch.is_alphabetic() {
                if new_word {
                    for uc in ch.to_uppercase() {
                        out.push(uc);
                    }
                    new_word = false;
                } else {
                    for lc in ch.to_lowercase() {
                        out.push(lc);
                    }
                }
            } else {
                out.push(ch);
                new_word = true;
            }
        }
        out
    }

    fn round4(value: f64) -> f64 {
        (value * 10_000.0).round() / 10_000.0
    }

    /// Build ranked recommendations, AM/PM routines, conflict notes, and key actives.
    pub fn recommend(
        &self,
        detected_conditions: &[ConditionScore],
        skin_type: &str,
        budget_tier: &str,
        safety_mode: &str,
        ingredient: &str,
        max_products: usize,
    ) -> RecommendationBundle {
        let mut condition_weights: HashMap<&str, f64> = HashMap::new();
        for item in detected_conditions {
            condition_weights.insert(item.condition.as_str(), item.confidence);
        }

        let mut scored: Vec<RecommendedProduct> = Vec::new();
        let mut skipped_for_safety: Vec<String> = Vec::new();
        let ing_filter = ingredient.trim().to_lowercase();
        let skin_type_lower = skin_type.to_lowercase();

        for p in &self.products {
            if budget_tier != "all" && p.budget_tier != budget_tier {
                continue;
            }

            if skin_type != "all" {
                let suitable = p
                    .suitable_skin_types
                    .iter()
                    .any(|s| {
                        let sl = s.to_lowercase();
                        sl == "all" || sl == skin_type_lower
                    });
                if !suitable {
                    continue;
                }
            }

            if ing_filter != "all" && !ing_filter.is_empty() {
                let ings_text = p.key_ingredients.join(" ").to_lowercase();
                if !ings_text.contains(&ing_filter) {
                    continue;
                }
            }

            let matched: Vec<String> = p
                .target_conditions
                .iter()
                .filter(|c| condition_weights.contains_key(c.as_str()))
                .cloned()
                .collect();
            if matched.is_empty() {
                continue;
            }

            if safety_mode == "gentle_pregnancy_safe" && Self::has_restricted_active(p) {
                skipped_for_safety.push(format!("{} {}", p.brand, p.product_name));
                continue;
            }

            let mut score: f64 = matched
                .iter()
                .map(|c| condition_weights[c.as_str()])
                .sum();
            score += 0.05 * (matched.len() as f64 - 1.0);

            let mut product = p.clone();
            if product.benefits.is_empty() {
                product.benefits = matched
                    .iter()
                    .map(|m| format!("Helps improve {}", m.to_lowercase()))
                    .collect();
            }

            let matched_titles = matched
                .iter()
                .map(|m| Self::title_case(m))
                .collect::<Vec<_>>()
                .join(", ");
            let top_two_ings = p
                .key_ingredients
                .iter()
                .take(2)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ");

            scored.push(RecommendedProduct {
                is_essential: Self::is_essential(&p.category),
                routine_time: Self::routine_time(p).to_string(),
                why_recommended: format!(
                    "Targets {matched_titles} using {top_two_ings}."
                ),
                match_score: Self::round4(score),
                matched_conditions: matched,
                product,
                qr_data_uri: None,
            });
        }

        scored.sort_by(|a, b| b.match_score.total_cmp(&a.match_score));
        let top_products: Vec<RecommendedProduct> =
            scored.iter().take(max_products).cloned().collect();

        // Legacy flat routine (backward-compatible)
        let mut routine: BTreeMap<String, RecommendedProduct> = BTreeMap::new();
        for p in &scored {
            let cat = p.product.category.as_str();
            let mapped = match cat {
                "Treatment" | "Serum" | "Treatment / Serum" => "Treatment / Serum",
                "Cleanser" | "Eye Care" | "Moisturizer" | "Sunscreen" => cat,
                _ => continue,
            };
            routine.entry(mapped.to_string()).or_insert_with(|| p.clone());
        }

        let mut am_routine: BTreeMap<String, RecommendedProduct> = BTreeMap::new();
        let mut pm_routine: BTreeMap<String, RecommendedProduct> = BTreeMap::new();

        for p in &scored {
            match p.product.category.as_str() {
                "Cleanser" => {
                    if !Self::has_restricted_active(&p.product) {
                        am_routine
                            .entry("Cleanser".to_string())
                            .or_insert_with(|| p.clone());
                    }
                    pm_routine
                        .entry("Cleanser".to_string())
                        .or_insert_with(|| p.clone());
                }
                "Treatment" | "Serum" | "Treatment / Serum" => {
                    if !Self::is_pm_only(&p.product) {
                        am_routine
                            .entry("AM Serum".to_string())
                            .or_insert_with(|| p.clone());
                    }
                    pm_routine
                        .entry("PM Treatment".to_string())
                        .or_insert_with(|| p.clone());
                }
                "Eye Care" => {
                    am_routine
                        .entry("Eye Care".to_string())
                        .or_insert_with(|| p.clone());
                    pm_routine
                        .entry("Eye Care".to_string())
                        .or_insert_with(|| p.clone());
                }
                "Moisturizer" => {
                    am_routine
                        .entry("Moisturizer".to_string())
                        .or_insert_with(|| p.clone());
                    pm_routine
                        .entry("Moisturizer".to_string())
                        .or_insert_with(|| p.clone());
                }
                "Sunscreen" => {
                    am_routine
                        .entry("Sunscreen".to_string())
                        .or_insert_with(|| p.clone());
                }
                _ => {}
            }
        }

        let mut conflict_notes: Vec<String> = Vec::new();
        let top_ings = top_products
            .iter()
            .map(|p| p.product.key_ingredients.join(" "))
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();

        if top_ings.contains("retinol")
            && (top_ings.contains("salicylic") || top_ings.contains("glycolic"))
        {
            conflict_notes.push(
                "Do not layer Retinol and AHA/BHA acids on the same night — alternate evenings to protect your skin barrier.".to_string(),
            );
        }
        if top_ings.contains("retinol") || top_ings.contains("glycolic") {
            conflict_notes.push(
                "Use photosensitizing actives (Retinol / Glycolic Acid) only at night and wear SPF 50+ every morning.".to_string(),
            );
        }
        if safety_mode == "gentle_pregnancy_safe" && !skipped_for_safety.is_empty() {
            conflict_notes.push(format!(
                "Gentle / Pregnancy-Safe Mode active: excluded {} product(s) containing Retinol or strong AHA/BHA.",
                skipped_for_safety.len()
            ));
        }

        let mut seen_ings: Vec<String> = Vec::new();
        'outer: for p in &top_products {
            for ing in &p.product.key_ingredients {
                let clean_ing = ing.split(" (").next().unwrap_or(ing).to_string();
                if !seen_ings.contains(&clean_ing) {
                    seen_ings.push(clean_ing);
                }
                if seen_ings.len() >= 5 {
                    break 'outer;
                }
            }
        }

        RecommendationBundle {
            recommendations: top_products,
            routine,
            am_routine,
            pm_routine,
            conflict_notes,
            key_actives: seen_ings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_recommender() -> SkincareRecommender {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/products.json");
        SkincareRecommender::from_path(path).expect("products.json should load cleanly")
    }

    fn cond(name: &str, confidence: f64) -> ConditionScore {
        ConditionScore {
            condition: name.to_string(),
            confidence,
        }
    }

    #[test]
    fn loads_catalog_and_filters_by_condition_and_budget() {
        let rec = load_recommender();
        assert_eq!(rec.products.len(), 15);

        let budget_oily = rec.list_products(Some("oily skin"), "budget");
        assert!(!budget_oily.is_empty());
        for p in &budget_oily {
            assert_eq!(p.budget_tier, "budget");
            assert!(p.target_conditions.iter().any(|c| c == "OILY SKIN"));
        }
    }

    #[test]
    fn filters_by_skin_type_budget_and_ingredient() {
        let rec = load_recommender();
        let conditions = vec![
            cond("OILY SKIN", 0.9),
            cond("LARGE PORES ON FACE", 0.8),
            cond("DARK SPOTS ON FACE", 0.7),
        ];

        let bundle = rec.recommend(&conditions, "oily", "budget", "standard", "niacinamide", 8);
        assert!(!bundle.recommendations.is_empty());
        for item in &bundle.recommendations {
            assert_eq!(item.product.budget_tier, "budget");
            assert!(item
                .product
                .suitable_skin_types
                .iter()
                .any(|s| s.eq_ignore_ascii_case("oily") || s.eq_ignore_ascii_case("all")));
            assert!(item
                .product
                .key_ingredients
                .join(" ")
                .to_lowercase()
                .contains("niacinamide"));
        }
        assert!(bundle.key_actives.len() <= 5);
    }

    #[test]
    fn gentle_pregnancy_safe_excludes_restricted_actives_and_adds_note() {
        let rec = load_recommender();
        let conditions = vec![
            cond("FOREHEAD WRINKLES", 0.9),
            cond("ROUGH TEXTURE ON FACE", 0.85),
            cond("BLACKHEADS", 0.8),
        ];

        let standard = rec.recommend(&conditions, "all", "all", "standard", "all", 8);
        assert!(standard
            .recommendations
            .iter()
            .any(|p| SkincareRecommender::has_restricted_active(&p.product)));

        let safe = rec.recommend(
            &conditions,
            "all",
            "all",
            "gentle_pregnancy_safe",
            "all",
            8,
        );
        assert!(!safe
            .recommendations
            .iter()
            .any(|p| SkincareRecommender::has_restricted_active(&p.product)));
        assert!(safe
            .conflict_notes
            .iter()
            .any(|n| n.contains("Gentle / Pregnancy-Safe Mode active")));
    }

    #[test]
    fn splits_am_and_pm_routines_and_marks_essentials() {
        let rec = load_recommender();
        let conditions = vec![
            cond("OILY SKIN", 0.9),
            cond("DARK SPOTS ON FACE", 0.85),
            cond("FACE REDNESS", 0.75),
        ];

        let bundle = rec.recommend(&conditions, "combination", "all", "standard", "all", 8);

        // Sunscreen must only be in AM routine
        assert!(bundle.am_routine.contains_key("Sunscreen"));
        assert!(!bundle.pm_routine.contains_key("Sunscreen"));

        // AM cleanser must not contain restricted actives
        if let Some(am_cleanser) = bundle.am_routine.get("Cleanser") {
            assert!(!SkincareRecommender::has_restricted_active(&am_cleanser.product));
        }

        // AM serum must not be PM-only
        if let Some(am_serum) = bundle.am_routine.get("AM Serum") {
            assert!(!SkincareRecommender::is_pm_only(&am_serum.product));
        }

        // Essential flag parity
        for item in &bundle.recommendations {
            let expected = matches!(
                item.product.category.as_str(),
                "Cleanser" | "Moisturizer" | "Sunscreen"
            );
            assert_eq!(item.is_essential, expected);
        }

        // Verify ranking descending by match_score
        for pair in bundle.recommendations.windows(2) {
            assert!(pair[0].match_score >= pair[1].match_score);
        }
    }

    #[test]
    fn conflict_notes_detect_retinol_plus_acid_layering() {
        let rec = load_recommender();
        let conditions = vec![
            cond("ROUGH TEXTURE ON FACE", 0.95),
            cond("DARK SPOTS ON FACE", 0.9),
            cond("FOREHEAD WRINKLES", 0.85),
        ];

        let bundle = rec.recommend(&conditions, "all", "all", "standard", "all", 8);
        assert!(bundle
            .conflict_notes
            .iter()
            .any(|n| n.contains("Do not layer Retinol and AHA/BHA acids")));
        assert!(bundle
            .conflict_notes
            .iter()
            .any(|n| n.contains("photosensitizing actives")));
    }

    #[test]
    fn json_key_parity_matches_python_contract() {
        let rec = load_recommender();
        let conditions = vec![cond("DARK CIRCLES ON FACE", 0.9)];
        let bundle = rec.recommend(&conditions, "all", "all", "standard", "all", 4);
        let json = serde_json::to_value(&bundle).expect("bundle should serialize");
        let obj = json.as_object().expect("bundle JSON must be an object");

        for key in [
            "recommendations",
            "routine",
            "am_routine",
            "pm_routine",
            "conflict_notes",
            "key_actives",
        ] {
            assert!(obj.contains_key(key), "missing top-level key: {key}");
        }

        let first = json["recommendations"][0]
            .as_object()
            .expect("recommendation item must be an object");
        for key in [
            "id",
            "brand",
            "product_name",
            "category",
            "target_conditions",
            "suitable_skin_types",
            "key_ingredients",
            "benefits",
            "price_inr",
            "budget_tier",
            "usage_tip",
            "avoid_if",
            "product_url",
            "image_url",
            "match_score",
            "matched_conditions",
            "is_essential",
            "routine_time",
            "why_recommended",
        ] {
            assert!(first.contains_key(key), "missing product key: {key}");
        }
        assert!(
            !first.contains_key("qr_data_uri"),
            "qr_data_uri should be omitted when None"
        );
    }

    #[test]
    fn title_case_handles_hyphens_like_python() {
        assert_eq!(
            SkincareRecommender::title_case("UNDER-EYE WRINKLES"),
            "Under-Eye Wrinkles"
        );
        assert_eq!(
            SkincareRecommender::title_case("DARK SPOTS ON FACE"),
            "Dark Spots On Face"
        );
    }
}
