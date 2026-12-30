//! In-memory cached PNG QR code generator returning base64 data URIs.

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use image::{GrayImage, ImageFormat, Luma};
use qrcode::{Color, QrCode};
use std::collections::HashMap;
use std::io::Cursor;

use crate::recommender::{Product, RecommendedProduct};

const QR_BOX_SIZE: u32 = 4;
const QR_BORDER: u32 = 1;

/// Generate a PNG base64 `data:image/png;base64,...` QR code for a URL.
/// Matches Python `qrcode.QRCode(box_size=4, border=1)`.
pub fn make_qr_data_uri(url: &str) -> Result<String, String> {
    let code = QrCode::new(url.as_bytes()).map_err(|e| format!("QR encode error: {e}"))?;
    let width = code.width() as u32;
    let colors = code.to_colors();
    let img_size = (width + 2 * QR_BORDER) * QR_BOX_SIZE;

    let mut img = GrayImage::from_pixel(img_size, img_size, Luma([255u8]));
    for y in 0..width {
        for x in 0..width {
            let idx = (y * width + x) as usize;
            if matches!(colors[idx], Color::Dark) {
                let px = (x + QR_BORDER) * QR_BOX_SIZE;
                let py = (y + QR_BORDER) * QR_BOX_SIZE;
                for dy in 0..QR_BOX_SIZE {
                    for dx in 0..QR_BOX_SIZE {
                        img.put_pixel(px + dx, py + dy, Luma([0u8]));
                    }
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .map_err(|e| format!("QR PNG encode error: {e}"))?;

    let b64 = BASE64_STANDARD.encode(&png_bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

/// In-memory QR cache keyed by product ID.
#[derive(Debug, Clone, Default)]
pub struct QrCache {
    cache: HashMap<String, String>,
}

impl QrCache {
    /// Pre-generate QR data URIs for every product in the catalog.
    pub fn from_products(products: &[Product]) -> Self {
        let mut cache = HashMap::with_capacity(products.len());
        for p in products {
            if let Ok(uri) = make_qr_data_uri(&p.product_url) {
                cache.insert(p.id.clone(), uri);
            }
        }
        Self { cache }
    }

    /// Look up a cached QR data URI by product ID, falling back to generating on demand.
    pub fn get_or_generate(&self, product_id: &str, url: &str) -> String {
        if let Some(uri) = self.cache.get(product_id) {
            return uri.clone();
        }
        make_qr_data_uri(url).unwrap_or_default()
    }

    /// Number of pre-cached QR entries.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    /// Populate `qr_data_uri` on each recommended product in place.
    pub fn attach_qr(&self, recommendations: &mut [RecommendedProduct]) {
        for rec in recommendations {
            let uri = self.get_or_generate(&rec.product.id, &rec.product.product_url);
            if !uri.is_empty() {
                rec.qr_data_uri = Some(uri);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recommender::{ConditionScore, SkincareRecommender};
    use std::path::Path;

    #[test]
    fn generates_valid_png_data_uri() {
        let uri = make_qr_data_uri("https://example.com/product")
            .expect("QR generation should succeed");
        let b64 = uri
            .strip_prefix("data:image/png;base64,")
            .expect("QR URI must have PNG data URI prefix");
        let decoded = BASE64_STANDARD
            .decode(b64)
            .expect("QR payload must be valid base64");
        // PNG magic bytes
        assert!(decoded.len() > 8);
        assert_eq!(&decoded[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn caches_and_attaches_qr_for_catalog_products() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/products.json");
        let rec = SkincareRecommender::from_path(path).expect("catalog should load");
        let cache = QrCache::from_products(&rec.products);

        assert_eq!(cache.len(), rec.products.len());

        let conditions = vec![ConditionScore {
            condition: "OILY SKIN".to_string(),
            confidence: 0.9,
        }];
        let mut bundle = rec.recommend(&conditions, "oily", "all", "standard", "all", 4);
        cache.attach_qr(&mut bundle.recommendations);

        for item in &bundle.recommendations {
            let uri = item
                .qr_data_uri
                .as_deref()
                .expect("qr_data_uri should be attached");
            assert!(uri.starts_with("data:image/png;base64,"));
            assert_eq!(uri, cache.get_or_generate(&item.product.id, &item.product.product_url));
        }

        // Fallback works for unknown product IDs
        let fallback = cache.get_or_generate("unknown-id", "https://example.com/new");
        assert!(fallback.starts_with("data:image/png;base64,"));
    }
}
