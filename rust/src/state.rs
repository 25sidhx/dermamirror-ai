use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::model_engine::SkinModelEngine;
use crate::qr::QrCache;
use crate::recommender::SkincareRecommender;
use crate::skin_parser::SkinParserEngine;

#[derive(Clone)]
pub struct AppState {
    pub base_dir: PathBuf,
    pub static_dir: PathBuf,
    pub models_dir: PathBuf,
    pub recommender: Arc<SkincareRecommender>,
    pub qr_cache: Arc<QrCache>,
    pub model_engine: Arc<Mutex<Option<Arc<SkinModelEngine>>>>,
    pub skin_parser: Arc<Mutex<Option<Arc<SkinParserEngine>>>>,
}

impl AppState {
    pub fn new(base_dir: PathBuf) -> Result<Self, String> {
        let static_dir = base_dir.join("static");
        let models_dir = base_dir.join("models");
        let products_path = base_dir.join("data").join("products.json");

        let recommender = SkincareRecommender::from_path(&products_path)?;
        let qr_cache = QrCache::from_products(&recommender.products);

        Ok(Self {
            base_dir,
            static_dir,
            models_dir,
            recommender: Arc::new(recommender),
            qr_cache: Arc::new(qr_cache),
            model_engine: Arc::new(Mutex::new(None)),
            skin_parser: Arc::new(Mutex::new(None)),
        })
    }

    pub fn resolve_base_dir() -> PathBuf {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if cwd.join("static").exists() && cwd.join("data").join("products.json").exists() {
            return cwd;
        }
        if let Some(parent) = cwd.parent() {
            if parent.join("static").exists() && parent.join("data").join("products.json").exists()
            {
                return parent.to_path_buf();
            }
        }
        PathBuf::from("..")
    }

    pub fn get_model(&self) -> Result<Arc<SkinModelEngine>, String> {
        let mut guard = self
            .model_engine
            .lock()
            .map_err(|_| "Model engine mutex poisoned".to_string())?;
        if let Some(engine) = guard.as_ref() {
            return Ok(Arc::clone(engine));
        }
        let engine = Arc::new(SkinModelEngine::load(&self.models_dir)?);
        *guard = Some(Arc::clone(&engine));
        Ok(engine)
    }

    pub fn get_skin_parser(&self) -> Option<Arc<SkinParserEngine>> {
        let parser_path = self.models_dir.join("segformer_b0_face_parsing.onnx");
        if !parser_path.exists() {
            return None;
        }
        let mut guard = self.skin_parser.lock().ok()?;
        if let Some(parser) = guard.as_ref() {
            return Some(Arc::clone(parser));
        }
        match SkinParserEngine::load(&parser_path) {
            Ok(p) => {
                let arc = Arc::new(p);
                *guard = Some(Arc::clone(&arc));
                Some(arc)
            }
            Err(err) => {
                tracing::warn!("Failed to load skin parser: {err}");
                None
            }
        }
    }

    pub fn health_snapshot(&self) -> serde_json::Value {
        let int8_exists = self.models_dir.join("skin_classifier.int8.onnx").exists();
        let fp32_exists = self.models_dir.join("skin_classifier.onnx").exists();
        let ml_exists = self.models_dir.join("skin_multilabel.onnx").exists()
            && self.models_dir.join("skin_multilabel_meta.json").exists();
        let onnx_exists = ml_exists || int8_exists || fp32_exists;
        let mesh_exists = self.models_dir.join("face_landmarker.task").exists();
        let parser_exists = self
            .models_dir
            .join("segformer_b0_face_parsing.onnx")
            .exists();

        let (provider, model_mode, precision) = match self.model_engine.lock().ok().and_then(|g| g.clone()) {
            Some(engine) => (
                engine.provider().to_string(),
                engine.model_mode().to_string(),
                engine.precision().to_string(),
            ),
            None => (
                "PENDING".to_string(),
                if ml_exists {
                    "multilabel_calibrated".to_string()
                } else {
                    "legacy_softmax".to_string()
                },
                if ml_exists {
                    "FP32".to_string()
                } else if int8_exists {
                    "INT8".to_string()
                } else if fp32_exists {
                    "FP32".to_string()
                } else {
                    "NONE".to_string()
                },
            ),
        };

        serde_json::json!({
            "status": "ok",
            "onnx_model_ready": onnx_exists,
            "model_mode": model_mode,
            "model_precision": precision,
            "execution_provider": provider,
            "mediapipe_mesh_ready": mesh_exists,
            "skin_parser_ready": parser_exists,
            "product_count": self.recommender.products.len(),
        })
    }

    pub fn index_path(&self) -> PathBuf {
        Path::new(&self.static_dir).join("index.html")
    }
}
