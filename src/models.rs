//! Model cache discovery, SHA-256 verification, and hardware/environment doctor probes.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::providers::model2vec::{
    FP16_MATRIX_FILENAME, JSON_TABLE_FILENAME, PFM2V_FILENAME, SAFETENSORS_FILENAME,
    TOKENIZER_FILENAME,
};
use crate::providers::openai::{API_KEY_ENV, DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL};

pub const LOCAL_FAST_MODEL_ID: &str = "potion-multilingual-128M";
pub const LOCAL_FAST_HF_REPO: &str = "minishlab/potion-multilingual-128M";
pub const LOCAL_FAST_DIM: usize = 256;

pub const LOCAL_ONNX_MODEL_ID: &str = "gte-multilingual-base-int8";
pub const LOCAL_ONNX_HF_REPO: &str = "onnx-community/gte-multilingual-base";
pub const LOCAL_ONNX_DIM: usize = 768;

/// Resolve PaperForge models root (`PAPERFORGE_MODELS_DIR` or `~/.paperforge/models`).
pub fn resolve_models_dir() -> PathBuf {
    if let Ok(env) = std::env::var("PAPERFORGE_MODELS_DIR") {
        let trimmed = env.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home).join(".paperforge").join("models");
    }
    PathBuf::from(".paperforge").join("models")
}

/// Streaming SHA-256 checksum (constant 64 KiB RAM buffer regardless of model size).
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let f = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, f);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileStatus {
    pub name: String,
    pub path: String,
    pub exists: bool,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub verification: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub model_id: String,
    pub provider: String,
    pub kind: String,
    pub dimension: Option<usize>,
    pub cached: bool,
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub files: Vec<ModelFileStatus>,
}

fn inspect_file(path: &Path, compute_hash: bool) -> ModelFileStatus {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let meta = std::fs::metadata(path).ok();
    let exists = meta.as_ref().is_some_and(|m| m.is_file());
    let bytes = meta.map(|m| m.len()).unwrap_or(0);
    if !exists {
        return ModelFileStatus {
            name,
            path: path.to_string_lossy().to_string(),
            exists: false,
            bytes: 0,
            sha256: None,
            verification: "missing".to_string(),
            verified: None,
        };
    }
    if !compute_hash {
        return ModelFileStatus {
            name,
            path: path.to_string_lossy().to_string(),
            exists: true,
            bytes,
            sha256: None,
            verification: "skipped".to_string(),
            verified: None,
        };
    }
    match sha256_file(path) {
        Ok(actual) => {
            let sidecar = path.with_extension(format!(
                "{}.sha256",
                path.extension().and_then(|e| e.to_str()).unwrap_or("")
            ));
            let sidecar_alt = PathBuf::from(format!("{}.sha256", path.display()));
            let expected = std::fs::read_to_string(&sidecar_alt)
                .or_else(|_| std::fs::read_to_string(&sidecar))
                .ok()
                .and_then(|s| s.split_whitespace().next().map(|h| h.to_ascii_lowercase()));
            let (verification, verified) = match expected {
                Some(exp) => {
                    let ok = exp == actual;
                    (
                        if ok { "verified" } else { "mismatch" }.to_string(),
                        Some(ok),
                    )
                }
                None => ("computed".to_string(), None),
            };
            ModelFileStatus {
                name,
                path: path.to_string_lossy().to_string(),
                exists: true,
                bytes,
                sha256: Some(actual),
                verification,
                verified,
            }
        }
        Err(_) => ModelFileStatus {
            name,
            path: path.to_string_lossy().to_string(),
            exists: true,
            bytes,
            sha256: None,
            verification: "error".to_string(),
            verified: Some(false),
        },
    }
}

/// Enumerate builtin, local cached, and configured model profiles.
pub fn list_model_profiles(models_dir: &Path, compute_hash: bool) -> Vec<ModelProfile> {
    let mut profiles = Vec::new();

    // 1. Builtin zero-download deterministic hash provider
    profiles.push(ModelProfile {
        model_id: "pf-hash-256".to_string(),
        provider: "hash".to_string(),
        kind: "builtin".to_string(),
        dimension: Some(256),
        cached: true,
        ready: true,
        source: Some("builtin://fnv1a-subword-hash".to_string()),
        path: None,
        files: Vec::new(),
    });

    // 2. Local Model2Vec (`potion-multilingual-128M`)
    let fast_dir = std::env::var("PAPERFORGE_FAST_EMBED_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| models_dir.join(LOCAL_FAST_MODEL_ID));
    let mut fast_files = Vec::new();
    for fname in [
        PFM2V_FILENAME,
        JSON_TABLE_FILENAME,
        FP16_MATRIX_FILENAME,
        SAFETENSORS_FILENAME,
        TOKENIZER_FILENAME,
    ] {
        let p = fast_dir.join(fname);
        if p.is_file() || fname == FP16_MATRIX_FILENAME || fname == TOKENIZER_FILENAME {
            fast_files.push(inspect_file(&p, compute_hash && p.is_file()));
        }
    }
    let has_matrix = fast_dir.join(PFM2V_FILENAME).is_file()
        || fast_dir.join(JSON_TABLE_FILENAME).is_file()
        || (fast_dir.join(TOKENIZER_FILENAME).is_file()
            && (fast_dir.join(FP16_MATRIX_FILENAME).is_file()
                || fast_dir.join(SAFETENSORS_FILENAME).is_file()));
    profiles.push(ModelProfile {
        model_id: LOCAL_FAST_MODEL_ID.to_string(),
        provider: "model2vec".to_string(),
        kind: "local".to_string(),
        dimension: Some(LOCAL_FAST_DIM),
        cached: has_matrix,
        ready: has_matrix,
        source: Some(LOCAL_FAST_HF_REPO.to_string()),
        path: Some(fast_dir.to_string_lossy().to_string()),
        files: fast_files,
    });

    // 3. Optional GTE ONNX local model (discovered for future `onnx` feature)
    let gte_dir = models_dir.join(LOCAL_ONNX_MODEL_ID);
    let gte_files = vec![
        inspect_file(&gte_dir.join("model_int8.onnx"), compute_hash),
        inspect_file(&gte_dir.join(TOKENIZER_FILENAME), compute_hash),
    ];
    let gte_cached = gte_files.iter().all(|f| f.exists);
    profiles.push(ModelProfile {
        model_id: LOCAL_ONNX_MODEL_ID.to_string(),
        provider: "onnx".to_string(),
        kind: "local".to_string(),
        dimension: Some(LOCAL_ONNX_DIM),
        cached: gte_cached,
        ready: cfg!(feature = "onnx") && gte_cached,
        source: Some(LOCAL_ONNX_HF_REPO.to_string()),
        path: Some(gte_dir.to_string_lossy().to_string()),
        files: gte_files,
    });

    // 4. Configured OpenAI-compatible remote/local endpoint
    let base_url = std::env::var("PAPERFORGE_EMBED_BASE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string());
    let model_name = std::env::var("PAPERFORGE_EMBED_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_OPENAI_MODEL.to_string());
    let has_key = std::env::var(API_KEY_ENV)
        .ok()
        .is_some_and(|s| !s.trim().is_empty());
    let keyless = crate::providers::openai::is_local_keyless_endpoint(&base_url);
    profiles.push(ModelProfile {
        model_id: model_name,
        provider: "openai".to_string(),
        kind: "configured".to_string(),
        dimension: None,
        cached: false,
        ready: has_key || keyless,
        source: Some(base_url),
        path: None,
        files: Vec::new(),
    });

    profiles
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub sqlite_version: String,
    pub fts5_available: bool,
    pub models_dir: String,
    pub models_dir_exists: bool,
    pub cpu_threads: usize,
    pub os: String,
    pub arch: String,
    pub onnx_feature_enabled: bool,
    pub simd_features: Vec<String>,
    pub providers: serde_json::Value,
}

pub fn probe_fts5() -> (String, bool) {
    let Ok(conn) = rusqlite::Connection::open_in_memory() else {
        return ("unknown".to_string(), false);
    };
    let ver: String = conn
        .query_row("SELECT sqlite_version()", [], |r| r.get(0))
        .unwrap_or_else(|_| "unknown".to_string());
    let fts5 = conn
        .execute_batch(
            "CREATE VIRTUAL TABLE _fts5_probe USING fts5(content); \
             INSERT INTO _fts5_probe(content) VALUES ('paperforge'); \
             DROP TABLE _fts5_probe;",
        )
        .is_ok();
    (ver, fts5)
}

fn detect_simd_features() -> Vec<String> {
    let mut feats = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.1") {
            feats.push("sse4.1".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        feats.push("neon".to_string());
    }
    feats
}

pub fn run_doctor(models_dir: &Path) -> DoctorReport {
    let (sqlite_version, fts5_available) = probe_fts5();
    let profiles = list_model_profiles(models_dir, false);
    let m2v_ready = profiles
        .iter()
        .find(|p| p.provider == "model2vec")
        .is_some_and(|p| p.ready);
    let openai_ready = profiles
        .iter()
        .find(|p| p.provider == "openai")
        .is_some_and(|p| p.ready);
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    DoctorReport {
        sqlite_version,
        fts5_available,
        models_dir: models_dir.to_string_lossy().to_string(),
        models_dir_exists: models_dir.is_dir(),
        cpu_threads,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        onnx_feature_enabled: cfg!(feature = "onnx"),
        simd_features: detect_simd_features(),
        providers: serde_json::json!({
            "hash": { "available": true, "default_dim": 256 },
            "model2vec": { "available": m2v_ready, "default_model": LOCAL_FAST_MODEL_ID },
            "openai": { "available": openai_ready, "api_key_env": API_KEY_ENV },
            "onnx": { "available": cfg!(feature = "onnx"), "feature_flag": "onnx" }
        }),
    }
}
