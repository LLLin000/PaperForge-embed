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

/// Returns `true` if `path` contains Model2Vec artifacts directly.
pub fn has_model2vec_artifacts(path: &Path) -> bool {
    path.is_dir()
        && (path.join(PFM2V_FILENAME).is_file()
            || path.join(JSON_TABLE_FILENAME).is_file()
            || (path.join(TOKENIZER_FILENAME).is_file()
                && (path.join(FP16_MATRIX_FILENAME).is_file()
                    || path.join(SAFETENSORS_FILENAME).is_file())))
}

/// Returns `true` if `path` contains local ONNX model artifacts directly.
pub fn has_onnx_artifacts(path: &Path) -> bool {
    path.is_dir()
        && path.join("model_int8.onnx").is_file()
        && path.join(TOKENIZER_FILENAME).is_file()
}

/// Returns `true` if `path` looks like a leaf model directory rather than a parent cache root.
pub fn is_model_leaf_dir(path: &Path) -> bool {
    path.is_dir()
        && [
            PFM2V_FILENAME,
            JSON_TABLE_FILENAME,
            SAFETENSORS_FILENAME,
            FP16_MATRIX_FILENAME,
            TOKENIZER_FILENAME,
            "config.json",
            "model_int8.onnx",
        ]
        .iter()
        .any(|name| path.join(name).is_file())
}

/// Resolve a caller-supplied `--model-dir` (leaf model dir, parent cache root, or direct file)
/// into the parent cache root directory for discovery/reporting.
pub fn resolve_models_root(model_dir: Option<&Path>) -> PathBuf {
    let Some(p) = model_dir else {
        return resolve_models_dir();
    };
    if p.is_file() {
        let parent = p.parent().unwrap_or(p);
        if is_model_leaf_dir(parent) {
            return parent
                .parent()
                .filter(|par| !par.as_os_str().is_empty())
                .unwrap_or(parent)
                .to_path_buf();
        }
        return parent.to_path_buf();
    }
    if is_model_leaf_dir(p) {
        return p
            .parent()
            .filter(|par| !par.as_os_str().is_empty())
            .unwrap_or(p)
            .to_path_buf();
    }
    p.to_path_buf()
}

/// Resolve a caller-supplied `--model-dir` (accepts BOTH a leaf model directory containing model
/// artifacts AND a parent cache root containing `<model_name>/` or `potion-multilingual-128M/`),
/// or a direct `.pfm2v`/`.json` file path.
pub fn resolve_model_leaf_dir(model_dir: Option<&Path>, model_name: Option<&str>) -> PathBuf {
    let requested = model_name.map(str::trim).filter(|s| !s.is_empty());

    let resolve_from_path = |p: &Path| -> PathBuf {
        if p.is_file() || is_model_leaf_dir(p) {
            return p.to_path_buf();
        }
        if let Some(name) = requested {
            let candidate = p.join(name);
            if candidate.is_dir() {
                return candidate;
            }
        }
        let default_candidate = p.join(LOCAL_FAST_MODEL_ID);
        if default_candidate.is_dir() {
            return default_candidate;
        }
        p.join(requested.unwrap_or(LOCAL_FAST_MODEL_ID))
    };

    if let Some(p) = model_dir {
        return resolve_from_path(p);
    }
    if let Ok(env_dir) = std::env::var("PAPERFORGE_FAST_EMBED_DIR") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return resolve_from_path(Path::new(trimmed));
        }
    }
    resolve_from_path(&resolve_models_dir())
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
///
/// Accepts either a parent cache root directory or a leaf model directory.
pub fn list_model_profiles(models_dir: &Path, compute_hash: bool) -> Vec<ModelProfile> {
    list_model_profiles_inner(models_dir, true, compute_hash)
}

/// Enumerate model profiles for an optional explicit `--model-dir` CLI flag.
/// When an explicit `--model-dir` is supplied, it takes precedence over `PAPERFORGE_FAST_EMBED_DIR`.
pub fn list_model_profiles_for(
    explicit_model_dir: Option<&Path>,
    compute_hash: bool,
) -> (PathBuf, Vec<ModelProfile>) {
    match explicit_model_dir {
        Some(p) => {
            let root = resolve_models_root(Some(p));
            let profiles = list_model_profiles_inner(p, false, compute_hash);
            (root, profiles)
        }
        None => {
            let root = resolve_models_dir();
            let profiles = list_model_profiles_inner(&root, true, compute_hash);
            (root, profiles)
        }
    }
}

fn list_model_profiles_inner(
    models_dir: &Path,
    allow_env_override: bool,
    compute_hash: bool,
) -> Vec<ModelProfile> {
    let mut profiles = Vec::new();
    let leaf_input = if models_dir.is_file() {
        models_dir.parent().filter(|p| is_model_leaf_dir(p))
    } else if is_model_leaf_dir(models_dir) {
        Some(models_dir)
    } else {
        None
    };
    let models_root = resolve_models_root(Some(models_dir));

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

    // 2. Local Model2Vec (`potion-multilingual-128M` or directly provided leaf dir)
    let fast_dir = if let Some(leaf) = leaf_input.filter(|p| has_model2vec_artifacts(p)) {
        leaf.to_path_buf()
    } else if allow_env_override {
        std::env::var("PAPERFORGE_FAST_EMBED_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| resolve_model_leaf_dir(Some(Path::new(&s)), Some(LOCAL_FAST_MODEL_ID)))
            .unwrap_or_else(|| models_root.join(LOCAL_FAST_MODEL_ID))
    } else {
        models_root.join(LOCAL_FAST_MODEL_ID)
    };
    let fast_model_id = if leaf_input.is_some_and(has_model2vec_artifacts) {
        fast_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(LOCAL_FAST_MODEL_ID)
            .to_string()
    } else {
        LOCAL_FAST_MODEL_ID.to_string()
    };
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
    let has_matrix = has_model2vec_artifacts(&fast_dir);
    profiles.push(ModelProfile {
        model_id: fast_model_id,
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
    let gte_dir = if let Some(leaf) = leaf_input.filter(|p| has_onnx_artifacts(p)) {
        leaf.to_path_buf()
    } else {
        models_root.join(LOCAL_ONNX_MODEL_ID)
    };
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
    let models_root = resolve_models_root(Some(models_dir));
    let profiles = list_model_profiles(models_dir, false);
    build_doctor_report(&models_root, &profiles)
}

pub fn run_doctor_for(explicit_model_dir: Option<&Path>) -> DoctorReport {
    let (models_root, profiles) = list_model_profiles_for(explicit_model_dir, false);
    build_doctor_report(&models_root, &profiles)
}

fn build_doctor_report(models_root: &Path, profiles: &[ModelProfile]) -> DoctorReport {
    let (sqlite_version, fts5_available) = probe_fts5();
    let m2v_profile = profiles.iter().find(|p| p.provider == "model2vec");
    let m2v_ready = m2v_profile.is_some_and(|p| p.ready);
    let m2v_model = m2v_profile
        .map(|p| p.model_id.as_str())
        .unwrap_or(LOCAL_FAST_MODEL_ID);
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
        models_dir: models_root.to_string_lossy().to_string(),
        models_dir_exists: models_root.is_dir(),
        cpu_threads,
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        onnx_feature_enabled: cfg!(feature = "onnx"),
        simd_features: detect_simd_features(),
        providers: serde_json::json!({
            "hash": { "available": true, "default_dim": 256 },
            "model2vec": { "available": m2v_ready, "default_model": m2v_model },
            "openai": { "available": openai_ready, "api_key_env": API_KEY_ENV },
            "onnx": { "available": cfg!(feature = "onnx"), "feature_flag": "onnx" }
        }),
    }
}
