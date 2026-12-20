//! Warm `--stdio` NDJSON serving loop keeping tokenizer, file-backed embedding matrix,
//! and SQLite WAL connections hot across requests for sub-2 ms search latency.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::cli::{build_provider, clean_abs_path, read_units_jsonl};
use crate::error::{EmbedError, EmbedResult};
use crate::models::{list_model_profiles_for, resolve_model_leaf_dir, run_doctor_for};
use crate::protocol::{new_job_id, Artifact, ProgressEmitter, RunResult};
use crate::providers::EmbeddingProvider;
use crate::reranker::{CrossSignalReranker, Reranker};
use crate::store::{IndexStore, SearchMode, SearchQuery};
use crate::units::RetrievalUnit;

#[derive(Debug, Clone, Default)]
pub struct ServeDefaults {
    pub db: Option<PathBuf>,
    pub provider: Option<String>,
    pub model_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub base_url: Option<String>,
    pub dim: Option<usize>,
    pub batch_size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProviderKey {
    provider: String,
    model_dir: Option<PathBuf>,
    model: Option<String>,
    base_url: Option<String>,
    dim: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ServeRequest {
    #[serde(default)]
    id: Option<String>,
    op: String,
    #[serde(default)]
    db: Option<PathBuf>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    doc_id: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    max_per_doc: Option<usize>,
    #[serde(default)]
    rewrite: Option<bool>,
    #[serde(default)]
    rerank: Option<bool>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    model_dir: Option<PathBuf>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    batch_size: Option<usize>,
    #[serde(default)]
    input: Option<PathBuf>,
    #[serde(default)]
    units: Option<Vec<RetrievalUnit>>,
    #[serde(default)]
    no_hash: Option<bool>,
}

struct WarmServer {
    defaults: ServeDefaults,
    stores: HashMap<PathBuf, IndexStore>,
    providers: HashMap<ProviderKey, Arc<dyn EmbeddingProvider>>,
}

impl WarmServer {
    fn new(defaults: ServeDefaults) -> Self {
        Self {
            defaults,
            stores: HashMap::new(),
            providers: HashMap::new(),
        }
    }

    fn prewarm(&mut self) -> EmbedResult<()> {
        if let Some(db) = self.defaults.db.clone() {
            if db.is_file() {
                let _ = self.get_store(&db, false)?;
            }
        }
        if let Some(prov_name) = self.defaults.provider.clone() {
            let model_dir = self.defaults.model_dir.clone();
            let model = self.defaults.model.clone();
            let base_url = self.defaults.base_url.clone();
            let dim = self.defaults.dim;
            let batch = self.defaults.batch_size.max(1);
            let _ = self.get_provider(
                &prov_name,
                model_dir.as_deref(),
                model.as_deref(),
                base_url.as_deref(),
                dim,
                batch,
            )?;
        }
        Ok(())
    }

    fn normalize_db_key(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    }

    fn get_store(&mut self, path: &Path, create_if_missing: bool) -> EmbedResult<&mut IndexStore> {
        if !create_if_missing && !path.is_file() {
            return Err(EmbedError::NotFound(format!(
                "Index DB not found: {}",
                path.display()
            )));
        }
        let key = Self::normalize_db_key(path);
        if !self.stores.contains_key(&key) {
            let store = IndexStore::open(path)?;
            self.stores.insert(key.clone(), store);
        }
        Ok(self.stores.get_mut(&key).expect("store inserted"))
    }

    fn get_provider(
        &mut self,
        name: &str,
        model_dir: Option<&Path>,
        model: Option<&str>,
        base_url: Option<&str>,
        dim: Option<usize>,
        batch_size: usize,
    ) -> EmbedResult<Arc<dyn EmbeddingProvider>> {
        let norm_name = name.trim().to_ascii_lowercase();
        let resolved_dir = if matches!(norm_name.as_str(), "model2vec" | "m2v" | "potion") {
            let d = resolve_model_leaf_dir(model_dir, model);
            Some(std::fs::canonicalize(&d).unwrap_or(d))
        } else {
            model_dir.map(PathBuf::from)
        };
        let key = ProviderKey {
            provider: norm_name.clone(),
            model_dir: resolved_dir.clone(),
            model: model.map(str::to_string),
            base_url: base_url.map(str::to_string),
            dim,
        };
        if let Some(existing) = self.providers.get(&key) {
            return Ok(Arc::clone(existing));
        }
        // Reuse an already-warm provider when the requested dim matches its natural dimension
        // (e.g. prewarmed with `dim: None`, queried with DB's stored `dimension: Some(256)`).
        if let Some(req_dim) = dim {
            let natural_key = ProviderKey {
                dim: None,
                ..key.clone()
            };
            if let Some(existing) = self.providers.get(&natural_key) {
                if existing.dimension() == req_dim {
                    return Ok(Arc::clone(existing));
                }
            }
        } else if let Some((_, existing)) = self.providers.iter().find(|(k, _)| {
            k.provider == key.provider
                && k.model_dir == key.model_dir
                && k.model == key.model
                && k.base_url == key.base_url
        }) {
            return Ok(Arc::clone(existing));
        }
        let boxed = build_provider(
            &norm_name,
            resolved_dir.as_deref().or(model_dir),
            model,
            base_url,
            dim,
            batch_size,
        )?;
        let arc: Arc<dyn EmbeddingProvider> = Arc::from(boxed);
        self.providers.insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    fn handle_request(&mut self, req: ServeRequest) -> (RunResult, bool) {
        let start = Instant::now();
        let job_id = req.id.clone().unwrap_or_else(new_job_id);
        let op = req.op.trim().to_ascii_lowercase();
        if matches!(op.as_str(), "shutdown" | "quit" | "exit") {
            let dur = start.elapsed();
            let result = RunResult::ok(
                job_id,
                Vec::new(),
                json!({
                    "duration_ms": dur.as_millis() as u64,
                    "duration_us": dur.as_micros() as u64,
                }),
                json!({ "shutdown": true }),
            );
            return (result, true);
        }

        let res = self.dispatch(&op, &req, &job_id, start);
        match res {
            Ok(result) => (result, false),
            Err(err) => {
                let dur = start.elapsed();
                let mut r = RunResult::from_error(job_id, &err, &op, dur.as_millis() as u64);
                if let Some(obj) = r.metrics.as_object_mut() {
                    obj.insert("duration_us".into(), json!(dur.as_micros() as u64));
                }
                (r, false)
            }
        }
    }

    fn dispatch(
        &mut self,
        op: &str,
        req: &ServeRequest,
        job_id: &str,
        start: Instant,
    ) -> EmbedResult<RunResult> {
        let eff_model_dir = req
            .model_dir
            .clone()
            .or_else(|| self.defaults.model_dir.clone());
        let eff_model = req.model.clone().or_else(|| self.defaults.model.clone());
        let eff_base_url = req
            .base_url
            .clone()
            .or_else(|| self.defaults.base_url.clone());
        let eff_dim = req.dim.or(self.defaults.dim);
        let eff_batch = req.batch_size.unwrap_or(self.defaults.batch_size).max(1);

        match op {
            "ping" => {
                let dur = start.elapsed();
                Ok(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                    }),
                    json!({
                        "pong": true,
                        "warm_stores": self.stores.len(),
                        "warm_providers": self.providers.len(),
                    }),
                ))
            }
            "doctor" => {
                let report = run_doctor_for(eff_model_dir.as_deref());
                let dur = start.elapsed();
                Ok(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                    }),
                    serde_json::to_value(&report)?,
                ))
            }
            "models" => {
                let (models_root, profiles) =
                    list_model_profiles_for(eff_model_dir.as_deref(), !req.no_hash.unwrap_or(false));
                let dur = start.elapsed();
                Ok(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                        "model_count": profiles.len(),
                    }),
                    json!({
                        "models_dir": models_root.to_string_lossy(),
                        "models": profiles,
                    }),
                ))
            }
            "index" => {
                let db_path = req
                    .db
                    .clone()
                    .or_else(|| self.defaults.db.clone())
                    .ok_or_else(|| {
                        EmbedError::InvalidInput("Missing required 'db' field for index".into())
                    })?;
                let units = if let Some(inline) = req.units.clone() {
                    inline
                } else if let Some(input_path) = req.input.as_deref() {
                    read_units_jsonl(input_path)?
                } else {
                    return Err(EmbedError::InvalidInput(
                        "index request requires either 'input' (JSONL path) or 'units' (array)"
                            .into(),
                    ));
                };
                let prov_name = req
                    .provider
                    .as_deref()
                    .or(self.defaults.provider.as_deref())
                    .unwrap_or("hash")
                    .to_string();
                let provider = self.get_provider(
                    &prov_name,
                    eff_model_dir.as_deref(),
                    eff_model.as_deref(),
                    eff_base_url.as_deref(),
                    eff_dim,
                    eff_batch,
                )?;
                let cancel_flag = AtomicBool::new(false);
                let progress = ProgressEmitter::new(false, job_id.to_string());
                let store = self.get_store(&db_path, true)?;
                let stats = store.index_units(
                    units,
                    provider.as_ref(),
                    eff_batch,
                    &cancel_flag,
                    &progress,
                )?;
                let dur = start.elapsed();
                let clean_db = clean_abs_path(&db_path);
                let db_bytes = std::fs::metadata(&db_path).map(|m| m.len()).ok();
                let artifacts = vec![Artifact {
                    role: "embed_index_db".to_string(),
                    path: clean_db,
                    media_type: "application/x-sqlite3".to_string(),
                    bytes: db_bytes,
                    sha256: None,
                    metadata: json!({
                        "provider": stats.provider,
                        "model": stats.model,
                        "dimension": stats.dimension,
                    }),
                }];
                Ok(RunResult::ok(
                    job_id.to_string(),
                    artifacts,
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                        "docs_total": stats.docs_total,
                        "docs_updated": stats.docs_updated,
                        "units_input": stats.units_input,
                        "units_inserted": stats.units_inserted,
                        "units_updated": stats.units_updated,
                        "units_skipped": stats.units_skipped,
                        "units_removed": stats.units_removed,
                    }),
                    serde_json::to_value(&stats)?,
                ))
            }
            "search" => {
                let query_str = req.query.clone().ok_or_else(|| {
                    EmbedError::InvalidInput("Missing required 'query' field for search".into())
                })?;
                let db_path = req
                    .db
                    .clone()
                    .or_else(|| self.defaults.db.clone())
                    .ok_or_else(|| {
                        EmbedError::InvalidInput("Missing required 'db' field for search".into())
                    })?;
                let mode = SearchMode::parse(req.mode.as_deref().unwrap_or("hybrid"))?;

                let (need_provider, stored_provider, stored_dim) = {
                    let store = self.get_store(&db_path, false)?;
                    let need = matches!(mode, SearchMode::Hybrid | SearchMode::Vector)
                        && store.count_vectors()? > 0;
                    if need {
                        let sp = store.get_meta("provider")?;
                        let sd = store
                            .get_meta("dimension")?
                            .and_then(|s| s.parse::<usize>().ok());
                        (true, sp, sd)
                    } else {
                        (false, None, None)
                    }
                };

                let explicit_prov = req
                    .provider
                    .clone()
                    .or_else(|| self.defaults.provider.clone());
                let provider: Option<Arc<dyn EmbeddingProvider>> = if need_provider {
                    let chosen = explicit_prov
                        .as_deref()
                        .or(stored_provider.as_deref())
                        .unwrap_or("hash")
                        .to_string();
                    let pdim = eff_dim.or(stored_dim);
                    match self.get_provider(
                        &chosen,
                        eff_model_dir.as_deref(),
                        eff_model.as_deref(),
                        eff_base_url.as_deref(),
                        pdim,
                        eff_batch,
                    ) {
                        Ok(p) => Some(p),
                        Err(_) if mode == SearchMode::Hybrid && explicit_prov.is_none() => None,
                        Err(e) => return Err(e),
                    }
                } else {
                    None
                };

                let search_req = SearchQuery {
                    query: query_str,
                    mode,
                    doc_id: req.doc_id.clone(),
                    kind: req.kind.clone(),
                    limit: req.limit.unwrap_or(10),
                    offset: req.offset.unwrap_or(0),
                    rewrite: req.rewrite.unwrap_or(false),
                    max_per_doc: req.max_per_doc,
                };
                let cross = CrossSignalReranker::new(0.05);
                let reranker: Option<&dyn Reranker> = if req.rerank.unwrap_or(false) {
                    Some(&cross)
                } else {
                    None
                };
                let store = self.get_store(&db_path, false)?;
                let (hits, variants, effective_mode) =
                    store.search(&search_req, provider.as_deref(), reranker)?;
                let dur = start.elapsed();
                Ok(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                        "hit_count": hits.len(),
                        "mode_requested": mode.as_str(),
                        "mode_effective": effective_mode.as_str(),
                    }),
                    json!({
                        "query": search_req.query,
                        "expanded_variants": variants,
                        "mode": effective_mode.as_str(),
                        "hits": hits,
                    }),
                ))
            }
            "relations" => {
                let doc_id = req.doc_id.clone().ok_or_else(|| {
                    EmbedError::InvalidInput("Missing required 'doc_id' field for relations".into())
                })?;
                let db_path = req
                    .db
                    .clone()
                    .or_else(|| self.defaults.db.clone())
                    .ok_or_else(|| {
                        EmbedError::InvalidInput(
                            "Missing required 'db' field for relations".into(),
                        )
                    })?;
                let store = self.get_store(&db_path, false)?;
                let rels = store.relations(&doc_id, req.limit.unwrap_or(10))?;
                let dur = start.elapsed();
                Ok(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur.as_millis() as u64,
                        "duration_us": dur.as_micros() as u64,
                        "relation_count": rels.len(),
                    }),
                    json!({
                        "doc_id": doc_id,
                        "relations": rels,
                    }),
                ))
            }
            other => Err(EmbedError::InvalidInput(format!(
                "Unknown serve op '{other}' (expected ping|doctor|models|index|search|relations|shutdown)"
            ))),
        }
    }
}

fn write_response(out: &mut impl Write, id: Option<&str>, result: &RunResult) -> io::Result<()> {
    let mut val = serde_json::to_value(result).expect("RunResult serialization");
    if let (Some(req_id), Some(obj)) = (id, val.as_object_mut()) {
        obj.insert("id".to_string(), Value::String(req_id.to_string()));
    }
    writeln!(out, "{}", serde_json::to_string(&val).expect("JSON line"))?;
    out.flush()
}

/// Run the warm stdio NDJSON server loop until EOF or `shutdown`.
pub fn run_serve_stdio(defaults: ServeDefaults) -> EmbedResult<()> {
    let mut server = WarmServer::new(defaults);
    server.prewarm()?;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: ServeRequest = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                let err = EmbedError::InvalidInput(format!("Invalid NDJSON request: {e}"));
                let result = RunResult::from_error(new_job_id(), &err, "parse_request", 0);
                write_response(&mut writer, None, &result)?;
                continue;
            }
        };
        let req_id = req.id.clone();
        let (result, should_stop) = server.handle_request(req);
        write_response(&mut writer, req_id.as_deref(), &result)?;
        if should_stop {
            break;
        }
    }
    Ok(())
}
