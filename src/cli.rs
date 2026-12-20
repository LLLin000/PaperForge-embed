//! Hand-parsed zero-dependency CLI speaking PaperForge SDK Protocol 0.1.0 JSON/JSONL.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;

use crate::error::{EmbedError, EmbedResult};
use crate::models::{list_model_profiles_for, resolve_model_leaf_dir, run_doctor_for};
use crate::protocol::{
    new_job_id, spawn_cancel_watcher, Artifact, ProgressEmitter, RunResult, ToolCapability,
    EXIT_CANCELLED, EXIT_ERROR, EXIT_OK, PROTOCOL_VERSION, TOOL_NAME, TOOL_VERSION,
};
use crate::providers::hash::DeterministicHashProvider;
use crate::providers::model2vec::{Model2VecProvider, OnDemandModel2VecProvider};
use crate::providers::openai::{OpenAiCompatibleProvider, OpenAiConfig};
use crate::providers::EmbeddingProvider;
use crate::reranker::{CrossSignalReranker, Reranker};
use crate::serve::{run_serve_stdio, ServeDefaults};
use crate::store::{IndexStore, SearchMode, SearchQuery};
use crate::units::RetrievalUnit;

#[derive(Debug, Default)]
struct CliArgs {
    command: String,
    positional: Vec<String>,
    db: Option<PathBuf>,
    provider: Option<String>,
    model_dir: Option<PathBuf>,
    model: Option<String>,
    base_url: Option<String>,
    dim: Option<usize>,
    batch_size: usize,
    mode: String,
    doc_id: Option<String>,
    kind: Option<String>,
    limit: usize,
    offset: usize,
    max_per_doc: Option<usize>,
    rewrite: bool,
    rerank: bool,
    json: bool,
    progress: bool,
    cancel_stdin: bool,
    no_hash: bool,
    stdio: bool,
    job_id: Option<String>,
}

fn parse_args(raw: &[String]) -> EmbedResult<CliArgs> {
    let mut out = CliArgs {
        batch_size: 128,
        mode: "hybrid".to_string(),
        limit: 10,
        ..Default::default()
    };

    if raw.is_empty() {
        out.command = "help".to_string();
        return Ok(out);
    }

    let first = raw[0].as_str();
    if first == "--version" || first == "-V" {
        out.command = "version".to_string();
        return Ok(out);
    }
    if first == "--help" || first == "-h" || first == "help" {
        out.command = "help".to_string();
        return Ok(out);
    }

    out.command = first.to_string();
    let mut i = 1usize;
    while i < raw.len() {
        let arg = raw[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> EmbedResult<String> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| EmbedError::InvalidInput(format!("Missing value for {flag}")))
        };
        match arg {
            "--db" => out.db = Some(PathBuf::from(next_val(&mut i, "--db")?)),
            "--provider" => out.provider = Some(next_val(&mut i, "--provider")?),
            "--model-dir" => out.model_dir = Some(PathBuf::from(next_val(&mut i, "--model-dir")?)),
            "--model" => out.model = Some(next_val(&mut i, "--model")?),
            "--base-url" => out.base_url = Some(next_val(&mut i, "--base-url")?),
            "--dim" => {
                let s = next_val(&mut i, "--dim")?;
                out.dim = Some(
                    s.parse::<usize>()
                        .map_err(|_| EmbedError::InvalidInput(format!("Invalid --dim '{s}'")))?,
                );
            }
            "--batch-size" => {
                let s = next_val(&mut i, "--batch-size")?;
                out.batch_size = s
                    .parse::<usize>()
                    .map_err(|_| EmbedError::InvalidInput(format!("Invalid --batch-size '{s}'")))?;
            }
            "--mode" => out.mode = next_val(&mut i, "--mode")?,
            "--doc-id" => out.doc_id = Some(next_val(&mut i, "--doc-id")?),
            "--kind" => out.kind = Some(next_val(&mut i, "--kind")?),
            "--limit" => {
                let s = next_val(&mut i, "--limit")?;
                out.limit = s
                    .parse::<usize>()
                    .map_err(|_| EmbedError::InvalidInput(format!("Invalid --limit '{s}'")))?;
            }
            "--offset" => {
                let s = next_val(&mut i, "--offset")?;
                out.offset = s
                    .parse::<usize>()
                    .map_err(|_| EmbedError::InvalidInput(format!("Invalid --offset '{s}'")))?;
            }
            "--max-per-doc" => {
                let s = next_val(&mut i, "--max-per-doc")?;
                let n = s.parse::<usize>().map_err(|_| {
                    EmbedError::InvalidInput(format!("Invalid --max-per-doc '{s}'"))
                })?;
                out.max_per_doc = Some(n);
            }
            "--job-id" => out.job_id = Some(next_val(&mut i, "--job-id")?),
            "--rewrite" => out.rewrite = true,
            "--rerank" => out.rerank = true,
            "--json" => out.json = true,
            "--progress" => out.progress = true,
            "--cancel-stdin" => out.cancel_stdin = true,
            "--no-hash" => out.no_hash = true,
            "--stdio" => out.stdio = true,
            "--help" | "-h" => {
                out.command = "help".to_string();
                return Ok(out);
            }
            "--version" | "-V" => {
                out.command = "version".to_string();
                return Ok(out);
            }
            other if other.starts_with("--") => {
                return Err(EmbedError::InvalidInput(format!("Unknown flag '{other}'")));
            }
            pos => out.positional.push(pos.to_string()),
        }
        i += 1;
    }
    Ok(out)
}

pub(crate) fn clean_abs_path(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
    }
    #[cfg(not(windows))]
    {
        s
    }
}

pub(crate) fn build_provider(
    name: &str,
    model_dir: Option<&Path>,
    model_name: Option<&str>,
    base_url: Option<&str>,
    dim: Option<usize>,
    batch_size: usize,
) -> EmbedResult<Box<dyn EmbeddingProvider>> {
    build_provider_impl(
        name, model_dir, model_name, base_url, dim, batch_size, false,
    )
}

fn build_provider_impl(
    name: &str,
    model_dir: Option<&Path>,
    model_name: Option<&str>,
    base_url: Option<&str>,
    dim: Option<usize>,
    batch_size: usize,
    on_demand: bool,
) -> EmbedResult<Box<dyn EmbeddingProvider>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "hash" | "deterministic" => {
            Ok(Box::new(DeterministicHashProvider::new(dim.unwrap_or(256))))
        }
        "model2vec" | "m2v" | "potion" => {
            let dir = resolve_model_leaf_dir(model_dir, model_name);
            if on_demand {
                let prov = OnDemandModel2VecProvider::open(&dir, model_name, dim)?;
                Ok(Box::new(prov))
            } else {
                let prov = Model2VecProvider::load(&dir, model_name, dim)?;
                Ok(Box::new(prov))
            }
        }
        "openai" | "openai_compatible" | "http" => {
            let mut cfg = OpenAiConfig::default();
            if let Some(u) = base_url {
                cfg.base_url = u.to_string();
            } else if let Ok(env_u) = std::env::var("PAPERFORGE_EMBED_BASE_URL") {
                if !env_u.trim().is_empty() {
                    cfg.base_url = env_u;
                }
            }
            if let Some(m) = model_name {
                cfg.model = m.to_string();
            } else if let Ok(env_m) = std::env::var("PAPERFORGE_EMBED_MODEL") {
                if !env_m.trim().is_empty() {
                    cfg.model = env_m;
                }
            }
            cfg.dimensions = dim;
            cfg.batch_size = batch_size.max(1);
            Ok(Box::new(OpenAiCompatibleProvider::new(cfg)?))
        }
        other => Err(EmbedError::Unsupported(format!(
            "Unsupported embedding provider '{other}' (expected model2vec|hash|openai)"
        ))),
    }
}

pub(crate) fn read_units_jsonl(path: &Path) -> EmbedResult<Vec<RetrievalUnit>> {
    if !path.is_file() {
        return Err(EmbedError::NotFound(format!(
            "Input JSONL file not found: {}",
            path.display()
        )));
    }
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut units = Vec::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let unit: RetrievalUnit = serde_json::from_str(trimmed).map_err(|e| {
            EmbedError::InvalidInput(format!(
                "Invalid unit JSON on line {} of {}: {e}",
                line_no + 1,
                path.display()
            ))
        })?;
        units.push(unit);
    }
    Ok(units)
}

fn print_help() {
    println!(
        "paperforge-embed {TOOL_VERSION} — Rust hybrid retrieval, embedding, and reranking engine\n\
         \n\
         USAGE:\n\
         \x20 paperforge-embed --version\n\
         \x20 paperforge-embed capabilities --json\n\
         \x20 paperforge-embed doctor [--model-dir <dir>] [--job-id <id>] [--json]\n\
         \x20 paperforge-embed models [--model-dir <dir>] [--no-hash] [--job-id <id>] [--json]\n\
         \x20 paperforge-embed index <input.jsonl> --db <path> [--provider model2vec|hash|openai] [--model-dir <dir>] [--model <name>] [--base-url <url>] [--dim <n>] [--batch-size <n>] [--job-id <id>] [--json] [--progress] [--cancel-stdin]\n\
         \x20 paperforge-embed search <query> --db <path> [--mode hybrid|bm25|vector] [--doc-id <id>] [--kind body|object] [--limit N] [--offset N] [--max-per-doc N] [--rewrite] [--rerank] [--provider model2vec|hash|openai] [--model-dir <dir>] [--model <name>] [--base-url <url>] [--dim <n>] [--batch-size <n>] [--job-id <id>] [--json]\n\
         \x20 paperforge-embed relations <doc_id> --db <path> [--limit N] [--job-id <id>] [--json]\n\
         \x20 paperforge-embed serve --stdio [--db <path>] [--provider model2vec|hash|openai] [--model-dir <dir>] [--model <name>] [--base-url <url>] [--dim <n>] [--batch-size <n>]\n\
         \n\
         NOTE:\n\
         \x20 --model-dir accepts either a parent cache root (e.g. ~/.paperforge/models)\n\
         \x20 or a leaf model directory (containing model.pfm2v / model.safetensors / embeddings.fp16.npy / tokenizer.json)."
    );
}

fn emit_json_result(result: &RunResult) {
    println!(
        "{}",
        serde_json::to_string(result).expect("RunResult serialization")
    );
}

fn run_inner(args: &CliArgs, job_id: &str) -> EmbedResult<Option<RunResult>> {
    let start = Instant::now();
    match args.command.as_str() {
        "version" => {
            println!("paperforge-embed {TOOL_VERSION}");
            Ok(None)
        }
        "help" => {
            print_help();
            Ok(None)
        }
        "capabilities" => {
            let cap = ToolCapability {
                protocol_version: PROTOCOL_VERSION.to_string(),
                tool: TOOL_NAME.to_string(),
                tool_version: TOOL_VERSION.to_string(),
                operations: vec![
                    "embed.doctor".to_string(),
                    "embed.models".to_string(),
                    "embed.index".to_string(),
                    "embed.search".to_string(),
                    "embed.relations".to_string(),
                    "embed.serve".to_string(),
                ],
                available: true,
                supports_progress: true,
                supports_cancel: true,
                details: json!({
                    "providers": ["model2vec", "hash", "openai"],
                    "onnx_feature": cfg!(feature = "onnx"),
                }),
            };
            if args.json {
                println!("{}", serde_json::to_string(&cap)?);
            } else {
                println!(
                    "{} {} (protocol {})",
                    cap.tool, cap.tool_version, cap.protocol_version
                );
            }
            Ok(None)
        }
        "doctor" => {
            let report = run_doctor_for(args.model_dir.as_deref());
            let dur_ms = start.elapsed().as_millis() as u64;
            if args.json {
                Ok(Some(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({ "duration_ms": dur_ms }),
                    serde_json::to_value(&report)?,
                )))
            } else {
                println!(
                    "SQLite {} (FTS5: {}), CPUs: {}, SIMD: {:?}, models_dir: {} (exists: {})",
                    report.sqlite_version,
                    report.fts5_available,
                    report.cpu_threads,
                    report.simd_features,
                    report.models_dir,
                    report.models_dir_exists
                );
                Ok(None)
            }
        }
        "models" => {
            let (models_dir, profiles) =
                list_model_profiles_for(args.model_dir.as_deref(), !args.no_hash);
            let dur_ms = start.elapsed().as_millis() as u64;
            if args.json {
                Ok(Some(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({ "duration_ms": dur_ms, "model_count": profiles.len() }),
                    json!({
                        "models_dir": models_dir.to_string_lossy(),
                        "models": profiles,
                    }),
                )))
            } else {
                for p in &profiles {
                    println!(
                        "{:<28} provider={:<10} kind={:<10} cached={:<5} ready={}",
                        p.model_id, p.provider, p.kind, p.cached, p.ready
                    );
                }
                Ok(None)
            }
        }
        "index" => {
            let input_path =
                args.positional.first().map(PathBuf::from).ok_or_else(|| {
                    EmbedError::InvalidInput("Missing <input.jsonl> argument".into())
                })?;
            let db_path = args.db.as_ref().ok_or_else(|| {
                EmbedError::InvalidInput("Missing required --db <path> flag".into())
            })?;
            let provider_name = args.provider.as_deref().unwrap_or("hash");
            let provider = build_provider(
                provider_name,
                args.model_dir.as_deref(),
                args.model.as_deref(),
                args.base_url.as_deref(),
                args.dim,
                args.batch_size,
            )?;
            let units = read_units_jsonl(&input_path)?;
            let cancel_flag = spawn_cancel_watcher(args.cancel_stdin);
            let progress = ProgressEmitter::new(args.progress, job_id.to_string());
            let mut store = IndexStore::open(db_path)?;
            let stats = store.index_units(
                units,
                provider.as_ref(),
                args.batch_size,
                &cancel_flag,
                &progress,
            )?;
            let dur_ms = start.elapsed().as_millis() as u64;
            let clean_db_path = clean_abs_path(db_path);
            let db_bytes = std::fs::metadata(db_path).map(|m| m.len()).ok();
            let artifacts = vec![Artifact {
                role: "embed_index_db".to_string(),
                path: clean_db_path,
                media_type: "application/x-sqlite3".to_string(),
                bytes: db_bytes,
                sha256: None,
                metadata: json!({
                    "provider": stats.provider,
                    "model": stats.model,
                    "dimension": stats.dimension,
                }),
            }];
            if args.json {
                Ok(Some(RunResult::ok(
                    job_id.to_string(),
                    artifacts,
                    json!({
                        "duration_ms": dur_ms,
                        "docs_total": stats.docs_total,
                        "docs_updated": stats.docs_updated,
                        "units_input": stats.units_input,
                        "units_inserted": stats.units_inserted,
                        "units_updated": stats.units_updated,
                        "units_skipped": stats.units_skipped,
                        "units_removed": stats.units_removed,
                    }),
                    serde_json::to_value(&stats)?,
                )))
            } else {
                println!(
                    "Indexed {} docs ({} inserted, {} updated, {} skipped, {} removed) via {}:{} in {} ms",
                    stats.docs_total,
                    stats.units_inserted,
                    stats.units_updated,
                    stats.units_skipped,
                    stats.units_removed,
                    stats.provider,
                    stats.model,
                    dur_ms
                );
                Ok(None)
            }
        }
        "search" => {
            let query_str = args
                .positional
                .first()
                .cloned()
                .ok_or_else(|| EmbedError::InvalidInput("Missing <query> argument".into()))?;
            let db_path = args.db.as_ref().ok_or_else(|| {
                EmbedError::InvalidInput("Missing required --db <path> flag".into())
            })?;
            if !db_path.is_file() {
                return Err(EmbedError::NotFound(format!(
                    "Index DB not found: {}",
                    db_path.display()
                )));
            }
            let mode = SearchMode::parse(&args.mode)?;
            let store = IndexStore::open(db_path)?;

            let need_provider = matches!(mode, SearchMode::Hybrid | SearchMode::Vector)
                && store.count_vectors()? > 0;
            let provider: Option<Box<dyn EmbeddingProvider>> = if need_provider {
                let stored_provider = store.get_meta("provider")?;
                let chosen = args
                    .provider
                    .as_deref()
                    .or(stored_provider.as_deref())
                    .unwrap_or("hash");
                let stored_dim = store
                    .get_meta("dimension")?
                    .and_then(|s| s.parse::<usize>().ok());
                let eff_dim = args.dim.or(stored_dim);
                match build_provider_impl(
                    chosen,
                    args.model_dir.as_deref(),
                    args.model.as_deref(),
                    args.base_url.as_deref(),
                    eff_dim,
                    args.batch_size,
                    true,
                ) {
                    Ok(p) => Some(p),
                    Err(e) if mode == SearchMode::Hybrid && args.provider.is_none() => {
                        // Graceful fallback to BM25 when implicit provider artifacts are absent.
                        let _ = e;
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };

            let req = SearchQuery {
                query: query_str,
                mode,
                doc_id: args.doc_id.clone(),
                kind: args.kind.clone(),
                limit: args.limit,
                offset: args.offset,
                rewrite: args.rewrite,
                max_per_doc: args.max_per_doc,
            };
            let cross = CrossSignalReranker::new(0.05);
            let reranker: Option<&dyn Reranker> = if args.rerank { Some(&cross) } else { None };
            let (hits, variants, effective_mode) =
                store.search(&req, provider.as_deref(), reranker)?;
            let dur_ms = start.elapsed().as_millis() as u64;
            if args.json {
                Ok(Some(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur_ms,
                        "hit_count": hits.len(),
                        "mode_requested": mode.as_str(),
                        "mode_effective": effective_mode.as_str(),
                    }),
                    json!({
                        "query": req.query,
                        "expanded_variants": variants,
                        "mode": effective_mode.as_str(),
                        "hits": hits,
                    }),
                )))
            } else {
                for (idx, h) in hits.iter().enumerate() {
                    println!(
                        "{:>2}. [{:.4}] {} | {} ({:?}) — {}",
                        idx + 1,
                        h.score,
                        h.doc_id,
                        h.unit_id,
                        h.channels,
                        h.text.chars().take(120).collect::<String>()
                    );
                }
                Ok(None)
            }
        }
        "relations" => {
            let doc_id = args
                .positional
                .first()
                .cloned()
                .ok_or_else(|| EmbedError::InvalidInput("Missing <doc_id> argument".into()))?;
            let db_path = args.db.as_ref().ok_or_else(|| {
                EmbedError::InvalidInput("Missing required --db <path> flag".into())
            })?;
            if !db_path.is_file() {
                return Err(EmbedError::NotFound(format!(
                    "Index DB not found: {}",
                    db_path.display()
                )));
            }
            let store = IndexStore::open(db_path)?;
            let rels = store.relations(&doc_id, args.limit)?;
            let dur_ms = start.elapsed().as_millis() as u64;
            if args.json {
                Ok(Some(RunResult::ok(
                    job_id.to_string(),
                    Vec::new(),
                    json!({
                        "duration_ms": dur_ms,
                        "relation_count": rels.len(),
                    }),
                    json!({
                        "doc_id": doc_id,
                        "relations": rels,
                    }),
                )))
            } else {
                for (idx, r) in rels.iter().enumerate() {
                    println!(
                        "{:>2}. [{:.4}] {} ({} units)",
                        idx + 1,
                        r.score,
                        r.doc_id,
                        r.unit_count
                    );
                }
                Ok(None)
            }
        }
        "serve" => {
            if !args.positional.is_empty() {
                return Err(EmbedError::InvalidInput(format!(
                    "Unexpected positional argument '{}' for `serve`",
                    args.positional[0]
                )));
            }
            let _ = args.stdio;
            let defaults = ServeDefaults {
                db: args.db.clone(),
                provider: args.provider.clone(),
                model_dir: args.model_dir.clone(),
                model: args.model.clone(),
                base_url: args.base_url.clone(),
                dim: args.dim,
                batch_size: args.batch_size,
            };
            run_serve_stdio(defaults)?;
            Ok(None)
        }
        other => Err(EmbedError::InvalidInput(format!(
            "Unknown subcommand '{other}'. Run `paperforge-embed --help`."
        ))),
    }
}

/// CLI entrypoint returning process exit code (`0` ok, `1` error, `130` cancelled).
pub fn run_cli(raw_args: &[String]) -> i32 {
    let start = Instant::now();
    let parsed = match parse_args(raw_args) {
        Ok(a) => a,
        Err(err) => {
            let wants_json = raw_args.iter().any(|a| a == "--json");
            if wants_json {
                emit_json_result(&RunResult::from_error(
                    new_job_id(),
                    &err,
                    "parse_args",
                    start.elapsed().as_millis() as u64,
                ));
            } else {
                eprintln!("error: {err}");
            }
            return EXIT_ERROR;
        }
    };

    let job_id = parsed.job_id.clone().unwrap_or_else(new_job_id);
    let stage = parsed.command.clone();
    match run_inner(&parsed, &job_id) {
        Ok(Some(result)) => {
            emit_json_result(&result);
            EXIT_OK
        }
        Ok(None) => EXIT_OK,
        Err(err) => {
            let code = if matches!(err, EmbedError::Cancelled) {
                EXIT_CANCELLED
            } else {
                EXIT_ERROR
            };
            if parsed.json {
                emit_json_result(&RunResult::from_error(
                    job_id,
                    &err,
                    &stage,
                    start.elapsed().as_millis() as u64,
                ));
            } else {
                eprintln!("error ({}): {err}", err.sdk_code());
            }
            code
        }
    }
}
