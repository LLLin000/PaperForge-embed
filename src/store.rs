//! SQLite WAL + FTS5 hybrid storage engine with contiguous vector scan & `rayon` parallelism.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{EmbedError, EmbedResult};
use crate::protocol::{
    ProgressEmitter, STATE_CANCELLED, STATE_DONE, STATE_PROGRESS, STATE_STARTED,
};
use crate::providers::{cosine_f32, dot_f32, encode_f32_blob, l2_normalize, EmbeddingProvider};
use crate::query_rewrite::{augment_text_for_fts, build_fts_query, expand_query};
use crate::reranker::{fuse_and_rank, CandidateChannels, Reranker, RetrievalPolicy, SearchHit};
use crate::units::RetrievalUnit;

/// Threshold above which cosine similarity scans run in parallel via `rayon`.
const PARALLEL_SCAN_THRESHOLD: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Hybrid,
    Bm25,
    Vector,
}

impl SearchMode {
    pub fn parse(raw: &str) -> EmbedResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "bm25" | "fts" => Ok(Self::Bm25),
            "vector" | "vec" | "semantic" => Ok(Self::Vector),
            other => Err(EmbedError::InvalidInput(format!(
                "Invalid search mode '{other}' (expected hybrid|bm25|vector)"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Bm25 => "bm25",
            Self::Vector => "vector",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndexStats {
    pub docs_total: usize,
    pub docs_updated: usize,
    pub units_input: usize,
    pub units_inserted: usize,
    pub units_updated: usize,
    pub units_skipped: usize,
    pub units_removed: usize,
    pub provider: String,
    pub model: String,
    pub dimension: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelationHit {
    pub doc_id: String,
    pub score: f32,
    pub unit_count: usize,
}

#[derive(Debug, Clone)]
pub struct SearchQuery {
    pub query: String,
    pub mode: SearchMode,
    pub doc_id: Option<String>,
    pub kind: Option<String>,
    pub limit: usize,
    pub offset: usize,
    pub rewrite: bool,
    pub max_per_doc: Option<usize>,
}

pub struct IndexStore {
    conn: Connection,
}

impl IndexStore {
    pub fn open(path: &Path) -> EmbedResult<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16384;
             PRAGMA foreign_keys = ON;",
        )?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> EmbedResult<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> EmbedResult<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS units (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                unit_id TEXT NOT NULL UNIQUE,
                doc_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                section_path TEXT NOT NULL DEFAULT '',
                page INTEGER,
                block_id TEXT,
                text TEXT NOT NULL,
                fts_text TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT 'null',
                content_hash TEXT NOT NULL,
                vector BLOB,
                dim INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_units_doc_id ON units(doc_id);
            CREATE INDEX IF NOT EXISTS idx_units_kind ON units(kind);
            CREATE INDEX IF NOT EXISTS idx_units_doc_kind ON units(doc_id, kind);

            CREATE VIRTUAL TABLE IF NOT EXISTS units_fts USING fts5(
                fts_text,
                section_path,
                content='units',
                content_rowid='rowid',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS units_ai AFTER INSERT ON units BEGIN
                INSERT INTO units_fts(rowid, fts_text, section_path)
                VALUES (new.rowid, new.fts_text, new.section_path);
            END;

            CREATE TRIGGER IF NOT EXISTS units_ad AFTER DELETE ON units BEGIN
                INSERT INTO units_fts(units_fts, rowid, fts_text, section_path)
                VALUES ('delete', old.rowid, old.fts_text, old.section_path);
            END;

            CREATE TRIGGER IF NOT EXISTS units_au AFTER UPDATE ON units BEGIN
                INSERT INTO units_fts(units_fts, rowid, fts_text, section_path)
                VALUES ('delete', old.rowid, old.fts_text, old.section_path);
                INSERT INTO units_fts(rowid, fts_text, section_path)
                VALUES (new.rowid, new.fts_text, new.section_path);
            END;",
        )?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> EmbedResult<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT value FROM index_meta WHERE key = ?1", [key], |r| {
                r.get(0)
            })
            .optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> EmbedResult<()> {
        self.conn.execute(
            "INSERT INTO index_meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn count_units(&self) -> EmbedResult<usize> {
        let n: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM units", [], |r| r.get(0))?;
        Ok(n.max(0) as usize)
    }

    pub fn count_vectors(&self) -> EmbedResult<usize> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM units WHERE vector IS NOT NULL AND dim > 0",
            [],
            |r| r.get(0),
        )?;
        Ok(n.max(0) as usize)
    }

    /// Incrementally upsert units grouped by `doc_id` inside atomic SQLite WAL transactions.
    ///
    /// - Skips unchanged units whose `content_hash` matches and whose embedding identity matches.
    /// - Atomically replaces modified units and removes stale units absent from the new doc batch.
    /// - Checks `cancel_flag` between documents and exits cleanly with `EmbedError::Cancelled`
    ///   leaving all previously committed documents intact.
    pub fn index_units(
        &mut self,
        units: Vec<RetrievalUnit>,
        provider: &dyn EmbeddingProvider,
        batch_size: usize,
        cancel_flag: &AtomicBool,
        progress: &ProgressEmitter,
    ) -> EmbedResult<IndexStats> {
        let provider_id = provider.provider_id().to_string();
        let model_name = provider.model_name().to_string();
        let identity = format!("{provider_id}:{model_name}");
        let prev_identity = self.get_meta("embed_identity")?.unwrap_or_default();
        let force_reembed = !prev_identity.is_empty() && prev_identity != identity;

        let mut by_doc: BTreeMap<String, Vec<RetrievalUnit>> = BTreeMap::new();
        let units_input = units.len();
        for u in units {
            if u.doc_id.trim().is_empty() || u.unit_id.trim().is_empty() {
                return Err(EmbedError::InvalidInput(
                    "Each unit must have non-empty doc_id and unit_id".into(),
                ));
            }
            by_doc.entry(u.doc_id.clone()).or_default().push(u);
        }

        let docs_total = by_doc.len();
        let mut stats = IndexStats {
            docs_total,
            units_input,
            provider: provider_id.clone(),
            model: model_name.clone(),
            dimension: provider.dimension(),
            ..Default::default()
        };

        progress.emit(
            "index_progress",
            "index",
            STATE_STARTED,
            json!({
                "docs_total": docs_total,
                "units_total": units_input,
                "provider": provider_id,
                "model": model_name,
            }),
        );

        let eff_batch = batch_size.max(1);
        let mut docs_done = 0usize;

        for (doc_id, doc_units) in by_doc {
            if cancel_flag.load(Ordering::SeqCst) {
                progress.emit(
                    "index_progress",
                    "index",
                    STATE_CANCELLED,
                    json!({
                        "docs_done": docs_done,
                        "docs_total": docs_total,
                        "units_inserted": stats.units_inserted,
                        "units_updated": stats.units_updated,
                        "units_skipped": stats.units_skipped,
                    }),
                );
                return Err(EmbedError::Cancelled);
            }

            // Load existing hashes for this doc_id.
            let mut existing: HashMap<String, (String, i64)> = HashMap::new();
            {
                let mut stmt = self.conn.prepare_cached(
                    "SELECT unit_id, content_hash, dim FROM units WHERE doc_id = ?1",
                )?;
                let rows = stmt.query_map([&doc_id], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                    ))
                })?;
                for row in rows {
                    let (uid, hash, dim) = row?;
                    existing.insert(uid, (hash, dim));
                }
            }

            let mut incoming_ids = HashSet::with_capacity(doc_units.len());
            let mut to_embed: Vec<(RetrievalUnit, String, String, bool)> = Vec::new();
            let mut doc_changed = false;

            for unit in doc_units {
                incoming_ids.insert(unit.unit_id.clone());
                let hash = unit.content_hash();
                let is_update = match existing.get(&unit.unit_id) {
                    Some((old_hash, old_dim))
                        if !force_reembed && old_hash == &hash && *old_dim > 0 =>
                    {
                        stats.units_skipped += 1;
                        continue;
                    }
                    Some(_) => true,
                    None => false,
                };
                let text = unit.index_text();
                to_embed.push((unit, hash, text, is_update));
            }

            let to_delete: Vec<String> = existing
                .keys()
                .filter(|uid| !incoming_ids.contains(*uid))
                .cloned()
                .collect();

            if to_embed.is_empty() && to_delete.is_empty() {
                docs_done += 1;
                if docs_done % 50 == 0 || docs_done == docs_total {
                    progress.emit(
                        "index_progress",
                        "index",
                        STATE_PROGRESS,
                        json!({
                            "docs_done": docs_done,
                            "docs_total": docs_total,
                            "units_inserted": stats.units_inserted,
                            "units_updated": stats.units_updated,
                            "units_skipped": stats.units_skipped,
                            "units_removed": stats.units_removed,
                        }),
                    );
                }
                continue;
            }

            // Encode outside the write transaction so WAL lock duration is minimal.
            let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(to_embed.len());
            for chunk in to_embed.chunks(eff_batch) {
                if cancel_flag.load(Ordering::SeqCst) {
                    return Err(EmbedError::Cancelled);
                }
                let refs: Vec<&str> = chunk.iter().map(|(_, _, t, _)| t.as_str()).collect();
                let encoded = provider.encode_batch(&refs)?;
                if encoded.len() != chunk.len() {
                    return Err(EmbedError::Provider(format!(
                        "Provider returned {} vectors for {} texts",
                        encoded.len(),
                        chunk.len()
                    )));
                }
                for vec in &encoded {
                    if !vec.is_empty() {
                        stats.dimension = vec.len();
                    }
                }
                vectors.extend(encoded);
            }

            // Atomic per-doc SQLite WAL commit.
            let tx = self.conn.transaction()?;
            if !to_delete.is_empty() {
                let mut del = tx.prepare_cached("DELETE FROM units WHERE unit_id = ?1")?;
                for uid in &to_delete {
                    del.execute([uid])?;
                    stats.units_removed += 1;
                }
                doc_changed = true;
            }

            if !to_embed.is_empty() {
                let mut upsert = tx.prepare_cached(
                    "INSERT INTO units (
                        unit_id, doc_id, kind, section_path, page, block_id,
                        text, fts_text, metadata_json, content_hash, vector, dim
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                    ON CONFLICT(unit_id) DO UPDATE SET
                        doc_id = excluded.doc_id,
                        kind = excluded.kind,
                        section_path = excluded.section_path,
                        page = excluded.page,
                        block_id = excluded.block_id,
                        text = excluded.text,
                        fts_text = excluded.fts_text,
                        metadata_json = excluded.metadata_json,
                        content_hash = excluded.content_hash,
                        vector = excluded.vector,
                        dim = excluded.dim",
                )?;
                for ((unit, hash, text, is_update), vec) in to_embed.into_iter().zip(vectors) {
                    let fts_text = augment_text_for_fts(&text);
                    let meta_json = serde_json::to_string(&unit.metadata)?;
                    let dim = vec.len() as i64;
                    let blob = if dim > 0 {
                        Some(encode_f32_blob(&vec))
                    } else {
                        None
                    };
                    upsert.execute(params![
                        unit.unit_id,
                        unit.doc_id,
                        unit.unit_kind().as_str(),
                        unit.section_path,
                        unit.page,
                        unit.block_id,
                        text,
                        fts_text,
                        meta_json,
                        hash,
                        blob,
                        dim,
                    ])?;
                    if is_update {
                        stats.units_updated += 1;
                    } else {
                        stats.units_inserted += 1;
                    }
                }
                doc_changed = true;
            }
            tx.commit()?;

            if doc_changed {
                stats.docs_updated += 1;
            }
            docs_done += 1;
            if docs_done % 50 == 0 || docs_done == docs_total {
                progress.emit(
                    "index_progress",
                    "index",
                    STATE_PROGRESS,
                    json!({
                        "docs_done": docs_done,
                        "docs_total": docs_total,
                        "units_inserted": stats.units_inserted,
                        "units_updated": stats.units_updated,
                        "units_skipped": stats.units_skipped,
                        "units_removed": stats.units_removed,
                    }),
                );
            }
        }

        self.set_meta("provider", &provider_id)?;
        self.set_meta("model", &model_name)?;
        self.set_meta("embed_identity", &identity)?;
        self.set_meta("dimension", &stats.dimension.to_string())?;

        progress.emit(
            "index_progress",
            "index",
            STATE_DONE,
            json!({
                "docs_total": stats.docs_total,
                "docs_updated": stats.docs_updated,
                "units_inserted": stats.units_inserted,
                "units_updated": stats.units_updated,
                "units_skipped": stats.units_skipped,
                "units_removed": stats.units_removed,
                "dimension": stats.dimension,
            }),
        );
        Ok(stats)
    }

    /// Execute BM25, Vector, or full-union Hybrid (`BM25 ∪ Vector` via RRF) search.
    pub fn search(
        &self,
        req: &SearchQuery,
        provider: Option<&dyn EmbeddingProvider>,
        reranker: Option<&dyn Reranker>,
    ) -> EmbedResult<(Vec<SearchHit>, Vec<String>, SearchMode)> {
        let query_text = req.query.trim();
        if query_text.is_empty() || req.limit == 0 {
            return Ok((Vec::new(), Vec::new(), req.mode));
        }

        let variants = if req.rewrite {
            expand_query(query_text)
        } else {
            vec![query_text.to_string()]
        };

        let has_vectors = self.count_vectors()? > 0;
        let effective_mode = match req.mode {
            SearchMode::Hybrid if !has_vectors || provider.is_none() => SearchMode::Bm25,
            other => other,
        };

        let recall_k = (req.offset + req.limit).saturating_mul(6).clamp(40, 400);

        let bm25_hits = if matches!(effective_mode, SearchMode::Bm25 | SearchMode::Hybrid) {
            self.bm25_search(
                &variants,
                req.doc_id.as_deref(),
                req.kind.as_deref(),
                recall_k,
            )?
        } else {
            Vec::new()
        };

        let (body_vec_hits, object_vec_hits) =
            if matches!(effective_mode, SearchMode::Vector | SearchMode::Hybrid) {
                if let Some(prov) = provider {
                    let qvec = self.encode_query_variants(&variants, prov)?;
                    if !qvec.is_empty() {
                        match req.kind.as_deref() {
                            Some("body") => (
                                self.vector_search(
                                    &qvec,
                                    req.doc_id.as_deref(),
                                    Some("body"),
                                    recall_k,
                                )?,
                                Vec::new(),
                            ),
                            Some("object") => (
                                Vec::new(),
                                self.vector_search(
                                    &qvec,
                                    req.doc_id.as_deref(),
                                    Some("object"),
                                    recall_k,
                                )?,
                            ),
                            _ => {
                                self.vector_search_split(&qvec, req.doc_id.as_deref(), recall_k)?
                            }
                        }
                    } else {
                        (Vec::new(), Vec::new())
                    }
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            };

        let policy = RetrievalPolicy {
            max_per_doc: if req.doc_id.is_some() {
                None
            } else {
                req.max_per_doc.or(Some(2))
            },
            ..Default::default()
        };
        let hits = fuse_and_rank(
            query_text,
            CandidateChannels {
                bm25_hits,
                body_vec_hits,
                object_vec_hits,
            },
            &policy,
            req.limit,
            req.offset,
            reranker,
        );
        Ok((hits, variants, effective_mode))
    }

    fn encode_query_variants(
        &self,
        variants: &[String],
        provider: &dyn EmbeddingProvider,
    ) -> EmbedResult<Vec<f32>> {
        if variants.len() == 1 {
            return provider.encode_one(&variants[0]);
        }
        let refs: Vec<&str> = variants.iter().map(String::as_str).collect();
        let vecs = provider.encode_batch(&refs)?;
        let Some(first) = vecs.first() else {
            return Ok(Vec::new());
        };
        let dim = first.len();
        let mut pooled = vec![0.0f32; dim];
        // Weight original query slightly higher than expanded variants.
        for (idx, v) in vecs.iter().enumerate() {
            if v.len() != dim {
                continue;
            }
            let w = if idx == 0 { 1.5f32 } else { 1.0f32 };
            for i in 0..dim {
                pooled[i] += v[i] * w;
            }
        }
        l2_normalize(&mut pooled);
        Ok(pooled)
    }

    fn bm25_search(
        &self,
        variants: &[String],
        doc_id: Option<&str>,
        kind: Option<&str>,
        limit: usize,
    ) -> EmbedResult<Vec<SearchHit>> {
        let Some(fts_query) = build_fts_query(variants) else {
            return Ok(Vec::new());
        };
        let mut sql = String::from(
            "SELECT u.doc_id, u.unit_id, u.kind, u.section_path, u.page, u.block_id,
                    u.text, u.metadata_json, bm25(units_fts) AS rank_score
             FROM units_fts
             JOIN units u ON u.rowid = units_fts.rowid
             WHERE units_fts MATCH ?1",
        );
        let mut binds: Vec<rusqlite::types::Value> = vec![fts_query.into()];
        if let Some(d) = doc_id {
            sql.push_str(&format!(" AND u.doc_id = ?{}", binds.len() + 1));
            binds.push(d.to_string().into());
        }
        if let Some(k) = kind {
            sql.push_str(&format!(" AND u.kind = ?{}", binds.len() + 1));
            binds.push(k.to_string().into());
        }
        sql.push_str(&format!(
            " ORDER BY rank_score ASC, u.unit_id ASC LIMIT ?{}",
            binds.len() + 1
        ));
        binds.push((limit as i64).into());

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(binds), |r| {
            let meta_raw: String = r.get(7)?;
            let metadata: Value = serde_json::from_str(&meta_raw).unwrap_or(Value::Null);
            let raw_bm25: f64 = r.get(8)?;
            // SQLite bm25() is lower-is-better (negative). Map smoothly to (0, 1].
            let mag = (-raw_bm25).max(0.0) as f32;
            let norm = mag / (mag + 4.0);
            Ok(SearchHit {
                doc_id: r.get(0)?,
                unit_id: r.get(1)?,
                kind: r.get(2)?,
                section_path: r.get(3)?,
                page: r.get(4)?,
                block_id: r.get(5)?,
                text: r.get(6)?,
                score: 0.0,
                evidence_confidence: 0.0,
                rrf_score: 0.0,
                bm25_score: (norm * 10_000.0).round() / 10_000.0,
                vec_score: 0.0,
                bm25_rank: None,
                body_vec_rank: None,
                object_vec_rank: None,
                channels: Vec::new(),
                query_intent: String::new(),
                metadata,
            })
        })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Zero-copy single-pass vector scan across both `body` and `object` units.
    fn vector_search_split(
        &self,
        qvec: &[f32],
        doc_id: Option<&str>,
        limit: usize,
    ) -> EmbedResult<(Vec<SearchHit>, Vec<SearchHit>)> {
        let qdim = qvec.len();
        if qdim == 0 || limit == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut sql = String::from(
            "SELECT rowid, kind, vector FROM units WHERE vector IS NOT NULL AND dim = ?1",
        );
        let mut binds: Vec<rusqlite::types::Value> = vec![(qdim as i64).into()];
        if let Some(d) = doc_id {
            sql.push_str(&format!(" AND doc_id = ?{}", binds.len() + 1));
            binds.push(d.to_string().into());
        }

        let mut body_scores: Vec<(f32, i64)> = Vec::new();
        let mut obj_scores: Vec<(f32, i64)> = Vec::new();
        let mut scratch = vec![0.0f32; qdim];
        let expected_bytes = qdim * 4;
        {
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(binds))?;
            while let Some(r) = rows.next()? {
                let rowid: i64 = r.get(0)?;
                let kind_ref = r.get_ref(1)?.as_str()?;
                let blob = r.get_ref(2)?.as_blob()?;
                if blob.len() != expected_bytes {
                    continue;
                }
                for (dst, chunk) in scratch.iter_mut().zip(blob.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                let sim = dot_f32(qvec, &scratch);
                if sim > 0.0 {
                    if kind_ref == "object" {
                        obj_scores.push((sim, rowid));
                    } else {
                        body_scores.push((sim, rowid));
                    }
                }
            }
        }

        let hydrate = |mut scores: Vec<(f32, i64)>| -> EmbedResult<Vec<SearchHit>> {
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scores.truncate(limit);
            let mut hits = Vec::with_capacity(scores.len());
            let mut fetch = self.conn.prepare_cached(
                "SELECT doc_id, unit_id, kind, section_path, page, block_id, text, metadata_json
                 FROM units WHERE rowid = ?1",
            )?;
            for (sim, rowid) in scores {
                let clamped = sim.clamp(0.0, 1.0);
                let hit = fetch.query_row([rowid], |r| {
                    let meta_raw: String = r.get(7)?;
                    let metadata: Value = serde_json::from_str(&meta_raw).unwrap_or(Value::Null);
                    Ok(SearchHit {
                        doc_id: r.get(0)?,
                        unit_id: r.get(1)?,
                        kind: r.get(2)?,
                        section_path: r.get(3)?,
                        page: r.get(4)?,
                        block_id: r.get(5)?,
                        text: r.get(6)?,
                        score: 0.0,
                        evidence_confidence: 0.0,
                        rrf_score: 0.0,
                        bm25_score: 0.0,
                        vec_score: (clamped * 10_000.0).round() / 10_000.0,
                        bm25_rank: None,
                        body_vec_rank: None,
                        object_vec_rank: None,
                        channels: Vec::new(),
                        query_intent: String::new(),
                        metadata,
                    })
                })?;
                hits.push(hit);
            }
            Ok(hits)
        };

        Ok((hydrate(body_scores)?, hydrate(obj_scores)?))
    }

    /// Zero-copy vector scan filtered by optional `doc_id` and `kind`.
    fn vector_search(
        &self,
        qvec: &[f32],
        doc_id: Option<&str>,
        kind: Option<&str>,
        limit: usize,
    ) -> EmbedResult<Vec<SearchHit>> {
        let qdim = qvec.len();
        if qdim == 0 || limit == 0 {
            return Ok(Vec::new());
        }
        let mut sql =
            String::from("SELECT rowid, vector FROM units WHERE vector IS NOT NULL AND dim = ?1");
        let mut binds: Vec<rusqlite::types::Value> = vec![(qdim as i64).into()];
        if let Some(d) = doc_id {
            sql.push_str(&format!(" AND doc_id = ?{}", binds.len() + 1));
            binds.push(d.to_string().into());
        }
        if let Some(k) = kind {
            sql.push_str(&format!(" AND kind = ?{}", binds.len() + 1));
            binds.push(k.to_string().into());
        }

        let mut scored: Vec<(f32, i64)> = Vec::new();
        let mut scratch = vec![0.0f32; qdim];
        let expected_bytes = qdim * 4;
        {
            let mut stmt = self.conn.prepare_cached(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(binds))?;
            while let Some(r) = rows.next()? {
                let rowid: i64 = r.get(0)?;
                let blob = r.get_ref(1)?.as_blob()?;
                if blob.len() != expected_bytes {
                    continue;
                }
                for (dst, chunk) in scratch.iter_mut().zip(blob.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                let sim = dot_f32(qvec, &scratch);
                if sim > 0.0 {
                    scored.push((sim, rowid));
                }
            }
        }

        if scored.is_empty() {
            return Ok(Vec::new());
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored.truncate(limit);

        let mut hits = Vec::with_capacity(scored.len());
        let mut fetch = self.conn.prepare_cached(
            "SELECT doc_id, unit_id, kind, section_path, page, block_id, text, metadata_json
             FROM units WHERE rowid = ?1",
        )?;
        for (sim, rowid) in scored {
            let clamped = sim.clamp(0.0, 1.0);
            let hit = fetch.query_row([rowid], |r| {
                let meta_raw: String = r.get(7)?;
                let metadata: Value = serde_json::from_str(&meta_raw).unwrap_or(Value::Null);
                Ok(SearchHit {
                    doc_id: r.get(0)?,
                    unit_id: r.get(1)?,
                    kind: r.get(2)?,
                    section_path: r.get(3)?,
                    page: r.get(4)?,
                    block_id: r.get(5)?,
                    text: r.get(6)?,
                    score: 0.0,
                    evidence_confidence: 0.0,
                    rrf_score: 0.0,
                    bm25_score: 0.0,
                    vec_score: (clamped * 10_000.0).round() / 10_000.0,
                    bm25_rank: None,
                    body_vec_rank: None,
                    object_vec_rank: None,
                    channels: Vec::new(),
                    query_intent: String::new(),
                    metadata,
                })
            })?;
            hits.push(hit);
        }
        Ok(hits)
    }

    /// Compute top-K related documents by pooled, L2-normalized document embeddings
    /// with deterministic tie-breaking `(-score, doc_id)`.
    pub fn relations(&self, target_doc_id: &str, limit: usize) -> EmbedResult<Vec<RelationHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut pools: HashMap<String, (Vec<f32>, usize)> = HashMap::new();
        {
            let mut stmt = self.conn.prepare(
                "SELECT doc_id, vector, dim FROM units WHERE vector IS NOT NULL AND dim > 0",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(r) = rows.next()? {
                let doc_id: &str = r.get_ref(0)?.as_str()?;
                let blob = r.get_ref(1)?.as_blob()?;
                let dim: i64 = r.get(2)?;
                if dim <= 0 || blob.len() != (dim as usize) * 4 {
                    continue;
                }
                let du = dim as usize;
                let entry = pools
                    .entry(doc_id.to_string())
                    .or_insert_with(|| (vec![0.0f32; du], 0));
                if entry.0.len() == du {
                    for (dst, chunk) in entry.0.iter_mut().zip(blob.chunks_exact(4)) {
                        *dst += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    }
                    entry.1 += 1;
                }
            }
        }

        let Some((mut target_vec, _)) = pools.remove(target_doc_id) else {
            return Err(EmbedError::NotFound(format!(
                "Document '{target_doc_id}' not found or has no embeddings"
            )));
        };
        l2_normalize(&mut target_vec);

        let mut ranked: Vec<RelationHit> = pools
            .into_iter()
            .filter_map(|(doc_id, (mut vec, unit_count))| {
                if vec.len() != target_vec.len() {
                    return None;
                }
                l2_normalize(&mut vec);
                let score = cosine_f32(&target_vec, &vec);
                Some(RelationHit {
                    doc_id,
                    score: (score * 10_000.0).round() / 10_000.0,
                    unit_count,
                })
            })
            .collect();

        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        ranked.truncate(limit);
        Ok(ranked)
    }
}

/// Fast in-memory vector matrix preloaded from SQLite for ultra-low-latency repeated searches.
pub struct InMemoryVectorIndex {
    dim: usize,
    doc_ids: Vec<String>,
    unit_ids: Vec<String>,
    matrix: Vec<f32>,
}

impl InMemoryVectorIndex {
    pub fn load(store: &IndexStore) -> EmbedResult<Self> {
        let mut dim = 0usize;
        let mut doc_ids = Vec::new();
        let mut unit_ids = Vec::new();
        let mut matrix = Vec::new();
        let mut stmt = store.conn.prepare(
            "SELECT doc_id, unit_id, vector, dim FROM units WHERE vector IS NOT NULL AND dim > 0",
        )?;
        let mut rows = stmt.query([])?;
        while let Some(r) = rows.next()? {
            let d: i64 = r.get(3)?;
            if d <= 0 {
                continue;
            }
            let du = d as usize;
            if dim == 0 {
                dim = du;
            } else if dim != du {
                continue;
            }
            let blob = r.get_ref(2)?.as_blob()?;
            if blob.len() != dim * 4 {
                continue;
            }
            doc_ids.push(r.get(0)?);
            unit_ids.push(r.get(1)?);
            for chunk in blob.chunks_exact(4) {
                matrix.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Ok(Self {
            dim,
            doc_ids,
            unit_ids,
            matrix,
        })
    }

    pub fn len(&self) -> usize {
        self.unit_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.unit_ids.is_empty()
    }

    pub fn top_k(&self, qvec: &[f32], limit: usize) -> Vec<(String, String, f32)> {
        if self.dim == 0 || qvec.len() != self.dim || limit == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(f32, usize)> = if self.unit_ids.len() >= PARALLEL_SCAN_THRESHOLD {
            self.matrix
                .par_chunks_exact(self.dim)
                .enumerate()
                .map(|(i, v)| (dot_f32(qvec, v), i))
                .collect()
        } else {
            self.matrix
                .chunks_exact(self.dim)
                .enumerate()
                .map(|(i, v)| (dot_f32(qvec, v), i))
                .collect()
        };
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| self.unit_ids[a.1].cmp(&self.unit_ids[b.1]))
        });
        scored.truncate(limit);
        scored
            .into_iter()
            .map(|(s, i)| (self.doc_ids[i].clone(), self.unit_ids[i].clone(), s))
            .collect()
    }
}
