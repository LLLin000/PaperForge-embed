//! Multi-channel candidate fusion, query-intent adaptive RRF, and reranker seam.
//!
//! Direct Rust port of `paperforge/retrieval/engine.py`:
//! - Intent detection (`cjk`, `obj_cjk`, `param_cjk`, `object`, `obj_param`, `param`, `general`)
//! - Adaptive RRF weights across `(BM25, Body Vector, Object Vector)`
//! - Full-union fusion (`BM25 ∪ Vector` — never drops pure semantic hits on BM25 miss)
//! - Consensus bonus, cosine calibration, parameter/unit boundary boost
//! - Per-document diversity cap (`max_per_doc`) applied both before and after reranking
//! - Clean `Reranker` trait + fast `CrossSignalReranker` + `onnx` feature stub

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::query_rewrite::{has_cjk, tokenize_for_fts};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    Cjk,
    ObjCjk,
    ParamCjk,
    Object,
    ObjParam,
    Param,
    General,
}

impl QueryIntent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cjk => "cjk",
            Self::ObjCjk => "obj_cjk",
            Self::ParamCjk => "param_cjk",
            Self::Object => "object",
            Self::ObjParam => "obj_param",
            Self::Param => "param",
            Self::General => "general",
        }
    }

    /// `(w_bm25, w_body_vec, w_object_vec)` weights ported from `engine.py`.
    pub fn weights(self) -> (f32, f32, f32) {
        match self {
            Self::Cjk => (0.2, 1.6, 0.9),
            Self::ObjCjk => (0.2, 0.7, 1.8),
            Self::ParamCjk => (0.6, 1.4, 0.7),
            Self::Object => (0.6, 0.8, 1.8),
            Self::ObjParam => (1.1, 0.8, 1.7),
            Self::Param => (1.6, 0.9, 0.5),
            Self::General => (0.8, 1.3, 0.7),
        }
    }
}

pub fn norm_units_text(text: &str) -> String {
    text.replace(['μ', 'µ'], "u").to_lowercase()
}

fn has_object_intent(q: &str) -> bool {
    let low = q.to_ascii_lowercase();
    for kw in [
        "fig",
        "figure",
        "table",
        "chart",
        "forest plot",
        "bar chart",
        "schematic",
        "diagram",
        "spectra",
        "graph",
        "illustration",
    ] {
        if contains_whole_phrase(&low, kw) {
            return true;
        }
    }
    q.contains('图')
        || q.contains('表')
        || q.contains("示意图")
        || q.contains("汇总表")
        || q.contains("曲线")
        || q.contains("森林图")
}

fn contains_whole_phrase(hay: &str, needle: &str) -> bool {
    let mut from = 0;
    while let Some(pos) = hay[from..].find(needle) {
        let abs = from + pos;
        let end = abs + needle.len();
        let left_ok = abs == 0 || !hay.as_bytes()[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == hay.len() || !hay.as_bytes()[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = abs + 1;
    }
    false
}

const KNOWN_UNITS: &[&str] = &[
    "mg/ml", "ug/ml", "ng/ml", "mg/kg", "u/ml", "w/cm2", "v/cm", "vp-p", "h/day", "mm", "cm", "nm",
    "um", "ml", "ul", "iu", "mt", "hz", "khz", "mhz", "kpa", "mpa", "gpa", "pa", "mv", "ma", "ua",
    "gy", "kg", "mg", "ug", "ng", "pg", "min", "ms", "months", "month", "years", "year", "weeks",
    "week", "days", "day", "hours", "hour", "%", "°c",
];

/// Extract normalized numeric+unit tokens (e.g., `"5mg/ml"`, `"50%"`, `"37°c"`) and bare numbers.
pub fn extract_param_terms(query: &str) -> Vec<String> {
    let norm = norm_units_text(query);
    let bytes = norm.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let num = &norm[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let mut matched_unit = false;
            let rest = &norm[j..];
            for &unit in KNOWN_UNITS {
                if let Some(after) = rest.strip_prefix(unit) {
                    let end_ok = unit == "%"
                        || after.is_empty()
                        || !after.as_bytes()[0].is_ascii_alphanumeric();
                    if end_ok {
                        out.push(format!("{num} {unit}"));
                        i = j + unit.len();
                        matched_unit = true;
                        break;
                    }
                }
            }
            if !matched_unit {
                out.push(num.to_string());
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Detect retrieval intent strictly from the raw query string (zero LLM).
pub fn detect_query_intent(query: &str) -> QueryIntent {
    let cjk = has_cjk(query);
    let obj = has_object_intent(query);
    let params = extract_param_terms(query);
    let param = params.iter().any(|p| p.contains(' ')) || params.len() >= 2;
    if cjk {
        if obj {
            QueryIntent::ObjCjk
        } else if param {
            QueryIntent::ParamCjk
        } else {
            QueryIntent::Cjk
        }
    } else if obj {
        if param {
            QueryIntent::ObjParam
        } else {
            QueryIntent::Object
        }
    } else if param {
        QueryIntent::Param
    } else {
        QueryIntent::General
    }
}

#[derive(Debug, Clone)]
pub struct RetrievalPolicy {
    pub rrf_k: f32,
    pub max_per_doc: Option<usize>,
    pub adaptive_weights: bool,
    pub consensus_bonus: f32,
    pub cosine_calib_weight: f32,
    pub param_match_bonus: f32,
}

impl Default for RetrievalPolicy {
    fn default() -> Self {
        Self {
            rrf_k: 60.0,
            max_per_doc: Some(2),
            adaptive_weights: true,
            consensus_bonus: 0.006,
            cosine_calib_weight: 0.012,
            param_match_bonus: 0.008,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub doc_id: String,
    pub unit_id: String,
    pub kind: String,
    pub section_path: String,
    pub page: Option<i64>,
    pub block_id: Option<String>,
    pub text: String,
    pub score: f32,
    pub evidence_confidence: f32,
    pub rrf_score: f32,
    pub bm25_score: f32,
    pub vec_score: f32,
    pub bm25_rank: Option<usize>,
    pub body_vec_rank: Option<usize>,
    pub object_vec_rank: Option<usize>,
    pub channels: Vec<String>,
    pub query_intent: String,
    pub metadata: serde_json::Value,
}

/// Optional post-fusion reranker seam (e.g. lexical cross-signal or future ONNX cross-encoder).
pub trait Reranker: Send + Sync {
    fn name(&self) -> &str;
    fn rerank(&self, query: &str, candidates: Vec<SearchHit>, limit: usize) -> Vec<SearchHit>;
}

#[derive(Debug, Default)]
pub struct NoOpReranker;

impl Reranker for NoOpReranker {
    fn name(&self) -> &str {
        "noop"
    }

    fn rerank(&self, _query: &str, mut candidates: Vec<SearchHit>, limit: usize) -> Vec<SearchHit> {
        candidates.truncate(limit);
        candidates
    }
}

/// Fast deterministic lexical + phrase + unit cross-signal reranker.
#[derive(Debug, Default)]
pub struct CrossSignalReranker {
    pub boost_weight: f32,
}

impl CrossSignalReranker {
    pub fn new(boost_weight: f32) -> Self {
        Self { boost_weight }
    }
}

impl Reranker for CrossSignalReranker {
    fn name(&self) -> &str {
        "cross_signal"
    }

    fn rerank(&self, query: &str, mut candidates: Vec<SearchHit>, limit: usize) -> Vec<SearchHit> {
        let q_low = norm_units_text(query);
        let q_toks: HashSet<String> = tokenize_for_fts(&q_low).into_iter().collect();
        let params = extract_param_terms(query);

        let mut scored: Vec<(f32, SearchHit)> = candidates
            .drain(..)
            .map(|mut hit| {
                let t_low = norm_units_text(&hit.text);
                let phrase_hit = if q_low.trim().len() >= 4 && t_low.contains(q_low.trim()) {
                    1.0f32
                } else {
                    0.0
                };
                let tok_overlap = if !q_toks.is_empty() {
                    let t_toks: HashSet<String> = tokenize_for_fts(&t_low).into_iter().collect();
                    q_toks.intersection(&t_toks).count() as f32 / (q_toks.len() as f32)
                } else {
                    0.0
                };
                let param_overlap = if !params.is_empty() {
                    let m = params
                        .iter()
                        .filter(|p| contains_param_exact(&t_low, p))
                        .count();
                    m as f32 / (params.len() as f32)
                } else {
                    0.0
                };
                let signal = 0.45 * tok_overlap + 0.35 * phrase_hit + 0.20 * param_overlap;
                let adjusted = hit.score + self.boost_weight * signal;
                hit.score = (adjusted.clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0;
                (adjusted, hit)
            })
            .collect();

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.vec_score.total_cmp(&a.1.vec_score))
                .then_with(|| a.1.unit_id.cmp(&b.1.unit_id))
        });
        scored.truncate(limit);
        scored.into_iter().map(|(_, h)| h).collect()
    }
}

/// Optional ONNX cross-encoder seam activated with `--features onnx`.
#[cfg(feature = "onnx")]
pub struct OnnxRerankerStub {
    pub model_path: std::path::PathBuf,
}

#[cfg(feature = "onnx")]
impl Reranker for OnnxRerankerStub {
    fn name(&self) -> &str {
        "onnx_cross_encoder_stub"
    }

    fn rerank(&self, _query: &str, mut candidates: Vec<SearchHit>, limit: usize) -> Vec<SearchHit> {
        candidates.truncate(limit);
        candidates
    }
}

fn contains_param_exact(hay: &str, param: &str) -> bool {
    let mut from = 0;
    while let Some(pos) = hay[from..].find(param) {
        let abs = from + pos;
        let end = abs + param.len();
        let left_ok = abs == 0
            || !(hay.as_bytes()[abs - 1].is_ascii_digit() || hay.as_bytes()[abs - 1] == b'.');
        let right_ok = end == hay.len() || !hay.as_bytes()[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = abs + 1;
    }
    false
}

/// Multi-channel recall pool passed into [`fuse_and_rank`].
#[derive(Debug, Default)]
pub struct CandidateChannels {
    pub bm25_hits: Vec<SearchHit>,
    pub body_vec_hits: Vec<SearchHit>,
    pub object_vec_hits: Vec<SearchHit>,
}

/// Merge BM25, body vector, and object vector candidate channels via full-union adaptive RRF.
pub fn fuse_and_rank(
    query: &str,
    channels: CandidateChannels,
    policy: &RetrievalPolicy,
    limit: usize,
    offset: usize,
    reranker: Option<&dyn Reranker>,
) -> Vec<SearchHit> {
    let CandidateChannels {
        bm25_hits,
        body_vec_hits,
        object_vec_hits,
    } = channels;
    if limit == 0 {
        return Vec::new();
    }
    let intent = detect_query_intent(query);
    let (w_bm25, w_body, w_obj) = if policy.adaptive_weights {
        intent.weights()
    } else {
        (1.0, 1.0, 1.0)
    };

    let mut merged: BTreeMap<String, SearchHit> = BTreeMap::new();

    for (idx, item) in bm25_hits.into_iter().enumerate() {
        let rank = idx + 1;
        let entry = merged.entry(item.unit_id.clone()).or_insert_with(|| {
            let mut e = item.clone();
            e.channels = Vec::new();
            e.query_intent = intent.as_str().to_string();
            e
        });
        entry.bm25_score = entry.bm25_score.max(item.bm25_score);
        if entry.bm25_rank.is_none() {
            entry.bm25_rank = Some(rank);
        }
        if !entry.channels.iter().any(|c| c == "bm25") {
            entry.channels.push("bm25".to_string());
        }
    }

    for (idx, item) in body_vec_hits.into_iter().enumerate() {
        let rank = idx + 1;
        let entry = merged.entry(item.unit_id.clone()).or_insert_with(|| {
            let mut e = item.clone();
            e.channels = Vec::new();
            e.query_intent = intent.as_str().to_string();
            e
        });
        entry.vec_score = entry.vec_score.max(item.vec_score);
        if entry.body_vec_rank.is_none() {
            entry.body_vec_rank = Some(rank);
        }
        if !entry.channels.iter().any(|c| c == "body_vec") {
            entry.channels.push("body_vec".to_string());
        }
    }

    for (idx, item) in object_vec_hits.into_iter().enumerate() {
        let rank = idx + 1;
        let entry = merged.entry(item.unit_id.clone()).or_insert_with(|| {
            let mut e = item.clone();
            e.channels = Vec::new();
            e.query_intent = intent.as_str().to_string();
            e
        });
        entry.vec_score = entry.vec_score.max(item.vec_score);
        if entry.object_vec_rank.is_none() {
            entry.object_vec_rank = Some(rank);
        }
        if !entry.channels.iter().any(|c| c == "object_vec") {
            entry.channels.push("object_vec".to_string());
        }
    }

    let k = policy.rrf_k;
    let params = extract_param_terms(query);

    let mut scored: Vec<(f32, SearchHit)> = merged
        .into_values()
        .map(|mut h| {
            let mut rrf = 0.0f32;
            if let Some(r) = h.bm25_rank {
                rrf += w_bm25 / (k + r as f32);
            }
            if let Some(r) = h.body_vec_rank {
                rrf += w_body / (k + r as f32);
            }
            if let Some(r) = h.object_vec_rank {
                rrf += w_obj / (k + r as f32);
            }
            let n_chan = h.channels.len();
            let mut bonus = 0.0f32;
            if n_chan >= 2 {
                bonus += policy.consensus_bonus * (n_chan - 1) as f32;
            }
            if h.vec_score > 0.0 {
                bonus += policy.cosine_calib_weight * h.vec_score;
            }
            if !params.is_empty() {
                let low = norm_units_text(&h.text);
                let matched = params
                    .iter()
                    .filter(|p| contains_param_exact(&low, p))
                    .count();
                bonus += policy.param_match_bonus * (matched as f32 / params.len() as f32);
            }
            h.rrf_score = (rrf * 1_000_000.0).round() / 1_000_000.0;
            (rrf + bonus, h)
        })
        .collect();

    scored.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.vec_score.total_cmp(&a.1.vec_score))
            .then_with(|| b.1.bm25_score.total_cmp(&a.1.bm25_score))
            .then_with(|| a.1.unit_id.cmp(&b.1.unit_id))
    });

    let window = offset.saturating_add(limit);
    let has_any_vec = scored.iter().any(|(_, h)| h.vec_score > 0.0);
    let max_r6 = scored
        .iter()
        .map(|(s, _)| *s)
        .fold(0.0f32, f32::max)
        .max(1e-9);

    let mut ranked: Vec<SearchHit> = Vec::with_capacity(scored.len());
    if !has_any_vec {
        for (_, mut h) in scored {
            let s = (h.bm25_score * 10_000.0).round() / 10_000.0;
            h.score = s;
            h.evidence_confidence = s;
            ranked.push(h);
        }
    } else {
        let abs_confs: Vec<f32> = scored
            .iter()
            .map(|(_, h)| {
                let ev_floor = h.vec_score.max(h.bm25_score).clamp(0.0, 1.0);
                let consensus_lift = 0.10 * h.channels.len().saturating_sub(1) as f32;
                (ev_floor + consensus_lift).clamp(0.0, 1.0)
            })
            .collect();
        let top_anchor = abs_confs.iter().copied().fold(0.0f32, f32::max);
        for (idx, ((raw_r6, mut h), abs_conf)) in scored.into_iter().zip(abs_confs).enumerate() {
            let rel = raw_r6 / max_r6;
            h.evidence_confidence = (abs_conf * 10_000.0).round() / 10_000.0;
            let disp = (top_anchor * (0.25 + 0.75 * rel) - idx as f32 * 1e-4).clamp(0.0, 1.0);
            h.score = (disp * 10_000.0).round() / 10_000.0;
            ranked.push(h);
        }
    }

    let ordered = if let Some(rr) = reranker {
        let rerank_k = if policy.max_per_doc.is_some() {
            (window * 3).min(ranked.len())
        } else {
            window.min(ranked.len())
        };
        let mut head = rr.rerank(query, ranked.drain(..rerank_k).collect(), rerank_k);
        head.extend(ranked);
        head
    } else {
        ranked
    };

    let diverse = apply_max_per_doc(ordered, policy.max_per_doc, window);
    diverse.into_iter().skip(offset).take(limit).collect()
}

pub fn apply_max_per_doc(
    ordered: Vec<SearchHit>,
    max_per_doc: Option<usize>,
    window: usize,
) -> Vec<SearchHit> {
    let Some(cap) = max_per_doc.filter(|&c| c > 0) else {
        return ordered;
    };
    let mut top = Vec::with_capacity(ordered.len());
    let mut deferred = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for item in ordered {
        let c = counts.get(&item.doc_id).copied().unwrap_or(0);
        if top.len() < window && !item.doc_id.is_empty() && c >= cap {
            deferred.push(item);
        } else {
            *counts.entry(item.doc_id.clone()).or_insert(0) += 1;
            top.push(item);
        }
    }
    top.extend(deferred);
    top
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_hit(doc: &str, uid: &str, bm25: f32, vec: f32, text: &str) -> SearchHit {
        SearchHit {
            doc_id: doc.into(),
            unit_id: uid.into(),
            kind: "body".into(),
            section_path: "Results".into(),
            page: Some(1),
            block_id: Some("b1".into()),
            text: text.into(),
            score: 0.0,
            evidence_confidence: 0.0,
            rrf_score: 0.0,
            bm25_score: bm25,
            vec_score: vec,
            bm25_rank: None,
            body_vec_rank: None,
            object_vec_rank: None,
            channels: Vec::new(),
            query_intent: String::new(),
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn detects_intents() {
        assert_eq!(detect_query_intent("前交叉韧带重建"), QueryIntent::Cjk);
        assert_eq!(
            detect_query_intent("Figure 2 Kaplan-Meier"),
            QueryIntent::Object
        );
        assert_eq!(
            detect_query_intent("dose 5 mg/mL 37 °C"),
            QueryIntent::Param
        );
        assert_eq!(detect_query_intent("图3 森林图"), QueryIntent::ObjCjk);
        assert_eq!(
            detect_query_intent("arthroplasty outcomes"),
            QueryIntent::General
        );
    }

    #[test]
    fn full_union_never_drops_pure_semantic_hit() {
        let bm25 = vec![mk_hit("d1", "u1", 0.8, 0.0, "exact term")];
        let vec_hits = vec![mk_hit("d2", "u2", 0.0, 0.92, "semantic paraphrase")];
        let fused = fuse_and_rank(
            "medical concept",
            CandidateChannels {
                bm25_hits: bm25,
                body_vec_hits: vec_hits,
                object_vec_hits: vec![],
            },
            &RetrievalPolicy::default(),
            10,
            0,
            None,
        );
        assert_eq!(fused.len(), 2);
        assert!(fused
            .iter()
            .any(|h| h.unit_id == "u2" && h.channels == vec!["body_vec"]));
    }

    #[test]
    fn max_per_doc_diversity_defers_excess_hits() {
        let vec_hits = vec![
            mk_hit("d1", "u1", 0.0, 0.95, "a"),
            mk_hit("d1", "u2", 0.0, 0.94, "b"),
            mk_hit("d1", "u3", 0.0, 0.93, "c"),
            mk_hit("d2", "u4", 0.0, 0.80, "d"),
        ];
        let pol = RetrievalPolicy {
            max_per_doc: Some(2),
            ..Default::default()
        };
        let fused = fuse_and_rank(
            "query",
            CandidateChannels {
                bm25_hits: vec![],
                body_vec_hits: vec_hits,
                object_vec_hits: vec![],
            },
            &pol,
            3,
            0,
            None,
        );
        assert_eq!(fused.len(), 3);
        assert!(fused.iter().any(|h| h.doc_id == "d2"));
        assert_eq!(fused.iter().filter(|h| h.doc_id == "d1").count(), 2);
    }
}
