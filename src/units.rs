//! Host-agnostic retrieval units, CJK-safe token estimation, and SHA-256 content hashing.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::query_rewrite::is_cjk_char;

/// Target chunk budget matching PaperForge Python `retrieval/units.py`.
pub const DEFAULT_MAX_UNIT_TOKENS: usize = 384;
pub const DEFAULT_OVERLAP_TOKENS: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum UnitKind {
    #[default]
    Body,
    Object,
}

impl UnitKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Body => "body",
            Self::Object => "object",
        }
    }

    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "object" | "figure" | "table" => Self::Object,
            _ => Self::Body,
        }
    }
}

/// Host-agnostic input unit ingested via JSONL by `paperforge-embed index`.
///
/// Accepts PaperForge-embed canonical fields (`doc_id`, `unit_id`, `kind`, `section_path`,
/// `page`, `block_id`, `text`, `metadata`) and seamlessly aliases legacy Python
/// `retrieval/units.py` fields (`paper_id`, `unit_kind`/`object_kind`, `unit_text`,
/// `caption_text`, `nearby_body_text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalUnit {
    #[serde(alias = "paper_id")]
    pub doc_id: String,
    pub unit_id: String,
    #[serde(default, alias = "unit_kind", alias = "source")]
    pub kind: String,
    #[serde(default)]
    pub section_path: String,
    #[serde(default)]
    pub page: Option<i64>,
    #[serde(default)]
    pub block_id: Option<String>,
    #[serde(default, alias = "unit_text", alias = "caption_text")]
    pub text: String,
    #[serde(default)]
    pub nearby_body_text: Option<String>,
    #[serde(default)]
    pub metadata: Value,
}

impl RetrievalUnit {
    pub fn unit_kind(&self) -> UnitKind {
        UnitKind::parse(&self.kind)
    }

    /// Combined indexable text (appending `nearby_body_text` for object units when provided).
    pub fn index_text(&self) -> String {
        let base = self.text.trim();
        if let Some(nearby) = &self.nearby_body_text {
            let nb = nearby.trim();
            if !nb.is_empty() && !base.contains(nb) {
                return if base.is_empty() {
                    nb.to_string()
                } else {
                    format!("{base}\n{nb}")
                };
            }
        }
        base.to_string()
    }

    /// Deterministic SHA-256 over the fields that affect FTS or embedding output.
    pub fn content_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.doc_id.as_bytes());
        h.update([0]);
        h.update(self.unit_kind().as_str().as_bytes());
        h.update([0]);
        h.update(self.section_path.as_bytes());
        h.update([0]);
        h.update(
            self.page
                .map(|p| p.to_string())
                .unwrap_or_default()
                .as_bytes(),
        );
        h.update([0]);
        h.update(self.block_id.as_deref().unwrap_or_default().as_bytes());
        h.update([0]);
        h.update(self.index_text().as_bytes());
        hex::encode(h.finalize())
    }
}

/// Language-aware token estimator ported from `paperforge/retrieval/units.py`.
/// Pure ASCII uses `len / 4`; CJK characters count as `~1.3` tokens each.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let cjk_count = text.chars().filter(|&c| is_cjk_char(c)).count();
    let other_count = text.chars().count() - cjk_count;
    if cjk_count == 0 {
        other_count / 4
    } else {
        (cjk_count as f64 * 1.3 + other_count as f64 / 4.0) as usize
    }
}

/// Compute SHA-256 hex digest of an arbitrary byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_hash_changes_on_text_or_section_edit() {
        let mut u = RetrievalUnit {
            doc_id: "doc1".into(),
            unit_id: "u1".into(),
            kind: "body".into(),
            section_path: "Methods".into(),
            page: Some(2),
            block_id: Some("b4".into()),
            text: "Anterior cruciate ligament reconstruction.".into(),
            nearby_body_text: None,
            metadata: Value::Null,
        };
        let h1 = u.content_hash();
        u.text = "Anterior cruciate ligament repair.".into();
        assert_ne!(h1, u.content_hash());
    }

    #[test]
    fn estimate_tokens_handles_cjk_without_underestimation() {
        assert_eq!(estimate_tokens("abcd efgh"), 2);
        let cjk = "前交叉韧带重建手术临床疗效评价";
        assert!(estimate_tokens(cjk) >= 18);
    }

    #[test]
    fn parses_legacy_python_unit_aliases() {
        let raw = r#"{"paper_id":"P1","unit_id":"P1:body:n1","unit_kind":"body","unit_text":"Hello world"}"#;
        let u: RetrievalUnit = serde_json::from_str(raw).unwrap();
        assert_eq!(u.doc_id, "P1");
        assert_eq!(u.unit_kind(), UnitKind::Body);
        assert_eq!(u.index_text(), "Hello world");
    }
}
