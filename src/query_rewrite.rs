//! Query expansion and CJK/English cross-lingual tokenization.
//!
//! Direct port of `paperforge/embedding/query_rewrite.py` preserving the exact
//! unambiguous biomedical abbreviation table and synonym fallback, plus CJK
//! character detection and bigram expansion for SQLite FTS5 BM25 matching.

use std::collections::HashSet;

/// Unambiguous biomedical/clinical abbreviations.
/// Ambiguous acronyms like RCT, ASA, CCI, and RSA are intentionally excluded
/// so they never corrupt cross-specialty queries.
pub const ABBREVIATIONS: &[(&str, &str)] = &[
    ("ACL", "anterior cruciate ligament"),
    ("PCL", "posterior cruciate ligament"),
    ("MCL", "medial collateral ligament"),
    ("LCL", "lateral collateral ligament"),
    ("VTE", "venous thromboembolism"),
    ("DVT", "deep vein thrombosis"),
    ("OA", "osteoarthritis"),
    ("THA", "total hip arthroplasty"),
    ("TKA", "total knee arthroplasty"),
    ("ROM", "range of motion"),
    ("BMI", "body mass index"),
    ("NSAID", "nonsteroidal anti-inflammatory drug"),
    ("TSA", "total shoulder arthroplasty"),
    ("ORIF", "open reduction internal fixation"),
    ("TFCC", "triangular fibrocartilage complex"),
    ("PROM", "patient reported outcome measure"),
    (
        "PROMIS",
        "patient reported outcomes measurement information system",
    ),
];

pub const MEDICAL_SYNONYMS: &[(&str, &[&str])] = &[
    ("knee", &["knee joint", "genu"]),
    ("shoulder", &["glenohumeral joint", "shoulder joint"]),
    ("hip", &["hip joint", "acetabulofemoral joint"]),
    ("elbow", &["elbow joint"]),
    ("ankle", &["ankle joint", "talocrural joint"]),
    ("wrist", &["wrist joint", "radiocarpal joint"]),
    ("spine", &["vertebral column", "spinal column"]),
    ("fracture", &["fracture", "break"]),
    ("repair", &["repair", "reconstruction", "fixation"]),
    ("replacement", &["arthroplasty", "replacement"]),
    (
        "complication",
        &["complication", "adverse event", "comorbidity"],
    ),
    ("pain", &["pain", "analgesia", "pain management"]),
];

/// Returns true for CJK Unified Ideographs, Hiragana, Katakana, and Hangul syllables.
#[inline]
pub fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x3040..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

#[inline]
pub fn has_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_char)
}

/// Case-insensitive whole-word replacement (`\bTERM\b`).
fn replace_whole_word(text: &str, needle: &str, replacement: &str) -> (String, bool) {
    let lower_text = text.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    if lower_needle.is_empty() || !lower_text.contains(&lower_needle) {
        return (text.to_string(), false);
    }

    let bytes = text.as_bytes();
    let mut result = String::with_capacity(text.len() + replacement.len());
    let mut changed = false;
    let mut idx = 0;

    while idx < text.len() {
        let rem_lower = &text[idx..];
        let rem_chars_len = lower_needle.len();
        if rem_lower.len() >= rem_chars_len
            && rem_lower
                .get(..rem_chars_len)
                .is_some_and(|s| s.eq_ignore_ascii_case(needle))
        {
            let prev_is_word =
                idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_');
            let next_idx = idx + rem_chars_len;
            let next_is_word = next_idx < bytes.len()
                && (bytes[next_idx].is_ascii_alphanumeric() || bytes[next_idx] == b'_');
            if !prev_is_word && !next_is_word {
                result.push_str(replacement);
                idx = next_idx;
                changed = true;
                continue;
            }
        }
        if let Some(ch) = text[idx..].chars().next() {
            result.push(ch);
            idx += ch.len_utf8();
        } else {
            break;
        }
    }

    (result, changed)
}

/// Expand query using unambiguous medical abbreviations, falling back to synonyms
/// when no abbreviation matches. Original query is always first.
pub fn expand_query(query: &str) -> Vec<String> {
    let mut variants = vec![query.to_string()];
    let mut seen = HashSet::new();

    for &(abbr, full) in ABBREVIATIONS {
        let (candidate, matched) = replace_whole_word(query, abbr, full);
        if matched && candidate != query && seen.insert(candidate.clone()) {
            variants.push(candidate);
        }
    }

    if variants.len() == 1 {
        for &(term, synonyms) in MEDICAL_SYNONYMS {
            let (_, matched) = replace_whole_word(query, term, term);
            if matched {
                for &syn in synonyms {
                    let (candidate, _) = replace_whole_word(query, term, syn);
                    if candidate != query && seen.insert(candidate.clone()) {
                        variants.push(candidate);
                    }
                }
                break; // One synonym expansion group matches query_rewrite.py
            }
        }
    }

    variants
}

/// Extract CJK-augmented index tokens (preserves English words and emits overlapping
/// CJK bigrams plus unigrams so SQLite FTS5 `unicode61` retrieves Chinese/Japanese/Korean text).
pub fn augment_text_for_fts(text: &str) -> String {
    if !has_cjk(text) {
        return text.to_string();
    }
    let mut extra = Vec::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_run = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        if run.len() == 1 {
            out.push(run[0].to_string());
        } else {
            for win in run.windows(2) {
                let mut bg = String::with_capacity(win[0].len_utf8() + win[1].len_utf8());
                bg.push(win[0]);
                bg.push(win[1]);
                out.push(bg);
            }
        }
        run.clear();
    };

    for ch in text.chars() {
        if is_cjk_char(ch) {
            cjk_run.push(ch);
        } else {
            flush_run(&mut cjk_run, &mut extra);
        }
    }
    flush_run(&mut cjk_run, &mut extra);

    if extra.is_empty() {
        text.to_string()
    } else {
        format!("{text} {}", extra.join(" "))
    }
}

/// Tokenize a query into clean FTS5 search terms (English words + CJK bigrams/unigrams).
pub fn tokenize_for_fts(query: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    let mut word = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_word = |buf: &mut String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if !buf.is_empty() {
            let tok = buf.to_lowercase();
            buf.clear();
            if (tok.len() >= 2 || tok.chars().all(|c| c.is_ascii_digit()))
                && seen.insert(tok.clone())
            {
                out.push(tok);
            }
        }
    };

    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if run.is_empty() {
            return;
        }
        if run.len() == 1 {
            let s = run[0].to_string();
            if seen.insert(s.clone()) {
                out.push(s);
            }
        } else {
            for win in run.windows(2) {
                let mut bg = String::with_capacity(win[0].len_utf8() + win[1].len_utf8());
                bg.push(win[0]);
                bg.push(win[1]);
                if seen.insert(bg.clone()) {
                    out.push(bg);
                }
            }
        }
        run.clear();
    };

    for ch in query.chars() {
        if is_cjk_char(ch) {
            flush_word(&mut word, &mut tokens, &mut seen);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            flush_cjk(&mut cjk_run, &mut tokens, &mut seen);
            word.push(ch);
        } else {
            flush_word(&mut word, &mut tokens, &mut seen);
            flush_cjk(&mut cjk_run, &mut tokens, &mut seen);
        }
    }
    flush_word(&mut word, &mut tokens, &mut seen);
    flush_cjk(&mut cjk_run, &mut tokens, &mut seen);

    tokens
}

/// Build a safe SQLite FTS5 `OR` query string across one or more query variants.
pub fn build_fts_query(variants: &[String]) -> Option<String> {
    let mut terms = Vec::new();
    let mut seen = HashSet::new();
    for v in variants {
        for tok in tokenize_for_fts(v) {
            let escaped = tok.replace('"', "\"\"");
            if seen.insert(escaped.clone()) {
                terms.push(format!("\"{escaped}\""));
            }
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_unambiguous_abbreviations_and_skips_ambiguous() {
        let v = expand_query("ACL repair outcomes");
        assert_eq!(v[0], "ACL repair outcomes");
        assert!(v
            .iter()
            .any(|s| s == "anterior cruciate ligament repair outcomes"));

        // Ambiguous RCT must not expand globally
        let rct = expand_query("RCT meta-analysis");
        assert_eq!(rct, vec!["RCT meta-analysis"]);
    }

    #[test]
    fn expands_synonyms_only_when_no_abbreviation_matches() {
        let v = expand_query("knee osteoarthritis pain");
        assert_eq!(v[0], "knee osteoarthritis pain");
        assert!(v.iter().any(|s| s.contains("knee joint")));
        assert!(v.iter().any(|s| s.contains("genu")));

        // Abbreviation present -> skips synonym fallback (matches Python behavior)
        let abbr = expand_query("TKA for knee OA");
        assert!(abbr.iter().any(|s| s.contains("total knee arthroplasty")));
        assert!(abbr.iter().any(|s| s.contains("osteoarthritis")));
        assert!(!abbr.iter().any(|s| s.contains("genu")));
    }

    #[test]
    fn cjk_bigrams_built_for_fts5() {
        let aug = augment_text_for_fts("前交叉韧带重建");
        assert!(aug.contains("前交"));
        assert!(aug.contains("交叉"));
        assert!(aug.contains("重建"));
        let q = build_fts_query(&["前交叉韧带".to_string()]).unwrap();
        assert!(q.contains("\"前交\""));
        assert!(q.contains("\"叉韧\""));
    }
}
