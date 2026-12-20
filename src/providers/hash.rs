//! Zero-download deterministic signed feature-hashing embedding provider.
//!
//! Uses word tokens, ASCII character trigrams, and CJK unigrams/bigrams mapped
//! via FNV-1a signed hashing into an L2-normalized dense `f32` vector. Ideal for
//! offline zero-model fallback, deterministic CI tests, and sub-microsecond encoding.

use rayon::prelude::*;

use crate::error::EmbedResult;
use crate::providers::{l2_normalize, EmbeddingProvider};
use crate::query_rewrite::is_cjk_char;

pub const DEFAULT_HASH_DIM: usize = 256;

#[derive(Debug, Clone)]
pub struct DeterministicHashProvider {
    dim: usize,
    model_id: String,
}

impl DeterministicHashProvider {
    pub fn new(dim: usize) -> Self {
        let eff_dim = if dim == 0 { DEFAULT_HASH_DIM } else { dim };
        Self {
            dim: eff_dim,
            model_id: format!("pf-hash-{eff_dim}"),
        }
    }

    #[inline]
    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    #[inline]
    fn add_feature(&self, out: &mut [f32], feat: &[u8], weight: f32) {
        let h = Self::fnv1a_64(feat);
        let idx = (h as usize) % self.dim;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        out[idx] += sign * weight;
    }

    pub fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        if text.is_empty() {
            return out;
        }
        let lower = text.to_lowercase();
        let mut word = String::new();
        let mut cjk_run: Vec<char> = Vec::new();

        let flush_word = |buf: &mut String, out: &mut [f32]| {
            if buf.is_empty() {
                return;
            }
            // Full word feature (highest weight)
            self.add_feature(out, buf.as_bytes(), 2.0);
            // Character trigrams for morphological robustness (repair/repaired, fracture/fractures)
            let bytes = buf.as_bytes();
            if bytes.len() >= 4 {
                for w in bytes.windows(3) {
                    let mut tag = [0u8; 4];
                    tag[0] = b'#';
                    tag[1..4].copy_from_slice(w);
                    self.add_feature(out, &tag, 0.5);
                }
            }
            buf.clear();
        };

        let flush_cjk = |run: &mut Vec<char>, out: &mut [f32]| {
            if run.is_empty() {
                return;
            }
            let mut tmp = [0u8; 10];
            for &ch in run.iter() {
                let slen = ch.encode_utf8(&mut tmp[1..]).len();
                tmp[0] = b'U';
                let len = 1 + slen;
                self.add_feature(out, &tmp[..len], 1.2);
            }
            for win in run.windows(2) {
                let mut bg = Vec::with_capacity(9);
                bg.push(b'B');
                let mut b0 = [0u8; 4];
                let mut b1 = [0u8; 4];
                bg.extend_from_slice(win[0].encode_utf8(&mut b0).as_bytes());
                bg.extend_from_slice(win[1].encode_utf8(&mut b1).as_bytes());
                self.add_feature(out, &bg, 2.0);
            }
            run.clear();
        };

        for ch in lower.chars() {
            if is_cjk_char(ch) {
                flush_word(&mut word, &mut out);
                cjk_run.push(ch);
            } else if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                flush_cjk(&mut cjk_run, &mut out);
                word.push(ch);
            } else {
                flush_word(&mut word, &mut out);
                flush_cjk(&mut cjk_run, &mut out);
            }
        }
        flush_word(&mut word, &mut out);
        flush_cjk(&mut cjk_run, &mut out);

        l2_normalize(&mut out);
        out
    }
}

impl Default for DeterministicHashProvider {
    fn default() -> Self {
        Self::new(DEFAULT_HASH_DIM)
    }
}

impl EmbeddingProvider for DeterministicHashProvider {
    fn provider_id(&self) -> &str {
        "hash"
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn dimension(&self) -> usize {
        self.dim
    }

    fn encode_one(&self, text: &str) -> EmbedResult<Vec<f32>> {
        Ok(self.embed_text(text))
    }

    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        if texts.len() >= 128 {
            Ok(texts.par_iter().map(|t| self.embed_text(t)).collect())
        } else {
            Ok(texts.iter().map(|t| self.embed_text(t)).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::cosine_f32;

    #[test]
    fn deterministic_and_semantically_smooth() {
        let p = DeterministicHashProvider::new(256);
        let a = p.encode_one("anterior cruciate ligament repair").unwrap();
        let b = p.encode_one("anterior cruciate ligament repair").unwrap();
        assert_eq!(a, b);
        let c = p
            .encode_one("anterior cruciate ligament reconstruction")
            .unwrap();
        let d = p.encode_one("solar irradiance photovoltaic panel").unwrap();
        assert!(cosine_f32(&a, &c) > cosine_f32(&a, &d));
    }

    #[test]
    fn cjk_similarity_works() {
        let p = DeterministicHashProvider::new(256);
        let a = p.encode_one("前交叉韧带重建术").unwrap();
        let b = p.encode_one("前交叉韧带修复临床疗效").unwrap();
        let c = p.encode_one("肝细胞癌靶向治疗").unwrap();
        assert!(cosine_f32(&a, &b) > cosine_f32(&a, &c));
    }
}
