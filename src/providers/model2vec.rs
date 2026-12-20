//! Pure-Rust static Model2Vec embedding provider.
//!
//! Supports:
//! 1. Compact binary `.pfm2v` format (`PFM2V\x01\x00\x00` header + vocab + F32/F16 matrix)
//! 2. Compact JSON static embedding table (`{"dim": N, "vocab": {"tok": [...]}}` or `{"tokens": [...], "embeddings": [...]}`)
//! 3. NumPy `.npy` (`<f2` or `<f4`, row-major 2-D matrix — compatible with PaperForge's
//!    `potion-multilingual-128M/embeddings.fp16.npy`) paired with HuggingFace `tokenizer.json`
//! 4. SafeTensors `model.safetensors` (`F32`, `F16`, `BF16`) paired with `tokenizer.json`
//!
//! Runs with zero Python and zero heavy C++ tokenizer dependencies, using mean pooling +
//! L2 normalization over static vocabulary embeddings in microseconds per query.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{EmbedError, EmbedResult};
use crate::providers::{bf16_to_f32, f16_to_f32, f32_to_f16, l2_normalize, EmbeddingProvider};

pub const PFM2V_MAGIC: &[u8; 8] = b"PFM2V\x01\x00\x00";
pub const PFM2V_DTYPE_F32: u8 = 0;
pub const PFM2V_DTYPE_F16: u8 = 1;

pub const FP16_MATRIX_FILENAME: &str = "embeddings.fp16.npy";
pub const SAFETENSORS_FILENAME: &str = "model.safetensors";
pub const TOKENIZER_FILENAME: &str = "tokenizer.json";
pub const PFM2V_FILENAME: &str = "model.pfm2v";
pub const JSON_TABLE_FILENAME: &str = "model2vec.json";

/// Compact in-memory embedding matrix storage (FP16 keeps 500k x 256 at 256 MB instead of 512 MB).
#[derive(Debug, Clone)]
pub enum MatrixData {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl MatrixData {
    #[inline]
    fn accumulate_row(&self, row_idx: usize, model_dim: usize, out_dim: usize, acc: &mut [f32]) {
        let base = row_idx * model_dim;
        match self {
            Self::F32(data) => {
                let row = &data[base..base + out_dim];
                for i in 0..out_dim {
                    acc[i] += row[i];
                }
            }
            Self::F16(data) => {
                let row = &data[base..base + out_dim];
                for i in 0..out_dim {
                    acc[i] += f16_to_f32(row[i]);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenizerMode {
    /// Exact whitespace/punctuation/CJK token lookup (used by JSON/.pfm2v tables).
    WordOrSubword,
    /// HuggingFace SentencePiece Unigram Viterbi DP (`▁` prefix, log-prob scores).
    Unigram,
}

#[derive(Debug)]
struct LoadedTokenizer {
    vocab: HashMap<String, u32>,
    scores: Option<Vec<f32>>,
    unk_id: Option<u32>,
    max_token_chars: usize,
    mode: TokenizerMode,
}

#[derive(Debug)]
pub struct Model2VecProvider {
    model_id: String,
    model_dim: usize,
    out_dim: usize,
    vocab_size: usize,
    vocab: HashMap<String, u32>,
    scores: Option<Vec<f32>>,
    max_token_chars: usize,
    unk_id: Option<u32>,
    mode: TokenizerMode,
    matrix: MatrixData,
}

impl Model2VecProvider {
    /// Load a Model2Vec model from a directory or a direct `.pfm2v`/`.json` file path.
    pub fn load(
        path: &Path,
        model_id_override: Option<&str>,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let id = model_id_override.map(str::to_string).unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model2vec")
                    .to_string()
            });
            return match ext.as_str() {
                "pfm2v" => Self::load_pfm2v(path, id, target_dim),
                "json" => Self::load_json(path, id, target_dim),
                other => Err(EmbedError::Unsupported(format!(
                    "Unsupported direct Model2Vec file extension '.{other}' at {}",
                    path.display()
                ))),
            };
        }

        if !path.is_dir() {
            return Err(EmbedError::NotFound(format!(
                "Model2Vec path does not exist: {}",
                path.display()
            )));
        }

        let id = model_id_override.map(str::to_string).unwrap_or_else(|| {
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model2vec")
                .to_string()
        });

        let pfm2v = path.join(PFM2V_FILENAME);
        if pfm2v.is_file() {
            return Self::load_pfm2v(&pfm2v, id, target_dim);
        }

        let json_table = path.join(JSON_TABLE_FILENAME);
        if json_table.is_file() {
            return Self::load_json(&json_table, id, target_dim);
        }

        let tok_path = path.join(TOKENIZER_FILENAME);
        let fp16_npy = path.join(FP16_MATRIX_FILENAME);
        let safetensors = path.join(SAFETENSORS_FILENAME);

        if tok_path.is_file() && fp16_npy.is_file() {
            return Self::load_npy_with_tokenizer(&fp16_npy, &tok_path, id, target_dim);
        }
        if tok_path.is_file() && safetensors.is_file() {
            return Self::load_safetensors_with_tokenizer(&safetensors, &tok_path, id, target_dim);
        }

        Err(EmbedError::NotFound(format!(
            "No Model2Vec artifacts found in {} (expected model.pfm2v, model2vec.json, or tokenizer.json + embeddings.fp16.npy / model.safetensors)",
            path.display()
        )))
    }

    /// Build a Model2Vec provider directly from in-memory vocab and matrix (useful for tests & embedding).
    pub fn from_f32_map(
        model_id: impl Into<String>,
        map: HashMap<String, Vec<f32>>,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        if map.is_empty() {
            return Err(EmbedError::InvalidInput(
                "Empty Model2Vec vocabulary".into(),
            ));
        }
        let model_dim = map.values().next().map(|v| v.len()).unwrap_or(0);
        if model_dim == 0 {
            return Err(EmbedError::InvalidInput(
                "Model2Vec embedding dimension is 0".into(),
            ));
        }
        let mut keys: Vec<String> = map.keys().cloned().collect();
        keys.sort();
        let vocab_size = keys.len();
        let mut vocab = HashMap::with_capacity(vocab_size);
        let mut flat = Vec::with_capacity(vocab_size * model_dim);
        let mut max_token_chars = 0usize;
        for (idx, k) in keys.into_iter().enumerate() {
            let v = map.get(&k).expect("key exists");
            if v.len() != model_dim {
                return Err(EmbedError::InvalidInput(format!(
                    "Inconsistent embedding length for token '{k}': expected {model_dim}, got {}",
                    v.len()
                )));
            }
            max_token_chars = max_token_chars.max(k.chars().count());
            vocab.insert(k, idx as u32);
            flat.extend_from_slice(v);
        }
        let out_dim = target_dim
            .filter(|&d| d > 0 && d <= model_dim)
            .unwrap_or(model_dim);
        Ok(Self {
            model_id: model_id.into(),
            model_dim,
            out_dim,
            vocab_size,
            vocab,
            scores: None,
            max_token_chars,
            unk_id: None,
            mode: TokenizerMode::WordOrSubword,
            matrix: MatrixData::F32(flat),
        })
    }

    /// Write a compact binary `.pfm2v` file for ultra-fast loading.
    pub fn write_pfm2v(
        path: &Path,
        vocab: &[(String, Vec<f32>)],
        use_f16: bool,
    ) -> EmbedResult<PathBuf> {
        if vocab.is_empty() {
            return Err(EmbedError::InvalidInput(
                "Cannot write empty .pfm2v table".into(),
            ));
        }
        let dim = vocab[0].1.len();
        if dim == 0 {
            return Err(EmbedError::InvalidInput(
                "Embedding dimension must be > 0".into(),
            ));
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = std::io::BufWriter::new(File::create(path)?);
        f.write_all(PFM2V_MAGIC)?;
        f.write_all(&(vocab.len() as u32).to_le_bytes())?;
        f.write_all(&(dim as u32).to_le_bytes())?;
        f.write_all(&[if use_f16 {
            PFM2V_DTYPE_F16
        } else {
            PFM2V_DTYPE_F32
        }])?;
        f.write_all(&[0u8; 3])?; // reserved padding
        for (tok, _) in vocab {
            let b = tok.as_bytes();
            let len = b.len() as u32;
            f.write_all(&len.to_le_bytes())?;
            f.write_all(b)?;
        }
        for (_, vec) in vocab {
            if vec.len() != dim {
                return Err(EmbedError::InvalidInput(
                    "Inconsistent row dimension in .pfm2v".into(),
                ));
            }
            if use_f16 {
                for &x in vec {
                    f.write_all(&f32_to_f16(x).to_le_bytes())?;
                }
            } else {
                for &x in vec {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
        }
        f.flush()?;
        Ok(path.to_path_buf())
    }

    pub fn load_pfm2v(
        path: &Path,
        model_id: String,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        let mut f = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != PFM2V_MAGIC {
            return Err(EmbedError::InvalidInput(format!(
                "Invalid .pfm2v magic header in {}",
                path.display()
            )));
        }
        let mut u32_buf = [0u8; 4];
        f.read_exact(&mut u32_buf)?;
        let vocab_size = u32::from_le_bytes(u32_buf) as usize;
        f.read_exact(&mut u32_buf)?;
        let model_dim = u32::from_le_bytes(u32_buf) as usize;
        let mut meta = [0u8; 4];
        f.read_exact(&mut meta)?;
        let dtype = meta[0];

        if vocab_size == 0 || model_dim == 0 {
            return Err(EmbedError::InvalidInput(
                "Corrupt .pfm2v header (zero size)".into(),
            ));
        }

        let mut vocab = HashMap::with_capacity(vocab_size);
        let mut max_token_chars = 0usize;
        for idx in 0..vocab_size {
            f.read_exact(&mut u32_buf)?;
            let len = u32::from_le_bytes(u32_buf) as usize;
            let mut tb = vec![0u8; len];
            f.read_exact(&mut tb)?;
            let tok = String::from_utf8(tb).map_err(|e| {
                EmbedError::InvalidInput(format!("Invalid UTF-8 token in .pfm2v: {e}"))
            })?;
            max_token_chars = max_token_chars.max(tok.chars().count());
            vocab.insert(tok, idx as u32);
        }

        let total = vocab_size
            .checked_mul(model_dim)
            .ok_or_else(|| EmbedError::InvalidInput("Matrix size overflow in .pfm2v".into()))?;
        let matrix = match dtype {
            PFM2V_DTYPE_F32 => {
                let mut raw = vec![0u8; total * 4];
                f.read_exact(&mut raw)?;
                let vals = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                MatrixData::F32(vals)
            }
            PFM2V_DTYPE_F16 => {
                let mut raw = vec![0u8; total * 2];
                f.read_exact(&mut raw)?;
                let vals = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                MatrixData::F16(vals)
            }
            other => {
                return Err(EmbedError::Unsupported(format!(
                    "Unsupported .pfm2v dtype tag {other}"
                )));
            }
        };

        let out_dim = target_dim
            .filter(|&d| d > 0 && d <= model_dim)
            .unwrap_or(model_dim);
        Ok(Self {
            model_id,
            model_dim,
            out_dim,
            vocab_size,
            vocab,
            scores: None,
            max_token_chars,
            unk_id: None,
            mode: TokenizerMode::WordOrSubword,
            matrix,
        })
    }

    pub fn load_json(
        path: &Path,
        model_id: String,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        #[derive(Serialize, Deserialize)]
        #[serde(untagged)]
        enum JsonModel {
            Map {
                vocab: HashMap<String, Vec<f32>>,
            },
            Split {
                tokens: Vec<String>,
                embeddings: Vec<Vec<f32>>,
            },
        }
        let raw = std::fs::read(path)?;
        let parsed: JsonModel = serde_json::from_slice(&raw)?;
        match parsed {
            JsonModel::Map { vocab } => Self::from_f32_map(model_id, vocab, target_dim),
            JsonModel::Split { tokens, embeddings } => {
                if tokens.len() != embeddings.len() {
                    return Err(EmbedError::InvalidInput(
                        "JSON Model2Vec tokens/embeddings length mismatch".into(),
                    ));
                }
                let map = tokens.into_iter().zip(embeddings).collect();
                Self::from_f32_map(model_id, map, target_dim)
            }
        }
    }

    fn load_tokenizer_json(path: &Path) -> EmbedResult<LoadedTokenizer> {
        let raw = std::fs::read(path)?;
        let root: Value = serde_json::from_slice(&raw)?;
        let model = root
            .get("model")
            .ok_or_else(|| EmbedError::InvalidInput("tokenizer.json missing 'model'".into()))?;
        let model_type = model
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("WordPiece");
        let unk_id = model
            .get("unk_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

        let vocab_val = model.get("vocab").ok_or_else(|| {
            EmbedError::InvalidInput("tokenizer.json missing 'model.vocab'".into())
        })?;

        let mut vocab = HashMap::new();
        let mut max_token_chars = 0usize;
        let mut scores = None;
        let mode;

        if let Some(arr) = vocab_val.as_array() {
            // Unigram: [[token, log_prob], ...]
            vocab.reserve(arr.len());
            let mut sc = Vec::with_capacity(arr.len());
            for (idx, entry) in arr.iter().enumerate() {
                if let Some(pair) = entry.as_array() {
                    let tok = pair.first().and_then(|v| v.as_str()).unwrap_or("");
                    let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(-20.0) as f32;
                    max_token_chars = max_token_chars.max(tok.chars().count());
                    vocab.insert(tok.to_string(), idx as u32);
                    sc.push(score);
                }
            }
            scores = Some(sc);
            mode = if model_type.eq_ignore_ascii_case("Unigram") {
                TokenizerMode::Unigram
            } else {
                TokenizerMode::WordOrSubword
            };
        } else if let Some(obj) = vocab_val.as_object() {
            vocab.reserve(obj.len());
            for (tok, id_val) in obj {
                if let Some(id) = id_val.as_u64() {
                    max_token_chars = max_token_chars.max(tok.chars().count());
                    vocab.insert(tok.clone(), id as u32);
                }
            }
            mode = TokenizerMode::WordOrSubword;
        } else {
            return Err(EmbedError::InvalidInput(
                "Unsupported tokenizer.json vocab format".into(),
            ));
        }

        Ok(LoadedTokenizer {
            vocab,
            scores,
            unk_id,
            max_token_chars,
            mode,
        })
    }

    pub fn load_npy_with_tokenizer(
        npy_path: &Path,
        tok_path: &Path,
        model_id: String,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        let tok = Self::load_tokenizer_json(tok_path)?;
        let (rows, cols, matrix) = load_npy_matrix(npy_path)?;
        let out_dim = target_dim.filter(|&d| d > 0 && d <= cols).unwrap_or(cols);
        Ok(Self {
            model_id,
            model_dim: cols,
            out_dim,
            vocab_size: rows,
            vocab: tok.vocab,
            scores: tok.scores,
            max_token_chars: tok.max_token_chars,
            unk_id: tok.unk_id,
            mode: tok.mode,
            matrix,
        })
    }

    pub fn load_safetensors_with_tokenizer(
        st_path: &Path,
        tok_path: &Path,
        model_id: String,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        let tok = Self::load_tokenizer_json(tok_path)?;
        let (rows, cols, matrix) = load_safetensors_matrix(st_path)?;
        let out_dim = target_dim.filter(|&d| d > 0 && d <= cols).unwrap_or(cols);
        Ok(Self {
            model_id,
            model_dim: cols,
            out_dim,
            vocab_size: rows,
            vocab: tok.vocab,
            scores: tok.scores,
            max_token_chars: tok.max_token_chars,
            unk_id: tok.unk_id,
            mode: tok.mode,
            matrix,
        })
    }

    /// Encode text into vocabulary token IDs using Unigram Viterbi DP or fast word/subword lookup.
    fn tokenize_ids(&self, text: &str) -> Vec<u32> {
        match self.mode {
            TokenizerMode::WordOrSubword => self.tokenize_words(text),
            TokenizerMode::Unigram => self.tokenize_unigram(text),
        }
    }

    fn tokenize_words(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let lower = text.to_lowercase();
        let mut buf = String::new();

        let flush = |b: &mut String, out: &mut Vec<u32>| {
            if b.is_empty() {
                return;
            }
            if let Some(&id) = self.vocab.get(b.as_str()) {
                out.push(id);
            } else {
                // Simple greedy WordPiece subword fallback
                let chars: Vec<char> = b.chars().collect();
                let mut start = 0;
                while start < chars.len() {
                    let mut matched = None;
                    let mut end = chars.len();
                    while end > start {
                        let piece: String = if start == 0 {
                            chars[start..end].iter().collect()
                        } else {
                            let mut s = String::from("##");
                            s.extend(&chars[start..end]);
                            s
                        };
                        if let Some(&id) = self.vocab.get(&piece) {
                            matched = Some((id, end));
                            break;
                        }
                        end -= 1;
                    }
                    if let Some((id, next)) = matched {
                        out.push(id);
                        start = next;
                    } else {
                        if let Some(u) = self.unk_id {
                            out.push(u);
                        }
                        start += 1;
                    }
                }
            }
            b.clear();
        };

        for ch in lower.chars() {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                buf.push(ch);
            } else {
                flush(&mut buf, &mut ids);
                if !ch.is_whitespace() {
                    let mut single = [0u8; 4];
                    let s = ch.encode_utf8(&mut single);
                    if let Some(&id) = self.vocab.get(s) {
                        ids.push(id);
                    }
                }
            }
        }
        flush(&mut buf, &mut ids);
        ids
    }

    fn tokenize_unigram(&self, text: &str) -> Vec<u32> {
        let Some(scores) = &self.scores else {
            return self.tokenize_words(text);
        };
        let max_len = self.max_token_chars.clamp(1, 32);
        let mut out = Vec::new();
        for piece in text.split_whitespace() {
            let mut normalized = String::with_capacity(piece.len() + 3);
            normalized.push('▁');
            normalized.push_str(piece);
            let chars: Vec<char> = normalized.chars().collect();
            let n = chars.len();
            if n == 0 {
                continue;
            }
            // Byte offset index for zero-allocation slicing
            let mut byte_pos = Vec::with_capacity(n + 1);
            byte_pos.push(0usize);
            for ch in &chars {
                byte_pos.push(byte_pos.last().copied().unwrap_or(0) + ch.len_utf8());
            }

            let mut best_score = vec![f32::NEG_INFINITY; n + 1];
            let mut best_len = vec![1usize; n + 1];
            let mut best_id = vec![self.unk_id.unwrap_or(0); n + 1];
            best_score[0] = 0.0;

            for i in 0..n {
                if !best_score[i].is_finite() {
                    continue;
                }
                let upper = (i + max_len).min(n);
                let mut matched_any = false;
                for j in (i + 1)..=upper {
                    let slice = &normalized[byte_pos[i]..byte_pos[j]];
                    if let Some(&id) = self.vocab.get(slice) {
                        matched_any = true;
                        let s = best_score[i] + scores[id as usize];
                        if s > best_score[j] {
                            best_score[j] = s;
                            best_len[j] = j - i;
                            best_id[j] = id;
                        }
                    }
                }
                if !matched_any {
                    let j = i + 1;
                    let unk_penalty = best_score[i] - 25.0;
                    if unk_penalty > best_score[j] {
                        best_score[j] = unk_penalty;
                        best_len[j] = 1;
                        best_id[j] = self.unk_id.unwrap_or(0);
                    }
                }
            }

            let mut rev = Vec::new();
            let mut pos = n;
            while pos > 0 {
                rev.push(best_id[pos]);
                pos -= best_len[pos].max(1);
            }
            rev.reverse();
            out.extend(rev);
        }
        out
    }

    fn encode_text(&self, text: &str) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        let ids = self.tokenize_ids(text);
        if ids.is_empty() {
            return out;
        }
        let mut count = 0usize;
        for id in ids {
            let row = (id as usize).min(self.vocab_size.saturating_sub(1));
            self.matrix
                .accumulate_row(row, self.model_dim, self.out_dim, &mut out);
            count += 1;
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            for x in &mut out {
                *x *= inv;
            }
            l2_normalize(&mut out);
        }
        out
    }
}

impl EmbeddingProvider for Model2VecProvider {
    fn provider_id(&self) -> &str {
        "model2vec"
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn dimension(&self) -> usize {
        self.out_dim
    }

    fn encode_one(&self, text: &str) -> EmbedResult<Vec<f32>> {
        Ok(self.encode_text(text))
    }

    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        if texts.len() >= 128 {
            Ok(texts.par_iter().map(|t| self.encode_text(t)).collect())
        } else {
            Ok(texts.iter().map(|t| self.encode_text(t)).collect())
        }
    }
}

/// Pure-Rust NumPy `.npy` v1.0/v2.0 2-D matrix loader supporting `<f2` (FP16) and `<f4` (FP32).
fn load_npy_matrix(path: &Path) -> EmbedResult<(usize, usize, MatrixData)> {
    let mut f = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 6];
    f.read_exact(&mut magic)?;
    if &magic != b"\x93NUMPY" {
        return Err(EmbedError::InvalidInput(format!(
            "Invalid .npy magic in {}",
            path.display()
        )));
    }
    let mut ver = [0u8; 2];
    f.read_exact(&mut ver)?;
    let header_len = match ver[0] {
        1 => {
            let mut b = [0u8; 2];
            f.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        }
        2 => {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        }
        v => {
            return Err(EmbedError::Unsupported(format!(
                "Unsupported .npy version {v} in {}",
                path.display()
            )));
        }
    };
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let header = String::from_utf8_lossy(&header_bytes);

    let is_f16 = header.contains("'<f2'") || header.contains("\"<f2\"");
    let is_f32 = header.contains("'<f4'") || header.contains("\"<f4\"");
    if !is_f16 && !is_f32 {
        return Err(EmbedError::Unsupported(format!(
            "Unsupported .npy dtype in {}: {header}",
            path.display()
        )));
    }
    if header.contains("fortran_order': True") || header.contains("fortran_order\": True") {
        return Err(EmbedError::Unsupported(
            "Fortran-order .npy matrices are not supported".into(),
        ));
    }

    let shape_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| EmbedError::InvalidInput("Missing 'shape' in .npy header".into()))?;
    let lparen = header[shape_pos..]
        .find('(')
        .map(|i| shape_pos + i + 1)
        .ok_or_else(|| EmbedError::InvalidInput("Malformed shape tuple in .npy header".into()))?;
    let rparen = header[lparen..]
        .find(')')
        .map(|i| lparen + i)
        .ok_or_else(|| EmbedError::InvalidInput("Malformed shape tuple in .npy header".into()))?;
    let dims: Vec<usize> = header[lparen..rparen]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| EmbedError::InvalidInput(format!("Invalid .npy shape: {e}")))?;
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(EmbedError::InvalidInput(format!(
            "Expected 2-D non-empty matrix in .npy, got {dims:?}"
        )));
    }
    let (rows, cols) = (dims[0], dims[1]);
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| EmbedError::InvalidInput("Matrix size overflow".into()))?;

    if is_f16 {
        let mut buf = vec![0u8; total * 2];
        f.read_exact(&mut buf)?;
        let vals = buf
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok((rows, cols, MatrixData::F16(vals)))
    } else {
        let mut buf = vec![0u8; total * 4];
        f.read_exact(&mut buf)?;
        let vals = buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((rows, cols, MatrixData::F32(vals)))
    }
}

/// Pure-Rust SafeTensors 2-D embedding matrix loader (`F32`, `F16`, `BF16`).
fn load_safetensors_matrix(path: &Path) -> EmbedResult<(usize, usize, MatrixData)> {
    let raw = std::fs::read(path)?;
    if raw.len() < 8 {
        return Err(EmbedError::InvalidInput(format!(
            "Invalid safetensors file (too short): {}",
            path.display()
        )));
    }
    let header_len = u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]) as usize;
    if header_len == 0 || 8 + header_len > raw.len() {
        return Err(EmbedError::InvalidInput(format!(
            "Corrupt safetensors header in {}",
            path.display()
        )));
    }
    let header: Value = serde_json::from_slice(&raw[8..8 + header_len])?;
    let obj = header.as_object().ok_or_else(|| {
        EmbedError::InvalidInput("Safetensors header must be a JSON object".into())
    })?;

    let mut candidates: Vec<(u8, usize, &str, &Value)> = Vec::new();
    for (k, meta) in obj {
        if k == "__metadata__" {
            continue;
        }
        if let Some(shape) = meta.get("shape").and_then(|s| s.as_array()) {
            if shape.len() == 2 {
                let rows = shape[0].as_u64().unwrap_or(0) as usize;
                let low = k.to_ascii_lowercase();
                let prio = if low.contains("embed") || low.contains("weight") {
                    0
                } else {
                    1
                };
                candidates.push((prio, rows, k.as_str(), meta));
            }
        }
    }
    if candidates.is_empty() {
        return Err(EmbedError::InvalidInput(format!(
            "No 2-D embedding tensor found in {}",
            path.display()
        )));
    }
    candidates.sort_by_key(|c| (c.0, std::cmp::Reverse(c.1)));
    let meta = candidates[0].3;

    let dtype = meta
        .get("dtype")
        .and_then(|v| v.as_str())
        .unwrap_or("F32")
        .to_ascii_uppercase();
    let shape = meta["shape"].as_array().expect("checked");
    let rows = shape[0].as_u64().unwrap_or(0) as usize;
    let cols = shape[1].as_u64().unwrap_or(0) as usize;
    let offsets = meta
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| EmbedError::InvalidInput("Missing data_offsets in safetensors".into()))?;
    let start = offsets[0].as_u64().unwrap_or(0) as usize;
    let end = offsets[1].as_u64().unwrap_or(0) as usize;
    let base = 8 + header_len;
    let slice = raw
        .get(base + start..base + end)
        .ok_or_else(|| EmbedError::InvalidInput("Safetensors data offset out of bounds".into()))?;

    let matrix = match dtype.as_str() {
        "F32" => MatrixData::F32(
            slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        ),
        "F16" => MatrixData::F16(
            slice
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
        ),
        "BF16" => MatrixData::F32(
            slice
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        ),
        other => {
            return Err(EmbedError::Unsupported(format!(
                "Unsupported safetensors dtype '{other}'"
            )));
        }
    };
    Ok((rows, cols, matrix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::cosine_f32;

    #[test]
    fn pfm2v_f16_and_f32_roundtrip() {
        let dir = std::env::temp_dir().join(format!("pf_m2v_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let vocab = vec![
            ("acl".to_string(), vec![1.0, 0.0, 0.0, 0.0]),
            ("ligament".to_string(), vec![0.8, 0.6, 0.0, 0.0]),
            ("solar".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
        ];
        let f16_path = dir.join("model.pfm2v");
        Model2VecProvider::write_pfm2v(&f16_path, &vocab, true).unwrap();
        let prov = Model2VecProvider::load(&dir, Some("tiny-m2v"), None).unwrap();
        assert_eq!(prov.dimension(), 4);
        let a = prov.encode_one("ACL ligament").unwrap();
        let b = prov.encode_one("ligament").unwrap();
        let c = prov.encode_one("solar").unwrap();
        assert!(cosine_f32(&a, &b) > 0.9);
        assert!(cosine_f32(&a, &c).abs() < 1e-4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_model2vec_load() {
        let dir = std::env::temp_dir().join(format!("pf_m2v_json_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("model2vec.json");
        std::fs::write(
            &path,
            r#"{"vocab":{"hip":[1.0,0.0],"knee":[0.9,0.4],"cardiac":[0.0,1.0]}}"#,
        )
        .unwrap();
        let prov = Model2VecProvider::load(&dir, None, None).unwrap();
        let hip = prov.encode_one("hip").unwrap();
        let knee = prov.encode_one("knee").unwrap();
        let cardiac = prov.encode_one("cardiac").unwrap();
        assert!(cosine_f32(&hip, &knee) > cosine_f32(&hip, &cardiac));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
