//! Pure-Rust static Model2Vec embedding provider.
//!
//! Supports:
//! 1. Compact binary `.pfm2v` format (`PFM2V\x01\x00\x00` header + vocab + F32/F16 matrix)
//! 2. Compact JSON static embedding table (`{"dim": N, "vocab": {"tok": [...]}}` or `{"tokens": [...], "embeddings": [...]}`)
//! 3. NumPy `.npy` (`<f2` or `<f4`, row-major 2-D matrix — compatible with PaperForge's
//!    `potion-multilingual-128M/embeddings.fp16.npy`) paired with HuggingFace `tokenizer.json`
//! 4. SafeTensors `model.safetensors` (`F32`, `F16`, `BF16`) paired with `tokenizer.json`
//!
//! Storage, memory, and speed:
//! - Binary embedding matrices (`.npy`, `.safetensors`, `.pfm2v`) are read **on demand** via
//!   thread-safe positioned file reads (`seek_read` / `read_at`) — never materializing a
//!   256 MB FP16 or 512 MB FP32 matrix in heap RAM.
//! - Cold single-query CLI search uses a zero-DOM streaming scan of `tokenizer.json` that
//!   extracts only candidate tokens appearing in the query, keeping cold RSS minimal while
//!   producing bit-for-bit identical L2-normalized embeddings.
//! - Warm serving and batch indexing use a fast streaming tokenizer loader plus a bounded
//!   decoded-row cache (capped at `ROW_CACHE_MAX_ENTRIES`).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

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

/// Maximum char length considered by the Unigram Viterbi tokenizer.
const MAX_UNIGRAM_TOKEN_CHARS: usize = 32;
/// Bounded decoded-row cache capacity for file-backed matrices (~8 MB at 256-d f32).
const ROW_CACHE_MAX_ENTRIES: usize = 8_192;
/// Streaming read chunk size for `tokenizer.json` scanning (256 KiB).
const TOKENIZER_SCAN_BUF_BYTES: usize = 256 * 1024;
/// Sanity upper bound for SafeTensors JSON header (64 MiB).
const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;

/// Element dtype of a file-backed embedding matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixDtype {
    F32,
    F16,
    BF16,
}

impl MatrixDtype {
    #[inline]
    fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// Embedding matrix storage: in-memory for small tables/tests, or lazy file-backed
/// positional reads for `.npy`, `.safetensors`, and `.pfm2v` files.
#[derive(Debug)]
pub enum MatrixData {
    F32(Vec<f32>),
    F16(Vec<u16>),
    FileBacked {
        file: File,
        data_offset: u64,
        dtype: MatrixDtype,
        row_bytes: usize,
        /// Optional bounded decoded-row cache (disabled for one-shot cold queries).
        row_cache: Option<RwLock<HashMap<u32, Vec<f32>>>>,
    },
}

/// Thread-safe positioned read filling `buf` completely from `file` at byte `offset`.
fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.read_at(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in embedding matrix",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in embedding matrix",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let mut cloned = file.try_clone()?;
        cloned.seek(SeekFrom::Start(offset))?;
        cloned.read_exact(buf)
    }
}

#[inline]
fn decode_row_bytes(raw: &[u8], dtype: MatrixDtype, out_dim: usize, dst: &mut [f32]) {
    match dtype {
        MatrixDtype::F32 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(4)).take(out_dim) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        MatrixDtype::F16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)).take(out_dim) {
                *d = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        MatrixDtype::BF16 => {
            for (d, c) in dst.iter_mut().zip(raw.chunks_exact(2)).take(out_dim) {
                *d = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
    }
}

#[inline]
fn accumulate_row_bytes(raw: &[u8], dtype: MatrixDtype, out_dim: usize, acc: &mut [f32]) {
    match dtype {
        MatrixDtype::F32 => {
            for (a, c) in acc.iter_mut().zip(raw.chunks_exact(4)).take(out_dim) {
                *a += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        MatrixDtype::F16 => {
            for (a, c) in acc.iter_mut().zip(raw.chunks_exact(2)).take(out_dim) {
                *a += f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        MatrixDtype::BF16 => {
            for (a, c) in acc.iter_mut().zip(raw.chunks_exact(2)).take(out_dim) {
                *a += bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
    }
}

impl MatrixData {
    #[inline]
    fn accumulate_row(
        &self,
        row_idx: usize,
        model_dim: usize,
        out_dim: usize,
        acc: &mut [f32],
    ) -> EmbedResult<()> {
        let base = row_idx * model_dim;
        match self {
            Self::F32(data) => {
                let row = &data[base..base + out_dim];
                for i in 0..out_dim {
                    acc[i] += row[i];
                }
                Ok(())
            }
            Self::F16(data) => {
                let row = &data[base..base + out_dim];
                for i in 0..out_dim {
                    acc[i] += f16_to_f32(row[i]);
                }
                Ok(())
            }
            Self::FileBacked {
                file,
                data_offset,
                dtype,
                row_bytes,
                row_cache,
            } => {
                let key = row_idx as u32;
                if let Some(cache) = row_cache {
                    if let Ok(guard) = cache.read() {
                        if let Some(cached) = guard.get(&key) {
                            for i in 0..out_dim {
                                acc[i] += cached[i];
                            }
                            return Ok(());
                        }
                    }
                }

                let read_bytes = out_dim * dtype.elem_bytes();
                let offset = data_offset + (row_idx as u64) * (*row_bytes as u64);

                // Fast zero-allocation stack path for all common embedding dims (<= 1024 f32 / 2048 f16).
                let mut stack_buf = [0u8; 4096];
                let mut heap_buf;
                let buf: &mut [u8] = if read_bytes <= stack_buf.len() {
                    &mut stack_buf[..read_bytes]
                } else {
                    heap_buf = vec![0u8; read_bytes];
                    &mut heap_buf
                };
                read_exact_at(file, offset, buf)?;

                if let Some(cache) = row_cache {
                    let mut decoded = vec![0.0f32; out_dim];
                    decode_row_bytes(buf, *dtype, out_dim, &mut decoded);
                    for i in 0..out_dim {
                        acc[i] += decoded[i];
                    }
                    if let Ok(mut guard) = cache.write() {
                        if guard.len() < ROW_CACHE_MAX_ENTRIES {
                            guard.insert(key, decoded);
                        }
                    }
                } else {
                    accumulate_row_bytes(buf, *dtype, out_dim, acc);
                }
                Ok(())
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VocabFormat {
    Array,
    Object,
}

#[derive(Debug)]
enum ScoreTable {
    Dense(Vec<f32>),
    Sparse(HashMap<u32, f32>),
}

impl ScoreTable {
    #[inline]
    fn get(&self, id: u32) -> f32 {
        match self {
            Self::Dense(v) => v.get(id as usize).copied().unwrap_or(-20.0),
            Self::Sparse(m) => m.get(&id).copied().unwrap_or(-20.0),
        }
    }
}

#[derive(Debug)]
struct LoadedTokenizer {
    vocab: HashMap<String, u32>,
    scores: Option<ScoreTable>,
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
    scores: Option<ScoreTable>,
    max_token_chars: usize,
    unk_id: Option<u32>,
    mode: TokenizerMode,
    matrix: MatrixData,
}

impl Model2VecProvider {
    /// Load a Model2Vec model from a directory or a direct `.pfm2v`/`.json` file path.
    ///
    /// Binary matrices (`.npy`, `.safetensors`, `.pfm2v`) remain file-backed and are read
    /// lazily on demand with a bounded decoded-row cache.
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

    /// Inspect only the matrix header to determine output dimensionality without reading
    /// `tokenizer.json` or embedding weights.
    pub fn peek_dimension(path: &Path, target_dim: Option<usize>) -> EmbedResult<usize> {
        let model_dim = if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            match ext.as_str() {
                "pfm2v" => peek_pfm2v_dim(path)?,
                "json" => Self::load_json(path, "peek".into(), target_dim)?.model_dim,
                other => {
                    return Err(EmbedError::Unsupported(format!(
                        "Unsupported direct Model2Vec file extension '.{other}' at {}",
                        path.display()
                    )));
                }
            }
        } else if path.join(PFM2V_FILENAME).is_file() {
            peek_pfm2v_dim(&path.join(PFM2V_FILENAME))?
        } else if path.join(JSON_TABLE_FILENAME).is_file() {
            Self::load_json(&path.join(JSON_TABLE_FILENAME), "peek".into(), target_dim)?.model_dim
        } else if path.join(FP16_MATRIX_FILENAME).is_file() {
            let (_, cols, _) = open_npy_matrix_lazy(&path.join(FP16_MATRIX_FILENAME), false)?;
            cols
        } else if path.join(SAFETENSORS_FILENAME).is_file() {
            let (_, cols, _) =
                open_safetensors_matrix_lazy(&path.join(SAFETENSORS_FILENAME), false)?;
            cols
        } else {
            return Err(EmbedError::NotFound(format!(
                "No Model2Vec artifacts found in {}",
                path.display()
            )));
        };
        Ok(target_dim
            .filter(|&d| d > 0 && d <= model_dim)
            .unwrap_or(model_dim))
    }

    /// Encode one or more texts on demand without materializing either the full 500k
    /// vocabulary or the 256 MB/512 MB embedding matrix in RAM.
    ///
    /// Produces bit-for-bit identical L2-normalized vectors compared to `Model2VecProvider::load`.
    pub fn encode_texts_on_demand(
        path: &Path,
        model_id_override: Option<&str>,
        target_dim: Option<usize>,
        texts: &[&str],
    ) -> EmbedResult<Vec<Vec<f32>>> {
        if path.is_file()
            || path.join(PFM2V_FILENAME).is_file()
            || path.join(JSON_TABLE_FILENAME).is_file()
        {
            let prov = Self::load(path, model_id_override, target_dim)?;
            return prov.encode_batch(texts);
        }
        if !path.is_dir() {
            return Err(EmbedError::NotFound(format!(
                "Model2Vec path does not exist: {}",
                path.display()
            )));
        }
        let tok_path = path.join(TOKENIZER_FILENAME);
        let fp16_npy = path.join(FP16_MATRIX_FILENAME);
        let safetensors = path.join(SAFETENSORS_FILENAME);
        if !tok_path.is_file() {
            return Err(EmbedError::NotFound(format!(
                "No Model2Vec artifacts found in {} (missing tokenizer.json)",
                path.display()
            )));
        }
        let (rows, cols, matrix) = if fp16_npy.is_file() {
            open_npy_matrix_lazy(&fp16_npy, false)?
        } else if safetensors.is_file() {
            open_safetensors_matrix_lazy(&safetensors, false)?
        } else {
            return Err(EmbedError::NotFound(format!(
                "No Model2Vec matrix found in {} (expected embeddings.fp16.npy or model.safetensors)",
                path.display()
            )));
        };

        let tok = load_tokenizer_subset_for_texts(&tok_path, texts)?;
        let out_dim = target_dim.filter(|&d| d > 0 && d <= cols).unwrap_or(cols);
        let id = model_id_override.map(str::to_string).unwrap_or_else(|| {
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model2vec")
                .to_string()
        });
        let prov = Self {
            model_id: id,
            model_dim: cols,
            out_dim,
            vocab_size: rows,
            vocab: tok.vocab,
            scores: tok.scores,
            max_token_chars: tok.max_token_chars,
            unk_id: tok.unk_id,
            mode: tok.mode,
            matrix,
        };
        prov.encode_batch(texts)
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
        let dtype_tag = meta[0];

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

        let dtype = match dtype_tag {
            PFM2V_DTYPE_F32 => MatrixDtype::F32,
            PFM2V_DTYPE_F16 => MatrixDtype::F16,
            other => {
                return Err(EmbedError::Unsupported(format!(
                    "Unsupported .pfm2v dtype tag {other}"
                )));
            }
        };
        let row_bytes = model_dim
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| EmbedError::InvalidInput("Matrix row overflow in .pfm2v".into()))?;
        let matrix_bytes = (vocab_size as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| EmbedError::InvalidInput("Matrix size overflow in .pfm2v".into()))?;

        let data_offset = f.stream_position()?;
        let file = f.into_inner();
        let file_len = file.metadata()?.len();
        if file_len < data_offset.saturating_add(matrix_bytes) {
            return Err(EmbedError::InvalidInput(format!(
                "Truncated .pfm2v matrix in {} (expected >= {} bytes, got {file_len})",
                path.display(),
                data_offset.saturating_add(matrix_bytes)
            )));
        }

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
            matrix: MatrixData::FileBacked {
                file,
                data_offset,
                dtype,
                row_bytes,
                row_cache: Some(RwLock::new(HashMap::new())),
            },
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
        if let Ok(Some(tok)) = try_stream_load_tokenizer_json(path) {
            return Ok(tok);
        }
        load_tokenizer_json_dom(path)
    }

    pub fn load_npy_with_tokenizer(
        npy_path: &Path,
        tok_path: &Path,
        model_id: String,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        let tok = Self::load_tokenizer_json(tok_path)?;
        let (rows, cols, matrix) = open_npy_matrix_lazy(npy_path, true)?;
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
        let (rows, cols, matrix) = open_safetensors_matrix_lazy(st_path, true)?;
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
        let max_len = self.max_token_chars.clamp(1, MAX_UNIGRAM_TOKEN_CHARS);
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
                        let s = best_score[i] + scores.get(id);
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

    fn encode_text(&self, text: &str) -> EmbedResult<Vec<f32>> {
        let mut out = vec![0.0f32; self.out_dim];
        let ids = self.tokenize_ids(text);
        if ids.is_empty() {
            return Ok(out);
        }
        let mut count = 0usize;
        for id in ids {
            let row = (id as usize).min(self.vocab_size.saturating_sub(1));
            self.matrix
                .accumulate_row(row, self.model_dim, self.out_dim, &mut out)?;
            count += 1;
        }
        if count > 0 {
            let inv = 1.0 / (count as f32);
            for x in &mut out {
                *x *= inv;
            }
            l2_normalize(&mut out);
        }
        Ok(out)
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
        self.encode_text(text)
    }

    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        if texts.len() >= 128 {
            texts.par_iter().map(|t| self.encode_text(t)).collect()
        } else {
            texts.iter().map(|t| self.encode_text(t)).collect()
        }
    }
}

/// Lightweight stateless provider wrapper for cold CLI `search`: reads only the matrix header
/// upfront and performs zero-DOM on-demand token/row lookups when encoding the query.
pub struct OnDemandModel2VecProvider {
    path: PathBuf,
    model_id: String,
    target_dim: Option<usize>,
    dim: usize,
}

impl OnDemandModel2VecProvider {
    pub fn open(
        path: &Path,
        model_id_override: Option<&str>,
        target_dim: Option<usize>,
    ) -> EmbedResult<Self> {
        let dim = Model2VecProvider::peek_dimension(path, target_dim)?;
        let model_id = model_id_override.map(str::to_string).unwrap_or_else(|| {
            path.file_name()
                .or_else(|| path.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("model2vec")
                .to_string()
        });
        Ok(Self {
            path: path.to_path_buf(),
            model_id,
            target_dim,
            dim,
        })
    }
}

impl EmbeddingProvider for OnDemandModel2VecProvider {
    fn provider_id(&self) -> &str {
        "model2vec"
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn dimension(&self) -> usize {
        self.dim
    }

    fn encode_one(&self, text: &str) -> EmbedResult<Vec<f32>> {
        let mut batch = Model2VecProvider::encode_texts_on_demand(
            &self.path,
            Some(&self.model_id),
            self.target_dim,
            &[text],
        )?;
        Ok(batch.pop().unwrap_or_default())
    }

    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        Model2VecProvider::encode_texts_on_demand(
            &self.path,
            Some(&self.model_id),
            self.target_dim,
            texts,
        )
    }
}

/// Peek the embedding dimension from a `.pfm2v` header without reading vocab or weights.
fn peek_pfm2v_dim(path: &Path) -> EmbedResult<usize> {
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 20];
    f.read_exact(&mut hdr)?;
    if &hdr[0..8] != PFM2V_MAGIC {
        return Err(EmbedError::InvalidInput(format!(
            "Invalid .pfm2v magic header in {}",
            path.display()
        )));
    }
    let dim = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    if dim == 0 {
        return Err(EmbedError::InvalidInput(
            "Corrupt .pfm2v header (zero dimension)".into(),
        ));
    }
    Ok(dim)
}

/// Open a NumPy `.npy` v1.0/v2.0 2-D matrix (`<f2` or `<f4`) lazily without reading weights.
fn open_npy_matrix_lazy(
    path: &Path,
    enable_cache: bool,
) -> EmbedResult<(usize, usize, MatrixData)> {
    let mut f = File::open(path)?;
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

    let dtype = if header.contains("'<f2'") || header.contains("\"<f2\"") {
        MatrixDtype::F16
    } else if header.contains("'<f4'") || header.contains("\"<f4\"") {
        MatrixDtype::F32
    } else {
        return Err(EmbedError::Unsupported(format!(
            "Unsupported .npy dtype in {}: {header}",
            path.display()
        )));
    };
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
    let row_bytes = cols
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| EmbedError::InvalidInput("Matrix row overflow".into()))?;
    let matrix_bytes = (rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| EmbedError::InvalidInput("Matrix size overflow".into()))?;
    let data_offset = f.stream_position()?;
    let file_len = f.metadata()?.len();
    if file_len < data_offset.saturating_add(matrix_bytes) {
        return Err(EmbedError::InvalidInput(format!(
            "Truncated .npy matrix in {} (expected >= {} bytes, got {file_len})",
            path.display(),
            data_offset.saturating_add(matrix_bytes)
        )));
    }
    Ok((
        rows,
        cols,
        MatrixData::FileBacked {
            file: f,
            data_offset,
            dtype,
            row_bytes,
            row_cache: enable_cache.then(|| RwLock::new(HashMap::new())),
        },
    ))
}

/// Open a SafeTensors 2-D embedding matrix (`F32`, `F16`, `BF16`) lazily by parsing only
/// its JSON header — never reading the tensor payload into heap RAM.
fn open_safetensors_matrix_lazy(
    path: &Path,
    enable_cache: bool,
) -> EmbedResult<(usize, usize, MatrixData)> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    if file_len < 8 {
        return Err(EmbedError::InvalidInput(format!(
            "Invalid safetensors file (too short): {}",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0
        || header_len > MAX_SAFETENSORS_HEADER_BYTES
        || 8u64.saturating_add(header_len as u64) > file_len
    {
        return Err(EmbedError::InvalidInput(format!(
            "Corrupt safetensors header in {}",
            path.display()
        )));
    }
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let header: Value = serde_json::from_slice(&header_bytes)?;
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

    let dtype = match meta
        .get("dtype")
        .and_then(|v| v.as_str())
        .unwrap_or("F32")
        .to_ascii_uppercase()
        .as_str()
    {
        "F32" => MatrixDtype::F32,
        "F16" => MatrixDtype::F16,
        "BF16" => MatrixDtype::BF16,
        other => {
            return Err(EmbedError::Unsupported(format!(
                "Unsupported safetensors dtype '{other}'"
            )));
        }
    };
    let shape = meta["shape"].as_array().expect("checked");
    let rows = shape[0].as_u64().unwrap_or(0) as usize;
    let cols = shape[1].as_u64().unwrap_or(0) as usize;
    if rows == 0 || cols == 0 {
        return Err(EmbedError::InvalidInput(format!(
            "Expected non-empty 2-D tensor in {}, got ({rows}, {cols})",
            path.display()
        )));
    }
    let offsets = meta
        .get("data_offsets")
        .and_then(|v| v.as_array())
        .ok_or_else(|| EmbedError::InvalidInput("Missing data_offsets in safetensors".into()))?;
    let start = offsets[0].as_u64().unwrap_or(0);
    let end = offsets[1].as_u64().unwrap_or(0);
    let base = 8u64 + header_len as u64;
    let row_bytes = cols
        .checked_mul(dtype.elem_bytes())
        .ok_or_else(|| EmbedError::InvalidInput("Matrix row overflow in safetensors".into()))?;
    let expected = (rows as u64)
        .checked_mul(row_bytes as u64)
        .ok_or_else(|| EmbedError::InvalidInput("Matrix size overflow in safetensors".into()))?;
    if end < start || (end - start) != expected || base.saturating_add(end) > file_len {
        return Err(EmbedError::InvalidInput(
            "Safetensors data offset out of bounds".into(),
        ));
    }

    Ok((
        rows,
        cols,
        MatrixData::FileBacked {
            file: f,
            data_offset: base + start,
            dtype,
            row_bytes,
            row_cache: enable_cache.then(|| RwLock::new(HashMap::new())),
        },
    ))
}

// ---------------------------------------------------------------------------
// Fast streaming HuggingFace `tokenizer.json` readers (zero serde_json::Value DOM)
// ---------------------------------------------------------------------------

struct StreamReader {
    file: File,
    buf: Vec<u8>,
    pos: usize,
    len: usize,
    file_pos: u64,
}

impl StreamReader {
    fn open(path: &Path, start_offset: u64) -> EmbedResult<Self> {
        let mut file = File::open(path)?;
        if start_offset > 0 {
            file.seek(SeekFrom::Start(start_offset))?;
        }
        Ok(Self {
            file,
            buf: vec![0u8; TOKENIZER_SCAN_BUF_BYTES],
            pos: 0,
            len: 0,
            file_pos: start_offset,
        })
    }

    #[inline]
    fn offset(&self) -> u64 {
        self.file_pos - (self.len - self.pos) as u64
    }

    fn refill(&mut self) -> EmbedResult<bool> {
        self.pos = 0;
        let n = self.file.read(&mut self.buf)?;
        self.len = n;
        self.file_pos += n as u64;
        Ok(n > 0)
    }

    #[inline]
    fn next_byte(&mut self) -> EmbedResult<Option<u8>> {
        if self.pos >= self.len && !self.refill()? {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    #[inline]
    fn skip_ws(&mut self) -> EmbedResult<Option<u8>> {
        while let Some(b) = self.next_byte()? {
            if !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                return Ok(Some(b));
            }
        }
        Ok(None)
    }

    /// Read raw JSON string body (opening `"` already consumed) into `out`.
    /// Returns `true` if any backslash escape was encountered.
    fn read_json_string_raw(&mut self, out: &mut Vec<u8>) -> EmbedResult<Option<bool>> {
        out.clear();
        let mut escaped = false;
        let mut had_escape = false;
        loop {
            if self.pos >= self.len && !self.refill()? {
                return Ok(None);
            }
            let slice = &self.buf[self.pos..self.len];
            if escaped {
                let b = slice[0];
                out.push(b);
                self.pos += 1;
                escaped = false;
                continue;
            }
            // Fast scan inside the buffer chunk for '"' or '\\'.
            let mut found = None;
            for (i, &b) in slice.iter().enumerate() {
                if b == b'"' || b == b'\\' {
                    found = Some((i, b));
                    break;
                }
            }
            match found {
                Some((i, b'"')) => {
                    out.extend_from_slice(&slice[..i]);
                    self.pos += i + 1;
                    return Ok(Some(had_escape));
                }
                Some((i, b'\\')) => {
                    out.extend_from_slice(&slice[..=i]);
                    self.pos += i + 1;
                    escaped = true;
                    had_escape = true;
                }
                _ => {
                    out.extend_from_slice(slice);
                    self.pos = self.len;
                }
            }
        }
    }

    /// Read raw JSON string body and discard it unless caller wants unescaped output.
    fn read_json_string_into(
        &mut self,
        raw: &mut Vec<u8>,
        decoded: &mut Vec<u8>,
    ) -> EmbedResult<bool> {
        let Some(had_escape) = self.read_json_string_raw(raw)? else {
            return Ok(false);
        };
        if had_escape {
            decoded.clear();
            if unescape_json_bytes(raw, decoded).is_none() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Skip a JSON string (opening `"` already consumed).
    fn skip_json_string(&mut self) -> EmbedResult<bool> {
        let mut escaped = false;
        loop {
            if self.pos >= self.len && !self.refill()? {
                return Ok(false);
            }
            let slice = &self.buf[self.pos..self.len];
            if escaped {
                self.pos += 1;
                escaped = false;
                continue;
            }
            let mut found = None;
            for (i, &b) in slice.iter().enumerate() {
                if b == b'"' || b == b'\\' {
                    found = Some((i, b));
                    break;
                }
            }
            match found {
                Some((i, b'"')) => {
                    self.pos += i + 1;
                    return Ok(true);
                }
                Some((i, b'\\')) => {
                    self.pos += i + 1;
                    escaped = true;
                }
                _ => {
                    self.pos = self.len;
                }
            }
        }
    }

    /// Read an ASCII JSON number token (starting with `first`) up to `,`, `]`, `}`, or whitespace.
    fn read_number_bytes(&mut self, first: u8, out: &mut Vec<u8>) -> EmbedResult<Option<u8>> {
        out.clear();
        out.push(first);
        while let Some(b) = self.next_byte()? {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                return Ok(Some(b));
            }
            out.push(b);
        }
        Ok(None)
    }

    /// Skip a JSON value whose opening byte is `first`.
    fn skip_json_value(&mut self, first: u8) -> EmbedResult<bool> {
        match first {
            b'"' => self.skip_json_string(),
            b'{' | b'[' => {
                let mut depth = 1usize;
                while depth > 0 {
                    let Some(b) = self.next_byte()? else {
                        return Ok(false);
                    };
                    match b {
                        b'"' => {
                            if !self.skip_json_string()? {
                                return Ok(false);
                            }
                        }
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => depth -= 1,
                        _ => {}
                    }
                }
                Ok(true)
            }
            _ => {
                // Number / true / false / null
                while let Some(b) = self.next_byte()? {
                    if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                        if matches!(b, b',' | b'}' | b']') {
                            self.pos = self.pos.saturating_sub(1);
                        }
                        return Ok(true);
                    }
                }
                Ok(true)
            }
        }
    }
}

fn unescape_json_bytes(raw: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] != b'\\' {
            out.push(raw[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= raw.len() {
            return None;
        }
        match raw[i] {
            b'"' => {
                out.push(b'"');
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'/' => {
                out.push(b'/');
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b'f' => {
                out.push(0x0C);
                i += 1;
            }
            b'n' => {
                out.push(b'\n');
                i += 1;
            }
            b'r' => {
                out.push(b'\r');
                i += 1;
            }
            b't' => {
                out.push(b'\t');
                i += 1;
            }
            b'u' => {
                if i + 4 >= raw.len() {
                    return None;
                }
                let code = parse_hex4(&raw[i + 1..i + 5])?;
                i += 5;
                let ch = if (0xD800..=0xDBFF).contains(&code) {
                    if i + 6 > raw.len() || raw[i] != b'\\' || raw[i + 1] != b'u' {
                        return None;
                    }
                    let low = parse_hex4(&raw[i + 2..i + 6])?;
                    i += 6;
                    let combined =
                        0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                    char::from_u32(combined)?
                } else {
                    char::from_u32(code as u32)?
                };
                let mut tmp = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
            _ => return None,
        }
    }
    Some(())
}

#[inline]
fn parse_hex4(b: &[u8]) -> Option<u16> {
    let mut v = 0u16;
    for &c in b {
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u16,
            b'a'..=b'f' => (c - b'a' + 10) as u16,
            b'A'..=b'F' => (c - b'A' + 10) as u16,
            _ => return None,
        };
        v = (v << 4) | d;
    }
    Some(v)
}

struct ModelHeaderMeta {
    mode: TokenizerMode,
    unk_id: Option<u32>,
    format: VocabFormat,
    vocab_after_delim_offset: u64,
}

/// Locate `"model"` at top-level depth 1 and extract `type`, `unk_id`, and exact byte offset
/// immediately after `"vocab": [` or `"vocab": {`.
fn locate_model_vocab(path: &Path) -> EmbedResult<Option<ModelHeaderMeta>> {
    let mut r = StreamReader::open(path, 0)?;
    if r.skip_ws()? != Some(b'{') {
        return Ok(None);
    }
    let mut key_raw = Vec::with_capacity(64);
    let mut key_dec = Vec::with_capacity(64);
    loop {
        match r.skip_ws()? {
            Some(b'}') | None => return Ok(None),
            Some(b',') => continue,
            Some(b'"') => {}
            _ => return Ok(None),
        }
        if !r.read_json_string_into(&mut key_raw, &mut key_dec)? {
            return Ok(None);
        }
        if r.skip_ws()? != Some(b':') {
            return Ok(None);
        }
        let is_model = key_raw == b"model";
        let Some(first) = r.skip_ws()? else {
            return Ok(None);
        };
        if !is_model {
            if !r.skip_json_value(first)? {
                return Ok(None);
            }
            continue;
        }
        if first != b'{' {
            return Ok(None);
        }

        // Inside "model" object
        let mut model_type: Option<String> = None;
        let mut unk_id: Option<u32> = None;
        let mut num_buf = Vec::with_capacity(32);
        let mut val_raw = Vec::with_capacity(64);
        let mut val_dec = Vec::with_capacity(64);
        loop {
            match r.skip_ws()? {
                Some(b'}') | None => return Ok(None),
                Some(b',') => continue,
                Some(b'"') => {}
                _ => return Ok(None),
            }
            if !r.read_json_string_into(&mut key_raw, &mut key_dec)? {
                return Ok(None);
            }
            if r.skip_ws()? != Some(b':') {
                return Ok(None);
            }
            let Some(vf) = r.skip_ws()? else {
                return Ok(None);
            };
            match key_raw.as_slice() {
                b"type" => {
                    if vf != b'"' || !r.read_json_string_into(&mut val_raw, &mut val_dec)? {
                        return Ok(None);
                    }
                    let s = if val_raw.contains(&b'\\') {
                        std::str::from_utf8(&val_dec).ok()
                    } else {
                        std::str::from_utf8(&val_raw).ok()
                    };
                    model_type = s.map(str::to_string);
                }
                b"unk_id" => {
                    if vf == b'n' {
                        if !r.skip_json_value(vf)? {
                            return Ok(None);
                        }
                    } else {
                        let Some(delim) = r.read_number_bytes(vf, &mut num_buf)? else {
                            return Ok(None);
                        };
                        unk_id = std::str::from_utf8(&num_buf)
                            .ok()
                            .and_then(|s| s.parse::<u32>().ok());
                        if matches!(delim, b'}') {
                            return Ok(None);
                        }
                    }
                }
                b"vocab" => {
                    let Some(mtype) = model_type.as_deref() else {
                        // Unusual ordering (`vocab` before `type`); defer to DOM fallback.
                        return Ok(None);
                    };
                    let format = match vf {
                        b'[' => VocabFormat::Array,
                        b'{' => VocabFormat::Object,
                        _ => return Ok(None),
                    };
                    let mode = if matches!(format, VocabFormat::Array)
                        && mtype.eq_ignore_ascii_case("Unigram")
                    {
                        TokenizerMode::Unigram
                    } else {
                        TokenizerMode::WordOrSubword
                    };
                    return Ok(Some(ModelHeaderMeta {
                        mode,
                        unk_id,
                        format,
                        vocab_after_delim_offset: r.offset(),
                    }));
                }
                _ => {
                    if !r.skip_json_value(vf)? {
                        return Ok(None);
                    }
                }
            }
        }
    }
}

/// Fast streaming full loader for HuggingFace `tokenizer.json` (zero `serde_json::Value` DOM).
fn try_stream_load_tokenizer_json(path: &Path) -> EmbedResult<Option<LoadedTokenizer>> {
    let Some(meta) = locate_model_vocab(path)? else {
        return Ok(None);
    };
    let file_len = std::fs::metadata(path)?.len();
    let est_entries = (file_len.saturating_sub(meta.vocab_after_delim_offset) / 36) as usize;
    let mut r = StreamReader::open(path, meta.vocab_after_delim_offset)?;
    let mut raw = Vec::with_capacity(64);
    let mut dec = Vec::with_capacity(64);
    let mut num_buf = Vec::with_capacity(32);

    match meta.format {
        VocabFormat::Array => {
            let mut vocab = HashMap::with_capacity(est_entries);
            let mut scores = Vec::with_capacity(est_entries);
            let mut max_token_chars = 0usize;
            let mut idx = 0u32;

            loop {
                match r.skip_ws()? {
                    Some(b']') => break,
                    Some(b',') => continue,
                    Some(b'[') => {}
                    _ => return Ok(None),
                }
                if r.skip_ws()? != Some(b'"') {
                    return Ok(None);
                }
                let Some(had_esc) = r.read_json_string_raw(&mut raw)? else {
                    return Ok(None);
                };
                let bytes: &[u8] = if had_esc {
                    dec.clear();
                    if unescape_json_bytes(&raw, &mut dec).is_none() {
                        return Ok(None);
                    }
                    &dec
                } else {
                    &raw
                };
                let Ok(tok_str) = std::str::from_utf8(bytes) else {
                    return Ok(None);
                };
                if r.skip_ws()? != Some(b',') {
                    return Ok(None);
                }
                let Some(nf) = r.skip_ws()? else {
                    return Ok(None);
                };
                let Some(delim) = r.read_number_bytes(nf, &mut num_buf)? else {
                    return Ok(None);
                };
                let score = std::str::from_utf8(&num_buf)
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(-20.0);
                let end_byte = if delim == b']' {
                    b']'
                } else if matches!(delim, b' ' | b'\t' | b'\r' | b'\n') {
                    r.skip_ws()?.unwrap_or(0)
                } else {
                    return Ok(None);
                };
                if end_byte != b']' {
                    return Ok(None);
                }
                max_token_chars = max_token_chars.max(tok_str.chars().count());
                vocab.insert(tok_str.to_string(), idx);
                scores.push(score);
                idx += 1;
            }
            Ok(Some(LoadedTokenizer {
                vocab,
                scores: Some(ScoreTable::Dense(scores)),
                unk_id: meta.unk_id,
                max_token_chars,
                mode: meta.mode,
            }))
        }
        VocabFormat::Object => {
            let mut vocab = HashMap::with_capacity(est_entries);
            let mut max_token_chars = 0usize;
            loop {
                match r.skip_ws()? {
                    Some(b'}') => break,
                    Some(b',') => continue,
                    Some(b'"') => {}
                    _ => return Ok(None),
                }
                let Some(had_esc) = r.read_json_string_raw(&mut raw)? else {
                    return Ok(None);
                };
                let bytes: &[u8] = if had_esc {
                    dec.clear();
                    if unescape_json_bytes(&raw, &mut dec).is_none() {
                        return Ok(None);
                    }
                    &dec
                } else {
                    &raw
                };
                let Ok(tok_str) = std::str::from_utf8(bytes) else {
                    return Ok(None);
                };
                if r.skip_ws()? != Some(b':') {
                    return Ok(None);
                }
                let Some(nf) = r.skip_ws()? else {
                    return Ok(None);
                };
                let Some(delim) = r.read_number_bytes(nf, &mut num_buf)? else {
                    return Ok(None);
                };
                let Some(id) = std::str::from_utf8(&num_buf)
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                else {
                    return Ok(None);
                };
                max_token_chars = max_token_chars.max(tok_str.chars().count());
                vocab.insert(tok_str.to_string(), id);
                if delim == b'}' {
                    break;
                }
            }
            Ok(Some(LoadedTokenizer {
                vocab,
                scores: None,
                unk_id: meta.unk_id,
                max_token_chars,
                mode: meta.mode,
            }))
        }
    }
}

/// Collect the complete set of candidate vocab token byte slices that `tokenize_unigram`
/// or `tokenize_words` could possibly look up for `texts`.
fn collect_candidate_tokens(texts: &[&str], mode: TokenizerMode) -> HashSet<Vec<u8>> {
    let mut cands = HashSet::new();
    match mode {
        TokenizerMode::Unigram => {
            for text in texts {
                for piece in text.split_whitespace() {
                    let mut normalized = String::with_capacity(piece.len() + 3);
                    normalized.push('▁');
                    normalized.push_str(piece);
                    let chars: Vec<char> = normalized.chars().collect();
                    let n = chars.len();
                    let mut byte_pos = Vec::with_capacity(n + 1);
                    byte_pos.push(0usize);
                    for ch in &chars {
                        byte_pos.push(byte_pos.last().copied().unwrap_or(0) + ch.len_utf8());
                    }
                    for i in 0..n {
                        let upper = (i + MAX_UNIGRAM_TOKEN_CHARS).min(n);
                        for j in (i + 1)..=upper {
                            cands.insert(normalized.as_bytes()[byte_pos[i]..byte_pos[j]].to_vec());
                        }
                    }
                }
            }
        }
        TokenizerMode::WordOrSubword => {
            let mut buf = String::new();
            let flush = |b: &mut String, out: &mut HashSet<Vec<u8>>| {
                if b.is_empty() {
                    return;
                }
                out.insert(b.as_bytes().to_vec());
                let chars: Vec<char> = b.chars().collect();
                let n = chars.len();
                for start in 0..n {
                    for end in (start + 1)..=n {
                        let piece: String = if start == 0 {
                            chars[start..end].iter().collect()
                        } else {
                            let mut s = String::from("##");
                            s.extend(&chars[start..end]);
                            s
                        };
                        out.insert(piece.into_bytes());
                    }
                }
                b.clear();
            };
            for text in texts {
                let lower = text.to_lowercase();
                for ch in lower.chars() {
                    if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                        buf.push(ch);
                    } else {
                        flush(&mut buf, &mut cands);
                        if !ch.is_whitespace() {
                            let mut single = [0u8; 4];
                            cands.insert(ch.encode_utf8(&mut single).as_bytes().to_vec());
                        }
                    }
                }
                flush(&mut buf, &mut cands);
            }
        }
    }
    cands
}

/// Zero-DOM streaming subset scan over `tokenizer.json`, extracting only tokens needed for
/// `texts` so cold CLI search allocates < 1 MB instead of loading 500k vocab entries.
fn load_tokenizer_subset_for_texts(path: &Path, texts: &[&str]) -> EmbedResult<LoadedTokenizer> {
    if let Ok(Some(meta)) = locate_model_vocab(path) {
        let cands = collect_candidate_tokens(texts, meta.mode);
        if cands.is_empty() {
            return Ok(LoadedTokenizer {
                vocab: HashMap::new(),
                scores: match meta.format {
                    VocabFormat::Array => Some(ScoreTable::Sparse(HashMap::new())),
                    VocabFormat::Object => None,
                },
                unk_id: meta.unk_id,
                max_token_chars: MAX_UNIGRAM_TOKEN_CHARS,
                mode: meta.mode,
            });
        }

        let max_len = cands.iter().map(|c| c.len()).max().unwrap_or(0);
        let mut first_byte_ok = [false; 256];
        for c in &cands {
            if let Some(&b) = c.first() {
                first_byte_ok[b as usize] = true;
            }
        }

        let mut r = StreamReader::open(path, meta.vocab_after_delim_offset)?;
        let mut raw = Vec::with_capacity(64);
        let mut dec = Vec::with_capacity(64);
        let mut num_buf = Vec::with_capacity(32);

        match meta.format {
            VocabFormat::Array => {
                let mut vocab = HashMap::new();
                let mut scores = HashMap::new();
                let mut max_token_chars = 0usize;
                let mut idx = 0u32;
                let mut ok = true;
                loop {
                    match r.skip_ws()? {
                        Some(b']') => break,
                        Some(b',') => continue,
                        Some(b'[') => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    if r.skip_ws()? != Some(b'"') {
                        ok = false;
                        break;
                    }
                    let Some(had_esc) = r.read_json_string_raw(&mut raw)? else {
                        ok = false;
                        break;
                    };
                    let matched = if !had_esc {
                        raw.len() <= max_len
                            && raw.first().is_some_and(|&b| first_byte_ok[b as usize])
                            && cands.contains(raw.as_slice())
                    } else {
                        dec.clear();
                        if unescape_json_bytes(&raw, &mut dec).is_none() {
                            ok = false;
                            break;
                        }
                        dec.len() <= max_len
                            && dec.first().is_some_and(|&b| first_byte_ok[b as usize])
                            && cands.contains(dec.as_slice())
                    };
                    if r.skip_ws()? != Some(b',') {
                        ok = false;
                        break;
                    }
                    let Some(nf) = r.skip_ws()? else {
                        ok = false;
                        break;
                    };
                    let Some(delim) = r.read_number_bytes(nf, &mut num_buf)? else {
                        ok = false;
                        break;
                    };
                    let end_byte = if delim == b']' {
                        b']'
                    } else if matches!(delim, b' ' | b'\t' | b'\r' | b'\n') {
                        r.skip_ws()?.unwrap_or(0)
                    } else {
                        ok = false;
                        break;
                    };
                    if end_byte != b']' {
                        ok = false;
                        break;
                    }
                    if matched {
                        let bytes = if had_esc {
                            dec.as_slice()
                        } else {
                            raw.as_slice()
                        };
                        if let Ok(tok_str) = std::str::from_utf8(bytes) {
                            let score = std::str::from_utf8(&num_buf)
                                .ok()
                                .and_then(|s| s.parse::<f32>().ok())
                                .unwrap_or(-20.0);
                            max_token_chars = max_token_chars.max(tok_str.chars().count());
                            vocab.insert(tok_str.to_string(), idx);
                            scores.insert(idx, score);
                        }
                    }
                    idx += 1;
                }
                if ok {
                    return Ok(LoadedTokenizer {
                        vocab,
                        scores: Some(ScoreTable::Sparse(scores)),
                        unk_id: meta.unk_id,
                        max_token_chars: max_token_chars.max(1),
                        mode: meta.mode,
                    });
                }
            }
            VocabFormat::Object => {
                let mut vocab = HashMap::new();
                let mut max_token_chars = 0usize;
                let mut ok = true;
                loop {
                    match r.skip_ws()? {
                        Some(b'}') => break,
                        Some(b',') => continue,
                        Some(b'"') => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    let Some(had_esc) = r.read_json_string_raw(&mut raw)? else {
                        ok = false;
                        break;
                    };
                    let matched = if !had_esc {
                        raw.len() <= max_len
                            && raw.first().is_some_and(|&b| first_byte_ok[b as usize])
                            && cands.contains(raw.as_slice())
                    } else {
                        dec.clear();
                        if unescape_json_bytes(&raw, &mut dec).is_none() {
                            ok = false;
                            break;
                        }
                        dec.len() <= max_len
                            && dec.first().is_some_and(|&b| first_byte_ok[b as usize])
                            && cands.contains(dec.as_slice())
                    };
                    if r.skip_ws()? != Some(b':') {
                        ok = false;
                        break;
                    }
                    let Some(nf) = r.skip_ws()? else {
                        ok = false;
                        break;
                    };
                    let Some(delim) = r.read_number_bytes(nf, &mut num_buf)? else {
                        ok = false;
                        break;
                    };
                    if matched {
                        let bytes = if had_esc {
                            dec.as_slice()
                        } else {
                            raw.as_slice()
                        };
                        if let (Ok(tok_str), Some(id)) = (
                            std::str::from_utf8(bytes),
                            std::str::from_utf8(&num_buf)
                                .ok()
                                .and_then(|s| s.parse::<u32>().ok()),
                        ) {
                            max_token_chars = max_token_chars.max(tok_str.chars().count());
                            vocab.insert(tok_str.to_string(), id);
                        }
                    }
                    if delim == b'}' {
                        break;
                    }
                }
                if ok {
                    return Ok(LoadedTokenizer {
                        vocab,
                        scores: None,
                        unk_id: meta.unk_id,
                        max_token_chars: max_token_chars.max(1),
                        mode: meta.mode,
                    });
                }
            }
        }
    }
    load_tokenizer_json_dom(path)
}

/// Fallback full `serde_json::Value` loader for non-standard `tokenizer.json` layouts.
fn load_tokenizer_json_dom(path: &Path) -> EmbedResult<LoadedTokenizer> {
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

    let vocab_val = model
        .get("vocab")
        .ok_or_else(|| EmbedError::InvalidInput("tokenizer.json missing 'model.vocab'".into()))?;

    let mut vocab = HashMap::new();
    let mut max_token_chars = 0usize;
    let mut scores = None;
    let mode;

    if let Some(arr) = vocab_val.as_array() {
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
        scores = Some(ScoreTable::Dense(sc));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::cosine_f32;

    fn test_temp_dir(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("test_tmp")
            .join(format!(
                "pf_m2v_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_test_npy_f16(path: &Path, rows: &[Vec<f32>]) {
        let n_rows = rows.len();
        let n_cols = rows[0].len();
        let mut hdr =
            format!("{{'descr': '<f2', 'fortran_order': False, 'shape': ({n_rows}, {n_cols}), }}");
        while (10 + hdr.len() + 1) % 64 != 0 {
            hdr.push(' ');
        }
        hdr.push('\n');
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        out.extend_from_slice(hdr.as_bytes());
        for row in rows {
            for &v in row {
                out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        std::fs::write(path, out).unwrap();
    }

    fn write_test_safetensors(path: &Path, dtype: &str, rows: &[Vec<f32>]) {
        let n_rows = rows.len();
        let n_cols = rows[0].len();
        let mut data = Vec::new();
        for row in rows {
            for &v in row {
                match dtype {
                    "F16" => data.extend_from_slice(&f32_to_f16(v).to_le_bytes()),
                    "F32" => data.extend_from_slice(&v.to_le_bytes()),
                    "BF16" => {
                        let bits = (v.to_bits() >> 16) as u16;
                        data.extend_from_slice(&bits.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
        }
        let header = serde_json::json!({
            "embeddings.weight": {
                "dtype": dtype,
                "shape": [n_rows, n_cols],
                "data_offsets": [0, data.len()]
            }
        })
        .to_string();
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    fn reference_full_load_encode(
        vocab: &[(&str, f32)],
        matrix: &[Vec<f32>],
        unk_id: u32,
        is_f16: bool,
        text: &str,
    ) -> Vec<f32> {
        let dim = matrix[0].len();
        let mut tok_map = HashMap::new();
        let mut flat = Vec::with_capacity(matrix.len() * dim);
        let mut max_chars = 0usize;
        let mut scores = Vec::new();
        for (i, (tok, sc)) in vocab.iter().enumerate() {
            tok_map.insert((*tok).to_string(), i as u32);
            scores.push(*sc);
            max_chars = max_chars.max(tok.chars().count());
            for &v in &matrix[i] {
                if is_f16 {
                    flat.push(f16_to_f32(f32_to_f16(v)));
                } else {
                    flat.push(v);
                }
            }
        }
        let ref_prov = Model2VecProvider {
            model_id: "ref".into(),
            model_dim: dim,
            out_dim: dim,
            vocab_size: matrix.len(),
            vocab: tok_map,
            scores: Some(ScoreTable::Dense(scores)),
            max_token_chars: max_chars,
            unk_id: Some(unk_id),
            mode: TokenizerMode::Unigram,
            matrix: MatrixData::F32(flat),
        };
        ref_prov.encode_one(text).unwrap()
    }

    #[test]
    fn pfm2v_f16_and_f32_roundtrip() {
        let dir = test_temp_dir("pfm2v");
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
        let dir = test_temp_dir("json");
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

    #[test]
    fn numeric_parity_file_backed_npy_and_safetensors_and_on_demand() {
        let vocab: Vec<(&str, f32)> = vec![
            ("[PAD]", -13.5),
            ("[UNK]", -13.5),
            ("▁ACL", -4.1),
            ("▁knee", -3.8),
            ("▁lig", -6.2),
            ("ament", -5.9),
            ("▁前交叉", -5.0),
            ("韧带", -5.1),
            ("▁quote\"x", -7.0),
        ];
        let matrix = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.1, -0.1, 0.2, 0.0],
            vec![0.9, 0.3, -0.2, 0.1],
            vec![0.8, 0.4, 0.0, -0.1],
            vec![0.5, 0.5, 0.2, 0.3],
            vec![0.4, 0.6, 0.1, 0.2],
            vec![0.2, -0.3, 0.8, 0.4],
            vec![0.1, -0.2, 0.9, 0.3],
            vec![-0.5, 0.2, 0.1, 0.7],
        ];
        let tok_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 0, "content": "[PAD]"}],
            "model": {
                "type": "Unigram",
                "unk_id": 1,
                "vocab": vocab.iter().map(|(t, s)| serde_json::json!([t, s])).collect::<Vec<_>>()
            }
        })
        .to_string();
        let queries = ["ACL knee ligament", "前交叉韧带", "quote\"x unknownword"];

        // 1. NPY FP16 lazy vs full-load reference
        let npy_dir = test_temp_dir("parity_npy");
        std::fs::write(npy_dir.join(TOKENIZER_FILENAME), &tok_json).unwrap();
        write_test_npy_f16(&npy_dir.join(FP16_MATRIX_FILENAME), &matrix);

        let lazy_npy = Model2VecProvider::load(&npy_dir, Some("m2v-npy"), None).unwrap();
        let on_demand_npy =
            Model2VecProvider::encode_texts_on_demand(&npy_dir, Some("m2v-npy"), None, &queries)
                .unwrap();
        for (i, q) in queries.iter().enumerate() {
            let expected = reference_full_load_encode(&vocab, &matrix, 1, true, q);
            let got_lazy = lazy_npy.encode_one(q).unwrap();
            let got_ondemand = &on_demand_npy[i];
            assert_eq!(got_lazy, expected, "lazy npy mismatch for '{q}'");
            assert_eq!(got_ondemand, &expected, "on-demand npy mismatch for '{q}'");
        }
        let _ = std::fs::remove_dir_all(&npy_dir);

        // 2. SafeTensors FP16 & F32 lazy + on-demand vs full-load reference
        for dtype in ["F16", "F32"] {
            let st_dir = test_temp_dir(&format!("parity_st_{dtype}"));
            std::fs::write(st_dir.join(TOKENIZER_FILENAME), &tok_json).unwrap();
            write_test_safetensors(&st_dir.join(SAFETENSORS_FILENAME), dtype, &matrix);

            let lazy_st = Model2VecProvider::load(&st_dir, Some("m2v-st"), None).unwrap();
            let od_st =
                Model2VecProvider::encode_texts_on_demand(&st_dir, Some("m2v-st"), None, &queries)
                    .unwrap();
            for (i, q) in queries.iter().enumerate() {
                let expected = reference_full_load_encode(&vocab, &matrix, 1, dtype == "F16", q);
                let got_lazy = lazy_st.encode_one(q).unwrap();
                assert_eq!(got_lazy, expected, "lazy st {dtype} mismatch for '{q}'");
                assert_eq!(
                    &od_st[i], &expected,
                    "on-demand st {dtype} mismatch for '{q}'"
                );
            }
            let _ = std::fs::remove_dir_all(&st_dir);
        }

        // 3. SafeTensors with WordPiece object vocab (tests object subset scanner too)
        let wp_dir = test_temp_dir("parity_wp");
        let wp_tok = serde_json::json!({
            "model": {
                "type": "WordPiece",
                "unk_id": 0,
                "vocab": {"[UNK]": 0, "acl": 1, "knee": 2, "pain": 3, "##s": 4}
            }
        })
        .to_string();
        let wp_mat = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        std::fs::write(wp_dir.join(TOKENIZER_FILENAME), wp_tok).unwrap();
        write_test_safetensors(&wp_dir.join(SAFETENSORS_FILENAME), "F16", &wp_mat);
        let full_wp = Model2VecProvider::load(&wp_dir, None, None).unwrap();
        let od_wp =
            Model2VecProvider::encode_texts_on_demand(&wp_dir, None, None, &["ACL knees pain"])
                .unwrap();
        assert_eq!(od_wp[0], full_wp.encode_one("ACL knees pain").unwrap());
        let _ = std::fs::remove_dir_all(&wp_dir);
    }

    #[test]
    fn concurrent_file_backed_encode_batch() {
        let dir = test_temp_dir("concurrent");
        let vocab: Vec<(String, Vec<f32>)> = (0..64)
            .map(|i| {
                (
                    format!("tok{i}"),
                    vec![(i as f32) * 0.1, 1.0, -(i as f32) * 0.05, 0.5],
                )
            })
            .collect();
        Model2VecProvider::write_pfm2v(&dir.join(PFM2V_FILENAME), &vocab, true).unwrap();
        let prov = Model2VecProvider::load(&dir, Some("conc"), None).unwrap();
        let texts: Vec<String> = (0..200)
            .map(|i| format!("tok{} tok{} tok{}", i % 64, (i * 7) % 64, (i * 13) % 64))
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let batch = prov.encode_batch(&refs).unwrap();
        assert_eq!(batch.len(), texts.len());
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(batch[i], prov.encode_one(t).unwrap());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
