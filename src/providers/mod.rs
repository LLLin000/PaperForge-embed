//! Pluggable embedding providers and fast SIMD-friendly vector math helpers.

pub mod hash;
pub mod model2vec;
pub mod openai;

use crate::error::EmbedResult;

/// Host-agnostic embedding provider interface.
pub trait EmbeddingProvider: Send + Sync {
    /// Canonical provider identifier (`"model2vec"`, `"hash"`, `"openai"`).
    fn provider_id(&self) -> &str;

    /// Model name/identifier recorded in index metadata for identity verification.
    fn model_name(&self) -> &str;

    /// Output vector dimensionality.
    fn dimension(&self) -> usize;

    /// Encode a single text into an L2-normalized embedding vector.
    fn encode_one(&self, text: &str) -> EmbedResult<Vec<f32>> {
        let mut batch = self.encode_batch(&[text])?;
        Ok(batch.pop().unwrap_or_default())
    }

    /// Encode a batch of texts into L2-normalized embedding vectors.
    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>>;
}

/// Convert IEEE-754 binary16 (`f16`) bits into `f32` without external crates.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal number -> normalize
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Convert `f32` into IEEE-754 binary16 (`f16`) bits (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00; // NaN
        }
        return sign | 0x7C00; // Inf
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half = (m + (1 << (shift - 1))) >> shift;
        return sign | (half as u16);
    }
    let rounded = mant + 0x0000_1000;
    if (rounded & 0x0080_0000) != 0 {
        let bumped = new_exp + 1;
        if bumped >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((bumped as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Convert bfloat16 bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// L2-normalize a slice in place. Zero/near-zero vectors remain zero.
#[inline]
pub fn l2_normalize(vec: &mut [f32]) {
    let mut sum_sq = 0.0f32;
    for &x in vec.iter() {
        sum_sq += x * x;
    }
    if sum_sq > 1e-24 {
        let inv = 1.0 / sum_sq.sqrt();
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

/// Unrolled 8-wide dot product that auto-vectorizes cleanly with LLVM AVX2/NEON.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for c in 0..chunks {
        let base = c * 8;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
        s4 += a[base + 4] * b[base + 4];
        s5 += a[base + 5] * b[base + 5];
        s6 += a[base + 6] * b[base + 6];
        s7 += a[base + 7] * b[base + 7];
    }
    let mut total = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..n {
        total += a[i] * b[i];
    }
    total
}

/// Cosine similarity between two vectors (falls back gracefully on mismatch/zero norm).
#[inline]
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot = dot_f32(a, b);
    let na = dot_f32(a, a);
    let nb = dot_f32(b, b);
    if na <= 1e-24 || nb <= 1e-24 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Quantize an L2-normalized `f32` vector into symmetric `i8` + scale factor.
pub fn quantize_i8(vec: &[f32]) -> (Vec<i8>, f32) {
    let max_abs = vec.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if max_abs <= 1e-12 {
        return (vec![0i8; vec.len()], 0.0);
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    let q = vec
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// Fast quantized dot product for symmetric `i8` vectors.
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8], scale_a: f32, scale_b: f32) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        acc += (a[i] as i32) * (b[i] as i32);
    }
    (acc as f32) * scale_a * scale_b
}

/// Pack an `f32` slice into little-endian bytes for compact SQLite BLOB storage.
pub fn encode_f32_blob(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &x in vec {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    bytes
}

/// Decode little-endian bytes into an `f32` vector.
pub fn decode_f32_blob(bytes: &[u8]) -> Vec<f32> {
    let count = bytes.len() / 4;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_and_bf16() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 3.25, -0.001953125] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() < 1e-3, "v={v} back={back}");
        }
        assert!((bf16_to_f32(0x3F80) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_and_i8_quantization_accuracy() {
        let mut a = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        let mut b = vec![0.1, 0.25, 0.28, 0.42, 0.5, 0.55, 0.72, 0.79, 0.91];
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        let exact = dot_f32(&a, &b);
        let (qa, sa) = quantize_i8(&a);
        let (qb, sb) = quantize_i8(&b);
        let approx = dot_i8(&qa, &qb, sa, sb);
        assert!(
            (exact - approx).abs() < 0.01,
            "exact={exact} approx={approx}"
        );
    }
}
