//! OpenAI-compatible HTTP `/embeddings` provider via `ureq`.
//!
//! Reads the API key strictly from `PAPERFORGE_EMBED_API_KEY` (never argv),
//! allows keyless loopback endpoints (`127.0.0.1`, `localhost`, `::1`),
//! supports batching, optional Matryoshka `dimensions`, and retry with backoff.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{redact_secrets, EmbedError, EmbedResult};
use crate::providers::{l2_normalize, EmbeddingProvider};

pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_OPENAI_MODEL: &str = "text-embedding-3-small";
pub const API_KEY_ENV: &str = "PAPERFORGE_EMBED_API_KEY";

#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub dimensions: Option<usize>,
    pub batch_size: usize,
    pub max_retries: usize,
    pub timeout_secs: u64,
}

impl Default for OpenAiConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_OPENAI_BASE_URL.to_string(),
            model: DEFAULT_OPENAI_MODEL.to_string(),
            api_key: std::env::var(API_KEY_ENV)
                .ok()
                .filter(|s| !s.trim().is_empty()),
            dimensions: None,
            batch_size: 64,
            max_retries: 3,
            timeout_secs: 60,
        }
    }
}

pub fn is_local_keyless_endpoint(base_url: &str) -> bool {
    let trimmed = base_url.trim().to_ascii_lowercase();
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(&trimmed);
    let authority = without_scheme.split('/').next().unwrap_or("");
    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

#[derive(Debug)]
pub struct OpenAiCompatibleProvider {
    config: OpenAiConfig,
    endpoint: String,
    dim: std::sync::atomic::AtomicUsize,
}

impl OpenAiCompatibleProvider {
    pub fn new(config: OpenAiConfig) -> EmbedResult<Self> {
        let base = config.base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            return Err(EmbedError::Config(
                "Empty OpenAI-compatible base_url".into(),
            ));
        }
        if config.api_key.is_none() && !is_local_keyless_endpoint(base) {
            return Err(EmbedError::AuthMissing(format!(
                "{API_KEY_ENV} is required for non-local endpoint {base}"
            )));
        }
        let endpoint = if base.ends_with("/embeddings") {
            base.to_string()
        } else {
            format!("{base}/embeddings")
        };
        let initial_dim = config.dimensions.unwrap_or(0);
        Ok(Self {
            config,
            endpoint,
            dim: std::sync::atomic::AtomicUsize::new(initial_dim),
        })
    }

    fn post_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        #[derive(Serialize)]
        struct Req<'a> {
            model: &'a str,
            input: &'a [&'a str],
            #[serde(skip_serializing_if = "Option::is_none")]
            dimensions: Option<usize>,
        }
        #[derive(Deserialize)]
        struct Resp {
            data: Vec<Item>,
        }
        #[derive(Deserialize)]
        struct Item {
            index: usize,
            embedding: Vec<f32>,
        }

        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(self.config.timeout_secs))
            .build();
        let body = Req {
            model: &self.config.model,
            input: texts,
            dimensions: self.config.dimensions,
        };

        let mut last_err: Option<EmbedError> = None;
        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let backoff_ms = 250u64 * (1u64 << (attempt - 1).min(5));
                std::thread::sleep(Duration::from_millis(backoff_ms));
            }
            let mut req = agent
                .post(&self.endpoint)
                .set("Content-Type", "application/json");
            if let Some(key) = &self.config.api_key {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
            match req.send_json(&body) {
                Ok(resp) => {
                    let parsed: Resp = resp.into_json().map_err(|e| {
                        EmbedError::Provider(format!(
                            "Invalid JSON response from {}: {e}",
                            self.endpoint
                        ))
                    })?;
                    let mut items = parsed.data;
                    items.sort_by_key(|i| i.index);
                    if items.len() != texts.len() {
                        return Err(EmbedError::Provider(format!(
                            "Embedding count mismatch: sent {}, received {}",
                            texts.len(),
                            items.len()
                        )));
                    }
                    let mut out = Vec::with_capacity(items.len());
                    for mut item in items {
                        l2_normalize(&mut item.embedding);
                        if !item.embedding.is_empty() {
                            self.dim
                                .store(item.embedding.len(), std::sync::atomic::Ordering::Relaxed);
                        }
                        out.push(item.embedding);
                    }
                    return Ok(out);
                }
                Err(ureq::Error::Status(code, resp)) => {
                    let detail = resp.into_string().unwrap_or_default();
                    let msg =
                        redact_secrets(&format!("HTTP {code} from {}: {}", self.endpoint, detail));
                    if code == 429 {
                        last_err = Some(EmbedError::RateLimited(msg));
                        continue;
                    }
                    if code >= 500 {
                        last_err = Some(EmbedError::Provider(msg));
                        continue;
                    }
                    if code == 401 || code == 403 {
                        return Err(EmbedError::AuthMissing(msg));
                    }
                    return Err(EmbedError::Provider(msg));
                }
                Err(ureq::Error::Transport(t)) => {
                    let raw = redact_secrets(&t.to_string());
                    let lower = raw.to_ascii_lowercase();
                    last_err = Some(
                        if lower.contains("timeout") || lower.contains("timed out") {
                            EmbedError::Timeout(raw)
                        } else {
                            EmbedError::Network(raw)
                        },
                    );
                    continue;
                }
            }
        }
        Err(last_err.unwrap_or_else(|| EmbedError::Provider("OpenAI request failed".into())))
    }
}

impl EmbeddingProvider for OpenAiCompatibleProvider {
    fn provider_id(&self) -> &str {
        "openai"
    }

    fn model_name(&self) -> &str {
        &self.config.model
    }

    fn dimension(&self) -> usize {
        self.dim.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn encode_batch(&self, texts: &[&str]) -> EmbedResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let bs = self.config.batch_size.max(1);
        let mut all = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(bs) {
            all.extend(self.post_batch(chunk)?);
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_local_keyless_endpoints() {
        assert!(is_local_keyless_endpoint("http://127.0.0.1:11434/v1"));
        assert!(is_local_keyless_endpoint("http://localhost:8080/v1"));
        assert!(is_local_keyless_endpoint("http://[::1]:11434/v1"));
        assert!(!is_local_keyless_endpoint("https://api.openai.com/v1"));
    }

    #[test]
    fn refuses_remote_without_api_key() {
        let cfg = OpenAiConfig {
            api_key: None,
            ..Default::default()
        };
        let err = OpenAiCompatibleProvider::new(cfg).unwrap_err();
        assert_eq!(err.sdk_code(), "auth_missing");
    }
}
