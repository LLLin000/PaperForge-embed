//! Error types and mapping to PaperForge SDK Protocol 0.1.0 error codes.

use thiserror::Error;

/// Canonical SDK Protocol 0.1.0 error codes used by `paperforge-embed`.
pub mod codes {
    pub const INVALID_INPUT: &str = "invalid_input";
    pub const UNSUPPORTED: &str = "unsupported";
    pub const NOT_FOUND: &str = "not_found";
    pub const AUTH_MISSING: &str = "auth_missing";
    pub const CONFIG_ERROR: &str = "config_error";
    pub const PROVIDER_ERROR: &str = "provider_error";
    pub const RATE_LIMITED: &str = "rate_limited";
    pub const TIMEOUT: &str = "timeout";
    pub const NETWORK_ERROR: &str = "network_error";
    pub const VERIFICATION_FAILED: &str = "verification_failed";
    pub const CANCELLED: &str = "cancelled";
    pub const INTERNAL: &str = "internal";
}

#[derive(Debug, Error)]
pub enum EmbedError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("unsupported: {0}")]
    Unsupported(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("missing API credentials: {0}")]
    AuthMissing(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("provider error: {0}")]
    Provider(String),

    #[error("rate limited: {0}")]
    RateLimited(String),

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("network error: {0}")]
    Network(String),

    #[error("verification failed: {0}")]
    VerificationFailed(String),

    #[error("cancelled by caller")]
    Cancelled,

    #[error("storage error: {0}")]
    Storage(#[from] rusqlite::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("internal error: {0}")]
    Internal(String),
}

impl EmbedError {
    pub fn sdk_code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) | Self::Json(_) => codes::INVALID_INPUT,
            Self::Unsupported(_) => codes::UNSUPPORTED,
            Self::NotFound(_) => codes::NOT_FOUND,
            Self::AuthMissing(_) => codes::AUTH_MISSING,
            Self::Config(_) => codes::CONFIG_ERROR,
            Self::Provider(_) => codes::PROVIDER_ERROR,
            Self::RateLimited(_) => codes::RATE_LIMITED,
            Self::Timeout(_) => codes::TIMEOUT,
            Self::Network(_) => codes::NETWORK_ERROR,
            Self::VerificationFailed(_) => codes::VERIFICATION_FAILED,
            Self::Cancelled => codes::CANCELLED,
            Self::Storage(_) | Self::Io(_) | Self::Internal(_) => codes::INTERNAL,
        }
    }

    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::RateLimited(_) | Self::Timeout(_) | Self::Network(_)
        )
    }

    pub fn remediation(&self) -> Option<&'static str> {
        match self {
            Self::AuthMissing(_) => {
                Some("Set PAPERFORGE_EMBED_API_KEY in the process environment (never pass keys on argv).")
            }
            Self::NotFound(_) => Some("Verify the file path or run `paperforge-embed models --json`."),
            Self::RateLimited(_) => Some("Wait briefly and retry, or lower --batch-size."),
            Self::VerificationFailed(_) => Some("Re-download the model file and verify its SHA-256 checksum."),
            Self::Cancelled => Some("Re-run the command to resume incremental indexing from the last committed doc."),
            _ => None,
        }
    }
}

/// Redact bearer tokens, `sk-...` keys, and common secret assignments from error strings.
pub fn redact_secrets(input: &str) -> String {
    let mut out = input.to_string();
    // Redact Bearer <token>
    for prefix in ["Bearer ", "bearer ", "BEARER "] {
        let mut search_from = 0;
        while let Some(pos) = out[search_from..].find(prefix) {
            let abs = search_from + pos + prefix.len();
            let end = out[abs..]
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';' | ')'))
                .map(|i| abs + i)
                .unwrap_or(out.len());
            if end > abs {
                out.replace_range(abs..end, "[REDACTED]");
                search_from = abs + "[REDACTED]".len();
            } else {
                search_from = abs;
            }
        }
    }
    // Redact sk-... tokens of length >= 16
    let mut i = 0;
    while i + 3 < out.len() {
        let slice = &out[i..];
        let is_boundary = i == 0
            || !out[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_boundary && slice.starts_with("sk-") {
            let end = slice
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                .map(|p| i + p)
                .unwrap_or(out.len());
            if end - i >= 16 {
                out.replace_range(i..end, "sk-[REDACTED]");
                i += "sk-[REDACTED]".len();
                continue;
            }
        }
        if let Some(ch) = slice.chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

impl From<rusqlite::types::FromSqlError> for EmbedError {
    fn from(err: rusqlite::types::FromSqlError) -> Self {
        Self::Internal(format!("sqlite column conversion error: {err}"))
    }
}

pub type EmbedResult<T> = Result<T, EmbedError>;
