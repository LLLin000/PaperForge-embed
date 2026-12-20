//! PaperForge SDK Protocol 0.1.0 JSON/JSONL envelopes, progress emitter, and stdin cancel watcher.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{redact_secrets, EmbedError};

pub const PROTOCOL_VERSION: &str = "0.1.0";
pub const TOOL_NAME: &str = "embed";
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");

pub const EXIT_OK: i32 = 0;
pub const EXIT_ERROR: i32 = 1;
pub const EXIT_CANCELLED: i32 = 130;

pub const STATUS_SUCCEEDED: &str = "succeeded";
pub const STATUS_PARTIAL: &str = "partial";
pub const STATUS_FAILED: &str = "failed";
pub const STATUS_CANCELLED: &str = "cancelled";

pub const STATE_STARTED: &str = "started";
pub const STATE_PROGRESS: &str = "progress";
pub const STATE_DONE: &str = "done";
pub const STATE_FAILED: &str = "failed";
pub const STATE_CANCELLED: &str = "cancelled";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub role: String,
    pub path: String,
    pub media_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorInfo {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    pub retryable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remediation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

impl ErrorInfo {
    pub fn from_error(err: &EmbedError, stage: Option<&str>) -> Self {
        Self {
            code: err.sdk_code().to_string(),
            message: redact_secrets(&err.to_string()),
            stage: stage.map(str::to_string),
            retryable: err.retryable(),
            remediation: err.remediation().map(str::to_string),
            details: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResult {
    pub protocol_version: String,
    pub tool: String,
    pub tool_version: String,
    pub job_id: String,
    pub status: String,
    pub artifacts: Vec<Artifact>,
    #[serde(default)]
    pub metrics: Value,
    #[serde(default)]
    pub warnings: Vec<String>,
    pub error: Option<ErrorInfo>,
    #[serde(default)]
    pub metadata: Value,
}

impl RunResult {
    pub fn ok(job_id: String, artifacts: Vec<Artifact>, metrics: Value, metadata: Value) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION.to_string(),
            tool: TOOL_NAME.to_string(),
            tool_version: TOOL_VERSION.to_string(),
            job_id,
            status: STATUS_SUCCEEDED.to_string(),
            artifacts,
            metrics,
            warnings: Vec::new(),
            error: None,
            metadata,
        }
    }

    pub fn from_error(job_id: String, err: &EmbedError, stage: &str, duration_ms: u64) -> Self {
        let status = if matches!(err, EmbedError::Cancelled) {
            STATUS_CANCELLED
        } else {
            STATUS_FAILED
        };
        Self {
            protocol_version: PROTOCOL_VERSION.to_string(),
            tool: TOOL_NAME.to_string(),
            tool_version: TOOL_VERSION.to_string(),
            job_id,
            status: status.to_string(),
            artifacts: Vec::new(),
            metrics: json!({ "duration_ms": duration_ms }),
            warnings: Vec::new(),
            error: Some(ErrorInfo::from_error(err, Some(stage))),
            metadata: json!({}),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCapability {
    pub protocol_version: String,
    pub tool: String,
    pub tool_version: String,
    pub operations: Vec<String>,
    pub available: bool,
    pub supports_progress: bool,
    pub supports_cancel: bool,
    #[serde(default)]
    pub details: Value,
}

/// Generate a deterministic-length hex job ID from monotonic timestamp + PID.
pub fn new_job_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed) as u128;
    format!("{:016x}{:08x}{:08x}", nanos as u64, pid as u32, seq as u32)
}

/// Format current UTC time as RFC 3339 / ISO-8601 (`YYYY-MM-DDTHH:MM:SS.mmmZ`) with zero external deps.
pub fn utc_now_iso() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = sod / 3_600;
    let min = (sod % 3_600) / 60;
    let sec = sod % 60;
    // Howard Hinnant civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

/// Thread-safe JSONL progress event emitter writing to stderr so stdout remains pure JSON.
#[derive(Clone)]
pub struct ProgressEmitter {
    enabled: bool,
    job_id: String,
    seq: Arc<AtomicU64>,
}

impl ProgressEmitter {
    pub fn new(enabled: bool, job_id: String) -> Self {
        Self {
            enabled,
            job_id,
            seq: Arc::new(AtomicU64::new(1)),
        }
    }

    pub fn emit(&self, event_name: &str, stage: &str, state: &str, payload: Value) {
        if !self.enabled {
            return;
        }
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let line = json!({
            "event": event_name,
            "protocol_version": PROTOCOL_VERSION,
            "tool": TOOL_NAME,
            "job_id": self.job_id,
            "seq": seq,
            "timestamp": utc_now_iso(),
            "stage": stage,
            "state": state,
            "payload": payload,
        });
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "{line}");
        let _ = stderr.flush();
    }
}

/// Spawns a lightweight background thread watching stdin for `cancel\n`.
pub fn spawn_cancel_watcher(enabled: bool) -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    if !enabled {
        return flag;
    }
    let worker_flag = Arc::clone(&flag);
    let _ = std::thread::Builder::new()
        .name("pf-embed-cancel-stdin".to_string())
        .spawn(move || {
            let stdin = io::stdin();
            let mut line = String::new();
            let mut lock = stdin.lock();
            loop {
                line.clear();
                match lock.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let cmd = line.trim();
                        if cmd.eq_ignore_ascii_case("cancel") || cmd.contains("\"cancel\"") {
                            worker_flag.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    flag
}
