//! `paperforge-embed`: blazing-fast, zero-Python Rust hybrid retrieval, embedding, and reranking engine.

pub mod cli;
pub mod error;
pub mod models;
pub mod protocol;
pub mod providers;
pub mod query_rewrite;
pub mod reranker;
pub mod serve;
pub mod store;
pub mod units;

pub use error::{EmbedError, EmbedResult};
pub use models::{
    is_model_leaf_dir, list_model_profiles, list_model_profiles_for, resolve_model_leaf_dir,
    resolve_models_dir, resolve_models_root, run_doctor, run_doctor_for, DoctorReport,
    ModelProfile,
};
pub use protocol::{
    Artifact, ErrorInfo, ProgressEmitter, RunResult, ToolCapability, PROTOCOL_VERSION,
};
pub use providers::hash::DeterministicHashProvider;
pub use providers::model2vec::Model2VecProvider;
pub use providers::openai::{OpenAiCompatibleProvider, OpenAiConfig};
pub use providers::EmbeddingProvider;
pub use query_rewrite::{augment_text_for_fts, expand_query, has_cjk, tokenize_for_fts};
pub use reranker::{
    detect_query_intent, fuse_and_rank, CandidateChannels, CrossSignalReranker, NoOpReranker,
    QueryIntent, Reranker, RetrievalPolicy, SearchHit,
};
pub use store::{
    InMemoryVectorIndex, IndexStats, IndexStore, RelationHit, SearchMode, SearchQuery,
};
pub use units::{estimate_tokens, RetrievalUnit, UnitKind};
