# PaperForge-embed

Blazing-fast, single-binary, zero-Python Rust hybrid retrieval, embedding, and reranking engine for **PaperForge** speaking **PaperForge SDK Protocol `0.1.0`**.

Licensed under **Apache-2.0**.

## Capabilities

- **Zero-Python static Model2Vec inference (`Model2VecProvider`)**:
  - Compact binary `.pfm2v` (F16/F32)
  - Compact JSON static tables (`model2vec.json`)
  - NumPy `.npy` (`<f2` / `<f4`) + HuggingFace `tokenizer.json` (loads `minishlab/potion-multilingual-128M/embeddings.fp16.npy` directly with a pure-Rust Unigram Viterbi tokenizer)
  - SafeTensors `model.safetensors` (`F32` / `F16` / `BF16`) + `tokenizer.json`
  - **On-demand file-backed FP16/BF16/F32 row lookup**: binary embedding matrices are never materialized as full 256/512 MB arrays in heap RAM. Cold CLI `search` also streams `tokenizer.json` for query candidate tokens only, keeping cold RSS minimal while producing bit-for-bit identical embeddings.
- **Unified `--model-dir` resolution**:
  - All subcommands (`doctor`, `models`, `index`, `search`, `serve`) accept **both** a parent cache root directory (e.g. `~/.paperforge/models` containing `<model_name>/` or `potion-multilingual-128M/`) **and** a leaf model directory (containing `model.pfm2v`, `model2vec.json`, `model.safetensors`, `embeddings.fp16.npy`, `tokenizer.json`, or `config.json`).
- **Warm `--stdio` NDJSON serving (`serve --stdio`)**:
  - Keeps the tokenizer, file-backed matrix handle (with bounded decoded-row cache), and SQLite WAL connection warm across requests for sub-2 ms hybrid searches.
  - Handles `ping`, `doctor`, `models`, `index` (JSONL `input` path or inline `units`), `search`, `relations`, and `shutdown`.
- **Zero-download offline fallback (`DeterministicHashProvider`)**: FNV-1a signed word + character-trigram + CJK unigram/bigram hashing, L2-normalized.
- **OpenAI-compatible HTTP `/embeddings` (`OpenAiCompatibleProvider`)**: `ureq` with TLS, batching, retry/backoff, `PAPERFORGE_EMBED_API_KEY` env-only credentials (never argv), keyless loopback endpoints (`127.0.0.1`, `localhost`, `::1`).
- **SQLite WAL + FTS5 incremental storage**:
  - Host-agnostic units (`doc_id`, `unit_id`, `kind`, `section_path`, `page`, `block_id`, `text`, `metadata`; also aliases legacy Python fields).
  - Content-hash (`sha256`) incremental upsert per `doc_id`: skips unchanged units, atomically replaces changed/removed units.
  - Graceful `--cancel-stdin` (`cancel\n` -> exit `130`) and JSONL progress events (`{"event":"index_progress",...}` on stderr).
- **Full-union hybrid search & reranking**:
  - Medical abbreviation & synonym query expansion (`query_rewrite.rs`) + CJK bigram/unigram FTS5 tokenization.
  - Adaptive RRF over `(BM25, Body Vector, Object Vector)` — never drops pure semantic hits on BM25 miss; falls back cleanly to BM25 when no vectors exist.
  - Contiguous `f32` cosine scan with `rayon` parallelism.
  - Per-document diversity cap (`--max-per-doc`), `CrossSignalReranker` (`--rerank`), and optional `onnx` feature stub.
- **Document similarity (`relations`)**: mean-pooled L2-normalized doc embeddings with deterministic `(-score, doc_id)` tie-breaking.

## CLI

```bash
paperforge-embed --version
paperforge-embed capabilities --json
paperforge-embed doctor --json
paperforge-embed models --json
paperforge-embed index units.jsonl --db index.db --provider hash --json --progress --cancel-stdin
paperforge-embed search "ACL repair" --db index.db --mode hybrid --rewrite --limit 10 --json
paperforge-embed relations doc_001 --db index.db --limit 5 --json
paperforge-embed serve --stdio --db index.db --provider model2vec --model-dir ~/.paperforge/models
```

Both parent cache roots and leaf model directories work identically for `--model-dir`:

```bash
paperforge-embed models --model-dir ~/.paperforge/models --json
paperforge-embed models --model-dir ~/.paperforge/models/potion-multilingual-128M --json
paperforge-embed search "ACL repair" --db index.db --provider model2vec --model-dir ~/.paperforge/models --json
paperforge-embed search "ACL repair" --db index.db --provider model2vec --model-dir ~/.paperforge/models/potion-multilingual-128M --json
```

Example `serve --stdio` NDJSON session:

```json
{"id":"1","op":"ping"}
{"id":"2","op":"search","query":"ACL repair","mode":"hybrid","limit":5}
{"id":"3","op":"shutdown"}
```

## Build & Verify

```bash
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --release --test bench_release -- --nocapture
```
