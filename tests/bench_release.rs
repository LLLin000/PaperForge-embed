//! Release-mode benchmark: 1,000 docs / 10,000 units indexing + Model2Vec + hybrid search.
//!
//! Run with:
//!   cargo test --release --test bench_release -- --nocapture

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use paperforge_embed::protocol::ProgressEmitter;
use paperforge_embed::providers::model2vec::Model2VecProvider;
use paperforge_embed::providers::EmbeddingProvider;
use paperforge_embed::store::{InMemoryVectorIndex, IndexStore, SearchMode, SearchQuery};
use paperforge_embed::units::RetrievalUnit;
use serde_json::Value;

fn build_synthetic_model2vec(vocab_size: usize, dim: usize) -> Model2VecProvider {
    let mut map = std::collections::HashMap::with_capacity(vocab_size);
    let terms = [
        "anterior",
        "cruciate",
        "ligament",
        "reconstruction",
        "repair",
        "knee",
        "hip",
        "arthroplasty",
        "osteoarthritis",
        "fracture",
        "fixation",
        "thrombosis",
        "venous",
        "outcomes",
        "patients",
        "cohort",
        "randomized",
        "clinical",
        "trial",
        "survival",
        "follow-up",
        "months",
        "pain",
        "function",
        "score",
        "graft",
        "stability",
        "complication",
        "infection",
        "revision",
        "rehabilitation",
        "range",
        "motion",
        "index",
        "body",
        "mass",
    ];
    for i in 0..vocab_size {
        let key = if i < terms.len() {
            terms[i].to_string()
        } else {
            format!("term{i}")
        };
        let mut vec = vec![0.0f32; dim];
        let mut seed = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for v in &mut vec {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (((seed >> 33) as i32) as f32) / (i32::MAX as f32);
        }
        map.insert(key, vec);
    }
    Model2VecProvider::from_f32_map("bench-m2v-256", map, None).unwrap()
}

fn build_corpus(num_docs: usize, units_per_doc: usize) -> Vec<RetrievalUnit> {
    let templates = [
        "Anterior cruciate ligament reconstruction significantly improved knee stability and Lysholm scores at 24 months follow-up.",
        "Total hip arthroplasty reduced osteoarthritis pain with low revision rates in a multicenter cohort of elderly patients.",
        "Deep vein thrombosis and venous thromboembolism prophylaxis lowered complication rates after orthopedic surgery.",
        "Figure 2. Kaplan-Meier survival curve comparing graft revision and fixation failure across rehabilitation protocols.",
        "Table 1. Baseline body mass index, range of motion, and clinical outcomes across randomized trial arms.",
    ];
    let mut units = Vec::with_capacity(num_docs * units_per_doc);
    for d in 0..num_docs {
        let doc_id = format!("doc_{d:04}");
        for u in 0..units_per_doc {
            let tpl = templates[(d + u) % templates.len()];
            let kind = if u % 5 == 3 || u % 5 == 4 {
                "object"
            } else {
                "body"
            };
            units.push(RetrievalUnit {
                doc_id: doc_id.clone(),
                unit_id: format!("{doc_id}:u{u:02}"),
                kind: kind.to_string(),
                section_path: if kind == "object" {
                    "Results/Figures"
                } else {
                    "Results"
                }
                .to_string(),
                page: Some((u / 2 + 1) as i64),
                block_id: Some(format!("b{u}")),
                text: format!(
                    "{tpl} Study cohort term{} term{}.",
                    (d * 7 + u) % 4000,
                    (d * 13 + u * 3) % 4000
                ),
                nearby_body_text: None,
                metadata: Value::Null,
            });
        }
    }
    units
}

#[test]
fn bench_1k_docs_10k_units_model2vec_hybrid_search() {
    let (num_docs, units_per_doc) = if cfg!(debug_assertions) {
        (100, 10)
    } else {
        (1_000, 10)
    };
    let total_units = num_docs * units_per_doc;
    let prov = build_synthetic_model2vec(5_000, 256);

    // 1. Model2Vec single-query encode micro-benchmark
    let queries = [
        "ACL reconstruction knee stability",
        "total hip arthroplasty osteoarthritis pain",
        "venous thromboembolism complication rate",
        "Figure 2 Kaplan-Meier survival curve",
        "body mass index range of motion",
    ];
    let enc_iters = 2_000usize;
    let t_enc = Instant::now();
    let mut qvec_sink = 0.0f32;
    for i in 0..enc_iters {
        let v = prov.encode_one(queries[i % queries.len()]).unwrap();
        qvec_sink += v[0];
    }
    let enc_us_per_query = t_enc.elapsed().as_secs_f64() * 1_000_000.0 / (enc_iters as f64);
    assert!(qvec_sink.is_finite());

    // 2. Full index (SQLite WAL + FTS5 + Model2Vec embeddings)
    let dir = std::env::temp_dir().join(format!("pf_embed_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let db_path = dir.join("bench.db");
    let units = build_corpus(num_docs, units_per_doc);
    let units_copy = units.clone();

    let mut store = IndexStore::open(&db_path).unwrap();
    let cancel = AtomicBool::new(false);
    let progress = ProgressEmitter::new(false, "bench".to_string());

    let t_idx = Instant::now();
    let stats = store
        .index_units(units, &prov, 256, &cancel, &progress)
        .unwrap();
    let idx_ms = t_idx.elapsed().as_secs_f64() * 1_000.0;
    let units_per_sec = (total_units as f64) / t_idx.elapsed().as_secs_f64();
    assert_eq!(stats.units_inserted, total_units);

    // 3. Incremental no-op re-index
    let t_re = Instant::now();
    let stats_re = store
        .index_units(units_copy, &prov, 256, &cancel, &progress)
        .unwrap();
    let re_ms = t_re.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(stats_re.units_skipped, total_units);

    // 4. SQLite-backed hybrid search latency (full BM25 ∪ Vector + RRF)
    let search_iters = 25usize;
    let t_hs = Instant::now();
    for i in 0..search_iters {
        let (hits, _, mode) = store
            .search(
                &SearchQuery {
                    query: queries[i % queries.len()].to_string(),
                    mode: SearchMode::Hybrid,
                    doc_id: None,
                    kind: None,
                    limit: 10,
                    offset: 0,
                    rewrite: true,
                    max_per_doc: Some(2),
                },
                Some(&prov),
                None,
            )
            .unwrap();
        assert_eq!(mode, SearchMode::Hybrid);
        assert!(!hits.is_empty());
    }
    let hybrid_ms_per_query = t_hs.elapsed().as_secs_f64() * 1_000.0 / (search_iters as f64);

    // 5. In-memory vector scan latency (rayon parallel dot products)
    let mem_idx = InMemoryVectorIndex::load(&store).unwrap();
    assert_eq!(mem_idx.len(), total_units);
    let qv = prov.encode_one(queries[0]).unwrap();
    let mem_iters = 200usize;
    let t_mem = Instant::now();
    for _ in 0..mem_iters {
        let top = mem_idx.top_k(&qv, 10);
        assert_eq!(top.len(), 10);
    }
    let mem_scan_ms = t_mem.elapsed().as_secs_f64() * 1_000.0 / (mem_iters as f64);

    // 6. Document relations latency
    let t_rel = Instant::now();
    let rels = store.relations("doc_0000", 10).unwrap();
    let rel_ms = t_rel.elapsed().as_secs_f64() * 1_000.0;
    assert_eq!(rels.len(), 10);

    let db_bytes = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "\n=== PaperForge-embed Benchmark ({} docs / {} units, {}) ===",
        num_docs,
        total_units,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    println!("  Model2Vec encode : {enc_us_per_query:.2} us/query ({enc_iters} queries, 256-d)");
    println!("  Full index       : {idx_ms:.1} ms ({units_per_sec:.0} units/sec)");
    println!("  No-op re-index   : {re_ms:.1} ms ({total_units} skipped)");
    println!(
        "  Hybrid search DB : {hybrid_ms_per_query:.2} ms/query (BM25 ∪ Vector + rewrite + RRF)"
    );
    println!("  Vec scan in-mem  : {mem_scan_ms:.3} ms/query ({total_units} x 256-d rayon dot)");
    println!("  Relations top-10 : {rel_ms:.2} ms");
    println!(
        "  SQLite DB size   : {:.2} MB",
        db_bytes as f64 / (1024.0 * 1024.0)
    );

    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}
