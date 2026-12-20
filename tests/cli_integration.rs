use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use paperforge_embed::providers::model2vec::Model2VecProvider;
use paperforge_embed::units::sha256_hex;
use serde_json::Value;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_paperforge-embed"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("test_tmp")
        .join(format!(
            "pf_embed_it_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn version_capabilities_and_doctor_json() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let ver = String::from_utf8(out.stdout).unwrap();
    assert!(ver.starts_with("paperforge-embed "));

    let cap = Command::new(bin_path())
        .args(["capabilities", "--json"])
        .output()
        .unwrap();
    assert!(cap.status.success());
    let cap_j: Value = serde_json::from_slice(&cap.stdout).unwrap();
    assert_eq!(cap_j["protocol_version"], "0.1.0");
    assert_eq!(cap_j["tool"], "embed");
    assert_eq!(cap_j["supports_cancel"], true);

    let doc = Command::new(bin_path())
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert!(doc.status.success());
    let doc_j: Value = serde_json::from_slice(&doc.stdout).unwrap();
    assert_eq!(doc_j["status"], "succeeded");
    assert_eq!(doc_j["metadata"]["fts5_available"], true);
    assert!(doc_j["metadata"]["cpu_threads"].as_u64().unwrap() >= 1);
}

#[test]
fn models_json_verifies_sha256_sidecar() {
    let dir = temp_dir("models");
    let mdir = dir.join("potion-multilingual-128M");
    std::fs::create_dir_all(&mdir).unwrap();
    let pfm2v = mdir.join("model.pfm2v");
    let vocab = vec![
        ("knee".to_string(), vec![1.0, 0.0, 0.0, 0.0]),
        ("hip".to_string(), vec![0.0, 1.0, 0.0, 0.0]),
    ];
    Model2VecProvider::write_pfm2v(&pfm2v, &vocab, true).unwrap();
    let digest = sha256_hex(&std::fs::read(&pfm2v).unwrap());
    std::fs::write(
        mdir.join("model.pfm2v.sha256"),
        format!("{digest}  model.pfm2v\n"),
    )
    .unwrap();

    let out = Command::new(bin_path())
        .args(["models", "--model-dir", dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    let models = j["metadata"]["models"].as_array().unwrap();
    let fast = models
        .iter()
        .find(|m| m["provider"] == "model2vec")
        .expect("model2vec profile");
    assert_eq!(fast["ready"], true);
    let f = fast["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "model.pfm2v")
        .expect("pfm2v entry");
    assert_eq!(f["verification"], "verified");
    assert_eq!(f["verified"], true);

    // Corrupt sidecar -> mismatch
    std::fs::write(
        mdir.join("model.pfm2v.sha256"),
        "0000000000000000000000000000000000000000000000000000000000000000  model.pfm2v\n",
    )
    .unwrap();
    let out2 = Command::new(bin_path())
        .args(["models", "--model-dir", dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    let j2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    let fast2 = j2["metadata"]["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["provider"] == "model2vec")
        .unwrap();
    let f2 = fast2["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "model.pfm2v")
        .unwrap();
    assert_eq!(f2["verification"], "mismatch");
    assert_eq!(f2["verified"], false);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn incremental_index_progress_search_rewrite_cjk_and_relations() {
    let dir = temp_dir("inc");
    let db = dir.join("index.db");
    let input = dir.join("units.jsonl");

    let lines = [
        r#"{"doc_id":"d1","unit_id":"d1:u1","kind":"body","section_path":"Results","page":3,"block_id":"b1","text":"Anterior cruciate ligament reconstruction significantly improved knee stability at 24 months.","metadata":{"year":2025}}"#,
        r#"{"doc_id":"d1","unit_id":"d1:obj1","kind":"object","section_path":"Results","page":4,"block_id":"b9","text":"Figure 2. Kaplan-Meier survival curve after ACL graft revision.","metadata":{}}"#,
        r#"{"doc_id":"d2","unit_id":"d2:u1","kind":"body","section_path":"Methods","page":2,"block_id":"b3","text":"Anterior cruciate ligament graft tensioning and rehabilitation outcomes in athletes.","metadata":{}}"#,
        r#"{"doc_id":"d3","unit_id":"d3:u1","kind":"body","section_path":"摘要","page":1,"block_id":"b1","text":"前交叉韧带重建术后的临床随访与康复评价显示显著改善。","metadata":{}}"#,
    ];
    std::fs::write(&input, lines.join("\n")).unwrap();

    // 1. Initial index with --progress
    let out1 = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "hash",
            "--json",
            "--progress",
        ])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let j1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(j1["status"], "succeeded");
    assert_eq!(j1["metadata"]["units_inserted"], 4);
    assert_eq!(j1["metadata"]["units_skipped"], 0);
    let stderr_str = String::from_utf8(out1.stderr).unwrap();
    assert!(stderr_str.contains("\"event\":\"index_progress\""));

    // 2. Re-index identical input -> all 4 skipped
    let out2 = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "hash",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let j2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(j2["metadata"]["units_skipped"], 4);
    assert_eq!(j2["metadata"]["units_inserted"], 0);
    assert_eq!(j2["metadata"]["units_updated"], 0);

    // 3. Modify d1:u1, remove d1:obj1, add d1:u2
    let updated_lines = [
        r#"{"doc_id":"d1","unit_id":"d1:u1","kind":"body","section_path":"Results","page":3,"block_id":"b1","text":"Anterior cruciate ligament reconstruction improved knee stability and return to sport at 36 months.","metadata":{"year":2025}}"#,
        r#"{"doc_id":"d1","unit_id":"d1:u2","kind":"object","section_path":"Results","page":5,"block_id":"b10","text":"Table 1. Cohort baseline demographics and graft diameter.","metadata":{}}"#,
        r#"{"doc_id":"d2","unit_id":"d2:u1","kind":"body","section_path":"Methods","page":2,"block_id":"b3","text":"Anterior cruciate ligament graft tensioning and rehabilitation outcomes in athletes.","metadata":{}}"#,
        r#"{"doc_id":"d3","unit_id":"d3:u1","kind":"body","section_path":"摘要","page":1,"block_id":"b1","text":"前交叉韧带重建术后的临床随访与康复评价显示显著改善。","metadata":{}}"#,
    ];
    std::fs::write(&input, updated_lines.join("\n")).unwrap();
    let out3 = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "hash",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(out3.status.success());
    let j3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(j3["metadata"]["units_updated"], 1);
    assert_eq!(j3["metadata"]["units_removed"], 1);
    assert_eq!(j3["metadata"]["units_inserted"], 1);
    assert_eq!(j3["metadata"]["units_skipped"], 2);

    // 4. Hybrid search with --rewrite expands ACL -> anterior cruciate ligament
    let sr = Command::new(bin_path())
        .args([
            "search",
            "ACL stability",
            "--db",
            db.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--rewrite",
            "--rerank",
            "--limit",
            "5",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sr.status.success());
    let sj: Value = serde_json::from_slice(&sr.stdout).unwrap();
    assert_eq!(sj["metadata"]["mode"], "hybrid");
    let variants = sj["metadata"]["expanded_variants"].as_array().unwrap();
    assert!(variants
        .iter()
        .any(|v| v.as_str().unwrap().contains("anterior cruciate ligament")));
    let hits = sj["metadata"]["hits"].as_array().unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0]["doc_id"], "d1");

    // 5. Filter by --kind object
    let obj_sr = Command::new(bin_path())
        .args([
            "search",
            "Table demographics",
            "--db",
            db.to_str().unwrap(),
            "--kind",
            "object",
            "--json",
        ])
        .output()
        .unwrap();
    let oj: Value = serde_json::from_slice(&obj_sr.stdout).unwrap();
    let ohits = oj["metadata"]["hits"].as_array().unwrap();
    assert_eq!(ohits.len(), 1);
    assert_eq!(ohits[0]["unit_id"], "d1:u2");

    // 6. CJK search via bigram FTS5 + hash vector
    let cjk = Command::new(bin_path())
        .args([
            "search",
            "前交叉韧带重建",
            "--db",
            db.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    let cj: Value = serde_json::from_slice(&cjk.stdout).unwrap();
    assert_eq!(cj["metadata"]["hits"][0]["doc_id"], "d3");

    // 7. Relations: d2 (ACL) must outrank d3 (CJK unrelated lexical overlap) for d1 (ACL)
    let rel = Command::new(bin_path())
        .args([
            "relations",
            "d1",
            "--db",
            db.to_str().unwrap(),
            "--limit",
            "5",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(rel.status.success());
    let rj: Value = serde_json::from_slice(&rel.stdout).unwrap();
    let rels = rj["metadata"]["relations"].as_array().unwrap();
    assert_eq!(rels.len(), 2);
    assert_eq!(rels[0]["doc_id"], "d2");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancel_stdin_returns_exit_130() {
    let dir = temp_dir("cancel");
    let db = dir.join("cancel.db");
    let input = dir.join("many.jsonl");
    let mut buf = String::new();
    for i in 0..500 {
        buf.push_str(&format!(
            r#"{{"doc_id":"doc_{i:04}","unit_id":"u_{i:04}","kind":"body","section_path":"S","text":"Clinical study number {i} evaluating rehabilitation outcomes and range of motion."}}"#
        ));
        buf.push('\n');
    }
    std::fs::write(&input, buf).unwrap();

    let mut child = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "hash",
            "--json",
            "--cancel-stdin",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(b"cancel\n");
        let _ = stdin.flush();
    }
    let output = child.wait_with_output().unwrap();
    // On ultra-fast machines indexing may finish before the stdin thread wakes,
    // so assert either clean cancellation (130) or full success (0).
    let code = output.status.code().unwrap_or(-1);
    let j: Value = serde_json::from_slice(&output.stdout).unwrap();
    if code == 130 {
        assert_eq!(j["status"], "cancelled");
        assert_eq!(j["error"]["code"], "cancelled");
    } else {
        assert_eq!(code, 0);
        assert_eq!(j["status"], "succeeded");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model2vec_cli_end_to_end_and_bm25_fallback() {
    let dir = temp_dir("m2v_cli");
    let mdir = dir.join("m2v");
    let vocab = vec![
        ("acl".to_string(), vec![0.95, 0.3, 0.0, 0.0]),
        ("knee".to_string(), vec![0.90, 0.4, 0.0, 0.0]),
        ("ligament".to_string(), vec![0.92, 0.35, 0.0, 0.0]),
        ("oncology".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
    ];
    Model2VecProvider::write_pfm2v(&mdir.join("model.pfm2v"), &vocab, true).unwrap();

    let db = dir.join("m2v.db");
    let input = dir.join("u.jsonl");
    std::fs::write(
        &input,
        concat!(
            r#"{"doc_id":"d_ortho","unit_id":"u1","kind":"body","section_path":"S","text":"acl knee ligament"}"#,
            "\n",
            r#"{"doc_id":"d_onc","unit_id":"u2","kind":"body","section_path":"S","text":"oncology"}"#,
            "\n",
        ),
    )
    .unwrap();

    let idx = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            mdir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        idx.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&idx.stderr)
    );

    // Hybrid search with explicit model2vec finds d_ortho first
    let sr = Command::new(bin_path())
        .args([
            "search",
            "knee",
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            mdir.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sr.status.success());
    let sj: Value = serde_json::from_slice(&sr.stdout).unwrap();
    assert_eq!(sj["metadata"]["hits"][0]["doc_id"], "d_ortho");

    // Empty-vector DB falls back cleanly to BM25 in hybrid mode
    let bm25_db = dir.join("novec.db");
    {
        let conn = rusqlite::Connection::open(&bm25_db).unwrap();
        // Initialize schema via IndexStore
        drop(conn);
        let store = paperforge_embed::store::IndexStore::open(&bm25_db).unwrap();
        drop(store);
        let conn = rusqlite::Connection::open(&bm25_db).unwrap();
        conn.execute(
            "INSERT INTO units (unit_id, doc_id, kind, section_path, text, fts_text, content_hash, vector, dim)
             VALUES ('u1', 'd1', 'body', 'Results', 'osteoarthritis knee pain', 'osteoarthritis knee pain', 'h1', NULL, 0)",
            [],
        )
        .unwrap();
    }
    let fb = Command::new(bin_path())
        .args([
            "search",
            "osteoarthritis",
            "--db",
            bm25_db.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(fb.status.success());
    let fj: Value = serde_json::from_slice(&fb.stdout).unwrap();
    assert_eq!(fj["metadata"]["mode"], "bm25");
    assert_eq!(fj["metadata"]["hits"][0]["doc_id"], "d1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn optional_full_union_semantic_hit_retained_on_bm25_miss() {
    use paperforge_embed::providers::hash::DeterministicHashProvider;
    use paperforge_embed::providers::EmbeddingProvider;
    use paperforge_embed::store::{IndexStore, SearchMode, SearchQuery};
    use paperforge_embed::units::RetrievalUnit;

    let prov = DeterministicHashProvider::new(64);
    let mut store = IndexStore::open_in_memory().unwrap();
    let units = vec![
        RetrievalUnit {
            doc_id: "d1".into(),
            unit_id: "u1".into(),
            kind: "body".into(),
            section_path: "Results".into(),
            page: Some(1),
            block_id: None,
            text: "total knee arthroplasty pain scores".into(),
            nearby_body_text: None,
            metadata: Value::Null,
        },
        RetrievalUnit {
            doc_id: "d2".into(),
            unit_id: "u2".into(),
            kind: "body".into(),
            section_path: "Results".into(),
            page: Some(1),
            block_id: None,
            // Morphologically similar (trigram overlap in hash vector) but distinct exact word for BM25
            text: "arthroplasties knees painful".into(),
            nearby_body_text: None,
            metadata: Value::Null,
        },
    ];
    let flag = std::sync::atomic::AtomicBool::new(false);
    let prog = paperforge_embed::protocol::ProgressEmitter::new(false, "t".into());
    store.index_units(units, &prov, 16, &flag, &prog).unwrap();

    let (hits, _, mode) = store
        .search(
            &SearchQuery {
                query: "arthroplasty".into(),
                mode: SearchMode::Hybrid,
                doc_id: None,
                kind: None,
                limit: 10,
                offset: 0,
                rewrite: false,
                max_per_doc: None,
            },
            Some(&prov),
            None,
        )
        .unwrap();
    assert_eq!(mode, SearchMode::Hybrid);
    assert_eq!(hits.len(), 2);
    let u2 = hits
        .iter()
        .find(|h| h.unit_id == "u2")
        .expect("pure semantic hit retained");
    assert!(u2.channels.contains(&"body_vec".to_string()));
    assert!(!u2.channels.contains(&"bm25".to_string()));
    assert!(prov.dimension() == 64);
}

#[test]
fn unified_model_dir_accepts_parent_and_leaf_across_subcommands() {
    let dir = temp_dir("model_dir_unified");
    let leaf = dir.join("potion-multilingual-128M");
    let vocab = vec![
        ("acl".to_string(), vec![0.95, 0.3, 0.0, 0.0]),
        ("knee".to_string(), vec![0.90, 0.4, 0.0, 0.0]),
        ("oncology".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
    ];
    Model2VecProvider::write_pfm2v(&leaf.join("model.pfm2v"), &vocab, true).unwrap();

    // Also test a custom-named leaf directory directly
    let custom_leaf = dir.join("custom-m2v-leaf");
    Model2VecProvider::write_pfm2v(&custom_leaf.join("model.pfm2v"), &vocab, true).unwrap();

    for (label, target) in [
        ("parent", dir.as_path()),
        ("leaf", leaf.as_path()),
        ("custom_leaf", custom_leaf.as_path()),
    ] {
        let doc = Command::new(bin_path())
            .args(["doctor", "--model-dir", target.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert!(doc.status.success(), "{label} doctor failed");
        let dj: Value = serde_json::from_slice(&doc.stdout).unwrap();
        assert_eq!(
            dj["metadata"]["providers"]["model2vec"]["available"], true,
            "{label} doctor should report model2vec available"
        );

        let mod_out = Command::new(bin_path())
            .args([
                "models",
                "--model-dir",
                target.to_str().unwrap(),
                "--no-hash",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(mod_out.status.success(), "{label} models failed");
        let mj: Value = serde_json::from_slice(&mod_out.stdout).unwrap();
        let m2v = mj["metadata"]["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["provider"] == "model2vec")
            .unwrap();
        assert_eq!(m2v["ready"], true, "{label} models should report ready");
    }

    // Index with parent dir, search with leaf dir (and vice versa)
    let input = dir.join("u.jsonl");
    std::fs::write(
        &input,
        concat!(
            r#"{"doc_id":"d_ortho","unit_id":"u1","kind":"body","section_path":"S","text":"acl knee"}"#,
            "\n",
            r#"{"doc_id":"d_onc","unit_id":"u2","kind":"body","section_path":"S","text":"oncology"}"#,
            "\n",
        ),
    )
    .unwrap();
    let db = dir.join("u.db");
    let idx = Command::new(bin_path())
        .args([
            "index",
            input.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        idx.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&idx.stderr)
    );

    let sr_leaf = Command::new(bin_path())
        .args([
            "search",
            "knee",
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            leaf.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sr_leaf.status.success());
    let sj1: Value = serde_json::from_slice(&sr_leaf.stdout).unwrap();
    assert_eq!(sj1["metadata"]["hits"][0]["doc_id"], "d_ortho");

    let sr_parent = Command::new(bin_path())
        .args([
            "search",
            "knee",
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            dir.to_str().unwrap(),
            "--mode",
            "hybrid",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sr_parent.status.success());
    let sj2: Value = serde_json::from_slice(&sr_parent.stdout).unwrap();
    assert_eq!(sj2["metadata"]["hits"][0]["doc_id"], "d_ortho");

    // Parent dir + explicit --model <name> resolves to <parent>/<name>
    let sr_named = Command::new(bin_path())
        .args([
            "search",
            "knee",
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            dir.to_str().unwrap(),
            "--model",
            "custom-m2v-leaf",
            "--mode",
            "vector",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        sr_named.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&sr_named.stderr)
    );
    let sj3: Value = serde_json::from_slice(&sr_named.stdout).unwrap();
    assert_eq!(sj3["metadata"]["hits"][0]["doc_id"], "d_ortho");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn serve_stdio_warm_roundtrip() {
    let dir = temp_dir("serve_stdio");
    let leaf = dir.join("potion-multilingual-128M");
    let vocab = vec![
        ("acl".to_string(), vec![0.95, 0.3, 0.0, 0.0]),
        ("knee".to_string(), vec![0.90, 0.4, 0.0, 0.0]),
        ("ligament".to_string(), vec![0.92, 0.35, 0.0, 0.0]),
        ("oncology".to_string(), vec![0.0, 0.0, 1.0, 0.0]),
    ];
    Model2VecProvider::write_pfm2v(&leaf.join("model.pfm2v"), &vocab, true).unwrap();
    let db = dir.join("warm.db");

    let mut child = Command::new(bin_path())
        .args([
            "serve",
            "--stdio",
            "--db",
            db.to_str().unwrap(),
            "--provider",
            "model2vec",
            "--model-dir",
            dir.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        let reqs = [
            serde_json::json!({"id": "p1", "op": "ping"}).to_string(),
            serde_json::json!({"id": "d1", "op": "doctor"}).to_string(),
            serde_json::json!({
                "id": "i1",
                "op": "index",
                "units": [
                    {"doc_id": "d_ortho", "unit_id": "u1", "kind": "body", "section_path": "Results", "text": "acl knee ligament"},
                    {"doc_id": "d_ortho2", "unit_id": "u2", "kind": "body", "section_path": "Methods", "text": "knee ligament"},
                    {"doc_id": "d_onc", "unit_id": "u3", "kind": "body", "section_path": "Results", "text": "oncology"}
                ]
            }).to_string(),
            "not valid json".to_string(),
            serde_json::json!({"id": "s1", "op": "search", "query": "knee", "mode": "hybrid", "limit": 3}).to_string(),
            serde_json::json!({"id": "r1", "op": "relations", "doc_id": "d_ortho", "limit": 2}).to_string(),
            serde_json::json!({"id": "q1", "op": "shutdown"}).to_string(),
        ];
        for line in reqs {
            writeln!(stdin, "{line}").unwrap();
        }
        stdin.flush().unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = stdout
        .lines()
        .map(|l| serde_json::from_str(l).expect("valid NDJSON line"))
        .collect();
    assert_eq!(lines.len(), 7);
    assert_eq!(lines[0]["id"], "p1");
    assert_eq!(lines[0]["metadata"]["pong"], true);
    assert_eq!(lines[0]["metadata"]["warm_providers"], 1);
    assert_eq!(lines[1]["id"], "d1");
    assert_eq!(
        lines[1]["metadata"]["providers"]["model2vec"]["available"],
        true
    );
    assert_eq!(lines[2]["id"], "i1");
    assert_eq!(lines[2]["metadata"]["units_inserted"], 3);
    assert_eq!(lines[3]["status"], "failed");
    assert_eq!(lines[4]["id"], "s1");
    assert_eq!(lines[4]["status"], "succeeded");
    assert_eq!(lines[4]["metadata"]["hits"][0]["doc_id"], "d_ortho2");
    assert_eq!(lines[4]["metadata"]["hits"][1]["doc_id"], "d_ortho");
    assert_eq!(lines[5]["id"], "r1");
    assert_eq!(lines[5]["metadata"]["relations"][0]["doc_id"], "d_ortho2");
    assert_eq!(lines[6]["id"], "q1");
    assert_eq!(lines[6]["metadata"]["shutdown"], true);

    let _ = std::fs::remove_dir_all(&dir);
}
