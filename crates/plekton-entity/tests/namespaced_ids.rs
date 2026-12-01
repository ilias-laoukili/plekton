// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Every adapter emits namespaced ids (`<domain>:<kind>:<value>`), preventing
//! silent cross-domain identifier collisions.

use plekton_entity::{
    adapters::{
        jsonl::JsonlAdapter,
        tabular::{TabularAdapter, TabularConfig},
    },
    model::{Adapter as _, Extraction},
    namespace::is_qualified,
};

type Fallible<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn assert_all_qualified(extraction: &Extraction, adapter: &str) {
    for entity in &extraction.entities {
        assert!(
            is_qualified(&entity.id),
            "{adapter} emitted `{}`, which is not `<domain>:<kind>:<value>`",
            entity.id,
        );
    }
    for relation in &extraction.relations {
        for id in [&relation.src, &relation.dst] {
            assert!(
                is_qualified(id),
                "{adapter} drew an edge to `{id}`, which is not qualified",
            );
        }
    }
    assert!(
        !extraction.entities.is_empty(),
        "{adapter} produced nothing, so this guard checked nothing"
    );
}

#[test]
fn tabular_emits_only_qualified_ids() -> Fallible {
    let config: TabularConfig = serde_json::from_value(serde_json::json!({
        "domain": "shop",
        "entities": [
            { "column": "user", "kind": "user" },
            { "column": "item", "kind": "item" }
        ],
        "relations": [
            { "from": "user", "to": "item", "kind": "bought" }
        ]
    }))?;
    let adapter = TabularAdapter::new(config)?;
    let out = adapter.extract(b"user,item\nalice,book-1\n")?;
    assert_all_qualified(&out, "tabular");
    Ok(())
}

#[test]
fn jsonl_emits_only_qualified_ids() -> Fallible {
    let config: TabularConfig = serde_json::from_value(serde_json::json!({
        "domain": "shop",
        "entities": [
            { "column": "user", "kind": "user" },
            { "column": "item", "kind": "item" }
        ],
        "relations": [
            { "from": "user", "to": "item", "kind": "bought" }
        ]
    }))?;
    let adapter = JsonlAdapter::new(config)?;
    let out = adapter.extract(b"{\"user\":\"alice\",\"item\":\"book:vol:1\"}\n")?;
    assert_all_qualified(&out, "jsonl");
    assert!(
        out.entities.iter().any(|e| e.id == "shop:item:book:vol:1"),
        "colons inside values must survive intact"
    );
    Ok(())
}

#[test]
fn tabular_and_jsonl_meet_on_the_same_qualified_id() -> Fallible {
    let config: TabularConfig = serde_json::from_value(serde_json::json!({
        "domain": "org",
        "entities": [
            { "column": "person", "kind": "person" },
            { "column": "team", "kind": "team" }
        ],
        "relations": [
            { "from": "person", "to": "team", "kind": "member_of" }
        ]
    }))?;
    let csv_out = TabularAdapter::new(config.clone())?.extract(b"person,team\nalice,core\n")?;
    let jsonl_out =
        JsonlAdapter::new(config)?.extract(b"{\"person\":\"alice\",\"team\":\"core\"}\n")?;
    assert_eq!(csv_out.entities[0].id, jsonl_out.entities[0].id);
    assert_eq!(csv_out.entities[1].id, jsonl_out.entities[1].id);
    Ok(())
}

#[test]
fn a_table_without_a_declared_domain_is_refused_and_told_why() -> Fallible {
    let config: TabularConfig = serde_json::from_value(serde_json::json!({
        "domain": "",
        "entities": [ { "column": "user", "kind": "user" } ]
    }))?;
    let Err(error) = TabularAdapter::new(config) else {
        panic!("a table with no domain cannot mint an id")
    };
    let text = error.to_string();
    assert!(text.contains("domain"), "{text}");
    assert!(
        text.contains("silently"),
        "the refusal has to say why a default would be worse than a refusal: {text}"
    );
    Ok(())
}

#[test]
fn multigraph_metrics_and_jsonl_numeric_join_behave_cleanly() -> Fallible {
    use plekton_entity::{
        build,
        join::{co_occurrence, JoinError, MAX_EDGES},
        live::{LiveWindow, Timed},
        Entity, Extraction, Limits, Relation,
    };

    // Parallel edges + self-loop must not corrupt simple-graph metrics.
    let mut ex = Extraction::default();
    ex.entities.push(Entity::new("ip:h:a", "h"));
    ex.entities.push(Entity::new("ip:h:b", "h"));
    ex.relations.push(Relation::new("ip:h:a", "ip:h:b", "r"));
    ex.relations.push(Relation::new("ip:h:a", "ip:h:b", "r"));
    ex.relations.push(Relation::new("ip:h:a", "ip:h:a", "self"));
    let g = build(ex, 5);
    assert_eq!(g.metrics.density, Some(1.0));
    assert_eq!(g.metrics.transitivity, None);
    assert_eq!(g.metrics.clustering_coefficient, Some(0.0));

    // Numeric JSON timestamps join cleanly; missing time_base raises UnstatedTimeBase.
    let mut jex = Extraction::default();
    let mut r1 = Relation::new("p:p:1", "a:h:x", "obs");
    r1.attrs
        .insert("at".into(), serde_json::json!(1_700_000_000.000_5));
    r1.attrs
        .insert("time_base".into(), serde_json::json!("unix_seconds"));
    let mut r2 = Relation::new("p:p:1", "b:h:y", "obs");
    r2.attrs
        .insert("at".into(), serde_json::json!(1_700_000_000.001_0));
    r2.attrs
        .insert("time_base".into(), serde_json::json!("unix_seconds"));
    jex.relations.extend([r1, r2]);
    let (joined, _) = co_occurrence(&jex, 1.0, MAX_EDGES)?;
    assert_eq!(joined.len(), 1);
    let gap = joined[0].attrs["gap_s"].as_f64().unwrap_or(0.0);
    assert!(gap > 0.0 && gap < 0.001, "expected sub-ms gap, got {gap}");

    let mut missing_base = Extraction::default();
    let mut r3 = Relation::new("p:p:1", "a:h:x", "obs");
    r3.attrs
        .insert("at".into(), serde_json::json!("2026-08-22T10:00:00Z"));
    missing_base.relations.push(r3);
    assert!(matches!(
        co_occurrence(&missing_base, 1.0, MAX_EDGES),
        Err(JoinError::UnstatedTimeBase { .. })
    ));

    // BOM stripping works even on a 2-byte buffered reader and BOM-prefixed JSONL.
    let cfg: TabularConfig = serde_json::from_value(serde_json::json!({
        "domain": "net:v4",
        "entities": [{ "column": "u", "kind": "user" }]
    }))?;
    let mut small_buf = std::io::BufReader::with_capacity(2, "\u{feff}u\nalice\n".as_bytes());
    let csv_bom =
        TabularAdapter::new(cfg.clone())?.extract_from(&mut small_buf, Limits::default())?;
    let jsonl_bom = JsonlAdapter::new(cfg)?.extract(b"\xEF\xBB\xBF{\"u\":\"alice\"}\n")?;
    assert_eq!(csv_bom.entities[0].id, "net_v4:user:alice");
    assert_eq!(jsonl_bom.entities[0].id, "net_v4:user:alice");

    // LiveWindow enforces max_records on entity-only streams.
    let mut win = LiveWindow::new(
        10.0,
        5,
        Limits {
            max_records: 2,
            max_entities: 10,
        },
    );
    let mk = |t: i64| Timed {
        at_nanos: t,
        entities: vec![Entity::new("d:k:v", "k")],
        relations: Vec::new(),
    };
    win.observe(mk(1))?;
    win.observe(mk(2))?;
    assert!(win.observe(mk(3)).is_err());
    Ok(())
}
