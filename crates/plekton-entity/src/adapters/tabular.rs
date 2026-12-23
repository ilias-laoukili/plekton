// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! CSV and other delimited tables → entities and relations, driven by a column mapping.
//!
//! The other adapters know their source's field names. This one cannot: a CSV has whatever
//! columns someone chose. So the *caller* supplies the mapping — which column holds an
//! entity id, what kind it is, which pair of columns forms a relation — and this file
//! applies it.
//!
//! That makes it generic by construction rather than by discipline: there is no list of
//! known schemas here to grow, and no format-sniffing to guess wrong. A table this adapter
//! has never seen works if the caller can describe it, and fails loudly if they cannot.
//!
//! Uses the `csv` crate rather than a naive line splitter so quoted fields with
//! embedded commas and newlines never corrupt data silently.

use std::io::BufRead;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapters::lines::{MAX_INPUT_BYTES, MAX_LINE_BYTES};
use crate::model::{Adapter, AdapterError, Entity, Extraction, Limits, Relation};

/// One column that becomes an entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityColumn {
    /// Column holding the entity's id.
    pub column: String,
    /// Kind to give it. Opaque here as everywhere else.
    pub kind: String,
    /// Columns to carry onto the entity as attributes.
    #[serde(default)]
    pub attrs: Vec<String>,
}

/// A relation between two columns of the same row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationColumn {
    /// Column holding the source entity's id.
    pub from: String,
    /// Column holding the destination entity's id.
    pub to: String,
    /// Kind to give the relation.
    pub kind: String,
    /// Columns to carry onto the relation as attributes.
    #[serde(default)]
    pub attrs: Vec<String>,
}

/// How to read a table: which columns are entities, and which pairs are relations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TabularConfig {
    /// Which domain this table's ids belong to.
    ///
    /// **Required, and deliberately not defaulted.** Every other adapter knows its own domain
    /// because it knows what it reads; a table is whatever the caller points it at, so only the
    /// caller can say. A default here would put every CSV anyone ever loads into one namespace,
    /// which is the merge [`crate::namespace`] exists to stop — and it would do it silently,
    /// which is worse than the bare ids this replaces. Follow-ups entry 37.
    pub domain: String,
    /// Columns that become entities.
    #[serde(default)]
    pub entities: Vec<EntityColumn>,
    /// Column pairs that become relations.
    #[serde(default)]
    pub relations: Vec<RelationColumn>,
    /// Field separator. Defaults to `,`; set `"\t"` for TSV.
    #[serde(default)]
    pub delimiter: Option<String>,
}

impl TabularConfig {
    /// Validate invariants shared by [`TabularAdapter`] and [`super::jsonl::JsonlAdapter`].
    pub(crate) fn validate(&self) -> Result<(), AdapterError> {
        if self.domain.trim().is_empty() {
            return Err(AdapterError::Unusable(
                "the mapping declares no `domain`, and a table has none of its own. Every id \
                 this adapter mints is `<domain>:<kind>:<value>`, and the domain is the one part \
                 only the caller knows — add `\"domain\": \"…\"` naming what these rows are \
                 about (`ip`, `dns`, `windows`, `rf`, or your own). Defaulting it would put \
                 every table anyone loads into one namespace, silently."
                    .to_owned(),
            ));
        }
        if self.entities.is_empty() {
            return Err(AdapterError::Unusable(
                "the mapping declares no entity columns, so no graph could be built; \
                 give at least one { column, kind }"
                    .to_owned(),
            ));
        }
        for spec in &self.entities {
            if spec.column.trim().is_empty() || spec.kind.trim().is_empty() {
                return Err(AdapterError::Unusable(
                    "every entity mapping requires a non-empty `column` and `kind`".to_owned(),
                ));
            }
        }
        for spec in &self.relations {
            if spec.kind.trim().is_empty() {
                return Err(AdapterError::Unusable(
                    "every relation mapping requires a non-empty `kind`".to_owned(),
                ));
            }
            if self.kind_of(&spec.from).is_none() || self.kind_of(&spec.to).is_none() {
                return Err(AdapterError::Unusable(format!(
                    "the relation `{}` joins `{}` to `{}`, and at least one of those is not \
                     declared as an entity column. An endpoint whose kind nothing states \
                     cannot be namespaced the same way its entity is, so the edge would name \
                     an entity this adapter never emits.",
                    spec.kind, spec.from, spec.to
                )));
            }
        }
        if let Some(delimiter) = &self.delimiter {
            if delimiter.len() != 1 {
                return Err(AdapterError::Unusable(format!(
                    "delimiter must be exactly one byte, got {delimiter:?}"
                )));
            }
        }
        Ok(())
    }

    /// The kind declared for a column, when one is.
    pub(crate) fn kind_of(&self, column: &str) -> Option<&str> {
        self.entities
            .iter()
            .find(|spec| spec.column == column)
            .map(|spec| spec.kind.as_str())
    }

    /// `<domain>:<kind>:` prefix with structural separators sanitised to `_`.
    pub(crate) fn qualify_prefix(&self, kind: &str) -> String {
        let domain = self.domain.replace(crate::namespace::SEPARATOR, "_");
        let kind = kind.replace(crate::namespace::SEPARATOR, "_");
        format!(
            "{domain}{}{kind}{}",
            crate::namespace::SEPARATOR,
            crate::namespace::SEPARATOR
        )
    }

    /// `<domain>:<kind>:<value>`, with separators in domain/kind sanitised to `_`.
    pub(crate) fn qualify(&self, kind: &str, value: &str) -> String {
        let mut out = self.qualify_prefix(kind);
        out.push_str(value);
        out
    }
}

/// Reads delimited tables under a caller-supplied column mapping.
#[derive(Debug, Clone)]
pub struct TabularAdapter {
    config: TabularConfig,
}

impl TabularAdapter {
    /// Build an adapter for `config`.
    ///
    /// # Errors
    /// [`AdapterError::Unusable`] if the mapping is incomplete or invalid (missing domain,
    /// no entity columns, empty column/kind, undeclared relation endpoint, or multi-byte
    /// delimiter).
    pub fn new(config: TabularConfig) -> Result<Self, AdapterError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The configured delimiter, defaulting to a comma.
    fn delimiter(&self) -> u8 {
        self.config
            .delimiter
            .as_ref()
            .and_then(|d| d.as_bytes().first().copied())
            .unwrap_or(b',')
    }
}

/// Drops a leading UTF-8 BOM (even across 1–2 byte buffered reads) and caps total
/// unread bytes per CSV record so a single giant line or unclosed quote cannot OOM.
struct BoundedCsvReader<'a> {
    inner: &'a mut dyn BufRead,
    bom_checked: bool,
    prefix: [u8; 3],
    prefix_pos: usize,
    prefix_len: usize,
    record_bytes: usize,
    record_limit: usize,
    total_bytes: usize,
    total_limit: usize,
    limit_hit: bool,
    total_limit_hit: bool,
}

impl<'a> BoundedCsvReader<'a> {
    fn new(inner: &'a mut dyn BufRead, record_limit: usize, total_limit: usize) -> Self {
        Self {
            inner,
            bom_checked: false,
            prefix: [0; 3],
            prefix_pos: 0,
            prefix_len: 0,
            record_bytes: 0,
            record_limit,
            total_bytes: 0,
            total_limit,
            limit_hit: false,
            total_limit_hit: false,
        }
    }

    const fn reset_record_budget(&mut self) {
        self.record_bytes = 0;
    }

    const fn limit_error(&self) -> Option<AdapterError> {
        if self.total_limit_hit {
            Some(AdapterError::TooLarge {
                seen: self.total_bytes,
                limit: MAX_INPUT_BYTES,
                unit: "input bytes",
                knob: "MAX_INPUT_BYTES",
            })
        } else if self.limit_hit {
            Some(AdapterError::TooLarge {
                seen: MAX_LINE_BYTES + 1,
                limit: MAX_LINE_BYTES,
                unit: "bytes in one CSV row",
                knob: "MAX_LINE_BYTES",
            })
        } else {
            None
        }
    }

    fn check_bom(&mut self) -> std::io::Result<()> {
        self.bom_checked = true;
        while self.prefix_len < 3 {
            let n = self.inner.read(&mut self.prefix[self.prefix_len..3])?;
            if n == 0 {
                break;
            }
            self.prefix_len += n;
        }
        if self.prefix_len == 3 && self.prefix == [0xEF, 0xBB, 0xBF] {
            self.prefix_len = 0;
        }
        Ok(())
    }
}

impl std::io::Read for BoundedCsvReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if !self.bom_checked {
            self.check_bom()?;
        }
        if self.record_bytes > self.record_limit {
            self.limit_hit = true;
            return Err(std::io::Error::other("CSV record exceeded byte limit"));
        }
        if self.total_bytes > self.total_limit {
            self.total_limit_hit = true;
            return Err(std::io::Error::other("CSV input exceeded total byte limit"));
        }
        let max_record = (self.record_limit + 1).saturating_sub(self.record_bytes);
        let max_total = (self.total_limit + 1).saturating_sub(self.total_bytes);
        let max_chunk = max_record.min(max_total).min(buf.len());
        let n = if self.prefix_pos < self.prefix_len {
            let avail = (self.prefix_len - self.prefix_pos).min(max_chunk);
            buf[..avail].copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + avail]);
            self.prefix_pos += avail;
            avail
        } else {
            self.inner.read(&mut buf[..max_chunk])?
        };
        self.record_bytes = self.record_bytes.saturating_add(n);
        self.total_bytes = self.total_bytes.saturating_add(n);
        if self.record_bytes > self.record_limit {
            self.limit_hit = true;
            return Err(std::io::Error::other("CSV record exceeded byte limit"));
        }
        if self.total_bytes > self.total_limit {
            self.total_limit_hit = true;
            return Err(std::io::Error::other("CSV input exceeded total byte limit"));
        }
        Ok(n)
    }
}

/// Value at pre-resolved `index`, or `None` when absent or empty.
fn cell_at(row: &csv::StringRecord, index: usize) -> Option<&str> {
    row.get(index).filter(|value| !value.is_empty())
}

/// Copy pre-resolved `(name, column_index)` attributes from `row`.
fn gather_at(row: &csv::StringRecord, cols: &[(String, usize)]) -> crate::Attrs {
    let mut attrs = crate::Attrs::new();
    for (name, index) in cols {
        if let Some(value) = cell_at(row, *index) {
            attrs.insert(name.clone(), Value::String(value.to_owned()));
        }
    }
    attrs
}

struct ResolvedEntity {
    col: usize,
    prefix: String,
    kind: String,
    attrs: Vec<(String, usize)>,
}

struct ResolvedRelation {
    from_col: usize,
    from_prefix: String,
    to_col: usize,
    to_prefix: String,
    kind: String,
    attrs: Vec<(String, usize)>,
}

struct ResolvedMapping {
    entities: Vec<ResolvedEntity>,
    relations: Vec<ResolvedRelation>,
}

impl TabularConfig {
    fn resolve_headers(
        &self,
        headers: &csv::StringRecord,
    ) -> Result<ResolvedMapping, AdapterError> {
        let col_index = |name: &str| headers.iter().position(|h| h == name);
        let mut missing: Vec<&str> = Vec::new();
        for entity in &self.entities {
            if col_index(&entity.column).is_none() {
                missing.push(&entity.column);
            }
            for attr in &entity.attrs {
                if col_index(attr).is_none() {
                    missing.push(attr);
                }
            }
        }
        for relation in &self.relations {
            for column in [&relation.from, &relation.to] {
                if col_index(column).is_none() {
                    missing.push(column);
                }
            }
            for attr in &relation.attrs {
                if col_index(attr).is_none() {
                    missing.push(attr);
                }
            }
        }
        if !missing.is_empty() {
            let available: Vec<&str> = headers.iter().collect();
            return Err(AdapterError::Unusable(format!(
                "the mapping names column(s) {missing:?} that the table does not have; \
                 available: {available:?}"
            )));
        }

        let resolve_attrs = |names: &[String]| -> Vec<(String, usize)> {
            names
                .iter()
                .filter_map(|name| col_index(name).map(|idx| (name.clone(), idx)))
                .collect()
        };
        let entities = self
            .entities
            .iter()
            .filter_map(|spec| {
                Some(ResolvedEntity {
                    col: col_index(&spec.column)?,
                    prefix: self.qualify_prefix(&spec.kind),
                    kind: spec.kind.clone(),
                    attrs: resolve_attrs(&spec.attrs),
                })
            })
            .collect();
        let relations = self
            .relations
            .iter()
            .filter_map(|spec| {
                Some(ResolvedRelation {
                    from_col: col_index(&spec.from)?,
                    from_prefix: self.qualify_prefix(self.kind_of(&spec.from)?),
                    to_col: col_index(&spec.to)?,
                    to_prefix: self.qualify_prefix(self.kind_of(&spec.to)?),
                    kind: spec.kind.clone(),
                    attrs: resolve_attrs(&spec.attrs),
                })
            })
            .collect();
        Ok(ResolvedMapping {
            entities,
            relations,
        })
    }
}

fn qualify_with_prefix(prefix: &str, value: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + value.len());
    out.push_str(prefix);
    out.push_str(value);
    out
}

impl Adapter for TabularAdapter {
    fn name(&self) -> &'static str {
        "tabular"
    }

    fn extract_from(
        &self,
        input: &mut dyn BufRead,
        limits: Limits,
    ) -> Result<Extraction, AdapterError> {
        // Guard against a single unbounded header/row via a per-record byte cap.
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(self.delimiter())
            .flexible(true)
            .trim(csv::Trim::Headers)
            .from_reader(BoundedCsvReader::new(
                input,
                MAX_LINE_BYTES,
                MAX_INPUT_BYTES,
            ));

        let headers = match reader.headers() {
            Ok(h) => h.clone(),
            Err(e) => {
                if let Some(limit_err) = reader.get_ref().limit_error() {
                    return Err(limit_err);
                }
                return Err(AdapterError::Unusable(format!(
                    "could not read the header row: {e}"
                )));
            }
        };
        reader.get_mut().reset_record_budget();

        let mapping = self.config.resolve_headers(&headers)?;
        let mut out = Extraction::default();
        let mut seen = 0usize;
        let mut row = csv::StringRecord::new();
        loop {
            reader.get_mut().reset_record_budget();
            match reader.read_record(&mut row) {
                Ok(false) => break,
                Ok(true) => {}
                Err(err) => {
                    if let Some(limit_err) = reader.get_ref().limit_error() {
                        return Err(limit_err);
                    }
                    if matches!(err.kind(), csv::ErrorKind::Io(_)) {
                        return Err(AdapterError::Unusable(format!(
                            "could not read CSV input: {err}"
                        )));
                    }
                    seen += 1;
                    if seen > limits.max_records {
                        return Err(AdapterError::TooLarge {
                            seen,
                            limit: limits.max_records,
                            unit: "rows",
                            knob: "max_records",
                        });
                    }
                    out.skip("unreadable row");
                    continue;
                }
            }
            seen += 1;
            if seen > limits.max_records {
                return Err(AdapterError::TooLarge {
                    seen,
                    limit: limits.max_records,
                    unit: "rows",
                    knob: "max_records",
                });
            }

            let mut used = false;
            for spec in &mapping.entities {
                let Some(id) = cell_at(&row, spec.col) else {
                    continue;
                };
                out.entities.push(Entity {
                    id: qualify_with_prefix(&spec.prefix, id),
                    kind: spec.kind.clone(),
                    attrs: gather_at(&row, &spec.attrs),
                });
                used = true;
            }

            for spec in &mapping.relations {
                let (Some(from), Some(to)) =
                    (cell_at(&row, spec.from_col), cell_at(&row, spec.to_col))
                else {
                    continue;
                };
                out.relations.push(Relation {
                    src: qualify_with_prefix(&spec.from_prefix, from),
                    dst: qualify_with_prefix(&spec.to_prefix, to),
                    kind: spec.kind.clone(),
                    attrs: gather_at(&row, &spec.attrs),
                });
                used = true;
            }

            if used {
                out.records_parsed += 1;
            } else {
                out.skip("row had no value in any mapped column");
            }
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TabularConfig {
        TabularConfig {
            domain: "ip".to_owned(),
            entities: vec![
                EntityColumn {
                    column: "user".to_owned(),
                    kind: "user".to_owned(),
                    attrs: vec!["dept".to_owned()],
                },
                EntityColumn {
                    column: "server".to_owned(),
                    kind: "server".to_owned(),
                    attrs: Vec::new(),
                },
            ],
            relations: vec![RelationColumn {
                from: "user".to_owned(),
                to: "server".to_owned(),
                kind: "logged_into".to_owned(),
                attrs: vec!["result".to_owned()],
            }],
            delimiter: None,
        }
    }

    fn extract(config: TabularConfig, input: &str) -> Extraction {
        let Ok(adapter) = TabularAdapter::new(config) else {
            panic!("the mapping should be usable");
        };
        let Ok(out) = adapter.extract(input.as_bytes()) else {
            panic!("the table should be readable");
        };
        out
    }

    #[test]
    fn a_mapped_table_becomes_entities_and_relations() {
        let out = extract(
            config(),
            "user,server,dept,result\nalice,db01,finance,success\nbob,db01,ops,failure\n",
        );

        assert_eq!(out.records_parsed, 2);
        // Two users and two (duplicate) servers; the core de-duplicates later.
        assert_eq!(out.entities.len(), 4);
        assert_eq!(out.relations.len(), 2);
        assert_eq!(out.relations[0].kind, "logged_into");
        assert_eq!(out.relations[0].attrs["result"], "success");
        assert_eq!(out.entities[0].attrs["dept"], "finance");
    }

    /// The point of a configurable adapter: a table it has never seen, described by the
    /// caller, works — with kinds this code has no knowledge of.
    #[test]
    fn a_completely_unfamiliar_table_works_from_its_mapping_alone() {
        let config = TabularConfig {
            domain: "ip".to_owned(),
            entities: vec![
                EntityColumn {
                    column: "part_no".to_owned(),
                    kind: "part".to_owned(),
                    attrs: Vec::new(),
                },
                EntityColumn {
                    column: "assembly".to_owned(),
                    kind: "assembly".to_owned(),
                    attrs: Vec::new(),
                },
            ],
            relations: vec![RelationColumn {
                from: "part_no".to_owned(),
                to: "assembly".to_owned(),
                kind: "fits_into".to_owned(),
                attrs: Vec::new(),
            }],
            delimiter: None,
        };
        let out = extract(config, "part_no,assembly\nP-1,A-9\nP-2,A-9\n");

        let graph = crate::build(out, crate::DEFAULT_TOP_HUBS);
        assert_eq!(graph.metrics.n_entities, 3);
        assert_eq!(graph.metrics.connected_components, 1);
        // A-9 is the hub: two parts fit into it.
        assert_eq!(graph.metrics.top_hubs[0].id, "ip:assembly:A-9");
    }

    #[test]
    fn a_tab_separated_table_is_read_when_the_delimiter_says_so() {
        let mut config = config();
        config.delimiter = Some("\t".to_owned());
        let out = extract(config, "user\tserver\tdept\tresult\nalice\tdb01\tfin\tok\n");
        assert_eq!(out.records_parsed, 1);
        assert_eq!(out.relations.len(), 1);
    }

    /// Quoted fields containing the delimiter are exactly where a hand-rolled splitter
    /// corrupts data without saying so — which is why this uses a real CSV reader.
    #[test]
    fn a_quoted_field_containing_a_comma_stays_one_value() {
        let out = extract(
            config(),
            "user,server,dept,result\n\"Doe, Alice\",db01,finance,success\n",
        );
        assert_eq!(out.entities[0].id, "ip:user:Doe, Alice");
    }

    // ── What it refuses, and how clearly ──────────────────────────────────────

    #[test]
    fn a_mapping_with_no_entity_columns_is_refused_up_front() {
        let config = TabularConfig {
            domain: "ip".to_owned(),
            ..TabularConfig::default()
        };
        let Err(error) = TabularAdapter::new(config) else {
            panic!("a mapping that can build nothing is a mistake");
        };
        assert!(error.to_string().contains("no entity columns"));
    }

    #[test]
    fn a_mapping_naming_a_missing_column_says_which_and_what_was_available() {
        let Ok(adapter) = TabularAdapter::new(config()) else {
            panic!("the mapping is well-formed");
        };
        let Err(error) = adapter.extract(b"account,host\nalice,db01\n") else {
            panic!("a mapping that matches no column must be refused");
        };
        let message = error.to_string();
        // Both halves matter: which column is wrong, and what it could have been.
        assert!(message.contains("user"), "{message}");
        assert!(message.contains("account"), "{message}");
    }

    #[test]
    fn a_row_with_nothing_in_the_mapped_columns_is_counted_not_ignored() {
        let out = extract(
            config(),
            "user,server,dept,result\nalice,db01,fin,ok\n,,,\n",
        );
        assert_eq!(out.records_parsed, 1);
        assert_eq!(
            out.records_skipped["row had no value in any mapped column"],
            1
        );
    }

    #[test]
    fn a_multi_byte_delimiter_is_refused() {
        let mut config = config();
        config.delimiter = Some("||".to_owned());
        let Err(error) = TabularAdapter::new(config) else {
            panic!("a two-byte delimiter is not a delimiter");
        };
        assert!(error.to_string().contains("one byte"));
    }

    // ── What real exported tables actually look like ──────────────────────────

    /// Excel and `PowerShell` prefix CSV with a UTF-8 BOM. Without handling it the first
    /// column name carries an invisible character and every mapping naming it "does not
    /// exist" — a true statement that helps nobody.
    #[test]
    fn a_utf8_bom_does_not_hide_the_first_column() {
        let with_bom = "\u{feff}user,server,dept,result\nalice,db01,fin,ok\n";
        let out = extract(config(), with_bom);
        assert_eq!(out.records_parsed, 1);
        assert_eq!(out.entities[0].id, "ip:user:alice");
    }

    /// Windows-exported files use CRLF; a stray \r would otherwise ride along inside the
    /// last value of every row and split one entity into two.
    #[test]
    fn crlf_line_endings_do_not_contaminate_the_last_column() {
        let out = extract(
            config(),
            "user,server,dept,result\r\nalice,db01,fin,ok\r\nbob,db01,ops,no\r\n",
        );
        assert_eq!(out.records_parsed, 2);
        // `result` is last, so a surviving \r would show up here.
        assert_eq!(out.relations[0].attrs["result"], "ok");
    }

    /// A quoted field may contain the line ending itself.
    #[test]
    fn a_quoted_field_may_span_lines() {
        let out = extract(
            config(),
            "user,server,dept,result\n\"multi\nline\",db01,fin,ok\n",
        );
        assert_eq!(out.records_parsed, 1);
        assert_eq!(out.entities[0].id, "ip:user:multi\nline");
    }

    /// Rows with more or fewer columns than the header are normal in exported data.
    #[test]
    fn ragged_rows_are_read_rather_than_aborting_the_table() {
        let out = extract(
            config(),
            "user,server,dept,result\nalice,db01\nbob,db02,ops,no,extra\n",
        );
        assert_eq!(
            out.records_parsed, 2,
            "both rows still name a user and a server"
        );
    }

    /// Bytes that are not UTF-8 cost their row, never the table.
    #[test]
    fn invalid_utf8_costs_one_row_not_the_file() {
        let mut bytes = b"user,server,dept,result\n".to_vec();
        bytes.extend(b"alice,db01,fin,ok\n");
        bytes.extend(vec![0xff, 0xfe]);
        bytes.extend(b",db02,ops,no\n");
        bytes.extend(b"carol,db03,mkt,ok\n");

        let Ok(adapter) = TabularAdapter::new(config()) else {
            panic!("the mapping is usable");
        };
        let Ok(out) = adapter.extract(&bytes) else {
            panic!("bad bytes in one row must not fail the table");
        };
        assert!(out.records_parsed >= 2, "the good rows survive");
    }

    /// A header-only file is not an error; it simply has no rows.
    #[test]
    fn a_header_without_rows_yields_an_empty_extraction() {
        let out = extract(config(), "user,server,dept,result\n");
        assert_eq!(out.records_parsed, 0);
        assert_eq!(out.entities.len(), 0);
    }

    #[test]
    fn extraction_is_deterministic() {
        let table = "user,server,dept,result\nalice,db01,fin,ok\nbob,db02,ops,no\n";
        let Ok(first) = serde_json::to_string(&extract(config(), table)) else {
            panic!("serialisable");
        };
        let Ok(second) = serde_json::to_string(&extract(config(), table)) else {
            panic!("serialisable");
        };
        assert_eq!(first, second);
    }

    #[test]
    fn empty_relation_kind_and_missing_attr_columns_are_refused() {
        let mut bad_kind = config();
        bad_kind.relations[0].kind = "   ".to_owned();
        assert!(TabularAdapter::new(bad_kind).is_err());

        let mut bad_attr = config();
        bad_attr.entities[0]
            .attrs
            .push("nonexistent_col".to_owned());
        let Ok(adapter) = TabularAdapter::new(bad_attr) else {
            panic!("header check happens at extract time");
        };
        assert!(adapter
            .extract(b"user,server,dept,result\nalice,db01,fin,ok\n")
            .is_err());
    }
}
