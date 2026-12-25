// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Newline-delimited JSON objects (JSONL / NDJSON) → entities and relations,
//! driven by an explicit field mapping ([`TabularConfig`]).
//!
//! Reuses [`crate::adapters::lines::for_each_line`] for bounded reading, so
//! malformed, truncated or non-UTF-8 lines are skipped and counted rather than
//! aborting a batch.
//!
//! There is no header to check the mapping against. A name that no record has is
//! therefore not refused but reported in [`Extraction::parts_skipped`], with the
//! number of parsed records as its count.
//!
//! An id keeps every digit of an integer. An attribute is read as a JSON number:
//! beyond 64 bits it is rounded to a float. Write it as a string to keep it exact.

use std::{collections::BTreeSet, io::BufRead};

use serde::de::IgnoredAny;
use serde_json::{Deserializer, Number, Value};

use crate::{
    adapters::{lines::for_each_line, tabular::TabularConfig},
    model::{Adapter, AdapterError, Entity, Extraction, Limits, Relation},
};

/// Reads newline-delimited JSON objects under a caller-supplied field mapping.
#[derive(Debug, Clone)]
pub struct JsonlAdapter {
    config: TabularConfig,
}

impl JsonlAdapter {
    /// Construct a JSONL adapter from the same field-mapping config as
    /// [`crate::adapters::tabular::TabularAdapter`].
    ///
    /// # Errors
    /// Returns [`AdapterError::Unusable`] if the mapping is invalid (missing domain,
    /// no entity declarations, empty column/kind, or undeclared relation endpoints).
    pub fn new(config: TabularConfig) -> Result<Self, AdapterError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The digits of an integer beyond 64 bits, which `num` holds only as a rounded float.
    ///
    /// They are read again from `line`, the JSON object that gave `num`. The `raw_value` feature
    /// of `serde_json` would give them too, but it makes one key special in every `Value`. A
    /// hostile line can use that key to nest past the depth limit, and overflow a small stack.
    fn big_integer(line: &str, key: &str, num: &Number) -> Option<String> {
        const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
        if !num.is_f64() || num.as_f64()?.abs() < TWO_POW_63 {
            return None;
        }
        let mut text = None;
        let mut rest = line.strip_prefix('{')?;
        while !rest.is_empty() {
            let mut names = Deserializer::from_str(rest).into_iter::<String>();
            let name = names.next()?.ok()?;
            rest = rest
                .get(names.byte_offset()..)?
                .trim_start()
                .strip_prefix(':')?;
            let mut values = Deserializer::from_str(rest).into_iter::<IgnoredAny>();
            values.next()?.ok()?;
            let (value, after) = rest.split_at_checked(values.byte_offset())?;
            // A name that comes twice keeps its last value, as in `Value`.
            if name == key {
                text = Some(value.trim_start());
            }
            // Past the comma, or past the closing brace.
            rest = after.trim_start().get(1..)?;
        }
        text.filter(|text| text.bytes().all(|b| b == b'-' || b.is_ascii_digit()))
            .map(str::to_owned)
    }

    /// The id in the field `key` of `obj`, which was read from `line`.
    fn field_as_string(
        line: &str,
        obj: &serde_json::Map<String, Value>,
        key: &str,
    ) -> Option<String> {
        let val = obj.get(key)?;
        let s = match val {
            Value::String(text) => text.trim().to_owned(),
            Value::Number(num) => {
                Self::big_integer(line, key, num).unwrap_or_else(|| num.to_string())
            }
            Value::Bool(flag) => flag.to_string(),
            Value::Null | Value::Array(_) | Value::Object(_) => return None,
        };
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    /// Map one line, and strike from `unseen` the field names it holds.
    fn map_line(&self, line: &str, unseen: &mut BTreeSet<&str>, out: &mut Extraction) {
        let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(line) else {
            out.skip("invalid_json_object");
            return;
        };
        unseen.retain(|name| !obj.contains_key(*name));

        let mut emitted = false;
        for spec in &self.config.entities {
            if matches!(
                obj.get(&spec.column),
                Some(Value::Array(_) | Value::Object(_))
            ) {
                out.skip_part(format!(
                    "id field `{}` holds a list or an object",
                    spec.column
                ));
            }
            let Some(raw) = Self::field_as_string(line, &obj, &spec.column) else {
                continue;
            };
            let mut entity = Entity::new(self.config.qualify(&spec.kind, &raw), spec.kind.clone());
            for attr in &spec.attrs {
                if let Some(val) = obj.get(attr) {
                    if !val.is_null() {
                        entity.attrs.insert(attr.clone(), val.clone());
                    }
                }
            }
            out.entities.push(entity);
            emitted = true;
        }

        for spec in &self.config.relations {
            let (src_raw, dst_raw) = match (
                Self::field_as_string(line, &obj, &spec.from),
                Self::field_as_string(line, &obj, &spec.to),
            ) {
                (Some(src), Some(dst)) => (src, dst),
                (None, None) => continue,
                _ => {
                    out.skip_part(format!("relation `{}` with one end missing", spec.kind));
                    continue;
                }
            };
            let (Some(src_kind), Some(dst_kind)) = (
                self.config.kind_of(&spec.from),
                self.config.kind_of(&spec.to),
            ) else {
                continue;
            };
            let src_id = self.config.qualify(src_kind, &src_raw);
            let dst_id = self.config.qualify(dst_kind, &dst_raw);
            let mut rel = Relation::new(src_id, dst_id, spec.kind.clone());
            for attr in &spec.attrs {
                if let Some(val) = obj.get(attr) {
                    if !val.is_null() {
                        rel.attrs.insert(attr.clone(), val.clone());
                    }
                }
            }
            out.relations.push(rel);
            emitted = true;
        }

        if emitted {
            out.records_parsed += 1;
        } else {
            out.skip("no_mapped_fields");
        }
    }
}

impl Adapter for JsonlAdapter {
    fn name(&self) -> &'static str {
        "jsonl"
    }

    fn extract_from(
        &self,
        input: &mut dyn BufRead,
        limits: Limits,
    ) -> Result<Extraction, AdapterError> {
        let mut unseen: BTreeSet<&str> = self.config.columns().collect();
        let mut out = for_each_line(input, limits, |line, out| {
            self.map_line(line, &mut unseen, out);
        })?;
        if out.records_parsed > 0 {
            for name in unseen {
                out.parts_skipped.insert(
                    format!("no record has the field `{name}`"),
                    out.records_parsed,
                );
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn adapter() -> JsonlAdapter {
        let mapping = serde_json::json!({
            "domain": "app",
            "entities": [
                { "column": "user", "kind": "user", "attrs": ["note"] },
                { "column": "server", "kind": "server" }
            ],
            "relations": [{ "from": "user", "to": "server", "kind": "logged_into" }]
        });
        let Ok(config) = serde_json::from_value(mapping) else {
            panic!("the mapping is well-formed");
        };
        let Ok(adapter) = JsonlAdapter::new(config) else {
            panic!("the mapping is usable");
        };
        adapter
    }

    fn extract(input: &[u8]) -> Extraction {
        let Ok(out) = adapter().extract(input) else {
            panic!("the lines should be readable");
        };
        out
    }

    /// As floats, the first two are one number, and their entities would be one node.
    #[test]
    fn an_integer_id_beyond_64_bits_keeps_every_digit() {
        let out = extract(
            br#"{"user":123456789012345678901,"server":1}
                {"user":123456789012345678902,"server":2.5}
                {"server":{"user":7},"user":7,"note":"}","us\u0065r" : -123456789012345678901 }
                {"user":-9223372036854775809,"server":1e30}"#,
        );
        let ids: Vec<&str> = out.entities.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "app:user:123456789012345678901",
                "app:server:1",
                "app:user:123456789012345678902",
                "app:server:2.5",
                "app:user:-123456789012345678901",
                "app:user:-9223372036854775809",
                "app:server:1e+30",
            ]
        );
        assert_eq!(out.relations[0].src, ids[0]);
        assert_eq!(out.relations[1].src, ids[2]);
    }

    /// With the bad byte replaced, the first two would be one name.
    #[test]
    fn a_line_that_is_not_utf8_is_skipped_and_never_repaired() {
        let lines = b"{\"user\":\"Ren\xe9\"}\n{\"user\":\"Ren\xe8\"}\n{\"user\":\"Ren\xc3\xa9\"}\n";
        let out = extract(lines);
        assert_eq!(out.records_parsed, 1);
        assert_eq!(out.entities[0].id, "app:user:Ren\u{e9}");
        assert_eq!(out.records_skipped["invalid_utf8"], 2);

        let limits = Limits {
            max_records: 2,
            ..Limits::default()
        };
        assert!(
            matches!(
                adapter().extract_from(&mut &lines[..], limits),
                Err(AdapterError::TooLarge { seen: 3, .. })
            ),
            "a skipped line is still a record for the limit"
        );
    }

    /// A table is refused when its header lacks a mapped column. Here only the count can tell.
    #[test]
    fn a_field_that_no_record_has_is_reported() {
        let out = extract(
            br#"{"usr":"alice","server":"db01","note":null}
                {"usr":"bob","server":"db02"}"#,
        );
        assert_eq!(out.records_parsed, 2);
        assert_eq!(
            out.parts_skipped,
            BTreeMap::from([
                ("no record has the field `user`".to_owned(), 2),
                ("relation `logged_into` with one end missing".to_owned(), 2),
            ]),
            "`note` is there, although it is null"
        );

        for nothing_parsed in [&b""[..], b"\n\n", br#"{"other":1}"#] {
            assert!(extract(nothing_parsed).parts_skipped.is_empty());
        }
    }

    #[test]
    fn an_id_that_is_a_list_or_an_object_is_counted_once_per_record() {
        let out = extract(
            br#"{"user":"alice","server":["db01","db02"],"note":["a list is a fine attribute"]}
                {"user":"bob","server":{"name":"db01"}}"#,
        );
        assert_eq!(out.records_parsed, 2);
        assert_eq!(out.relations.len(), 0);
        assert_eq!(
            out.parts_skipped,
            BTreeMap::from([
                ("id field `server` holds a list or an object".to_owned(), 2),
                ("relation `logged_into` with one end missing".to_owned(), 2),
            ])
        );
    }
}
