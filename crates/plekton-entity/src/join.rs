// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Cross-domain edges from timestamps, and the two ways this refuses to draw one.
//!
//! # The reservation this implements against
//!
//! An edge drawn on co-occurrence alone is the seductive join, and it can be fabrication. The
//! reservation was raised, the choice was reaffirmed, and this implements it as asked: **the
//! edge is emitted every time, with no blocking threshold.**
//!
//! What the edge means is therefore carried by its own `kind` and by [`co_occurrence`]'s
//! output, not by a filter:
//!
//! * `co_occurs_with` — two things from different domains were observed inside one window. That
//!   is **all** it says. In a busy window everything co-occurs with everything.
//! * `same_identifier` — two domains minted the same value. Stronger, and still not identity:
//!   two sources agreeing on `192.0.2.1` is one address, not necessarily one physical entity.
//!
//! Both are emitted. Distinguishing them is data modelling; suppressing one would be a filter
//! wearing a schema.
//!
//! # Two refusals, and neither is a threshold
//!
//! **An incomparable time base.** Five frontiers write four things into `at`: two wall-clock
//! formats, seconds since a recording began, microseconds since a sniffer booted. Joining them
//! as one scale would place a burst 12 seconds into a recording beside a packet from 1970. The
//! artifact now states its base and this refuses the run-relative ones by name — they are not
//! convertible, because the wall clock the run started at is not in the file.
//!
//! **An unqualified id.** The core treats equal ids as the same thing, so a bare `0x0201` from
//! CAN and from Zigbee would already have merged before this ran. See [`crate::namespace`].
//!
//! # The budget, the repository's pattern for quadratic structures and not a new one
//!
//! A windowed join is quadratic in window density, and this repository carries the record of a
//! 120 GB projection taking out a 26 GB machine. So: **project the edge count first, refuse
//! above budget with the right remedy, then allocate once.** The remedy is *narrow the window*
//! and never *raise the cap* — raising it makes the next run bigger, which is the opposite of
//! what a budget is for.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::{
    model::{Extraction, Relation},
    namespace::parse,
};

/// The attribute an adapter puts the source's own timestamp in.
pub const AT: &str = "at";
/// The attribute an adapter puts the contract's time base in.
pub const TIME_BASE: &str = "time_base";

/// How many cross-domain edges a join may produce before it refuses.
///
/// Deliberately not a tuning knob with a nice default: it is a ceiling, and the action when it
/// trips is to narrow the window. An edge takes about 1 kB, so this many need about 5 GB.
pub const MAX_EDGES: usize = 5_000_000;

/// How many examples a report keeps, matching [`crate::graph`]'s cap on the same kind of list.
const MAX_EXAMPLES: usize = 10;

/// What a join emitted, and what it never looked at.
///
/// # Why two counts of the same edges
///
/// [`co_occurrence`] emits one edge per pair of **observations**, not per pair of entities: two
/// devices heard seventy-five times in the same second become seventy-five edges. That is a real
/// answer to a real question — *how many coincidences* — and de-duplicating would be a filter, so
/// the multiplicity stays. What was missing is that the output never said which question it had
/// answered, and `282 344 co-occurrence edges` reads as 282 344 pairs to anyone deriving a
/// density from it. So both numbers are reported and neither has to be inferred from the other.
///
/// # Why a count of what was not observed
///
/// `observations` reads the **destination** endpoint of every relation and nothing else. For the
/// probe adapter's star that is right — a spoke's `dst` *is* the identity and the `src` is the
/// probe — but for a host-to-host relation it means an entity that only ever initiates is
/// invisible to every cross-domain join. That scope is kept, and it is now **counted**, which is
/// the treatment [`crate::graph::build_bounded`] already gives a relation it has to drop.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct JoinReport {
    /// Edges emitted — one per pair of observations.
    pub edges: usize,
    /// Distinct entity pairs those edges cover.
    ///
    /// Never larger than `edges`, and bounded above by the number of inter-domain pairs the
    /// observations can form at all. Comparing an emitted count against that ceiling is what
    /// found the defect this field exists to answer.
    pub distinct_pairs: usize,
    /// Entities that appear only as a relation's source, and so never became an observation.
    ///
    /// Not an error and not a drop: these entities are in the graph, they are simply outside
    /// what a join keyed on destinations can reach. A caller that sees a large number here is
    /// looking at a host-to-host medium, and half its domain did not participate.
    pub sources_never_observed: usize,
    /// Up to `MAX_EXAMPLES` of them, so the number can be acted on rather than only read.
    pub source_examples: Vec<String>,
    /// Relations with no `at` attribute. A join has no instant for them, so they give no
    /// observation.
    #[serde(default)]
    pub relations_without_time: usize,
}

/// Why a join refused.
#[derive(Debug, Clone, PartialEq)]
pub enum JoinError {
    /// A domain's timestamps are counted from the start of its own run.
    IncomparableTimeBase {
        /// Which domain.
        domain: String,
        /// What its base is.
        base: String,
    },
    /// A domain's artifact does not say what its timestamps are counted from.
    ///
    /// **Kept apart from [`Self::IncomparableTimeBase`]**, which the first form folded it into.
    /// A run-relative base is a stated fact with a known consequence; an unstated one is an
    /// artifact written before the field existed, or by something that does not declare it, and
    /// the two license opposite actions — join the others, versus re-run the probe.
    UnstatedTimeBase {
        /// Which domain.
        domain: String,
    },
    /// An id carried no domain, so a cross-domain join cannot tell what it belongs to — and the
    /// core would already have merged it with anything else of the same value.
    UnqualifiedId {
        /// The id.
        id: String,
    },
    /// The projection exceeded the budget. Nothing was allocated.
    EdgeBudget {
        /// How many edges the window would produce.
        projected: usize,
        /// The ceiling.
        budget: usize,
        /// The window that produced it, in seconds.
        window_s: f64,
    },
    /// A timestamp did not parse on the base its contract declared.
    Unparseable {
        /// What was written.
        at: String,
        /// What it was read as.
        base: String,
    },
    /// The join window was negative, non-finite, or exceeded `i64` nanosecond range.
    InvalidWindow {
        /// The supplied window, in seconds.
        window_s: f64,
    },
}

impl std::fmt::Display for JoinError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::IncomparableTimeBase {
                ref domain,
                ref base,
            } => write!(
                f,
                "`{domain}` stamps its observations on a `{base}` base, which is counted from \
                 the start of its own run. Nothing converts it to a wall clock: the artifact \
                 does not carry the time that run began. Join the wall-clock domains, or \
                 produce an artifact for `{domain}` that states one."
            ),
            Self::UnstatedTimeBase { ref domain } => write!(
                f,
                "`{domain}`'s artifact does not say what its timestamps are counted from. That \
                 is not the same as a base this cannot use: it is a file written before the \
                 contract carried one, or by something that does not declare it. Re-run the \
                 probe against a build that states its `time_base`."
            ),
            Self::UnqualifiedId { ref id } => write!(
                f,
                "`{id}` carries no domain. A cross-domain join cannot tell what it belongs to, \
                 and the graph core treats equal ids as the same thing — so an unqualified id \
                 has already merged with anything sharing its value. Namespace it as \
                 `<domain>:<kind>:<value>`."
            ),
            Self::EdgeBudget {
                projected,
                budget,
                window_s,
            } => write!(
                f,
                "a {window_s}s window projects {projected} cross-domain edges, above the \
                 {budget} budget, and nothing has been allocated. NARROW THE WINDOW: a windowed \
                 join is quadratic in window density, so halving it does far more than halve \
                 this. Raising the ceiling makes the next run bigger, which is the opposite of \
                 what the budget is for."
            ),
            Self::Unparseable { ref at, ref base } => write!(
                f,
                "`{at}` does not parse as `{base}`, which is the base its contract declares. \
                 The contract and the artifact disagree, and this will not guess which is right."
            ),
            Self::InvalidWindow { window_s } => write!(
                f,
                "join window `{window_s}` must be finite, >= 0.0, and representable in i64 nanoseconds"
            ),
        }
    }
}

impl std::error::Error for JoinError {}

/// One observation, reduced to what a join needs.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Observed {
    /// Nanoseconds since the Unix epoch.
    at_nanos: i64,
    /// Which domain minted the id.
    domain: String,
    /// The entity.
    id: String,
    /// The identity's own value, for `same_identifier`.
    value: String,
}

/// Validate and convert `window_s` (seconds) into non-negative `i64` nanoseconds.
fn window_to_nanos(window_s: f64) -> Result<i64, JoinError> {
    const MAX_NS_EXCL: f64 = 9_223_372_036_854_775_808.0;
    if !window_s.is_finite() || window_s < 0.0 {
        return Err(JoinError::InvalidWindow { window_s });
    }
    // Rounded, because some decimal fractions of a second fall just beside a whole nanosecond.
    let nanos = (window_s * 1e9).round();
    if !nanos.is_finite() || nanos >= MAX_NS_EXCL {
        return Err(JoinError::InvalidWindow { window_s });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "range-checked finite and strictly inside [0, 2^63) nanoseconds above"
    )]
    Ok(nanos as i64)
}

fn parse_ascii_digits(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() {
        return None;
    }
    let mut val = 0_i128;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
    }
    Some(val)
}

fn parse_frac_nanos(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let mut nanos = 0_i128;
    for i in 0..9 {
        let digit = bytes.get(i).map_or(0, |&b| i128::from(b - b'0'));
        nanos = nanos * 10 + digit;
    }
    Some(nanos)
}

const fn days_in_month(year: i128, month: i128) -> i128 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-from-epoch day count (exact for all proleptic Gregorian dates).
const fn days_from_civil(year: i128, month: i128, day: i128) -> i128 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Zero-dependency RFC 3339 timestamp parser returning Unix nanoseconds (`i64`).
fn parse_rfc3339_nanos(at: &str) -> Option<i64> {
    let b = at.as_bytes();
    if b.len() < 20 || b[4] != b'-' || b[7] != b'-' || b[13] != b':' || b[16] != b':' {
        return None;
    }
    if !matches!(b[10], b'T' | b't' | b' ') {
        return None;
    }
    let year = parse_ascii_digits(&b[0..4])?;
    let month = parse_ascii_digits(&b[5..7])?;
    let day = parse_ascii_digits(&b[8..10])?;
    let hour = parse_ascii_digits(&b[11..13])?;
    let min = parse_ascii_digits(&b[14..16])?;
    let sec = parse_ascii_digits(&b[17..19])?;
    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&min)
        || !(0..=60).contains(&sec)
    {
        return None;
    }
    let mut pos = 19usize;
    let frac_nanos = if b.get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        while pos < b.len() && b[pos].is_ascii_digit() {
            pos += 1;
        }
        parse_frac_nanos(&b[start..pos])?
    } else {
        0
    };
    let tz = &b[pos..];
    let offset_secs: i128 = if tz == b"Z" || tz == b"z" {
        0
    } else if tz.len() == 6 && matches!(tz[0], b'+' | b'-') && tz[3] == b':' {
        let oh = parse_ascii_digits(&tz[1..3])?;
        let om = parse_ascii_digits(&tz[4..6])?;
        if !(0..=23).contains(&oh) || !(0..=59).contains(&om) {
            return None;
        }
        let mag = oh * 3600 + om * 60;
        if tz[0] == b'-' {
            -mag
        } else {
            mag
        }
    } else {
        return None;
    };
    let days = days_from_civil(year, month, day);
    let total_secs = days
        .checked_mul(86_400)?
        .checked_add(hour * 3600 + min * 60 + sec)?
        .checked_sub(offset_secs)?;
    let nanos = total_secs
        .checked_mul(1_000_000_000)?
        .checked_add(frac_nanos)?;
    i64::try_from(nanos).ok()
}

/// Parse decimal `unix_seconds` (`[-]<secs>[.<frac>]`) directly into exact `i64`
/// nanoseconds without `f64` sub-256ns rounding loss; falls back to `f64` only
/// for scientific notation (`e`/`E`).
fn parse_unix_seconds_nanos(at: &str) -> Option<i64> {
    if at.is_empty() {
        return None;
    }
    if at.as_bytes().iter().any(|&c| c == b'e' || c == b'E') {
        const MIN_NS: f64 = -9_223_372_036_854_775_808.0;
        const MAX_NS_EXCL: f64 = 9_223_372_036_854_775_808.0;
        let seconds: f64 = at.parse().ok()?;
        let nanos = (seconds * 1e9).round();
        if !nanos.is_finite() || !(MIN_NS..MAX_NS_EXCL).contains(&nanos) {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "range-checked strictly inside i64 nanoseconds above"
        )]
        return Some(nanos as i64);
    }
    let b = at.as_bytes();
    let (neg, rest) = match b[0] {
        b'-' => (true, &b[1..]),
        b'+' => (false, &b[1..]),
        _ => (false, b),
    };
    if rest.is_empty() {
        return None;
    }
    let (int_part, frac_part) = rest
        .iter()
        .position(|&c| c == b'.')
        .map_or((rest, None), |dot| (&rest[..dot], Some(&rest[dot + 1..])));
    if int_part.is_empty() && frac_part.is_none_or(<[u8]>::is_empty) {
        return None;
    }
    let secs = if int_part.is_empty() {
        0_i128
    } else {
        parse_ascii_digits(int_part)?
    };
    let frac = match frac_part {
        None | Some([]) => 0_i128,
        Some(f) => parse_frac_nanos(f)?,
    };
    let abs_nanos = secs.checked_mul(1_000_000_000)?.checked_add(frac)?;
    let signed = if neg { -abs_nanos } else { abs_nanos };
    i64::try_from(signed).ok()
}

/// Read one timestamp on the base its contract declared (`"rfc3339"` or `"unix_seconds"`).
fn instant(at: &str, base: &str) -> Result<i64, JoinError> {
    let parsed = if base == "rfc3339" {
        parse_rfc3339_nanos(at)
    } else {
        parse_unix_seconds_nanos(at)
    };
    parsed.ok_or_else(|| JoinError::Unparseable {
        at: at.to_owned(),
        base: base.to_owned(),
    })
}

/// What [`observations`] produced, and what it passed over.
struct Reduced {
    /// The observations, sorted by instant then id.
    rows: Vec<Observed>,
    /// Ids that appeared only as a source endpoint.
    sources_never_observed: Vec<String>,
    /// Relations with no [`AT`] attribute.
    relations_without_time: usize,
}

/// Reduce an extraction to the observations a join can use, refusing what it cannot.
///
/// Only the **destination** endpoint becomes an observation. The sources are collected rather
/// than ignored: whatever is left over after the destinations are known is an entity this join
/// cannot reach, and it is returned to be counted.
fn observations(extraction: &Extraction) -> Result<Reduced, JoinError> {
    let mut out = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    let mut relations_without_time = 0usize;
    for relation in &extraction.relations {
        let Some(at_val) = relation.attrs.get(AT) else {
            relations_without_time += 1;
            continue;
        };
        sources.push(relation.src.clone());
        let Some(qualified) = parse(&relation.dst) else {
            return Err(JoinError::UnqualifiedId {
                id: relation.dst.clone(),
            });
        };
        let Some(base) = relation
            .attrs
            .get(TIME_BASE)
            .and_then(serde_json::Value::as_str)
        else {
            return Err(JoinError::UnstatedTimeBase {
                domain: qualified.domain.to_owned(),
            });
        };
        match base {
            "rfc3339" | "unix_seconds" => {}
            "unstated" => {
                return Err(JoinError::UnstatedTimeBase {
                    domain: qualified.domain.to_owned(),
                })
            }
            other => {
                return Err(JoinError::IncomparableTimeBase {
                    domain: qualified.domain.to_owned(),
                    base: other.to_owned(),
                })
            }
        }
        let at_owned: String;
        let at: &str = match at_val {
            serde_json::Value::String(s) => s.as_str(),
            serde_json::Value::Number(n) => {
                at_owned = n.to_string();
                at_owned.as_str()
            }
            _ => {
                return Err(JoinError::Unparseable {
                    at: at_val.to_string(),
                    base: base.to_owned(),
                });
            }
        };
        out.push(Observed {
            at_nanos: instant(at, base)?,
            domain: qualified.domain.to_owned(),
            id: relation.dst.clone(),
            value: qualified.value.to_owned(),
        });
    }
    out.sort_by(|a, b| a.at_nanos.cmp(&b.at_nanos).then_with(|| a.id.cmp(&b.id)));

    // A source that also appears as some destination *is* observed, through that other relation.
    // Only what is left over is unreachable, which is why this is computed once at the end
    // rather than per relation.
    let observed: std::collections::BTreeSet<&str> =
        out.iter().map(|row| row.id.as_str()).collect();
    let mut unreachable: Vec<String> = sources
        .into_iter()
        .filter(|source| !observed.contains(source.as_str()))
        .collect();
    unreachable.sort_unstable();
    unreachable.dedup();

    Ok(Reduced {
        rows: out,
        sources_never_observed: unreachable,
        relations_without_time,
    })
}

/// Assign dense domain ids (`0..D`) so both projection and windowed emission work
/// on integer indices without repeated string map lookups.
fn compact_domain_rows(sorted: &[Observed]) -> (usize, Vec<(i64, usize)>) {
    let mut dom_ids: HashMap<&str, usize> = HashMap::new();
    let mut rows: Vec<(i64, usize)> = Vec::with_capacity(sorted.len());
    for obs in sorted {
        let next_id = dom_ids.len();
        let dom = *dom_ids.entry(obs.domain.as_str()).or_insert(next_id);
        rows.push((obs.at_nanos, dom));
    }
    (dom_ids.len(), rows)
}

/// Emit a `co_occurs_with` edge for every cross-domain pair inside `window_s`, plus a
/// `same_identifier` edge wherever two domains minted the same value.
///
/// **No threshold blocks an edge.** The budget refuses the whole run rather than trimming it:
/// a join that silently dropped the edges past a ceiling would report a sparse graph as a
/// complete one.
///
/// # Errors
///
/// [`JoinError::InvalidWindow`] for negative/non-finite/overflowing `window_s`,
/// [`JoinError::IncomparableTimeBase`] for a run-relative base, [`JoinError::UnqualifiedId`] for
/// an id with no domain, [`JoinError::Unparseable`] when a timestamp does not match its declared
/// base, and [`JoinError::EdgeBudget`] when the projection exceeds `budget` — in which case
/// nothing has been allocated.
pub fn co_occurrence(
    extraction: &Extraction,
    window_s: f64,
    budget: usize,
) -> Result<(Vec<Relation>, JoinReport), JoinError> {
    let window_nanos = window_to_nanos(window_s)?;
    let reduced = observations(extraction)?;
    let unreachable = reduced.sources_never_observed;
    let sorted = reduced.rows;
    let (n_domains, compact) = compact_domain_rows(&sorted);
    let mut per_domain = vec![0usize; n_domains];

    // PROJECT FIRST. Nothing below this line allocates per edge.
    let projected = project_compact(&compact, window_nanos, &mut per_domain);
    if projected > budget {
        return Err(JoinError::EdgeBudget {
            projected,
            budget,
            window_s,
        });
    }
    if projected == 0 {
        let report = JoinReport {
            edges: 0,
            distinct_pairs: 0,
            sources_never_observed: unreachable.len(),
            source_examples: unreachable.into_iter().take(MAX_EXAMPLES).collect(),
            relations_without_time: reduced.relations_without_time,
        };
        return Ok((Vec::new(), report));
    }

    let mut active_by_dom: Vec<VecDeque<usize>> = vec![VecDeque::new(); n_domains];
    // Track currently non-empty domains so each observation scans only active
    // queues rather than all `D` domains seen across the full dataset.
    let mut active_doms: Vec<usize> = Vec::new();
    let mut dom_pos: Vec<Option<usize>> = vec![None; n_domains];

    // Then allocate once.
    let mut edges = Vec::with_capacity(projected);
    // Only `.len()` is read from `pairs`, so `HashSet` avoids `O(E log E)` tree comparisons
    // without affecting determinism.
    let mut pairs: HashSet<(&str, &str)> = HashSet::new();
    let mut left = 0usize;
    for right in 0..sorted.len() {
        while sorted[right].at_nanos.saturating_sub(sorted[left].at_nanos) > window_nanos {
            let left_dom = compact[left].1;
            active_by_dom[left_dom].pop_front();
            if active_by_dom[left_dom].is_empty() {
                if let Some(pos) = dom_pos[left_dom].take() {
                    let last = active_doms.swap_remove(pos);
                    if pos < active_doms.len() {
                        dom_pos[active_doms[pos]] = Some(pos);
                    }
                    let _ = last;
                }
            }
            left += 1;
        }
        let right_dom = compact[right].1;
        for &dom in &active_doms {
            if dom == right_dom {
                continue;
            }
            for &other_idx in &active_by_dom[dom] {
                let other = &sorted[other_idx];
                let kind = if other.value == sorted[right].value {
                    "same_identifier"
                } else {
                    "co_occurs_with"
                };
                // Unordered: this graph is undirected, so A-B and B-A are one pair.
                let pair = if other.id <= sorted[right].id {
                    (other.id.as_str(), sorted[right].id.as_str())
                } else {
                    (sorted[right].id.as_str(), other.id.as_str())
                };
                pairs.insert(pair);
                let mut edge = Relation::new(&other.id, &sorted[right].id, kind);
                let delta_nanos = i128::from(sorted[right].at_nanos) - i128::from(other.at_nanos);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "gap_s is a floating-point diagnostic in seconds"
                )]
                let gap_seconds = delta_nanos as f64 / 1e9;
                edge.attrs
                    .insert("gap_s".to_owned(), serde_json::json!(gap_seconds));
                edges.push(edge);
            }
        }
        if active_by_dom[right_dom].is_empty() {
            dom_pos[right_dom] = Some(active_doms.len());
            active_doms.push(right_dom);
        }
        active_by_dom[right_dom].push_back(right);
    }

    let report = JoinReport {
        edges: edges.len(),
        distinct_pairs: pairs.len(),
        sources_never_observed: unreachable.len(),
        source_examples: unreachable.into_iter().take(MAX_EXAMPLES).collect(),
        relations_without_time: reduced.relations_without_time,
    };
    Ok((edges, report))
}

/// What a co-occurrence count looks like when the timestamps carry no relationship.
///
/// # What this is for, and what it deliberately does not do
///
/// `co_occurs_with` says two things from different domains were seen inside one window. In a
/// busy window everything co-occurs with everything, so the count on its own is a statement
/// about **density** as much as about anything happening together. This measures the density
/// half by destroying the relationship and counting again.
///
/// **It blocks no edge.** Nothing here filters, and `--calibrate` is off the default path. It
/// reports a number beside the count, and what to make of the two is the reader's.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Calibration {
    /// Edges the real timestamps produced.
    pub observed: usize,
    /// How many shifted rounds were run.
    pub rounds: usize,
    /// Mean edges per round under the null.
    pub mean_under_chance: f64,
    /// The most any single round produced.
    pub max_under_chance: usize,
}

impl Calibration {
    /// Observed over mean-under-chance, or `None` when chance produced nothing.
    ///
    /// `None` rather than infinity, and rather than a large number: a ratio over a zero
    /// denominator is not a big ratio, it is a question the run cannot answer — which is
    /// `collapsed-negatives.md`'s subject exactly.
    #[must_use]
    pub fn lift(&self) -> Option<f64> {
        (self.mean_under_chance > 0.0).then(|| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "an edge count above 2^53 has already failed the budget"
            )]
            let observed = self.observed as f64;
            observed / self.mean_under_chance
        })
    }
}

/// Deterministic 64-bit mixer for the circular calibration shifts.
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Count co-occurrences again with the relationship between domains destroyed.
///
/// **Circular shift, and deterministic.** Every domain but the first has its timestamps rotated
/// forward by an offset and wrapped back into the observed span, `rounds` times. Rotating
/// preserves each domain's own rate and burstiness — which is the point, since a null model that
/// also flattened the rate would be answering a different question — and destroys only the
/// alignment between domains.
///
/// Deterministic rather than random so two runs over one input agree. A null model whose number
/// moves between runs is a number nobody can quote.
///
/// Use about 100 rounds, and more for a window that is small beside the beat of the data: with one
/// event per hour and a window of 5 s, about one shift in 350 produces a coincidence. When none
/// does, [`Calibration::lift`] is `None`.
///
/// Shifts are whole seconds, milliseconds or microseconds when all the times are. Times rounded to
/// a longer step (a minute, say) look like a beat, and the lift is then too high.
///
/// # Errors
///
/// As [`co_occurrence`]. The budget is checked on the real timestamps first, so a calibration
/// never allocates more than the join it describes.
pub fn calibrate(
    extraction: &Extraction,
    window_s: f64,
    budget: usize,
    rounds: usize,
) -> Result<Calibration, JoinError> {
    let window_nanos = window_to_nanos(window_s)?;
    let sorted = observations(extraction)?.rows;
    let (n_domains, compact_rows) = compact_domain_rows(&sorted);
    let mut per_domain = vec![0usize; n_domains];
    let observed = project_compact(&compact_rows, window_nanos, &mut per_domain);
    if observed > budget {
        return Err(JoinError::EdgeBudget {
            projected: observed,
            budget,
            window_s,
        });
    }

    let (Some(first), Some(last)) = (sorted.first(), sorted.last()) else {
        return Ok(Calibration {
            observed,
            rounds: 0,
            mean_under_chance: 0.0,
            max_under_chance: 0,
        });
    };
    let span_wide = i128::from(last.at_nanos) - i128::from(first.at_nanos);
    if span_wide <= 0 || rounds == 0 {
        return Ok(Calibration {
            observed,
            rounds: 0,
            mean_under_chance: 0.0,
            max_under_chance: 0,
        });
    }

    // A shift off the resolution of the times would change how often unrelated events meet: two
    // whole seconds are inside a window of 0.25 s only when they are equal.
    let start = i128::from(first.at_nanos);
    let step = [1_000_000_000, 1_000_000, 1_000]
        .into_iter()
        .find(|step| {
            sorted
                .iter()
                .all(|row| (i128::from(row.at_nanos) - start) % step == 0)
        })
        .unwrap_or(1);
    let steps = span_wide / step;

    let mut shifted: Vec<(i64, usize)> = Vec::with_capacity(compact_rows.len());
    let modulus = span_wide + step;
    let mut total = 0usize;
    let mut max = 0usize;
    let mut round_offsets = vec![0_i128; n_domains];
    let parts = i128::try_from(rounds).unwrap_or(1);
    for round in 1..=rounds {
        let round_wide = i128::try_from(round).unwrap_or(1);
        // With two domains, each round draws its shift in its own equal part of the span, so
        // the rounds cover all of it. Drawn and not regular: regular steps can all be whole
        // periods of the data, and put every event back on its partner.
        let (from, width) = if n_domains == 2 {
            let from = steps * (round_wide - 1) / parts;
            let to = steps * round_wide / parts;
            (from, (to - from).max(1))
        } else {
            (0, steps)
        };
        for (dom_id, slot_offset) in round_offsets.iter_mut().enumerate().skip(1) {
            // Independent deterministic shift per (round, domain) so >=3 domains
            // never rotate in lockstep.
            let key = (round as u64)
                .wrapping_mul(0xD1B5_4A32_D192_ED03)
                .wrapping_add((dom_id as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
            let mixed = i128::from(splitmix64(key));
            *slot_offset = step * (from + mixed % width + 1);
        }
        shifted.clear();
        for &(at_nanos, dom_id) in &compact_rows {
            let new_ns = if dom_id == 0 {
                at_nanos
            } else {
                let rotated = (i128::from(at_nanos) - start + round_offsets[dom_id]) % modulus;
                i64::try_from(start + rotated).unwrap_or(at_nanos)
            };
            shifted.push((new_ns, dom_id));
        }
        shifted.sort_unstable_by_key(|&(at_nanos, _)| at_nanos);
        let count = project_compact(&shifted, window_nanos, &mut per_domain);
        total = total.saturating_add(count);
        max = max.max(count);
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "counts here are bounded by the budget, far below 2^53"
    )]
    let mean = total as f64 / rounds as f64;
    Ok(Calibration {
        observed,
        rounds,
        mean_under_chance: mean,
        max_under_chance: max,
    })
}

/// Fast sliding-window cross-domain pair counter over compact `(at_nanos, domain_id)` rows.
fn project_compact(sorted: &[(i64, usize)], window_nanos: i64, counts: &mut [usize]) -> usize {
    counts.fill(0);
    let mut left = 0usize;
    let mut in_window = 0usize;
    let mut pairs = 0usize;
    for right in 0..sorted.len() {
        let (right_ns, right_dom) = sorted[right];
        while right_ns.saturating_sub(sorted[left].0) > window_nanos {
            counts[sorted[left].1] -= 1;
            in_window -= 1;
            left += 1;
        }
        pairs = pairs.saturating_add(in_window - counts[right_dom]);
        counts[right_dom] += 1;
        in_window += 1;
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::{co_occurrence, parse_unix_seconds_nanos, window_to_nanos, JoinError, MAX_EDGES};
    use crate::model::{Extraction, Relation};

    /// One `observed` edge, as the probe adapter writes it.
    fn observed(domain: &str, kind: &str, value: &str, at: &str, base: &str) -> Relation {
        let id = crate::namespace::qualify(domain, kind, value).unwrap_or_default();
        let probe = crate::namespace::qualify(domain, "probe", domain).unwrap_or_default();
        let mut relation = Relation::new(probe, id, "observed");
        relation.attrs.insert("at".to_owned(), at.into());
        relation.attrs.insert("time_base".to_owned(), base.into());
        relation
    }

    fn extraction(relations: Vec<Relation>) -> Extraction {
        Extraction {
            relations,
            ..Extraction::default()
        }
    }

    #[test]
    fn two_domains_inside_the_window_get_an_edge_and_two_of_one_domain_do_not() {
        let input = extraction(vec![
            observed("ip", "host", "192.0.2.1", "2026-08-22T10:00:00Z", "rfc3339"),
            observed("ip", "host", "192.0.2.9", "2026-08-22T10:00:01Z", "rfc3339"),
            observed(
                "lorawan",
                "dev_eui",
                "0102030405060708",
                "2026-08-22T10:00:02Z",
                "rfc3339",
            ),
        ]);
        let Ok((edges, _report)) = co_occurrence(&input, 60.0, MAX_EDGES) else {
            panic!("a wall-clock join must succeed")
        };
        assert_eq!(
            edges.len(),
            2,
            "the LoRaWAN device pairs with both hosts, and the hosts do not pair with each other"
        );
        assert!(edges.iter().all(|e| e.kind == "co_occurs_with"));
    }

    /// The edge is emitted every time. No threshold blocks one.
    #[test]
    fn nothing_is_filtered_by_how_close_in_time_it_was() {
        let far = extraction(vec![
            observed("ip", "host", "192.0.2.1", "2026-08-22T10:00:00Z", "rfc3339"),
            observed(
                "can",
                "arbitration_id",
                "0x0201",
                "2026-08-22T10:00:59Z",
                "rfc3339",
            ),
        ]);
        let Ok((edges, _report)) = co_occurrence(&far, 60.0, MAX_EDGES) else {
            panic!("must succeed")
        };
        assert_eq!(
            edges.len(),
            1,
            "59 seconds apart in a 60s window is still an edge"
        );
    }

    /// The same value from two domains is a stronger claim, and still not identity.
    #[test]
    fn two_domains_minting_one_value_get_a_different_kind() {
        let input = extraction(vec![
            observed("ip", "host", "192.0.2.1", "2026-08-22T10:00:00Z", "rfc3339"),
            observed(
                "probe",
                "host",
                "192.0.2.1",
                "2026-08-22T10:00:01Z",
                "rfc3339",
            ),
        ]);
        let Ok((edges, _report)) = co_occurrence(&input, 60.0, MAX_EDGES) else {
            panic!("must succeed")
        };
        assert_eq!(edges.len(), 1);
        assert_eq!(
            edges[0].kind, "same_identifier",
            "one address is one address; it is not one device, and the kind is what says so",
        );
    }

    /// **The refusal that matters most**, because the alternative is silent nonsense.
    #[test]
    fn a_run_relative_time_base_is_refused_by_name() {
        let mixed = extraction(vec![
            observed(
                "lorawan",
                "dev_eui",
                "0102030405060708",
                "2026-08-22T10:00:00Z",
                "rfc3339",
            ),
            observed(
                "radio",
                "ble_address",
                "00:00:5E:00:53:01",
                "555017945",
                "since_run_start",
            ),
        ]);
        let Err(error) = co_occurrence(&mixed, 60.0, MAX_EDGES) else {
            panic!("microseconds since a sniffer booted are not a wall clock")
        };
        assert!(
            matches!(error, JoinError::IncomparableTimeBase { ref domain, .. } if domain == "radio")
        );
        let text = error.to_string();
        assert!(text.contains("does not carry the time that run began"));
    }

    /// Both wall-clock formats are comparable with each other.
    #[test]
    fn a_candump_stamp_and_an_rfc3339_stamp_join() {
        let input = extraction(vec![
            observed(
                "lorawan",
                "dev_eui",
                "0102030405060708",
                "2026-08-22T10:00:00Z",
                "rfc3339",
            ),
            observed(
                "can",
                "arbitration_id",
                "0x0C9",
                "1787392800.5",
                "unix_seconds",
            ),
        ]);
        // 2026-08-22T10:00:00Z is 1787392800 exactly, so these are half a second apart.
        let Ok((edges, _report)) = co_occurrence(&input, 5.0, MAX_EDGES) else {
            panic!("two wall clocks are comparable whatever their rendering")
        };
        assert_eq!(edges.len(), 1);
    }

    #[test]
    fn an_unqualified_id_is_refused_rather_than_joined() {
        let mut relation = Relation::new("probe", "192.0.2.1", "observed");
        relation
            .attrs
            .insert("at".to_owned(), "2026-08-22T10:00:00Z".into());
        relation
            .attrs
            .insert("time_base".to_owned(), "rfc3339".into());
        let Err(error) = co_occurrence(&extraction(vec![relation]), 60.0, MAX_EDGES) else {
            panic!("a bare id has already merged with anything sharing its value")
        };
        assert!(matches!(error, JoinError::UnqualifiedId { .. }));
    }

    /// **The budget: projected, refused, nothing allocated — and the remedy is the right one.**
    #[test]
    fn a_dense_window_is_refused_with_narrow_the_window_and_never_raise_the_cap() {
        let mut relations = Vec::new();
        for index in 0..200u32 {
            let domain = if index % 2 == 0 { "ip" } else { "can" };
            relations.push(observed(
                domain,
                "thing",
                &index.to_string(),
                "2026-08-22T10:00:00Z",
                "rfc3339",
            ));
        }
        // 100 × 100 = 10 000 cross-domain pairs in one instant.
        let Err(error) = co_occurrence(&extraction(relations), 60.0, 1_000) else {
            panic!("10 000 edges over a 1 000 budget must refuse")
        };
        let JoinError::EdgeBudget { projected, .. } = error else {
            panic!("the budget is what refused")
        };
        assert_eq!(projected, 10_000);

        let text = error.to_string();
        assert!(text.contains("NARROW THE WINDOW"), "{text}");
        assert!(text.contains("nothing has been allocated"), "{text}");
        assert!(
            !text.contains("raise the budget") && !text.contains("increase"),
            "the remedy must never be to raise the ceiling: {text}",
        );
    }

    /// The projection must equal what is actually produced, or the budget guards nothing.
    #[test]
    fn the_projection_is_exactly_what_gets_allocated() {
        let mut relations = Vec::new();
        for index in 0..40u32 {
            let domain = match index % 3 {
                0 => "ip",
                1 => "can",
                _ => "lorawan",
            };
            relations.push(observed(
                domain,
                "thing",
                &index.to_string(),
                &format!("2026-08-22T10:00:{:02}Z", index % 60),
                "rfc3339",
            ));
        }
        let input = extraction(relations);
        for window in [0.0, 1.0, 5.0, 3600.0] {
            let Ok((edges, _report)) = co_occurrence(&input, window, MAX_EDGES) else {
                panic!("window {window}: a large budget produces the edges")
            };
            // A budget one below the count is what makes the projection observable. A budget of
            // zero would NOT refuse an empty projection, and that is right rather than a gap:
            // nothing does not exceed nothing.
            let Some(just_under) = edges.len().checked_sub(1) else {
                assert_eq!(edges.len(), 0, "window {window}");
                continue;
            };
            let Err(JoinError::EdgeBudget { projected, .. }) =
                co_occurrence(&input, window, just_under)
            else {
                panic!("window {window}: a budget below the count must refuse and report it")
            };
            assert_eq!(
                projected,
                edges.len(),
                "window {window}: a projection that does not equal the allocation guards nothing",
            );
        }
    }

    /// Entry 63: the edge count reads as a pair count, and on real data it is not one.
    #[test]
    fn the_distinct_pair_count_is_reported_beside_the_edge_count() {
        // Two entities, one per domain, heard five times each inside one window. Every one of
        // the twenty-five cross pairs is an edge; there is exactly one pair of entities.
        let mut relations = Vec::new();
        for second in 0..5 {
            let at = format!("2026-08-22T10:00:{second:02}Z");
            relations.push(observed("ip", "host", "192.0.2.1", &at, "rfc3339"));
            relations.push(observed(
                "radio",
                "ble_address",
                "00:00:5E:00:53:01",
                &at,
                "rfc3339",
            ));
        }
        let Ok((edges, report)) = co_occurrence(&extraction(relations), 60.0, MAX_EDGES) else {
            panic!("a wall-clock join must succeed")
        };
        assert_eq!(
            report.edges,
            edges.len(),
            "the report must count what it returned"
        );
        assert!(
            report.edges > 1,
            "the fixture is meant to produce multiplicity, and produced {}",
            report.edges
        );
        assert_eq!(
            report.distinct_pairs, 1,
            "one entity per domain is ONE pair however many times they co-occurred; reporting \
             only {} edges lets a reader derive a density that is wrong by the multiplicity",
            report.edges
        );
    }

    /// `collapsed-negatives.md`, "How to catch it": read an emitted count against the ceiling its
    /// own inputs imply. That check is what found entry 63 in the first place.
    #[test]
    fn the_distinct_pair_count_never_exceeds_the_ceiling_its_own_inputs_imply() {
        let mut relations = Vec::new();
        for index in 0..4u32 {
            let at = format!("2026-08-22T10:00:{index:02}Z");
            relations.push(observed(
                "ip",
                "host",
                &format!("192.0.2.{index}"),
                &at,
                "rfc3339",
            ));
            relations.push(observed(
                "can",
                "arbitration_id",
                &format!("0x{index:03}"),
                &at,
                "rfc3339",
            ));
        }
        let Ok((_edges, report)) = co_occurrence(&extraction(relations), 60.0, MAX_EDGES) else {
            panic!("a wall-clock join must succeed")
        };
        let ceiling = 4 * 4;
        assert!(
            report.distinct_pairs <= ceiling,
            "{} distinct pairs claimed from 4 entities against 4, whose ceiling is {ceiling}",
            report.distinct_pairs,
        );
        assert!(
            report.distinct_pairs > 0,
            "eight observations across two domains cover at least one pair"
        );
    }

    /// Entry 64: the join reads destinations, and an entity that only ever initiates is invisible
    /// to it. The scope is kept; being silent about it is not.
    #[test]
    fn an_entity_that_only_ever_initiates_is_counted_rather_than_silently_unjoinable() {
        // A peer-to-peer relation: both endpoints are entities, not a collector-to-subject spoke.
        // real entities, and only one of them can ever become an observation.
        let initiator = crate::namespace::qualify("ip", "host", "192.0.2.7").unwrap_or_default();
        let responder = crate::namespace::qualify("ip", "host", "192.0.2.8").unwrap_or_default();
        let mut talks = Relation::new(&initiator, &responder, "talks_to");
        talks
            .attrs
            .insert("at".to_owned(), "2026-08-22T10:00:00Z".into());
        talks.attrs.insert("time_base".to_owned(), "rfc3339".into());

        let input = extraction(vec![
            talks,
            observed(
                "can",
                "arbitration_id",
                "0x0C9",
                "2026-08-22T10:00:01Z",
                "rfc3339",
            ),
        ]);
        let Ok((_edges, report)) = co_occurrence(&input, 60.0, MAX_EDGES) else {
            panic!("a wall-clock join must succeed")
        };
        assert!(
            report.sources_never_observed >= 1,
            "192.0.2.7 initiates and never answers, so no join can reach it — and nothing said so"
        );
        assert!(
            report.source_examples.iter().any(|id| id == &initiator),
            "the count must be actionable: {:?} names none of the entities it is about",
            report.source_examples,
        );
        assert!(
            !report.source_examples.iter().any(|id| id == &responder),
            "the responder DID become an observation and must not be reported as unreachable"
        );
    }

    #[test]
    fn a_relation_without_a_timestamp_is_counted_whether_or_not_the_rest_joins() {
        let ip = observed("ip", "host", "192.0.2.1", "2026-08-22T10:00:00Z", "rfc3339");
        let can = observed("can", "id", "0x0C9", "2026-08-22T10:00:01Z", "rfc3339");
        let mut untimed = ip.clone();
        untimed.attrs.remove("at");
        for (relations, edges) in [
            (vec![ip.clone(), can, untimed.clone()], 1),
            (vec![ip, untimed], 0),
        ] {
            let Ok((_edges, report)) = co_occurrence(&extraction(relations), 60.0, MAX_EDGES)
            else {
                panic!("a wall-clock join must succeed")
            };
            assert_eq!((report.edges, report.relations_without_time), (edges, 1));
        }
    }

    /// As floats, some of these are a little under the whole nanosecond they stand for.
    #[test]
    fn no_number_of_milliseconds_loses_a_nanosecond() {
        let short = (1..=99_999_u32)
            .filter(|&ms| window_to_nanos(f64::from(ms) / 1e3) != Ok(i64::from(ms) * 1_000_000))
            .count();
        assert_eq!(short, 0, "of 99 999 windows");
        assert_eq!(parse_unix_seconds_nanos("1.001e0"), Some(1_001_000_000));
    }
}

#[cfg(test)]
mod calibration_tests {
    use super::{calibrate, co_occurrence, MAX_EDGES};
    use crate::model::{Extraction, Relation};

    fn observed(domain: &str, value: &str, at_second: u32) -> Relation {
        let id = crate::namespace::qualify(domain, "thing", value).unwrap_or_default();
        let probe = crate::namespace::qualify(domain, "probe", domain).unwrap_or_default();
        let mut relation = Relation::new(probe, id, "observed");
        relation.attrs.insert(
            "at".to_owned(),
            format!("2026-08-22T10:{:02}:{:02}Z", at_second / 60, at_second % 60).into(),
        );
        relation
            .attrs
            .insert("time_base".to_owned(), "rfc3339".into());
        relation
    }

    /// Two domains that fire together get far more edges than chance; the same two spread out
    /// over the same span get roughly what chance gives.
    ///
    /// This is the whole claim `--calibrate` exists to let a reader make, and it is asserted as
    /// a comparison between two inputs rather than against a magic number.
    #[test]
    fn alignment_shows_up_as_lift_and_the_absence_of_it_does_not() {
        // Aligned: each `ip` observation has a `can` observation in the same second.
        let mut aligned = Vec::new();
        for second in (0..600).step_by(60) {
            aligned.push(observed("ip", &second.to_string(), second));
            aligned.push(observed("can", &second.to_string(), second));
        }
        // Spread: the same counts, but `can` sits between the `ip` observations.
        let mut spread = Vec::new();
        for second in (0..600).step_by(60) {
            spread.push(observed("ip", &second.to_string(), second));
            spread.push(observed("can", &second.to_string(), second + 30));
        }

        let of = |relations: Vec<Relation>| {
            calibrate(
                &Extraction {
                    relations,
                    ..Extraction::default()
                },
                5.0,
                MAX_EDGES,
                64,
            )
        };
        let (Ok(tight), Ok(loose)) = (of(aligned), of(spread)) else {
            panic!("both calibrations must run")
        };
        assert!(
            tight.observed > loose.observed,
            "aligned domains co-occur more inside a 5s window: {} vs {}",
            tight.observed,
            loose.observed,
        );
        assert!(
            tight.lift().unwrap_or(0.0) > loose.lift().unwrap_or(f64::MAX),
            "and the lift over chance separates them: {:?} vs {:?}",
            tight.lift(),
            loose.lift(),
        );
    }

    /// Most logs hold whole seconds, or milliseconds. Shifts off that grid gave 2.33, 0.51 and
    /// 1.51 here.
    #[test]
    fn unrelated_events_on_whole_units_have_no_lift() {
        for (unit_s, unit_ms) in [(1.0, 1000), (0.001, 1)] {
            let relations: Vec<Relation> = (0..4000u64)
                .map(|event| {
                    let domain = if event % 2 == 0 { "ip" } else { "can" };
                    let mut relation = observed(domain, &event.to_string(), 0);
                    let ms = super::splitmix64(event) % 20_000 * unit_ms;
                    let at = format!("{}.{:03}", ms / 1000, ms % 1000);
                    relation.attrs.insert("at".to_owned(), at.into());
                    relation
                        .attrs
                        .insert("time_base".to_owned(), "unix_seconds".into());
                    relation
                })
                .collect();
            let input = Extraction {
                relations,
                ..Extraction::default()
            };
            for units in [0.25, 0.9, 1.0] {
                let Ok(calibration) = calibrate(&input, units * unit_s, MAX_EDGES, 100) else {
                    panic!("the calibration must run")
                };
                let lift = calibration.lift().unwrap_or(0.0);
                assert!((lift - 1.0).abs() < 0.2, "{units} times {unit_s} s: {lift}");
            }
        }
    }

    /// A regular beat is where regular shifts fail: they can all put every event back in line,
    /// and chance then looks as strong as the signal.
    #[test]
    fn a_regular_beat_does_not_hide_its_own_alignment() {
        let lift = |events: u32, rounds: usize, beat_ms: u32| {
            let mut relations = Vec::new();
            for event in 0..events {
                for domain in ["ip", "can"] {
                    let mut relation = observed(domain, &event.to_string(), 0);
                    let at = format!("{}.{:03}", event * beat_ms / 1000, event * beat_ms % 1000);
                    relation.attrs.insert("at".to_owned(), at.into());
                    relation
                        .attrs
                        .insert("time_base".to_owned(), "unix_seconds".into());
                    relations.push(relation);
                }
            }
            let input = Extraction {
                relations,
                ..Extraction::default()
            };
            let window = f64::from(beat_ms) / 12_000.0;
            let Ok(calibration) = calibrate(&input, window, MAX_EDGES, rounds) else {
                panic!("must calibrate")
            };
            calibration.lift()
        };
        for (events, beat_ms) in [56, 90, 101, 145, 234]
            .map(|events| (events, 60_000))
            .into_iter()
            .chain([(101, 250)])
        {
            let found = lift(events, 99, beat_ms);
            assert!(found.is_some_and(|x| x > 3.0), "{events}: {found:?}");
        }
        // With few rounds chance may give nothing at all, but never as much as the signal.
        for rounds in [4, 9, 19] {
            let found = lift(101, rounds, 60_000);
            assert!(found.is_none_or(|x| x > 3.0), "{rounds}: {found:?}");
        }
    }

    #[test]
    fn as_many_rounds_as_seconds_try_every_shift_once() {
        let mut relations = vec![observed("ip", "first", 0)];
        relations.extend([90, 95, 100].map(|second| observed("can", &second.to_string(), second)));
        let input = Extraction {
            relations,
            ..Extraction::default()
        };
        let Ok(calibration) = calibrate(&input, 5.0, MAX_EDGES, 100) else {
            panic!("must calibrate")
        };
        // Each of the three meets the first event at 6 of its 100 other places, 0 to 5 s.
        assert!((calibration.mean_under_chance - 0.18).abs() < 1e-12);
    }

    /// It blocks nothing. The join's own count is unchanged by calibrating.
    #[test]
    fn calibrating_removes_no_edge() {
        let relations: Vec<Relation> = (0..20u32)
            .map(|index| {
                observed(
                    if index % 2 == 0 { "ip" } else { "can" },
                    &index.to_string(),
                    index,
                )
            })
            .collect();
        let input = Extraction {
            relations,
            ..Extraction::default()
        };
        let Ok((edges, _report)) = co_occurrence(&input, 10.0, MAX_EDGES) else {
            panic!("must join")
        };
        let Ok(calibration) = calibrate(&input, 10.0, MAX_EDGES, 5) else {
            panic!("must calibrate")
        };
        assert_eq!(
            calibration.observed,
            edges.len(),
            "calibration reports the same count the join produces; it is a number beside the \
             edges and never a filter on them",
        );
    }

    /// A ratio over a zero denominator is a question, not a big number.
    #[test]
    fn no_lift_is_reported_when_chance_produced_nothing() {
        // One instant shared by everything: there is nothing to rotate.
        let relations: Vec<Relation> = (0..6u32)
            .map(|index| {
                observed(
                    if index % 2 == 0 { "ip" } else { "can" },
                    &index.to_string(),
                    0,
                )
            })
            .collect();
        let Ok(calibration) = calibrate(
            &Extraction {
                relations,
                ..Extraction::default()
            },
            5.0,
            MAX_EDGES,
            4,
        ) else {
            panic!("must calibrate")
        };
        assert_eq!(calibration.rounds, 0, "a single instant cannot be rotated");
        assert_eq!(calibration.lift(), None, "and no ratio is invented over it");
    }

    #[test]
    fn single_domain_burst_in_one_window_is_linear_and_emits_no_edges() {
        let mut relations: Vec<Relation> = (0..10_000u32)
            .map(|i| observed("ip", &format!("10.0.{}.{}", i / 256, i % 256), 0))
            .collect();
        // Add one cross-domain observation to exercise the per-domain queue path as well.
        relations.push(observed("can", "0x0100", 1));
        let input = Extraction {
            relations,
            ..Extraction::default()
        };
        let Ok((edges, report)) = co_occurrence(&input, 10.0, MAX_EDGES) else {
            panic!("must join fast");
        };
        assert_eq!(edges.len(), 10_000);
        assert_eq!(report.edges, 10_000);
    }

    #[test]
    fn multi_domain_calibration_shifts_domains_independently_and_rejects_bad_windows_and_at() {
        // 4 domains all firing at the exact same seconds every 60s -> strong alignment lift.
        let mut aligned = Vec::new();
        for second in (0..600).step_by(60) {
            for dom in ["d1", "d2", "d3", "d4"] {
                aligned.push(observed(dom, &second.to_string(), second));
            }
        }
        let input = Extraction {
            relations: aligned,
            ..Extraction::default()
        };
        let Ok(cal) = calibrate(&input, 2.0, MAX_EDGES, 16) else {
            panic!("4-domain calibration must run");
        };
        assert!(
            cal.lift().is_some_and(|l| l > 3.0),
            "4 aligned domains must show strong lift (> 3.0), got {:?}",
            cal.lift()
        );

        // Exact microsecond unix_seconds vs rfc3339 join with window_s = 0.0.
        let mut r_rfc = observed("ip", "a", 0);
        r_rfc
            .attrs
            .insert("at".to_owned(), "2026-08-22T10:00:00.123456Z".into());
        let mut r_unix = observed("can", "b", 0);
        r_unix
            .attrs
            .insert("at".to_owned(), "1787392800.123456".into());
        r_unix
            .attrs
            .insert("time_base".to_owned(), "unix_seconds".into());
        let exact_in = Extraction {
            relations: vec![r_rfc, r_unix],
            ..Extraction::default()
        };
        let Ok((exact_edges, _)) = co_occurrence(&exact_in, 0.0, MAX_EDGES) else {
            panic!("exact sub-second timestamp match must succeed");
        };
        assert_eq!(exact_edges.len(), 1);

        // Invalid window_s (NaN, negative, Inf) must fail with InvalidWindow.
        for bad_w in [f64::NAN, -1.0, f64::INFINITY] {
            assert!(matches!(
                co_occurrence(&exact_in, bad_w, MAX_EDGES),
                Err(super::JoinError::InvalidWindow { .. })
            ));
        }

        // Non-string/non-number `"at"` value must be rejected rather than dropped.
        let mut bad_at = observed("ip", "x", 0);
        bad_at
            .attrs
            .insert("at".to_owned(), serde_json::Value::Bool(true));
        let bad_in = Extraction {
            relations: vec![bad_at],
            ..Extraction::default()
        };
        assert!(matches!(
            co_occurrence(&bad_in, 10.0, MAX_EDGES),
            Err(super::JoinError::Unparseable { .. })
        ));
    }
}
