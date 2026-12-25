// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Attribute mixing: how ties fall within and across the categories of one
//! node attribute.
//!
//! Unlike [`crate::homophily::compute_homophily`], every label is a real
//! category here (label `0` is not "unlabelled"), because the caller labels
//! nodes by an attribute it chose: sex, age band, milieu.

use std::collections::HashMap;

use crate::{label_of, MissingLabel};

/// Mixing of a set of ties on one categorical attribute.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mixing {
    /// Share of ties whose two ends are in the same category.
    pub within: f64,
    /// The share `within` would have if ties ignored the attribute: the sum of
    /// the squared shares of tie ends held by each category.
    pub random: f64,
    /// Newman's assortativity coefficient: `(within - random) / (1 - random)`.
    /// `1` when every tie stays inside its category, `0` for random mixing,
    /// negative when ties avoid their own category. `None` when every tie end
    /// is in a single category (the coefficient is undefined).
    pub r: Option<f64>,
}

/// Measures the mixing of `edges` on the attribute given by `labels`
/// (one category index per node).
///
/// Returns `Ok(None)` when there is no edge to measure.
///
/// # Errors
/// [`MissingLabel`] when an edge endpoint has no entry in `labels`.
///
/// # Examples
/// ```
/// use plekton_metrics::mixing::attribute_mixing;
///
/// // Two categories, every tie across them: fully heterophilous.
/// let m = attribute_mixing(&[(0, 2), (1, 3)], &[0, 0, 1, 1])?.expect("two ties to measure");
/// assert_eq!(m.within, 0.0);
/// assert_eq!(m.r, Some(-1.0));
///
/// // An endpoint without a label is an error, not a panic.
/// assert!(attribute_mixing(&[(0, 5)], &[0, 1]).is_err());
/// # Ok::<(), plekton_metrics::MissingLabel>(())
/// ```
pub fn attribute_mixing(
    edges: &[(usize, usize)],
    labels: &[usize],
) -> Result<Option<Mixing>, MissingLabel> {
    if edges.is_empty() {
        return Ok(None);
    }
    let mut ends: HashMap<usize, usize> = HashMap::new();
    let mut same = 0usize;
    for &(a, b) in edges {
        let (la, lb) = (label_of(labels, a)?, label_of(labels, b)?);
        *ends.entry(la).or_insert(0) += 1;
        *ends.entry(lb).or_insert(0) += 1;
        if la == lb {
            same += 1;
        }
    }
    let mut ordered: Vec<(usize, usize)> = ends.into_iter().collect();
    ordered.sort_unstable_by_key(|&(cat, _)| cat);
    let total = crate::count_to_f64(2 * edges.len());
    let random: f64 = ordered
        .iter()
        .map(|&(_, e)| {
            let share = crate::count_to_f64(e) / total;
            share * share
        })
        .sum();
    let within = crate::count_to_f64(same) / crate::count_to_f64(edges.len());
    let r = (random < 1.0).then_some((within - random) / (1.0 - random));
    Ok(Some(Mixing { within, random, r }))
}

#[cfg(test)]
mod tests {
    use super::*;

    type Outcome = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn no_edges_nothing_to_measure() {
        assert_eq!(attribute_mixing(&[], &[0, 1]), Ok(None));
    }

    #[test]
    fn an_endpoint_without_a_label_is_an_error_not_a_panic() {
        // B20: labels[5] on a slice of 3 panicked.
        assert_eq!(
            attribute_mixing(&[(0, 1), (1, 5)], &[0, 1, 0]),
            Err(MissingLabel {
                node: 5,
                n_labels: 3
            })
        );
    }

    #[test]
    fn all_within_is_fully_assortative() -> Outcome {
        let m = attribute_mixing(&[(0, 1), (2, 3)], &[0, 0, 1, 1])?.ok_or("no edges")?;
        assert!((m.within - 1.0).abs() < 1e-12);
        assert!((m.random - 0.5).abs() < 1e-12);
        assert!((m.r.ok_or("undefined")? - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn single_category_has_no_coefficient() -> Outcome {
        let m = attribute_mixing(&[(0, 1)], &[0, 0])?.ok_or("no edges")?;
        assert_eq!(m.r, None);
        Ok(())
    }

    #[test]
    fn sparse_huge_labels_do_not_oom_or_overflow() -> Outcome {
        let m = attribute_mixing(&[(0, 1)], &[0, usize::MAX])?.ok_or("no edges")?;
        assert!((m.within - 0.0).abs() < 1e-12);
        assert!((m.random - 0.5).abs() < 1e-12);
        assert!((m.r.ok_or("undefined")? + 1.0).abs() < 1e-12);
        Ok(())
    }
}
