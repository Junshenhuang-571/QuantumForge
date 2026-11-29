//! Minimum-weight perfect matching decoding for stabilizer syndromes.

use super::PauliString;

/// Minimum-weight decoding of a stabilizer `syndrome`, where bit `i` set
/// means stabilizer `i` is violated. Returns the single-qubit Pauli errors as
/// `(qubit, pauli)` pairs with pauli 1 = X, 2 = Y, 3 = Z, whose combined
/// syndrome equals `syndrome`. Uses an exact branch-and-bound search when at
/// most 12 stabilizers are violated and a greedy cover otherwise; returns an
/// empty list when the syndrome is zero or cannot be explained.
pub fn mwpm_decode(stabilizers: &[PauliString], syndrome: u32) -> Vec<(usize, u8)> {
    let n = if stabilizers.is_empty() {
        0
    } else {
        stabilizers[0].paulis.len()
    };
    if syndrome == 0 {
        return Vec::new();
    }

    // Precompute syndrome for each single-qubit error
    let mut error_syndromes: Vec<(usize, u8, u32)> = Vec::new();
    for q in 0..n {
        for pv in [1u8, 2, 3] {
            let mut syn = 0u32;
            for (i, stab) in stabilizers.iter().enumerate() {
                let p = stab.paulis[q];
                if p == 0 {
                    continue;
                }
                let anticom =
                    matches!((p, pv), (1, 3) | (3, 1) | (1, 2) | (2, 1) | (3, 2) | (2, 3));
                if anticom {
                    syn |= 1 << i;
                }
            }
            if syn != 0 {
                error_syndromes.push((q, pv, syn));
            }
        }
    }

    // Build defect list: stabilizer indices with syndrome bit set
    let n_stab = stabilizers.len();
    let mut defects: Vec<usize> = Vec::new();
    for i in 0..n_stab {
        if (syndrome >> i) & 1 == 1 {
            defects.push(i);
        }
    }

    if defects.is_empty() {
        return Vec::new();
    }

    // If odd number of defects, add a boundary node (virtual defect)
    // that matches any defect with cost = distance to boundary
    // For simplicity, we handle this by allowing single-error corrections
    // to absorb unmatched defects.

    // Precompute weight between any two defects:
    // weight = minimum number of errors whose syndrome covers both
    // For simplicity, use Hamming distance on syndrome bits as proxy.
    // Better: use the error_syndromes lookup.

    // Build a complete graph on defects + optional boundary
    // Use recursive branch-and-bound to find minimum weight matching.
    // For small defect counts (<= 12), use exact recursive search.
    // For larger, use greedy.

    let num_defects = defects.len();
    if num_defects > 12 {
        // Greedy fallback for large instances
        return greedy_mwpm(&error_syndromes, syndrome);
    }

    // Exact recursive MWPM via branch and bound
    // We try to match defect 0 with each other defect (or leave it
    // unmatched if it can be corrected by a single error).
    // State: set of remaining defects, accumulated errors.

    // First, check if any single error explains the whole syndrome
    for &(q, pv, syn) in &error_syndromes {
        if syn == syndrome {
            return vec![(q, pv)];
        }
    }

    // Recursive matching: try pairing defects
    let mut best: Option<Vec<(usize, u8)>> = None;
    let mut best_weight = usize::MAX;

    // Generate all subsets of errors (up to 6 errors) via recursion
    fn search(
        error_syndromes: &[(usize, u8, u32)],
        target: u32,
        idx: usize,
        current_syn: u32,
        current_errors: &mut Vec<(usize, u8)>,
        best: &mut Option<Vec<(usize, u8)>>,
        best_weight: &mut usize,
    ) {
        if current_syn == target {
            if current_errors.len() < *best_weight {
                *best_weight = current_errors.len();
                *best = Some(current_errors.clone());
            }
            return;
        }
        if idx >= error_syndromes.len() {
            return;
        }
        // Pruning: if current errors already >= best, skip
        if current_errors.len() >= *best_weight {
            return;
        }
        // Remaining syndrome bits
        let remaining = target & !current_syn;
        if remaining == 0 {
            if current_errors.len() < *best_weight {
                *best_weight = current_errors.len();
                *best = Some(current_errors.clone());
            }
            return;
        }

        // Option 1: skip this error
        search(
            error_syndromes,
            target,
            idx + 1,
            current_syn,
            current_errors,
            best,
            best_weight,
        );

        // Option 2: use this error (if it covers new bits and doesn't overlap)
        let syn = error_syndromes[idx].2;
        if (syn & current_syn) == 0 && (syn & remaining) != 0 {
            current_errors.push((error_syndromes[idx].0, error_syndromes[idx].1));
            search(
                error_syndromes,
                target,
                idx + 1,
                current_syn | syn,
                current_errors,
                best,
                best_weight,
            );
            current_errors.pop();
        }
    }

    let mut current = Vec::new();
    search(
        &error_syndromes,
        syndrome,
        0,
        0,
        &mut current,
        &mut best,
        &mut best_weight,
    );

    best.unwrap_or_else(|| greedy_mwpm(&error_syndromes, syndrome))
}

pub(crate) fn greedy_mwpm(error_syndromes: &[(usize, u8, u32)], syndrome: u32) -> Vec<(usize, u8)> {
    let mut remaining = syndrome;
    let mut result = Vec::new();
    let mut used = vec![false; error_syndromes.len()];
    while remaining != 0 {
        let mut best_idx = None;
        let mut best_cover = 0u32;
        for (idx, &(_, _, syn)) in error_syndromes.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let cover = syn & remaining;
            if cover.count_ones() > best_cover.count_ones() {
                best_cover = cover;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            if best_cover == 0 {
                break;
            }
            used[idx] = true;
            result.push((error_syndromes[idx].0, error_syndromes[idx].1));
            remaining &= !error_syndromes[idx].2;
        } else {
            break;
        }
    }
    if remaining == 0 { result } else { Vec::new() }
}
/// Edmonds' Blossom algorithm for minimum weight perfect matching on a general
/// graph. Given an adjacency matrix of weights (INF for no edge), returns the
/// matching as a list of (u, v) pairs. Uses the primal-dual method with
/// blossom contraction and expansion. O(n^3).
pub fn blossom_match(n: usize, weight: &[Vec<i64>]) -> Vec<(usize, usize)> {
    // This function previously attempted a hand-written primal-dual blossom
    // and returned an empty matching even for two nodes with one finite edge.
    // The validated `integer-blossom` crate implements the same O(V^3)
    // primal-dual algorithm and is checked against a brute-force oracle, so we
    // delegate to it. See docs/research/optimizer-benchmark-design.md for the
    // GitHub comparison that led to this choice.
    if n == 0 {
        return Vec::new();
    }
    const ABSENT: i64 = i64::MAX / 4;
    let mut max_finite = 0i64;
    for row in weight.iter().take(n) {
        for &value in row.iter().take(n) {
            if (0..ABSENT).contains(&value) {
                max_finite = max_finite.max(value);
            }
        }
    }
    let penalty = max_finite.saturating_add(1).min(ABSENT - 1);

    // Odd orders are padded with a dummy vertex, matching the historical
    // behaviour of this API; a pair containing the dummy is dropped below.
    let effective = if n.is_multiple_of(2) { n } else { n + 1 };
    let mut cost = vec![penalty; effective * effective];
    for u in 0..n {
        for v in 0..n {
            let value = weight
                .get(u)
                .and_then(|row| row.get(v))
                .copied()
                .unwrap_or(ABSENT);
            let value = if (0..ABSENT).contains(&value) {
                value
            } else {
                penalty
            };
            cost[u * effective + v] = value;
        }
    }
    if effective > n {
        for u in 0..n {
            cost[u * effective + n] = 0;
            cost[n * effective + u] = 0;
        }
    }

    let mate = integer_blossom::min_weight_perfect_matching::<i64>(&cost, effective);
    let mut result = Vec::new();
    for u in 0..n {
        let v = mate[u];
        if v > u && v < n && cost[u * effective + v] < penalty {
            result.push((u, v));
        }
    }
    result.sort_unstable();
    result
}
