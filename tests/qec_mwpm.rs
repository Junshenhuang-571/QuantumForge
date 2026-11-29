//! Assurance tests for the exact-MWPM module.
//!
//! The public `blossom_match` API had no direct test at all: on a two-node
//! graph with a single finite edge it returned an empty matching. These tests
//! pin its behaviour against brute-force expectations for tiny graphs and
//! exercise the greedy decoder branch above 12 defects.

use quantumforge::qec::{PauliString, blossom_match, mwpm_decode};

fn complete_weights(n: usize, costs: &[(usize, usize, i64)]) -> Vec<Vec<i64>> {
    let inf = 1_000_000i64;
    let mut matrix = vec![vec![inf; n]; n];
    for &(a, b, cost) in costs {
        matrix[a][b] = cost;
        matrix[b][a] = cost;
    }
    matrix
}

#[test]
fn blossom_match_handles_two_nodes() {
    let weights = complete_weights(2, &[(0, 1, 1)]);
    assert_eq!(blossom_match(2, &weights), vec![(0, 1)]);
}

#[test]
fn blossom_match_chooses_the_cheapest_pairs() {
    let weights = complete_weights(4, &[(0, 1, 1), (2, 3, 1), (0, 3, 10), (1, 2, 10)]);
    let mut matching = blossom_match(4, &weights);
    matching.sort_unstable();
    assert_eq!(matching, vec![(0, 1), (2, 3)]);
}

#[test]
fn blossom_match_avoids_expensive_edges_when_a_cheap_matching_exists() {
    let weights = complete_weights(4, &[(0, 1, 1), (2, 3, 1), (0, 2, 100), (1, 3, 100)]);
    let matching = blossom_match(4, &weights);
    let total: i64 = matching.iter().map(|&(u, v)| weights[u][v]).sum();
    assert_eq!(total, 2, "got {matching:?}");
}

#[test]
fn blossom_match_odd_order_does_not_repeat_vertices() {
    let weights = complete_weights(3, &[(0, 1, 1), (1, 2, 2), (0, 2, 3)]);
    let matching = blossom_match(3, &weights);
    let mut vertices: Vec<usize> = matching.iter().flat_map(|&(u, v)| [u, v]).collect();
    vertices.sort_unstable();
    assert!(
        vertices.windows(2).all(|pair| pair[0] != pair[1]),
        "repeated vertex in {matching:?}"
    );
}

#[test]
fn blossom_match_empty_graph() {
    assert!(blossom_match(0, &[]).is_empty());
}

#[test]
fn mwpm_decode_greedy_branch_above_twelve_defects() {
    let mut stabilizers = Vec::new();
    for qubit in 0..13 {
        let mut stabilizer = PauliString::new(13);
        stabilizer.set(qubit, 3);
        stabilizers.push(stabilizer);
    }
    let syndrome = (1u32 << 13) - 1;
    let correction = mwpm_decode(&stabilizers, syndrome);
    assert!(!correction.is_empty(), "greedy branch returned nothing");

    // Re-derive the syndrome of the returned correction.
    let mut reproduced = 0u32;
    for (index, stabilizer) in stabilizers.iter().enumerate() {
        if correction.iter().any(|&(qubit, pauli)| {
            let p = stabilizer.paulis[qubit];
            p != 0 && p != pauli
        }) {
            reproduced |= 1 << index;
        }
    }
    assert_eq!(reproduced, syndrome, "correction {correction:?}");
}

#[test]
fn mwpm_decode_rejects_empty_and_unexplainable_syndromes() {
    assert!(mwpm_decode(&[], 1).is_empty());

    let mut stabilizers = Vec::new();
    for qubit in 0..3 {
        let mut stabilizer = PauliString::new(3);
        stabilizer.set(qubit, 3);
        stabilizers.push(stabilizer);
    }
    assert!(mwpm_decode(&stabilizers, 1 << 10).is_empty());
}
