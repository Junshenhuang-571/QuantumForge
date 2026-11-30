# MPS reservoir design

This report records the primary-source comparison made before adding
`MpsReservoir` to the reservoir layer.

## What established implementations do

Microsoft's QDK MPS simulator maps program qubits onto an MPS engine's site
chain, converts each call into matrices and draws values on sites. Its PR
states the key motivation: an MPS holds many more qubits than a state vector
when a program entangles them little [1].

Quantunity combines an exact state-vector simulator with an MPS backend,
explicitly so MPS-based computation can be analysed on its own terms [2].
QCSim similarly offers both state-vector and MPS simulators in one package [3].
The QwaveMPS paper describes MPS as a compression of the many-body state that
keeps only the relevant part of the light field [4].

## Design for QuantumForge

- `MpsReservoir` reuses the dense reservoir's splitmix64 angle stream, Hadamard
  input injection, fixed `Rz` rotations and nearest-neighbour CZ layers. This
  makes the two paths directly comparable.
- It stores the state as `tensor_network::MPS`, initialised with
  `MPS::zero_state`, and applies gates with `apply_single_qubit_gate` and
  `apply_two_qubit_gate`.
- Features come from MPS transfer contractions: `expectation_single_site(Z)`
  and `expectation_two_site_product(Z_i, Z_j)` divided by the MPS norm.
  The full state vector is not materialised.
- The first slice allows up to 24 qubits with a caller-chosen bond dimension.
  This is a scope cap, not a complexity guarantee: entanglement growth can
  still force large bonds [1].

## Verification

`tests/qrc_mps.rs` checks that the MPS and dense paths produce the same
features on a four-qubit register, that a 24-qubit reservoir runs without a
dense expansion, that ridge readout works on MPS features, and that bad
configurations are rejected. This proves agreement and plumbing, not an
advantage over the dense path.

## Sources

[1] https://github.com/microsoft/qdk/pull/4320 — QDK MPS simulator PR
[2] https://github.com/MarcelNiedermeier/Quantunity — Quantunity MPS backend
[3] https://github.com/aromanro/QCSim — QCSim MPS simulator
[4] https://quantum-journal.org/papers/q-2026-11-03-2258/ — QwaveMPS paper
