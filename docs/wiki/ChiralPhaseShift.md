# Chiral Phase Shift (CPS)

For a shared guide to CPS, coherent controls, state-preparation isometries,
multi-qubit gates, and compiler lowering, see
[Multi-qubit gates and compiler lowering](../gates-and-decompositions.md).

`CPS(theta, c, t)` applies `Rz(-theta)` to the target, enabled when the
**control is `|0>`**. It was added in the `add CFS gate` commit; the commit
message abbreviates it as CFS, while the code, DSL and this page all call it
ChiralPhase / CPS.

## The unitary

Qubit 0 is the least significant bit, so with `k = c + 2t` the gate is

```
CPS(theta) = diag(e^{+i*theta}, 1, e^{-i*theta}, 1)
```

built by `chiral_phase_matrix(theta)`. Control `|1>` is the identity on the
target; control `|0>` rotates it. This anti-control is the whole point of the
gate and is easy to get backwards — see the pitfalls below.

## Why it is chiral

Swapping the operands conjugates the gate to `exp(i*theta * Z_c (I + Z_t))`,
a different unitary for any `theta != 0`. The standard controlled gates are
exchange-symmetric (`CZ` maps to itself), so CPS breaks a symmetry they have.
`examples/chiral_phase.rs` measures the gap numerically: at `theta = 0.7`,
applying the decomposition with the operands exchanged leaves an entrywise
difference of 0.644 from `CPS(0.7; 0, 1)`.

## Native decomposition

`chiral_phase_decomposition(theta, c, t)` emits, in application order:

```
CNOT(c -> t);  Rz(-theta) on t;  CNOT(c -> t);  Rz(-theta) on t
```

The gate factors as `exp(i*theta*Z_t/2) * exp(i*theta*Z_c*Z_t/2)`; the two
factors commute, and the CNOT sandwich produces the second one. The angle is
`-theta` because this crate's `Rz(alpha)` is `exp(-i*alpha*Z/2)`. Four native
gates is the minimum for an entangling diagonal two-qubit unitary, since the
`Z_c*Z_t` coefficient cannot be absorbed into local rotations. The numerical
comparison against `chiral_phase_matrix` (residual below 1e-15) is what pins
the sign: an earlier mid-edit note claimed the opposite sign and inverted the
gate.

## API surface

```rust
use quantumforge::{chiral_phase_decomposition, chiral_phase_matrix, Circuit, StateVector};

// Rust builder:
let mut circuit = Circuit::new();
circuit.chiral_phase(std::f64::consts::PI, 0, 1);

// DSL, both spellings parse to one ChiralPhase operation:
//   Circuit[CPS[0.5,0,1]]
//   Circuit[ChiralPhase[0.5,0,1]]
```

- `CircuitOp::ChiralPhase { theta, control, target }` is a first-class
  operation: JSON round-trips keep the gate itself rather than its expansion,
  and QASM/Quil export lowers it through the native decomposition.
- The parser rejects `control == target`.
- `fuse_rotations` in `src/optimizer.rs` treats it as a rotation and fuses it
  with adjacent compatible rotations on the same target.

## Utilization: a one-gate phase oracle for `f(x) = NOT x`

At `theta = pi` the matrix is `diag(-1, 1, -1, 1)`: the `c = 0` branch picks
up `-1` regardless of the target, so `CPS(pi)` is `-Z` on the control and the
identity on the target. For Deutsch's algorithm, put the argument register in
superposition on the **control**, apply `CPS(pi)`, and the argument picks up
phases `(-1, +1)` — exactly `f(0) = 1`, `f(1) = 0`. One gate, no answer
qubit trickery, and no X conjugation; the same predicate built from `CZ`
needs the answer qubit parked in `|1>` plus two extra X gates.

A common mistake when reaching for this oracle: using `theta = pi/2` instead
of `pi`. At `pi/2` the matrix is `diag(i, 1, -i, 1)`, which does not stamp a
±1 phase pair, and the Deutsch test stops being decisive. `pi` is the oracle
angle; `pi/2` is the maximally-entangling angle (see below).

## Where it is verified

- `tests/chiral_phase.rs` — matrix vs decomposition, chirality, conditional
  semantics, parser forms for both spellings, JSON round-trip.
- `examples/chiral_phase.rs` — runnable: `cargo run --example chiral_phase`.
  Four sections: decomposition identity, exchange asymmetry against CZ, the
  control branches (definite control keeps the target pure; superposed
  control entangles with purity `1/2 + cos^2(theta)/2`, i.e. 0.5 at `pi/2`
  and 1.0 at `pi`), and the Deutsch oracle above.
- REPL: `help` lists `CPS[0.5,0,1]` and points here.
