# State-preparation isometry

`Isometry` is the "black box" node: one operation that loads a classical
vector into a quantum register, `|0...0> -> |psi>`, which the compiler lowers
later into native gates. It exists because writing that circuit by hand is the
hardest part of QML and of chemistry embeddings, and because a single node can
be optimized and costed as one thing.

Implemented in `src/isometry.rs`; reachable from Rust, the circuit DSL and the
REPL. See `examples/state_preparation.rs` for a runnable version of everything
below.

## What the node is

An isometry `V: C^{2^n} -> C^{2^m}` with `m >= n`, stored row-major with
`2^m` rows and `2^n` columns and validated so that `V^dagger V = I`. Qubit
ordering follows the rest of the crate: local bit `t` is qubit `qubits[t]`, and
qubit 0 is the least significant bit.

- `n = 0` is state preparation: the column is `psi` itself, and the node has a
  decomposition.
- `n >= 1` is a genuine multi-input isometry. It simulates exactly on every
  path, but its general lowering needs a cosine-sine decomposition (and hence
  a complex SVD) that this crate does not have, so `isometry_decomposition`
  returns an error rather than emitting a circuit that would not implement `V`.
  The IR pipeline rejects it with `IrValidationError::IsometryNotLowerable`.

Construction validates, it does not repair: `Isometry::new` checks the shape
and the orthonormality of the columns, and `Isometry::from_state` checks
normalization. A hand-edited JSON file cannot smuggle in a non-isometry,
because deserialization rebuilds through the same check.

## The lowering

The synthesis merges `psi` down to `|0...0>` one local bit at a time, from the
high bit down, and then reads the gate list backwards with negated angles.
For the pair of amplitudes `(x, y)` sharing the low bits and differing in local
bit `b`:

```
Rz(phi)   with phi   = arg(x) - arg(y)      makes the pair co-rotating
Ry(theta) with theta = -2 atan2(|y|, |x|)   zeroes y, x takes sqrt(|x|^2 + |y|^2)
```

Each level is a uniformly controlled rotation, built by the standard
multiplexor recursion `C(k) = 2 C(k-1) + 2`, so a `k`-control multiplexor costs
`2^(k+1) - 2` CNOTs. Summed over the levels, the whole preparation costs

```
2^(m+2) - 4m - 4   CNOTs
```

measured on this build: 4 at `m = 2`, 16 at `m = 3`, 44 at `m = 4`, 104 at
`m = 5`, 228 at `m = 6`. That growth is the point of the node — the circuit
text stays one operation while the compiler carries the depth.

The angles were derived against this crate's half-angle `Ry`/`Rz` conventions
(`Rz(a) = exp(-i a Z / 2)`), including the degenerate `|x| = 0` case where
`arg(0) = 0` still lands correctly. The sign is exactly the class of error the
chiral phase hit, so the decomposition is checked against the exact matrix
action entrywise, not sampled.

## Global phase

The synthesis pins every *relative* phase but leaves one global phase free, so
the lowered circuit equals `|psi>` up to a scalar of unit modulus. That is
normal for this family of decompositions and matches how
`chiral_phase_matrix` documents its own unpinned global phase.

It does mean a test that compares amplitudes directly will fail on a correct
decomposition. Align the phase first (divide out the factor at the
largest-magnitude amplitude), then compare entrywise — a fidelity-only check
would pass on a state with wrong relative phases, which is the failure mode
worth catching.

## Usage

Rust:

```rust
use quantumforge::isometry::Isometry;
use quantumforge::{Circuit, Complex64, StateVector};

let psi = vec![
    Complex64::new(0.5, 0.0),
    Complex64::new(0.5, 0.0),
    Complex64::new(0.5, 0.0),
    Complex64::new(0.5, 0.0),
];
let mut circuit = Circuit::new();
circuit.prepare_state(&psi, &[0, 1]);          // normalizes nothing: pass a state
let state = circuit.run(StateVector::zero(2).unwrap()).unwrap();
```

Circuit DSL and REPL, where amplitudes are full scalar expressions so
`1/Sqrt[2]` stays exact instead of becoming `0.7071`:

```
add Prepare[2,0,1,1/Sqrt[2],0,0,I/Sqrt[2]]
```

`Prepare[n, q0..q_{n-1}, amp0..amp_{2^n-1}]`. The qubit count comes first
because otherwise the amplitude list is ambiguous: `Prepare[0.5,0.5]` could be
two amplitudes on one wire or a truncated list. `StatePrep` and `Isometry` are
accepted spellings. Rejected at parse time: zero or more than 12 qubits,
repeated qubits, an amplitude count that does not match `2^n`, and
unnormalized amplitudes.

## Where it is wired

The node is a first-class `CircuitOp`, so it survives the paths that silently
drop unknown operations:

- **Simulation**: `run`, `run_density` and `run_shots` all apply `V` directly.
- **Serialization**: JSON stores the matrix (`"type": "isometry"`) rather than
  the expansion, so a round trip restores the gate the caller built.
- **Exports**: QASM, Qiskit JSON and Quil emit the decomposition, since no
  backend has an isometry primitive. QASM emits a loud comment for the
  multi-input case instead of dropping it.
- **Compiler**: `QuantumIr::from_circuit` lowers it to `Gate`/`Cnot` operations.
- **Costing**: `CircuitCostProfile::isometry_gates` counts them; depth treats
  the node as one layer across its whole register; the thermal noise model
  times it per qubit span.
- **REPL**: `draw` boxes it across every wire it spans, `circuit` prints
  `ISO[mq,...]`, and `layers`/`census` see it.

## Limits

- Multi-input isometries do not lower (see above).
- The ancilla must be empty. An isometry has nowhere to send population that
  already sits on an output-only branch, so that is an error rather than a
  silent projection.
- The matrix is dense, so `m` is bounded by memory the way every dense path in
  this crate is; the parser caps `Prepare` at 12 qubits.
