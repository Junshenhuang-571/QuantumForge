# State-preparation isometry

For a single reference covering this gate alongside coherent controls,
Toffoli/CCZ/Fredkin, SWAP, RZZ, and the latest optimizer changes, see the
[multi-qubit gate and decomposition guide](../gates-and-decompositions.md).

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
- `n >= 1` is a genuine multi-input isometry: `V` reads an input register and
  writes a wider output. It lowers too, through the completion route described
  under "General `n -> m`" below.

Construction validates, it does not repair: `Isometry::new` checks the shape
and the orthonormality of the columns, and `Isometry::from_state` checks
normalization. A hand-edited JSON file cannot smuggle in a non-isometry,
because deserialization rebuilds through the same check.

## The lowering: state preparation (`n = 0`)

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

## Quantum controls and classical feed-forward

`Circuit::controlled(gate, control, target)` adds the coherent controlled
unitary

```
|0><0| ⊗ I + |1><1| ⊗ gate
```

as one two-qubit `Isometry` node. For example, `controlled(Gate::H, 0, 1)` is a
controlled-H gate, and `controlled(Gate::X, c, t)` is equivalent to `cnot(c,
t)`. The compiler can lower it through the same exact isometry synthesis, and
the simulator applies its 4×4 matrix directly. This works for the full `Gate`
set, including parameterized rotations.

For Toffoli and larger gates, use
`Circuit::controlled_on(&controls, gate, target)`. All listed control wires
must be `|1>` for the target operation to run. For example,
`controlled_on(&[0, 2], Gate::X, 1)` is a three-qubit Toffoli operation, while
`controlled_on(&[0, 2, 3], Gate::X, 1)` controls it with three wires. The
multi-control operation is kept as one isometry node and the typed compiler
lowers it to the supported native gate set. Its matrix representation grows
exponentially with the number of controls, so use it for explicit small
multi-qubit gates; it is not a scalable representation for dozens of controls.

This is different from measurement feed-forward. `if_classical_bit(bit, 1,
gate, target)` applies a gate based on a recorded classical measurement result;
it does not create a coherent control qubit. The distinction matters for
teleportation corrections and for circuits that must preserve superposition.

## The lowering: general `n -> m`

A multi-input isometry is lowered without a cosine-sine decomposition:

1. `linalg::complete_to_unitary` extends `V`'s orthonormal columns to a full
   `2^m` unitary `U`. A circuit for `U` agrees with `V` on the ancilla-`|0>`
   input subspace, which is the only region the gate is defined on, so the
   completion's behavior elsewhere is unreachable.
2. `linalg::reduce_unitary` strips `U` to a diagonal with two-level `SU(2)`
   Givens rotations. Each elimination routes between rows that differ in
   exactly one bit (via `linalg::ascending_path`), which is what lets every
   block be written as uniformly controlled rotations on one qubit.
3. Each block `B = Rz(phi) Ry(theta) Rz(lambda)` comes from
   `linalg::su2_zyz`, expanded through the same multiplexors as above; the
   residual diagonal goes through `linalg::diagonal_rz_layers`.

Why no SVD is needed: every two-level block is special unitary (determinant
one), so no slot-dependent global phase ever appears for a cosine-sine
decomposition to absorb — the single unfixed phase is global over the whole
register, and it is the same one the `n = 0` route leaves free. The
elimination's correctness is checked where it is easy to lie: `reduce_unitary`
reconstructs its input entrywise from the blocks and the diagonal in
`linalg`'s own tests, and the full circuit is compared against the exact matrix
action in `tests/isometry.rs`.

## Where it is wired

The node is a first-class `CircuitOp`, so it survives the paths that silently
drop unknown operations:

- **Simulation**: `run`, `run_density` and `run_shots` all apply `V` directly.
- **Serialization**: JSON stores the matrix (`"type": "isometry"`) rather than
  the expansion, so a round trip restores the gate the caller built.
- **Exports**: QASM, Qiskit JSON and Quil emit the decomposition, since no
  backend has an isometry primitive.
- **Compiler**: `QuantumIr::from_circuit` lowers it to `Gate`/`Cnot` operations.
- **Costing**: `CircuitCostProfile::isometry_gates` counts them; depth treats
  the node as one layer across its whole register; the thermal noise model
  times it per qubit span.
- **REPL**: `draw` boxes it across every wire it spans, `circuit` prints
  `ISO[mq,...]`, and `layers`/`census` see it.

## Limits

- The ancilla must be empty. An isometry has nowhere to send population that
  already sits on an output-only branch, so that is an error rather than a
  silent projection.
- The matrix is dense, so `m` is bounded by memory the way every dense path in
  this crate is; the parser caps `Prepare` at 12 qubits.
- The decomposition optimizes correctness, not gate count: the completion is
  the first spanning set that survives Gram-Schmidt, so a `U` closer to the
  identity may use more two-level blocks than strictly necessary.
