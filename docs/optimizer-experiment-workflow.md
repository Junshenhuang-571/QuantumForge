# Reproducible optimizer experiment

This workflow compares the two built-in rewrite modes against the same circuit
and target, checks both outputs for unitary equivalence, and writes a JSON
artifact containing the input and candidate circuits alongside the metrics.
It is a local simulation workflow; it does not submit jobs to a device.

## Run a comparison

From the repository root, replace the sample expression with your circuit. The
thermal parameters must use one consistent time unit. The values below are an
example model, not a hardware calibration.

```sh
cargo run --release --bin quantumforge -- optimize 2 all --compare --verify --thermal 30 20 1 0.02 0.2 --report experiment.json "Circuit[H[0], CNOT[0,1], H[0], H[0]]"
```

The command writes the selected circuit to standard output and saves
`experiment.json` separately. `--compare` requires `--verify`, so a failed
equivalence check prevents a comparison report from being written. The report
includes the normalized input circuit, selected output circuit, and both
candidate circuits, so the circuits used in the comparison travel with the
measurements.

To compile a file instead, use `--input circuit.qasm` (OpenQASM 2 is supported)
or a file containing a QuantumForge `Circuit[...]` expression. For a target
topology, add `--line` or `--topology target.json`; both candidates use the
same target.

## Read the report

- `experiment_artifacts` stores the normalized input and selected output.
- `circuit_fingerprints` retains the legacy non-cryptographic FNV-1a values for
  quick matching. `artifact_digests` adds SHA-256 over the canonical JSON for
  the normalized input and selected output; use these digests to detect
  accidental artifact changes. Candidate-comparison entries also carry a digest
  for each candidate circuit. A digest does not prove who produced a report.
- `candidate_comparison.selected` and `.alternate` contain each candidate's
  circuit, equivalence result, rewrite counts, resource counts, and optional
  thermal analysis.
- `before` and `after` report structural counts. They do not predict device
  runtime or hardware fidelity.
- `thermal_noise_analysis` is an exact density-matrix simulation from the
  all-zero initial state. The CLI path is limited to unitary circuits of at
  most eight qubits. Its independent Markovian relaxation and dephasing model
  uses the parameters in the report; it does not include readout noise,
  correlated noise, or parameter uncertainty.

Logical optimization reports use schema version 3; target-adaptive reports use
schema version 4. Consumers should check `schema_version` and tolerate new
fields before using reports in a long-lived pipeline. The report
also records the operating system and architecture; performance comparisons
should include the host CPU, compiler build, and run conditions separately.

## Move from a model to hardware evidence

QuantumForge's target API accepts a user-supplied target profile and flat
gate-class duration/error assumptions. It does not fetch calibrations or
execute on hardware. `adaptive_optimize_for_target` lowers each verified
logical candidate through placement, routing, and supported basis lowering,
then scores the resulting native circuit. Its no-fault probability assumes
independent identical error rates within each gate class; duration is a serial
sum or a qubit-dependency critical path rather than a pulse schedule. Exact
equivalence is limited to supported unitary operations on at most ten qubits,
and state preparation isometries are not whole-register unitary candidates. For hardware studies,
use the same circuit set, topology, native gates, objective, and random-seed
policy in established transpilers; publish compile time, equivalence,
two-qubit count, depth, and noise assumptions together. The
[product comparison and roadmap](product-positioning.md) describe the scope and
the research benchmarks that remain.

## Target-aware adaptive search

The Rust API `quantumforge::target::adaptive_optimize_for_target` accepts a
`Circuit`, a validated `TargetProfile`, and `TargetAdaptiveConfig`. Configure
`resource_cost` for native operation/depth weights, `calibration` for one- and
two-qubit durations and error probabilities, `duration_model` to choose how
those durations combine into the estimated circuit time (`SerialSum`, the
default, or `QubitDependency`, a critical path over qubit-sharing dependencies),
`duration_weight` for the duration contribution, and
`minimum_success_probability` for a hard modeled floor. The returned result
includes the selected logical circuit, lowered program and mapping, original and
selected native resource profiles, modeled probabilities, durations under the
selected model, the model that produced them, cost values, and
exact-equivalence candidate count. Unsupported target operations fail with a
target-lowering error instead of being counted as if they were native. The CLI
exposes this path as `optimize QUBITS adaptive --target-profile PROFILE.json`,
with optional `--gate-duration`, `--duration-model`, `--duration-weight`,
`--gate-error`, and `--min-success`.
Its JSON stdout is a `LoweredProgram` artifact; its report retains the logical
candidate and target mapping when QASM is selected as stdout output.


## Published cross-tool benchmark artifact

`docs/artifacts/optimizer-benchmark.json` is a reproducible comparison against
Qiskit on the checked-in MQT Bench QASM circuits under
`tests/mqt_circuits/`. Both compilers receive the same source QASM, linear
coupling map, basis-gate set and seed; Qiskit runs at optimization level 1
because levels 2 and 3 drop `swap` gates in the installed 2.6.x release.
The artifact records the source and both output QASM strings with SHA-256
digests, per-case resource counts, repeated compile-time observations, and a
`failures` array. A failed case is recorded there instead of being silently
omitted; in the published run the array is empty because all ten cases passed.
The checked-in JSON is a snapshot from an earlier package build; use the
per-commit CI artifact for metrics tied to the current source revision.

Regenerate it with:

```sh
cargo build --release --bin quantumforge
python tools/validate_optimizer_qiskit.py \
  --binary target/release/quantumforge.exe \
  --corpus public --repeats 3 \
  --benchmark-json docs/artifacts/optimizer-benchmark.json
```

The first public-corpus run exposed a real defect: `u3(pi/4,-pi/2,0)` was
parsed with reversed `Rz` order, so the 8-qubit Grover case failed Qiskit's
equivalence check. The parser now applies `Rz(lambda)` before `Ry(theta)` and
`Rz(phi)`, matching Qiskit's `U(theta, phi, lambda)` matrix up to a global
phase. That correction is covered by `tests/qasm_parse_test.rs` and is why the
artifact reports no failures. The public-corpus comparison now runs in CI and
uploads its JSON as a workflow artifact. Timing is machine-specific; resource
deltas measure compiler output under these exact pass settings and are not a
portable performance claim.

An independent pytket comparison runs the same public QASM corpus with
`FullPeepholeOptimise` and no routing. Reproduce it with:

```sh
python -m pip install -r tools/requirements-pytket.txt
cargo build --release --bin quantumforge
python tools/validate_optimizer_pytket.py \
  --binary target/release/quantumforge --repeats 3 \
  --benchmark-json docs/artifacts/optimizer-pytket-benchmark.json
```

The validator records each tool's pass settings and timing boundary, validates
both outputs against the source unitary, and preserves failed cases in the
artifact. The Qiskit and pytket runs do not share identical optimization
algorithms, and the pytket comparison has no topology constraint; interpret
resource results as reproducible tool-specific observations, not a universal
compiler ranking. CI uploads the pytket JSON for each run.
