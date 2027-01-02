# Changelog

## [Unreleased]

### Added

- **GPU quantum-AI kernels, faster CPU paths, and limits report.** `gpu_ai`
  (with the `gpu` feature) adds CUDA kernels for PFIC batch features, STTBM
  distribution scoring and sweep training (`fit_gpu`), and MFEL steps with
  device-resident shot states. `examples/bench_quantum_ai_gpu.rs` measures CPU
  versus GPU at the benchmark sizes and at larger crossover sizes; the report is
  `docs/quantum-ai-gpu.md` and the artifact is
  `docs/artifacts/quantum-ai-gpu-benchmark.json`. `StateVector` single-qubit
  and two-qubit gates now update amplitudes in place, MFEL applies gates
  directly to each shot state, and STTBM uses prefix amplitude tables,
  transfer-matrix normalization, and per-sweep environment tables. The small
  benchmarks became about 10x to 136x faster with unchanged scores; the GPU is
  slower at those small sizes and faster at 10-qubit PFIC and 8-qubit/64-shot
  MFEL. The STTBM sweep trainer (`GpuSttbmTrainer`) keeps cores and targets
  resident on the device and forms the local normal matrix inside the row
  kernel, so `fit_gpu` now beats the CPU on full fit plus scoring from 16 sites
  up (about 1.7x to 3.7x at 16 to 20 sites, same held-out NLL) and still loses
  at 8 and 12 sites.
- **MFEL quantum-AI prototype and benchmark.** `mfel` implements the
  Measurement-Feedback Echo Learner: a fixed qubit register with per-step
  measurement feedback through trainable feedback gains, averaged shot
  features, and an online recursive-least-squares readout. Feedback gains use
  an eligibility-trace update. `examples/bench_quantum_ai_mfel.rs` compares it
  with a classical echo-state network and a fixed `qrc` reservoir on NARMA-5.
  The measured artifact is `docs/artifacts/mfel-benchmark.json` and the report
  is `docs/mfel-benchmark.md`. The classical echo-state network wins on both
  held-out RMSE and wall time, so the speed result is negative.
- **STTBM quantum-AI prototype and benchmark.** `sttbm` implements the
  Sweep-Trained Tensor-Train Born Machine: an MPS whose distribution is
  `p(x) = |psi(x)|^2 / Z`, trained by local two-site sweeps with regularized
  least-squares updates, SVD splitting, and bond-dimension truncation.
  `examples/bench_quantum_ai_sttbm.rs` compares it with a classical bigram, an
  RBM, and an MLP energy model on an 8-bit Ising ring. The measured artifact is
  `docs/artifacts/sttbm-benchmark.json` and the report is
  `docs/sttbm-benchmark.md`. The classical bigram baseline reaches a slightly
  better held-out NLL much faster, so the speed result is negative.
- **Pauli-rotation gates.** `field_gates` adds `pauli_rotation`, `bogoliubov`,
  `hopping`, and `pairing` as exact CNOT/single-qubit decompositions of their
  unitary formulas. `Circuit` builder methods apply them, and the OpenQASM
  frontend accepts `bogoliubov`, `hopping`, and `pairing` extensions. Tests
  compare every decomposition against the Pauli matrix exponential
  `exp(-i θ P/2)` up to global phase.
- **Verified resynthesis passes.** `resynthesis` adds ZYZ single-qubit block
  synthesis and phase-polynomial folding over CNOT/Rz runs that restores the
  final linear map. Cost compares two-qubit gate count first and total gate
  count second, so a rewrite never adds a CNOT. Measurements, channels, and
  classical conditions are barriers.
- **Fixed-point typed optimizer.** `optimize_quantum_ir` now runs the existing
  peephole passes and the resynthesis passes to a bounded fixed point and
  reports `single_qubit_blocks` and `phase_polynomials` in
  `QuantumIrOptimizeResult`. `compile_qasm2` and `quantumforge compile`
  therefore use both passes by default. The legacy `optimize_circuit` full mode
  (`OptimizeConfig::all()`, `quantumforge optimize ... all`) applies the
  resynthesis passes before commutation and again after its commute/cancel
  step.

- **GPU-accelerated optimizer pass.** With the `gpu` feature,
  `optimizer::optimize_circuit` runs the GPU commutation-cancellation pass
  automatically after its CPU passes when `commute_gates` and `cancel_inverses`
  are enabled, and keeps the CPU result if the GPU pass cannot run. The CPU
  path is unchanged when the feature is off.
  `gpu_optimizer::optimize_circuit_gpu` and
  `gpu_optimizer::gpu_commutation_cancellation` expose the pass directly and
  report GPU errors and extra GPU statistics. A CUDA kernel scans all
  operations in parallel and the host removes non-overlapping pairs. The pass
  preserves the unitary and treats measurements, channels, classical
  conditions, and isometries as barriers. This feature is not compiled by CI.
- **Toffoli expression spellings.** `parse_circuit` now accepts
  `Toffoli[a,b,t]` and `CCX[a,b,t]` in addition to the existing
  `Circuit::toffoli`, `ccz`, `fredkin`, and QASM `ccx`/`toffoli` paths.
- **PFIC quantum-AI prototype and benchmark.** `pfic` implements the
  Parity-Fourier Interference Classifier: a fixed binary interference
  circuit, Walsh-Hadamard parity features, and one regularized linear solve. `examples/bench_quantum_ai.rs` compares it with classical
  parity ridge, random Fourier features plus logistic regression, and a small
  MLP. The measured artifact is `docs/artifacts/quantum-ai-benchmark.json` and
  the report is `docs/quantum-ai-benchmark.md`. The classical parity ridge
  baseline reaches the same accuracy much faster, so the speed result is
  negative.
- **Trainable quantum-AI framework designs.**
  `docs/research/trainable-quantum-ai-frameworks.md` proposes four frameworks
  that are not quantum copies of classical layers and states the benchmark
  contract for testing any speed claim.

## [0.3.2] - 2026-12-26

### Added

- **Adaptive circuit optimization.** A new Rust API searches the 16
  combinations of existing rewrite passes, exhaustively checks each candidate
  for unitary equivalence, and selects by an explicit logical cost model with
  an optional independent gate-error floor. Its report exposes resource costs,
  modeled no-fault probabilities, and verified candidate counts. The current
  exhaustive verifier is limited to 10-qubit unitary circuits using supported
  one-qubit, CNOT, CZ, and SWAP operations; its probability estimate is an
  assumption-based proxy, not device fidelity.
- **Adaptive optimizer CLI.** `quantumforge optimize QUBITS adaptive` exposes
  the verified search to command-line users, with optional `--gate-error` and
  `--min-success` constraints. The machine-readable report records the search
  objective, candidate count, costs, modeled probability assumptions, and
  selected circuit provenance.
- **Target-aware adaptive compilation API.** `adaptive_optimize_for_target`
  routes and lowers each verified rewrite candidate before scoring native
  resources, gate-class duration, and an independent gate-error proxy.
  Results include the lowered program, mapping, input/output native profiles,
  objective values, probabilities, and candidate counts. The estimates are
  explicitly model-based; calibration ingestion and scheduled duration are not
  included.
- **Duration model for target-aware scoring.** `TargetAdaptiveConfig.duration_model`
  and `--duration-model serial|dependency` choose how gate durations combine
  into the estimated circuit time: the serial gate sum (default) or a
  qubit-dependency critical path that overlaps operations on disjoint qubits.
  The selected model is reported in `TargetAdaptiveResult.duration_model` and in
  the CLI report's calibration assumptions. Neither model is a pulse schedule or
  a device wall-time guarantee.
- **Target-aware adaptive CLI.** `optimize QUBITS adaptive --target-profile`
  exposes native-circuit scoring to command-line workflows. Optional duration
  and error assumptions feed the objective/floor, JSON output is a lowered
  program artifact, QASM output is the native circuit, and the report retains
  target mapping and both logical/native resource evidence.
- **Expanded exact unitary verification.** The exhaustive verifier now checks
  chiral-phase operations and square unitary isometries, including controlled
  gates represented as isometry nodes. Rectangular state-preparation
  isometries remain rejected because they do not define a whole-register
  unitary.
- **Public compiler comparison CI.** Qiskit and pytket validators now run the
  checked-in MQT Bench QASM corpus with repeated timing trials, equivalence
  checks, resource metrics, and preserved artifacts. Both dependencies remain
  optional validation-only tools; timing and metrics are not hardware claims.

- **Bounded commute-assisted typed-IR optimization.** The compiler now cancels
  inverse gates separated by up to 64 known disjoint unitary operations while
  preserving the order of surviving gates and stopping at measurement,
  classical conditions, and noise channels. The OpenQASM `rzz(theta)` extension
  canonicalizes its symmetric operands and lowers to CX-RZ-CX, allowing
  neighboring ZZ evolutions to cancel and fuse; a verified example reduces
  six lowered operations to three without changing the unitary.
- **Coherent controlled one-qubit gates.** `Circuit::controlled(gate, control,
  target)` adds the quantum-controlled unitary as a validated two-qubit
  operation. Controlled-X and controlled-Z use native CNOT and CZ operations;
  other gates and rotations stay as isometry nodes and lower through the
  existing exact synthesis. They preserve superposition and are explicitly
  distinct from measurement-conditioned `if_classical_bit` feed-forward.
- **Multi-controlled gates.** `Circuit::controlled_on(controls, gate, target)`
  supports Toffoli and larger quantum controls. Toffoli uses 15 H/T/Tdg/CNOT
  operations, CCZ uses H-Toffoli-H, and Fredkin uses two CNOTs around Toffoli.
  Larger multi-controls stay as one validated isometry node and lower
  through the exact synthesis. The API rejects repeated controls and
  control-target overlap, and reports dimension or allocation failures. Dense
  matrix representation grows exponentially with control count.
- **Small dense complex linear algebra for synthesis.** `linalg` provides the
  pieces the isometry lowering needs and nothing more: an exact `SU(2)` complex
  Givens rotation, its `Rz-Ry-Rz` Euler angles, a one-bit `ascending_path`
  router for the `m`-cube, Gram-Schmidt column completion, and a Walsh-expansion
  diagonal `Rz` layer builder. Each is verified by reconstruction in the
  module's own tests, and the reduction of a unitary to a diagonal is checked
  entrywise against its input rather than by a fidelity sample.
- **A state-preparation isometry gate.** `CircuitOp::Isometry` carries a
  validated matrix `V: C^{2^n} -> C^{2^m}` (`V^dagger V = I`, checked at
  construction and again when a saved circuit is reloaded) and acts as one
  compiler node, so `prepare_state(psi, qubits)` loads a classical vector into a
  register without the caller writing the gate sequence. Both shapes lower to
  `Ry`/`Rz`/`CNOT` through `isometry::isometry_decomposition`: `n = 0` through
  the multiplexed merge synthesis (measured cost `2^(m+2) - 4m - 4` CNOTs: 4 at
  m = 2, 228 at m = 6), and general `n >= 1` by completing `V` to a unitary and
  stripping it back with two-level `SU(2)` rotations. The general route needs no
  cosine-sine decomposition, because every block is special unitary and so
  creates no slot-dependent global phase for one to absorb. Wired through the
  paths that silently lose unknown operations: `run`/`run_density`/`run_shots`,
  JSON (`"type": "isometry"`), QASM/Qiskit/Quil export,
  `QuantumIr::from_circuit`, `CircuitCostProfile::isometry_gates`, the thermal
  noise timing, the REPL (`Prepare[n,q..,amp..]`, `draw`, `circuit`, `layers`),
  and the layout remap. The synthesis pins relative phases but leaves one global
  phase free, so it is verified against the exact matrix action entrywise after
  phase alignment, not by fidelity alone. `docs/wiki/State-Preparation.md` and
  `examples/state_preparation.rs`.

### Fixed

- **Isometry device-target connectivity checked only consecutive pairs.** The
  first cut of the `cx`/`cz` edge requirement walked `qubits.windows(2)`, but a
  multiplexed rotation couples its target to *every* control, so a circuit needs
  all pairs connected. A linear topology would have accepted a three-qubit
  state preparation that cannot actually be routed; the check is now all
  pairs.

## [0.3.1] - 2026-12-14

### Fixed

- **`GapFokkerPlanck::drift_max` reported the wrong bound.** It returned
  `4 coth(dz/2)` — the drift at the cell centres — while the advective CFL in
  `new` is built from `4 coth(dz)`, the drift at face 1, half a cell closer to
  the singularity. Anyone computing the Courant number from the accessor
  therefore read 0.80 on a scheme whose real margin was 0.40. It now returns
  the number the CFL actually uses, and a test pins the reported Courant under
  0.5 so the two cannot drift apart again.
- **A 7 MB coverage file was tracked at the repository root.**
  `default_*.profraw`, llvm-cov instrumentation output, accounted for 63% of the
  repository's tracked bytes and so made every clone and every `cargo package`
  carry it. It is untracked, deleted, and ignored. It never reached a published
  crate: 0.3.0 on crates.io is 766390 bytes, so the file was committed after
  that release rather than shipped in it — the problem was repository bloat, not
  a published package.
- **`improved_long_time_pdf_z1_z2` was not normalized.** It divided by
  `sqrt(4πs)`, the normalizer of one Gaussian, where the product of two
  independent unit Gaussians needs `4πs`. The density therefore integrated to
  `sqrt(4πs)` over the ordered chamber — verified 0.5013 at s = 0.02, 1.1210 at
  s = 0.1, 2.5066 at s = 0.5 and 5.0133 at s = 2, each equal to `sqrt(4πs)` to
  five digits — so it over-counted by 5× at s = 2 and 11× at s = 10. Every
  existing assertion on it checks ordering, positivity or support, all of which
  an overall factor preserves, so the error had been test-invisible. The
  n-dimensional `long_time_pdf` was already correct, normalizing each
  coordinate's Gaussian separately. The new
  `improved_long_time_pdf_z1_z2_normalizes_over_the_ordered_chamber` integrates
  the density at two step sizes and both catches the old value and checks grid
  convergence. The test uses the real top-two drift velocities rather than
  arbitrary constants, because with smaller velocities the ζ distribution
  straddles zero, the chamber cuts part of it off, and the integral legitimately
  falls below 1 — a property of Eq. (157) as a localized-regime approximation,
  not a normalization defect.
- **`FokkerPlanck2D` computed D₂ with the wrong sign, which cancelled the
  separation drift.** For the two-coordinate equation D₁ = 2 coth(z₁ − z₂) and
  D₂ = 2 coth(z₂ − z₁), so the two drift terms carry opposite signs: D₁ pushes
  z₁ up and D₂ pushes z₂ down, and that is what opens the gap. The solver
  evaluated D₂ as 2 coth(z₁ − z₂), the same sign as D₁, so the separation drift
  D₁ − D₂ became exactly zero and the gap was left to pure diffusion. Measured
  against the derived 1D closure, the mean gap was 0.857 vs 2.944 at s = 0.5 and
  2.096 vs 8.767 at s = 2 — a factor of 3 that grows with time, exactly what a
  missing drift term looks like. Every existing 2D assertion checked shape
  rather than scale, so the sign error was invisible; the new
  `gap_fokker_planck_agrees_with_the_two_coordinate_reduction` integrates both
  solvers and compares their mean gaps, and it fails when the bug is
  reintroduced.
- **`improved_pair_validity` was removed: it measured the wrong quantity.** It
  reported the fraction of the separation distribution inside the ordered chamber
  and documented that as bounding the density's normalization, but numerical
  integration showed the two are unrelated — the density integrates to exactly 1
  at s = 0.02, 0.1, 0.2, 0.4, 0.7, 1 and 2 with the real velocities, while the
  helper returned 0.61, 0.74, 0.81, 0.90, 0.95, 0.98 and 0.998 over the same
  range. What the integral actually depends on is the velocity pair, not the
  chamber fraction: the density is normalized iff c₁ − c₂ = 4, which is the gap
  velocity `asymptotic_drift_velocities` gives, and carries a scale factor of
  `(c₁ − c₂)/4` otherwise. The reason is the prefactor `ζ/(4s)(1 − e^{−2ζ})`,
  which tends to `ζ/4s` above the level-repulsion length, so the integral tends
  to `(c₁ − c₂)/4`. `improved_pair_normalization` replaces the helper with that
  quantity, and its test checks the rule against numerical integration of the
  density rather than against itself.
- **`MeanFieldDensity`**, the mean-field density of states, derived in the
  module documentation from the Fokker-Planck equation rather than quoted. The
  chain is: the exact solution's energy gives a pair interaction
  `W(d) = log d + log sinh d`; the free-energy saddle gives a singular integral
  equation on the support `[−a(s), a(s)]` with `a(s)` fixed by number
  conservation; and differentiating removes the Lagrange multiplier, leaving a
  principal-value kernel `1/(z−w) + coth(z−w)`. Each step is labelled as either
  a consequence or an approximation, because the mean-field closure is the same
  kind of move that produced this module's earlier normalization errors. The
  strongest check is the first correction beyond the semicircle: expanding the
  kernel as `2/(z−w) + (z−w)/3 − …` gives the closed form
  `ρ(0)/ρ_semicircle(0) = √(1 − 2Ns/3)` with no reference to the solver, and
  the solver reproduces it to 1e-4 relative at N = 16, 24, 32, 40 and 64.

  Confirmed against the published version: the equation is Eq. (130) of
  Bulchandani, Sondhi and Chalker, J. Stat. Phys. 191, 55 (2024), recovered
  from the Springer rendering, and the prefactors match. Equations (128)–(129)
  of the paper are served as LaTeX there, and differentiating (129) with respect
  to z gives exactly the singular integral equation implemented here — the
  kernel `log((z−w) sinh(z−w))` differentiates to `1/(z−w) + coth(z−w)` and the
  right-hand side `z²/(4s)` to `z/(2s)`. The paper's numerical method also
  matches: the principal value is discretized and the resulting matrix
  inverted, on intervals `[−a(s), a(s)]` with `a(s)` determined implicitly by
  number conservation, at `N = 50` over one thousand points.
- **`uniform_ansatz_support`**, the uniform ansatz's `a(s) = 2Ns` — Eq. (137)
  — giving the density's support an analytic counterpart the numerical solve
  can be checked against. The two supports cross at `s = 2/N`, which is the
  crossover itself: `√(8Ns)` grows as `√s` and `2Ns` linearly, so the uniform
  law is ruled out below that point and the paper's ansatz "strictly excludes
  the very-short-time regime" for that reason. `MeanFieldDensity::solve` is now
  tested against it in three ways: the support converges to `2Ns` from above
  with a relative error that is a function of `a = 2Ns` alone rather than of N
  and s separately (0.0344 at `a = 100` reached from N = 50, s = 1, against
  0.0348 reached from N = 100, s = 0.5 — a four-digit agreement that the paper's
  "to leading order in a" claim implies); the two analytic supports meet
  exactly at `s = 2/N`; and the ansatz fails loudly at `s ≪ 1/N`, where it
  understates the semicircle by a factor of 8, so a solver that had converged
  to the wrong branch anywhere in the very-short-time regime is caught here.
  The example prints the same comparison, including the rows where the ansatz
  does not apply.
- **`MeanFieldDensity` is now reachable and visible.** It was verified but had
  no entry point: nothing outside its own tests referenced it, and
  `examples/monitored_circuits.rs` exercised only the Lyapunov spectra and the
  gap solver. The example now prints the support against both analytic limits
  and renders `rho(z)/rho(0)` across the support as an ASCII profile, next to
  the semicircle and the uniform density for reference — a table of floats
  hides the crossover, and the profile shows the dome flattening into a plateau
  directly. It also prints the boundary layer of absolute width of order one
  that ends the plateau, which is the region the paper's ansatz excludes and
  not a failure of the solve.
- **Two accuracy properties, measured and pinned.** The density does not vanish
  at the support edge at any finite node count — 0.078 against the semicircle's
  0.059 at `n = 40` and `s = 1e-5` — and that is discretization error, not a
  defect: the residual halves every time `n` doubles (0.0366, 0.0184, 0.0093,
  0.0046, 0.0023 over `n = 20` to 320), the O(1/n) convergence of a polynomial
  resolving a square-root edge, while the interior reaches 0.866083 against the
  exact 0.866025 by `n = 160`. And in the short-time regime the boundary layer
  has an absolute width set by the physics rather than by N: two cases reaching
  the same support `a = 103.5` through different (N, s) pairs have normalized
  profiles that agree to 5e-3 at every distance from the edge, which is the
  paper's "|z ± a| > ε, where ε > 0 is an order one constant" made numerical.
  Both are now tests, so the non-vanishing edge is a documented property rather
  than a surprise to whoever reads the output next.
- **`density`, a REPL command that makes the crossover interactive.** The
  mean-field density was reachable only from the example and its tests, which is
  the demo shape this project is trying to get away from. `density [n=N] [s=S]`
  holds the solve in the session: `density s=1e-3` after `density n=40 s=1.0`
  inherits N, and `density sweep` walks the profile across five times from the
  same starting point while `density support` prints `a(s)` against both analytic
  limits. The profile is rendered on one 65-column axis with the semicircle and
  the uniform density above and below it, so the dome flattening into a plateau
  is visible as a change in the curve rather than a shift of the axis.
- **The density command reports the error only against the limit that is
  claimed in that regime.** At `s = 1e-3` with `N = 40` the support sits a
  factor of 7 below `2Ns`, and printing that ratio unattributed reads as a
  failure of the solve rather than as a statement about where the ansatz
  applies. It is now printed labelled `for reference; not the claimed limit
  here`, with the claimed semicircle comparison carrying the interpretation.
- **Boundary-layer probes are bounded by the support.** The probe distances are
  absolute, so a probe wider than the support evaluates on the far side of the
  origin and reports a density for the wrong edge — at `s = 1e-3`, `N = 40` the
  support is 0.57 and the `2` probe was landing near the opposite edge. Probes
  wider than the support are now skipped, and the skipped set is named with the
  support value so a short table is not read as a missing feature. The example
  gained the same guard.
- **Sub-command validation order.** `density sideways` reported `no solve yet`
  rather than `unknown sub-command`, because the live-solve check ran first. The
  name is now validated before anything that reads session state, so a typo is a
  name error regardless of whether a solve exists.
- **Five REPL integration tests** covering the live-state inheritance, both
  regime labels, the plateau as a count of peak columns rather than a trimmed
  character string, column alignment across the profile rows, and each rejection
  path. Two of them were wrong on the first run and were corrected rather than
  loosened: one asserted the plateau by trimming a character set that did not
  include the leading space, and one matched a row by substring and so found
  the `uniform ansatz is claimed here` error line instead of the reference row.
- **`DensityProfile`, the density as a matrix of numbers rather than as a row of
  characters.** A profile is now sampled at a fixed resolution across the
  support into `Vec<f64>`, normalized so the peak is 1, and rendering it as text
  is a separate step (`to_row`). The split is what removes a class of test bug:
  the first version of the plateau assertion inspected the *plotted string*, by
  trimming `[':', '#', '%', '@', '+']` off the row's ends and checking the
  remainder had no gaps. The row's plot is made entirely of characters in that
  set, so the trim ate the whole profile and left the one character it was not
  in — the separator space one column to the left of the plot. The assertion
  then reported a failure that was really an off-by-one, and had the leading
  space not been there it would have reported a *pass* on a blank profile.
  Asserting on `columns_at_or_above(0.95)` on the numbers has neither failure
  mode, and it reports a measurable quantity: the plateau at `s = 1`, `N = 40`
  keeps 57 of 65 columns at 95% of peak, the semicircle 19, and the uniform
  limit all 65. The `density` REPL command prints that count, so the crossover
  is a number in the output as well as a shape in the plot.
- **`DensityProfile` carries three tests that assert on the numbers**: the
  peak-column count by shape (a plateau against a dome against the uniform
  limit, on both the analytic profiles and two solved ones); flatness and
  symmetry of the plateau interior, with the fall concentrated in a band at each
  end rather than spread across the profile; and the row's shading being an
  ordered function of the samples, walking outward from the centre. The first
  version of the flatness test asserted that the interior columns were already
  at the peak *walking in from the edge* — which describes a dome, not a
  plateau, and failed on the correct profile. The comment records which shape
  that assertion was describing so it does not get written back.
- **A doc-comment numeral is a list marker.** The `DensityProfile` doc began a
  sentence with `1. Rendering it as text...`, which rustdoc parses as an ordered
  list item and clippy rejects the following line as an unindented lazy
  continuation. Reworded; the lint is `doc_lazy_continuation` and it fires on
  `--all-targets -- -D warnings`.
- **`draw` renders boxed gates on shared qubit rails** (`src/repl/draw.rs`, new
  module). Every gate is now in a box drawn with real box characters, sized to
  the widest label in the circuit so no label is truncated and no column runs
  into its neighbour, and the wires enter each box as T-junctions (`┤`, `├`)
  rather than running under a bare string.
- **Two correctness bugs in the old renderer are fixed, both caught by the new
  tests rather than by eye.** `SWAP[0, 2]` drew its vertical connector only on
  the rows *between* the two ends, so a span from q0 to q2 read as a two-qubit
  gate between q0 and q1 — the wrong gate. The intervening wire is now visible
  inside the box. And a two-qubit gate's markers were placed by the order the
  qubits appear in its name, so `CNOT[1, 0]` put the control dot on q0 and the
  target circle on q1, labelling the target as the control. Markers now follow
  the qubit they belong to.
- **The qubit-label prefix no longer clobbers the wire.** It was a fixed three
  characters, so `q10` ran into the first dash. Its width now comes from the
  longest label in the circuit, and a test asserts every qubit's wire starts in
  the same column.
- **Axis alignment is asserted as a grid, not as a substring.** The old tests
  matched strings like `q0 ───H` and `q1 ──────────Y`, which pinned the exact
  column spacing and had to be rewritten every time the layout improved. The new
  tests compute the box-edge columns and assert they all lie on one arithmetic
  progression, which is the actual invariant: a gate occupies one column
  wherever it appears. The first version of that assertion claimed every row
  starts its box in the same column, which is false by design — a box does not
  reach a wire it does not act on — and it was corrected to the grid form.
- **Rotation labels carry their angle to three places** (`Rx 0.500`), because an
  angle is what the gate is. This changes the `layers` and `census` text output
  too, so `layers_merges_consecutive_diagonal_gates` was updated to
  `Rz 4.712`.
- **`improved_pair_normalization`** (see above) is joined by
  **`short_time_level_density`**, the very-short-time mean level density
  (Eq. 120), which is the semicircle that the exact solution reduces to as
  s → 0 and the accuracy criterion the paper uses for its own crossover
  computation. In the module's variables `Γt = 8s`, so the density is
  `√(8Ns − z²)/(4πs)` on `|z| ≤ √(8Ns)`. The prefactor is `2/(πΓt)`, which is
  the only reading that normalizes to N over the support — the alternative
  reading `2/(π√Γt)` integrates to `N√Γt`, and the two are distinguishable
  numerically, so the normalization test also pins the reading of the printed
  formula. Its test checks normalization, support, symmetry and monotonicity.
  It deliberately does not compare point by point against `exact_pdf`'s
  marginal, which needs an (N−1)-dimensional integral — 12⁷ ≈ 3.6 × 10⁸
  evaluations per point at N = 8 — and the test says so rather than asserting
  something it did not measure.
- **Rustdoc intra-doc link warnings.** `cargo doc` emitted six warnings. Four
  were in `src/monitored_circuits.rs`: [`Self::renyi_entropy_weak_measurements`]
  was used from a free function where `Self` does not resolve; the index
  brackets in `z_trajectories\[t\]\[n\]` and `PDF_history\[t\]\[i\]\[j\]` were
  parsed as link attempts and reported "no item named `n`/`i`/`j`"; both are now
  escaped. Two were in `src/compiler.rs` and `src/quantum_ir.rs`, where
  [`QuantumIr`] did not resolve to the crate item and is now an explicit path.
- **1D marginal Fokker-Planck solver was the wrong object and has been removed.**
  Projecting Eq. (90) of arXiv:2312.09216 onto the 1D marginal shows the drift
  is a conditional expectation over the other N−1 coordinates given z₁, so the
  marginal is not closed. The removed solver substituted a mean field
  `2(N−1)·coth(z₁)` for it, assuming a symmetric distribution of the other
  coordinates — an assumption absent from the derivation — and then asserted only
  structural properties, which is how a stable-but-wrong solver passed CI. Its
  replacement is `GapFokkerPlanck` (see below). Two real defects were found along the
  way. The original solver took only the diffusive CFL bound, so normalization
  diverged to −5446 within 166 steps and individual cells reached 1e26; it gained
  the advective bound and a conservative upwind flux before being removed outright.
  The replacement's own first boundary condition — `new_pdf[n−1] = new_pdf[n−2]`, a
  copy rather than a reflecting wall — destroyed density piled at the upper edge
  while the renormalization silently laundered the loss; it is now a proper zero-flux
  condition at both walls.
- **OpenQASM version headers are validated explicitly.** The QASM 2 parser previously
  accepted any line beginning with `OPENQASM` as a supported header, so
  unsupported or malformed versions could reach QASM 2 parsing. The parser now
  accepts only a terminated 2.0 header (with ordinary whitespace/comments),
  rejects duplicate headers, and reports unsupported versions explicitly.
- **Sampled quantum kernels now measure all qubits explicitly.** The first
  implementation reused `Circuit::run_shots` without `Measure` operations, so
  every shot landed in the empty-bitstring bucket and the estimate was zero.
  The inverse feature-map circuit now appends one `Measure` per qubit before
  sampling; `tests/qml.rs` checks the sampled kernel against the exact one.
- **Python API doc for `optimize_circuit_py`.** The API reference claimed the
  function returned an operation count; it returns a new optimized `Circuit`
  and leaves the input unchanged. The tutorial and docs now match the code.

- **NARMA-10 input scale.** The first benchmark run produced `NaN` because the
  recurrence diverged with unscaled inputs. Inputs are now scaled by 0.2 and the
  scale is recorded in the artifact config.
- **Community entry points.** GitHub Discussions is enabled and six drafted
  good-first issues were opened as issues #4-#9. `docs/good-first-issues.md`
  links the live issues, and the README points contributors to both channels.
- **MPS-backed quantum reservoir (4 tests).** `MpsReservoir` uses the same
  seeded dynamics as the dense reservoir but stores the state as a matrix
  product state and extracts features by transfer contraction. It supports up
  to 24 qubits with a caller-chosen bond dimension; `tests/qrc_mps.rs` checks
  dense/MPS agreement on four qubits. Python gains `MpsReservoir`. The
  primary-source comparison is in `docs/research/mps-reservoir-design.md`.
- **Experimental scope and runnable tutorials.** Provider scaffolds are also
  reachable through `quantumforge::experimental`, whose `STATUS` constant says
  they are unsupported; `docs/experimental-scope.md` states the boundary.
  Three deterministic scripts under `examples/python/` cover kernel
  classification, reservoir readout and a QASM optimizer round-trip.
- **Distribution and contributor surface.** `INSTALL.md` documents the wheel,
  source distribution, crate versions and verification commands; a 0.2.10 sdist
  was built and placed in `dist/`. `README.md` now states a single three-month
  focus and links the [roadmap](docs/roadmap.md). `CONTRIBUTING.md` points to
  six drafted [good first issues](docs/good-first-issues.md), and the
  [QC-Devs integration proposal](docs/qcdevs-integration-proposal.md) gives the
  project a named ecosystem target. These are funding/adoption artifacts, not
  new simulation claims.
- **QML benchmark artifact and provenance (`docs/artifacts/qml-benchmark.json`).**
  `tools/benchmark_qml.py` compares the angle kernel against RBF ridge and the
  quantum reservoir against lag-feature ridge on two deterministic synthetic
  datasets. It records git SHA, seed, shots, alpha, elapsed time and a failures
  array; the measured results include negative ones and are listed in
  `docs/qml-benchmark.md`. `ExperimentReport` carries the same metadata in Rust
  and Python.
- **PSD repair, QNG and classifier bindings.** `stabilize_kernel_matrix` offers
  eigenvalue clipping and diagonal shifting; `quantum_fisher_matrix` and
  `quantum_natural_gradient` use the full pure-state QFIM; Python gains those
  functions plus `ParameterizedCircuit.quantum_fisher` and
  `train_binary_classifier`. The GitHub/primary-source comparison is in
  `docs/research/qml-advanced-design.md`.
- **Quantum reservoir computing layer (`src/qrc.rs`, 5 tests).** `QuantumReservoir`
  applies fixed seeded dynamics — Hadamards, input `Rx`, local `Rz` and nearest-neighbour
  CZ layers — to a retained state, discards a configured washout and returns local
  `⟨Z⟩` plus optional pair `⟨Z_i Z_j⟩` features. `RidgeReadout` fits a classical
  linear head. The GitHub/primary-source comparison is in
  `docs/research/qrc-design.md`. Python gains `QuantumReservoir`, `RidgeReadout`
  and `quantum_reservoir_features` (82 exported names).
- **Quantum kernel QML layer (`src/qml.rs`, 6 tests).** `FeatureMap::Angle` and
  `FeatureMap::Zz` encode data rows into circuits; `QuantumKernel` computes
  `|⟨φ(x)|φ(y)⟩|²` either exactly from amplitudes or from seeded shots of the
  inverse map. `kernel_target_alignment` and `KernelRidgeModel` complete an
  end-to-end classification experiment. The design was compared against
  PennyLane, Qiskit Machine Learning and QuASK before implementation; the
  comparison and explicit non-goals are in `docs/research/qml-kernel-design.md`.
  Python gains `quantum_kernel_value`, `quantum_kernel_matrix`,
  `kernel_target_alignment`, `kernel_ridge_fit` and `KernelRidgeModel`.
- **`simulate_auto` design contract and its research basis.** `docs/simulate-auto-spec.md`
  defines the query/metadata interface, cheap classification signals, decision
  order, fail-closed rules and build order. It was written after the cited
  primary-source comparison in `docs/research/automatic-simulator-selection.md`,
  which found that no mainstream SDK routes across all requested dimensions.
- **`docs/research/optimizer-benchmark-design.md`** records how mature suites
  hold topology, basis and seed constant and how they report failures; it
  informed the public-corpus benchmark artifact.
- **Published cross-tool benchmark artifact.**
  `docs/artifacts/optimizer-benchmark.json` compares both compilers on the
  checked-in MQT Bench QASM corpus under the same topology, basis gates and
  seed, with source/output QASM, SHA-256 digests, resource counts, repeated
  compile times and a `failures` array. `tools/validate_optimizer_qiskit.py`
  gained `--corpus public`; the CI default remains the synthetic corpus.
- **Assurance tests for the CLI and the exact-MWPM module (28 new tests).**
  `tests/cli_main.rs` now covers optimizer error paths, conflicting inputs,
  target validation and thermal rejections; `tests/qec_mwpm.rs` covers the
  public matching API and the greedy decoder branch above 12 defects.
- **Python bindings for QPE and the chemistry slice (74 names, up from 68).**
  `qpe_circuit_py`, `sto3g_integrals_py`, `molecular_hamiltonian_py` and
  `run_adapt_vqe_py` expose the Rust modules verified in `tests/qft_qpe.rs`
  and the chemistry suites. Two new classes, `ElectronIntegrals` and
  `AdaptVqeResult`, carry the tensors and the ansatz/energy/gradient result.
  `python/API.md` documents them and `python/test_api.py` checks the helium
  energy against the classical value computed from the same integrals. The
  rebuilt wheel passes `test_exports.py`, `test_api.py` and `smoke_test.py`.
- **Refreshed line-coverage record.** A tarpaulin `--lib --tests` run on `main`
  (2026-11-26) reports 73.48% (12766/17373). `chemistry.rs` is 366/389 and
  `algorithms.rs` is 395/636 after the chemistry and QFT/QPE suites. The page
  now states explicitly that older percentages had different denominators.
- **Full documentation map for GitHub, the landing page and crates.io/docs.rs.**
  `docs/README.md` now indexes the chemistry and QFT/QPE guides, the build
  spec, the coverage record and the cited research notes. New guides
  `docs/wiki/Quantum-Chemistry.md` and `docs/wiki/QFT-and-QPE.md` record the
  implemented scope, conventions, verification and non-goals. `README.md`
  gained absolute links to every documentation surface so it renders correctly
  on crates.io, and the crate-level rustdoc gained worked chemistry and QPE
  examples (both covered by doctests). No crate version was published.
- **`tests/noise_model.rs` (21 tests)**, taking `src/noise_model.rs` from 3/245
  covered lines. The module is what every noisy result depends on, so the tests
  pin both the plumbing and the physics: parameter validation (including the
  Markovian `T2 <= 2*T1` bound), exact channel placement after each gate,
  measurements and explicit channels copied unchanged, the `T1` relaxation
  probability, detailed balance (`p1/p0 -> exp(-beta*Delta)` at the fixed
  point), the documented `exp(-duration/T2)` coherence contract, and the whole
  `apply_scheduled` surface — length/timing/qubit-order/classical-dependency
  rejection, idle-noise placement, gate-vs-idle summary counts, and program
  order preservation.

- **`src/chemistry.rs` — a quantum-chemistry layer (first slice).**
  `sto3g_integrals` builds contracted overlap, kinetic, nuclear-attraction and
  electron-repulsion tensors for STO-3G on hydrogen and helium, with a
  renormalised contraction and the classical nuclear repulsion.
  `chemistry::mapping::molecular_hamiltonian` maps those integrals to a qubit
  `PauliSum` with Jordan–Wigner; `chemistry::adapt_vqe::run_adapt_vqe` grows an
  ansatz from a qubit-excitation pool using parameter-shift gradients and the
  existing VQE optimiser. Scope is deliberately limited: H/He only, no ECPs or
  relativistic effects, and no claim of first-principles iron. The build order
  and test seams are recorded in `docs/quantum-chemistry-spec.md`. Covered by
  11 tests across `tests/chemistry_integrals.rs`, `tests/chemistry_mapping.rs`
  and `tests/chemistry_adapt_vqe.rs`, including an independent occupation-basis
  fermionic Hamiltonian and the analytic action of `exp(-i theta P/2)`.

- **`qec::blossom_match` returned an empty matching even for two nodes.** Its
  hand-written primal-dual loop had integer dual variables that never made a
  unit-weight edge tight. It now delegates to the validated `integer-blossom`
  crate, selected after comparing established open-source implementations.
- **QASM `u2`/`u3` used the wrong gate order.** The parser applied `Rz(phi)`
  before `Ry(theta)`, which is the matrix product in reverse; general `u3`
  gates were therefore wrong whenever phi was non-zero. It now applies
  `Rz(lambda)` first, matching Qiskit's `U(theta, phi, lambda)` convention up
  to a global phase. This was found by the first public-corpus benchmark run,
  where the 8-qubit Grover case failed independent equivalence.
- **The QASM parser silently dropped every statement after the first on a line.**
  `;` terminates a statement in OpenQASM, not a physical line, but the parser
  treated each line as one statement and discarded the rest:
  `h q[0]; cx q[0],q[1]; x q[1];` parsed as a single H gate, and the CLI still
  reported success. Statements sharing a line are now split and parsed in order;
  lines containing braces (`gate` definitions) are left intact because their
  bodies are consumed separately. Covered by four tests in
  `tests/qasm_parse_test.rs`, including that the shared-line and one-per-line
  forms serialize identically and that a trailing comment after `;` is ignored.
- **`commute_for_cancellation` never returned on some circuits.** The sweep stepped its index backwards after every swap, so two gates that merely commute exchanged places and swapped straight back on the next iteration. `max_passes` bounds only the outer loop, so a three-gate circuit — `cz(1,0); t(1); h(0)` — spun forever in `quantumforge optimize ... all`. `conservative` mode skipped the pass entirely and looked healthy, which is why it survived. The sweep is now a full pass per direction with no back-stepping, and `tests/optimizer_termination.rs` covers it.
- **The Qiskit validator's baseline check compared circuits in different qubit orders.** With a coupling map, Qiskit returns a circuit expressed in a permuted order (`TranspileLayout.final_index_layout()` is non-trivial), so `Operator(source).equiv(Operator(transpiled))` was invalid for most routed cases. The self-check now runs on an unrouted transpile, where the layout is trivial. Separately, `optimization_level=3` drops `swap` gates outright in Qiskit 2.6.x (levels 2 and 3 both do; verified against 2.6.1 and 2.6.2), so the validator uses level 1 and records that in the artifact.
- **Asymmetric readout-matrix validation.** `ConfusionMatrix::new` now validates column sums according to its documented `P(observed | prepared)` convention, allowing valid asymmetric channels used by mitigation workflows.
- **`tests/algorithms.rs` (15 tests)**, covering builders in `algorithms.rs`
  that had none: Bernstein-Vazirani recovers every hidden string up to four
  qubits (with the |-> ancilla summed over), Deutsch-Jozsa separates constant
  from balanced, `mc_ry` rotates only when every control is set, the HEA ansatz
  parameter count and alternating entangler direction, HHL's classical solver,
  Shor's factorisers and `gcd`, QAOA's cost/mixer term counts, and a Grover
  circuit that actually finds |11> with one iteration.
- **`noise_model.rs` went 3/245 -> 214/245 lines covered**, measured by tarpaulin
  on this branch (`71.71%`, 12157/16952).

- **`qft_circuit` returned the inverse DFT under a qubit reversal.** Its
  controlled phase was a CNOT-Rz-CNOT sandwich — an anti-controlled rotation:
  the probabilities were right, so the error was invisible to amplitude-only
  checks, but every phase was wrong. The controlled-phase term is now an exact
  decomposition, and the register swap is applied *before* the Hadamard and
  phase stages, which is the ordering that produces the forward DFT for this
  crate's bit convention. `tests/qft_qpe.rs` checks all eight three-qubit basis
  inputs against a DFT computed directly from `exp(2*pi*i*x*y/N)`, allowing
  only a global phase (residual below 1e-20).
- **`qpe_circuit` never entangled the precision register with the eigenstate.**
  It applied the unitary's gates directly to the target register, so its output
  was independent of the unitary. Each gate is now controlled by the
  corresponding precision qubit. The controlled-Rz decomposition had to place
  its `+theta/2` rotation on the higher-indexed qubit regardless of which qubit
  is the logical control; the other ordering is anti-controlled and doubles the
  estimated eigenphase. The inverse-QFT tail is now the exact reverse of the
  corrected QFT. Four tests in `tests/qft_qpe.rs` cover representable phases,
  half-integer phases, and dependence on the supplied unitary.


- **OpenQASM output preserves optimized-away idle qubits.** The batch optimizer now exports with the original declared register width, so independent simulators compare operators in the same Hilbert space. SWAP gates export as equivalent three-CNOT sequences for broader OpenQASM 2 parser compatibility.
- **CI lint compatibility.** Collapsed nested condition checks and iterator simplifications keep the current Clippy toolchain clean across targets.
- **Hardware routing preserves circuit semantics.** Non-local CNOT/CZ gates now move an endpoint to an adjacent site, apply the gate, then restore the temporary placement; non-local SWAPs are decomposed into adjacent SWAPs. A new fallible `try_route_to_hardware` reports invalid and disconnected topologies without partially mutating the circuit. The legacy `route_to_hardware` API remains as a deprecated compatibility wrapper.
- **`PauliString::commutes` returned the opposite boolean** (it reported
  anticommutation). The method was unused elsewhere, so no existing behaviour
  changed, but the new QEC noise decoder depends on the corrected sense.


- **`url` 2.5.8 -> 2.5.9**, which closes RUSTSEC-2026-0592 (stack overflow in
  `Url::origin()` on nested `blob:` URLs). `url` arrives transitively through
  `reqwest`; `form_urlencoded` moved 1.2.2 -> 1.2.3 with it. `cargo audit` is
  green again — the only remaining entry is RUSTSEC-2024-0436, an unmaintained
  `paste`, which is explicitly ignored.
- **`quantumforge shots` printed `": 200"`** for a circuit with no `Measure`
  operations — one empty bitstring carrying every shot, because
  `Circuit::run_shots` reports whatever classical bits the circuit writes and
  the CLI added none. The CLI now samples every qubit when the circuit declares
  no measurements and uses the circuit's own `Measure[q,c]` mapping otherwise.
  Added `Circuit::has_measurements()` so callers can check; the usage text
  documents the behaviour.
- **`quantumforge demo` panicked at the end.** The final data-encoded QNN
  section reused the four-element `initial_weights` from the earlier
  four-parameter `VariationalQnn` on a one-parameter `ParameterizedCircuit`,
  so `mse_loss_and_gradient` returned `InvalidParameterCount { expected: 1,
  actual: 4 }` and `.expect("QNN batch")` aborted. The demo now trains from a
  one-element start and reaches loss 0.190254 -> 0.000000. This had been
  invisible because the demo's own output ends cleanly several lines earlier and
  no test ran it to completion.
- **`quantumforge demo` printed a hard-coded `QuantumForge 0.1` banner** on a
  0.2.9 crate. It now uses `CARGO_PKG_VERSION`.
- **`Grover::run` returned `{[]: shots}`** — `Grover::build()` appends no
  measurement operations, so `run_shots` produced one empty bitstring instead of
  a per-qubit outcome. `run` now adds `measure(i, i)`; `build`'s docs state that
  it leaves measurement to the caller. This also fixed
  `GroverAdaptive::search`, which took the most frequent "state" from those
  counts and indexed an empty bitstring — a panic at
  `algorithms_templates.rs:437`. The REPL had been working around it by adding
  the measurements itself, and the only internal Grover test asserts the circuit
  is non-empty rather than running it.
- **A previous entry here claimed CI compiles the `gpu` feature. It does not.**
  cudarc's build script probes for `include/cuda.h` at build time, so `gpu`
  needs the CUDA toolkit headers even though it loads the driver dynamically at
  runtime. It compiled on this machine only because CUDA is installed here; on a
  GPU-less runner it fails with "Unable to find `include/cuda.h`". The matrix
  entry has been removed and `docs/wiki/GPU-Acceleration.md` now states that
  neither CUDA feature is CI-covered. Verifying `gpu` needs
  `cargo check --features gpu` on a machine with the toolkit.
- `python/README.md`'s quickstart showed `[0.5, 0.0, 0.0, 0.5]` for
  `probabilities()`; the actual value is `0.5000000000000001` for the two
  non-zero entries (1/sqrt(2) squared in binary floating point).
- **The stabilizer tableau was wrong in six ways**, all found by the new Python
  binding and all now covered by `tests/stabilizer.rs` (the module previously
  had no tests at all):
  - `measure` searched all `2n` rows, so when the first row anticommuting with
    `Z_q` was a *destabilizer* the code indexed `r + n` out of bounds and
    panicked. It now searches the `n` stabilizer rows.
  - `measure` overwrote stabilizer row `r` with `±Z_q` before copying it to the
    destabilizer row, so the copy read the new row.
  - `cnot` applied `X_c -> X_c X_t` and `Z_t -> Z_c Z_t` with the operands
    swapped, giving the stabilizer group of a different state.
  - `h` multiplied a Y row by `i`; `H Y H = -Y` requires `-1`.
  - `s` dropped the factor of `i` on the `Y -> -X` path.
  - `equivalent` was a stub returning `self.n == other.n`, so it called any two
    same-width tableaux equal. It now compares stabilizer groups by reducing
    each to row echelon form with phases.
  - the deterministic branch of `measure` summed the phases of whichever
    stabilizers had `Z` on the measured qubit. That is only right when those rows
    carry no `X` support; otherwise it returns the wrong outcome (a Bell state
    measured on one qubit, then the other, disagreed). It now projects onto the
    destabilizer dual basis to find the combination equal to `±Z_q`.
- **`measure` returned a fixed `false` on the random branch**, with a comment
  saying "real impl uses RNG". `measure_seeded(q, seed)` and
  `measure_with_rng(q, rng)` now draw a real, reproducible outcome; `measure`
  keeps its fixed result and says so.
- **Four extension functions were registered but never re-exported**, so
  `import quantumforge` could not reach them: `thermal_gibbs`,
  `shot_noise_temperature`, `vqt`, `dissipative_prepare`.
- `StabilizerTableau::num_qubits` and `Clone` on `AdiabaticSchedule` added;
  both were needed by the bindings and are generally useful.

### Added

- **`GapFokkerPlanck`: a derived solver for the leading-gap Fokker-Planck
  equation.** The gap δ = z₁ − z₂ obeys `dδ = 4 coth(δ) ds + 2 dB`, derived from
  Eq. (90) by taking the drift difference D₁ − D₂, whose n ≥ 3 terms vanish
  exponentially in the localized regime, and by the operator identity
  `Σₙ∂²_{zₙ} → 2∂²_δ`. It is exact for N = 2 and asymptotically exact for
  general N. This is the quantity the entropy is dominated by, since
  ν(t) = e^{−2δ} (Eqs. 14 and 63 of the reference). The grid is cell-centred so
  nothing sits on the δ = 0 singularity, and the advective CFL `dt ≤ dz/f_max`
  with `f_max = 4 coth(dz)` binds before the diffusive one.
  `drift_max`, `two_point_ratio_grid` and `mean_two_point_ratio` expose the drift
  bound and `E[e^{−2δ}]`; `coordinate`, `grid_step` and `time_step` let callers
  normalize output the way `FokkerPlanck2D` already allowed.
- **`examples/monitored_circuits.rs`.** Runs the Lyapunov spectra for weak and
  projective measurements, the long-time drift velocities, and
  `GapFokkerPlanck` forward in rescaled time, printing the measured gap
  velocity so the 4 predicted by c₁ − c₂ can be read off the output. The module
    had 63 integration tests and no runnable example, so nothing showed what it
  does. It reports 4.0159 against 4.0000, a 0.4% error from upwind truncation,
  and states that the projective spectrum is undefined for n > M rather than
  printing a column of NaNs.
- **`improved_pair_normalization`.** Returns the scale factor the improved
  long-time density carries, `(c₁ − c₂)/4`, so callers can tell whether their
  velocities are the ones the approximation is normalized for.
- **`docs/wiki/DMPK-and-Monitored-Circuits.md`.** Documents the module, the
  DMPK/Fokker-Planck model, the gap derivation, and what is claimed versus not.
  The gap equation is labelled as derived here, since the reference treats the
  separation only through its improved two-point distribution (Eq. 157).
- **Typed OpenQASM compiler entry point.** `compiler::compile_qasm2` parses
  OpenQASM 2.0 into validated `QuantumIr` and runs the typed local optimizer;
  callers can disable optimization with `CompileOptions::unoptimized`.
  `quantumforge compile --input FILE|-` emits width-preserving IR JSON. This
  generic output does not target-lower the circuit or establish hardware
  execution compatibility.
- **Constrained target-neutral lowering API.** `TargetProfile` validates an
  undirected coupling graph and CX-or-CZ native entangler choice.
  `compile_qasm2_for_target` routes remote interactions with swap-and-restore
  and decomposes CX/CZ/SWAP to the selected entangler basis. `LoweredProgram`
  retains logical/physical widths and round-trips a metadata-bearing JSON
  artifact, validating the embedded topology, layout, and entangler constraints
  when loading it. Target profiles also declare supported one-qubit gate
  families, measurement, and classical control; unsupported operations fail
  with operation-indexed diagnostics rather than being emitted as if supported.
  Optional `directed_cx_edges` now supports native CNOT direction constraints.
  Reversal uses the proven H-H-CX-H-H sequence, records
  `direction_corrections`, and rejects missing reverse edges or native H support
  with precise diagnostics. Absent direction metadata preserves undirected
  target-profile and lowered-artifact compatibility.
  Neutral profiles and lowered artifacts now participate in the `compile`
  CLI through `--target`; target JSON round-trips through the library and
  retains all existing generic `compile` behavior when `--target` is omitted.
  Optional `one_qubit_basis: "rz_h"` performs bounded RZ/H lowering for
  existing fixed gates and Rx/Ry/Rz parameters. Decompositions preserve unitary
  equivalence up to circuit-global phase and preserve conditional operations;
  incomplete RZ/H native-gate lists are rejected. No general arbitrary-basis
  synthesis is claimed.
  `QuantumIr::logical_schedule` now reports deterministic ASAP logical layers,
  operation/frontier indices, per-qubit and classical depths, and maximum
  parallelism. Conditional operations conservatively create barriers.
  `compile --schedule` emits this analysis; lowered JSON includes it for
  round-trip validation. This is logical scheduling only.
  `InitialPlacement::InteractionDegree` provides a bounded cost-aware layout
  option: it ranks logical interaction degree against physical coupling degree
  and reports explicit initial/final logical-to-physical mappings. Identity
  placement remains the default; final mapping remains the initial permutation
  because the existing router restores temporary swaps.
  `InitialPlacement::SwapCount` adds a deterministic, bounded local search over
  initial layouts, minimizing the exact inserted-SWAP count of that router
  using unweighted topology distances. It is a heuristic, not a global
  optimum; it does not model direction-correction cost, gate duration, or
  calibration, and explicit source SWAP operations retain identity placement.
  Direction, calibration, pulse code, and hardware execution are
  not modeled.
- **Validated quantum circuit IR foundation.** `quantum_ir::QuantumIr` provides
  explicit qubit/classical widths and distinct typed operand IDs, with a
  checked adapter from legacy circuits and a validating builder. It rejects
  invalid operand ranges, repeated two-qubit operands, non-finite gate angles,
  invalid noise parameters, and non-binary classical conditions. Existing
  `Circuit` execution and serialization remain unchanged.
- **Width-preserving typed-IR boundaries.** `parse_qasm_ir` and the `QuantumIr`
  JSON APIs preserve declared idle qubit/classical bits. Typed JSON loading
  validates operand ranges, conditions, and exact gate/channel parameter
  counts. The optimizer now exposes typed identity-removal, adjacent
  inverse-pair cancellation and rotation-fusion passes plus a fixed-order
  typed optimization pipeline; they retain declared widths. Rotation fusion
  inherits the legacy `1e-10` near-zero approximation threshold, skips
  non-finite sums, and treats angle normalization as equivalent up to global
  phase. Other passes remain on the legacy `Circuit`.
- **External integral adapter seam.** `ElectronIntegrals::from_arrays` accepts
  overlap, kinetic, nuclear-attraction and electron-repulsion arrays from an
  external provider, validating shapes, finite values and one-/two-electron
  symmetries. Python gains `electron_integrals_from_arrays`. Two tests round-trip
  H2 integrals and reject malformed arrays. The library-specific GBasis /
  ModelHamiltonian adapter remains issue #7.
- **Closed issue work: PSD diagonal repair, QNG training, NARMA-10 and a notebook.**
  `stabilize_kernel_matrix_with_diagonal` restores unit diagonal by disclosed
  correlation normalization; the existing function is unchanged.
  `train_binary_classifier_qng` averages the pure-state QFIM over each minibatch
  and precondition gradients through Adam. `tools/benchmark_qml.py` now reports
  NARMA-10 against lag-feature ridge (quantum RMSE 0.1344, classical 0.0105),
  and a deterministic kernel notebook was added.

- **Dense simulation memory preflight.** `simulation_plan::estimate_dense_memory` and `quantumforge estimate QUBITS [MEMORY_BUDGET_MIB]` report checked lower-bound state-vector and density-matrix payload sizes and budget fit. Budgeted constructors for zero state vectors and maximally mixed density matrices reject oversized payload allocations; workspaces remain outside this initial budget scope.
- **Compiler comparison evidence.** The optional Qiskit validator now exercises a fixed-seed synthetic corpus and compares equivalence, two-qubit gate count, depth, and single-run compile time; it can write a JSON artifact for review.
- **SHA-256 experiment artifact digests.** Optimization reports use schema version 3 and include SHA-256 digests for canonical input and output circuits, while retaining legacy FNV fingerprints.
- **Shot uncertainty in the CLI.** Batch sampling output now records its seed and prints the sample probability with a 95% Wilson confidence interval for each observed outcome.
- **Circuit-scale MPS contractions.** Single- and adjacent two-site expectations and DMRG step normalization contract the MPS directly rather than expanding a `2^n` state vector. This removes an exponential memory/time detour from these operations; bond growth can still make MPS simulation expensive.
- **Scaling strategy for large circuits.** Documents the distinct regimes for state vectors, stabilizer simulation, MPS, trajectories, tensor contraction, and circuit cutting, plus an evidence-based roadmap toward a budget-aware simulator router. It explicitly rules out a promise of exact simulation for arbitrary unbounded circuits.
- **Batch circuit optimization CLI.** `quantumforge optimize QUBITS all|conservative` reads circuit expressions or OpenQASM 2.0, writes reusable JSON or QASM to stdout, and reports gate counts, two-qubit operations, depth, and rewrites to stderr. `--line` applies local nearest-neighbor routing on a linear coupling map.
- **Optimization provenance report.** `--report FILE` writes a versioned JSON record of input format, selected passes, target, rewrite counts, before/after resource metrics, and equivalence-check status.
- **Custom topology routing.** `--topology FILE` accepts a validated JSON undirected coupling map for the batch optimizer; `--line` remains a shorthand for a linear map. Both use checked shortest-path routing and preserve the input logical-qubit indexing.
- **Bounded unitary equivalence checking.** `--verify` compares all computational-basis inputs for circuits up to 10 qubits, allows a single global phase, reports the maximum amplitude error, and refuses non-unitary operations. This uses the local simulator and is not an independent cross-tool check.
- **Optional Qiskit cross-check.** `tools/validate_optimizer_qiskit.py` compares a small QASM circuit corpus before and after optimization using Qiskit's operator equivalence; Qiskit remains an optional validation dependency.
- **Thermal gate-noise model.** `noise_model::ThermalGateNoiseModel` derives per-gate thermal relaxation and pure dephasing from `T1`, `T2`, `beta*Delta`, and one-/two-qubit gate durations, then inserts explicit channels into a circuit copy.
- **Optimizer cross-check in CI.** A dedicated job installs the pinned optional Qiskit dependency and compares an optimizer corpus by unitary equivalence. The docs.rs feature list no longer enables `gpu`, which requires CUDA toolkit headers unavailable to docs.rs builders.
- **Finite-temperature thermalising noise channel.** `NoiseChannel::ThermalDamping { gamma_down, beta_delta }`
  has the Gibbs fixed point `p1/p0 = exp(-beta*Delta)`; the ordinary
  `AmplitudeDamping` is its `T = 0` limit. Implemented for the dense
  density-matrix path and for Kraus trajectories, with a `qf` command
  (`channel th Q GAMMA BETA`), a circuit op (`ThermalDamping[...]`), and JSON
  (de)serialization. `examples/noise_thermo_probe.rs` measures the fixed point,
  the `1 - gamma_up - gamma_down` rate, and the collisional partial-swap channel.
- **`DensityMatrix::von_neumann_entropy()`** — `S = -Tr(rho ln rho)` from a
  Hermitian eigensolver, with a `NonHermitianDensityMatrix` guard. `qf entropy`.
- **SubsCoRe entropy-production stopping.** `SubsCoReOptions::entropy_tolerance`
  and `::entropy_patience` stop the run when an iteration's information gain
  (the KL from the prior to the posterior marginal at each observed point)
  stays below the tolerance; `SubsCoReOutcome::{entropy_history,
  stopped_by_entropy}` report it. `qf vqe-subscore entropy=T patience=N`.
  Measured on the canonical campaign: the rule is a diagnostic, not a win — the
  instance is information-limited, the gain for the seed-1 trace stays at
  1.3-11.5 nats, and a tolerance large enough to fire costs energy
  (`examples/subscore_entropy.rs`).
- **Readout confusion-matrix mitigation.** `readout::ConfusionMatrix` (forward,
  inverse, iterative Bayesian unfolding), `readout::mitigate_distribution`, and
  `ShotResult::mitigate_readout`.
- **QEC noise and thresholds.** `qec::noise` simulates Pauli data noise plus
  syndrome readout errors with an exact minimum-weight decoder (a BFS over the
  syndrome states), and `qec::noise::threshold_crossing` estimates the threshold
  from a code family. Validated on the bit-flip repetition family `d = 3,5,7,9`,
  whose exact threshold `p = 1/2` is recovered to within 0.015; the rotated
  `d = 3` surface-code curve is in `examples/qec_threshold.rs`.
- **Landauer accounting for quantum Turing machines.**
  `QuantumTuringMachine::entropy_production_per_step()` and
  `::landauer_heat_per_step(temperature)`: an erasing table that discards one
  bit per step produces exactly `ln 2` nats and `k_B T ln 2` of heat.
- **Noise put to work: seven useful capabilities.**
  - `thermal` — exact Gibbs states `exp(-beta H)/Z` by diagonalisation, free
    energy, finite-temperature observables, and a Gibbs sampler
    (`examples/thermal_states.rs`, `qf thermal ham=... beta=...`). The single
    qubit Gibbs state matches the `ThermalDamping` fixed point exactly.
  - `noisy_optimizer` — annealed Langevin dynamics with the
    fluctuation-dissipation kick `sigma = sqrt(2 lr T)`. On an asymmetric
    double well, plain gradient descent is trapped in the shallow well
    (0/400) while the annealed kick reaches the deep well 345/400
    (`examples/langevin_double_well.rs`). Barrier-limited only.
  - `dissipative` — jump-operator (`L = |t><t_perp|`) Lindblad preparation of a
    target pure state, Trotter step with renormalization; fidelity reaches
    `1 - 1e-9` for `|1>` and `|+>` (`examples/dissipative_prep.rs`). The
    many-qubit form prepares an entangled target (GHZ/W/random) with the same
    machinery and the same fidelity; the system entropy rises to a peak
    (`0.69` nats for `W_3`) and returns to zero, so the channel is a
    refrigerator that purifies by dumping heat (`examples/dissipative_entangled.rs`).
  - **Autonomous dissipative QEC.** `dissipative::code_jumps` builds one jump
    per stabilizer, `L_i = A_i P_-^{(i)}` with `A_i` anticommuting with `S_i`
    and commuting with the rest; `prepare_code_space` pumps any input into the
    code space (population `0 -> 1 - 1e-9`, monotone, stabilizers pinned to +1,
    `examples/dissipative_qec.rs`). A bare projector jump `(I - S_i)/2` only
    dephases and does NOT pump — the off-diagonal jump is the point.
  - **Variational quantum thermalization.** `vqt::variational_thermalize`
    purifies the Gibbs state with a system+ancilla ansatz and minimizes
    `F = <H> - T S`. On a 2-qubit interacting Hamiltonian it reaches the exact
    free energy and trace distance `1e-6` (`examples/vqt.rs`).
  - **Noise-driven VQE.** `noisy_optimizer::annealed_langevin_vqe` with the
    exact parameter-shift gradient plus the thermal kick, versus
    `gradient_descent_vqe`. On a frustrated 3-qubit TFIM, plain GD is trapped
    in the shallow minimum in 5/12 seeds and Langevin in 2/12; the mean
    improvement is within one paired sd, so it is an escape mechanism, not a
    free lunch (`examples/langevin_vqe.rs`).
- **Hardening and completeness pass.**
  - **Pauli-native dissipative step.** `dissipative::lindblad_step_code` applies
    `L = A P_-` with `A, S` Paulis in `O(jumps * 2^n)` instead of the dense
    `O(jumps * 8^n)`. The surface code (n = 9) now runs: code-space population
    `0 -> 0.8+` in 100 steps, where the dense step was intractable.
  - **Logical-state selection.** `dissipative::logical_jump` /
    `prepare_logical_state` add `L = X_L (I -+ Z_L)/2`, which selects `|0_L>`
    or `|1_L>` (measured `<Z_L> = +1` / `-1`). A diagonal field cannot do
    this: it only moves coherences, which the channel damps.
  - **Collisional thermalization module.** `collisional::collisional_channel`
    / `thermalize_collisions`, the exactly solvable partial-swap channel,
    promoted out of the probe example. Rate `cos^2(phi)` verified to 1e-12.
  - **Exact thermal weights.** `thermal::exact_gibbs_weights` /
    `exact_energy_expectation`: exact rational `Z` and probabilities for a
    rational Boltzmann base, with `sum p_i = 1` and `<E>` exact. A general
    irrational-`beta` state cannot be exact (`exp` and `ln` are
    transcendental) — documented, not faked.
  - **Entropy production.** `dissipative::entropy_production` /
    `heat_absorbed`: `Sigma = Delta S - Q/T`, `Q = Delta E`. Verified
    non-negative for `ThermalDamping` (detailed balance) and negative for
    amplitude damping (a driven refrigerator).
  - **Fluctuation-dissipation check.** `noisy_optimizer::langevin_samples`
    runs at fixed `T`; the double-well population ratio matches
    `exp(Delta f / T)` within 25%.
  - **Shot-noise temperature.** `noisy_optimizer::shot_noise_temperature`
    gives the energy sd of the shot estimator, `sqrt(sum_w |c_w|^2 / shots)`,
    as the principled Langevin energy scale (not the dimensionally wrong
    `T = eta^2 / N`).
  - **Readout-mitigated VQE.** `readout::mitigated_parity_expectation` is the
    correct pipeline: sample, corrupt, mitigate, estimate. Recovers `<Z>` to
    0.02 on 200k shots with 10% symmetric readout.
  - `LangevinVqeOutcome::exact_energy` is now filled from the sparse
    eigensolver instead of always `None`.
  - `code_jumps` documents that its weight <= 2 search is a heuristic.
  - **Not done, deliberately:** the CUDA backend still returns
    `UnsupportedOperation` for `ThermalDamping` and the dissipative steps.
    A real kernel needs nvrtc and a GPU, neither of which is verifiable in
    this environment, so no untested kernel was written.
  - `readout::apply_readout_error` — inject independent per-qubit readout
    errors into shot counts, paired with the existing `mitigate_readout` /
    `ConfusionMatrix::mitigate`. A 10% symmetric readout on `<Z>` scales it by
    0.8; mitigation recovers the exact value (`examples/readout_vqe.rs`).

- `Circuit::has_measurements()`, so a caller can tell whether `run_shots` will
  report real classical bits or a single empty one.
- `tests/numeric_ir.rs` (7 tests) and `tests/cli_main.rs` (11 tests), covering
  the two lowest-coverage targets from `docs/coverage.md`: `numeric_ir` was at
  3/183 lines and `src/bin/main.rs` at 0/259.
- **Module-level test-coverage gate.** `scripts/module_test_coverage.py` reports
  which public modules nothing under `tests/`, `examples/` or `python/`
  references, and fails CI on any zero. It immediately found three: `serialize`,
  `hardware` and `algorithms_templates` had no test file at all. The first
  version of the check is what exposed the Grover bugs below.
- `tests/module_coverage.rs` covers those three modules: JSON round-trip
  (string and bytes, plus a malformed payload), the `LocalBackend` job
  lifecycle, and the `Grover` / `QAOABuilder` / `HEABuilder` / `QnnBuilder` /
  `QAOAAnsatzBuilder` / `GroverAdaptive` builders.
- **Python bindings: five more subsystems, 23 new names (68 total).**
  `StabilizerTableau`; the cost-aware optimizer (`cost_profile`,
  `circuit_depth`, `count_two_qubit`, `CircuitCostProfile`, `CircuitCostModel`,
  `CostAwareOptimizeResult`, `optimize_for_cost_model`); QAOA parameter transfer
  (`MaxCutProblem`, `TransferOptions`, `TransferOutcome`,
  `run_parameter_transfer`); adiabatic QC (`AnnealPath`, `AdiabaticSchedule`,
  `AdiabaticResult`, `run_adiabatic`); and quantum Turing machines
  (`QtmTransition`, `QtmConfiguration`, `QuantumTuringMachine`).
- CI does **not** compile either CUDA feature, and the docs now say so: see
  the correction below.
- The GitHub Pages landing page (`docs/index.html`) now covers the Python
  bindings: install path, a feature card, a worked example, and links to
  `python/README.md` and `python/API.md`.
- `python/API.md` documents all 68 names; `python/test_api.py` grew to 104
  checks, and `test_exports.py` now also catches extension functions the shim
  forgets to re-export.

### Changed

- **The REPL `help` text is now a sectioned, column-aligned table.** It was one
  undifferentiated block whose continuation lines were indented anywhere from 2
  to 30+ spaces depending on the entry, so nothing lined up and the long
  entries (`qaoa-transfer`, `vqe-subscore`, `gas`) were unreadable. Commands are
  grouped into SESSION AND STATE, CIRCUIT, OBSERVABLES, VARIATIONAL AND QML,
  ALGORITHMS, SYMBOLIC MATH and GENERAL; the command column is 26 characters and
  every description starts at column 30, wrapping at 100 columns. Verified by
  rendering the live output and checking all 53 entry rows and 55 continuation
  rows start at exactly column 30 with no line over 100 columns.

### Documentation

- **The changelog's `[Unreleased]` section is consolidated and released as
  `[0.3.0]`.** It had two `[Unreleased]` sections and the `Fixed`/`Added`/
  `Changed`/`Documentation` headings repeated eleven times across them, which is
  what repeated appends leave behind. All 90 unreleased bullets are preserved in
  order and grouped under one heading each; the bullet set diffs identical
  before and after.
- `docs/README.md` lists every example. `bench_gpu_lanczos` was removed: it
  duplicated `bench_dmrg` and printed `gpu` as the backend label while running
  the plain CPU `DMRG`, so its output claimed a backend it never used. It was
  referenced nowhere.
- `docs/performance.md` gains a **recorded baseline**: one `cargo bench --bench
  core` run (2026-11-20, i9-11950H, rustc 1.88.0, default features) with the
  state-vector, density-matrix, exact-rational and optimizer numbers. A single
  run, so differences below ~2x are noise.
- `docs/wiki/GPU-Acceleration.md` now states that the `cuda` feature is not
  compiled in CI and could be broken on `main` without anyone noticing; `gpu`
  is the supported path anywhere.
- `API_STABILITY.md` reflects that 0.2.9 is published.

## [0.2.9] - 2026-11-19

### Added
- **Python bindings: gradient strategies, exact-rational core, SubsCoRe.**
  `ParameterizedCircuit.gradient(...)` and `.profile(shots)` expose the four
  gradient rules and the automatic chooser (`gradient_strategies`,
  `GradientResult`, `CircuitProfile`); `Rational`, `ExactComplex` and
  `PauliSum` expose the exact-rational analytic core; `vqe_subscore(...)` and
  `SubsCoReOutcome` expose adaptive observation cost control. 45 public names.
- **Python API reference** (`python/API.md`) covering every exported name with
  signatures and worked examples, plus three test scripts: `test_api.py`
  (gradients, exact rationals, SubsCoRe), `test_exports.py` (asserts the
  extension's public names, the shim's re-exports and `API.md` agree), and the
  existing `smoke_test.py`.
- **Fuzz targets** for the two untrusted-input parsers (`fuzz/`: circuit DSL and
  OpenQASM), with a `cargo fuzz build` CI job. The fuzz crate is a separate
  workspace so it stays out of `cargo test --workspace` and the tarball.

### Fixed
- **A `quantumforge/` directory at the repository root shadowed the installed
  wheel.** Any interpreter with the checkout on `sys.path` imported a shim
  with no compiled extension and failed with
  `ModuleNotFoundError: No module named 'quantumforge.quantumforge'`. The shim
  now lives at `python/quantumforge/__init__.py` with
  `[tool.maturin] python-source = "python"`, and CI asserts that importing from
  the checkout root resolves into `site-packages`.

### Changed
- **CI gains three jobs**: `python-bindings` (builds a wheel, installs it into
  a clean venv, runs the smoke test, the API test, the export-drift test and
  the examples, on Ubuntu and Windows), `benches` (`cargo bench --no-run`), and
  `fuzz`.
- **Complete API documentation.** Every public item in the crate now carries a
  doc comment (775 items added across 24 modules), verified by a
  `missing_docs` lint that is now a hard error rather than a warning, so the
  completeness cannot silently regress. This includes items that only compile
  behind a feature flag (the `cuda` backend).
- Documentation map: `docs/README.md` ties together docs.rs, the wiki guides,
  the Python README, the examples and the release checklist, with an
  API-by-subsystem index.
- Crate docs gain a "Tensor networks and QAOA at scale" section with a runnable
  parameter-transfer doctest, and the README a "Highlights in 0.2.9" section.
- Dependency hygiene: Dependabot configuration (weekly cargo updates) and a
  `cargo audit` CI job against the RustSec advisory database.
- Property-based tests for the simulation core (`tests/proptest_quantum_core.rs`):
  unitary circuits preserve the norm, shot counts are normalized and
  reproducible under a fixed seed, basis-state measurement is deterministic,
  Bell correlations hold, and the rotated surface code satisfies its
  structural invariants.
- **MPS-based QAOA** (`mps_qaoa` module): MaxCut on matrix product states with a
  bounded bond dimension. Long-range diagonal gates applied as exact bond-2
  MPOs, two-sweep SVD compression, transfer-contraction cost expectations
  (no state-vector expansion), seeded 3-regular graph generator, and
  parameter-shift angle finding with restarts. Example
  `examples/mps_qaoa.rs` and guide `docs/wiki/MPS-QAOA.md`.
- **QAOA parameter transfer + targeted-layer optimization**
  (`qaoa_transfer` module, arXiv:2601.15760): TQA angle initialization,
  finite-difference Adagrad on a small donor graph, transfer of the optimized
  angles to a larger acceptor, then a ridge-regularized joint optimization of
  the trailing layers. `TransferOutcome` reports `r_n`, `r_s`, per-sweep
  refinement energies and optionally `r_f`. Example `examples/qaoa_transfer.rs`
  and guide `docs/wiki/QAOA-Parameter-Transfer.md`.
  Defaults deviate from the paper in three measured ways: donor `lr = 0.05`
  (0.1 stalls under finite-difference gradients), the targeted block is the
  last 3 layers rather than 1 (98.7% of `r_f` versus 95.9% at 10 vertices),
  and the block runs twice.
- MaxCut graph families for the transfer work: `MaxCutProblem::random_er`,
  `random_ba` and `with_random_weights` join the existing `random_3_regular`,
  so the paper's 3R/ER/BA and weighted comparisons can be reproduced. The REPL
  `qaoa-transfer` takes `family=3r|er|ba` (prefix `w` for weighted) and `m`
  (ER probability / BA edges per new vertex); example
  `examples/qaoa_transfer_families.rs` prints the comparison table.
- REPL: `qaoa-transfer` runs the pipeline and stores it on the session;
  `qaoa-angles`, `qaoa-layers` and `qaoa-layer` inspect the stored run.
  The default donor learning rate is 0.05 rather than the paper's 0.1, which
  stalls under finite-difference gradients (donor r = 0.825 vs 0.980).
- MPS: `apply_diagonal_two_site`, `compress_range`,
  `expectation_two_site_product`, `norm_sqr_mps`.
- Examples: `qec_roundtrip` (surface-code verification + repetition-code
  encode/inject/syndrome/recover cycle), `qasm_roundtrip` (OpenQASM 2.0
  import/export/re-import), `vqe_exact` (VQE vs exact ground-state energy).
- Python first-run path: `python/README.md` plus worked scripts
  `python/examples/bell.py`, `qec.py`, `vqe.py`.

- **`UpdateRule::LowerConfidenceBound` and `UpdateRule::FreeEnergy`** — the
  acquisition side of the statistical-mechanics reading, with the temperature
  in energy units, `T = eta/sqrt(N)` (the shot noise is a variance, so its
  square root is the temperature). `LowerConfidenceBound` is `argmin(<E> -
  T*sigma)`, the standard BO acquisition. `FreeEnergy` is the literal Gibbs
  form `argmin(<E> - T*S)` with the posterior's Gaussian entropy
  `S = 1/2 ln(2 pi e var)`. Measured on the 4-qubit demo over 16 seeds, with the
  standard deviation across seeds:
  - fixed-shot NFT -3.9709 (sd 0.411)
  - quench (`UpdateRule::Mean`, Bound) -4.4222 (sd 0.206)
  - `LowerConfidenceBound` -4.3953 (sd 0.200) — indistinguishable from it
  - `FreeEnergy` (literal entropy) -4.1620 (sd 0.880) — worse and less stable
  - `Center + Thompson` -0.1381 (sd 1.282), guarded -2.3350 (sd 1.253)
  The two acquisitions are *not* the same ordering: one is linear in `ln
  sigma`, the other in `sigma`.
- Corrected an earlier claim of mine: I had written that using `sigma` in place
  of the entropy gives "the same ordering". It does not — a counterexample is in
  the module docs, and the two rules now exist separately under their correct
  names.
- Corrected the `KL(binomial || Gaussian)` numbers I had quoted (they came from a
  probe with a `usize` underflow). Correct values: at most 0.275 nats at `N=1`
  (a nearly deterministic word), 0.056 at `N=16`, below 0.006 at `N=256`. The
  conclusion is unchanged — the posterior of Eqs. 4-5 uses only the noise
  variance, which is already exact, so refining the likelihood buys nothing.
- **Gradient strategies with automatic selection** (new module `gradients`).
  Production variational stacks offer several ways to differentiate
  `<psi_x|O|psi_x>`; the crate had two. Now:
  - `GradientStrategy` (`ParameterShift`, `Adjoint`, `Backprop`,
    `FiniteDifference`, `Auto`), `CircuitProfile`, `GradientOptions` and
    `GradientEstimate` (which reports the rule used and its state-vector sweep
    count).
  - `GradientStrategy::select`: a noise channel disqualifies every
    state-vector rule; a shot budget forces `ParameterShift` (the only exact
    sampled rule); otherwise `Adjoint`, which costs one backward sweep instead
    of two evaluations per gate.
  - `finite_difference_gradient_with_inputs` — central differences with a
    validated step, per gate occurrence, for gates with no shift rule.
  - `backprop_gradient_with_inputs` — reverse-mode backpropagation written from
    the definition, independent of the adjoint shortcut.
  - REPL `gradient X|Y|Z Q [method=...]`; the previous cross-check output is
    unchanged when `method=` is omitted.
  - `QuantumError::InvalidFiniteDifferenceStep`.
  `tests/gradients.rs` cross-validates: an analytic anchor (`<Z> = cos theta`),
  every exact rule against every other on a 42-parameter circuit, shared
  parameters, second-order convergence of the finite-difference rule, and the
  auto-selection rules. `Backprop` and `Adjoint` agree to 1e-9 — they are
  algebraically the same reverse-mode computation for a Pauli observable, and
  the guide says so rather than presenting them as different mathematics.
- **SubsCoRe: shot-aware VQE with the shot budget as a thermostat.**
  `subscore` (arXiv:2502.01704) optimizes one parameter axis at a time and
  chooses the shots at each observed point so the whole updated axis stays
  inside the GP surrogate's confident region. New in this pass:
  - `Observation` — every reading reports its value, its *actual* noise
    variance, and the shots it spent. `ShotHamiltonian::observe` now takes a
    total shot budget (it previously took shots *per Pauli word*, so the real
    spend and the GP's noise model were both off by the word count) and
    `ShotHamiltonian::single_shot_variance` reports the objective's `eta^2`.
  - `UpdateRule` — `Mean` (zero-temperature quench), `Thompson` (draw a
    function from the GP posterior and move to its minimizer) and
    `GuardedThompson` (same, but refuse a kick the posterior mean calls
    uphill), plus `exploration` as a thermal factor and
    `GaussianProcess::sample` for a correlated joint draw.
  - The confident-region threshold is now clamped monotone non-increasing: a
    fast initial energy drop used to make the run hotter than it started and
    starve its own observations.
  - REPL: `vqe-subscore` gains `update=mean|thompson|guarded`, `explore=` and
    the objective's own `eta^2`.
  - Measured on a 4-qubit / 2-layer TFIM at 40k shots over 6 seeds: Bound+mean
    -4.4222 vs fixed-shot NFT -3.9709. Center+mean -3.5768, Thompson -0.1381
    and guarded Thompson -2.3350 all do worse; the guide reports this as a
    negative result.
- **Fixed `SmallRng::seeded` not mixing the seed.** Raw xorshift64 maps nearby
  seeds to nearby first outputs (`seeded(1..N)` gave first draws proportional to
  the seed), so "independent" runs with consecutive seeds were silently
  correlated and `restarts: 3` produced three near-identical starts. A
  splitmix64 finalizer now decorrelates them; reproducibility per seed is
  unchanged.
- **SubsCoRe: adaptive observation cost control for VQE** (arXiv:2502.01704),
  new module `subscore`. One parameter axis is optimized per iteration from
  `1 + 2 V_d` observations; a heteroscedastic GP over the VQE kernel
  (Eq. 10) tracks the surrogate, and the shots at each observed point are
  chosen so the whole updated axis stays inside the confident region. The
  threshold loosens while the energy drops fast and tightens to `core_min`
  near convergence. Includes `vqe_kernel`, `GaussianProcess` (incremental
  Cholesky), `axis_points`, `choose_shots_bound` / `choose_shots_center`,
  `run_subscore`, `ShotHamiltonian`, `SubsCoReOptions`, `ReadoutStrategy`,
  `SubsCoReOutcome`, `SearchOptions`, the REPL command `vqe-subscore`, the
  example `examples/subscore.rs`, and the guide `docs/wiki/SubsCoRe.md`.
  The guide also documents where the paper's pseudocode scans the shot
  variance in the opposite direction to its own Eq. 15.

### Changed
- **Breaking**: `qaoa_transfer::TransferOutcome::layer_energies` renamed to
  `refinement_energies`, and it now holds the cut expectation after each
  targeted sweep rather than the outcome of single-layer trials.
- `TargetedLayerOptions` gains `layers` (default 3) and `sweeps` (default 2).
  Setting fields by name still works via `..TargetedLayerOptions::default()`.
- The crate now **denies** `missing_docs`: a public item without a doc comment
  is a build error, so the documentation cannot silently regress.
- Dependabot ignores `version-update:semver-major`; major version bumps are
  done by hand together with their migration.
- `Cargo.toml` description now lists the tensor-network, QEC and QAOA surface.


### Fixed
- Dependencies: `tokio` 1.54.0 → 1.54.1, `rustix` 1.1.5 → 1.1.6 and
  `rustls-webpki` 0.103.15 → 0.103.17, clearing the advisories found by
  `cargo audit` (RUSTSEC-2026-0384, RUSTSEC-2026-0486, RUSTSEC-2026-0382).
  The two remaining pyo3 advisories are ignored in CI with a documented
  reason: their patched releases need pyo3 ≥ 0.29, which requires the unstable
  `cfg_select` feature and so a newer compiler than the declared MSRV 1.88.
- `docs/index.html` listed the wrong license (GPL-3.0 instead of Apache-2.0)
  and a stale test count; corrected and linked from the README.
- `MPS::to_state_vector` and the MPS expectations used site 0 as the most
  significant bit while `StateVector` uses qubit 0 as the least significant;
  both now follow the crate convention.
- Repetition-code syndrome extraction now measures the ancilla qubits, so
  `QecCode::syndrome_circuit` produces a readable syndrome instead of
  entangling ancillas without readout. Surface-code extraction already did
  this; the repetition and phase-flip builders now match it.

- **Corrected the thermodynamics claimed for `UpdateRule::Thompson`.** The
  previous wording called posterior sampling Boltzmann exploration. It is not:
  the posterior variance measures how ignorant the *surrogate* is away from its
  observations, which is a different quantity in different units from the
  estimator noise `eta^2 / N`. The module docs, the `UpdateRule` and
  `exploration` doc comments, and `docs/wiki/SubsCoRe.md` now say so, and carry
  the measurement: on the demo instance the quench reaches -4.4222 while
  Thompson and guarded Thompson reach -0.1381 and -2.3350.
  A 1D double-well check confirms the mechanism itself is sound — gradient
  descent stays in the shallow well 400/400, an annealed Langevin step reaches
  the deep well 199/400 — so the honest conclusion is that a shot-budgeted VQE
  is information-limited, not barrier-limited, and step noise costs more than
  it buys. The rule is kept as a documented negative result.
- **Flaky statistical assertions in `tests/subscore.rs`.** The reported-vs-
  empirical variance check used 120 repeats against a 20% tolerance; the
  standard error of an empirical variance at 120 samples is 13%, so it was a
  ~1.5-sigma test that failed roughly one run in eight. It now uses 800 repeats
  (about 4 sigma). The guard test's threshold sat at 80 while the measured
  acceptance ranged 45..73 across seed bases, so a different seed base could
  fail it; the threshold is now 100. The explore test's `at_home > 30` had a
  worst observed value of 45; it is now `> 20`.
- **`GradientStrategy::parse` panicked on an unknown name.** It returned
  `Self` and `panic!`ed, so a caller-supplied string could abort the process.
  It now returns `Option<Self>` and the REPL uses it instead of keeping a
  second name table.
- **`GradientOptions` could not express a shot budget.** `CircuitProfile.shots`
  existed but no public path set it, so `Auto`'s sampled branch was unreachable
  and the doc comment claimed otherwise. `GradientOptions::shots` now feeds the
  profile; the gradient stays exact, and the option only tells `Auto` that the
  caller intends to sample.
- **CI test time.** The subscore variance test ran 1000 observations of a
  4-qubit, 2-layer objective, 297 s of a 308 s binary. It now uses a 2-qubit,
  1-layer objective with fewer shots per reading: 17 s, with the whole subscore
  suite at 18 s instead of 308 s.

## [0.2.8] - 2026-11-15
### Added
- Example-driven crate documentation: the docs.rs landing page now walks
  through the Bell state, circuit construction, seeded sampling, QEC
  verification, exact-rational algebra, Pauli sums, QASM round-trips, and
  cost-aware optimization, each as a runnable doctest.
- README "Library demo" section with copy-paste Rust snippets and their
  real outputs.


## [0.2.7] - 2026-11-15
### Added
- Python wheel smoke test (`python/smoke_test.py`): imports, Bell-state
  sampling, and rotated surface-code construction, verified against a real
  maturin-built wheel.
- CI `feature-compile` matrix: clippy under `--no-default-features` for
  `llvm`, `python`, `rayon`, `ibm`, `ionq`, `rigetti`.
- `qec` module split into `qec/{mod, codes, gf2, surface, mwpm}` submodules
  (public API unchanged via re-exports).
- `extract_logicals` (GF(2) nullspace + symplectic pairing) computing logical
  operator bases at runtime.
- CAS: `ScalarExpr::eval_complex`/`eval_f64`, `solve_linear`, `solve_quadratic`,
  `solve`, `factor_diff_squares`, `factor_quadratic`, `factor`, `degree`,
  `leading_coefficient`, `content`, `primitive_part`, `is_linear`,
  `is_quadratic`, `is_constant`, `collect_symbols`, `compose`,
  `integrate`, `taylor_series`, `sinh`/`cosh`/`tan`.
- Property-based CAS tests (`tests/proptest_cas.rs`) and CAS integration tests
  (`tests/cas_integration.rs`).


### Changed
- **Breaking**: `ClusterState::gflow_exists` renamed to
  `gflow_necessary_condition`; it checks a necessary condition only (every
  interior vertex has a future neighbour), NOT full Danos-Kashefi gflow.
- **Breaking**: `QecCode::recovery` key type is now `HashMap<u64, Circuit>`
  (was `u32`, which overflowed for surface codes with >32 stabilizers).
- `surface_code_planar` now reports `n_logical` honestly: it is a
  face-stabilizer-only construction and encodes 2d-1 logical qubits, not one;
  its logical operators are computed via `extract_logicals` and verified to
  commute with all stabilizers and anticommute in pairs. See NUMERICS.md.
- `REPL`: session state and command dispatch moved from `src/bin/qf.rs` to
  `src/repl/{state, help}.rs`; the `qf` binary is now just `main()`.
- Python `__init__.py` aliases the extension's `Py*`-prefixed pyclasses to
  clean names and no longer imports nonexistent `quantumforge_core` /
  `quantumforge_cuda` / `quantumforge_llvm` modules (there are no such
  packages; CUDA/LLVM are compile-time cargo features of one module).


### Fixed
- `surface_code_rotated(3)` logical operators were previously declared as
  top-row X / left-column Z, which do NOT commute with the stabilizers; they
  are now a verified anticommuting pair (found by exhaustive search).
- QASM user-defined gates: parameters were mis-parsed as qargs; trailing
  semicolons broke qubit references.
- MBQC `gflow_exists` (now `gflow_necessary_condition`): replaced exponential
  subset search with a linear-time check.
- Python bindings compiled with dead-code and deprecation warnings under
  `--features python`; `parse_qasm_py` was defined but never registered.


## [0.2.6] - 2026-11-10
### Added
- `Rational::as_f64` and `ExactComplex::as_complex64` lossy floating-point
  approximations for overflow-prone exact arithmetic.
- Linear-time necessary-condition check in `ClusterState::gflow_exists`.


### Changed
- QASM user-defined gate definitions now parse parameters vs qargs correctly.
- QASM qubit references tolerate trailing semicolons.
- MBQC `gflow_exists` no longer brute-forces subsets (was exponential).


### Fixed
- Version metadata synchronized across `Cargo.toml`, `pyproject.toml`,
  `API_STABILITY.md`, and `CHANGELOG.md` (all 0.2.6).


## [0.2.3] - 2026-10-30
### Added
- HHL quantum simulation for general NxN matrices
- Shor quantum period finding
- T-gate minimization and Clifford analysis
- Hardware-aware routing (linear/grid topologies)
- MPS reconstruction from exact diagonalization ground states
- GPU sparse Lanczos (generic for any PauliSum)
- 2D/3D spin models (Ising, Heisenberg)
- Entanglement entropy computation
- Circuit visualization (ASCII + SVG)
- Surface codes with MWPM decoder


### Fixed
- TEBD imaginary-time evolution
- QEC syndrome decoding
- Surface code stabilizer commutation
