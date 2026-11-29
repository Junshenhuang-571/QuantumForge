# Fair, reproducible compiler/optimizer benchmarking: observations from mature open-source quantum projects

## Scope

This is a research-only survey of primary sources on how open-source quantum projects benchmark circuit optimizers and transpilers. Sources were retrieved on 2026-11-29 from project GitHub repositories, project documentation, and preprint/journal HTML/PDF. The questions addressed are: (a) which circuit corpora are chosen and why, (b) how topology, gate set, objective, and seed are held constant, (c) which metrics are reported, (d) how failures are handled and results published as machine-readable artifacts, and (e) which pitfalls the sources themselves document.

Provenance note: most claims below come from full-text page extractions. A small number of claims are explicitly marked "(search-result snippet)" because the full page could not be fetched during this session; those claims are limited to the literal text of the search result. No claim about a source's contents is made beyond what was actually retrieved.

Retrieval notes for snippet-only or blocked sources: the Benchpress repository listing shows a `benchpress/` package, a `default.conf`, and per-SDK requirements files.[2]
The ar5iv mirror of the MQT Bench paper exposed its abstract in search results but timed out on full-text extraction.[4]
The MQT Bench web page states "around 70,000 benchmark circuits ranging from 2 up to 130 qubits on four abstraction levels".[5]
The project PDF states the same four core traits in its abstract.[6]
The BQSKit `Benchmark-Scripts` README describes scripts that collect benchmark data and plot the results.[8]
The aqora page mirrors the Benchpress paper abstract.[9]
The ar5iv Arline mirror describes comparing compilers on gate counts, circuit depth, a hardware-dependent cost function, and compiler run time.[11]
A direct raw fetch of Benchpress's `default.conf` was blocked by the retrieval tool.[23]

The projects studied are Qiskit Benchpress, MQT Bench, the Qiskit transpiler documentation and an open Qiskit issue, t|ket⟩/pytket, Arline Benchmarks, Superstaq/SupermarQ, and a lightweight local-style harness (`microbench.py`). CUDA-Q is covered only as a documented exclusion case.

## Per-project findings

### Qiskit Benchpress

Benchpress is an open-source benchmark suite and execution framework covering circuit creation, manipulation, and transpilation/optimization; the published run comprises 1,066 tests per SDK, with circuits up to 930 qubits and O(10^6) two-qubit gates.[1][3]
The framework uses notional test classes called "workouts": abstract methods decorated to be skipped by default, which each SDK must override in its own "gym" directory; unimplemented tests remain SKIPPED and thereby measure the breadth of SDK functionality.[1][3]
Qiskit is used throughout the infrastructure for OpenQASM import/export and for reference implementations of abstract coupling maps, so that a uniform test environment can be consumed by otherwise dissimilar SDKs.[3]

**Corpus and rationale.** Device-transpilation tests use 100-qubit families including Quantum Volume, QFT, Bernstein–Vazirani, random Clifford, Heisenberg Hamiltonians on a square lattice, QAOA over random Barabási–Albert graphs, and a parameterized ansatz; the ansatz appears at 100 qubits (exactly embeddable on heavy-hex, hence an ideal answer exists) and 89 qubits (not embeddable).[3]
Synthesis stress comes from 100 abstract Hamiltonian-evolution circuits from HamLib (2–930 qubits) and the Feynman circuit collection (up to 768 qubits); abstract-transpilation tests reuse the Hamiltonian circuits and add QASMBench circuits up to 433 qubits.[3]
The 100-qubit construction tests were chosen to give sufficient complexity for faithful timing while staying within present-day device qubit counts.[3]
HamLib Hamiltonian selection was random but deliberately biased toward the distribution of qubit counts and Pauli-term counts prevalent in HamLib, capped at 1092 qubits and 10,000 Pauli terms, and biased toward "unique" Hamiltonians by discouraging multiple encodings of the same Hamiltonian; the final 100 comprise 35 chemistry, 35 condensed-matter, 15 discrete-optimization, and 15 binary-optimization instances.[3]

**Constants.** Device tests target `FakeTorino`, a 133-qubit Heron snapshot with calibration data for noise-aware compilation; abstract tests use the rustworkx topologies all-to-all, square, heavy-hex, and linear, with the basis set fixed to `['sx','x','rz','cz']`.[3]
Multiple topologies may vary within a run but the basis gates are fixed throughout, an explicit choice because the reported quantities are the number and depth of two-qubit gates and the basis set is judged to have less impact than topology.[3]
SDK-specific settings live in `default.conf`; the study deliberately uses each SDK's predefined optimization pipeline (Tket 2, BQSKit 1, Qiskit 2, QTS 2, Staq 2) to measure what a typical user sees and to avoid bias from bespoke pipelines built by authors less familiar with a given SDK.[3]
A 3,600-second per-test timeout is enforced in subprocesses, and `pytest.ini` reduces the usual minimum of five benchmark executions to one to keep runtimes manageable.[3]

**Metrics.** The core metrics are two-qubit gate count, two-qubit gate depth, and transpilation runtime; additionally recorded are input qubit count, QASM load time where applicable, and the number and type of output operations, with any JSON-serializable metric admissible.[3]
Optional memory profiling via Memray is supported but noted to carry substantial overhead, making it useful only for small targeted sets.[3]
Aggregate results are presented as geometric mean and median normalized to the Qiskit baseline, with an explicit methodological citation to Fleming and Wallace's "How not to lie with statistics".[3]

**Failures and artifacts.** Test outcomes use pytest categories with defined meanings: PASSED, SKIPPED (missing functionality or constraint violation, the default for workouts), FAILED (functionality present but failed or exceeded the time limit), and XFAIL (irrecoverable failure such as out-of-memory).[1][3]
Tests that time out are automatically appended to `skipfile.txt` so repeated evaluations do not re-pay their cost.[3]
In the published run, 2,222 device tests were universally skipped for exceeding the target device; Staq, being OpenQASM-only, could run only the 551 tests without a synthesis step; Qiskit was the only SDK passing all 1,032 transpilation tests, with BQSKit failing 200 (19%), QTS 19 (2%), Staq 2 (0.3%), and Tket 86 (8%).[3]
Timing uses a modified `pytest-benchmark`, which writes JSON including full system information, and results are saved with `--benchmark-save` into `.benchmarks`; the published dataset lives in the `published_results` directory of the `1.0` branch, with further historical results on a `previous_results` branch.[1][3]

**Documented pitfalls.** The `skipfile` is machine-specific and can mask performance improvements when reused across SDK versions.[3]
Because SABRE routing is stochastic, two-qubit count and depth vary between transpilations of the same circuit; the paper states that single-test comparisons can be strongly affected and that fluctuations approximately average out only over large collections, a claim the authors checked by running multiple instances.[3]
Most failures were timeouts, but other reported modes were QASM parsing in BQSKit, IO service errors in QTS, C++ errors in Tket, and circuit-validation failures in Staq where the output did not match the target topology.[3]
SDK-specific caveats: BQSKit needs `max_synthesis_size` set by parsing the input because its error message omits the required value, and it assumes symmetric coupling maps so a directional gate such as ECR would fail validation; QTS's own default timeout is below the harness timeout and must be overridden; Tket's OpenQASM importer requires the classical register width to be specified for registers above 32 bits, handled by a `maxwidth` config value of 500; Staq cannot emit the target basis (only U/CNOT), so only structural validation is applied and two-qubit metrics are counted on CNOTs, valid because CZ differs only by single-qubit rotations.[3]
Most notably, Staq optimization level 3 applies a `-c` CNOT-optimization pass whose output violates the target entangling topology and fails structural validation, which is why level 2 was used.[3]
A topology-confounding observation is explicit: Tket's two-qubit depth gains are largest on all-to-all coupling and attributed to synthesis, diminishing as connectivity falls and routing dominates, whereas QTS gains are isolated to routing and concentrate on heavy-hex because its routing policy was trained there.[3]

### MQT Bench

MQT Bench is a circuit-corpus generator explicitly motivated by the absence of consensus on which benchmarks to run: the paper notes that a benchmark named "grover" may realize a different oracle in different suites, which weakens comparability, reproducibility, and transparency.[21]
Its four stated traits are cross-level coverage, accessibility, broad algorithm selection, and extendability.[21]

**Corpus and rationale.** More than 70,000 circuits spanning 2–130 qubits are provided at four abstraction levels derived from OpenQASM 3.0: algorithmic, target-independent, target-dependent native gates, and target-dependent mapped.[21]
The corpus ranges from building blocks (QFT, GHZ) to applications (Grover, Shor, Deutsch–Jozsa, amplitude estimation, graph-state preparation, QAOA, QPE, quantum walk, random circuits, W-state, VQE, and three VQA ansätze with randomly initialized parameters), plus application categories covering travelling-salesman and vehicle routing, QNN, portfolio optimization and option pricing, and ground-state estimation.[21]
A stated design goal is generalizability through breadth across qubit counts, depth, and application domain, while keeping algorithms, gate sets, and architectures pluggable.[21]

**Constants and provenance.** At the native-gate level the user selects the gate set, compiler, and compiler settings; at the mapped level the target device is additionally selected.[21]
Version 1.0.0 covers two compilers, five native gate sets, and seven devices from 8 to 127 qubits; native sets include IBM, Rigetti, and Oxford Quantum Circuits superconducting sets and IonQ and Quantinuum ion-trap sets.[21]
Each generated file carries its relevant configuration in short form in the filename and in detail inside the file, and every benchmark can be regenerated on demand from the Python package or the local web interface, which is also distributed with the package.[21]

**Metrics, failures, and artifacts.** The evaluation section characterizes the generated corpus rather than ranking compilers: it reports distributions over qubit count, device, gate set, and six normalized circuit-feature values (Program Communication, Critical Depth, Entanglement Ratio, Liveness, Parallelism, and the share of multi-qubit gates), the first five borrowed from SupermarQ.[21]
Generation failures show up as missing artifacts: the relative frequency of benchmarks falls with qubit count because fewer devices are available and the per-file generation-time limit is exceeded more often, and TKET generation is generally slower than Qiskit's, producing fewer mapped-level benchmarks.[21]
The repository is MIT-licensed and actively released (2.4.0 in November 2026), with the app hosted at mqt-bench.app.[7]

### Qiskit transpiler defaults and optimization-level behavior

IBM's transpiler documentation states that "optimization level 3 is not always guaranteed to produce the best results" and that Qiskit defaults to optimization level 2 (search-result snippet; full page not retrieved).[24]
A Qiskit GitHub issue is titled "Optimization_level=3 misses a perfect (zero-swap) layout that VF2Layout finds on its own" and its description says level 3 should find that layout and produce roughly 205 two-qubit gates with no routing (search-result snippet; issue body not retrieved).[25]
Together with Benchpress's explicit finding that a compiler-specific optimization flag can break output validity, these are the primary-source touches for the "higher optimization level is not automatically better" and SWAP/layout-confounding concerns.[3][24][25]

### t|ket⟩ / pytket

The t|ket⟩ paper defines end-to-end compilation as taking an OpenQASM circuit and emitting an equivalent, optimized circuit satisfying the device constraints (routed and rebased), explicitly excluding high-level algorithm design and pulse optimization.[14]

**Corpus and rationale.** Three test sets of at most 10^4 initial gates are used; the cap is justified because larger circuits are orders of magnitude beyond near-term devices and Qiskit/Quilc already take minutes per circuit there.[14]
The IBM set comes from the Qiskit Developer Challenge and was chosen because it is not amenable to peephole optimization, isolating routing, although the authors warn that its |0>^n-to-basis-state construction could be circumvented by state-preparation optimizations.[14]
The UCCSD set consists of VQE circuits for molecular ground states from Qiskit Aqua, chosen because they are both optimization- and routing-heavy and representative of proposed NISQ algorithms.[14]
The Product Formula set contains Hamiltonian-simulation circuits in Quipper ASCII, included both before and after prior optimization because they still need mapping; the authors had to raise small rotation angles above Qiskit's 10^-5 identity cutoff, otherwise the circuits became nearly trivial.[14]
The full collated set and scripts are published in the `CQCL/tket_benchmarking` repository.[14][15]

**Constants and metrics.** Four architectures are compared: fully connected (no routing), IBM Rochester 53-qubit, Google Sycamore 53-qubit, and Rigetti Aspen 16-qubit with circuits above 16 qubits discarded.[14]
Default passes are Qiskit optimization level 3, Quilc, and tket's "FullPass" (FullPeepholeOptimise, default mapping, SynthesiseIBM, rebase), with a chemistry-specific "PauliSimp + FullPass" variant for UCCSD; versions are pinned to tket 0.4.1, Quilc 1.16.3, and Qiskit Terra 0.12.0 on a specified 2.3 GHz i5 / 8 GB macOS machine.[14]
The figures of merit are two-qubit gate count and depth, justified by two-qubit gates having roughly an order of magnitude higher error rates, and results are shown as multiplicative overhead (output/input ratio) rather than only raw counts.[14]
To prevent the native basis from confounding the comparison, the authors discount the CX↔CZ conversion because it needs only Hadamards, so two-qubit count becomes independent of the final basis and the architecture comparison isolates connectivity; for Aspen, CZ and XY/iSWAP are weighted equally as they have similar fidelities.[14]

A related routing paper reports an architecture-agnostic routing method evaluated on a 16-qubit ibmqx5 2×8 grid with two-qubit gate depth and count as figures of merit, and notes comparison against published Zulehner et al. data that used total gate count and depth instead.[10]
A t|ket⟩ optimization overview likewise uses total depth and two-qubit gate count as proxies for error rate and reports an average 54.5% reduction in ∧X count (versus 21.3% for Qiskit and 16.3% for PyZX) and 57.7% reduction in two-qubit depth (versus 21.8% and 30.8%) on a molecular VQE benchmark set.[13]

### Arline Benchmarks (Automated Benchmarking Platform for Quantum Compilers)

Arline Benchmarks is an open-source cross-benchmarking platform configured by a jsonnet file with three components: target circuits, hardware, and compilation pipelines; hardware is defined by gate set, qubit count, and connectivity, with presets for IonQ, Rigetti, IBM, and Google.[22]
Targets are either OpenQASM algorithm circuits or random circuits generated from a specified gate set and per-gate probabilities, with two-qubit gate density ρ(CX), uniform control/target sampling, Haar angles for U3, and uniform angles for single-angle rotations.[22]

**Corpus and rationale.** Structured targets comprise seven UCCSD VQE circuits (4–12 qubits), ten Trotterized transverse-field-Ising circuits (16 qubits), two option-pricing amplitude-amplification circuits (11 qubits), and four Grover circuits (9–15 qubits); small two- and three-qubit random circuits are also used as "warmup" tests with exact theoretical references, namely the KAK optimum of 3 CX, 8 U3, and depth 7 for SU(4), and a lower bound of 14 CX for a generic three-qubit unitary.[22]
Random-circuit compression behavior is explicitly shown to depend on gate set and two-qubit density.[22]

**Constants and metrics.** Every pipeline's final output is rebased to the target hardware native gate set before comparison, which the paper calls necessary for a fair comparison.[22]
Metrics include a compression factor CF = metric(stage_in)/metric(stage_out) for gate count and gate depth, with CF<1 indicating that optimization increased the circuit, and a hardware cost function C = −D log K − Σ log F^(1q) − Σ log F^(2q), the negative logarithm of an IBM-style product K^D·ΠF, where K is a depth-penalty factor chosen between the single- and two-qubit gate fidelities; readout error is deliberately excluded because it is identical before and after optimization.[22]
Routing is measured by CX-count and depth overhead over random k-regular graphs and real coupling graphs, and the authors note that the CX overhead metric is insensitive to coupling-graph directionality because of the H·CX·H identity.[22]

**Verification, failures, and artifacts.** Equivalence checking is treated explicitly: unitary fidelity F(U,V) is exact but unscalable, some passes preserve only the measurement distribution (the example given is Qiskit's RemoveDiagonalBeforeMeasurements), so a classical fidelity over bitstring distributions is used for N≲15 and must account for the logical-to-physical qubit permutation introduced by routing; scalable DAG-based checking is available through QCEC integration, but Haar-random continuous-gate circuits remain hard to verify.[22]
A concrete failure appears in the pipeline table: Cirq's GreedyRouting timed out on some instances and was replaced by Qiskit's Transpile for those cases.[22]
Outputs are a PDF report, input/output QASM per compilation stage, a CSV of raw per-stage metrics, and LaTeX/PDF sources.[22]
The paper warns that single-qubit and two-qubit compression ratios depend on the input and output gate sets, that single-qubit metrics are especially sensitive to that choice, and that rankings are meaningful only within a specific circuit class because no absolute winner could be identified for most tests.[22]

### Superstaq and SupermarQ

Superstaq is described as a platform that tailors compilation to hardware primitives; its paper reports at least 10× improvement on Bernstein–Vazirani and Qubit Coupled Cluster benchmarks versus prevailing state-of-the-art compilers, Hellinger-fidelity gains of 2.3× and 13× versus Qiskit level 3, and dynamical-decoupling gains up to 68× on a Hanoi machine relative to a Qiskit baseline (search-result snippets).[16][20]
SupermarQ is an application-oriented suite of eight OpenQASM-level benchmarks, each with a scalable circuit generator and performance metric, augmented by six hardware-agnostic feature vectors: Program Communication, Critical Depth, Entanglement Ratio, Measurement, Parallelism, and Liveness.[17][18][19]
Its stated rationale includes full-system evaluation at a shared abstraction level so that the compiler is part of the measured system; it also observes that the compiler's qubit mapping and resulting SWAP insertions significantly affect performance and that calibration drift adds time variation.[17][18]
SupermarQ is executed through SuperstaQ's "write-once-target-all" toolflow, which submits one OpenQASM specification to multiple backends.[17][18]

### CUDA-Q as a documented exclusion

Benchpress's authors state that CUDA-Q was not included because its feature set at test time was insufficient: depth and operation counts could not be computed without executing a circuit, several manipulations were unclear, and no predefined general-purpose compilation workflow existed.[3]

### A lightweight local-style harness: microbench.py

`microbench.py` is a roughly 200-line single-file harness with six generated circuits of 3–8 qubits (ripple-carry adder, QFT, 3-qubit Grover, hardware-efficient ansatz, a depth-15 random Clifford with seed 123, and modular multiplication), chosen for algorithmic diversity, scaling exposure, multi-controlled gates, and a mix of structured and randomized circuits.[12]
It records post-routing depth, post-routing two-qubit gate count, wall-clock compile time, and peak resident memory via `tracemalloc`, and emits a CSV plus a summary JSON from a single command.[12]
Each compiler was restricted to one CPU thread, Qiskit was set to optimization level 3, each circuit/compiler pair was executed five times with the median reported, and missing compilers are skipped with a warning.[12]
Its reproducibility checklist lists a requirements file while noting versions are not strictly pinned, and archives code and data on Zenodo.[12]

The published source listing also documents limitations relevant to benchmark design: the `--backend` topology is described as a placeholder and passed to compilers as an unused `_topology` argument, the Cirq adapter returns the original circuit with the comment that metrics are computed on the original circuit "for simplicity", and the Braket adapter returns the original circuit after a shots-0 dry run.[12]

## Comparison table: corpus, metrics, and failure handling

| Project | Corpus choice and stated reason | Controls held constant | Reported metrics | Failures and machine-readable artifacts |
| --- | --- | --- | --- | --- |
| Qiskit Benchpress[1][3] | QV/QFT/BV/Clifford/ansatz, Feynman, HamLib Hamiltonians (2–930 q), QASMBench; selected for scale, synthesis stress, and biased representativeness of HamLib | Fixed basis `sx,x,rz,cz`; four abstract topologies plus `FakeTorino`; preset optimization levels; 1 h subprocess timeout; one run per test | 2Q gate count, 2Q depth, compile time; also input qubits, QASM load time, output op counts; optional Memray | PASSED/SKIPPED/FAILED/XFAIL; timed-out tests written to `skipfile.txt`; JSON with full system info via modified pytest-benchmark; results on the `1.0` branch and historical results branch |
| MQT Bench[21][7] | 70k+ circuits across 15+ algorithms and VQA application families, four abstraction levels; breadth for generalizability and cross-level comparability | Selectable gate set, compiler+settings, and device; metadata encoded in filename and file | Corpus-distribution statistics and six normalized circuit features; no compiler-quality ranking in the paper | Generation timeouts yield fewer files at high qubit counts and for TKET; on-demand regeneration from Python package/web app; MIT-licensed repo with releases |
| t|ket⟩ / pytket[14][15] | IBM challenge set (routing-focused), UCCSD VQE (optimization+routing), Product Formula (Hamiltonian simulation); ≤10^4 gates to keep runtimes tractable | Four fixed architectures; pinned compiler versions and machine; CX↔CZ conversion discounted via Hadamards; chemistry-specific pass isolated | 2Q gate count and depth as error proxies; multiplicative overhead over input | Circuits >16 q discarded for Aspen; small angles had to be raised above Qiskit's identity cutoff; full dataset and scripts published in `CQCL/tket_benchmarking` |
| Arline Benchmarks[22] | UCCSD, TFIM Trotter, option pricing, Grover plus random circuits; two-/three-qubit random circuits checked against exact KAK/dimension bounds | All pipelines rebased to target native gate set; random circuits parameterized by gate probabilities and ρ(CX); jsonnet config of targets/hardware/pipeline | Compression factors, stage-wise counts/depth, hardware log-cost with depth penalty K, routing overhead | Cirq GreedyRouting timeouts substituted with Qiskit Transpile; equivalence via classical fidelity (N≲15) or QCEC; outputs QASM per stage, CSV, LaTeX/PDF |
| SupermarQ / Superstaq[17][18][19] | Eight application-level OpenQASM benchmarks with feature vectors; full-system evaluation at a shared abstraction level | One OpenQASM spec submitted to multiple backends via write-once-target-all | Application performance metrics; PC, CD, Ent, Mea, Par, Liv features | Calibration drift and compiler mapping/SWAP insertions called out as performance confounders |
| microbench.py[12] | Six 3–8-qubit didactic circuits; diversity, scaling, multi-controlled gates, structured vs randomized | Random Clifford seed 123; Qiskit level 3; one CPU thread; five runs with median | Depth, 2Q gates, wall time, peak RSS | Missing compilers skipped with warning; CSV + JSON output; Zenodo archive; topology flag is a placeholder and some adapters return the original circuit |

## Design lessons for a local CLI optimizer benchmark (factual observations only)

- Benchpress fixes the basis gate set for an entire run while varying topology between runs, and states that this is because its metrics are two-qubit counts and depths, for which basis choice matters less than topology.[3]
- Benchpress publishes aggregate results as geometric means and medians normalized to a baseline SDK, and cites statistical guidance on summarizing benchmark results rather than reporting a single mean.[3]
- Arline rebases every pipeline's final circuit to the target native gate set before comparing, and states that this is required for a fair comparison; it also warns that compression factors depend on the input and output gate sets, especially the single-qubit ones.[22]
- The t|ket⟩ benchmark neutralizes the CX-versus-CZ native-basis difference by discounting the Hadamard-only conversion, making its two-qubit comparison isolate architecture connectivity.[14]
- Benchpress records complete system information inside its JSON output and stores results in dedicated published branches/directories, so a result can in principle be re-associated with the machine and SDK versions that produced it.[1][3]
- Benchpress converts timeouts into FAILED statuses and auto-generates a skipfile, while documenting that this file is machine-specific and can mask later performance improvements.[3]
- Stochastic routing is documented as a per-test confounder in Benchpress: SABRE causes two-qubit count and depth to vary between runs of the same circuit, and the study relies on a large corpus plus repeated instances for the fluctuations to average out.[3]
- microbench.py fixes a random seed (123) for its Clifford circuit, fixes the optimization level (3), pins each compiler to one CPU thread, and reports the median of five runs; its authors report typical variance below 5%.[12]
- Arline computes both structural compression factors and a hardware-dependent log-cost using published gate fidelities and a depth-penalty factor chosen between one- and two-qubit fidelities, and excludes readout error because it is unchanged by optimization.[22]
- Equivalence verification has a documented cost boundary: exact unitary fidelity is exponential, distribution fidelity is limited to small qubit counts and must account for routing permutations, and DAG-based checking still struggles with unstructured random continuous-gate circuits.[22]
- Documented correctness traps include a compiler flag that produces topology-violating output at one optimization level, a compiler that assumes symmetric coupling maps and has a `max_synthesis_size` argument, a QASM importer needing explicit classical-register width above 32 bits, and a service whose default timeout is shorter than the harness timeout.[3]
- Qiskit's own documentation says optimization level 3 is not guaranteed to be best and defaults to 2, and an open Qiskit issue reports level 3 missing a zero-SWAP layout that VF2Layout finds; both are snippet-level observations only.[24][25]
- In the lightweight harness, the topology argument is a placeholder and two compiler adapters return the original circuit after a dry run, so metric collection there does not always observe a compiled output.[12]
- Rankings are reported as circuit-class- and topology-dependent: Benchpress observes TKET's synthesis-driven depth gains on all-to-all coupling versus QTS's routing-driven gains on heavy-hex, and Arline states that rankings are meaningful only within a specific circuit class.[3][22]
- MQT Bench encodes generation settings in filenames and file contents and supports on-demand regeneration, which makes the corpus itself reconstructible rather than only the results.[21]
- Benchpress deliberately uses each SDK's default/preset pipeline to measure typical-user performance, and runs each SDK's tests in an isolated environment with a check that gyms only contain tests defined by the workouts.[3]

## Sources

[1] https://github.com/Qiskit/benchpress/blob/main/README.md
[2] https://github.com/qiskit/benchpress
[3] https://arxiv.org/html/2409.08844
[4] https://ar5iv.labs.arxiv.org/html/2204.13719
[5] https://www.cda.cit.tum.de/mqtbench
[6] https://www.cda.cit.tum.de/files/eda/2022_mqtbench.pdf
[7] https://github.com/munich-quantum-toolkit/bench
[8] https://github.com/BQSKit/Benchmark-Scripts/blob/main/README.md
[9] https://aqora.io/papers/2409.08844
[10] https://arxiv.org/pdf/1902.08091
[11] https://ar5iv.labs.arxiv.org/html/2202.14025
[12] https://arxiv.org/html/2509.16205
[13] https://arxiv.org/pdf/1906.01734
[14] https://arxiv.org/pdf/2003.10611v3
[15] https://github.com/CQCL/tket_benchmarking
[16] https://arxiv.org/pdf/2309.05157
[17] https://mrmgroup.cs.princeton.edu/papers/tomesh-supermarq.pdf
[18] https://aws.amazon.com/blogs/quantum-computing/applying-classical-benchmarking-methodologies-to-create-a-principled-quantum-benchmark-suite
[19] https://superstaq.readthedocs.io/en/latest/apps/supermarq/supermarq.html
[20] https://infleqtion.com/quantum-software
[21] https://arxiv.org/html/2204.13719
[22] https://arxiv.org/html/2202.14025
[23] https://raw.githubusercontent.com/Qiskit/benchpress/main/default.conf
[24] https://quantum.cloud.ibm.com/docs/api/qiskit/transpiler
[25] https://github.com/Qiskit/qiskit/issues/17609
