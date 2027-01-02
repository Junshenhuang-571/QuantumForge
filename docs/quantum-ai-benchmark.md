# PFIC quantum-AI benchmark

Artifact: [`docs/artifacts/quantum-ai-benchmark.json`](artifacts/quantum-ai-benchmark.json)
· Generator: `examples/bench_quantum_ai.rs` · Design: [`docs/research/trainable-quantum-ai-frameworks.md`](research/trainable-quantum-ai-frameworks.md)
· Implementation: [`src/pfic.rs`](../src/pfic.rs)

This is a small synthetic measurement of the Parity-Fourier Interference
Classifier (PFIC) prototype against classical baselines. It is not a claim of
quantum advantage. Every quantum circuit is simulated on the CPU.

## Reproduce

```bash
cargo run --release --example bench_quantum_ai -- docs/artifacts/quantum-ai-benchmark.json
```

## Setup

- Dataset: all 64 six-bit strings, shuffled with seed `2027`; 48 training rows
  and 16 held-out rows. The label is the parity of bits 0, 1, 2, and 3.
- PFIC: 6-qubit fixed circuit, fixed phase angles `pi/4`, 16 selected parity
  masks (`0..15`), regularization `1e-6`, one linear solve. It has 16 trained
  weights.
- Classical parity ridge: the same 16 parity features (the 16 parity masks over
  the first four bits), the same regularization, and one linear solve.
- Random Fourier features plus logistic regression: 15 features plus a bias
  (16 parameters), 1000 full-batch steps, learning rate `0.1`, L2 `1e-4`.
- Small MLP: 6 inputs, 8 tanh hidden units, 1 output (65 parameters), 1000
  full-batch steps, learning rate `0.5`, L2 `1e-4`.
- Wall time is the median of 5 runs and includes training and held-out
  prediction. Parameter counts and accuracies are from the same runs.

## Measured results

| Model | Parameters | Held-out accuracy | Wall time (ms) |
| --- | ---: | ---: | ---: |
| PFIC (quantum circuit, ridge) | 16 | 1.0000 | 0.1838 |
| Classical parity ridge | 16 | 1.0000 | 0.0199 |
| Random Fourier features + logistic | 16 | 0.1250 | 1.4087 |
| Small MLP | 65 | 0.6875 | 11.1655 |

## Interpretation

The classical parity ridge baseline wins on wall time: it reaches the same
held-out accuracy with the same number of parameters and no circuit simulation.
PFIC is about 9 times slower on this small task, after in-place gate
application removed a full state clone from every gate. This is still a
negative result for the speed hypothesis of PFIC on this benchmark. The GPU path
is described in [`docs/quantum-ai-gpu.md`](quantum-ai-gpu.md); at 10 qubits and
512 training rows the GPU batch beat the CPU batch.

PFIC did better than the fixed-budget random-Fourier and MLP baselines on this
parity task. That is expected: the task label is a single parity term, and the
selected PFIC masks contain that term. The result does not show an advantage
over a classical model with the same parity features, because that simple
classical baseline is both exact and faster.

Limits: one small synthetic dataset, one split, one seed, and fixed baseline
budgets. The MLP and random-Fourier baselines were not tuned. A dense state on
`n` qubits needs `2^n` amplitudes, so the simulation cost grows quickly with
more input bits.
