# MFEL quantum-AI benchmark

Artifact: [`docs/artifacts/mfel-benchmark.json`](artifacts/mfel-benchmark.json)
· Generator: `examples/bench_quantum_ai_mfel.rs` · Design: [`docs/research/trainable-quantum-ai-frameworks.md`](research/trainable-quantum-ai-frameworks.md)
· Implementation: [`src/mfel.rs`](../src/mfel.rs)

This is a small synthetic measurement of the Measurement-Feedback Echo Learner
(MFEL) prototype against a classical echo-state network (ESN). Lower held-out
RMSE is better. It is not a claim of quantum advantage.

## Reproduce

```bash
cargo run --release --example bench_quantum_ai_mfel -- docs/artifacts/mfel-benchmark.json
```

## Setup

- Dataset: a NARMA-5 series,
  `y_t = 0.3 y_{t-1} + 0.05 y_{t-1} sum_{i=1..5} y_{t-i}
  + 1.5 u_{t-5} u_t + 0.1`, with `u_t` uniform in `[0, 0.2]`. The series uses
  100 burn-in steps, then 400 training steps and 100 held-out steps, with seed
  `2027`.
- MFEL: 4 qubits, 16 parallel measurement shots per time step, 2 fixed CNOT
  layers, input rotation scale `5.0`, washout `20`, feedback eligibility-trace
  learning rate `0.01` and decay `0.9`. The readout uses online recursive least
  squares with regularization `1e-3` and forgetting factor `1.0`. It has 21
  trained parameters: 16 feedback gains and 5 readout weights (bias plus 4
  measured-bit means). Fixed gate angles and input weights are not trained.
- Classical ESN: 16 tanh nodes, fixed random recurrent matrix with spectral
  radius `0.9`, leak rate `0.5`, input scale `5.0`, washout `20`, and the same
  online RLS readout. It has 17 trained parameters (bias plus 16 state weights).
  The fixed recurrent and input weights are not counted.
- Fixed quantum reservoir (`qrc` module): 4 qubits, 2 fixed CZ layers, Z and
  pairwise `Z_i Z_j` features (10 features plus a bias), input scale `5.0`, and
  an offline ridge readout with regularization `1e-3`. It has 11 trained
  parameters. Its features are exact expectation values, not sampled shots.
- Each model performs one pass over the training segment. Wall time is the
  median of 5 runs and includes training and held-out scoring.

## Measured results

| Model | Parameters | Held-out RMSE | Wall time (ms) |
| --- | ---: | ---: | ---: |
| MFEL (quantum trajectories) | 21 | 0.016531 | 6.5586 |
| Classical ESN | 17 | 0.008690 | 0.3508 |
| Fixed quantum reservoir + ridge | 11 | 0.016697 | 0.9629 |

Reference: predicting the training mean gives held-out RMSE `0.016574`.

## Interpretation

The speed result is negative. The classical ESN reaches about half the held-out
RMSE of MFEL with fewer trained parameters, and it is about 19 times faster on
wall time. MFEL is only slightly better than the train-mean baseline (`0.016531`
against `0.016574`), so it extracts very little predictive signal from this
short NARMA series. The fixed quantum reservoir with offline ridge readout is
not better than the train-mean baseline. Applying gates directly to each shot
state and removing the per-shot circuit build and state clone made the first
prototype about 136 times faster (894.7 ms to 6.56 ms) with the same features
and error. The GPU path in [`docs/quantum-ai-gpu.md`](quantum-ai-gpu.md) is
slower at this small size but faster at 8 qubits and 64 shots.

The likely reasons are visible in the setup. Each MFEL step measures every
qubit, so the coherent state collapses and only the sampled bit pattern carries
memory to the next step. Sixteen shots per step limit the precision of the
measured features, and the feedback gains use a heuristic eligibility-trace
rule rather than an exact gradient. The NARMA-5 input term is also small:
`u_t` is at most `0.2`, so the train-mean predictor is already strong. The
prototype passes a simple sine-series check in its unit tests, but on this
benchmark the classical baseline wins clearly.

The design's other baselines (GRU and a fully tuned ESN) are not part of this
first table. The result does not show an advantage for measurement feedback.

Limits: one small synthetic dataset, one split, one seed, one MFEL register
size and shot count, and fixed baseline budgets. The exact CPU simulation cost
grows as `shots * 2^n` per time step. Shot noise and feedback latency are part
of the measured result.
