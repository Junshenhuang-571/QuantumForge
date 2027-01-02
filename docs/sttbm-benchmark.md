# STTBM quantum-AI benchmark

Artifact: [`docs/artifacts/sttbm-benchmark.json`](artifacts/sttbm-benchmark.json)
· Generator: `examples/bench_quantum_ai_sttbm.rs` · Design: [`docs/research/trainable-quantum-ai-frameworks.md`](research/trainable-quantum-ai-frameworks.md)
· Implementation: [`src/sttbm.rs`](../src/sttbm.rs)

This is a small synthetic measurement of the Sweep-Trained Tensor-Train Born
Machine (STTBM) prototype against classical density baselines. Lower held-out
negative log-likelihood (NLL, in nats per sample) is better. It is not a claim
of quantum advantage.

## Reproduce

```bash
cargo run --release --example bench_quantum_ai_sttbm -- docs/artifacts/sttbm-benchmark.json
```

## Setup

- Dataset: the periodic 8-bit Ising ring, `p(x) proportional to
  exp(beta * sum_i s_i s_{i+1})` with `s_i = 2 x_i - 1` and `beta = 1.0`.
  1024 training samples and 1024 held-out samples are drawn from the exact
  distribution with seed `2027`.
- STTBM: MPS with bond dimension `chi = 2`, 6 sweep cycles (each cycle is one
  left-to-right pass and one right-to-left pass), local regularization `1e-6`,
  Laplace smoothing `0.05` on the state counts, seeded initial cores. Each local
  update solves a two-site linear least-squares problem for the smoothed
  square-root amplitudes, splits it with an SVD, and truncates to `chi`.
  `parameter_count` counts real scalar parameters (two per complex core entry):
  112.
- Classical bigram (first-order Markov chain): Laplace smoothing `1.0`, counted
  in one pass, 15 parameters (the initial Bernoulli probability plus two
  transition probabilities for each of the 7 steps).
- Classical RBM: 8 visible and 4 hidden binary units, exact full-space gradient
  steps (the 256 states are enumerated), 200 epochs, learning rate `0.1`, L2
  `1e-4`, 44 parameters.
- Classical MLP energy model: 8 inputs, 8 tanh hidden units, one scalar output
  energy, softmax over all 256 states, exact full-batch gradient descent for
  1000 epochs, learning rate `0.5`, L2 `1e-4`, 81 parameters.
- Wall time is the median of 5 runs and includes training and held-out scoring.
  Parameter counts and held-out scores are from the same runs.

## Measured results

| Model | Parameters | Held-out NLL (nats) | Wall time (ms) |
| --- | ---: | ---: | ---: |
| STTBM (MPS, `chi = 2`) | 112 | 2.8201 | 1.1031 |
| Classical bigram | 15 | 2.7541 | 0.0422 |
| Classical RBM | 44 | 4.8369 | 25.5731 |
| Classical MLP energy | 81 | 2.5932 | 131.4074 |

Reference points: the exact generating distribution scores 2.5289 nats on the
held-out set, and a uniform distribution scores 5.5452 nats.

## Interpretation

The speed result is negative. The classical bigram model reaches a slightly
better held-out NLL than STTBM with about one eighth of the parameters, and it
is about 26 times faster on wall time. STTBM does learn the chain structure
well (2.82 against the 2.53 exact reference and the 5.55 uniform reference),
but its local sweeps cost more than simple counting, and its bond dimension is
larger than the 15-parameter Markov model needs. Sweep-local environment tables
and a prefix amplitude table made the first STTBM prototype about 10 times
faster (11.06 ms to 1.10 ms) with the same held-out NLL. The GPU path in
[`docs/quantum-ai-gpu.md`](quantum-ai-gpu.md) has both scoring and a full
`fit_gpu` sweep trainer. With cores and targets kept resident on the device and
the local normal matrix formed inside the row kernel, `fit_gpu` beats the CPU
on full fit plus scoring from 16 sites up (about 1.7x to 3.7x faster at 16 to
20 sites) with the same held-out NLL. The CPU path still wins at 8 and 12 sites,
and both paths are about equal at 14 sites.

The MLP energy model gets the best held-out NLL in this run, at the cost of
more wall time than STTBM. The RBM is worse than STTBM and slower here because
its fixed 200-step training budget was not enough for this task. These
baselines were not tuned.

STTBM's local update fits the square-root smoothed empirical probabilities with
a regularized linear solve. It does not directly optimize NLL, so a gap to the
best density model is expected. On this small chain the model fits in a few
sweeps and stays close to the classical bigram, but the classical baseline wins
on both speed and likelihood.

Limits: one small synthetic dataset, one split, one seed, one bond dimension,
and fixed baseline budgets. STTBM enumerates all `2^n` states to normalize, so
the cost grows exponentially with the number of input bits.
