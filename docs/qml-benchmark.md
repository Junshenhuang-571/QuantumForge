# QML benchmark artifact

Artifact: [`docs/artifacts/qml-benchmark.json`](artifacts/qml-benchmark.json)
· Generator: `tools/benchmark_qml.py` · Design: [`docs/research/qml-advanced-design.md`](research/qml-advanced-design.md)

This is an honest measurement, not a quantum-advantage claim. Both datasets are
synthetic and small. The point is to show that QuantumForge reports the
conditions and the negative results alongside the positive ones.

## Reproduce

Install the wheel, then run:

```
python tools/benchmark_qml.py --output docs/artifacts/qml-benchmark.json
```

The script writes a git SHA, Python/platform information, seed, shots,
regularization, elapsed wall time, a `failures` array, and one
`ExperimentReport` per experiment.

## Measured on commit 22729ae

| Experiment | QuantumForge | Classical baseline | Interpretation |
| --- | --- | --- | --- |
| Angle-kernel classification, exact | accuracy 0.9167 | RBF ridge 0.9167 | Tie on this toy task |
| Angle-kernel classification, 1024 shots | accuracy 0.5833 | RBF ridge 0.9167 | Sampling hurt; PSD repair was applied and disclosed |
| Reservoir next-step sine prediction | RMSE 0.6971 | lag-feature ridge RMSE 0.0690 | The classical baseline wins clearly |
| Reservoir NARMA-10 prediction | RMSE 0.1344 | lag-feature ridge RMSE 0.0105 | The classical baseline wins clearly |

The NARMA inputs are scaled by 0.2 so the recurrence stays bounded; this is part of the reported config.

The sampled-kernel run took about 19.7 seconds locally because each of the
24×24 kernel entries is estimated from shots. That cost is part of the
artifact; it is not hidden.

## What this does and does not establish

It establishes that the Rust and Python surfaces can run an end-to-end
experiment with fixed seeds and produce a machine-readable result. It does not
establish any advantage over classical kernels or reservoirs. A future version
should add real datasets and repeated trials before anyone draws a
performance conclusion.
