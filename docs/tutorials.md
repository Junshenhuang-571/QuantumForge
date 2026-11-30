# Runnable tutorials

These are small Python scripts, not notebooks, so they can be checked in CI and
run from a clean wheel install. Each prints deterministic output.

## Quantum kernel classification

```
python examples/python/quantum_kernel_tutorial.py
```

Builds an angle-kernel matrix, repairs it with PSD clipping, fits a ridge model
and prints predictions. See [Quantum Kernels](wiki/Quantum-Kernels.md).
A notebook version is in `examples/python/quantum_kernel_tutorial.ipynb`.

## Quantum reservoir time series

```
python examples/python/quantum_reservoir_tutorial.py
```

Runs a seeded fixed reservoir, discards washout steps, fits a ridge readout and
prints the training RMSE. See [Quantum Reservoir](wiki/Quantum-Reservoir.md).

## External integral adapter

```
python examples/python/integral_adapter_tutorial.py
```

Round-trips integral arrays through `electron_integrals_from_arrays` and the
Hamiltonian builder. See the [QC-Devs proposal](qcdevs-integration-proposal.md).

## Optimizer QASM round-trip

```
python examples/python/optimizer_roundtrip_tutorial.py
```

Parses QASM, returns a new optimized circuit, and compares exported gate lines
without mutating the input. See the [Python API](../python/API.md).

All three were executed against the rebuilt 0.2.10 wheel. They are meant for
onboarding, not as performance or quantum-advantage demonstrations.
