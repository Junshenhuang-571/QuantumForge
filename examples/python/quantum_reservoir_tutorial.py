"""Deterministic quantum-reservoir time-series features and readout."""

import math

import quantumforge as qf

series = [math.sin(0.2 * t) for t in range(30)]
rows = [[series[t], series[t - 1]] for t in range(1, 29)]
targets = [series[t + 1] for t in range(1, 29)]

reservoir = qf.QuantumReservoir(qubits=2, seed=7, washout=3, layers=2)
features = reservoir.run(rows)
fitted_targets = targets[3:]
readout = qf.RidgeReadout.fit(features, fitted_targets, 1e-6)
predictions = readout.predict(features)

error = math.sqrt(
    sum((p - t) ** 2 for p, t in zip(predictions, fitted_targets)) / len(fitted_targets)
)
print("feature width:", reservoir.feature_count)
print("retained steps:", len(features))
print("first prediction:", round(predictions[0], 6))
print("training RMSE:", round(error, 6))
