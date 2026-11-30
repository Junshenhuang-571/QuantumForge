#!/usr/bin/env python3
"""Reproducible QML benchmark artifact.

Compares QuantumForge's quantum kernel and quantum reservoir against classical
baselines on two small, deterministic synthetic datasets. This is not a claim
of quantum advantage; it is a report of measured behaviour under a fixed seed.

Run with the built wheel installed:
    python tools/benchmark_qml.py --output docs/artifacts/qml-benchmark.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import quantumforge as qf


def solve(matrix, right):
    """Gaussian elimination with partial pivoting for small dense systems."""
    size = len(right)
    rows = [list(matrix[i]) + [right[i]] for i in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("singular linear system")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for row in range(column + 1, size):
            factor = rows[row][column] / rows[column][column]
            for k in range(column, size + 1):
                rows[row][k] -= factor * rows[column][k]
    result = [0.0] * size
    for row in range(size - 1, -1, -1):
        value = rows[row][size]
        for column in range(row + 1, size):
            value -= rows[row][column] * result[column]
        result[row] = value / rows[row][row]
    return result


def rbf_kernel(left, right, gamma):
    return [
        [
            math.exp(-gamma * sum((a - b) ** 2 for a, b in zip(x, y)))
            for y in right
        ]
        for x in left
    ]


def ridge_fit(kernel, labels, alpha):
    matrix = [
        [kernel[i][j] + (alpha if i == j else 0.0) for j in range(len(labels))]
        for i in range(len(labels))
    ]
    return solve(matrix, list(labels))


def ridge_predict(kernel, coefficients):
    return [sum(value * weight for value, weight in zip(row, coefficients)) for row in kernel]


def accuracy(scores, labels):
    hits = sum(1 for score, label in zip(scores, labels) if (1 if score >= 0 else -1) == label)
    return hits / len(labels)


def rmse(predictions, targets):
    return math.sqrt(sum((p - t) ** 2 for p, t in zip(predictions, targets)) / len(targets))


def classification_data(seed):
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(36):
        x = [rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)]
        label = 1 if x[0] * x[1] >= 0 else -1
        rows.append(x)
        labels.append(label)
    return rows[:24], labels[:24], rows[24:], labels[24:]


def series_data(seed):
    rng = random.Random(seed)
    series = [math.sin(0.2 * t) + 0.05 * rng.uniform(-1.0, 1.0) for t in range(80)]
    rows = [[series[t], series[t - 1]] for t in range(1, 79)]
    targets = [series[t + 1] for t in range(1, 79)]
    return rows, targets


def narma_data(seed, length=140):
    rng = random.Random(seed)
    u = [0.2 * rng.random() for _ in range(length)]  # scaled to keep NARMA-10 bounded
    y = [0.0] * length
    for t in range(10, length - 1):
        y[t + 1] = (
            0.3 * y[t]
            + 0.05 * y[t] * sum(y[t - 9 : t + 1])
            + 1.5 * u[t - 9] * u[t]
            + 0.1
        )
    rows = []
    targets = []
    classical = []
    for t in range(10, length - 1):
        rows.append([u[t], u[t - 1], u[t - 2]])
        targets.append(y[t + 1])
        classical.append([u[t], u[t - 1], u[t - 2], y[t]])
    return rows, targets, classical


def run_narma(seed):
    rows, targets, classical_rows = narma_data(seed)
    washout = 5
    started = time.perf_counter()
    reservoir = qf.QuantumReservoir(qubits=3, seed=seed, washout=washout, layers=2)
    features = reservoir.run(rows)
    fitted_targets = targets[washout:]
    readout = qf.RidgeReadout.fit(features, fitted_targets, 1e-6)
    quantum = rmse(readout.predict(features), fitted_targets)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    fitted_classical = classical_rows[washout:]
    gram = [
        [sum(a * b for a, b in zip(x, y)) for y in fitted_classical]
        for x in fitted_classical
    ]
    coefficients = ridge_fit(gram, fitted_targets, 1e-6)
    classical = rmse(
        [
            sum(c * sum(a * b for a, b in zip(x, y)) for c, y in zip(coefficients, fitted_classical))
            for x in fitted_classical
        ],
        fitted_targets,
    )
    return {
        "name": "quantum-reservoir-narma10-vs-lag-ridge",
        "dataset": "narma-10",
        "seed": seed,
        "shots": 0,
        "train_rows": len(features),
        "quantum_rmse": quantum,
        "classical_lag_ridge_rmse": classical,
        "elapsed_ms": round(elapsed_ms, 3),
        "provenance": provenance(
            "quantum-reservoir-narma10-vs-lag-ridge",
            seed,
            0,
            1e-6,
            len(features),
            {"qubits": "3", "washout": str(washout), "layers": "2", "input_scale": "0.2", "classical_baseline": "lag-ridge"},
        ),
    }


def provenance(name, seed, shots, alpha, records, config):
    report = qf.ExperimentReport(name, git_sha())
    report.with_sampling(seed, shots)
    report.with_alpha(alpha)
    report.with_records(records)
    for key, value in config.items():
        report.with_config(key, value)
    report.finish()
    return json.loads(report.to_json())


def git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def run_classification(seed, shots):
    train_x, train_y, test_x, test_y = classification_data(seed)
    started = time.perf_counter()
    train_kernel = qf.quantum_kernel_matrix(train_x, "angle", shots, seed)
    if shots:
        train_kernel, _ = qf.stabilize_kernel_matrix(train_kernel, "clip")
    test_kernel = [
        [qf.quantum_kernel_value(x, y, "angle", shots, seed) for y in train_x]
        for x in test_x
    ]
    model = qf.kernel_ridge_fit(train_kernel, train_y, 1e-3)
    quantum = accuracy(model.predict_classes(test_kernel), test_y)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    classical_kernel = rbf_kernel(train_x, train_x, 0.5)
    classical_test = rbf_kernel(test_x, train_x, 0.5)
    coefficients = ridge_fit(classical_kernel, train_y, 1e-3)
    classical = accuracy(ridge_predict(classical_test, coefficients), test_y)

    return {
        "name": "quantum-kernel-vs-rbf",
        "dataset": "synthetic-quadrant-classification",
        "seed": seed,
        "shots": shots,
        "train_rows": len(train_x),
        "test_rows": len(test_x),
        "quantum_accuracy": quantum,
        "classical_rbf_accuracy": classical,
        "elapsed_ms": round(elapsed_ms, 3),
        "provenance": provenance(
            "quantum-kernel-vs-rbf",
            seed,
            shots,
            1e-3,
            len(train_x),
            {"feature_map": "angle", "classical_baseline": "rbf-ridge", "gamma": "0.5"},
        ),
    }


def run_reservoir(seed):
    rows, targets = series_data(seed)
    washout = 5
    started = time.perf_counter()
    reservoir = qf.QuantumReservoir(qubits=2, seed=seed, washout=washout, layers=2)
    features = reservoir.run(rows)
    fitted_targets = targets[washout:]
    readout = qf.RidgeReadout.fit(features, fitted_targets, 1e-6)
    quantum = rmse(readout.predict(features), fitted_targets)
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    classical_features = rows[washout:]
    coefficients = ridge_fit(
        [[sum(a * b for a, b in zip(x, y)) for y in classical_features] for x in classical_features],
        fitted_targets,
        1e-6,
    )
    classical_predictions = [
        sum(coefficient * sum(a * b for a, b in zip(x, y)) for coefficient, y in zip(coefficients, classical_features))
        for x in classical_features
    ]
    classical = rmse(classical_predictions, fitted_targets)

    return {
        "name": "quantum-reservoir-vs-lag-ridge",
        "dataset": "synthetic-sine-next-step",
        "seed": seed,
        "shots": 0,
        "train_rows": len(features),
        "quantum_rmse": quantum,
        "classical_lag_ridge_rmse": classical,
        "elapsed_ms": round(elapsed_ms, 3),
        "provenance": provenance(
            "quantum-reservoir-vs-lag-ridge",
            seed,
            0,
            1e-6,
            len(features),
            {"qubits": "2", "washout": str(washout), "layers": "2", "classical_baseline": "lag-ridge"},
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="docs/artifacts/qml-benchmark.json")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    failures = []
    experiments = []
    for shots in (0, 1024):
        try:
            experiments.append(run_classification(args.seed, shots))
        except Exception as error:  # record the failure instead of hiding it
            failures.append({"experiment": f"kernel-shots-{shots}", "error": str(error)})
    try:
        experiments.append(run_reservoir(args.seed))
    except Exception as error:
        failures.append({"experiment": "reservoir", "error": str(error)})
    try:
        experiments.append(run_narma(args.seed))
    except Exception as error:
        failures.append({"experiment": "narma10", "error": str(error)})

    artifact = {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "crate_version": qf.ExperimentReport("probe", "probe").crate_version,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "caveat": "Synthetic data. Lower error is not evidence of quantum advantage.",
        "experiments": experiments,
        "failures": failures,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output} with {len(experiments)} experiments and {len(failures)} failures")


if __name__ == "__main__":
    main()
