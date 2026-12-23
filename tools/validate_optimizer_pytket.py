#!/usr/bin/env python3
"""Compare QuantumForge and pytket on the checked-in MQT Bench QASM corpus.

Both compilers receive the same source QASM. The comparison is an offline,
unitary-only software benchmark: no device calibration, target routing, or
hardware fidelity is inferred. Each result is checked against its input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytket
import numpy as np
from pytket.circuit import Qubit
from pytket.passes import FullPeepholeOptimise
from pytket.qasm import circuit_from_qasm_str, circuit_to_qasm_str
from pytket.utils import compare_unitaries


def declared_qubits(qasm: str) -> list[Qubit]:
    """Return wires in QASM register declaration order."""
    registers = re.findall(r"\bqreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", qasm)
    return [Qubit(register, index) for register, width in registers
            for index in range(int(width))]


def ordered_unitary(circuit, desired_order: list[Qubit]):
    """Reindex a pytket unitary from its canonical order to a requested wire order."""
    current_order = list(circuit.qubits)
    if len(current_order) != len(desired_order) or set(current_order) != set(desired_order):
        raise ValueError("unitary wire sets do not match the declared QASM registers")
    current_positions = {wire: index for index, wire in enumerate(current_order)}
    width = len(desired_order)
    matrix_indices = []
    for basis_index in range(1 << width):
        current_index = 0
        for desired_position, wire in enumerate(desired_order):
            bit = (basis_index >> (width - desired_position - 1)) & 1
            current_position = current_positions[wire]
            current_index |= bit << (width - current_position - 1)
        matrix_indices.append(current_index)
    matrix = circuit.get_unitary()
    return matrix[np.ix_(matrix_indices, matrix_indices)]


def equivalent(first, second, first_order: list[Qubit], second_order: list[Qubit]) -> bool:
    """Compare unitary matrices after aligning wires by QASM declaration order."""
    if first.n_qubits != second.n_qubits:
        return False
    return compare_unitaries(
        ordered_unitary(first, first_order),
        ordered_unitary(second, second_order),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--benchmark-json", required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if not binary.is_file():
        parser.error(f"QuantumForge executable does not exist: {binary}")
    if not 1 <= args.repeats <= 25:
        parser.error("--repeats must be between 1 and 25")

    root = Path(__file__).resolve().parent.parent
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
        text=True, check=False,
    )
    source_revision = revision.stdout.strip() if revision.returncode == 0 else None
    rows: list[dict] = []
    failures: list[dict[str, str]] = []
    for path in sorted((root / "tests" / "mqt_circuits").glob("*.qasm")):
        name = f"mqt-bench-{path.stem}"
        source_qasm = path.read_text(encoding="utf-8")
        try:
            source = circuit_from_qasm_str(source_qasm)
            source_order = declared_qubits(source_qasm)
            qf_order = [Qubit("q", index) for index in range(source.n_qubits)]
            tket_trials: list[float] = []
            tket_result = None
            for _ in range(args.repeats):
                candidate = source.copy()
                started = time.perf_counter()
                FullPeepholeOptimise().apply(candidate)
                tket_trials.append((time.perf_counter() - started) * 1000.0)
                tket_result = candidate
            assert tket_result is not None
            if not equivalent(source, tket_result, source_order, source_order):
                raise ValueError("pytket optimizer changed the input unitary")

            command = [str(binary), "optimize", str(source.n_qubits), "all",
                       "--input", "-", "--format", "qasm"]
            qf_trials: list[float] = []
            completed = None
            for _ in range(args.repeats):
                started = time.perf_counter()
                completed = subprocess.run(command, input=source_qasm,
                                           capture_output=True, text=True,
                                           check=False, timeout=120)
                qf_trials.append((time.perf_counter() - started) * 1000.0)
                if completed.returncode:
                    break
            assert completed is not None
            if completed.returncode:
                raise RuntimeError(completed.stderr.rstrip() or f"exit {completed.returncode}")
            qf_result = circuit_from_qasm_str(completed.stdout)
            if not equivalent(source, qf_result, source_order, qf_order):
                raise ValueError("QuantumForge output changed the input unitary")

            tket_qasm = circuit_to_qasm_str(tket_result)
            def metrics(circuit) -> dict[str, int]:
                return {"operations": circuit.n_gates,
                        "two_qubit_gates": circuit.n_2qb_gates(),
                        "depth": circuit.depth()}

            rows.append({
                "name": name,
                "qubits": source.n_qubits,
                "quantumforge": {**metrics(qf_result),
                    "compile_ms_median": round(statistics.median(qf_trials), 3),
                    "compile_ms_trials": [round(value, 3) for value in qf_trials]},
                "pytket": {**metrics(tket_result),
                    "compile_ms_median": round(statistics.median(tket_trials), 3),
                    "compile_ms_trials": [round(value, 3) for value in tket_trials]},
                "artifacts": {
                    "input_qasm": source_qasm,
                    "quantumforge_output_qasm": completed.stdout,
                    "pytket_output_qasm": tket_qasm,
                    "sha256": {
                        "input_qasm": hashlib.sha256(source_qasm.encode()).hexdigest(),
                        "quantumforge_output_qasm": hashlib.sha256(completed.stdout.encode()).hexdigest(),
                        "pytket_output_qasm": hashlib.sha256(tket_qasm.encode()).hexdigest(),
                    },
                },
                "equivalent_to_input": True,
            })
            print(f"PASS {name}: both outputs equivalent")
        except Exception as error:
            failures.append({"name": name, "message": str(error)})
            print(f"FAIL {name}: {error}", file=sys.stderr)

    if not rows and not failures:
        parser.error("no public MQT Bench QASM circuits found")
    document = {
        "schema_version": 1,
        "benchmark": "mqt_bench_quantumforge_pytket_comparison",
        "corpus": "checked-in tests/mqt_circuits QASM files",
        "compile_repeats": args.repeats,
        "quantumforge_package_version": manifest["package"]["version"],
        "quantumforge_source_revision": source_revision,
        "quantumforge_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "pytket_version": pytket.__version__,
        "pytket_pass": "FullPeepholeOptimise",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "metric_notes": [
            "Both compilers receive the same public OpenQASM 2 source circuit.",
            "Each compiler output is independently checked for unitary equivalence to the input.",
            "No routing or device target is used; the pass configurations are tool-specific and not identical.",
            "QuantumForge timing includes CLI process startup; pytket timing measures the in-process pass.",
            "Compile times and resource counts are software observations, not hardware runtime or fidelity claims.",
            "Failures are preserved in the artifact and cause a nonzero exit.",
        ],
        "cases": rows,
        "failures": failures,
    }
    args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
    args.benchmark_json.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if failures:
        return 1
    print(f"All {len(rows)} QuantumForge/pytket cases passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
