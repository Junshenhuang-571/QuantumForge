"""Deterministic QASM parse, optimize and export round-trip."""

import quantumforge as qf

qasm = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
h q[0];
cx q[0],q[1];
h q[0];
h q[0];
"""

circuit = qf.parse_qasm_py(qasm)
before = qf.export_qasm_py(circuit)
optimized = qf.optimize_circuit_py(circuit, qf.OptimizeConfig.all())
after = qf.export_qasm_py(optimized)

def gate_lines(text):
    return [line for line in text.splitlines() if line.strip() and not line.startswith(("OPENQASM", "include", "qreg", "creg"))]

print("gate lines before:", len(gate_lines(before)))
print("gate lines after:", len(gate_lines(after)))
print("input is unchanged:", qf.export_qasm_py(circuit) == before)
print(after)
