"""Deterministic quantum-kernel classification with PSD repair."""

import quantumforge as qf

rows = [[-1.0], [1.0], [0.5], [-0.5]]
labels = [-1, 1, 1, -1]

kernel = qf.quantum_kernel_matrix(rows, "angle", 0, 0)
repaired, minimum = qf.stabilize_kernel_matrix(kernel, "clip")
model = qf.kernel_ridge_fit(repaired, labels, 1e-6)
predictions = model.predict_classes(repaired)

print("kernel diagonal:", [round(row[i], 6) for i, row in enumerate(kernel)])
print("minimum original eigenvalue:", round(minimum, 6))
print("predictions:", predictions)
print("aligns with tutorial labels:", predictions == labels)
