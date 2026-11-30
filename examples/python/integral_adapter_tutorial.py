"""Round-trip external integral arrays through the Hamiltonian builder."""

import quantumforge as qf

# In a real workflow these arrays come from GBasis, ModelHamiltonian or
# another provider. Here we reuse QuantumForge's H2 arrays to show the seam.
source = qf.sto3g_integrals_py(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
imported = qf.electron_integrals_from_arrays(
    source.overlap,
    source.kinetic,
    source.nuclear,
    source.repulsion,
    source.nuclear_repulsion,
)
original_hamiltonian = qf.molecular_hamiltonian_py(source, "jordan-wigner")
imported_hamiltonian = qf.molecular_hamiltonian_py(imported, "jordan-wigner")

print("overlap round-trip:", imported.overlap == source.overlap)
print("hamiltonian round-trip:", str(original_hamiltonian) == str(imported_hamiltonian))
print("qubits:", imported_hamiltonian.qubits())
