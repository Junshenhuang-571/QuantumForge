# QC-Devs integration proposal

Purpose: give QuantumForge one named integration with an established open-source
ecosystem, which is the missing evidence in funding and GSoC applications.

## Why this integration

ModelHamiltonian generates zero-, one- and two-electron integrals for model
Hamiltonians and exports them in a form intended for external software [1]. Its
`HamiltonianAPI` exposes dense or sparse one- and two-body integrals through
`generate_one_body_integral` and `generate_two_body_integral` [3]. GBasis
provides analytical Gaussian-basis integrals including overlap, kinetic energy,
nuclear-electron attraction and electron repulsion [2]. QC-Devs runs GSoC,
Winter of Code and MITACS internship programmes around these libraries [4].

QuantumForge already accepts one- and two-electron integrals through
`sto3g_integrals` and `molecular_hamiltonian`, but only for its bounded H/He
STO-3G slice. The integration seam is therefore real, not rhetorical: an
external integral provider can feed the same `ElectronIntegrals` structure.

## Implementation status

The dependency-free seam is implemented: `ElectronIntegrals::from_arrays`
validates externally computed overlap, kinetic, nuclear-attraction and
electron-repulsion arrays, then feeds the same Jordan–Wigner Hamiltonian builder
as the built-in STO-3G path. Python exposes
`electron_integrals_from_arrays`. What remains is the library-specific adapter
that calls GBasis/ModelHamiltonian and maps their spin-orbital ordering — issue
[#7](https://github.com/Junshenhuang-571/QuantumForge/issues/7).

## Proposed three-month project

Title: "Connect QC-Devs integral providers to the QuantumForge Hamiltonian builder"

Deliverables:

1. A Python adapter that converts GBasis/ModelHamiltonian one- and two-body
   arrays into QuantumForge `ElectronIntegrals` with explicit spin-orbital
   ordering and FcIdump provenance.
2. A round-trip test: integrals from the adapter, Jordan–Wigner Hamiltonian,
   dense eigensystem compared with a QC-Devs-side reference for H2 and a
   two-site Hubbard model.
3. A tutorial notebook and one GSoC-style issue list for follow-up work.

Non-goals: p/d shells, ECPs, arbitrary active spaces and hardware execution.
The current mapping slice stays bounded to the same small systems.

## Fit for external programmes

This gives QuantumForge a concrete project for QC-Devs GSoC or MITACS, and gives
the Unitary Fund application a named ecosystem partner instead of a catalogue
of modules. The student or contributor would work on the adapter, not on a
new simulator architecture.

## Sources

[1] https://github.com/theochem/ModelHamiltonian — ModelHamiltonian GitHub
[2] https://github.com/theochem/gbasis — GBasis GitHub
[3] https://modelh.qcdevs.org/api/api.html — ModelHamiltonian API
[4] https://qcdevs.org/internships — QC-Devs internships
