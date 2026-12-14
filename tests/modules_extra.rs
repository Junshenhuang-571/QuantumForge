//! Coverage for the backend, layout, and schedule helper surfaces.

use quantumforge::analytic::PauliSum;
use quantumforge::aqc::{AdiabaticSchedule, mixed_basis_driver};
use quantumforge::hardware::local::LocalBackend;
use quantumforge::optimizer::{CouplingMap, try_route_to_hardware};
use quantumforge::qec::noise::PauliNoise;
use quantumforge::vqt::exact_free_energy;
use quantumforge::{Circuit, Gate};

fn bell_circuit() -> Circuit {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.cnot(0, 1);
    circuit
}

#[test]
fn local_backend_runs_circuit() {
    let backend = LocalBackend;
    let runs = backend.run_circuit(&bell_circuit(), 8).expect("local run");
    assert_eq!(runs.len(), 8);
}

#[test]
fn pauli_noise_total_matches_requested_strength() {
    let noise = PauliNoise::depolarizing(0.3);
    assert!((noise.total() - 0.3).abs() < 1e-12);
    assert!((PauliNoise::bit_flip(0.25).total() - 0.25).abs() < 1e-12);
}

#[test]
fn grid_coupling_map_layout() {
    let grid = CouplingMap::grid(2, 2);
    assert_eq!(grid.num_qubits, 4);
    assert_eq!(
        grid.edges.len(),
        4,
        "2x2 grid has four nearest-neighbour edges"
    );
}

#[test]
fn routing_inserts_swaps_for_distant_pair() {
    let coupling = CouplingMap::linear(3);
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.cnot(0, 2);
    let swaps = try_route_to_hardware(&mut circuit, &coupling).expect("linear chain is routable");
    assert!(swaps <= 4, "routing must stay bounded on a 3-qubit chain");
}

#[test]
fn adiabatic_schedule_endpoints() {
    let schedule =
        AdiabaticSchedule::from_dense(1, vec![1.0, 0.0, 0.0, -1.0], vec![0.0, 0.0, 0.0, 0.0])
            .expect("schedule");
    assert!(schedule.s_at(0.0).is_finite());
    assert!(schedule.s_at(1.0).is_finite());
}

#[test]
fn mixed_basis_driver_has_expected_length() {
    let driver = mixed_basis_driver(2).expect("driver");
    assert_eq!(driver.len(), 16, "dense driver is dim x dim = 4 x 4");
    assert!(driver.iter().any(|entry| *entry != 0.0));
    assert_eq!(mixed_basis_driver(0).expect("degenerate driver").len(), 1);
}

#[test]
fn thermal_free_energy_of_identity_hamiltonian() {
    let hamiltonian = PauliSum::identity(1);
    let free_energy = exact_free_energy(&hamiltonian, 1.0).expect("free energy");
    assert!(free_energy.is_finite());
}
