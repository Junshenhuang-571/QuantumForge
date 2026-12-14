//! Typed compiler entry points and compilation diagnostics.
//!
//! The initial pipeline accepts OpenQASM 2.0, validates it into
//! [`QuantumIr`](crate::quantum_ir::QuantumIr),
//! and optionally runs the optimizer's supported typed passes. It deliberately
//! does not claim target lowering or hardware compatibility.

use crate::optimizer::{QuantumIrOptimizeResult, optimize_quantum_ir};
use crate::qasm::{QasmIrError, parse_qasm_ir};
use crate::quantum_ir::{IrValidationError, LogicalSchedule, QuantumIr};
use crate::target::{LoweredProgram, TargetError, TargetProfile, lower_to_target};
use std::error::Error;
use std::fmt;

/// Options controlling the supported typed compilation pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    /// Run the typed local optimization pipeline after parsing and validation.
    pub optimize: bool,
}

impl CompileOptions {
    /// Return options with supported typed optimizations enabled.
    pub fn optimized() -> Self {
        Self { optimize: true }
    }

    /// Return options that preserve the parsed, validated operations.
    pub fn unoptimized() -> Self {
        Self { optimize: false }
    }
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::optimized()
    }
}

/// Result of compiling an OpenQASM 2.0 source program.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledProgram {
    ir: QuantumIr,
    optimization: Option<QuantumIrOptimizeResult>,
}

impl CompiledProgram {
    /// Return the validated typed IR produced by compilation.
    pub fn ir(&self) -> &QuantumIr {
        &self.ir
    }

    /// Return typed optimizer statistics, or `None` when optimization was
    /// disabled.
    pub fn optimization(&self) -> Option<QuantumIrOptimizeResult> {
        self.optimization
    }

    /// Serialize the compiled typed IR in the width-preserving circuit JSON
    /// format.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        self.ir.to_json()
    }

    /// Analyze device-independent ASAP logical scheduling.
    pub fn logical_schedule(&self) -> LogicalSchedule {
        self.ir.logical_schedule()
    }
}

/// Failure while compiling source into the typed IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// Frontend parsing or QASM-to-IR validation failed.
    Frontend(QasmIrError),
    /// A typed optimization pass rejected its output.
    Optimization(IrValidationError),
    /// Topology routing or target-basis lowering failed.
    Target(TargetError),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frontend(error) => write!(f, "frontend error: {error}"),
            Self::Optimization(error) => write!(f, "optimization error: {error}"),
            Self::Target(error) => write!(f, "target lowering error: {error}"),
        }
    }
}

impl Error for CompileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Frontend(error) => Some(error),
            Self::Optimization(error) => Some(error),
            Self::Target(error) => Some(error),
        }
    }
}

/// Compile OpenQASM 2.0 source to validated typed IR with the default options.
///
/// The default runs the current local typed optimization pipeline. Use
/// [`compile_qasm2_with_options`] with [`CompileOptions::unoptimized`] to keep
/// the parsed operations unchanged.
pub fn compile_qasm2(source: &str) -> Result<CompiledProgram, CompileError> {
    compile_qasm2_with_options(source, CompileOptions::default())
}

/// Compile OpenQASM 2.0 source using explicit typed-pipeline options.
pub fn compile_qasm2_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    let ir = parse_qasm_ir(source).map_err(CompileError::Frontend)?;
    if options.optimize {
        let (ir, stats) = optimize_quantum_ir(&ir).map_err(CompileError::Optimization)?;
        Ok(CompiledProgram {
            ir,
            optimization: Some(stats),
        })
    } else {
        Ok(CompiledProgram {
            ir,
            optimization: None,
        })
    }
}

/// Compile OpenQASM 2.0 to the target profile's topology and entangler basis.
///
/// Compilation first produces the optimized typed IR (or leaves it unchanged
/// when optimization is disabled), then routes it using the repository's
/// shortest-path router and decomposes CNOT/CZ/SWAP to the selected entangler
/// basis. This does not model calibration, pulse scheduling, connectivity
/// direction, or hardware execution.
pub fn compile_qasm2_for_target(
    source: &str,
    options: CompileOptions,
    target: &TargetProfile,
) -> Result<LoweredProgram, CompileError> {
    let compiled = compile_qasm2_with_options(source, options)?;
    lower_to_target(compiled.ir(), target).map_err(CompileError::Target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::verify_unitary_equivalent;

    #[test]
    fn compiles_qasm_to_width_preserving_typed_ir() {
        let source = "OPENQASM 2.0;\nqreg q[4];\ncreg c[3];\nh q[0];\nmeasure q[0] -> c[0];";
        let compiled = compile_qasm2_with_options(source, CompileOptions::unoptimized()).unwrap();
        assert_eq!(compiled.ir().num_qubits(), 4);
        assert_eq!(compiled.ir().num_classical_bits(), 3);
        assert_eq!(compiled.ir().operations().len(), 2);
        assert_eq!(compiled.optimization(), None);
        assert_eq!(
            QuantumIr::from_json(&compiled.to_json().unwrap()).unwrap(),
            *compiled.ir()
        );
    }

    #[test]
    fn optimized_compile_is_valid_and_unitarily_equivalent() {
        let source = "OPENQASM 2.0;\nqreg q[2];\nh q[0];\nh q[0];\nrx(0.3) q[1];\nrx(0.7) q[1];";
        let unoptimized =
            compile_qasm2_with_options(source, CompileOptions::unoptimized()).unwrap();
        let optimized = compile_qasm2(source).unwrap();

        assert_eq!(optimized.ir().num_qubits(), 2);
        assert_eq!(optimized.ir().num_classical_bits(), 0);
        assert_eq!(unoptimized.ir().operations().len(), 4);
        assert_eq!(optimized.ir().operations().len(), 1);
        assert_eq!(optimized.optimization().unwrap().cancellations, 1);
        assert_eq!(optimized.optimization().unwrap().fusions, 1);
        assert!(
            verify_unitary_equivalent(
                &unoptimized.ir().to_circuit(),
                &optimized.ir().to_circuit(),
                unoptimized.ir().num_qubits(),
                1e-10,
            )
            .unwrap()
            .equivalent
        );
    }

    #[test]
    fn compile_reports_unsupported_qasm_version_as_frontend_error() {
        let error = compile_qasm2("OPENQASM 3.0;\nqubit[1] q;").unwrap_err();
        assert!(matches!(
            error,
            CompileError::Frontend(QasmIrError::Parse(_))
        ));
        assert!(error.to_string().contains("QASM 3.0 is not supported"));
    }
}
