# DMPK equations and monitored circuits

Module: `quantumforge::monitored_circuits` · Tests: `tests/monitored_circuits.rs`

This module implements the random-matrix theory of monitored quantum circuits
following Bulchandani, Sondhi and Chalker, *Random-matrix models of monitored
quantum circuits*.[1][2][3] It covers the DMPK equation for disordered wires and
its monitored-circuit analogue, the Fokker-Planck equation for the joint
distribution of singular values of Kraus operators, the Lyapunov spectra for
weak and projective measurements, and a Langevin simulator.

Everything below that is not cited is derived in this module, and the
"Derived here" section is explicit about which claims are the module's own and
which come from the reference.

## The model

The monitored Haar-random quantum dot alternates Haar-random unitaries on the
full L-qubit Hilbert space with measurement layers. The physical observable is
the trajectory Kraus operator Kₘ(t), the non-unitary product of those steps, and
its singular values σ₁ ≥ … ≥ σ_N with N = 2^L.[2] Writing
zₙ = ½ log(2^{2pLt} σₙ²) turns multiplicative changes into additive noise plus a
drift that depends on separations, and in the continuous-time limit pLε² ≪ 1 the
joint distribution P(z⃗, s) satisfies[2]

  ∂ₛP = Σₙ[−∂_{zₙ}(DₙP) + ∂²_{zₙ}P],   s = Γt/8,   Dₙ(z⃗) = 2 Σ_{m≠n} coth(zₙ − zₘ).       (90, 91, 92)

This is a DMPK-like equation with a coth-type repulsion between levels, and it is
exactly solvable by mapping it to hyperbolic Calogero-Sutherland models.[2]

`MonitoredCircuitParams::new(L, p, ε)` builds the parameters, with
Γ = 4/N² · tr[Λ²] ≈ 4pLε². `rescaled_time` converts t to s.

## What the module provides

### Drift, prepotential, exact solution

`drift_vector` evaluates Dₙ (Eq. 92) and `prepotential` evaluates
Φ(z⃗) = −2Σ_{j<k} log sinh(zⱼ − zₖ) = −∂ log sinh(zⱼ − zₖ), the gradient of
which reproduces the drift: Dₙ = −∂_{zₙ}Φ.[2] `exact_pdf` implements the exact
solution (Eq. 114), a Vandermonde × sinh product times a Gaussian:

```rust
use quantumforge::monitored_circuits::{MonitoredCircuitParams, exact_pdf};

let params = MonitoredCircuitParams::new(2, 0.1, 0.05);
// P(z⃗, s) on the ordered chamber z₁ ≥ z₂ ≥ z₃ ≥ z₄.
let p = exact_pdf(&[1.2, 0.5, -0.3, -0.9], params.rescaled_time(50.0));
```

The ordered chamber is enforced explicitly rather than left implicit: outside it
the DMPK probability is zero, and the Vandermonde × sinh product would otherwise
be even under any coordinate swap and so would silently assign weight to mirrored
configurations.[2]

### Lyapunov spectra

`lyapunov_spectrum_weak` gives the spectrum for weak measurements (Eq. 152),
λₙ = −pL log 2 + (Γ/8)(N + 2 − 4n), linear in n for all n; the projective
measurement spectrum (Eq. 25) uses digamma differences of truncated unitary
ensembles and is linear only for n ≪ M.[2] `lyapunov_spectrum_projective`
implements the latter. `asymptotic_drift_velocities` gives cₙ = 2(N + 1 − 2n)
(Eq. 147), which the exact solution implies at long times, and these are the
Lyapunov exponents of e^{zₙ} as a function of s.[2]

```rust
use quantumforge::monitored_circuits::{
    MonitoredCircuitParams, asymptotic_drift_velocities, lyapunov_spectrum_weak,
};

let params = MonitoredCircuitParams::new(4, 0.2, 0.1);
let lambda = lyapunov_spectrum_weak(&params);   // Eq. 152
let c = asymptotic_drift_velocities(params.n);  // Eq. 147
```

### Entropies and diagnostics

`diagnostics::renyi_entropy_weak_measurements` evaluates the uniform short-time
ansatz (Eq. 138) with its α = 1 pole handled by the regular expression
S̄₁(t) = 1 + log(2/Γt) − x coth x + log sinh x, x = NΓt/2, obtained from
−d(log R)/dα at α = 1.[2] `diagnostics::purification_time_weak` reads τ_P off the
most negative exponent; `renyi_entropy` and `nu_ratio` convert a configuration
into the entropy and the ratio ν(t) = e^{2(z₂−z₁)} of Eq. 14.[2]

### Solver for the leading gap

`GapFokkerPlanck` solves the gap Fokker-Planck equation derived below:

```rust
use quantumforge::monitored_circuits::GapFokkerPlanck;

let solver = GapFokkerPlanck::new(16.0, 801);
let (times, history) = solver.solve(3.0, None);
let pdf = history.last().unwrap();
let mean_nu = solver.mean_two_point_ratio(pdf);   // E[e^{-2δ}]
```

### Solver for the joint distribution

`FokkerPlanck2D` evolves the two-coordinate distribution P(z₁, z₂; s) on the
ordered chamber z₁ ≥ z₂ with a conservative upwind flux for the drift, which
diverges as 2/Δ on the diagonal. `FokkerPlanck2D::gap_distribution` bins the
result by separation, and `LangevinSimulator` simulates trajectories directly
from Eq. 89.

`DMPKWire` is the standard disordered-wire equation, with conductance
G = (2e²/h)Σ_sech²(γₙL), shot noise, localization length and the metallic
transmission density. `DMPKWire::new(2, beta, l)` gives a localized (Anderson)
wire rather than a uniform one.

### What the module does not claim

No hardware execution, noise model fitting, or spatially local circuit. The
Haar-random quantum dot is unstructured, and its results are conjectured rather
than proven to describe the entangling phase of spatially local circuits.[2] The
DMPK wire is a β-ensemble transport model with no interface to the monitored
circuit. Numerical solvers are verified for stability, mass conservation and
convergence, not against experimental data.

## Derived here: the gap Fokker-Planck equation

This derivation is the module's own; it is not stated as such in the
reference,[2] which treats the separation only through the improved two-point
distribution (Eq. 157).

**Projecting onto the 1D marginal.** Integrate Eq. (90) over the N−1 coordinates
z₂…z_N to get P₁(z₁;s) = ∫_W P dz₂…dzₙ over the Weyl chamber W. The n = 1 term
survives directly; the n ≥ 2 terms are exact derivatives in zₙ and reduce to
boundary terms on W, which vanish because the DMPK solution is supported on W
with reflecting walls — the paper imposes exactly these boundary conditions to
guarantee conservation of probability within the ordered sector.[2] What remains
is

  ∂ₛP₁ = −∂_{z₁}(⟨D₁⟩P₁) + ∂²_{z₁}P₁,   ⟨D₁⟩(z₁;s) = 2 Σ_{m≥2} E[coth(z₁−zₘ) | z₁].

**The marginal is not closed.** ⟨D₁⟩ is a conditional expectation over the
positions of z₂…z_N *given* z₁, and z₁ alone does not determine those. A 1D
marginal solver must therefore either carry the conditional distribution — that
is, solve the N-body problem — or approximate the drift. This module previously
shipped exactly such an approximation: a mean field 2(N−1)·coth(z₁) that
replaces E[coth(z₁−zₘ)|z₁] with coth(z₁) by assuming a symmetric distribution of
the other coordinates. That assumption follows from nothing in the derivation,
so the solver was removed rather than patched.

**The two reductions that do close.** The total Z = Σₙzₙ is a pure diffusion,
because Σₙ Dₙ = 0 identically — the coth pair terms cancel under
zⱼ − zₖ → zₖ − zⱼ — so Z is closed but carries no interaction physics. The
leading gap δ = z₁ − z₂ also closes:

  D₁ − D₂ = 4 coth(δ) + 2 Σ_{m≥3} [coth(z₁−zₘ) − coth(z₂−zₘ)],

where the first term is exact for every N (it is ±2coth(δ) from the direct
pair). Each term of the remainder is 2(e^{−2(z₁−zₘ)} − e^{−2(z₂−zₘ)}) in the
localized regime, where both z₁ and z₂ sit far above zₘ, so the two exponentials
agree to leading order and the remainder vanishes exponentially in the
separation. The diffusion coefficient follows from the operator identity
Σₙ∂²_{zₙ} → 2∂²_δ when ∂/∂z₁ = ∂/∂δ and ∂/∂z₂ = −∂/∂δ. Hence

  dδ = 4 coth(δ) ds + 2 dB,   ∂ₛq = −∂_δ[4 coth(δ) q] + 2 ∂²_δq,   δ > 0.

It is exact for N = 2 and correct up to exponentially small corrections for
general N in the localized regime, which is precisely the regime DMPK
asymptotics describe.[2]

**The gap is the quantity the entropy is dominated by.** The reference shows the
Rényi and von Neumann entropies are dominated by the largest two singular values
with high probability as t → ∞, so they are determined by ν(t) = e^{−2δ}
(Eq. 63 with Eq. 14).[2]

**Independent check on the velocity.** The derivation predicts dδ/ds → 4, and
this number is not derived from the drift at all: c₁ − c₂ with cₙ from Eq. 147
is 2(N−1) − 2(N−3) = 4, so the asymptotic drift velocities of the reference
already imply the gap velocity. The integration test
`gap_fokker_planck_gap_velocity_matches_the_asymptotic_drift_difference`
measures the mean-gap velocity in the late-time linear regime and compares it
against `asymptotic_drift_velocities`, so the solver is checked against the
paper's own numbers rather than against itself.

## Numerical scheme

`GapFokkerPlanck` is a finite-volume solver. Face k sits at δ = k·dz, exactly
midway between the centres of cells k−1 and k, so the density difference across
it is (q_k − q_{k−1})/dz and the density at the face is the left cell's under
upwinding. The face flux is

  J_k = 4 coth(δ_k)·q_{k−1} − 2(q_k − q_{k−1})/dz,

with J = 0 at both walls, which is the boundary condition the ordered chamber
imposes: the gap cannot leave it at either end. Both CFL bounds apply, the
advective one dt ≤ dz/f_max with f_max = 4 coth(dz) binding first because the
drift diverges as 4/δ at the repulsive core.

## Verification

The solver is not checked only for stability. Checks in
`tests/monitored_circuits.rs`:

| check | expected value | source |
|---|---|---|
| gap velocity | 4 | c₁ − c₂ from `asymptotic_drift_velocities` (Eq. 147)[2] |
| variance growth | σ² = 4 | derived, σ_eff = 2 |
| `E[ν]` from δ = dz/2 | e^{−dz} | exact identity |
| reflecting wall | mass retained | zero-flux condition |
| repulsive core | drains | drift points away from zero |

The variance residual is first-order in dz, which is the upwind truncation error
converging on the derived σ² = 4 rather than a wrong coefficient — that
distinction is what
`gap_fokker_planck_variance_error_is_first_order_in_the_grid` asserts. Ten
deliberate mutations of the solver (halved drift coefficient, diffusion
coefficient 2 → 1, inverted upwind, absorbing walls, disabled renormalization,
removed positivity floor, e^{−2δ} → e^{−δ}, dropped dz weight, inverted flux
sign, wrong neighbour in the diffusive flux) are all caught by the integration
tests.

Adversarial initial conditions — Nyquist sawtooths and 1e12 spikes — stay
non-negative and normalized, which is what licenses the absence of a positivity
clamp in the update: for input the discrete maximum principle does not cover,
the clamp is still applied.

## The density of states: semicircle to square

The very-short-time mean level density is the semicircle of Eq. (120), which in
the module's variables (`Γt = 8s`) is

    rho(z, s) = sqrt(8Ns - z^2) / (4*pi*s),   |z| <= sqrt(8Ns)

and is implemented as `short_time_level_density`, with `short_time_support` for
the half-width. The prefactor `2/(pi*Gamma t)` is the only reading that
normalizes to N over the support; the alternative `2/(pi*sqrt(Gamma t))`
integrates to `N*sqrt(Gamma t)`, and the two differ numerically, so the
normalization test pins the reading of the printed formula as well as the
implementation.

The crossover beyond that is Eq. (130) of the published version, which differentiates
Eq. (129) of the paper:

    integral rho(w) [1/(z-w) + coth(z-w)] dw = z/(2s),   |z| <= a(s)

with `a(s)` fixed by `integral rho = N` rather than by the equation. It is
implemented as `MeanFieldDensity`, which discretizes the principal value on
Gauss-Legendre nodes and finds the support by a scalar root find on the number
constraint, so no assumption is made about the density's behaviour at the
support edges. Its full derivation is in the module documentation, with each
step labelled as a derivation or an approximation.

Three analytic predictions it is checked against, each independent of the solver:

- the semicircle as `s -> 0`, which is the paper's own accuracy criterion;
- the first correction `rho(0)/rho_semicircle(0) = sqrt(1 - 2Ns/3)`, a closed
  form from the kernel expansion `1/(z-w) + coth(z-w) = 2/(z-w) + (z-w)/3 - ...`
  — the solver reproduces it to 1e-4 relative at N = 16, 24, 32, 40 and 64;
- the uniform ansatz's support `a(s) = 2Ns` (Eq. 137), implemented as
  `uniform_ansatz_support`, valid for `s >> 1/N`. The support converges to it
  from above with an error that depends on `a = 2Ns` alone, and the two analytic
  supports cross at `s = 2/N`.

The crossover is reachable two ways. `cargo run --example monitored_circuits`
renders the normalized profile against both analytic limits, together with the
boundary layer that ends the plateau. The `qf` REPL holds it live:

    density n=40 s=1.0     solve, print profile and support comparison
    density s=1e-3         re-solve at a new time, same N (state is live)
    density sweep          the profile at five times, N from the live solve
    density support        a(s) against both analytic limits

`DensityProfile` samples the density at a fixed resolution across the support
into a row of numbers, normalized so the peak is 1, and renders it as characters
in a separate step. The numbers are the data and the characters are a view, which
is what lets a test check the shape without parsing a printed string: the
plateau at `s = 1`, `N = 40` keeps 57 of 65 columns at 95% of peak, the
semicircle 19, and the uniform limit all 65, and the `density` command prints
that count alongside the plot. Errors are printed only against the limit claimed in the current
regime — the other is shown labelled as not claimed, because an error against a
limit that does not apply reads as a failure of the solve. Boundary-layer
probes are bounded by the support: a probe wider than the support evaluates on
the far side of the origin and would report the wrong edge.

## Claims this page does not make

- The mean-field closure is a leading-order approximation and its error is not
  estimated here. It replaces the exact drift `sum_{m!=n} coth(z_n - z_m)` with
  `integral rho(w) coth(z-w) dw`, an unconditional average, which is the same
  kind of move that produced the wrong 1D-prefactor fix earlier in this module.
- The density does not vanish at the support edge at any finite node count. That
  is discretization error, converging as O(1/n), and it is tested rather than
  hidden: the residual halves each time the node count doubles.
- The paper's fluctuation theory (its Eqs. 139-141) is not implemented. It
  needs the 2D correlation function.

## Sources

[1] https://arxiv.org/abs/2312.09216 — Random-matrix models of monitored quantum circuits (abstract)
[2] https://arxiv.org/pdf/2312.09216 — Random-matrix models of monitored quantum circuits (full text, equations)
[3] https://doi.org/10.1007/s10955-024-03273-0 — Random-matrix models of monitored quantum circuits, J. Stat. Phys. 191, 55 (2024)