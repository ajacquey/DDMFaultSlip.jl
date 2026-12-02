# [Linear slip-weakening friction, 3D axisymmetric](@id example-sw-3d-as)

Script: [`examples/slip-weakening-friction/3D/slip-weakening-friction-3D-as.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/slip-weakening-friction/3D/slip-weakening-friction-3D-as.jl)

This example is the 3D counterpart of the [2D slip-weakening example](@ref example-sw-2d).
A planar fault in a 3D medium has a friction coefficient that decreases linearly
with slip. Fluid injected at a point at a constant rate makes it slip. The slipping
region is a circle, which is modelled with an axisymmetric mesh of its radius. Slip
first grows quasi-statically. Then a dynamic rupture nucleates, arrests, and slip
continues quasi-statically. The example follows the analysis of
[Sáez & Lecampion (2024)](https://doi.org/10.1016/j.jmps.2023.105506).

## Problem description

The friction coefficient decreases linearly from its peak value ``f_p`` to its
residual value ``f_r`` over a slip ``δ_r``:

```math
f(δ) = \begin{cases}
f_p - w \, δ & \text{if } δ < δ_r, \\
f_r & \text{otherwise},
\end{cases}
\qquad w = \frac{f_p - f_r}{δ_r}.
```

The fault is initially loaded by a uniform effective normal stress ``σ'_0``. It also
carries a uniform shear stress ``τ_0``, below the peak strength ``τ_p = f_p σ'_0``. At
``t = 0``, fluid is injected at ``r = 0`` at a constant rate. As in the
[3D constant friction example](@ref example-cf-3d-as), the pore pressure diffuses
radially along the fault:

```math
p(r, t) = Δp_\star \, E_1\left(\frac{r^2}{α' t}\right),
```

where ``E_1`` is the exponential integral and ``Δp_\star`` is a characteristic
pressure proportional to the injection rate.

The problem is characterized by three parameters, here

```math
\frac{f_r}{f_p} = 0.7, \qquad \frac{Δp_\star}{σ'_0} = 0.035, \qquad \frac{τ_0}{τ_p} = 0.6.
```

The lengths are normalized by the nucleation radius ``R_w = μ / (w σ'_0)`` and the slip
by ``δ_w = f_p / w``. The residual strength ``f_r σ'_0`` is larger than the initial
shear stress ``τ_0`` (``τ_0 / τ_p < f_r / f_p``). A dynamic rupture that nucleates
therefore cannot run away: it arrests, and slip continues quasi-statically.

## Simulation

The script uses ``Δp_\star = 1``, ``f_p = 1`` and ``w = 1``, so that ``R_w = 1`` and
``δ_w = 1``. The Poisson's ratio is ``ν = 0``, for which the slip is exactly
axisymmetric:

```julia
const fᵣ_fₚ = 0.7
const Δp_σ₀ = 0.035
const τ₀_τₚ = 0.6

const μ = 1 / Δp_σ₀  # so that R_w = μ / (w σ₀) = 1
const ν = 0.0
const σ₀ = 1 / Δp_σ₀
const τ₀ = τ₀_τₚ / Δp_σ₀
const k = μ / h      # h = 1e-5
```

The mesh discretizes the radius of the fault, from its center to ``20 R_w``, with
10,000 elements. The problem is created with `axisymmetric=true`, and the friction
law is a [`SlipWeakeningFriction`](@ref) with ``f_p = 1``, ``f_r = 0.7`` and
``δ_r = 0.3``:

```julia
mesh = DDMesh1D(SVector(0.0, 0.0), SVector(20.0, 0.0), n)
problem = ShearDDProblem(mesh; μ=μ, ν=ν, axisymmetric=true)

addNormalStressIC!(problem, X -> σ₀ * ones(length(X)))
addShearStressIC!(problem, X -> τ₀ * ones(length(X)))

fluid_pressure(X, time) = expint.(1, [norm(X[idx])^2 for idx in eachindex(X)] / time)
addFluidCoupling!(problem, FunctionPressure(mesh, fluid_pressure))

addFrictionConstraint!(problem, SlipWeakeningFriction(1.0, fᵣ_fₚ, 1.0 - fᵣ_fₚ, k; η=0.01*μ))
```

As in 2D, the viscosity ``η = 0.01 μ`` regularizes the dynamic stage of the rupture,
so the quasi-static solver can go through the instability. The simulation runs for
2,000 time steps of constant size, up to ``t = 202{,}500``
(``\sqrt{α' t} / R_w = 450``):

```julia
time_stepper = ConstantDT(t₀, tₑ, nₜ)
run!(problem, time_stepper; outputs=outputs, output_initial=true,
     nl_abs_tol=1.0e-06, nl_max_it=20)
```

Run the example with:

```
julia --project=examples -t auto examples/slip-weakening-friction/3D/slip-weakening-friction-3D-as.jl
```

## Reference solution

The script
[`slip-weakening-friction-3D-cont.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/slip-weakening-friction/3D/slip-weakening-friction-3D-cont.jl)
computes the quasi-static equilibrium solutions of the problem independently. It
discretizes the circular crack with Gauss–Chebyshev quadrature and an axisymmetric
elastic kernel written with complete elliptic integrals. It then runs a numerical
continuation in ``\sqrt{α' t}`` with
[BifurcationKit.jl](https://github.com/bifurcationkit/BifurcationKit.jl). The
continuation also follows the unstable equilibrium branch, which the time-dependent
simulation cannot reach.

## Results

The crack grows quasi-statically until ``\sqrt{α' t} / R_w ≈ 343``. There the
equilibrium branch reaches a turning point, at a radius ``R ≈ 1.7 R_w``. A dynamic
rupture then nucleates: the crack radius and the peak slip jump to the other stable
branch, where the rupture arrests, at ``R ≈ 11 R_w``. Slip then continues
quasi-statically. The DDM results follow the stable branches of the numerical
continuation:

![Crack radius and peak slip with slip-weakening friction in 3D](../assets/examples/slip-weakening-friction-3D-as.png)
