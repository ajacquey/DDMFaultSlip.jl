# [Linear slip-weakening friction, 2D](@id example-sw-2d)

Script: [`examples/slip-weakening-friction/2D/slip-weakening-friction-2D.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/slip-weakening-friction/2D/slip-weakening-friction-2D.jl)

This example simulates the slip of a fault whose friction coefficient decreases
linearly with slip, caused by fluid injection at constant pressure, in 2D plane
strain. Unlike the case of a [constant friction coefficient](@ref example-cf-2d),
slip can become unstable: a dynamic rupture nucleates, then arrests, and slip
continues quasi-statically. The example follows the analysis of
[Garagash & Germanovich (2012)](https://doi.org/10.1029/2012JB009209).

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

The fault is initially loaded by a uniform effective normal stress ``σ'_0`` and a
uniform shear stress ``τ_0`` below the peak strength ``τ_p = f_p σ'_0``. At ``t = 0``,
fluid is injected at ``x = 0`` with a constant pressure increase ``Δp``:

```math
p(x, t) = Δp \, \mathrm{erfc}\left(\frac{|x|}{\sqrt{α' t}}\right).
```

The problem is characterized by three parameters, here

```math
\frac{f_r}{f_p} = 0.6, \qquad \frac{Δp}{σ'_0} = 0.5, \qquad \frac{τ_0}{τ_p} = 0.55.
```

The lengths are normalized by the slip-weakening length ``a_w = μ / (w σ'_0)`` and the
slip by ``δ_w = f_p / w``. Since ``τ_0 < f_r σ'_0``, a dynamic rupture that nucleates
cannot propagate indefinitely: it arrests, and slip continues quasi-statically.

## Simulation

The script uses ``Δp = 1``, ``f_p = 1`` and ``w = 1``, so that ``a_w = 1`` and
``δ_w = 1``:

```julia
const fᵣ_fₚ = 0.6
const Δp_σ₀ = 0.5
const τ₀_τₚ = 0.55

const μ = 1 / Δp_σ₀  # so that a_w = μ / (w σ₀) = 1
const σ₀ = 1 / Δp_σ₀
const τ₀ = τ₀_τₚ / Δp_σ₀
const k = μ / h      # h = 1e-5
```

The fault has a half-length of ``20 a_w`` and is discretized with 1,000 elements.
The friction law is a [`SlipWeakeningFriction`](@ref) with ``f_p = 1``,
``f_r = 0.6`` and ``δ_r = 0.4``:

```julia
mesh = DDMesh1D(SVector(-20.0, 0.0), SVector(20.0, 0.0), n)
problem = ShearDDProblem(mesh; μ=μ, ν=ν)

addNormalStressIC!(problem, X -> σ₀ * ones(length(X)))
addShearStressIC!(problem, X -> τ₀ * ones(length(X)))

fluid_pressure(X, time) = erfc.([abs(X[idx][1]) for idx in eachindex(X)] / sqrt(time))
addFluidCoupling!(problem, FunctionPressure(mesh, fluid_pressure))

addFrictionConstraint!(problem, SlipWeakeningFriction(1.0, fᵣ_fₚ, 1.0 - fᵣ_fₚ, k; η=0.01*μ))
```

The viscosity ``η = 0.01 μ`` regularizes the dynamic stage of the rupture: the
quasi-static solver can then go through the instability, which is resolved over a
few time steps. The simulation runs for 1,000 time steps of constant size, up to
``t = 250`` (``\sqrt{α' t} / a_w ≈ 15.8``):

```julia
time_stepper = ConstantDT(t₀, tₑ, nₜ)
run!(problem, time_stepper; output_initial=true, outputs=outputs)
```

Run the example with:

```
julia --project=examples -t auto examples/slip-weakening-friction/2D/slip-weakening-friction-2D.jl
```

## Reference solution

The script
[`slip-weakening-friction-2D-cont.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/slip-weakening-friction/2D/slip-weakening-friction-2D-cont.jl)
computes the quasi-static equilibrium solutions of the problem independently, with a
Gauss–Chebyshev discretization of the crack and a numerical continuation in
``\sqrt{α' t}`` with
[BifurcationKit.jl](https://github.com/bifurcationkit/BifurcationKit.jl). The
continuation also follows the unstable equilibrium branch, which cannot be reached
by the time-dependent simulation.

## Results

The crack grows quasi-statically until ``\sqrt{α' t} / a_w ≈ 9.9``, where the
equilibrium branch reaches a turning point. A dynamic rupture then nucleates: the
crack length and the slip jump to the other stable branch, where the rupture
arrests. Slip then continues quasi-statically. The DDM results follow the stable
branches of the numerical continuation:

![Crack length and peak slip with slip-weakening friction](../assets/examples/slip-weakening-friction-2D.png)
