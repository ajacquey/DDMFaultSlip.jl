# [Constant friction, 2D](@id example-cf-2d)

Script: [`examples/constant-friction/2D/constant-friction-2D.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/constant-friction/2D/constant-friction-2D.jl)

This example simulates the aseismic slip of a planar fault with a constant friction
coefficient, caused by fluid injection at constant pressure, in 2D plane strain.
It reproduces the self-similar solution of
[Viesca (2021)](https://doi.org/10.1017/jfm.2021.825).

## Problem description

The fault is initially loaded by a uniform effective normal stress ``σ'_0`` and a
uniform shear stress ``τ_0 < f σ'_0``. At ``t = 0``, fluid is injected at ``x = 0``
with a constant pressure increase ``Δp``. The pore pressure diffuses along the fault:

```math
p(x, t) = Δp \, \mathrm{erfc}\left(\frac{|x|}{L(t)}\right), \qquad L(t) = \sqrt{α' t},
```

where ``α' = 4 α`` and ``α`` is the hydraulic diffusivity of the fault. The slipping
region grows with the nominal fluid front ``L(t)``: its half-length is
``R(t) = λ L(t)``, where the amplification factor ``λ`` only depends on the
stress-injection parameter

```math
T = \frac{f σ'_0 - τ_0}{f Δp},
```

through

```math
T = \frac{1}{π} \int_{-1}^{1} \frac{\mathrm{erfc}(λ |s|)}{\sqrt{1 - s^2}} \, \mathrm{d}s.
```

Critically stressed faults (``T \ll 1``) have ``λ \gg 1``: the rupture front
outpaces the fluid front. This example uses ``T = 0.1``, for which ``λ ≈ 3.64``.

## Dimensionless formulation

The script measures the stresses relative to the initial frictional strength, in
units of ``f Δp``, and the lengths and times in units of ``L(t_s)`` and ``t_s``,
the duration of the simulation. With ``f = 1`` and ``μ = 1``, the initial stresses are

```math
σ'_0 = 0, \qquad τ_0 = -T, \qquad p(x, t) = \mathrm{erfc}\left(\frac{|x|}{\sqrt{t}}\right).
```

The fault starts slipping where ``τ = f σ' = -p``, that is where ``p = T``, as in
the dimensional problem.

## Simulation

The amplification factor ``λ`` is computed from ``T`` with a Gauss–Chebyshev
quadrature of the integral above (`amplification_factor_2D` in the script). The
fault has a half-length ``1.1 λ`` (slightly larger than the slipping region at the
end of the simulation) and is discretized with 10,000 elements:

```julia
L = computeTDependentLength(T) # 1.1 λ
mesh = DDMesh1D(SVector(-L, 0.0), SVector(L, 0.0), n)

problem = ShearDDProblem(mesh; μ=μ)

addNormalStressIC!(problem, X -> σ₀ * ones(length(X)))     # σ₀ = 0
addShearStressIC!(problem, X -> -T * ones(length(X)))      # τ₀ = -T

fluid_pressure(X, time) = erfc.([norm(X[idx]) for idx in eachindex(X)] / sqrt(time))
addFluidCoupling!(problem, FunctionPressure(mesh, fluid_pressure))

addFrictionConstraint!(problem, ConstantFriction(f, μ / h)) # h = 1e-5
```

The simulation runs for 500 time steps, logarithmically spaced between ``t = 10^{-3}``
and ``t = 1``, to resolve the early stages of the rupture:

```julia
time_seq = round.(collect(exp10.(range(log10(t₀ + dt₀), stop=log10(tₑ), length=nₜ))); digits=6)
time_stepper = TimeSequence(time_seq; start_time=t₀, end_time=tₑ)

outputs = [CSVDomainOutput(mesh, "outputs/constant_friction_2D_T_$(T)_values/injection"),
           CSVMaximumOutput("outputs/constant_friction_2D_T_$(T)")]

run!(problem, time_stepper; output_initial=true, outputs=outputs)
```

After the simulation, the rupture front ``R(t)`` is located at each time step as the
outermost element where the fault slips (``τ ≈ f σ'``).

Run the example with:

```
julia --project=examples -t auto examples/constant-friction/2D/constant-friction-2D.jl 0.1
```

## Results

The rupture front grows as ``\sqrt{t}``, like the fluid front, at a distance about
3.6 times larger, in agreement with ``λ ≈ 3.64``:

![Rupture front and nominal fluid front in 2D](../assets/examples/constant-friction-2D-time.png)

The slip profiles at different times (left) collapse on a single curve (right) when
the distance is normalized by the rupture front ``R(t)`` and the slip by
``f Δp \sqrt{α' t} / μ``, which shows that the numerical solution is self-similar:

![Slip profiles in 2D](../assets/examples/constant-friction-2D-profile.png)
