# [Constant friction, 3D axisymmetric](@id example-cf-3d-as)

Script: [`examples/constant-friction/3D/constant-friction-3D-as.jl`](https://github.com/ajacquey/DDMFaultSlip.jl/blob/main/examples/constant-friction/3D/constant-friction-3D-as.jl)

This example is the 3D counterpart of the [2D example](@ref example-cf-2d): a planar
fault with a constant friction coefficient, in a 3D medium, slips in response to
fluid injected at a point at a constant rate. The slipping region is a circle,
which is modelled with an axisymmetric mesh of its radius. The example reproduces
the self-similar solution of
[Sáez, Lecampion, Bhattacharya & Viesca (2022)](https://doi.org/10.1016/j.jmps.2021.104754) and
[Viesca (2025)](https://doi.org/10.1017/jfm.2025.10593).

## Problem description

The fault is initially loaded by a uniform effective normal stress ``σ'_0`` and a
uniform shear stress ``τ_0 < f σ'_0``. At ``t = 0``, fluid is injected at ``r = 0``
at a constant rate. The pore pressure diffuses radially along the fault:

```math
p(r, t) = Δp_\star \, E_1\left(\frac{r^2}{L(t)^2}\right), \qquad L(t) = \sqrt{α' t},
```

where ``E_1`` is the exponential integral, ``Δp_\star`` is a characteristic pressure
proportional to the injection rate, and ``α' = 4 α`` with ``α`` the hydraulic
diffusivity of the fault. The radius of the slipping region grows as
``R(t) = λ L(t)``, where ``λ`` only depends on the stress-injection parameter

```math
T = \frac{f σ'_0 - τ_0}{f Δp_\star},
```

through

```math
T = 2 - γ + \frac{2 λ^2}{3} \, {}_2F_2\left(1, 1; 2, \tfrac{5}{2}; -λ^2\right) - \ln\left(4 λ^2\right),
```

where ``γ`` is the Euler–Mascheroni constant and ``{}_2F_2`` is a generalized
hypergeometric function. This example uses ``T = 0.1``, for which ``λ ≈ 2.30``.

## Dimensionless formulation

As in the [2D example](@ref example-cf-2d), the stresses are measured relative to
the initial frictional strength, in units of ``f Δp_\star``, and the lengths and
times in units of ``L(t_s)`` and ``t_s``:

```math
σ'_0 = 0, \qquad τ_0 = -T, \qquad p(r, t) = E_1\left(\frac{r^2}{t}\right).
```

## Simulation

The amplification factor ``λ`` is computed with a root finding algorithm
(`amplification_factor_3D` in the script, using
[HypergeometricFunctions.jl](https://github.com/JuliaMath/HypergeometricFunctions.jl)
and [Roots.jl](https://github.com/JuliaMath/Roots.jl)). The mesh discretizes the
radius of the fault, from its center to ``R = 1.1 λ``, with 10,000 elements, and the
problem is created with `axisymmetric=true`:

```julia
R = computeTDependentLength(T) # 1.1 λ
mesh = DDMesh1D(SVector(0.0, 0.0), SVector(R, 0.0), n)

problem = ShearDDProblem(mesh; axisymmetric=true)

addNormalStressIC!(problem, X -> σ₀ * ones(length(X)))     # σ₀ = 0
addShearStressIC!(problem, X -> -T * ones(length(X)))      # τ₀ = -T

fluid_pressure(X, time) = expint.([norm(X[idx])^2 for idx in eachindex(X)] / time)
addFluidCoupling!(problem, FunctionPressure(mesh, fluid_pressure))

addFrictionConstraint!(problem, ConstantFriction(f, μ / h)) # h = 1e-5
```

The time stepping and the outputs are the same as in the
[2D example](@ref example-cf-2d): 500 time steps, logarithmically spaced between
``t = 10^{-3}`` and ``t = 1``.

Run the example with:

```
julia --project=examples -t auto examples/constant-friction/3D/constant-friction-3D-as.jl 0.1
```

## Results

The rupture front grows as ``\sqrt{t}``, at a distance about 2.3 times larger than
the fluid front, in agreement with ``λ ≈ 2.30``:

![Rupture front and nominal fluid front in 3D](../assets/examples/constant-friction-3D-as-time.png)

The slip is maximum at the injection point. The slip profiles (left) collapse on a
single curve (right) when the radial distance is normalized by ``R(t)`` and the slip
by ``f Δp_\star L(t) / μ``:

![Slip profiles in 3D](../assets/examples/constant-friction-3D-as-profile.png)
