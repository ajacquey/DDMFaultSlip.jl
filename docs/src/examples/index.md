# [Examples](@id examples-section)

The [`examples`](https://github.com/ajacquey/DDMFaultSlip.jl/tree/main/examples)
folder of the repository contains simulations of injection-induced aseismic slip
that reproduce reference solutions from the literature:

| Example | Geometry | Friction | Reference solution |
|:--------|:---------|:---------|:-------------------|
| [Constant friction, 2D](@ref example-cf-2d) | 2D plane strain | constant | Viesca (2021) |
| [Constant friction, 3D axisymmetric](@ref example-cf-3d-as) | 3D axisymmetric | constant | Sáez et al. (2022), Viesca (2025) |
| [Linear slip-weakening friction, 2D](@ref example-sw-2d) | 2D plane strain | linear slip weakening | Garagash & Germanovich (2012) |
| [Linear slip-weakening friction, 3D axisymmetric](@ref example-sw-3d-as) | 3D axisymmetric | linear slip weakening | Sáez & Lecampion (2024) |

Unlike the [tutorial](@ref tutorial-injection), these simulations use fine meshes
and many time steps, so they are not run when the documentation is built. Each
page describes the problem, the main parts of the script and the results.

## Running the examples

The examples have their own environment, `examples/Project.toml`. From the root of
the repository:

```
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples -t auto examples/constant-friction/2D/constant-friction-2D.jl 0.1
```

For the constant friction examples, the command line argument is the value of the
stress-injection parameter ``T``. The slip-weakening examples set their parameters
at the top of the script. Outputs are written in an `outputs` folder next
to the script:

- one CSV file per time step with the values of the elements (`*_values/injection_<i>.csv`),
- one CSV file with the maximum values at each time step, to which the scripts add
  the position of the rupture front (`R_r`) after the simulation.

The figures are made with the Python scripts in the same folder (requires `numpy`
and `matplotlib`), run from the folder of the example:

```
cd examples/constant-friction/2D
python constant-friction-2D.py
```
