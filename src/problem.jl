abstract type AbstractDDProblem{T<:Real} end

"""
    NormalDDProblem(mesh::DDMesh{T}; μ=1.0, ν=0.0, axisymmetric=false, transient=false)

Opening (mode I) problem solving for the normal displacement discontinuity `w`
(field `problem.w`) and the normal stress `σ` (field `problem.σ`) of the elements
of `mesh`. `μ` is the shear modulus and `ν` the Poisson's ratio of the medium.
With a [`DDMesh1D`](@ref), `axisymmetric=true` treats the mesh as the radial
profile of a penny-shaped crack.
"""
mutable struct NormalDDProblem{T<:Real} <: AbstractDDProblem{T}
    " The mesh for the problem"
    mesh::DDMesh{T}

    " The elastic shear modulus"
    μ::Float64

    " The Poisson's ratio"
    ν::Float64

    " The number of elements"
    n::Int

    " The number of degrees of freedom"
    n_dof::Int

    " A boolean to specify if the problem is transient"
    transient::Bool

    " Axisymmetric geometry"
    axisymmetric::Bool

    " The normal DD variable"
    w::Variable{T}

    " The normal stress"
    σ::AuxVariable{T}

    " Constraints"
    constraints::AbstractConstraint

    " Frictional constraint"
    friction::AbstractFriction

    " Cohesive zone"
    cohesive::AbstractCohesiveZone

    " Pressure coupling"
    fluid_coupling::AbstractFluidCoupling

    " Coordinate system"
    coord_type::String

    " Constructor"
    function NormalDDProblem(mesh::DDMesh{T}; transient::Bool=false, axisymmetric::Bool=false, μ::T=1.0, ν::T=0.0) where {T<:Real}
        # The 2D and axisymmetric kernels (1D mesh) do not depend on the Poisson's ratio
        if ((ν != 0.0) && isa(mesh, DDMesh1D))
            @warn "The Poisson's ratio is set ν ≠ 0 on a 1D mesh. Its value will be ignored!"
        end
        return new{T}(mesh, μ, ν, length(mesh.elems), length(mesh.elems), transient, axisymmetric,
            Variable(T, :w, length(mesh.elems)),
            AuxVariable(T, :σ, length(mesh.elems)),
            DefaultConstraint(),
            DefaultFriction(),
            DefaultCohesiveZone(),
            DefaultFluidCoupling(),
        )
    end
end

"""
    ShearDDProblem(mesh::DDMesh{T}; μ=1.0, ν=0.0, axisymmetric=false, transient=false)

Shear (fault slip) problem solving for the shear displacement discontinuity (slip)
`δ` (field `problem.δ`), the shear stress `τ` (field `problem.τ`) and the normal
stress `σ` (field `problem.σ`) of the elements of `mesh`. `μ` is the shear modulus
and `ν` the Poisson's ratio of the medium.

- With a [`DDMesh1D`](@ref), the problem is a 2D plane strain problem, or a 3D
  axisymmetric problem on the radial profile of the fault if `axisymmetric=true`.
- With a [`DDMesh2D`](@ref) and `ν = 0`, the two slip components decouple and a
  single slip component (aligned with the shear stress) is solved for.
- With a [`DDMesh2D`](@ref) and `ν ≠ 0`, the two slip components are solved for:
  values are stored as `[x-components; y-components]`, and initial conditions and
  constraints take a direction `:x` or `:y`.
"""
mutable struct ShearDDProblem{T<:Real} <: AbstractDDProblem{T}
    " The mesh for the problem"
    mesh::DDMesh{T}

    " The elastic shear modulus"
    μ::Float64

    " The Poisson's ratio"
    ν::Float64

    " The number of elements"
    n::Int

    " The number of degrees of freedom"
    n_dof::Int

    " A boolean to specify if the problem is transient"
    transient::Bool

    " Axisymmetric geometry"
    axisymmetric::Bool

    " The shear DD variables"
    δ::Variable{T}

    " The normal stress"
    σ::AuxVariable{T}

    " The shear stress"
    τ::AuxVariable{T}

    " A vector of Constraints"
    constraints::Vector{AbstractConstraint}

    " Frictional constraint"
    friction::AbstractFriction

    " Cohesive zone"
    cohesive::AbstractCohesiveZone

    " Pressure coupling"
    fluid_coupling::AbstractFluidCoupling

    " Constructor"
    function ShearDDProblem(mesh::DDMesh{T}; transient::Bool=false, axisymmetric::Bool=false, μ::T=1.0, ν::T=0.0) where {T<:Real}   
        if isa(mesh, DDMesh1D)
            # Check Poisson ratio and axisymmetric geometry
            if (ν != 0.0)
                @warn "The Poisson's ratio is set ν ≠ 0 on a 1D mesh. Its value will be ignored!"
            end
            return new{T}(mesh, μ, ν,  length(mesh.elems), length(mesh.elems), transient, axisymmetric,
                Variable(T, :δ, length(mesh.elems)),
                AuxVariable(T, :σ, length(mesh.elems)),
                AuxVariable(T, :τ, length(mesh.elems)),
                [DefaultConstraint()],
                DefaultFriction(),
                DefaultCohesiveZone(),
                DefaultFluidCoupling(),
            )
        else
            if (ν == 0.0)
                return new{T}(mesh, μ, ν,  length(mesh.elems), length(mesh.elems), transient, axisymmetric,
                    Variable(T, :δ, length(mesh.elems)),
                    AuxVariable(T, :σ, length(mesh.elems)),
                    AuxVariable(T, :τ, length(mesh.elems)),
                    [DefaultConstraint()],
                    DefaultFriction(),
                    DefaultCohesiveZone(),
                    DefaultFluidCoupling(),
                )
            else
                if (axisymmetric)
                    @warn "The Poisson's ratio is set ν ≠ 0 with an axisymmetric geometry. The axisymmetric geometry will be ignored!"
                end
                return new{T}(mesh, μ, ν,  length(mesh.elems), 2*length(mesh.elems), transient, axisymmetric,
                    Variable(T, :δ, 2*length(mesh.elems)),
                    AuxVariable(T, :σ, length(mesh.elems)),
                    AuxVariable(T, :τ, 2*length(mesh.elems)),
                    [DefaultConstraint(), DefaultConstraint()],
                    DefaultFriction(),
                    DefaultCohesiveZone(),
                    DefaultFluidCoupling(),
                )
            end
        end
    end
end

"""
    addNormalDDIC!(problem, func_ic::Function)

Set the initial normal displacement discontinuity with `func_ic(X)`, returning the
vector of values at the element centroids `X`.
"""
function addNormalDDIC!(problem::AbstractDDProblem{T}, func_ic::Function) where {T<:Real}
    if hasproperty(problem, :w)
        problem.w.func_ic = func_ic
    else
        throw(ErrorException("This problem doesn't have a normal DD!"))
    end
    return nothing
end

"""
    addShearDDIC!(problem, func_ic::Function)

Set the initial slip with `func_ic(X)` (or `func_ic(X, dir)` with `dir` being `:x`
or `:y` for a 3D problem with ``ν ≠ 0``), returning the vector of values at the
element centroids `X`.
"""
function addShearDDIC!(problem::AbstractDDProblem{T}, func_ic::Function) where {T<:Real}
    if hasproperty(problem, :δ)
        problem.δ.func_ic = func_ic
    else
        throw(ErrorException("This problem doesn't have a shear DD!"))
    end
    return nothing
end

"""
    addNormalStressIC!(problem, func_ic::Function)

Set the initial normal stress (positive in compression) with `func_ic(X)`,
returning the vector of values at the element centroids `X`.

# Example
```julia
addNormalStressIC!(problem, X -> ones(length(X)))
```
"""
function addNormalStressIC!(problem::AbstractDDProblem{T}, func_ic::Function) where {T<:Real}
    if hasproperty(problem, :σ)
        problem.σ.func_ic = func_ic
    else
        throw(ErrorException("This problem doesn't have a normal stress!"))
    end
    return nothing
end

"""
    addShearStressIC!(problem, func_ic::Function)

Set the initial shear stress with `func_ic(X)` (or `func_ic(X, dir)` with `dir`
being `:x` or `:y` for a 3D problem with ``ν ≠ 0``), returning the vector of values
at the element centroids `X`.
"""
function addShearStressIC!(problem::AbstractDDProblem{T}, func_ic::Function) where {T<:Real}
    if hasproperty(problem, :τ)
        problem.τ.func_ic = func_ic
    else
        throw(ErrorException("This problem doesn't have a shear shear!"))
    end
    return nothing
end

function applyNormalDDIC!(problem::AbstractDDProblem{T}) where {T<:Real}
    problem.w.value = problem.w.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)])
    problem.w.value_old = copy(problem.w.value)
    problem.σ.value = problem.σ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)])
    problem.σ.value_old = copy(problem.σ.value)
    return nothing
end

function applyShearDDIC!(problem::AbstractDDProblem{T}) where {T<:Real}
    if (problem.n == problem.n_dof) # 1D mesh or 2D axis symmetric 
        problem.δ.value = problem.δ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)])
        problem.δ.value_old = copy(problem.δ.value)
        problem.τ.value = problem.τ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)])
        problem.τ.value_old = copy(problem.τ.value)
    else
        problem.δ.value[1:problem.n] = problem.δ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)], :x)
        problem.δ.value_old[1:problem.n] = copy(problem.δ.value[1:problem.n])
        problem.δ.value[problem.n+1:2*problem.n] = problem.δ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)], :y)
        problem.δ.value_old[problem.n+1:2*problem.n] = copy(problem.δ.value[problem.n+1:2*problem.n])
        problem.τ.value[1:problem.n] = problem.τ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)], :x)
        problem.τ.value_old[1:problem.n] = copy(problem.τ.value[1:problem.n])
        problem.τ.value[problem.n+1:2*problem.n] = problem.τ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)], :y)
        problem.τ.value_old[problem.n+1:2*problem.n] = copy(problem.τ.value[problem.n+1:2*problem.n])
    end
    problem.σ.value = problem.σ.func_ic([problem.mesh.elems[i].X for i in eachindex(problem.mesh.elems)])
    problem.σ.value_old = copy(problem.σ.value)
    return nothing
end

function applyIC!(problem::AbstractDDProblem{T}) where {T<:Real}
    if isa(problem, NormalDDProblem)
        applyNormalDDIC!(problem)
    elseif isa(problem, ShearDDProblem)
        applyShearDDIC!(problem)
    end
    return nothing
end

function hasConstraint(problem::AbstractDDProblem{T})::Bool where {T<:Real}
    if isa(problem.constraints, Vector)
        return ~all(x->isa(x, DefaultConstraint), problem.constraints)
    else
        return ~isa(problem.constraints, DefaultConstraint)
    end
end

"""
    addConstraint!(problem, cst::AbstractConstraint[, dir::Symbol])

Add a constraint (e.g. a [`FunctionConstraint`](@ref)) to `problem`. For a 3D
[`ShearDDProblem`](@ref) with ``ν ≠ 0``, `dir` (`:x` or `:y`) gives the slip
component the constraint applies to.
"""
function addConstraint!(problem::NormalDDProblem{T}, cst::AbstractConstraint) where {T<:Real}
    problem.constraints = cst
    return nothing
end

function addConstraint!(problem::ShearDDProblem{T}, cst::AbstractConstraint) where {T<:Real}
    if (problem.n_dof > problem.n) # 2D shear
        throw(ErrorException("For 3D problem, please specify direction as a symbol: :x or :y."))
    end
    problem.constraints[1] = cst
    return nothing
end

function addConstraint!(problem::ShearDDProblem{T}, cst::AbstractConstraint, sym::Symbol) where {T<:Real}
    if isa(problem.mesh, DDMesh1D)
        throw(ErrorException("For 2D problem, you don't need to specify the direction!"))
    end
    if (sym == :x)
        problem.constraints[1] =  cst
    elseif (sym == :y)
        problem.constraints[2] =  cst
    else
        throw(ErrorException("No dimension noted $(sym)! Possible dimensions are ':x', or ':y'"))
    end
    return nothing
end

function hasFrictionConstraint(problem::AbstractDDProblem{T})::Bool where {T<:Real}
    return ~isa(problem.friction, DefaultFriction)
end

"""
    addFrictionConstraint!(problem, friction::AbstractFriction)

Add a frictional constraint ([`ConstantFriction`](@ref), [`SlipWeakeningFriction`](@ref)
or [`ConstantYield`](@ref)) to `problem`. A problem can have only one frictional constraint.
"""
function addFrictionConstraint!(problem::AbstractDDProblem{T}, friction::AbstractFriction) where {T<:Real}
    # Check if problem has friction
    if (hasFrictionConstraint(problem))
        throw(ErrorException("The problem already has a FrictionConstraint!"))
    end

    # Add FrictionConstraint
    problem.friction = friction

    return nothing
end

function hasCohesiveZoneConstraint(problem::AbstractDDProblem{T})::Bool where {T<:Real}
    return ~isa(problem.cohesive, DefaultCohesiveZone)
end

"""
    addCohesiveZoneConstraint!(problem, cohesive::AbstractCohesiveZone)

Add a cohesive zone constraint (e.g. [`DugdaleCohesiveZone`](@ref)) to `problem`.
A problem can have only one cohesive zone constraint.
"""
function addCohesiveZoneConstraint!(problem::AbstractDDProblem{T}, cohesive::AbstractCohesiveZone) where {T<:Real}
    # Check if problem has cohesive
    if (hasCohesiveZoneConstraint(problem))
        throw(ErrorException("The problem already has a CohesiveZoneConstraint!"))
    end

    # Add CohesiveZoneConstraint
    problem.cohesive = cohesive

    return nothing
end

function hasFluidCoupling(problem::AbstractDDProblem{T})::Bool where {T<:Real}
    return ~isa(problem.fluid_coupling, DefaultFluidCoupling)
end

"""
    addFluidCoupling!(problem, pp::AbstractFluidCoupling)

Couple `problem` to a pore fluid pressure (e.g. [`FunctionPressure`](@ref)).
A problem can have only one fluid coupling.
"""
function addFluidCoupling!(problem::AbstractDDProblem{T}, pp::AbstractFluidCoupling) where {T<:Real}
    # Check if FluidCoupling is not empty
    if (hasFluidCoupling(problem))
        throw(ErrorException("The problem already has a FluidCoupling!"))
    end

    # Add FluidCoupling
    problem.fluid_coupling = pp

    return nothing
end

function reinit!(problem::AbstractDDProblem{T}) where {T<:Real}
    # Normal DD and stress
    if hasproperty(problem, :w)
        problem.w.value_old = copy(problem.w.value)
    end
    if hasproperty(problem, :σ)
        problem.σ.value_old = copy(problem.σ.value)
    end
    # Shear DD and stress
    if hasproperty(problem, :δ)
        problem.δ.value_old = copy(problem.δ.value)
    end
    if hasproperty(problem, :τ)
        problem.τ.value_old = copy(problem.τ.value)
    end
    # Fluid coupling
    if hasFluidCoupling(problem)
        problem.fluid_coupling.p_old = copy(problem.fluid_coupling.p)
    end
    return nothing
end

" Reset the problem to its last converged state (after a failed time step)"
function restoreOldState!(problem::AbstractDDProblem{T}) where {T<:Real}
    for sym in (:w, :σ, :δ, :τ)
        if hasproperty(problem, sym)
            var = getproperty(problem, sym)
            var.value = copy(var.value_old)
        end
    end
    return nothing
end

function Base.show(io::IO, problem::AbstractDDProblem{T}) where {T<:Real}
    # Julia information
    versioninfo(io)
    @printf(io, "\n")

    # Paralelism
    @printf(io, "Parallelism:\n")
    @printf(io, "  Num threads: %i\n\n", Threads.nthreads())

    # Mesh
    show(io, problem.mesh)
end
