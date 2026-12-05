module DDMFaultSlip

using StaticArrays
using SparseArrays
using SpecialFunctions
using LinearAlgebra
using Statistics: mean
using InteractiveUtils
using Printf
using HMatrices
using HMatrices: ClusterTree, StrongAdmissibilityStd, PartialACA
using IterativeSolvers
using TimerOutputs
using WriteVTK
using DelimitedFiles

include("mesh.jl")
export Point2D, Point3D, DDMesh, DDMesh1D, DDMesh2D

include("collocation.jl")
export DD3DShearElasticMatrix

include("time_stepper.jl")
export ConstantDT
export TimeSequence

include("executioner.jl")

include("variable.jl")

include("constraints/constraint.jl")
export FunctionConstraint

include("constraints/friction.jl")
export ConstantYield
export ConstantFriction
export SlipWeakeningFriction

include("constraints/cohesive_zone.jl")
export DugdaleCohesiveZone

include("fluid_coupling.jl")
export FunctionPressure

include("problem.jl")
export NormalDDProblem, ShearDDProblem
export addNormalDDIC!, addShearDDIC!, addNormalStressIC!, addShearStressIC!
export addConstraint!
export addFrictionConstraint!
export addCohesiveZoneConstraint!
export addFluidCoupling!


include("solver.jl")
export DDSolver

include("assembly.jl")

include("outputs.jl")
export VTKDomainOutput
export CSVDomainOutput
export CSVMaximumOutput

"""
    run!(problem; kwargs...)

Solve the steady-state (single load step) `problem`. See the transient method
below for the keyword arguments.
"""
function run!(problem::AbstractDDProblem{T};
    outputs::Vector{<:AbstractOutput}=Vector{AbstractOutput}(undef, 0),
    log::Bool=true, linear_log::Bool=false, output_initial::Bool=false,
    pc::Bool=true, pc_atol::T=1.0e-01, pc_refresh_it::Int64=10, pc_lin_rtol::T=1.0e-06,
    nl_max_it::Int64=100, nl_abs_tol::T=1.0e-10, nl_rel_tol::T=1.0e-10,
    l_solver::String="idrs", l_max_it::Int64=1000, l_abs_tol::T=1.0e-10, l_rel_tol::T=1.0e-10,
    hmat_eta::T=2.0, hmat_atol::T=1.0e-06) where {T<:Real}
    # Timer
    timer = TimerOutput()

    # Initialize solver
    @timeit timer "Initialize Solver" solver = DDSolver(problem;
        hmat_eta=hmat_eta, hmat_atol=hmat_atol,
        pc, pc_atol, pc_refresh_it, pc_lin_rtol,
        nl_max_it=nl_max_it, nl_abs_tol=nl_abs_tol, nl_rel_tol=nl_rel_tol,
        l_solver=l_solver, l_max_it=l_max_it, l_abs_tol=l_abs_tol, l_rel_tol=l_rel_tol
    )

    # Display some information about simulation
    if log
        @timeit timer "Priting simulation information" begin
            show(problem)
            show(solver)
        end
    end

    # Apply ICs
    @timeit timer "Apply Initial Conditions" applyIC!(problem)

    # Steady-state problem
    exec = SteadyExecutioner(T)

    # Initialize outputs
    if ~isempty(outputs)
        @timeit timer "Initialize Outputs" initializeOutputs!(outputs, problem, exec, output_initial)
    end

    # Steady state problem
    exec.converged = solve!(solver, problem, 0.0, timer; log=log, linear_log=linear_log)

    if exec.converged
        # Update "fake" executioner
        advanceTime!(exec)

        # Execute outputs
        if ~isempty(outputs)
            @timeit timer "Execute Outputs" executeOutputs!(outputs, problem, exec, output_initial)
        end
    else
        throw(ErrorException("Simulation failed!"))
    end

    # End of simulation information - TimerOutputs
    if log
        print_timer(timer, title="Performance graph")
        println()
    end

    return nothing
end

"""
    run!(problem, time_stepper; kwargs...)

Solve the transient `problem` over the time steps given by `time_stepper`
([`ConstantDT`](@ref) or [`TimeSequence`](@ref)). Failed time steps are retried
from the last converged state, with the time step size multiplied by the
`cutback_factor` of `time_stepper`. After a cutback, the time step size is kept
until `growth_steps` consecutive time steps converged, and then multiplied by the
`growth_factor` of `time_stepper` after each converged time step, until it is back
to the time step of `time_stepper`.

# Keyword arguments
- `outputs::Vector{<:AbstractOutput}`: outputs executed after each time step.
- `output_initial=false`: also execute the outputs for the initial state.
- `log=true`: print simulation information and nonlinear residuals.
- `linear_log=false`: print linear solver information.
- `nl_max_it=100`, `nl_abs_tol=1.0e-10`, `nl_rel_tol=1.0e-10`: maximum number of
  iterations and tolerances of the Newton solver.
- `l_solver="idrs"`: linear solver (`"idrs"`, `"gmres"` or `"bicgstabl"`).
- `l_max_it=1000`, `l_abs_tol=1.0e-10`, `l_rel_tol=1.0e-10`: maximum number of
  iterations and tolerances of the linear solver.
- `pc=true`: use a hierarchical LU preconditioner.
- `pc_atol=1.0e-01`: compression tolerance of the hierarchical LU preconditioner.
- `pc_refresh_it=10`: recompute the preconditioner when the last linear solve
  needed more iterations than this.
- `pc_lin_rtol=1.0e-06`: recompute the preconditioner when the true relative
  residual of the last linear solve is above this tolerance.
- `hmat_eta=2.0`, `hmat_atol=1.0e-06`: admissibility parameter and compression
  tolerance of the hierarchical elastic matrix.
- `dt_min=1.0e-14`: the simulation fails if the time step is cut below this value.
"""
function run!(problem::AbstractDDProblem{T}, time_stepper::AbstractTimeStepper{T};
    outputs::Vector{<:AbstractOutput}=Vector{AbstractOutput}(undef, 0),
    log::Bool=true, linear_log::Bool=false, output_initial::Bool=false,
    pc::Bool=true, pc_atol::T=1.0e-01, pc_refresh_it::Int64=10, pc_lin_rtol::T=1.0e-06,
    nl_max_it::Int64=100, nl_abs_tol::T=1.0e-10, nl_rel_tol::T=1.0e-10,
    l_solver::String="idrs", l_max_it::Int64=1000, l_abs_tol::T=1.0e-10, l_rel_tol::T=1.0e-10,
    hmat_eta::T=2.0, hmat_atol::T=1.0e-06, dt_min::T=1.0e-14) where {T<:Real}
    # Timer
    timer = TimerOutput()

    # Initialize solver
    @timeit timer "Initialize Solver" solver = DDSolver(problem;
        hmat_eta=hmat_eta, hmat_atol=hmat_atol,
        pc, pc_atol, pc_refresh_it, pc_lin_rtol,
        nl_max_it=nl_max_it, nl_abs_tol=nl_abs_tol, nl_rel_tol=nl_rel_tol,
        l_solver=l_solver, l_max_it=l_max_it, l_abs_tol=l_abs_tol, l_rel_tol=l_rel_tol
    )

    # Display some information about simulation
    if log
        @timeit timer "Priting simulation information" begin
            show(problem)
            show(solver)
        end
    end

    # Apply ICs
    @timeit timer "Apply Initial Conditions" applyIC!(problem)

    # Transient problem
    exec = TransientExecutioner(time_stepper)
    if log
        printTimeStepInfo(exec)
    end

    # Initialize outputs
    if ~isempty(outputs)
        @timeit timer "Initialize Outputs" initializeOutputs!(outputs, problem, exec, output_initial)
    end

    exec.converged = true
    while exec.time < (time_stepper.end_time - time_stepper.tol)
        if exec.converged
            # Save old state
            @timeit timer "Reinitialize problem" reinit!(problem)
        else
            # Restart the failed time step from the last converged state
            restoreOldState!(problem)
            reinit!(solver; end_time_step=true)
        end
        # Update transient executioner (cuts back the time step after a failed solve)
        advanceTime!(exec, time_stepper)

        # Print time step information
        if log
            printTimeStepInfo(exec)
        end

        # Pressure update
        computePressureCoupling!(problem, exec.time, timer)
        # Transient problem
        exec.converged = solve!(solver, problem, exec.dt, timer; log=log, linear_log=linear_log)

        if exec.converged
            # Execute outputs
            if ~isempty(outputs)
                @timeit timer "Execute Outputs" executeOutputs!(outputs, problem, exec, output_initial)
            end

            # Reinit solver
            @timeit timer "Reinitialize Solver" reinit!(solver; end_time_step=true)
        end

        if exec.dt < dt_min
            throw(ErrorException("Simulation failed!"))
        end
    end

    # End of simulation information - TimerOutputs
    if log
        print_timer(timer, title="Performance graph")
        println()
    end

    return nothing
end

export run!
end
