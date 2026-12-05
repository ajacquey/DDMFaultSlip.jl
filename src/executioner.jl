abstract type AbstractExecutioner{T<:Real} end

mutable struct SteadyExecutioner{T<:Real} <: AbstractExecutioner{T}
    " Time step number"
    time_step::Int

    " Current time"
    time::T

    " Old time"
    time_old::T

    " Current time step size"
    dt::T

    " Solve converged?"
    converged::Bool

    " Constructor"
    function SteadyExecutioner(T::DataType)
        return new{T}(0, 0.0, 0.0, 0.0, true)
    end
end

function advanceTime!(exec::SteadyExecutioner{T}) where {T<:Real}
    # Update time step
    exec.time_step = exec.time_step + 1
    # Update time old
    exec.time_old = exec.time
    # Update time
    exec.time = 1.0
    # Update dt
    exec.dt = exec.time - exec.time_old

    return nothing
end

mutable struct TransientExecutioner{T<:Real} <: AbstractExecutioner{T}
    " Time step number"
    time_step::Int

    " Current time"
    time::T

    " Old time"
    time_old::T

    " Current time step size"
    dt::T

    " Solve converged?"
    converged::Bool

    " Maximum time step size while recovering from a cutback (Inf otherwise)"
    dt_cap::T

    " Number of consecutive converged solves since the last cutback"
    n_converged::Int

    " Constructor"
    function TransientExecutioner(time_stepper::AbstractTimeStepper{T}) where {T<:Real}
        return new{T}(0, time_stepper.start_time, time_stepper.start_time, 0.0, true, T(Inf), 0)
    end
end

function advanceTime!(exec::TransientExecutioner{T}, time_stepper::AbstractTimeStepper{T}) where {T<:Real}
    if exec.converged
        # Update time step
        exec.time_step = exec.time_step + 1
        # Update time old
        exec.time_old = exec.time
        # Recovery after a cutback: keep the time step size until enough consecutive
        # solves converged, then grow it after each converged solve that used the
        # full time step size (and not a step shortened to land on a target time)
        if isfinite(exec.dt_cap)
            exec.n_converged += 1
            if (exec.n_converged >= time_stepper.growth_steps) && (exec.dt >= exec.dt_cap - time_stepper.tol)
                exec.dt_cap *= time_stepper.growth_factor
            end
            if exec.dt_cap >= referenceTimeStep(time_stepper, exec.time_old) - time_stepper.tol
                # Fully recovered
                exec.dt_cap = T(Inf)
                exec.n_converged = 0
            end
        end
        # Update time step
        exec.dt = getCurrentTimeStep(time_stepper, exec.time_old, exec.dt_cap)
    else
        # Update time step
        exec.dt = cutBackTimeStep(time_stepper, exec.dt)
        exec.dt_cap = exec.dt
        exec.n_converged = 0
    end

    # Update time
    exec.time = exec.time_old + exec.dt

    return nothing
end

function printTimeStepInfo(exec::TransientExecutioner{T}) where {T<:Real}
    @printf("\nTime Step %i, time = %.6f, dt = %.6f\n", exec.time_step, exec.time, exec.dt)
    return nothing
end
