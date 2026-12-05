abstract type AbstractTimeStepper{T<:Real} end

function cutBackTimeStep(ts::AbstractTimeStepper{T}, dt::T) where {T<:Real}
    return ts.cutback_factor * dt
end

"""
    getCurrentTimeStep(ts, t_old, dt_cap)

Time step size starting from `t_old`: the step of the time stepper
(see `nominalTimeStep`), limited by `dt_cap` while the time step recovers from a
cutback (`dt_cap = Inf` otherwise) and by the end time. A time step ending within
`ts.tol` of the target time of the time stepper is extended to that time.
"""
function getCurrentTimeStep(ts::AbstractTimeStepper{T}, t_old::T, dt_cap::T) where {T<:Real}
    # Time step to the next target time of the time stepper
    dt_target = min(nominalTimeStep(ts, t_old), ts.end_time - t_old)
    dt = min(dt_cap, dt_target)
    # Avoid tiny time steps due to round-off errors
    if dt_target - dt < ts.tol
        dt = dt_target
    end

    return dt
end

"""
    ConstantDT(start_time::T, end_time::T, n::Int; growth_factor=2.0, growth_steps=2, cutback_factor=0.5, tol=1.0e-08)

Time stepper with a constant time step size `dt = (end_time - start_time) / n`.

A failed time step is retried with a time step size multiplied by `cutback_factor`.
After a cutback, the time step size that converged is kept until `growth_steps`
consecutive time steps converged. The time step size is then multiplied by
`growth_factor` after each converged time step, without stepping over the times
`start_time + k * dt`, until it reaches `dt`. The time steps therefore always come
back to the regular time grid.
"""
struct ConstantDT{T<:Real} <: AbstractTimeStepper{T}
    " Start time"
    start_time::T

    " End time"
    end_time::T

    " Time step size"
    dt::T

    " Growth factor after a successful solve"
    growth_factor::T

    " Number of consecutive successful solves after a cutback before growing the time step"
    growth_steps::Int

    " Cutback factor after a failed solve"
    cutback_factor::T

    " Tolerance"
    tol::T

    " Constructor"
    function ConstantDT(start_time::T, end_time::T, n::Int; growth_factor::T=2.0, growth_steps::Int=2, cutback_factor::T=0.5, tol::T=1.0e-08) where {T<:Real}
        dt = (end_time - start_time) / n
        return new{T}(start_time, end_time, dt, growth_factor, growth_steps, cutback_factor, tol)
    end
end

# Time step to the next time of the grid start_time + k * dt (t_old may lie between
# two times of the grid after a time step was cut back)
function nominalTimeStep(ts::ConstantDT{T}, t_old::T) where {T<:Real}
    k = floor((t_old - ts.start_time + ts.tol) / ts.dt) + 1
    return ts.start_time + k * ts.dt - t_old
end

referenceTimeStep(ts::ConstantDT{T}, t_old::T) where {T<:Real} = ts.dt

"""
    TimeSequence(time_seq::Vector{T}; start_time=time_seq[1], end_time=time_seq[end], growth_factor=2.0, growth_steps=2, cutback_factor=0.5, tol=1.0e-08)

Time stepper following the sorted sequence of times `time_seq`. `start_time` is
prepended to the sequence if it is smaller than the first time of the sequence, and
`end_time` is appended if it is larger than the last time of the sequence.

A failed time step is retried with a time step size multiplied by `cutback_factor`.
After a cutback, the time step size that converged is kept until `growth_steps`
consecutive time steps converged. The time step size is then multiplied by
`growth_factor` after each converged time step, without stepping over the times of
the sequence, until it reaches the spacing of the sequence.

# Example
```julia
# 100 logarithmically spaced time steps between 1e-3 and 1
time_stepper = TimeSequence(exp10.(range(-3, 0, length=100)); start_time=0.0)
```
"""
struct TimeSequence{T<:Real} <: AbstractTimeStepper{T}
    " Start time"
    start_time::T

    " End time"
    end_time::T

    " Time sequence"
    time_seq::Vector{T}

    " Growth factor after a successful solve"
    growth_factor::T

    " Number of consecutive successful solves after a cutback before growing the time step"
    growth_steps::Int

    " Cutback factor after a failed solve"
    cutback_factor::T

    " Tolerance"
    tol::T

    " Constructor"
    function TimeSequence(time_seq::Vector{T}; start_time::T=time_seq[1], end_time::T=time_seq[end], growth_factor::T=2.0, growth_steps::Int=2, cutback_factor::T=0.5, tol::T=1.0e-08) where {T<:Real}
        if (~issorted(time_seq))
            throw(DomainError(time_seq, "Time sequence need to be sorted!"))
        end

        # Work on a copy: the sequence passed by the user is not modified
        time_seq = copy(time_seq)

        # Check that starting time is either first elem or lower
        if (start_time > time_seq[1])
            throw(DomainError(start_time, "Start time should be smaller or equal than first time in sequence!"))
        elseif (start_time < time_seq[1])
            pushfirst!(time_seq, start_time)
        end

        # Check that end time is either last elem or bigger
        if (end_time < time_seq[end])
            throw(DomainError(end_time, "End time should be bigger or equal than last time in sequence!"))
        elseif (end_time > time_seq[end])
            push!(time_seq, end_time)
        end

        return new{T}(start_time, end_time, time_seq, growth_factor, growth_steps, cutback_factor, tol)
    end
end

# Index of the next time of the sequence after t_old (t_old may lie between two
# times of the sequence after a time step was cut back)
nextTimeIndex(ts::TimeSequence{T}, t_old::T) where {T<:Real} = findfirst(t -> t > t_old + ts.tol, ts.time_seq)

function nominalTimeStep(ts::TimeSequence{T}, t_old::T) where {T<:Real}
    idx = nextTimeIndex(ts, t_old)
    return isnothing(idx) ? ts.end_time - t_old : ts.time_seq[idx] - t_old
end

# Spacing of the sequence around t_old: a recovering time step that reaches it is
# fully recovered
function referenceTimeStep(ts::TimeSequence{T}, t_old::T) where {T<:Real}
    idx = nextTimeIndex(ts, t_old)
    if isnothing(idx)
        return T(Inf)
    end
    return ts.time_seq[idx] - ts.time_seq[max(idx - 1, 1)]
end
