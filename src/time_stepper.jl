abstract type AbstractTimeStepper{T<:Real} end

function cutBackTimeStep(ts::AbstractTimeStepper{T}, dt::T) where {T<:Real}
    return ts.cutback_factor * dt
end

"""
    ConstantDT(start_time::T, end_time::T, n::Int; growth_factor=2.0, cutback_factor=0.5, tol=1.0e-08)

Time stepper with a constant time step size `dt = (end_time - start_time) / n`.
After a time step was cut back, the time step size grows again by `growth_factor`
until it reaches `dt`.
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

    " Cutback factor after a failed solve"
    cutback_factor::T

    " Tolerance"
    tol::T

    " Constructor"
    function ConstantDT(start_time::T, end_time::T, n::Int; growth_factor::T=2.0, cutback_factor::T=0.5, tol::T=1.0e-08) where {T<:Real}
        dt = (end_time - start_time) / n
        return new{T}(start_time, end_time, dt, growth_factor, cutback_factor, tol)
    end
end

function getCurrentTimeStep(ts::ConstantDT{T}, t_old::T, dt_old::T, time_step::Int) where {T<:Real}
    if time_step < 2
        return ts.dt
    end
    dt = min(ts.growth_factor * dt_old, ts.dt)
    if t_old + dt > ts.end_time
        dt = ts.end_time - t_old
    end

    return dt
end

"""
    TimeSequence(time_seq::Vector{T}; start_time=time_seq[1], end_time=time_seq[end], cutback_factor=0.5, tol=1.0e-08)

Time stepper following the sorted sequence of times `time_seq`. `start_time` is
prepended to the sequence if it is smaller than the first time of the sequence, and
`end_time` is appended if it is larger than the last time of the sequence. After a
time step was cut back, the next time step ends at the next time of the sequence.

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

    " Cutback factor after a failed solve"
    cutback_factor::T

    " Tolerance"
    tol::T

    " Constructor"
    function TimeSequence(time_seq::Vector{T}; start_time::T=time_seq[1], end_time::T=time_seq[end], cutback_factor::T=0.5, tol::T=1.0e-08) where {T<:Real}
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

        return new{T}(start_time, end_time, time_seq, cutback_factor, tol)
    end
end

function getCurrentTimeStep(ts::TimeSequence{T}, t_old::T, dt_old::T, time_step::Int) where {T<:Real}
    # Step to the next time of the sequence (t_old may lie between two times of the
    # sequence after a time step was cut back)
    idx = findfirst(t -> t > t_old + ts.tol, ts.time_seq)
    dt = isnothing(idx) ? ts.end_time - t_old : ts.time_seq[idx] - t_old
    if t_old + dt > ts.end_time
        dt = ts.end_time - t_old
    end

    return dt
end