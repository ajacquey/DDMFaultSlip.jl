module TestRegressions

using DDMFaultSlip
using StaticArrays
using Test

# Opening of a 2D crack by a uniform pressure p(t) = t, with a pressure function
# recording the times at which it is evaluated (one evaluation per attempted time
# step). The pressure is NaN the first time it is evaluated at one of `fail_times`,
# which makes that time step fail.
function opening_by_pressure(time_stepper; fail_times=Float64[])
    mesh = DDMesh1D(SVector(-1.0, 0.0), SVector(1.0, 0.0), 50)
    problem = NormalDDProblem(mesh; μ=1.0)
    times = Float64[]
    failed_times = Float64[]
    function pressure(X, t)
        idx = findfirst(tf -> isapprox(t, tf; atol=1.0e-12), fail_times)
        failed = !isnothing(idx) && !(fail_times[idx] in failed_times)
        failed && push!(failed_times, fail_times[idx])
        push!(times, t)
        return failed ? fill(NaN, length(X)) : t * ones(length(X))
    end
    addFluidCoupling!(problem, FunctionPressure(mesh, pressure))
    run!(problem, time_stepper; log=false, nl_max_it=3)
    return problem, times
end

@testset "Regressions" begin
    mesh = DDMesh1D(SVector(-1.0, 0.0), SVector(1.0, 0.0), 50)

    @testset "Warning for ν ≠ 0 on a 1D mesh" begin
        @test_logs (:warn, r"Poisson") ShearDDProblem(mesh; ν=0.25)
        @test_logs (:warn, r"Poisson") NormalDDProblem(mesh; ν=0.25)
        @test_logs (:warn, r"Poisson") NormalDDProblem(mesh; ν=0.25, axisymmetric=true)
        @test_logs NormalDDProblem(mesh; ν=0.0)
    end

    @testset "Exported names are defined" begin
        @test all(name -> isdefined(DDMFaultSlip, name), names(DDMFaultSlip))
    end

    @testset "Error message of a failed cohesive zone update" begin
        cst = DugdaleCohesiveZone(1.0, 0.5, 0.1, 1.0e5; max_iter=0)
        @test_throws "Plastic update failed after 0 iterations!" DDMFaultSlip.returnMap(cst, 2.0, SVector(0.0, 0.0))
    end

    @testset "Steady-state friction" begin
        # Uniform shear stress above the frictional strength: the fault slips until
        # τ = f σ, i.e. under a uniform stress drop of 0.1
        mesh = DDMesh1D(SVector(-1.0, 0.0), SVector(1.0, 0.0), 100)
        x = [elem.X[1] for elem in mesh.elems]
        for η in (0.0, 0.01)
            problem = ShearDDProblem(mesh)
            addNormalStressIC!(problem, X -> ones(length(X)))
            addShearStressIC!(problem, X -> 0.7 * ones(length(X)))
            addFrictionConstraint!(problem, ConstantFriction(0.6, 1.0e5; η=η))
            run!(problem; log=false)
            @test all(isfinite, problem.δ.value)
            @test isapprox(problem.τ.value, 0.6 * ones(length(x)); atol=1.0e-04)
            @test isapprox(problem.δ.value, 0.1 * sqrt.(1.0 .- x .^ 2); rtol=2.0e-02)
        end
    end

    @testset "TimeSequence" begin
        # The sequence passed by the user is not modified
        seq = [1.0, 1.5, 3.0]
        ts = TimeSequence(seq)
        @test seq == [1.0, 1.5, 3.0]
        @test ts.time_seq == [1.0, 1.5, 3.0]
        @test TimeSequence(seq; start_time=0.0).time_seq == [0.0, 1.0, 1.5, 3.0]
        @test TimeSequence(seq; end_time=4.0).time_seq == [1.0, 1.5, 3.0, 4.0]

        # The time steps end at the times of the sequence
        _, times = opening_by_pressure(TimeSequence([1.0, 1.5, 3.0]))
        @test times ≈ [1.5, 3.0]

        # After a cutback, the time step size is kept for two converged time steps,
        # then doubled after each converged time step without stepping over the
        # times of the sequence
        _, times = opening_by_pressure(TimeSequence([1.0, 1.5, 3.0]; cutback_factor=0.25); fail_times=[1.5])
        @test times ≈ [1.5, 1.125, 1.25, 1.5, 2.0, 3.0]

        # Consecutive cutbacks: the recovery starts from the last cut time step
        _, times = opening_by_pressure(TimeSequence([0.0, 1.0, 2.0]); fail_times=[1.0, 0.5])
        @test times ≈ [1.0, 0.5, 0.25, 0.5, 1.0, 2.0]

        # Failure during the recovery: the time step is cut back again and the
        # recovery restarts. The step shortened to land on t = 1.0 does not grow the
        # time step size.
        _, times = opening_by_pressure(TimeSequence([0.0, 1.0, 2.0]; cutback_factor=0.25); fail_times=[1.0, 0.5])
        @test times ≈ [1.0, 0.25, 0.5, 0.3125, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0]
    end

    @testset "Failed time step" begin
        # Reference solution without failure
        ref, _ = opening_by_pressure(ConstantDT(0.0, 1.0, 2))

        # The failed time step is retried with the time stepper's cutback factor,
        # from the last converged state
        problem, times = opening_by_pressure(ConstantDT(0.0, 1.0, 2; cutback_factor=0.25); fail_times=[0.5])
        @test times ≈ [0.5, 0.125, 0.25, 0.5, 1.0]
        @test all(isfinite, problem.w.value)
        @test isapprox(problem.w.value, ref.w.value; rtol=1.0e-06)

        # With growth_steps=1, the time step grows right after the first converged
        # time step, and comes back to the time grid of ConstantDT
        _, times = opening_by_pressure(ConstantDT(0.0, 1.0, 2; cutback_factor=0.25, growth_steps=1); fail_times=[0.5])
        @test times ≈ [0.5, 0.125, 0.375, 0.5, 1.0]
    end
end

end
