# Experiment 2: adaptive traced Tsit5 forward solve. The controller arithmetic is
# matched to SimpleDiffEq's GPUSimpleATsit5, so with the same dtmin (1e-14, the
# reference's hardcoded value) the accepted-step sequence should be identical and
# the saveat values should agree far tighter than solver accuracy.
using Test
using Reactant
using SimpleDiffEq
using DiffEqReactant

include(joinpath(@__DIR__, "lotka_volterra.jl"))

@testset "exp2: adaptive traced forward" begin
    ts = collect(0.0:0.25:10.0)
    abstol, reltol, dt0 = 1e-6, 1e-3, 0.1

    prob = ODEProblem{false}(lv_sv, SVector{2}(LV_U064), LV_TSPAN64, SVector{4}(LV_P64))
    sol = solve(prob, GPUSimpleATsit5(); dt = dt0, abstol = abstol, reltol = reltol,
        saveat = ts)
    ref = Array(hcat(sol.u...))

    u0 = reshape(LV_U064, 2, 1)
    solve_kw = (; abstol, reltol, dt0, dtmin = 1e-14)

    @testset "untraced matches GPUSimpleATsit5 step-for-step" begin
        us, rc, n = solve_tsit5(lv_mat, u0, LV_P64, LV_TSPAN64, ts; solve_kw...)
        @test rc == Int32(0)
        @test dropdims(us; dims = 2) ≈ ref rtol=1e-10
    end

    @testset "traced matches untraced" begin
        us_plain, _, n_plain = solve_tsit5(lv_mat, u0, LV_P64, LV_TSPAN64, ts;
            solve_kw...)
        u0r = Reactant.to_rarray(u0)
        pr = Reactant.to_rarray(LV_P64)
        solve_adaptive(u0_, p_) = solve_tsit5(lv_mat, u0_, p_, LV_TSPAN64, ts;
            solve_kw...)
        us_traced, rc_traced, n_traced = @jit solve_adaptive(u0r, pr)
        @test Int(rc_traced) == 0
        @test Int(n_traced) == Int(n_plain)
        # not bitwise: XLA fma/reduction-order differs from Julia; with identical
        # step sequences (attempt counts match) ~1e-10 accumulated drift is expected
        @test Array(us_traced) ≈ Array(us_plain) rtol=1e-8
    end

    @testset "batch: duplicated ICs give identical columns" begin
        b = 4
        u0b = repeat(reshape(LV_U064, 2, 1), 1, b)
        usb, rcb, _ = solve_tsit5(lv_mat, u0b, LV_P64, LV_TSPAN64, ts; solve_kw...)
        @test rcb == Int32(0)
        for j in 2:b
            @test usb[:, j, :] == usb[:, 1, :]
        end
        us1, _, _ = solve_tsit5(lv_mat, u0, LV_P64, LV_TSPAN64, ts; solve_kw...)
        # identical columns collapse the batch norm to the single-trajectory norm,
        # so even the step sequence matches the unbatched solve
        @test usb[:, 1:1, :] ≈ us1 rtol=1e-12
    end

    @testset "retcodes" begin
        _, rc_max, _ = solve_tsit5(lv_mat, u0, LV_P64, LV_TSPAN64, ts;
            abstol, reltol, dt0, maxiters = 5)
        @test rc_max == Int32(2)

        f_nan(u, p, t) = u .* (0.0 / 0.0)
        _, rc_nan, _ = solve_tsit5(f_nan, u0, LV_P64, LV_TSPAN64, ts;
            abstol, reltol, dt0, maxiters = 100)
        @test rc_nan != Int32(0)
    end

    @testset "Float32" begin
        ts32 = collect(0.0f0:0.25f0:10.0f0)
        p32 = Float32.(LV_P64)
        tspan32 = (0.0f0, 10.0f0)
        u032 = Float32[1.0; 1.0;;]

        prob32 = ODEProblem{false}(lv_sv, SVector{2, Float32}(1.0f0, 1.0f0), tspan32,
            SVector{4, Float32}(p32))
        sol32 = solve(prob32, GPUSimpleATsit5(); dt = 0.1f0, abstol = 1.0f-6,
            reltol = 1.0f-3, saveat = ts32)
        ref32 = Array(hcat(sol32.u...))

        us32, rc32, _ = solve_tsit5(lv_mat, u032, p32, tspan32, ts32;
            abstol = 1.0f-6, reltol = 1.0f-3, dt0 = 0.1f0, dtmin = 1.0f-14)
        @test rc32 == 0
        # F32 roundoff (~1e-7) near an accept/reject boundary can flip a decision,
        # after which trajectories agree only at solver-accuracy level (reltol 1e-3)
        @test dropdims(us32; dims = 2) ≈ ref32 rtol=2e-3
    end
end
