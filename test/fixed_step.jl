# Experiment 1: fixed-step traced Tsit5 against SimpleDiffEq's GPUSimpleTsit5 and
# against its own untraced execution. Success: F64 rtol 1e-12, F32 rtol 1e-5,
# traced == untraced.
using Test
using Reactant
using SimpleDiffEq
using DiffEqReactant

include(joinpath(@__DIR__, "lotka_volterra.jl"))

@testset "exp1: fixed-step traced Tsit5" begin
    @testset "Float64" begin
        dt = 0.01
        ts = collect(0.0:0.5:10.0)

        prob = ODEProblem{false}(lv_sv, SVector{2}(LV_U064), LV_TSPAN64,
            SVector{4}(LV_P64))
        sol = solve(prob, GPUSimpleTsit5(); dt = dt, saveat = ts)
        ref = Array(hcat(sol.u...))

        u0 = reshape(LV_U064, 2, 1)
        us_plain, rc_plain, _ = solve_tsit5_fixed(lv_mat, u0, LV_P64, LV_TSPAN64, ts;
            dt = dt)
        @test rc_plain == Int32(0)
        @test dropdims(us_plain; dims = 2) ≈ ref rtol=1e-12

        u0r = Reactant.to_rarray(u0)
        pr = Reactant.to_rarray(LV_P64)
        solve_fixed(u0_, p_) = solve_tsit5_fixed(lv_mat, u0_, p_, LV_TSPAN64, ts;
            dt = dt)[1]
        us_traced = @jit solve_fixed(u0r, pr)
        @test Array(us_traced) ≈ Array(us_plain) rtol=1e-14
    end

    @testset "Float32" begin
        dt = 0.01f0
        ts = collect(0.0f0:0.5f0:10.0f0)
        p32 = Float32.(LV_P64)
        tspan32 = (0.0f0, 10.0f0)

        prob = ODEProblem{false}(lv_sv, SVector{2, Float32}(1.0f0, 1.0f0), tspan32,
            SVector{4, Float32}(p32))
        sol = solve(prob, GPUSimpleTsit5(); dt = dt, saveat = ts)
        ref = Array(hcat(sol.u...))

        u0 = Float32[1.0; 1.0;;]
        us_plain, _, _ = solve_tsit5_fixed(lv_mat, u0, p32, tspan32, ts; dt = dt)
        @test dropdims(us_plain; dims = 2) ≈ ref rtol=1e-5

        u0r = Reactant.to_rarray(u0)
        pr = Reactant.to_rarray(p32)
        solve_fixed32(u0_, p_) = solve_tsit5_fixed(lv_mat, u0_, p_, tspan32, ts;
            dt = dt)[1]
        us_traced = @jit solve_fixed32(u0r, pr)
        @test Array(us_traced) ≈ Array(us_plain) rtol=1e-5
    end
end
