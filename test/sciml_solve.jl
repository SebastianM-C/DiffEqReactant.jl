# SciMLBase extension: solve(prob, ReactantTsit5()) -> ODESolution, untraced.
using Test
using SimpleDiffEq   # brings SciMLBase + DiffEqBase into scope (solve, ODEProblem)
using DiffEqReactant

include(joinpath(@__DIR__, "lotka_volterra.jl"))

# vector-state RHS with slice reads (traceable-style contract on vectors)
lv_vec(u, p, t) = vcat(p[1:1] .* u[1:1] .- p[2:2] .* u[1:1] .* u[2:2],
    -p[3:3] .* u[2:2] .+ p[4:4] .* u[1:1] .* u[2:2])

@testset "SciMLBase solve interface" begin
    ts = collect(0.0:0.5:10.0)
    prob = ODEProblem{false}(lv_vec, LV_U064, LV_TSPAN64, LV_P64)

    sol = solve(prob, ReactantTsit5(); saveat = ts, abstol = 1e-6, reltol = 1e-3,
        dt0 = 0.1)
    @test sol.retcode == SciMLBase.ReturnCode.Success
    @test sol.t == ts
    @test length(sol.u) == length(ts)
    @test sol.u[1] == LV_U064

    # matches the layer-1 call exactly
    us, rc, _ = solve_tsit5(lv_vec, LV_U064, LV_P64, LV_TSPAN64, ts;
        abstol = 1e-6, reltol = 1e-3, dt0 = 0.1)
    @test hcat(sol.u...) ≈ us rtol=1e-14

    # matches the SimpleDiffEq reference at solver accuracy
    prob_sv = ODEProblem{false}(lv_sv, SVector{2}(LV_U064), LV_TSPAN64,
        SVector{4}(LV_P64))
    sol_ref = solve(prob_sv, GPUSimpleATsit5(); dt = 0.1, abstol = 1e-6,
        reltol = 1e-3, saveat = ts)
    @test hcat(sol.u...) ≈ Array(hcat(sol_ref.u...)) rtol=1e-8

    # retcode mapping
    sol_max = solve(prob, ReactantTsit5(); saveat = ts, dt0 = 0.1, maxiters = 5)
    @test sol_max.retcode == SciMLBase.ReturnCode.MaxIters

    # prob-based convenience for the raw tuple API
    us2, rc2, _ = solve_tsit5(prob, ReactantTsit5(); saveat = ts,
        abstol = 1e-6, reltol = 1e-3, dt0 = 0.1)
    @test us2 ≈ us rtol=1e-14

    # kwarg validation
    @test_throws ArgumentError solve(prob, ReactantTsit5())
end
