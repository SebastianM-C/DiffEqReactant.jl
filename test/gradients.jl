# Experiment 3 (revised after exp 0): gradients through the adaptive solve via
# record-and-replay. The recording forward is a @trace while (not differentiated);
# the replay is an unrolled comparison-free step sequence — the only pattern
# Enzyme-through-Reactant reverse-differentiates correctly today.
#
# Enzyme boundary rule (exp-3 finding): only bare arrays and plain scalars may
# cross into the differentiated function — NamedTuples of traced arrays through
# Const(...) or closure captures error ("setfield!: immutable struct of type
# Tuple") or silently corrupt gradients. Hence tsit5_replay_flat.
#
# Ground truth: Float64 central finite differences of a plain-Julia replay over
# the SAME recorded step sequence.
using Test
using Reactant
using Enzyme
using FiniteDiff
using DiffEqReactant

include(joinpath(@__DIR__, "lotka_volterra.jl"))

# plain-Julia Float64 replay over a recorded (dts, tolds) sequence — reference
function replay_plain64(f, u0, p, dts::Vector, tolds::Vector, t0, saveat)
    tab = DiffEqReactant.tsit5_tableau(Float64)
    R = DiffEqReactant.tsit5_interp_matrix(Float64)
    u = Float64.(u0)
    k1 = f(u, p, t0)
    us = [Float64.(u0)[:, 1] .* (s == t0) for s in saveat]
    for i in eachindex(dts)
        dt = dts[i]
        dt == 0 && continue
        told = tolds[i]
        utrial, k2, k3, k4, k5, k6, k7 = DiffEqReactant.tsit5_step(f, u, k1, p,
            told, dt, tab)
        for (j, s) in enumerate(saveat)
            if s > told && s <= told + dt + 1e-12
                θ = (s - told) / dt
                bθ = R * [θ; θ^2; θ^3; θ^4]
                interp = u .+ dt .* (hcat(k1, k2, k3, k4, k5, k6, k7) * bθ)
                us[j] = interp[:, 1]
            end
        end
        u = utrial
        k1 = k7
    end
    return hcat(us...)
end

# CRITICAL (exp-3 finding): the function handed to Enzyme.gradient inside a
# compiled region must be TOP-LEVEL. A testset/let-local closure — even with
# only plain-data captures and a Const annotation — yields silently wrong
# gradients. Hence all loss/record functions here are top-level over const data.
const E3_TSPAN = (0.0, 5.0)          # short horizon keeps the unrolled XLA
const E3_TS = collect(0.0:0.5:5.0)   # compile manageable (M scales compile time)
const E3_M = 32
const E3_U0 = reshape(LV_U064, 2, 1)
const E3_KW = (; abstol = 1e-6, reltol = 1e-3, dt0 = 0.1, dtmin = 1e-14)

e3_replay_loss(pp, u0_, dts, tolds, bmask, umask, us0row, tgt) =
    sum(abs2, tsit5_replay_flat(lv_mat, u0_, pp, dts, tolds, E3_TSPAN[1],
        Float64, bmask, umask, us0row, E3_M) .- tgt)

e3_replay_loss_u(uu, pp, dts, tolds, bmask, umask, us0row) =
    sum(abs2, tsit5_replay_flat(lv_mat, uu, pp, dts, tolds, E3_TSPAN[1],
        Float64, bmask, umask, us0row, E3_M))

e3_record_fn(u0_, p_) = solve_tsit5_record(lv_mat, u0_, p_, E3_TSPAN, E3_TS,
    E3_M; E3_KW...)

@testset "exp3: record-and-replay gradients" begin
    tspan = E3_TSPAN
    ts = E3_TS
    M = E3_M
    u0 = E3_U0
    kw = E3_KW

    @testset "record + replay forward consistency (untraced)" begin
        us_f, rc, nsteps, rec = solve_tsit5_record(lv_mat, u0, LV_P64, tspan,
            ts, M; kw...)
        @test rc == 0
        @test rec.naccept < M
        w = tsit5_replay_weights(rec, ts)
        us_r = solve_tsit5_replay(lv_mat, u0, LV_P64, rec, w)
        @test us_r ≈ us_f rtol=1e-10
    end

    # COMPILE-ORDER DISCIPLINE (exp-3 finding, the session-contamination bug):
    # compiling any module containing the recording @trace while poisons every
    # SUBSEQUENT Enzyme-gradient compilation in the same Julia session (verified:
    # identical gradient call relerr 2e-8 before vs 1.4 after a record compile;
    # already-built thunks are unaffected). Therefore: compile ALL gradient
    # thunks first (from an untraced host recording), compile the recorder
    # last, and only ever execute prebuilt thunks afterwards.
    replay_loss = e3_replay_loss
    replay_loss_u = e3_replay_loss_u

    # phase 1: untraced host recording provides record/weights for grad compiles
    _, rc_u, _, rec_u = e3_record_fn(u0, LV_P64)
    w_u = tsit5_replay_weights(rec_u, ts)
    u0r = Reactant.to_rarray(u0)
    pr = Reactant.to_rarray(LV_P64)
    ra = Reactant.to_rarray
    rw_args = (ra(rec_u.dts), ra(rec_u.tolds), ra(w_u.bmask), ra(w_u.umask),
        ra(w_u.us0row))
    target = zeros(2, 1, length(ts))

    @testset "gradient wrt p (compiled before any record compile)" begin
        @test rc_u == 0
        g_c = @jit donated_args=:none Enzyme.gradient(Enzyme.Reverse,
            Const(replay_loss), pr, Const(u0r), Const(rw_args[1]),
            Const(rw_args[2]), Const(rw_args[3]), Const(rw_args[4]),
            Const(rw_args[5]), Const(ra(target)))

        lossref(p) = sum(abs2, replay_plain64(lv_mat, u0, p, vec(rec_u.dts),
            vec(rec_u.tolds), tspan[1], ts))
        g_fd = FiniteDiff.finite_difference_gradient(lossref, Float64.(LV_P64),
            Val{:central})
        relerr = maximum(abs.(Array(g_c[1]) .- g_fd) ./ (abs.(g_fd) .+ 1e-8))
        # healthy FD-vs-discrete-adjoint agreement is ~1e-5 over this chain
        # length; the contamination-corrupted gradients sat at relerr ≈ 1
        @test relerr < 1e-4
    end

    @testset "gradient wrt u0 (compiled before any record compile)" begin
        g_c = @jit donated_args=:none Enzyme.gradient(Enzyme.Reverse,
            Const(replay_loss_u), u0r, Const(pr), Const(rw_args[1]),
            Const(rw_args[2]), Const(rw_args[3]), Const(rw_args[4]),
            Const(rw_args[5]))

        lossref_u(uu) = sum(abs2, replay_plain64(lv_mat, reshape(uu, 2, 1),
            Float64.(LV_P64), vec(rec_u.dts), vec(rec_u.tolds), tspan[1], ts))
        g_fd = FiniteDiff.finite_difference_gradient(lossref_u, vec(Float64.(u0)),
            Val{:central})
        @test vec(Array(g_c[1])) ≈ g_fd rtol=1e-6
    end

    @testset "compiled record (after grad compiles) matches untraced" begin
        _, rc_c, _, rec_c = @jit donated_args=:none e3_record_fn(u0r, pr)
        @test Int(Float64(rc_c)) == 0
        @test Array(rec_c.dts) ≈ rec_u.dts atol=1e-9
        @test Array(rec_c.tolds) ≈ rec_u.tolds atol=1e-9
    end

    @testset "record overflow flags retcode 3" begin
        _, rc, _, _ = solve_tsit5_record(lv_mat, u0, LV_P64, tspan, ts, 4; kw...)
        @test rc == 3
    end
end
