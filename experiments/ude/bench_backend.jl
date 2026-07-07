# Training-step execution benchmark: median wall time of the compiled
# loss+gradient thunk across batch sizes, on whichever backend Reactant picks
# (control externally via CUDA_VISIBLE_DEVICES / XLA_REACTANT_GPU_MEM_FRACTION).
# Recording runs untraced on the host (the v1 contamination-safe pattern), so
# the lag thunks are the only compiled modules in the session.
using Reactant, ReactantCore, Enzyme
using Lux, ComponentArrays
using Random, Statistics
using DiffEqReactant

Random.seed!(1234)
const TSPAN = (0.0f0, 3.0f0)
const TS = collect(0.0f0:0.25f0:3.0f0)

function lv_true(u, p, t)
    x = u[1:1, :]; y = u[2:2, :]
    return vcat(1.5f0 .* x .- 1.0f0 .* x .* y, -3.0f0 .* y .+ 1.0f0 .* x .* y)
end

const model = Chain(Dense(2 => 16, tanh), Dense(16 => 2))
const ps_st = Lux.setup(Random.default_rng(), model)
const st = ps_st[2]
p0 = ComponentArray{Float32}(ps_st[1])
f_ude(u, p, t) = first(model(u, p, st))

const M = 32
solver_kw = (; abstol = 1.0f-6, reltol = 1.0f-4, dt0 = 0.05f0)

loss_replay(p, u0_, dts, tolds, bmask, umask, us0row, target) =
    sum(abs2, tsit5_replay_flat(f_ude, u0_, p, dts, tolds, TSPAN[1], Float32,
        bmask, umask, us0row, M) .- target) / length(target)

loss_and_grad(p, u0_, dts, tolds, bmask, umask, us0row, target) = (
    loss_replay(p, u0_, dts, tolds, bmask, umask, us0row, target),
    Enzyme.gradient(Enzyme.Reverse, Const(loss_replay), p, Const(u0_),
        Const(dts), Const(tolds), Const(bmask), Const(umask), Const(us0row),
        Const(target))[1])

backend = isempty(get(ENV, "CUDA_VISIBLE_DEVICES", "x")) ? "cpu" : "gpu"

for B in (8, 1024, 8192)
    u0s = 0.8f0 .+ 0.8f0 .* rand(Float32, 2, B)
    data, rcd, _ = solve_tsit5(lv_true, u0s, nothing, TSPAN, TS; solver_kw...)
    _, rc, _, rec = solve_tsit5_record(f_ude, u0s, p0, TSPAN, TS, M; solver_kw...)
    w = tsit5_replay_weights(rec, TS)

    pr = Reactant.to_rarray(p0)
    u0r = Reactant.to_rarray(u0s)
    tgt = Reactant.to_rarray(Array(data))
    args = (Reactant.to_rarray(rec.dts), Reactant.to_rarray(rec.tolds),
        Reactant.to_rarray(w.bmask), Reactant.to_rarray(w.umask),
        Reactant.to_rarray(w.us0row))

    tc0 = time()
    lag = Reactant.@compile donated_args=:none loss_and_grad(pr, u0r, args..., tgt)
    tcompile = time() - tc0
    l, g = lag(pr, u0r, args..., tgt)          # warmup + sync
    Float32(l)

    times = Float64[]
    for _ in 1:20
        t0 = time()
        l, g = lag(pr, u0r, args..., tgt)
        Float32(l)                              # force sync via host read
        push!(times, time() - t0)
    end
    # untraced host recording cost per step, for the full-step picture
    trec = @elapsed solve_tsit5_record(f_ude, u0s, p0, TSPAN, TS, M; solver_kw...)
    println("[bench] backend=", backend, " B=", B,
        "  lag median=", round(1000 * median(times); digits = 2), "ms",
        "  min=", round(1000 * minimum(times); digits = 2), "ms",
        "  host-record=", round(1000 * trec; digits = 2), "ms",
        "  compile=", round(tcompile; digits = 1), "s")
    flush(stdout)
end
