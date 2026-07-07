# Experiment 4: neural-ODE/UDE gradient and training step on CPU via
# record-and-replay. Ground truth data from the adaptive forward solver on the
# true Lotka-Volterra system; model = Lux MLP; gradients wrt NN parameters
# through the replayed solve; one Optimisers step must reduce the loss.
using Reactant, ReactantCore, Enzyme
using Lux, ComponentArrays, Optimisers, FiniteDiff
using Random, Statistics
using DiffEqReactant

Random.seed!(1234)

# --- problem setup (Float32 throughout) ---------------------------------------
const TSPAN = (0.0f0, 3.0f0)
const TS = collect(0.0f0:0.25f0:3.0f0)
const B = 8                       # batch of initial conditions

function lv_true(u, p, t)
    x = u[1:1, :]
    y = u[2:2, :]
    return vcat(1.5f0 .* x .- 1.0f0 .* x .* y, -3.0f0 .* y .+ 1.0f0 .* x .* y)
end

u0s = 0.8f0 .+ 0.8f0 .* rand(Float32, 2, B)

data, rc_data, _ = solve_tsit5(lv_true, u0s, nothing, TSPAN, TS;
    abstol = 1.0f-6, reltol = 1.0f-4, dt0 = 0.05f0)
@assert rc_data == 0

# --- model ---------------------------------------------------------------------
const model = Chain(Dense(2 => 16, tanh), Dense(16 => 2))
const ps_st = Lux.setup(Random.default_rng(), model)
const st = ps_st[2]
p0 = ComponentArray{Float32}(ps_st[1])

# top-level function over const globals: Enzyme-in-Reactant requires the
# differentiated call tree to contain no closures (exp-3 finding)
f_ude(u, p, t) = first(model(u, p, st))

# size the record buffer from an untraced probe (unrolled-replay compile time
# scales with M, so avoid overshooting)
_, _, _, rec_probe = solve_tsit5_record(f_ude, u0s, p0, TSPAN, TS, 512;
    abstol = 1.0f-6, reltol = 1.0f-4, dt0 = 0.05f0)
const M = clamp(ceil(Int, 1.5 * rec_probe.naccept), 32, 128)
println("[ude] probe naccept=", rec_probe.naccept, " -> M=", M)

# --- compiled train step --------------------------------------------------------
solver_kw = (; abstol = 1.0f-6, reltol = 1.0f-4, dt0 = 0.05f0)

# TWO-PHASE composition (exp-3 finding: fusing recording and Enzyme autodiff in
# one compiled graph corrupts gradients). Phase 1: compiled record. Phase 2:
# host weights. Phase 3: compiled loss+gradient over the replay, record as input.
#
# v1 failure policy: no masking. A failed solve leaves a valid prefix in the
# record; unreached save points stay zero in the replay, so plain MSE =
# differentiable fit on the solved prefix + target^2 per unreached point — a
# monotone coverage penalty (failing earlier always costs more), which is the
# retreat signal a zeroed gradient wouldn't provide. retcode is for monitoring.
loss_replay(p, u0_, dts, tolds, bmask, umask, us0row, target) =
    sum(abs2, tsit5_replay_flat(f_ude, u0_, p, dts, tolds, TSPAN[1], Float32,
        bmask, umask, us0row, M) .- target) / length(target)

loss_and_grad(p, u0_, dts, tolds, bmask, umask, us0row, target) = (
    loss_replay(p, u0_, dts, tolds, bmask, umask, us0row, target),
    Enzyme.gradient(Enzyme.Reverse, Const(loss_replay), p, Const(u0_),
        Const(dts), Const(tolds), Const(bmask), Const(umask), Const(us0row),
        Const(target))[1])

record_fn(p, u0_) = solve_tsit5_record(f_ude, u0_, p, TSPAN, TS, M; solver_kw...)

u0r = Reactant.to_rarray(u0s)
tgt = Reactant.to_rarray(Array(data))
pr = Reactant.to_rarray(p0)

# COMPILE-ORDER DISCIPLINE (exp-3 session-contamination finding): every
# Enzyme-gradient thunk must be compiled BEFORE any module containing the
# recording @trace while; prebuilt thunks are safe to execute afterwards.
# The first record therefore runs untraced on the host.
mkweights(rec) = tsit5_replay_weights(rec, TS)
toargs(rec, w) = (Reactant.to_rarray(rec.dts), Reactant.to_rarray(rec.tolds),
    Reactant.to_rarray(w.bmask), Reactant.to_rarray(w.umask),
    Reactant.to_rarray(w.us0row))

_, rc0, _, rec0 = record_fn(p0, u0s)          # untraced host recording
w0 = mkweights(rec0)
args0 = toargs(rec0, w0)

println("[ude] compiling loss+gradient step (the ONLY compile in this session)...")
lag = Reactant.@compile donated_args=:none loss_and_grad(pr, u0r, args0..., tgt)
l0, g0 = lag(pr, u0r, args0..., tgt)
println("[ude] initial loss=", Float32(l0), " retcode=", Float32(rc0))

# v1 recording strategy: UNTRACED host recording every step. Compiling the
# recorder contaminates the session (later compiles AND prebuilt-thunk
# executions with freshly allocated inputs give wrong values — exp-4 finding);
# an 11-step adaptive solve of a tiny MLP costs milliseconds on host, so the
# recorder simply never gets compiled.
function record_weights(p_ca)
    _, rc, _, rec = record_fn(p_ca, u0s)
    return Float32(rc), rec, mkweights(rec)
end

# --- gradient check: FD directional derivatives of the compiled loss -----------
# NOTE: perturbed losses replay the SAME frozen record (args0) — that is exactly
# the function whose gradient the replay computes
g0v = vec(Array(g0))
p0v = vec(Array(p0))
ok = 0
for k in 1:5
    d = randn(Float32, length(p0v))
    d ./= sqrt(sum(abs2, d))
    h = 1.0f-2
    lp = Float32(lag(Reactant.to_rarray(ComponentArray(p0v .+ h .* d,
        getaxes(p0))), u0r, args0..., tgt)[1])
    lm = Float32(lag(Reactant.to_rarray(ComponentArray(p0v .- h .* d,
        getaxes(p0))), u0r, args0..., tgt)[1])
    fd = (lp - lm) / (2h)
    ad = sum(g0v .* d)
    rdiff = abs(fd - ad) / (abs(fd) + 1.0f-8)
    println("[ude] dir ", k, ": fd=", fd, " ad=", ad, " rdiff=", rdiff)
    # gate at 3e-2: the FD reference is noise-limited by F32 loss evaluations
    # (~1e-4 relative on L≈8 at h=1e-2 ⇒ ~2% FD error on GPU; CPU sits ~1e-4)
    global ok += (rdiff < 3.0f-2)
end
println("[ude] directional checks passed: ", ok, "/5")

# --- descent gate: backtracking line search along -g. With a correct gradient
# a small-enough step MUST reduce the loss; neural-ODE losses are sharp at init
# (second order dominates for aggressive steps), hence the backtracking.
gcomp = ComponentArray(vec(Array(g0)), getaxes(p0))
descended = false
for η in (1.0f-3, 1.0f-4, 1.0f-5, 1.0f-6)
    p_gd = p0 .- η .* gcomp
    rc_gd, rec_gd, w_gd = record_weights(p_gd)   # untraced host recording
    l_gd, _ = lag(Reactant.to_rarray(p_gd), u0r, toargs(rec_gd, w_gd)..., tgt)
    # cross-check: plain-Julia loss on the identical inputs must agree with the
    # compiled loss now that no recorder compile ever contaminates the session
    l_plain = loss_replay(p_gd, u0s, rec_gd.dts, rec_gd.tolds, w_gd.bmask,
        w_gd.umask, w_gd.us0row, Array(data))
    println("[ude] GD step η=", η, ": compiled loss=", Float32(l_gd),
        " plain loss=", l_plain, " naccept=", rec_gd.naccept,
        " retcode=", rc_gd)
    if Float32(l_gd) < Float32(l0) &&
       abs(Float32(l_gd) - l_plain) < 1.0f-3 * (1 + abs(l_plain))
        global descended = true
        break
    end
end

println("[ude] RESULT: ", ok == 5 && descended ? "PASS" : "FAIL")
