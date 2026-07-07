# Rosenbrock23 prototype for DiffEqReactant milestone-2 analysis.
# Cases (one per process; ARGS[1]): fwd_step | fwd_solve | jac_enzfwd | jac_fdual | replay_grad
using Reactant, ReactantCore, Enzyme, FiniteDiff
using ReactantCore: @trace

# --- stiff test problem: van der Pol, mu=100, autonomous, d=2, batched columns
const MU = 100.0
function vdp(u, p, t)
    x = u[1:1, :]; y = u[2:2, :]
    return vcat(y, p[1:1] .* ((1.0 .- x .^ 2) .* y .- x))
end
# analytic Jacobian, batched: returns the four (1×b) blocks of the 2×2 per-column J
function vdp_jac(u, p, t)
    x = u[1:1, :]; y = u[2:2, :]
    j11 = 0.0 .* x
    j12 = 1.0 .+ 0.0 .* x
    j21 = p[1:1] .* (-2.0 .* x .* y .- 1.0)
    j22 = p[1:1] .* (1.0 .- x .^ 2)
    return j11, j12, j21, j22
end

const P0 = [MU]
const U0 = reshape([2.0, 0.0], 2, 1)
const TSP = (0.0, 0.4)
const TSV = collect(0.0:0.05:0.4)

# batched 2x2 W-solve via Cramer: W = I - g*J per column, rhs (2×b)
@inline function wsolve2(g, j11, j12, j21, j22, r1, r2)
    w11 = 1.0 .- g .* j11
    w12 = -g .* j12
    w21 = -g .* j21
    w22 = 1.0 .- g .* j22
    det = w11 .* w22 .- w12 .* w21
    return (w22 .* r1 .- w12 .* r2) ./ det, (w11 .* r2 .- w21 .* r1) ./ det
end

const D_RB = 1.0 / (2.0 + sqrt(2.0))
const E32 = 6.0 + sqrt(2.0)

# one RB23 step (autonomous, mass=I): returns (unew, err)
@inline function rb23_step(f::F, fjac::FJ, u, p, t, dt) where {F, FJ}
    g = dt * D_RB
    j11, j12, j21, j22 = fjac(u, p, t)
    F0 = f(u, p, t)
    k1a, k1b = wsolve2(g, j11, j12, j21, j22, F0[1:1, :], F0[2:2, :])
    k1 = vcat(k1a, k1b)
    F1 = f(u .+ (dt / 2) .* k1, p, t + dt / 2)
    r = F1 .- k1
    k2a, k2b = wsolve2(g, j11, j12, j21, j22, r[1:1, :], r[2:2, :])
    k2 = vcat(k2a, k2b) .+ k1
    unew = u .+ dt .* k2
    F2 = f(unew, p, t + dt)
    r3 = F2 .- E32 .* (k2 .- F1) .- 2.0 .* (k1 .- F0)
    k3a, k3b = wsolve2(g, j11, j12, j21, j22, r3[1:1, :], r3[2:2, :])
    k3 = vcat(k3a, k3b)
    err = (dt / 6) .* (k1 .- 2.0 .* k2 .+ k3)
    return unew, err
end

# adaptive dynamic solve (plain/traceable, branch-free body, records dts/tolds)
function rb23_solve_record(f::F, fjac::FJ, u0, p, tspan, M::Int;
        abstol = 1e-6, reltol = 1e-4, dt0 = 1e-4, maxiters = 100_000) where {F, FJ}
    T = Float64
    t0, tf = tspan
    beta1, beta2 = 7 / 50, 2 / 25
    qmax, qmin, gam, qoldinit = 10.0, 0.2, 0.9, 1e-4
    dtmin = 100 * eps(T) * abs(tf)
    N = length(u0)

    slot_row = reshape(T.(0:(M - 1)), 1, M)
    mkzrow() = u0[1:1, 1:1] .* zeros(T, 1, M)
    dts_rec = mkzrow()
    tolds_rec = mkzrow()

    z = zero(eltype(u0)) * 0.0
    u = u0
    t = t0 + z
    dt = dt0 + z
    qold = qoldinit + z
    nsteps = 0.0 + z
    naccept = 0.0 + z
    retcode = 0.0 + z
    maxrec = T(M)
    maxsteps = T(maxiters)
    normfac = T(N)

    @trace while (t < tf) & (retcode == 0.0)
        utrial, err = rb23_step(f, fjac, u, p, t, dt)
        etmp = err ./ (abstol .+ max.(abs.(u), abs.(utrial)) .* reltol)
        EEst = sqrt(sum(abs2, etmp) / normfac)
        accept = EEst <= 1.0

        q11 = EEst^beta1
        qtmp = ifelse(iszero(EEst), inv(qmax), q11 / (qold^beta2))
        dtrej = dt / min(inv(qmin), q11 / gam)
        qacc = max(inv(qmax), min(inv(qmin), qtmp / gam))
        dtacc = min(abs(dt / qacc), abs(tf - t - dt))
        tacc = ifelse((tf - t - dt) < dtmin, tf, t + dt)

        wmask = accept .& (slot_row .== naccept)
        dts_rec = ifelse.(wmask, dt, dts_rec)
        tolds_rec = ifelse.(wmask, t, tolds_rec)
        naccept = naccept + ifelse(accept, 1.0, 0.0)

        u = ifelse.(accept, utrial, u)
        t = ifelse(accept, tacc, t)
        dt = ifelse(accept, dtacc, dtrej)
        qold = ifelse(accept, max(EEst, qoldinit), qold)
        nsteps = nsteps + 1.0
        retcode = ifelse((dt < dtmin) & (t < tf), 1.0, retcode)
        retcode = ifelse(nsteps >= maxsteps, 2.0, retcode)
        retcode = ifelse(naccept > maxrec, 3.0, retcode)
    end
    return u, retcode, nsteps, naccept, dts_rec, tolds_rec
end

# unrolled replay over recorded (dts, tolds): dt=0 slots are identity (Cramer
# with g=0 gives W=I, k's finite; unew = u + 0*k2 = u)
function rb23_replay(f::F, fjac::FJ, u0, p, dts, tolds, M::Int) where {F, FJ}
    u = u0
    for i in 1:M
        dt_i = sum(dts[1:1, i:i])
        t_i = sum(tolds[1:1, i:i])
        unew, _ = rb23_step(f, fjac, u, p, t_i, dt_i)
        u = unew
    end
    return u
end

case = ARGS[1]
println("[rb23] case=", case)

if case == "fwd_step"
    # traced single step == plain step
    u1p, e1p = rb23_step(vdp, vdp_jac, U0, P0, 0.0, 1e-3)
    ur, pr = Reactant.to_rarray(U0), Reactant.to_rarray(P0)
    stepfn(uu, pp) = rb23_step(vdp, vdp_jac, uu, pp, 0.0, 1e-3)
    u1c, e1c = @jit donated_args=:none stepfn(ur, pr)
    println("[rb23] step maxdiff u=", maximum(abs.(Array(u1c) .- u1p)),
        " err=", maximum(abs.(Array(e1c) .- e1p)))

elseif case == "fwd_solve"
    # plain adaptive solve vs traced adaptive solve; accuracy vs tight-tol run
    uf, rc, ns, na, dts, tolds = rb23_solve_record(vdp, vdp_jac, U0, P0, TSP, 512)
    uf_tight, rc2, _, na2, _, _ = rb23_solve_record(vdp, vdp_jac, U0, P0, TSP, 16384;
        abstol = 1e-9, reltol = 1e-9, dt0 = 1e-5)
    println("[rb23] plain: rc=", rc, " nsteps=", ns, " naccept=", na,
        "  u(tf)=", vec(uf))
    println("[rb23] tight: rc=", rc2, " naccept=", na2, "  u(tf)=", vec(uf_tight),
        "  err=", maximum(abs.(uf .- uf_tight)))
    ur, pr = Reactant.to_rarray(U0), Reactant.to_rarray(P0)
    solfn(uu, pp) = rb23_solve_record(vdp, vdp_jac, uu, pp, TSP, 512)
    uc, rcc, nsc, nac, _, _ = @jit donated_args=:none solfn(ur, pr)
    println("[rb23] traced: rc=", Float64(rcc), " nsteps=", Float64(nsc),
        " naccept=", Float64(nac), "  maxdiff vs plain=",
        maximum(abs.(Array(uc) .- uf)))

elseif case == "jac_enzfwd"
    # Enzyme forward-mode jacobian columns inside @compile, vs analytic
    function jcol(uu, pp, seed)
        Enzyme.autodiff(Enzyme.Forward, vdp, Duplicated(uu, seed), Const(pp),
            Const(0.0))[1]
    end
    ur, pr = Reactant.to_rarray(U0), Reactant.to_rarray(P0)
    s1 = Reactant.to_rarray(reshape([1.0, 0.0], 2, 1))
    s2 = Reactant.to_rarray(reshape([0.0, 1.0], 2, 1))
    c1 = Array(@jit donated_args=:none jcol(ur, pr, s1))
    c2 = Array(@jit donated_args=:none jcol(ur, pr, s2))
    j11, j12, j21, j22 = vdp_jac(U0, P0, 0.0)
    Jref = [j11[1] j12[1]; j21[1] j22[1]]
    Jfwd = hcat(c1, c2)
    println("[rb23] enzyme-forward J=", Jfwd, " analytic=", Jref,
        "  maxdiff=", maximum(abs.(Jfwd .- Jref)))

elseif case == "jac_fdual"
    # ForwardDiff over traced arrays (expect failure; document the error)
    using ForwardDiff
    ur, pr = Reactant.to_rarray(U0), Reactant.to_rarray(P0)
    fdj(uu, pp) = ForwardDiff.jacobian(v -> vec(vdp(reshape(v, 2, 1), pp, 0.0)),
        vec(uu))
    try
        J = @jit donated_args=:none fdj(ur, pr)
        println("[rb23] forwarddiff-over-traced WORKED: ", Array(J))
    catch e
        println("[rb23] forwarddiff-over-traced FAILED: ",
            sprint(showerror, e)[1:min(end, 160)])
    end

elseif case == "replay_grad"
    # record untraced -> unrolled replay gradient (single compile) vs FD64
    _, rc, _, na, dts, tolds = rb23_solve_record(vdp, vdp_jac, U0, P0, TSP, 128)
    println("[rb23] record: rc=", rc, " naccept=", na)
    loss(pp, uu, d_, t_) = sum(abs2, rb23_replay(vdp, vdp_jac, uu, pp, d_, t_, 128))
    g_fd = FiniteDiff.finite_difference_gradient(
        p -> loss(p, U0, dts, tolds), P0, Val{:central})
    ur, pr = Reactant.to_rarray(U0), Reactant.to_rarray(P0)
    dr, tr = Reactant.to_rarray(dts), Reactant.to_rarray(tolds)
    g = Array((@jit donated_args=:none Enzyme.gradient(Reverse, loss, pr,
        Const(ur), Const(dr), Const(tr)))[1])
    println("[rb23] replay grad=", g, " fd=", g_fd,
        "  relerr=", maximum(abs.(g .- g_fd) ./ (abs.(g_fd) .+ 1e-10)))
end
