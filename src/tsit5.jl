# Reactant-traceable Tsit5 solvers.
#
# Design constraints (see ReactantCore's @trace docs): a traced while body may not
# contain return/break/continue or throw based on traced values; && and || are
# rewritten to & and |; all loop-carried variables must keep the same traced type
# across iterations. Consequently the accept/reject logic is expressed with
# branch-free selects (ifelse), failures are signalled through an Int32 retcode
# folded into the loop condition, and the save buffer is committed via a boolean
# mask over all save points instead of a data-dependent drain loop.
#
# Outside Reactant.compile, @trace is a no-op and these functions run as ordinary
# Julia — that untraced path is the reference for traced-vs-untraced tests.

# One Tsit5 step attempt: 6 fresh RHS evaluations (k1 enters via FSAL), returning
# the 5th-order candidate and all stages needed for error estimate + dense output.
@inline function tsit5_step(f::F, uprev, k1, p, t, dt, tab) where {F}
    (; c1, c2, c3, c4, a21, a31, a32, a41, a42, a43, a51, a52, a53, a54,
        a61, a62, a63, a64, a65, a71, a72, a73, a74, a75, a76) = tab
    k2 = f(uprev .+ dt .* (a21 .* k1), p, t + c1 * dt)
    k3 = f(uprev .+ dt .* (a31 .* k1 .+ a32 .* k2), p, t + c2 * dt)
    k4 = f(uprev .+ dt .* (a41 .* k1 .+ a42 .* k2 .+ a43 .* k3), p, t + c3 * dt)
    k5 = f(uprev .+ dt .* (a51 .* k1 .+ a52 .* k2 .+ a53 .* k3 .+ a54 .* k4), p,
        t + c4 * dt)
    k6 = f(uprev .+ dt .* (a61 .* k1 .+ a62 .* k2 .+ a63 .* k3 .+ a64 .* k4 .+
                           a65 .* k5), p, t + dt)
    utrial = uprev .+ dt .* (a71 .* k1 .+ a72 .* k2 .+ a73 .* k3 .+ a74 .* k4 .+
                             a75 .* k5 .+ a76 .* k6)
    k7 = f(utrial, p, t + dt)
    return utrial, k2, k3, k4, k5, k6, k7
end

# Dense output at every save point for the step (told, told+dtold], as one matmul:
# interp[:, j] = uprev + dtold * Σᵢ kᵢ * bᵢ(θⱼ). Callers mask which columns commit.
@inline function tsit5_interpolate(uprev, ks::NTuple{7, Any}, told, dtold, ts_row, R)
    N = length(uprev)
    Θ = (ts_row .- told) ./ dtold
    P = vcat(Θ, Θ .^ 2, Θ .^ 3, Θ .^ 4)
    Bθ = R * P
    K = hcat(map(k -> reshape(k, N), ks)...)
    return reshape(uprev, N, 1) .+ dtold .* (K * Bθ)
end

@inline function _saveat_setup(u0, saveat, t0, ::Type{T}) where {T}
    n_save = length(saveat)
    ts_row = reshape(saveat, 1, n_save)
    uflat0 = reshape(u0, length(u0))
    # zero buffer built from u0 by broadcast so it is traced whenever u0 is,
    # keeping the loop-carried type stable from iteration one
    us = uflat0 .* zeros(T, 1, n_save)
    us = ifelse.(ts_row .== t0, uflat0, us)
    return ts_row, us
end

"""
    solve_tsit5(f, u0, p, tspan, saveat;
                abstol, reltol, dt0, maxiters, dtmin, checkpointing) -> (us, retcode, nsteps)

Adaptive Tsit5 solve of `du = f(u, p, t)` designed to sit inside a
`Reactant.@compile`-d function (and to run identically as plain Julia outside one).

`f` must be out-of-place and traceable: no mutation, no scalar indexing. `u0` is a
vector `(d,)` or a batch matrix `(d, b)`; with a batch, one shared error norm over
the whole array controls a single `dt` for all trajectories. `tspan` and `saveat`
must be plain (non-traced) numbers — they are trace-time constants; `u0` and `p`
may be traced. Save points outside `(tspan[1], tspan[2]]` are left as zeros except
`saveat == tspan[1]`, which is pre-filled with `u0`.

Returns `us` of size `(size(u0)..., length(saveat))`, a numeric retcode
(0 = success, 1 = dt < dtmin, 2 = maxiters exceeded), and the attempt count.
Retcode and count are returned as `T` scalars: plain-number loop carries are
silently dropped by Reactant's `@trace while` (the write-back Ref is concretely
typed — see the traced-zero promotion below), so every carry must start traced,
and deriving them all from `zero(eltype(u))` keeps one code path for traced and
untraced execution.

The forward loop is a `@trace while` and is NOT reverse-differentiable through
Reactant today (Enzyme-MLIR: "WhileOp does not have known iteration count for
cache removal"; and any state-dependent comparison in a traced loop body silently
zeros the gradient). For gradients use the record-and-replay pair:
[`solve_tsit5_record`](@ref) → [`tsit5_replay_weights`](@ref) →
[`solve_tsit5_replay`](@ref).
"""
function solve_tsit5(f::F, u0::AbstractVecOrMat, p, tspan, saveat::AbstractVector;
        abstol = nothing, reltol = nothing, dt0 = nothing,
        maxiters::Integer = 1_000_000, dtmin = nothing,
        mode::Symbol = :dynamic) where {F}
    if mode === :bounded
        maxiters > 100_000 &&
            throw(ArgumentError("mode=:bounded runs exactly maxiters attempts; " *
                                "set maxiters to a realistic step bound"))
        return _solve_tsit5_bounded(f, u0, p, tspan, saveat;
            abstol, reltol, dt0, maxiters, dtmin)
    end
    mode === :dynamic ||
        throw(ArgumentError("mode must be :dynamic or :bounded"))
    us, retcode, nsteps, _ = _solve_tsit5_dynamic(f, u0, p, tspan, saveat, nothing;
        abstol, reltol, dt0, maxiters, dtmin)
    return us, retcode, nsteps
end

# Bounded driver: exactly maxiters attempts via @trace for, state select-frozen
# once t reaches tf. Reverse-differentiable in a SINGLE-compile session (the
# dynamic while driver is not); costs maxiters attempts forward and reverse.
function _solve_tsit5_bounded(f::F, u0, p, tspan, saveat;
        abstol, reltol, dt0, maxiters, dtmin) where {F}
    T = float(promote_type(typeof(first(tspan)), typeof(last(tspan))))
    t0, tf = T(first(tspan)), T(last(tspan))

    consts = (;
        tab = tsit5_tableau(T),
        R = tsit5_interp_matrix(T),
        controller_constants(T)...,
        abstol = abstol === nothing ? T(1.0e-6) : T(abstol),
        reltol = reltol === nothing ? T(1.0e-3) : T(reltol),
        dtmin = dtmin === nothing ? 100 * eps(T) * max(abs(t0), abs(tf)) : T(dtmin),
        maxsteps = T(maxiters),
        tf,
        normfac = T(length(u0)))

    ts_row, us = _saveat_setup(u0, saveat, t0, T)
    z = zero(eltype(u0)) * zero(T)
    u = u0
    k1 = f(u0, p, t0)
    t = t0 + z
    dt = (dt0 === nothing ? (tf - t0) / T(100) : T(dt0)) + z
    qold = consts.qoldinit + z
    nsteps = zero(T) + z
    retcode = zero(T) + z

    n_attempts = Int32(maxiters)
    @trace for i in Int32(1):n_attempts
        active = (t < tf) & (retcode == zero(T))
        un, k1n, tn, dtn, qoldn, nstepsn, retcoden, usn, _, _, _ =
            _adaptive_attempt(f, p, u, k1, t, dt, qold, nsteps, retcode, us,
                ts_row, consts)
        u = ifelse.(active, un, u)
        k1 = ifelse.(active, k1n, k1)
        t = ifelse(active, tn, t)
        dt = ifelse(active, dtn, dt)
        qold = ifelse(active, qoldn, qold)
        nsteps = ifelse(active, nstepsn, nsteps)
        retcode = ifelse(active, retcoden, retcode)
        us = ifelse.(active, usn, us)
    end
    # ran out of attempts while still short of tf
    retcode = ifelse((t < tf) & (retcode == zero(T)), T(2), retcode)
    return reshape(us, size(u0)..., length(saveat)), retcode, nsteps
end

"""
    solve_tsit5_record(f, u0, p, tspan, saveat, M; kwargs...)
        -> (us, retcode, nsteps, record)

Adaptive forward solve that additionally records the accepted step sequence into
fixed-size `(1, M)` buffers. `record = (; dts, tolds, naccept, t0, tf, dtmin)`
where unused slots keep `dt == 0` (a dt=0 Tsit5 step is exactly the identity, so
the replay needs no masking of the state path). Sets retcode = 3 if more than `M`
steps are accepted.
"""
function solve_tsit5_record(f::F, u0::AbstractVecOrMat, p, tspan,
        saveat::AbstractVector, M::Integer;
        abstol = nothing, reltol = nothing, dt0 = nothing,
        maxiters::Integer = 1_000_000, dtmin = nothing) where {F}
    return _solve_tsit5_dynamic(f, u0, p, tspan, saveat, Int(M);
        abstol, reltol, dt0, maxiters, dtmin)
end

function _solve_tsit5_dynamic(f::F, u0, p, tspan, saveat, M;
        abstol, reltol, dt0, maxiters, dtmin) where {F}
    T = float(promote_type(typeof(first(tspan)), typeof(last(tspan))))
    t0, tf = T(first(tspan)), T(last(tspan))

    consts = (;
        tab = tsit5_tableau(T),
        R = tsit5_interp_matrix(T),
        controller_constants(T)...,
        abstol = abstol === nothing ? T(1.0e-6) : T(abstol),
        reltol = reltol === nothing ? T(1.0e-3) : T(reltol),
        dtmin = dtmin === nothing ? 100 * eps(T) * max(abs(t0), abs(tf)) : T(dtmin),
        maxsteps = T(maxiters),
        tf,
        normfac = T(length(u0)))

    ts_row, us = _saveat_setup(u0, saveat, t0, T)
    recording = M !== nothing
    # slot indices as a plain constant row; zero-init traced record buffers.
    # The two buffers must be DISTINCT objects: Reactant's loop-carry tracking
    # dedupes by object identity, and aliased carries fail arg verification.
    slot_row = recording ? reshape(T.(0:(M - 1)), 1, M) : nothing
    mkzrow() = reshape(u0, :, 1)[1:1, 1:1] .* zeros(T, 1, M)

    # traced zero: promotes every scalar carry to a traced number inside a
    # compile context while remaining an exact zero in plain Julia (exp-0
    # finding: plain-number carries are silently dropped by @trace loops)
    z = zero(eltype(u0)) * zero(T)
    u = u0
    k1 = f(u0, p, t0)
    t = t0 + z
    dt = (dt0 === nothing ? (tf - t0) / T(100) : T(dt0)) + z
    qold = consts.qoldinit + z
    nsteps = zero(T) + z
    retcode = zero(T) + z

    if recording
        dts_rec = mkzrow()
        tolds_rec = mkzrow()
        naccept = zero(T) + z
        maxrec = T(M)
        @trace while (t < tf) & (retcode == zero(T))
            u, k1, t, dt, qold, nsteps, retcode, us, accept, told, dtold =
                _adaptive_attempt(f, p, u, k1, t, dt, qold, nsteps, retcode, us,
                    ts_row, consts)
            wmask = accept .& (slot_row .== naccept)
            dts_rec = ifelse.(wmask, dtold, dts_rec)
            tolds_rec = ifelse.(wmask, told, tolds_rec)
            naccept = naccept + ifelse(accept, one(T), zero(T))
            # naccept > M means a step was accepted but not recorded: the record
            # is invalid regardless of whether that lost step reached tf
            retcode = ifelse(naccept > maxrec, T(3), retcode)
        end
        record = (; dts = dts_rec, tolds = tolds_rec, naccept, t0, tf,
            dtmin = consts.dtmin)
        return reshape(us, size(u0)..., length(saveat)), retcode, nsteps, record
    else
        @trace while (t < tf) & (retcode == zero(T))
            u, k1, t, dt, qold, nsteps, retcode, us, accept, told, dtold =
                _adaptive_attempt(f, p, u, k1, t, dt, qold, nsteps, retcode, us,
                    ts_row, consts)
        end
        return reshape(us, size(u0)..., length(saveat)), retcode, nsteps, nothing
    end
end

# One adaptive step attempt: RK stages, error norm, PI controller, masked saveat
# commit — all branch-free. Returns the updated carry plus (accept, told, dtold)
# for the recording driver.
@inline function _adaptive_attempt(f::F, p, u, k1, t, dt, qold, nsteps, retcode,
        us, ts_row, consts) where {F}
    (; tab, R, abstol, reltol, dtmin, maxsteps, tf, normfac,
        beta1, beta2, qmax, qmin, gamma, qoldinit) = consts
    (; btilde1, btilde2, btilde3, btilde4, btilde5, btilde6, btilde7) = tab
    T1 = one(dtmin)

    uprev = u
    told = t
    dtold = dt

    utrial, k2, k3, k4, k5, k6, k7 = tsit5_step(f, uprev, k1, p, told, dtold, tab)

    err = dtold .* (btilde1 .* k1 .+ btilde2 .* k2 .+ btilde3 .* k3 .+
                    btilde4 .* k4 .+ btilde5 .* k5 .+ btilde6 .* k6 .+
                    btilde7 .* k7)
    etmp = err ./ (abstol .+ max.(abs.(uprev), abs.(utrial)) .* reltol)
    EEst = sqrt(sum(abs2, etmp) / normfac)
    accept = EEst <= T1

    # PI controller, arithmetic matched to SimpleDiffEq gpuatsit5.jl:270-291
    q11 = EEst^beta1
    qtmp = ifelse(iszero(EEst), inv(qmax), q11 / (qold^beta2))
    dtrej = dtold / min(inv(qmin), q11 / gamma)
    qacc = max(inv(qmax), min(inv(qmin), qtmp / gamma))
    dtacc = min(abs(dtold / qacc), abs(tf - told - dtold))
    tacc = ifelse((tf - told - dtold) < dtmin, tf, told + dtold)

    interp = tsit5_interpolate(uprev, (k1, k2, k3, k4, k5, k6, k7), told, dtold,
        ts_row, R)
    smask = accept .& (ts_row .> told) .& (ts_row .<= tacc)
    us = ifelse.(smask, interp, us)

    u = ifelse.(accept, utrial, uprev)
    k1 = ifelse.(accept, k7, k1)
    t = ifelse(accept, tacc, told)
    dt = ifelse(accept, dtacc, dtrej)
    qold = ifelse(accept, max(EEst, qoldinit), qold)
    nsteps = nsteps + T1
    # (t < tf) guard: dtacc legitimately collapses to ~0 on the final step
    retcode = ifelse((dt < dtmin) & (t < tf), T1, retcode)
    retcode = ifelse(nsteps >= maxsteps, T1 + T1, retcode)

    return u, k1, t, dt, qold, nsteps, retcode, us, accept, told, dtold
end

"""
    tsit5_replay_weights(record, saveat) -> weights

Precompute the constant interpolation weights for [`solve_tsit5_replay`](@ref)
from a `record` produced by [`solve_tsit5_record`](@ref). All comparisons and the
θ-division (guarded against the dt=0 empty slots) happen HERE, outside the
differentiated replay — pass the result as an Enzyme `Const` (it is data, not a
function of the differentiated parameters).

Returns `(; bmask, umask, us0row, M)`: `bmask` is `(7, M, n_save)` — per-slot
dense-output stage weights with the save mask folded in; `umask` is `(M, n_save)`
for the `uprev` term; `us0row` the plain `saveat == t0` prefill row.
"""
function tsit5_replay_weights(record, saveat::AbstractVector)
    (; dts, tolds, t0, tf, dtmin) = record
    T = typeof(tf)
    M = length(dts)
    n_save = length(saveat)
    R = tsit5_interp_matrix(T)

    ts = reshape(T.(saveat), 1, n_save)
    dts_col = reshape(dts, M, 1)
    tolds_col = reshape(tolds, M, 1)
    # committed step endpoint reproduces the final-step clamp of the forward pass
    tend = ifelse.((tf .- tolds_col .- dts_col) .< dtmin, tf, tolds_col .+ dts_col)
    mask = (dts_col .> zero(T)) .& (ts .> tolds_col) .& (ts .<= tend)   # (M, n_save)

    dtsafe = dts_col .+ (dts_col .== zero(T))               # dt=0 slots masked out
    Θ = (ts .- tolds_col) ./ dtsafe                         # (M, n_save)
    Θr = reshape(Θ, 1, M * n_save)
    P = vcat(Θr, Θr .^ 2, Θr .^ 3, Θr .^ 4)                 # (4, M*n_save)
    bmask = reshape(R * P, 7, M, n_save) .* reshape(mask, 1, M, n_save)
    umask = one(T) .* mask                                  # Bool -> T
    us0row = reshape(T.(saveat .== t0), 1, n_save)          # plain: saveat/t0 plain

    return (; bmask, umask, us0row, M)
end

"""
    solve_tsit5_replay(f, u0, p, record, weights) -> us

Differentiable replay of a recorded adaptive solve: an unrolled (trace-time,
non-`@trace`) sequence of exactly `M` Tsit5 steps whose per-step `dt` comes from
`record.dts`. Empty slots have dt = 0 and are exact identity steps, so the state
path needs no masking; saveat output is accumulated additively with the
precomputed constant `weights`. The body is comparison-free — the only pattern
Enzyme-through-Reactant currently reverse-differentiates correctly.

Gradient semantics: discrete adjoint with the step sequence frozen at the
recorded values (controller sensitivity dt(p) is dropped, as in other
discretize-then-optimize adjoints).

When differentiating, do NOT pass `record`/`weights` (NamedTuples of traced
arrays) through Enzyme annotations or closure captures — Enzyme-in-Reactant
mishandles traced arrays nested in tuple containers (errors or silently wrong
gradients). Differentiate [`tsit5_replay_flat`](@ref) instead, which takes only
bare arrays and plain scalars.
"""
function solve_tsit5_replay(f::F, u0::AbstractVecOrMat, p, record, weights) where {F}
    return tsit5_replay_flat(f, u0, p, record.dts, record.tolds, record.t0,
        typeof(record.tf), weights.bmask, weights.umask, weights.us0row, weights.M)
end

"""
    tsit5_replay_flat(f, u0, p, dts, tolds, t0, ::Type{T}, bmask, umask, us0row, M)

Flat-argument replay core: every argument is a bare array, plain scalar, or type.
This is the function to close over / annotate when calling `Enzyme.gradient`
inside a compiled region (mark everything except the differentiated argument as
`Const`; plain scalars need no annotation).
"""
function tsit5_replay_flat(f::F, u0::AbstractVecOrMat, p, dts, tolds, t0,
        ::Type{T}, bmask, umask, us0row, M::Integer) where {F, T}
    # sever any AD path into the recording: when record/weights are traced
    # intermediates of the same graph as the differentiated inputs, Enzyme's
    # Const(...) at the call boundary does NOT stop the flow (exp-3 finding:
    # gradients silently pick up invalid through-the-recording contributions).
    # EnzymeCore.ignore_derivatives is identity outside Reactant, an
    # enzyme-mlir stop-gradient op inside.
    dts = ignore_derivatives(dts)
    tolds = ignore_derivatives(tolds)
    bmask = ignore_derivatives(bmask)
    umask = ignore_derivatives(umask)
    us0row = us0row isa AbstractArray ? ignore_derivatives(us0row) : us0row
    N = length(u0)
    n_save = size(us0row, 2)

    tab = tsit5_tableau(T)
    uflat0 = reshape(u0, N, 1)
    us = uflat0 .* us0row                                   # t0 prefill (N, n_save)
    u = u0
    k1 = f(u0, p, t0)

    for i in 1:M     # plain loop: unrolls into the trace; no traced comparisons
        dt_i = sum(dts[1:1, i:i])       # traced scalar via 1-element reduce
        t_i = sum(tolds[1:1, i:i])      # (dt=0 slots: t_i=0, result unused)

        utrial, k2, k3, k4, k5, k6, k7 = tsit5_step(f, u, k1, p, t_i, dt_i, tab)
        K = hcat(reshape(k1, N), reshape(k2, N), reshape(k3, N), reshape(k4, N),
            reshape(k5, N), reshape(k6, N), reshape(k7, N))
        us = us .+ umask[i:i, :] .* reshape(u, N, 1) .+
             dt_i .* (K * bmask[:, i, :])

        u = utrial
        k1 = k7
    end

    return reshape(us, size(u0)..., n_save)
end

"""
    solve_tsit5_fixed(f, u0, p, tspan, saveat; dt) -> (us, retcode, nsteps)

Fixed-step Tsit5 with the same contract as [`solve_tsit5`](@ref). `dt` must be a
plain (non-traced) number since it determines the trip count. Save points are
filled by dense output from whichever step covers them.
"""
function solve_tsit5_fixed(f::F, u0::AbstractVecOrMat, p, tspan,
        saveat::AbstractVector; dt) where {F}
    T = float(promote_type(typeof(first(tspan)), typeof(last(tspan))))
    t0, tf = T(first(tspan)), T(last(tspan))
    dt = T(dt)
    n_total = max(Int32(round(Int, (tf - t0) / dt)), Int32(1))

    tab = tsit5_tableau(T)
    R = tsit5_interp_matrix(T)
    ts_row, us = _saveat_setup(u0, saveat, t0, T)

    u = u0
    k1 = f(u0, p, t0)

    @trace for i in Int32(1):n_total
        told = t0 + (i - Int32(1)) * dt
        # exact endpoint on the last step so saveat == tf can't miss by roundoff
        tnew = ifelse(i == n_total, tf, t0 + i * dt)

        utrial, k2, k3, k4, k5, k6, k7 = tsit5_step(f, u, k1, p, told, dt, tab)

        interp = tsit5_interpolate(u, (k1, k2, k3, k4, k5, k6, k7), told, dt,
            ts_row, R)
        smask = (ts_row .> told) .& (ts_row .<= tnew)
        us = ifelse.(smask, interp, us)

        u = utrial
        k1 = k7
    end

    return reshape(us, size(u0)..., length(saveat)), Int32(0), n_total
end
