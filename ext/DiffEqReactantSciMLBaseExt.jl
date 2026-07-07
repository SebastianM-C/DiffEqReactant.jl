module DiffEqReactantSciMLBaseExt

using DiffEqReactant: DiffEqReactant, ReactantTsit5, solve_tsit5
using SciMLBase: SciMLBase, ReturnCode

function retcode_map(rc)
    rci = Int(round(Float64(rc)))
    rci == 0 && return ReturnCode.Success
    rci == 1 && return ReturnCode.DtLessThanMin
    rci == 2 && return ReturnCode.MaxIters
    return ReturnCode.Failure
end

"""
    solve(prob::SciMLBase.AbstractODEProblem, alg::ReactantTsit5; saveat, kwargs...)

Solve an out-of-place `ODEProblem` with [`DiffEqReactant.solve_tsit5`](@ref) and
wrap the result in a standard `ODESolution`. `saveat` is required — the save grid
must be static. Remaining kwargs (`abstol`, `reltol`, `dt0`, `maxiters`, `dtmin`)
are forwarded to `solve_tsit5`.

This entry point is for use OUTSIDE `Reactant.@compile` (it materializes host
arrays for the solution object). Inside compiled regions use the array-level
`solve_tsit5` / `solve_tsit5_record` / `tsit5_replay_flat` API directly.
"""
function SciMLBase.solve(prob::SciMLBase.AbstractODEProblem, alg::ReactantTsit5;
        saveat = nothing, kwargs...)
    SciMLBase.isinplace(prob) &&
        throw(ArgumentError("ReactantTsit5 requires an out-of-place ODEProblem"))
    saveat === nothing &&
        throw(ArgumentError("ReactantTsit5 requires an explicit `saveat` grid"))
    ts = collect(saveat)
    us, rc, _ = solve_tsit5(prob.f.f, prob.u0, prob.p, prob.tspan, ts; kwargs...)
    uvec = [copy(Array(selectdim(us, ndims(us), j))) for j in eachindex(ts)]
    return SciMLBase.build_solution(prob, alg, ts, uvec;
        retcode = retcode_map(rc), calculate_error = false)
end

"""
    solve_tsit5(prob::SciMLBase.AbstractODEProblem, ::ReactantTsit5; saveat, kwargs...)

Convenience method unpacking an out-of-place `ODEProblem` into the array-level
[`solve_tsit5`](@ref). Returns the raw `(us, retcode, nsteps)` tuple — safe to
use inside compiled regions, unlike the `ODESolution`-building `solve` method.
"""
function DiffEqReactant.solve_tsit5(prob::SciMLBase.AbstractODEProblem,
        ::ReactantTsit5; saveat, kwargs...)
    SciMLBase.isinplace(prob) &&
        throw(ArgumentError("solve_tsit5 requires an out-of-place ODEProblem"))
    return solve_tsit5(prob.f.f, prob.u0, prob.p, prob.tspan, saveat; kwargs...)
end

end # module DiffEqReactantSciMLBaseExt
