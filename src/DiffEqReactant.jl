module DiffEqReactant

using ReactantCore: @trace
using EnzymeCore: ignore_derivatives

export solve_tsit5, solve_tsit5_fixed, ReactantTsit5
export solve_tsit5_record, tsit5_replay_weights, solve_tsit5_replay,
       tsit5_replay_flat

"""
    ReactantTsit5()

Algorithm marker for solving `SciMLBase.ODEProblem`s with [`solve_tsit5`](@ref).
The problem-based entry point lives in the SciMLBase package extension; the core
solvers only need `ReactantCore`.
"""
struct ReactantTsit5 end

include("tableaus.jl")
include("controller.jl")
include("tsit5.jl")

end # module DiffEqReactant
