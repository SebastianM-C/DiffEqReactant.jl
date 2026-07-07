using Test

@testset "DiffEqReactant" begin
    include("smoke_trace.jl")      # exp 0: Reactant capability canary — keep first
    include("fixed_step.jl")       # exp 1: fixed-step vs SimpleDiffEq reference
    include("adaptive_forward.jl") # exp 2: adaptive forward vs GPUSimpleATsit5
    include("gradients.jl")        # exp 3: reverse AD through the adaptive solve
    include("sciml_solve.jl")      # SciMLBase ext: solve(prob, ReactantTsit5())
end
