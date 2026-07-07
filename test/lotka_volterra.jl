# Shared Lotka-Volterra definitions for the experiment test files.
# Two forms of the same RHS: SVector form for the SimpleDiffEq reference solvers,
# batch-matrix form (slice + vcat, no scalar state indexing) for DiffEqReactant.
using StaticArrays

lv_sv(u, p, t) = SVector(p[1] * u[1] - p[2] * u[1] * u[2],
    -p[3] * u[2] + p[4] * u[1] * u[2])

# length-1 slice reads of p, not p[i]: scalar getindex on traced arrays is
# disallowed by Reactant's GPUArraysCore integration even inside traces
function lv_mat(u, p, t)
    x = u[1:1, :]
    y = u[2:2, :]
    return vcat(p[1:1] .* x .- p[2:2] .* x .* y, -p[3:3] .* y .+ p[4:4] .* x .* y)
end

const LV_P64 = [1.5, 1.0, 3.0, 1.0]
const LV_U064 = [1.0, 1.0]
const LV_TSPAN64 = (0.0, 10.0)
