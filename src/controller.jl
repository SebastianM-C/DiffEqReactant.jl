# PI step-size controller constants for 5th-order methods, matching
# SimpleDiffEq.build_adaptive_controller_cache (src/SimpleDiffEq.jl:46-56).
# All values are T so no Float64 leaks into Float32 traces.
function controller_constants(::Type{T}) where {T}
    (; beta1 = T(7 / 50), beta2 = T(2 / 25), qmax = T(10.0), qmin = T(1 / 5),
        gamma = T(9 / 10), qoldinit = T(1.0e-4))
end
