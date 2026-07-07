# Tsit5 tableau constants, ported from SimpleDiffEq's _build_atsit5_caches
# (src/tsit5/atsit5_cache.jl) as loose T-scalars in a NamedTuple so they enter
# traced loop bodies as plain promoted constants rather than SVectors.
function tsit5_tableau(::Type{T}) where {T}
    (;
        c1 = T(0.161), c2 = T(0.327), c3 = T(0.9), c4 = T(0.9800255409045097),
        a21 = T(0.161),
        a31 = T(-0.008480655492356989), a32 = T(0.335480655492357),
        a41 = T(2.8971530571054935), a42 = T(-6.359448489975075),
        a43 = T(4.3622954328695815),
        a51 = T(5.325864828439257), a52 = T(-11.748883564062828),
        a53 = T(7.4955393428898365), a54 = T(-0.09249506636175525),
        a61 = T(5.86145544294642), a62 = T(-12.92096931784711),
        a63 = T(8.159367898576159), a64 = T(-0.071584973281401),
        a65 = T(-0.028269050394068383),
        a71 = T(0.09646076681806523), a72 = T(0.01), a73 = T(0.4798896504144996),
        a74 = T(1.379008574103742), a75 = T(-3.290069515436081),
        a76 = T(2.324710524099774),
        btilde1 = T(-0.00178001105222577714), btilde2 = T(-0.0008164344596567469),
        btilde3 = T(0.007880878010261995), btilde4 = T(-0.1447110071732629),
        btilde5 = T(0.5823571654525552), btilde6 = T(-0.45808210592918697),
        btilde7 = T(0.015151515151515152))
end

# Dense-output coefficients as a 7×4 matrix R: the interpolation weight of stage i
# at fraction θ ∈ (0, 1] is bᵢ(θ) = Σⱼ R[i, j] θʲ, so all seven weights at all save
# points come from one matmul R * [θ; θ²; θ³; θ⁴]. Values are the `rs` coefficients
# of SimpleDiffEq's bθs (src/tsit5/tsit5.jl:381-395).
function tsit5_interp_matrix(::Type{T}) where {T}
    T[1.0 -2.763706197274826 2.9132554618219126 -1.0530884977290216
      0.0 0.13169999999999998 -0.2234 0.1017
      0.0 3.9302962368947516 -5.941033872131505 2.490627285651253
      0.0 -12.411077166933676 30.33818863028232 -16.548102889244902
      0.0 37.50931341651104 -88.1789048947664 47.37952196281928
      0.0 -27.896526289197286 65.09189467479366 -34.87065786149661
      0.0 1.5 -4.0 2.5]
end
