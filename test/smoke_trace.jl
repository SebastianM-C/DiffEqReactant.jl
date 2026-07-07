# Experiment 0: no solver code. Validates the two Reactant capabilities the whole
# milestone rests on, before any integrator enters the picture:
#   (a) @trace while with a data-dependent condition compiles and matches plain Julia
#   (b) Enzyme-through-Reactant reverse mode differentiates through a traced while,
#       with checkpointing=false and =true, matching plain-Julia Enzyme (LLVM) results
#
# Every data-dependent loop also carries an iteration cap in its condition — the
# same retcode/maxiters discipline the solver uses — so no choice of inputs can
# spin forever. Progress is printed eagerly so a hang is attributable to a stage.
using Test
using Reactant
using Enzyme
using ReactantCore: @trace

stage(msg) = (println("[exp0] ", msg); flush(stdout))

# (a) data-dependent trip count, scalar carry
function halve_until(x)
    s = sum(abs2, x)
    n = Int32(0)
    @trace while (s > 1.0f0) & (n < Int32(100))
        s = s * 0.5f0
        n = n + Int32(1)
    end
    return s, n
end

# (b1) fixed trip count expressed as a traced while, matmul inside
function loss_fixed_trips(W, x)
    y = x
    i = Int32(0)
    @trace while i < Int32(5)
        y = tanh.(W * y)
        i = i + Int32(1)
    end
    return sum(abs2, y)
end

# (b2) data-dependent trip count driven by the evolving state — the shape of an
# adaptive solver loop. The 1.2y term makes the map expansive from ||x||∞ > 5, so
# the threshold is provably reached; the cap bounds it regardless.
function loss_datadep(W, x; checkpointing::Bool)
    y = x
    i = Int32(0)
    @trace checkpointing=checkpointing while (sum(abs2, y) < 400.0f0) & (i < Int32(50))
        y = 1.2f0 .* y .+ tanh.(W * y)
        i = i + Int32(1)
    end
    return sum(abs2, y)
end
loss_datadep_nockpt(W, x) = loss_datadep(W, x; checkpointing = false)
loss_datadep_ckpt(W, x) = loss_datadep(W, x; checkpointing = true)

@testset "exp0: traced while smoke" begin
    x = Float32[6.0, 1.0, -2.0]
    xr = Reactant.to_rarray(x)
    W = Float32[0.5 0.2 -0.1; -0.3 0.8 0.1; 0.2 -0.4 0.6]
    Wr = Reactant.to_rarray(W)

    stage("plain halve_until")
    s_plain, n_plain = halve_until(x)
    stage("@jit halve_until (first XLA compile)")
    @time s_c, n_c = @jit halve_until(xr)
    @test Float32(s_c) ≈ s_plain
    @test Int32(n_c) == n_plain
    stage("halve_until OK: n=$(n_plain)")

    @testset "fixed-trip traced while forward + gradient" begin
        stage("plain loss_fixed_trips")
        l_plain = loss_fixed_trips(W, x)
        stage("@jit loss_fixed_trips")
        @time l_c = @jit loss_fixed_trips(Wr, xr)
        @test Float32(l_c) ≈ l_plain rtol=1e-6

        stage("plain Enzyme gradient (LLVM)")
        g_plain = Enzyme.gradient(Reverse, loss_fixed_trips, W, Const(x))[1]
        stage("@jit Enzyme gradient through fixed-trip while")
        @time g_c = @jit Enzyme.gradient(Reverse, loss_fixed_trips, Wr, Const(xr))
        @test Array(g_c[1]) ≈ g_plain rtol=1e-5
        stage("fixed-trip gradient OK")
    end

    @testset "data-dependent traced while forward + gradient" begin
        stage("plain loss_datadep")
        l_plain = loss_datadep_nockpt(W, x)
        stage("@jit loss_datadep forward")
        @time l_c = @jit loss_datadep_nockpt(Wr, xr)
        @test Float32(l_c) ≈ l_plain rtol=1e-6

        stage("plain Enzyme gradient (LLVM)")
        g_plain = Enzyme.gradient(Reverse, loss_datadep_nockpt, W, Const(x))[1]

        stage("@jit Enzyme gradient, checkpointing=false")
        @time g_nockpt = @jit Enzyme.gradient(Reverse, loss_datadep_nockpt, Wr,
            Const(xr))
        @test Array(g_nockpt[1]) ≈ g_plain rtol=1e-5
        stage("checkpointing=false gradient OK")

        stage("@jit Enzyme gradient, checkpointing=true")
        @time g_ckpt = @jit Enzyme.gradient(Reverse, loss_datadep_ckpt, Wr, Const(xr))
        @test Array(g_ckpt[1]) ≈ g_plain rtol=1e-5
        stage("checkpointing=true gradient OK")
    end
end
