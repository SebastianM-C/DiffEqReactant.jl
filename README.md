# DiffEqReactant.jl

> **Note**: this package is a [Claude Fable 5](https://www.anthropic.com/news/claude-fable-5-mythos-5)
> experiment — designed, implemented, and verified in an agentic session (human-directed,
> AI-executed). Treat it accordingly.

**Experimental** Reactant.jl/XLA-compatible ODE solving for GPU training of universal
differential equations (UDEs). Adaptive Tsit5 forward solves trace to StableHLO and run
on CPU/GPU; gradients come from a verified **record-and-replay** discrete adjoint that
works around current Enzyme-MLIR limitations on data-dependent loops.

Status: milestone 1 complete (2026-07). Everything below is backed by tests or logged
experiments; expect sharp edges and API churn.

## What works today

| Capability | Verification |
|---|---|
| Fixed-step traced Tsit5 (`solve_tsit5_fixed`) | matches SimpleDiffEq `GPUSimpleTsit5` to 1e-12 (F64) |
| Adaptive traced Tsit5, `@trace while` forward (`solve_tsit5`) | step-for-step identical to `GPUSimpleATsit5`; traced ≡ untraced at 1e-8 |
| Batched state `(d × b)`, shared-`dt` error norm | duplicated-IC columns bitwise equal |
| Record-and-replay gradients (`solve_tsit5_record` → `tsit5_replay_weights` → `tsit5_replay_flat`) | vs Float64 central finite differences: ∂/∂p ≈ 1e-5, ∂/∂u₀ ≈ 1e-7 |
| Lux MLP UDE training step, CPU **and** CUDA | 5/5 directional FD checks (best 4e-6); verified loss descent |
| `solve(prob, ReactantTsit5(); saveat=...)` → `ODESolution` | SciMLBase extension, retcodes mapped |

Package core depends only on **ReactantCore** (`@trace` is a no-op outside
`Reactant.compile`, so the same code runs as plain Julia) and **EnzymeCore**.
Reactant and SciMLBase are weak dependencies.

## UDE training on the GPU

The full runnable script is
[`experiments/ude/ude_cpu.jl`](experiments/ude/ude_cpu.jl) (same file runs CPU or GPU —
Reactant picks the backend; cap XLA's preallocation with
`XLA_REACTANT_GPU_MEM_FRACTION=0.35` if you share the GPU with a desktop). Condensed:

```julia
using Reactant, Enzyme, Lux, ComponentArrays, DiffEqReactant

const model = Chain(Dense(2 => 16, tanh), Dense(16 => 2))
const ps, st = Lux.setup(rng, model)
f_ude(u, p, t) = first(model(u, p, st))          # u :: (2 × batch)

const M = 32                                      # record buffer slots
loss_replay(p, u0, dts, tolds, bmask, umask, us0row, target) =
    sum(abs2, tsit5_replay_flat(f_ude, u0, p, dts, tolds, t0, Float32,
        bmask, umask, us0row, M) .- target) / length(target)

loss_and_grad(p, u0, args...) = (loss_replay(p, u0, args...),
    Enzyme.gradient(Enzyme.Reverse, Const(loss_replay), p, Const(u0),
        map(Const, args)...)[1])

# 1. record UNTRACED on the host (see "Reactant sharp edges" below for why)
_, rc, _, rec = solve_tsit5_record(f_ude, u0s, p0, tspan, saveat, M; reltol=1f-4)
w = tsit5_replay_weights(rec, saveat)

# 2. compile the loss+gradient step — the session's ONLY compiled module
lag = Reactant.@compile donated_args=:none loss_and_grad(pr, u0r, args...)

# 3. train: fresh host record per step, compiled gradient on the device
```

Training-step wall time (one compiled loss+gradient evaluation; 32 unrolled Tsit5
stages × 7 NN evals + full reverse pass; RTX 4080 SUPER vs CPU):

| batch | CPU | GPU | GPU advantage |
|---|---|---|---|
| 8 | 0.71 ms | 3.72 ms | 0.2× (launch-bound) |
| 1,024 | 37.4 ms | 4.27 ms | **8.8×** |
| 8,192 | 165.8 ms | 7.3 ms | **22.7×** |

The GPU is launch-bound (nearly flat across a 1000× batch increase) — batch generously.
At B=8192 the untraced host recording (~75 ms) dominates the step; that is the current
cost of the contamination workaround below.

## How gradients work: record-and-replay

Enzyme-MLIR cannot reverse-differentiate a data-dependent `stablehlo.while`
("WhileOp does not have known iteration count for cache removal"), so the adaptive
loop itself is never differentiated. Instead:

1. **Record** (not differentiated; run untraced): the adaptive `@trace while` loop
   writes each accepted step's `(dt, t)` into fixed-size `(1, M)` buffers via
   branch-free masked writes. Empty slots keep `dt = 0`.
2. **Replay** (differentiated): an *unrolled* loop over the M slots — smooth RK steps
   only, `dt = 0` slots are exact identity steps, saveat output accumulates against
   precomputed constant interpolation weights. No comparisons anywhere in the
   differentiated region.

Gradient semantics: discrete adjoint with the step sequence frozen at recorded values
(controller sensitivity `d(dt)/dp` is dropped — the same approximation as diffrax and
SciMLSensitivity's interpolating adjoints). Compile time scales with `M`
(M=32 ≈ half a minute; M=64 ≈ tens of minutes on CPU F64) — amortized once per shape.

## Stiff solvers: Rosenbrock23 (milestone 2, prototype verified)

A working RB23 prototype (van der Pol, μ=100) has every load-bearing piece verified;
porting into the package is implementation work, not research:

- **Traced step exact** (2.8e-17 vs plain Julia): W = I − γJ with the standard
  d = 1/(2+√2), three W-solves per attempt including the embedded error estimate.
- **Traced adaptive solve**: identical 93-step sequence, 7.8e-16 vs plain; reltol 1e-4
  solution within 1.3e-5 of a 2523-step reltol 1e-9 reference (an explicit method
  needs ~10⁴ steps on this problem).
- **Record-and-replay gradient: relerr 5.8e-8** vs FD64 — the replay recomputes J(u)
  inside the differentiated region (W is part of the method map; freezing it would
  corrupt the adjoint).
- **v1 requirement: user-supplied analytic Jacobian**, batched as `(1 × b)` blocks.
  Both AD-inside-trace routes fail on Reactant 0.2.254: `Enzyme.autodiff(Forward, …)`
  inside `@compile` hits a pass-manager error, and ForwardDiff cannot create duals
  over `TracedRNumber` (a clean `can_dual` extension gap).
- **Batched W-solve**: per-column W is block-diagonal ⇒ closed-form Cramer broadcast
  over the batch, d ≤ 3 for now (unrolled LU for larger states is future work).
- v1 scope: autonomous `f` (∂f/∂t = 0), mass matrix = I.

## Reactant sharp edges this package works around

Found on Reactant v0.2.254 (minimal reproducers exist for each; upstream issues in
preparation):

1. **Session contamination** — the first compiled module of a session is correct;
   mixing forward-only and Enzyme-containing compiles that re-trace shared functions
   silently corrupts later compiles *and* prebuilt-thunk executions with
   freshly-allocated inputs. Hence: record untraced on the host, keep the loss+grad
   thunk as the session's only compiled module, and use `donated_args=:none`.
2. **Plain-number loop carries silently dropped** by `@trace` loops — every scalar
   carry here is derived from `zero(eltype(u))` before loop entry; integer-derived
   constants are hoisted out as floats.
3. **Scalar `getindex` on traced arrays is disallowed** even inside traces — RHS
   functions must use length-1 slices (`p[1:1]`), and so does the replay.
4. Only bare arrays/plain scalars may cross the `Enzyme.gradient` boundary
   (NamedTuples of traced arrays error) — hence the flat `tsit5_replay_flat` API.

## License / caveats

Experimental research code; numerical results verified as described above but the API
will change. Issues and experiments live alongside the source (`experiments/`).
