# SDDP with a pre-allocated cut pool

[`SDDP.jl`](https://sddp.dev/) (built on JuMP and MathOptInterface) is Julia's
reference library for Stochastic Dual Dynamic Programming—offering arbitrary
policy graphs, risk measures such as CVaR, Markovian states, and cut-selection
heuristics out of the box.

This tutorial shows how to write a custom, fixed-structure SDDP loop in
`ReactiveModel` when you want a single `@model` definition, direct warm-started
`ClpBackend` solves, or standalone native compilation via `juliac --trim=safe`.
(For an introductory 1-reservoir example verified against an extensive-form
tree, see [Small SDDP loop](sddp.md).)

## 1. The pre-allocated, non-degenerate cut pool

Just like `SDDP.jl` keeps one LP per stage node, we allocate one persistent
`LinearProblem` per stage $t \in 1:T$. Each stage $t < T$ receives outer
approximations of the future-cost function into a pre-allocated constraint
family:

```julia
@constraint benders[k in 1:data.cap] begin
    theta - sum(data.cut_slope[r, k] * v[r, H] for r in 1:R) >= data.cut_rhs[k]
end update_when :ncuts
```

Two details make this pattern fast and exact:

- **Non-degenerate dormant rows (`cut_rhs .= -1.0`)**: With `theta in [0.0, Inf]`,
  initializing unused rows to `cut_slope .= 0.0` and `cut_rhs .= -1.0` imposes
  $\theta \ge -1.0$. At $\theta = 0$, every dormant row has a strict slack of at
  least `1.0`—avoiding artificial primal degeneracy in the dual simplex basis
  while remaining mathematically redundant.
- **Incremental cut activation (`update_when :ncuts`)**: Whenever a backward pass
  appends cuts to stage $t$'s `cut_slope` / `cut_rhs` arrays and increments
  `point.ncuts`, `ReactiveModel` diffs the `benders` family and pushes **only**
  the newly added rows to the C solver without touching unchanged constraints.

The count works here because every batch appends cuts, changes the count
and affects only `benders`. For an edit to slot `k` at fixed count, call
`invalidate!(probs[t], :benders, k)` on each affected workspace before solving.
See [updating study data](../guide/concepts.md#Updating-study-data).

## 2. Complete runnable example (2-reservoir cascade)

The self-contained example below trains a 2-reservoir, 4-stage hydro-thermal
cascade over 12 iterations × 2 forward paths (24 cuts per stage) with
`ClpBackend()` and `safe_mode = true`, checking monotonic lower-bound
convergence, Monte-Carlo policy evaluation, and zero missed predicate updates:

```@example sddp_tutorial
using ReactiveModel, Statistics

const R, H, T, S = 2, 4, 4, 3
const N_ITER, B, CAP = 12, 2, 24
const PointT = NamedTuple{(:s, :ncuts, :v0),Tuple{Int,Int,NTuple{R,Float64}}}

struct StageData
    t::Int
    cap::Int
    v_min::NTuple{R,Float64}
    v_max::NTuple{R,Float64}
    turb_max::NTuple{R,Float64}
    hydro_prod::NTuple{R,Float64}
    therm_cap::Float64
    therm_cost::Float64
    deficit_cost::Float64
    term_val::NTuple{R,Float64}
    inflow::Array{Float64,3}   # (R, H, S)
    demand::Matrix{Float64}    # (H, S)
    cut_slope::Matrix{Float64} # (R, cap)
    cut_rhs::Vector{Float64}   # (cap,)
end

@model CascadeStage(data, point) begin
    @variable v0[r in 1:R] in [-Inf, Inf]
    @variable v[r in 1:R, h in 1:H] in [data.v_min[r], data.v_max[r]]
    @variable turb[r in 1:R, h in 1:H] in [0.0, data.turb_max[r]]
    @variable spill[r in 1:R, h in 1:H] in [0.0, Inf]
    @variable therm[h in 1:H] in [0.0, data.therm_cap]
    @variable deficit[h in 1:H] in [0.0, Inf]
    @variable theta in [0.0, Inf]

    @constraint init_stock[r in 1:R] v0[r] == point.v0[r]
    @constraint water_bal[r in 1:R, h in 1:H] begin
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) + turb[r, h] + spill[r, h] -
        (r > 1 ? turb[r - 1, h] + spill[r - 1, h] : 0.0) == data.inflow[r, h, point.s]
    end
    @constraint power_bal[h in 1:H] begin
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) +
        therm[h] + deficit[h] == data.demand[h, point.s]
    end
    @constraint benders[k in 1:data.cap] begin
        theta - sum(data.cut_slope[r, k] * v[r, H] for r in 1:R) >= data.cut_rhs[k]
    end update_when :ncuts

    @objective Min begin
        sum(data.therm_cost * therm[h] + data.deficit_cost * deficit[h] for h in 1:H) +
        sum(1e-4 * spill[r, h] for r in 1:R, h in 1:H) +
        sum(data.term_val[r] * (data.v_max[r] - v[r, H]) for r in 1:R) + theta
    end
end

function build_stages()
    v_min, v_max = (10.0, 15.0), (50.0, 65.0)
    stages = StageData[]
    for t in 1:T
        cap = t == T ? 0 : CAP
        inflow = [1.0 + 0.4 * cos(1.3 * s + 0.6 * t + 0.7 * r) for r in 1:R, h in 1:H, s in 1:S]
        demand = [420.0 + 60.0 * sin(1.1 * s + 0.5 * h + 0.4 * t) for h in 1:H, s in 1:S]
        term = t == T ? (45.0, 30.0) : (0.0, 0.0)
        push!(stages, StageData(t, cap, v_min, v_max, (2.2, 2.8), (120.0, 95.0),
                                260.0, 0.06, 0.50, term, inflow, demand,
                                zeros(R, cap), fill(-1.0, cap)))
    end
    stages
end

stages = build_stages()
v_init = (30.0, 40.0)
p0 = PointT((1, 0, v_init))
probs = [LinearProblem(CascadeStage, sd, p0;
                       backend=ClpBackend(), safe_mode=true) for sd in stages]

z_lb = Float64[]
v_trial = Array{Float64,3}(undef, R, B, T)

for iter in 1:N_ITER
    nc_prev = (iter - 1) * B
    # Forward pass
    for b in 1:B
        vcur = v_init
        for t in 1:T
            s = mod1(iter + b + t, S)
            sol = solve(probs[t], PointT((s, t == T ? 0 : nc_prev, vcur)))
            vcur = (primal(sol, :v, (1, H)), primal(sol, :v, (2, H)))
            for r in 1:R; v_trial[r, b, t] = vcur[r]; end
        end
    end
    # Backward pass: compute expected dual cuts
    nc_cur = iter * B
    for t in T:-1:2
        target = stages[t - 1]
        for b in 1:B
            v0p = (v_trial[1, b, t - 1], v_trial[2, b, t - 1])
            q_sum, lam1, lam2 = 0.0, 0.0, 0.0
            for s in 1:S
                sol = solve(probs[t], PointT((s, t == T ? 0 : nc_cur, v0p)))
                q_sum += objective_value(sol) / S
                lam1 += dual(sol, :init_stock, 1) / S
                lam2 += dual(sol, :init_stock, 2) / S
            end
            slot = (iter - 1) * B + b
            target.cut_slope[1, slot] = lam1
            target.cut_slope[2, slot] = lam2
            target.cut_rhs[slot] = q_sum - (lam1 * v0p[1] + lam2 * v0p[2])
        end
    end
    # Stage-1 lower bound across initial realizations
    lb = mean(objective_value(solve(probs[1], PointT((s, nc_cur, v_init)))) for s in 1:S)
    push!(z_lb, lb)
end

# Out-of-sample Monte-Carlo evaluation
mc_costs = Float64[]
for m in 1:24
    vcur, tot = v_init, 0.0
    for t in 1:T
        s = mod1(m * 5 + t * 3, S)
        sol = solve(probs[t], PointT((s, t == T ? 0 : N_ITER * B, vcur)))
        tot += objective_value(sol) - (t < T ? primal(sol, :theta) : 0.0)
        vcur = (primal(sol, :v, (1, H)), primal(sol, :v, (2, H)))
    end
    push!(mc_costs, tot)
end
z_ub = mean(mc_costs)

@assert z_lb[1] < z_lb[end]
@assert abs(z_ub - z_lb[end]) / z_ub < 0.05
@assert all(c.missed == 0 for p in probs[1:T-1] for c in update_report(p))
println("LB: ", round(z_lb[1]; digits=1), " -> ", round(z_lb[end]; digits=1),
        " | MC UB: ", round(z_ub; digits=1))
nothing # hide
```

## 3. Scaling to thousands of cuts: amortized doubling (`64 → 128 → 256 → ...`)

Pre-allocating `cap = 512` or `2048` rows works well, yet early SDDP iterations
carry mostly dormant rows. In `ReactiveModel`, the index range `1:data.cap` is
purely **runtime data** (`Vector{Int}`), not a compile-time type parameter:

- Start with a modest pool (`cap = 64`).
- Whenever `ncuts` reaches `data.cap`, allocate a new `StageData` with
  `new_cap = 2 * data.cap`, copy the valid cuts, and build a fresh
  `LinearProblem(CascadeStage, sd, ...)` (or `similar` for
  worker threads).
- Because `CascadeStage` keeps the exact same Julia types, doubling capacity
  triggers **zero Julia recompilation**—only a fast `O(log K_max)` solver
  re-instantiation that keeps early-iteration LPs small.

See [Benchmarks & comparison](../benchmarks.md) and `benchmarks/sddp_benchmark.jl`
for the full 6-reservoir, 5,632-cut SDDP comparison against dynamic `@constraint`
in JuMP across `HiGHS` and `Clp`.
