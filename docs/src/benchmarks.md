# Benchmarks & comparison

These benchmarks answer two complementary questions on 288-LP synthetic
cascade sweeps: **Act 1** measures how much modeling ergonomics costs in JuMP
versus a single `@model` when both use the same incremental MOI solver
(`HiGHS`), while **Act 2** explains why `Clp` is the fastest solver on small
and medium LPs, why it appears slower through `Clp.jl`, and how `ClpBackend`
unlocks its warm-start.

Measured on **Apple M1 Max** (macOS `aarch64`, **Julia 1.13.2**, `JuMP 1.32.1`,
`HiGHS 1.26.1` / `HiGHS_jll 1.15.1`, `Clp 1.4.0` / `Clp_jll`, `ThreadTeams 1.3.0`),
taking the median of 11 rotating passes × 288 LPs (32 inflow/price scenarios ×
9 initial stocks; construction and warmup excluded; `ReactiveModel` in
`"trim_safe"` mode; see [synthetic input specification](benchmark-inputs.md) and
[JuMP comparison code](benchmarks-jump.md)).

## Act 1 — Incremental solver (`HiGHS`): ergonomics vs speed in 3 stages

`HiGHS.jl` is an excellent incremental MOI solver: when a persistent JuMP model
pushes only changed values, it avoids rebuilding the native LP. However, reaching
`ReactiveModel` throughput requires progressing through three increasingly
imperative update patterns in JuMP, whereas `ReactiveModel` keeps one compact
`@model` throughout.

![Act 1: HiGHS ergonomics vs speed](assets/bench-highs-stages.svg)

### Side-by-side: progressive JuMP tuning vs one `@model`

```@raw html
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem;align-items:start;">
<div>
<p><strong>JuMP — 3 stages toward flat-buffer speed</strong></p>
```

```julia
# Stage 1: Named containers, unconditional update (~991 µs Large 1T)
function jump_user_update!(state, point)
    for r in state.R
        lvl = SV.initial_volume_bound(state.data, point, r)
        set_lower_bound(state.V0[r], lvl)
        set_upper_bound(state.V0[r], lvl)
    end
    for r in state.R, t in state.T
        set_normalized_rhs(state.water_balance[r, t],
            SV.inflow_value(state.data, point, r, t))
    end
    for u in state.E, g in 1:state.data.ngroups[u], t in state.T
        set_objective_coefficient(state.model, state.q[u, g, t],
            SV.profit(state.data, point, u, g, t))
    end
    # ... plus final_volume, bellman_cut, min/max_final, flow bounds
end

# Stage 2: Named containers, manual block guards (~643 µs Large 1T)
function jump_user_update_predicated!(state, point)
    old = state.previous[]
    SV.stocks_changed(old, point)   && update_stock_bounds!(state, point)
    SV.scenario_changed(old, point) && update_inflows!(state, point)
    SV.region_changed(old, point)   && update_cuts!(state, point)
    SV.profits_changed(old, point)  && update_profits!(state, point)
    state.previous[] = point
end

# Stage 3: Flat buffers + elementwise diff (~562 µs Large 1T)
function jump_update!(state, point)
    old = state.previous[]
    if SV.rhs_changed(old, point)
        SV.row_rhs!(state.scratch_rhs, state.data, state.l, point)
        for j in 1:state.l.nrows
            if !isequal(state.rhs[j], state.scratch_rhs[j])
                set_normalized_rhs(state.rowrefs[j], state.scratch_rhs[j])
                state.rhs[j] = state.scratch_rhs[j]
            end
        end
    end
    # ... same scratch-buffer + diff boilerplate for bounds and costs
    state.previous[] = point
end
```

```@raw html
</div>
<div>
<p><strong>ReactiveModel — one <code>@model</code> across all stages (529 µs Large 1T)</strong></p>
```

```julia
@model SyntheticValleyDSL(data, sel) begin
    # Variable families declare their own update predicates inline
    @variable initial_volumes[r in R] in [
        SV.initial_volume_bound(data, sel, r),
        SV.initial_volume_bound(data, sel, r),
    ] update_when ((prev, cur) -> SV.stocks_changed(prev, cur))

    @variable volumes[r in R, t in T] in
        SV.volume_bounds(data, sel, r, t) update_when false
    @variable debits[u in U, t in T] in
        SV.flow_bounds(data, sel, u, t) update_when ((p, c) -> SV.stocks_changed(p, c))
    @variable group_debits[u in E, g in 1:ng[u], t in T] in
        SV.group_flow_bounds(data, sel, u, g, t) update_when ((p, c) -> SV.stocks_changed(p, c))
    @variable vB in [-Inf, Inf] update_when false

    # Constraints: structural LHS is static, RHS tracks scenario/region
    @constraint water_balance[r in R, t in T] begin
        (t == 1 ? -1.0 * initial_volumes[r] : -1.0 * volumes[r, t - 1]) +
        1.0 * volumes[r, t] +
        sum(dt[t] * debits[u, t] for u in U if up[u] == r) -
        sum(dt[t] * debits[u, t] for u in U if dn[u] == r) ==
        SV.inflow_value(data, sel, r, t)
    end update_lhs_when false update_rhs_when ((p, c) -> SV.scenario_changed(p, c))

    # ... group_sum, final_volume, bellman_cut, min_final, max_final

    @objective Max begin
        1.0 * vB + sum(SV.profit(data, sel, u, g, t) * group_debits[u, g, t]
                       for t in T, u in E, g in 1:ng[u])
    end update_when ((p, c) -> SV.profits_changed(p, c))
end

# Same @model works unchanged with HiGHSBackend() or ClpBackend()
prob = LinearProblem(ConstData(SyntheticValleyDSL(data), data), p0;
                     backend=HiGHSBackend())
```

```@raw html
</div>
</div>
```

*(Complete runnable formulations and update routines are documented in
[JuMP comparison code](benchmarks-jump.md).)*

### Table 1 — HiGHS (`HiGHS_jll`, incremental on both sides, 288 LPs)

| Configuration | `Small` (50×44) 1T | `Small` 8T | `Medium` (172×102) 1T | `Medium` 8T | `Large` (390×236) 1T | `Large` 8T | Julia allocs / 288 LPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RM (`HiGHSBackend`, `trim_safe`)** | **332 µs** | **48 µs** | **343 µs** | **51 µs** | **529 µs** | **83 µs** | **0 B** |
| JuMP / HiGHS (flat buffers) | 342 µs | 52 µs | 351 µs | 52 µs | 562 µs | 86 µs | 660 KiB – 1.93 MiB |
| JuMP / HiGHS (named, guarded) | 346 µs | 51 µs | 386 µs | 56 µs | 643 µs | 97 µs | 656 KiB – 3.87 MiB |
| JuMP / HiGHS (named, unconditional) | 394 µs | 58 µs | 538 µs | 78 µs | 991 µs | 145 µs | 2.38 – 16.44 MiB |

*(Values are median wall time per LP = sweep median / 288; 8T measures 8-worker
throughput across 8 independent workspaces.)*

## Act 2 — Unlocking `Clp` warm-start (`Clp_jll`)

![Act 2: Unlocking Clp warm-start](assets/bench-clp-vs-highs.svg)

- **Low C entry cost in `Clp_dual` warm-start**: On small and medium LPs,
  warm-starting `Clp_dual` has a very small C call overhead (~35 µs per solve on
  `Small`) compared with the ~300 µs C++ entry overhead of `Highs_run` on the
  same sizes.
- **Why `Clp.jl` appears slower than `HiGHS.jl` here**: `Clp.jl` 1.4—which is
  in maintenance mode as the Julia/JuMP ecosystem focuses on `HiGHS.jl`—reports
  `MOI.supports_incremental_interface == false`. As a result, numerical updates
  invalidate the inner cache and reload the LP cold through `Clp_loadProblem`
  (`14–177 MiB` of Julia heap allocations per 288-LP sweep; see
  [adapter diagnostics](benchmark-diagnostics.md)), making `JuMP / Clp.jl`
  slower than `JuMP / HiGHS` despite `Clp` being faster natively on these sizes.
- **Zero-change switch in `ReactiveModel`**: Passing `backend=ClpBackend()` to
  `LinearProblem` without modifying a single line of `@model` pushes direct
  incremental C updates and warm-starts `Clp_dual` on the exact same `Clp_jll`
  binary, reaching **37–239 µs/LP** with **0 B** Julia heap allocations.

### Table 2 — Clp (`Clp_jll`, 288 LPs)

| Configuration | `Small` (50×44) 1T | `Small` 8T | `Medium` (172×102) 1T | `Medium` 8T | `Large` (390×236) 1T | `Large` 8T | Julia allocs / 288 LPs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RM (`ClpBackend`, `trim_safe`)** | **37 µs** | **16 µs** | **68 µs** | **16 µs** | **239 µs** | **39 µs** | **0 B** |
| JuMP / Clp.jl (flat + `reset_inner`) | 148 µs | 57 µs | 331 µs | 72 µs | 1,379 µs | 218 µs | 14.5 – 63.8 MiB |
| JuMP / Clp.jl (flat, warm opts) | 437 µs | 344 µs | 623 µs | 358 µs | 1,687 µs | 420 µs | 14.6 – 63.8 MiB |
| JuMP / Clp.jl (flat, default opts) | 454 µs | 345 µs | 596 µs | 356 µs | 1,297 µs | 404 µs | 14.2 – 63.4 MiB |
| JuMP / Clp.jl (named, guarded) | 444 µs | 344 µs | 646 µs | 360 µs | 1,729 µs | 421 µs | 14.6 – 65.9 MiB |
| JuMP / Clp.jl (named, unconditional) | 849 µs | 702 µs | 1,124 µs | 736 µs | 2,351 µs | 790 µs | 37.8 – 176.9 MiB |

## Compilation & edit latency: `"dev"` vs `"trim_safe"`

Measured on a 25-variable-family + 25-constraint-family `@model` (`ClpBackend`,
Apple Silicon, Julia 1.13.2):

| Metric | `"dev"` *(default)* | `"trim_safe"` |
| :--- | ---: | ---: |
| Cold build + first `solve` | **2.0 s** | 8.9 s |
| Incremental 1-constraint edit (`Revise`) | **~0.05 s** | ~0.9 s |
| Internal payload type size | **25 B** | 20.9 KB |
| Warm 200-LP RHS sweep (60×60 LP) | 35 µs/LP | **12 µs/LP (0 KB)** |
| `juliac --trim=safe` native executable | — | **Supported** |

## Reproduce on your machine

All multi-frontend scripts live in the separate `--project=benchmarks`
environment:

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks benchmarks/test_reproduce.jl
julia --startup-file=no --project=benchmarks benchmarks/test_frontends.jl small medium large
```

| Script | Purpose | Example command |
| :--- | :--- | :--- |
| `benchmarks/reproduce.jl` | Short serial check across RM, JuMP, MOI and POI | `julia --startup-file=no --project=benchmarks benchmarks/reproduce.jl "$out" 5` |
| `benchmarks/parallel_comparison.jl` | Full 1T / 8T sweep ([protocol](parallel-results.md#Run-the-benchmark)) | `julia --startup-file=no --project=benchmarks -t 8 benchmarks/parallel_comparison.jl "$out" 11 8 32 9` |
| `benchmarks/compilation_scaling.jl` | Cold compile scaling vs family/key counts ([protocol](compilation-results.md)) | `julia --startup-file=no --project=. benchmarks/compilation_scaling.jl "$out/f4.toml" 4 1` |
| `benchmarks/diagnose_clp_cache.jl` | Clp MOI cache reload diagnostic ([details](benchmark-diagnostics.md)) | `julia --startup-file=no --project=benchmarks benchmarks/diagnose_clp_cache.jl "$out" 11` |

> [!NOTE]
> `ReactiveModel` defaults to `execution_mode = "dev"`. To benchmark the
> zero-allocation `"trim_safe"` path, add
> `[ReactiveModel]\nexecution_mode = "trim_safe"` to `LocalPreferences.toml` in
> the target project directory.

### Detailed reference pages

- [Modeling approaches (JuMP, MOI, POI & RM)](why/ergonomics.md)
- [Measuring repeated solves](why/performance.md)
- [Serial and parallel protocol](parallel-results.md) & [JuMP comparison code](benchmarks-jump.md)
- [Synthetic input specification](benchmark-inputs.md) & [adapter diagnostics](benchmark-diagnostics.md)
- [Compilation scaling protocol](compilation-results.md) & [internal design](guide/design.md)
