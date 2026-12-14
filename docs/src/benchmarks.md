# Benchmarks & comparison

## Self-contained benchmark: 3-reservoir Hydro-Thermal SDP

To measure repeated LP solving in a realistic multi-stage loop rather than an
isolated micro-kernel, `benchmarks/sdp_benchmark.jl` solves a self-contained
**3-reservoir, 4-thermal-unit Stochastic Dynamic Programming (SDP)** problem
over 12 weekly stages (`24` hours/week, `340` variables × `126` explicit affine
constraints):

- **Backward Bellman pass**: `12 × 27 states × 8 scenarios = 2,592` LPs,
  building exact outer-approximation water-value cuts from initial-stock duals.
- **Forward Monte-Carlo simulation**: `12 × 64 trajectories = 768` LPs,
  evaluating the policy over 64 inflow/demand paths.
- **Total**: **3,360 LPs** per complete SDP solve, storing cuts in
  `cut_slope[r, k, point.t + 1]` so `ReactiveModel` updates slopes across stages
  with zero structural rebuilds (verified under `safe_mode=true` with `0` missed
  updates).

## HiGHS on one thread, 14 December 2026

The [benchmark source at bce1c28](https://github.com/LaurentPlagne/ReactiveModel.jl/blob/bce1c28fa645f8441eb6b595c8d146c5a55e2e11/benchmarks/sdp_benchmark.jl)
runs both ReactiveModel modes alongside the three JuMP implementations.
The machine was an Apple M1 Max running Julia 1.13.2, JuMP 1.32.1 and
HiGHS.jl 1.26.1 with HiGHS 1.15.1. Each variant completed a warm-up and an
allocation check. Five timed passes followed, rotating which variant ran first.
Each pass checks the initial Bellman value and mean simulation cost against the
same reference. The verification run recorded zero missed updates.

| Implementation | Median | Min–max | Median Julia bytes per pass |
|:--|--:|--:|--:|
| ReactiveModel (`dev`, default) | 1.72 s | 1.52–1.90 s | 52,074,256 |
| ReactiveModel (`trim_safe`) | 1.68 s | 1.59–1.83 s | 368 |
| JuMP, flat buffers | 1.85 s | 1.64–2.03 s | 12,213,200 |
| JuMP, guarded updates | 1.92 s | 1.87–2.06 s | 15,984,496 |
| JuMP, idiomatic updates | 3.13 s | 2.79–3.20 s | 103,507,312 |

Another multithreaded computation was running on the machine during this
campaign. CPU contention may have affected wall times. The timing ranges
overlap for both ReactiveModel modes and flat JuMP.
The larger difference between the two modes is in Julia allocation volume.
The totals cover all 3,360 solves and timing overhead. They exclude native
solver memory. See the [raw samples, settings and checks](assets/sdp-modes-2026-12-14.toml).

To reproduce the table, start with the default `dev` preference. The script
selects `trim_safe` explicitly for the specialized problem.

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks -t 1 benchmarks/sdp_benchmark.jl modes.toml 5 --modes
```

## Earlier single-thread and eight-thread measurements

The plots and code annotations below come from the earlier campaign with
eight variants. Compare implementations within a single campaign.

Measured on **Apple M1 Max** (macOS `aarch64`, **Julia 1.13.2**, `JuMP 1.32.1`,
`HiGHS 1.26.1` / `HiGHS_jll 1.15.1`, `Clp 1.4.0` / `Clp_jll`, `ThreadTeams 1.3.0`,
`ReactiveModel` in `"trim_safe"` mode).

## Act 1 — Incremental MOI solver (`HiGHS`): ergonomics vs speed

`HiGHS.jl` is an excellent incremental MOI solver. With persistent models, hand-tuned
JuMP approaches `ReactiveModel`'s throughput—at the cost of progressively more
manual update machinery. `ReactiveModel` keeps a single declarative `@model`.

![Act 1: HiGHS stages on Hydro-Thermal SDP](assets/bench-highs-stages.svg)

### Side-by-side: 3 stages of JuMP tuning vs one `@model`

```@raw html
<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem;align-items:start;">
<div>
<p><strong>JuMP — 3 progressive update stages (<code>benchmarks/sdp_benchmark.jl</code>)</strong></p>
```

```julia
# Stage 1: Idiomatic SDDP.parameterize style (2.52 s 1T / 380 ms 8T)
function update_jump_idiomatic!(st, point)
    d, m, t, s, v0p = st.data, st.model, point.t, point.s, point.v0
    for r in 1:R
        set_normalized_rhs(st.init_stock[r], v0p[r])
    end
    for r in 1:R, h in 1:H
        set_upper_bound(st.turb[r, h], d.turb_max[r] * d.hydro_avail[r, t, s])
        set_normalized_rhs(st.water_bal[r, h], d.inflow[r, h, t, s])
    end
    for h in 1:H
        set_normalized_rhs(st.power_bal[h], d.demand[h, t, s])
    end
    for g in 1:G, h in 1:H
        set_upper_bound(st.therm[g, h], d.therm_max[g] * d.therm_avail[g, t])
        set_objective_coefficient(m, st.therm[g, h], d.therm_cost[g] * d.fuel_mult[t, s])
    end
    for k in 1:K
        set_normalized_rhs(st.bellman[k], d.cut_rhs[k, t + 1])
        for r in 1:R
            set_normalized_coefficient(st.bellman[k], st.v[r, H], -d.cut_slope[r, k, t + 1])
        end
    end
end

# Stage 2: Manual block guards around named containers (1.76 s 1T / 280 ms 8T)
function update_jump_guarded!(st, point)
    prev, t, s, v0p = st.previous[], point.t, point.s, point.v0
    if prev.v0 != v0p
        for r in 1:R; set_normalized_rhs(st.init_stock[r], v0p[r]); end
    end
    if prev.t != t
        # ... update therm upper bounds and Bellman cut slopes/RHS
    end
    if (prev.t, prev.s) != (t, s)
        # ... update turb upper bounds, inflows, demand, and fuel costs
    end
    st.previous[] = point
end

# Stage 3: Flat buffers + direct_model + elementwise diff (1.72 s 1T / 274 ms 8T)
function update_jump_flat!(st, point)
    # Uses concrete-typed x[1:NCOLS], eq_rows, ge_rows and cur_ub / cur_eq_rhs /
    # cur_ge_rhs / cur_obj / cur_cut_slope caches:
    if prev.t != t
        for k in 1:K, r in 1:R
            slope = d.cut_slope[r, k, t + 1]
            if !isequal(slope, st.cur_cut_slope[r, k])
                set_normalized_coefficient(st.ge_rows[k], st.x[col_v(r, H)], -slope)
                st.cur_cut_slope[r, k] = slope
            end
        end
    end
    # ... same boilerplate diff for bounds, RHS, and objective coefficients
end
```

```@raw html
</div>
<div>
<p><strong>ReactiveModel — one <code>@model</code>, dependencies inferred (1.59 s 1T / 255 ms 8T)</strong></p>
```

```julia
@model HydroThermalSDP(data, point) begin
    @variable v0[r in 1:R] in [-Inf, Inf]
    @variable v[r in 1:R, h in 1:H] in [data.v_min[r], data.v_max[r]]
    @variable turb[r in 1:R, h in 1:H] in
        [0.0, data.turb_max[r] * data.hydro_avail[r, point.t, point.s]]
    @variable spill[r in 1:R, h in 1:H] in [0.0, Inf]
    @variable therm[g in 1:G, h in 1:H] in
        [0.0, data.therm_max[g] * data.therm_avail[g, point.t]]
    @variable deficit[h in 1:H] in [0.0, Inf]
    @variable theta in [0.0, Inf]

    @constraint init_stock[r in 1:R] v0[r] == point.v0[r]

    @constraint water_bal[r in 1:R, h in 1:H] begin
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) +
        turb[r, h] + spill[r, h] -
        (r > 1 ? turb[r - 1, h] + spill[r - 1, h] : 0.0) ==
        data.inflow[r, h, point.t, point.s]
    end

    @constraint power_bal[h in 1:H] begin
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) +
        sum(therm[g, h] for g in 1:G) +
        deficit[h] == data.demand[h, point.t, point.s]
    end

    @constraint bellman[k in 1:K] begin
        theta - sum(data.cut_slope[r, k, point.t + 1] * v[r, H] for r in 1:R) >=
        data.cut_rhs[k, point.t + 1]
    end

    @objective Min begin
        sum(data.therm_cost[g] * data.fuel_mult[point.t, point.s] * therm[g, h]
            for g in 1:G, h in 1:H) +
        sum(data.deficit_cost * deficit[h] for h in 1:H) +
        sum(data.spill_cost * spill[r, h] for r in 1:R, h in 1:H) +
        theta
    end
end
```

```@raw html
</div>
</div>
```

## Act 2 — Unlocking `Clp` warm-start

![Act 2: Unlocking Clp warm-start on Hydro-Thermal SDP](assets/bench-clp-vs-highs.svg)

- **Why `Clp` excels on these LPs**: Warm-starting `Clp_dual` on `340×126`
  subproblems has a very small C call overhead compared with `Highs_run`,
  cutting the full 3,360-LP SDP from `1.59 s` down to **`0.44 s` (1T)** and
  **`90 ms` (8T)**.
- **Why `Clp.jl` reloads cold**: `Clp.jl` 1.4 (in maintenance mode as the
  Julia/JuMP ecosystem focuses on `HiGHS.jl`) reports
  `MOI.supports_incremental_interface == false`, so numerical modifications
  reload the full problem via `Clp_loadProblem` (`1.44 – 1.54 GiB` of Julia
  allocations; see [adapter diagnostics](benchmark-diagnostics.md)).
- **One-keyword backend switch**: Switching `ReactiveModel` from `HiGHSBackend`
  to `ClpBackend` uses the exact same `ConstData` and `@model`—only the
  `backend` argument changes:

```julia
lp = LinearProblem(HydroThermalSDP, data, p0; backend=ClpBackend())   # 1.59 s -> 0.44 s (1T), 255 ms -> 90 ms (8T)
```

## Scaling to 5,632 dynamic cuts: 6-reservoir SDDP (`benchmarks/sddp_benchmark.jl`)

When moving from 3 to **6 reservoirs**, a full discrete Bellman grid becomes
infeasible, so SDDP adds Benders cuts iteratively along sampled trajectories:
`64` iterations × `8` paths = `512` cuts per stage (`5,632` cuts total across
11 non-terminal stages) plus `64` out-of-sample Monte-Carlo trajectories =
**29,696 LPs** (`283` variables × `90..602` rows).

In JuMP (`SDDP.jl` style), `@constraint` dynamically appends rows so the LP grows
from `90` to `602` rows. In `ReactiveModel`, a pre-allocated non-degenerate cut
pool (`theta >= -1.0`)—either fixed (`512`) or doubling (`64 → 128 → 256 → 512`
with zero Julia recompilation)—matches dynamic `@constraint` `Z_LB` and `Z_UB`
bounds to `< 1e-6` while keeping persistent warm-starts:

![6-Reservoir Hydro-Thermal SDDP](assets/bench-sddp.svg)

- **Incremental `HiGHS`**: Dynamic JuMP and `ReactiveModel` run neck-and-neck
  (`17.6–20.5 s` in 1T, `3.5–4.0 s` in 8T), with **360× fewer Julia heap
  allocations** for `ReactiveModel`'s fixed pool (`1.2 MiB` vs `436 MiB`).
- **Warm-started `ClpBackend`**: Direct incremental updates and `Clp_dual`
  warm-starts cut the entire 29,696-LP training + Monte-Carlo sweep down to
  **`6.72 s` (`1T`)** and **`1.95 s` (`8T`, `66 µs/LP`)**.

See the [SDDP with a cut pool](tutorials/sddp-cut-pool.md) tutorial for a
minimal runnable implementation.

## Interactive `"dev"` mode vs `"trim_safe"` mode

Use `dev` for interactive compilation. Use `trim_safe` to specialize the
update kernels or build native applications. In the warmed tests, scalar
bound and RHS changes and repeated updates of a fixed set of matrix entries
can run without Julia heap allocations. Growing buffers, user callbacks and
result snapshots can allocate. These measurements exclude native solver memory.
See [execution modes](guide/trimming.md#Switching-modes-in-practice).

## Run it yourself

Run the self-contained hydro-thermal SDP and SDDP benchmarks from the repository root:

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks -t 8 benchmarks/sdp_benchmark.jl
julia --startup-file=no --project=benchmarks -t 8 benchmarks/sddp_benchmark.jl
```

> [!NOTE]
> `ReactiveModel` defaults to `execution_mode = "dev"`. To benchmark the
> specialized `"trim_safe"` path, add
> `[ReactiveModel]\nexecution_mode = "trim_safe"` to `LocalPreferences.toml` in
> the target project directory.

### Reference pages & supplementary micro-benchmarks

- [Modeling approaches (JuMP, MOI, POI & RM)](why/ergonomics.md)
- [Measuring repeated solves](why/performance.md)
- [Serial and parallel protocol](parallel-results.md) & [JuMP comparison code](benchmarks-jump.md)
- [Synthetic input specification](benchmark-inputs.md) & [adapter diagnostics](benchmark-diagnostics.md)
- [Compilation scaling protocol](compilation-results.md) & [internal design](guide/design.md)
