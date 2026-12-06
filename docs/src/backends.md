# Solver backends

A backend owns the persistent solver state of a [`LinearProblem`](@ref).
[`HiGHSBackend`](@ref) is the default; [`ClpBackend`](@ref) is also included out
of the box via binary JLL artifacts. Optional package extensions are activated
automatically when their corresponding solver package is imported.

## Capability overview

| Backend | Load requirement | Domains | Incremental updates | Model export | `juliac --trim=safe` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `HiGHSBackend()` | Included (`HiGHS_jll`) | `:continuous`, `:integer`, `:binary` | Bounds, RHS, costs, matrix | Yes | Validated (`execution_mode = "trim_safe"`) |
| `ClpBackend()` | Included (`Clp_jll`) | `:continuous` | Bounds, RHS, costs, matrix | Yes | Supported (C API) |
| `TinyHiGHSBackend()` | `using TinyHiGHS` | `:continuous` | Bounds, RHS, costs, matrix | Yes | Standard Julia only (dynamic `Val` in dependency) |
| `ClpJLBackend()` | `using ClpJL` | `:continuous` | Bounds, RHS, costs (`rebuild!` for matrix) | No (`ArgumentError`) | Standard Julia |
| `CPLEXBackend()` | `using CPLEX` | `:continuous`, `:integer`, `:binary` | Initial/rebuild import only (`ArgumentError` on deltas) | No (`ArgumentError`) | Standard Julia |
| `XpressBackend()` | `using Xpress` | `:continuous`, `:integer`, `:binary` | Bounds, RHS, costs, matrix | Yes | Standard Julia |

`HiGHSBackend` calls `HiGHS_jll`'s C API directly without loading `HiGHS.jl` or
`MathOptInterface`. A persistent backend retains the numerical model between
solves; simplex basis reuse and refactorization are managed by the solver. MILP
solves do not expose LP row duals (`dual` returns `NaN`).

```@example backend_choice
using ReactiveModel

@model BackendExample(data, point) begin
    @variable x in [0.0, 10.0]
    @constraint floor x >= point.minimum
    @objective Min 2.0 * x
end
shared = ConstData(BackendExample(nothing))
point = (minimum=3.0,)
highs_problem = LinearProblem(shared, point; backend=HiGHSBackend(time_limit=10.0))
clp_problem = LinearProblem(shared, point; backend=ClpBackend())
highs_value = objective_value(highs_problem, point)
clp_value = objective_value(clp_problem, point)
@assert isapprox(highs_value, 6.0)
@assert isapprox(clp_value, highs_value)
(highs_value, clp_value)
```

`HiGHSBackend` forwards keyword arguments as native HiGHS options (for example
`time_limit=10.0`, `presolve="off"`, `output_flag=false`) and preserves them
across `similar(problem)`. `ClpBackend()` currently takes no option keywords.

## Optional extension notes

Install and license optional solver packages in your environment before
importing them; calling an unloaded extension constructor raises an informative
error naming the package to import.

- **`ClpJLBackend`**: incremental matrix coefficient changes are unsupported and
  raise `ArgumentError` (invalidating prior results and requiring reconstruction);
  call [`rebuild!`](@ref) when matrix coefficients change, or use `HiGHSBackend` /
  `ClpBackend`.
- **`CPLEXBackend`**: currently supports full model assembly and `rebuild!`
  (accepting `silent` and `time_limit` options); incremental bound, RHS, matrix
  and cost setters raise `ArgumentError` explicitly rather than leaving stale
  solver data.
- **`XpressBackend` & `CPLEXBackend`**: solver limits, interruptions and
  unbounded statuses are distinguished from `:infeasible` in [`SolveError`](@ref),
  and `similar(problem)` preserves configured constructor options.

## Shared assembly and solver policies

All adapters consume the same initial mathematical assembly: column costs and
bounds, normalized row bounds, and a Julia sparse CSC matrix. Native C adapters
convert indices to zero-based `Cint`; pure-Julia adapters retain one-based
indices.

Small-coefficient import policies are explicit because dropping near-zero entries
alters matrix sparsity before duplicate aggregation:

| Backend | Coefficients at initial/rebuild import | Objective sense |
| :--- | :--- | :--- |
| `ClpBackend` | All entries retained, including explicit zeros | Passed to solver |
| `HiGHSBackend` | Entries with `abs(a) < 1e-9` protected during import, then restored | Passed to solver |
| `TinyHiGHSBackend` | Entries with `abs(a) <= SimplexOptions().small_matrix_value` removed | Passed to solver |
| `ClpJLBackend` | Entries with `abs(a) <= 1e-12` removed | Max costs negated in adapter |
| `CPLEXBackend`, `XpressBackend` | Entries with `abs(a) <= 1e-12` removed | Passed to solver |

## Implementing a custom backend

The backend protocol is experimental. Subtype [`AbstractBackend`](@ref) and
implement initialization, solve, status/result queries, and the incremental
setters your solver supports (raising `ArgumentError` explicitly for unsupported
operations). Reference implementations live in `src/Backends/HiGHSBackend.jl`
and `src/Backends/ClpBackend.jl`.

Result queries dispatch through `ReactiveModel.backend_status`,
`ReactiveModel.backend_objective_value`, `ReactiveModel.backend_primal_value`
and `ReactiveModel.backend_dual_value` on normalized rows and `Float64` buffers.
See the [design guide](guide/design.md) for buffer ownership details.
