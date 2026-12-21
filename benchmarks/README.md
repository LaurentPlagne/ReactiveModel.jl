# Synthetic benchmarks and diagnostics

The presets are constructed examples with seeds 11, 22 and 33. Their graph
construction, dimensions and coefficient formulas are specified in
[PROVENANCE.md](PROVENANCE.md). All study arrays are generated in code.

## Repeated solves

The [serial/parallel protocol](../docs/src/parallel-results.md) gives the commands,
numerical checks, timing boundaries and output format. It compares RM's direct
Clp_jll/HiGHS_jll adapters with explicit JuMP/Clp and JuMP/HiGHS implementations,
using persistent models and ThreadTeams dispatch. Review the
[comparison code](../docs/src/benchmarks-jump.md) when choosing a baseline.

Start with the consistency checks from the repository root:

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=benchmarks benchmarks/test_reproduce.jl
julia --startup-file=no --project=benchmarks benchmarks/test_frontends.jl small medium large
julia --startup-file=no --project=benchmarks -t 2 benchmarks/test_parallel_comparison.jl
```

`reproduce.jl OUTPUT 5` provides a small serial comparison against JuMP, MOI and
POI on six points per preset. `diagnose_parallel_clp.jl` and
`diagnose_clp_cache.jl` inspect scheduler placement and adapter phases;
`show_jump_case.jl` displays a concrete formulation and update path.

### JClp, HiGHS and Clp

`jclp_comparison.jl` runs the existing dispatch, network, reservoir and three
synthetic valley cases through all three ReactiveModel backends. Run it from
the repository root with a local JClp checkout in a separate environment.

```sh
jclp_env=$(mktemp -d)
cp benchmarks/Project.toml benchmarks/Manifest.toml "$jclp_env/"
julia --startup-file=no --project="$jclp_env" -e '
    using Pkg
    Pkg.develop([PackageSpec(path=pwd()), PackageSpec(path=abspath(ARGS[1]))])
    Pkg.instantiate()
' /path/to/JClp.jl
julia --startup-file=no --project="$jclp_env" -t 1 \
    benchmarks/jclp_comparison.jl jclp-results.toml 11 32 9
```

The arguments after the output path are sample count, valley scenarios and
stock points per scenario. The small examples alternate their two points
1,000 times per sample. The valleys use the existing refinement order with one
cut region. Each backend keeps a persistent model and uses its own default
solver settings. Timing covers warmed parameter updates and optimization via
`ReactiveModel.objective_value`. The output includes Julia heap allocations,
raw samples, solver versions and numerical checks. Objectives are checked
point by point against HiGHS, and valley primal solutions are checked against
the flat benchmark equations before timing.

The 2026-11-24 run used Julia 1.13.2 on an Apple M1 Max and JClp 0.1.0 at
`a24d4a8`. Times are medians in microseconds per update and solve over 11
samples. The three valleys each used 288 points.

| Case | HiGHS | Clp | JClp | JClp Julia bytes/solve |
| :--- | ---: | ---: | ---: | ---: |
| Dispatch | 34.73 | 3.83 | 1.74 | 672 |
| Network | 39.06 | 4.78 | 2.40 | 704 |
| Reservoir | 260.50 | 6.77 | 3.94 | 768 |
| ValleySmall | 245.71 | 33.67 | 24.38 | 1,568 |
| ValleyMedium | 266.52 | 59.72 | 45.65 | 3,072 |
| ValleyLarge | 446.98 | 222.80 | 190.39 | 6,192 |

The maximum objective difference was `1.3e-11` and the largest scaled valley
primal residual was `1.1e-12` after rounding up. The measured Julia heap
allocation for HiGHS and Clp was zero bytes per solve in all six cases. See the
[raw samples and validation](results/jclp_2026-11-24.toml).

For each timing run, keep raw output with the checkout, dependency manifest,
backend options and machine configuration. Run experiments sequentially on an
otherwise available machine. Compare validated numerical outputs before timing,
and distinguish point-loop allocations from complete team dispatch and native
solver memory. Synthetic fixed-cut LPs do not describe complete SDDP training
or establish a general solver/frontend ranking.

## First use and compilation

The [compilation protocol](../docs/src/compilation-results.md) covers
`compilation_scaling.jl` and `reduction_compilation.jl`. These generate algebraic
models and numerical helper inputs, separate cold calls from warmed probes,
and retain their numerical assertions. Run each first-use configuration in a
fresh process.

Benchmark dependencies belong to this environment, whose relative source is
ReactiveModel (`..`). Optional ClpJL and TinyHiGHS are not required. Keep the
manifest used for a run; resolving another environment can change the experiment.
A populated depot does not establish empty-depot installation.
