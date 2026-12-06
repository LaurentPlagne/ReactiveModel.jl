# ReactiveModel.jl

ReactiveModel solves a family of linear or mixed-integer linear programs at
successive parameter points. You write the mathematical relations and their
dependence on study data and parameters once; the library retains a persistent
solver model and sends only actual numerical changes between solves.

For example, a dispatch model can keep the same generators and balance equation
at every time step while demand or capacities vary. The
[first tutorial](tutorials/first-model.md) builds and checks that example end to
end.

The definition fixes the variable and constraint families and their keys. Study
data stays read-only between rebuilds; an `isbits` parameter point selects the
current numerical state. Each problem owns its workspace and solver model:

```@raw html
<div class="rm-diagram" tabindex="0" role="group" aria-label="Definition, inputs and owned numerical state">
```

![ConstData shares the definition and read-only study payload. A changing isbits point feeds a private workspace and persistent backend. Study mutation requires rebuilding every sharing problem; changed families or keys require a new definition.](assets/mechanism-model-state.svg)

```@raw html
</div>
```

By default, ReactiveModel runs in `"dev"` execution mode for fast interactive
compilation, `Revise` responsiveness and readable stacktraces, while `"trim_safe"`
mode (`set_execution_mode!(:trim_safe)`) enables concrete specialization for
zero-allocation warm loops and `juliac --trim=safe` AOT binaries. Start model
development with `safe_mode=true` so every `update_when` condition is checked
against full formula evaluation.

## Start here

1. [Install the package](installation.md) and run the getting-started script.
2. [Build your first model](tutorials/first-model.md) and inspect primal and dual results.
3. Use [business functions and safe updates](tutorials/business-functions.md) in a control loop.
4. Explore [indexed families](tutorials/indexed-families.md),
   [a reservoir stage problem](tutorials/bellman-recursion.md), and
   [a small SDDP training loop](tutorials/sddp.md) (or
   [function-based construction](tutorials/first-model-functional.md) for programmatic schemas).
5. Read [data and dependencies](guide/concepts.md) and
   [results and the solve cycle](guide/solve-cycle.md) for ownership, `rebuild!`,
   result retention and concurrent solves.

If you are adapting an existing JuMP codebase, see
[translating a JuMP model to ReactiveModel](guide/from-jump.md).

## Scope and ecosystem

The main target is continuous linear programming with fixed variable and
constraint families; `HiGHSBackend` also supports `:integer` and `:binary`
domains. See the [DSL grammar](guide/dsl.md) and [backend guide](backends.md).

[JuMP](https://jump.dev/JuMP.jl/stable/),
[MathOptInterface](https://jump.dev/MathOptInterface.jl/stable/) and
[ParametricOptInterface](https://jump.dev/ParametricOptInterface.jl/stable/)
provide Julia's general-purpose mathematical optimization stack across linear,
mixed-integer, conic and nonlinear problems, including dynamic structural
modifications and solver callbacks. The [modeling approaches](why/ergonomics.md)
page compares their contracts respectfully to help choose the right tool for an
application.

## Reference and reproduction

- [API reference](api.md): constructors, macros, callbacks, result queries and execution modes.
- [Compilation and trimming](guide/trimming.md) & [design guide](guide/design.md):
  `"dev"` vs `"trim_safe"` modes, `juliac --trim=safe` workflow and internal architecture.
- [Benchmark method](benchmarks.md), [serial/parallel protocol](parallel-results.md),
  [JuMP comparison code](benchmarks-jump.md) and [compilation protocol](compilation-results.md):
  reproducible protocols on synthetic cascade LPs.
