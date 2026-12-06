using Documenter
using ReactiveModel

DocMeta.setdocmeta!(
    ReactiveModel,
    :DocTestSetup,
    :(using ReactiveModel);
    recursive=true,
)

makedocs(
    root=@__DIR__,
    sitename="ReactiveModel.jl",
    modules=[ReactiveModel],
    checkdocs=:exports,
    remotes=nothing,
    format=Documenter.HTML(
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://laurentplagne.github.io/ReactiveModel.jl/",
        assets=["assets/style.css"],
        edit_link=nothing,
        repolink="https://github.com/LaurentPlagne/ReactiveModel.jl",
    ),
    pages=[
        "Home" => "index.md",
        "Installation" => "installation.md",
        "Tutorials" => [
            "First model" => "tutorials/first-model.md",
            "Business functions & safe_mode" => "tutorials/business-functions.md",
            "Indexed families (network)" => "tutorials/indexed-families.md",
            "Reservoir stage & parallelism" => "tutorials/bellman-recursion.md",
            "Small SDDP loop" => "tutorials/sddp.md",
            "SDDP with a cut pool" => "tutorials/sddp-cut-pool.md",
            hide("tutorials/first-model-functional.md"),
        ],
        "Guides" => [
            "Core concepts (data & points)" => "guide/concepts.md",
            "From JuMP to ReactiveModel" => "guide/from-jump.md",
            "DSL cheat sheet" => "guide/dsl.md",
            "Solutions & error handling" => "guide/solve-cycle.md",
            "AOT compilation (juliac)" => "guide/trimming.md",
            hide("guide/design.md"),
        ],
        "Benchmarks & comparison" => "benchmarks.md",
        "Reference" => [
            "Solver backends" => "backends.md",
            "FAQ" => "faq.md",
            "API reference" => "api.md",
        ],
        # Deep-dive pages remain built and linked without cluttering the sidebar:
        hide("why/ergonomics.md"),
        hide("why/performance.md"),
        hide("parallel-results.md"),
        hide("benchmarks-jump.md"),
        hide("benchmark-inputs.md"),
        hide("compilation-results.md"),
        hide("benchmark-diagnostics.md"),
    ],
)
