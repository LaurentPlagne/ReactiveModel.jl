"""
Compare ReactiveModel's JClp, HiGHS and Clp backends on the existing dispatch,
network, reservoir and synthetic valley benchmarks. See benchmarks/README.md.
"""
module JClpComparison

import JClp
import ReactiveModel as RM
using Dates, Pkg, Printf, SHA, Statistics, TOML

include("reproduce.jl")
const B = ReproducibleBenchmarks
const SV = B.SV

module Dispatch
include("dispatch_comparison.jl")
end

module Tutorials
include("tutorial_comparison.jl")
end

function sweep!(problem, points, repetitions)
    checksum = 0.0
    for _ in 1:repetitions, point in points
        checksum += RM.objective_value(problem, point)
    end
    return checksum
end

function validate!(label, problem, points, reference, check_primal)
    worst_objective, worst_residual = 0.0, 0.0
    # The second traversal includes the last-to-first transition used in timing.
    for _ in 1:2, (i, point) in enumerate(points)
        solution = RM.solve(problem, point)
        value = RM.objective_value(solution)
        isapprox(value, reference[i]; atol=B.OBJECTIVE_ATOL, rtol=B.OBJECTIVE_RTOL) ||
            error("$label at point $i ($point): objective $value vs $(reference[i])")
        worst_objective = max(worst_objective, abs(value - reference[i]))
        if check_primal !== nothing
            worst_residual = max(worst_residual, check_primal(solution, point, value))
        end
    end
    checks = Dict("max_absolute_objective_error" => worst_objective)
    check_primal === nothing || (checks["max_scaled_primal_residual"] = worst_residual)
    return checks
end

function sample!(samples, problem, points, repetitions, expected)
    GC.gc()
    m = @timed sweep!(problem, points, repetitions)
    isapprox(m.value, expected; atol=B.OBJECTIVE_ATOL, rtol=B.OBJECTIVE_RTOL) ||
        error("unstable objective checksum for $(typeof(problem.backend))")
    push!(samples, Dict("seconds" => m.time, "julia_bytes" => m.bytes,
                        "gc_seconds" => m.gctime, "checksum" => m.value))
    return nothing
end

function compare(name, shared, points; passes, repetitions=1, valley=nothing)
    names = ("HiGHS", "Clp", "JClp")
    problems = map((RM.HiGHSBackend(output_flag=false), RM.ClpBackend(), RM.JClpBackend())) do backend
        RM.LinearProblem(shared, first(points); backend)
    end
    reference = [RM.objective_value(first(problems), point) for point in points]
    layout = valley === nothing ? nothing : SV.layout(valley)
    check_primal = if valley === nothing
        nothing
    else
        (solution, point, value) ->
            B.residuals(valley, layout, point, B.valley_primal_vector(solution, layout), value)
    end
    validation = map(names, problems) do backend, problem
        validate!("$name/$backend", problem, points, reference, check_primal)
    end
    expected = sum(reference) * repetitions
    foreach(problem -> sweep!(problem, points, repetitions), problems)
    samples = map(_ -> Dict{String,Any}[], names)
    for pass in 1:passes, offset in 0:(length(names) - 1)
        i = mod1(pass + offset, length(names))
        sample!(samples[i], problems[i], points, repetitions, expected)
    end

    columns = sum(block -> length(block.lower_bounds), first(problems).backend_variable_blocks)
    rows = sum(block -> length(block.constraints), first(problems).backend_constraint_blocks)
    solves = length(points) * repetitions
    backends = map(names, validation, samples) do backend, checks, timings
        time = 1e6 * median(t["seconds"] for t in timings) / solves
        bytes = median(t["julia_bytes"] for t in timings) / solves
        @printf("%-17s %6d %6d %6d %-5s %11.2f %10.1f\n", name, columns, rows,
                length(points), backend, time, bytes)
        return Dict("backend" => backend, "median_us_per_solve" => time,
                    "median_julia_bytes_per_solve" => bytes, "validation" => checks,
                    "samples" => timings)
    end
    return Dict("case" => name, "columns" => columns, "rows" => rows, "points" => length(points),
                "solves_per_sample" => solves, "backends" => collect(backends))
end

function campaign(output; passes=11, scenarios=32, stocks=9)
    passes > 0 && scenarios > 0 && stocks >= 2 || throw(ArgumentError("use positive passes and scenarios and at least two stocks"))
    Threads.nthreads() == 1 || throw(ArgumentError("run this serial benchmark with -t 1"))
    dependencies = Pkg.dependencies()
    solver_versions = Dict(info.name => string(info.version) for info in values(dependencies)
                           if info.name in ("JClp", "Clp_jll", "HiGHS_jll"))
    jclp_root = dirname(dirname(pathof(JClp)))
    metadata = Dict("utc" => string(now(UTC)), "julia" => string(VERSION),
        "cpu" => Sys.cpu_info()[1].model, "os" => string(Sys.KERNEL), "architecture" => string(Sys.ARCH),
        "julia_threads" => Threads.nthreads(), "solver_versions" => solver_versions,
        "jclp_revision" => strip(read(`git -C $jclp_root rev-parse HEAD`, String)),
        "reactivemodel_revision" => strip(B.git_output("rev-parse", "HEAD")),
        "reactivemodel_dirty" => !isempty(B.git_output("status", "--porcelain")),
        "manifest_sha256" => bytes2hex(sha256(read(joinpath(dirname(Base.active_project()), "Manifest.toml")))),
        "passes" => passes, "valley_scenarios" => scenarios, "valley_stocks_per_scenario" => stocks,
        "scope" => "serial warmed updates and solves through ReactiveModel.objective_value with each backend's defaults",
        "allocation_scope" => "Julia heap allocations; native allocations excluded")

    println("Case                 Cols   Rows Points Solver    µs/solve    Julia B")
    cases = [
        compare("Dispatch", Dispatch.DISPATCH_DATA, (Dispatch.P, Dispatch.P2); passes, repetitions=1000),
        compare("Network", Tutorials.NETWORK_DATA,
                (Tutorials.TransportParameters(1), Tutorials.TransportParameters(2)); passes, repetitions=1000),
        compare("Reservoir", Tutorials.RESERVOIR_DATA,
                (Tutorials.ReservoirParameters(1), Tutorials.ReservoirParameters(2)); passes, repetitions=1000),
    ]
    for spec in (SV.VALLEY_SMALL, SV.VALLEY_MEDIUM, SV.VALLEY_LARGE)
        data = SV.valley_data(spec; nregions=1)
        points = SV.valley_points(data; nscenarios=scenarios, order=:refinement, stocks_per_scenario=stocks)
        push!(cases, compare(spec.name, B.reactive_const_data(data), points; passes, valley=data))
    end
    open(output, "w") do io
        TOML.print(io, Dict("metadata" => metadata, "cases" => cases); sorted=true)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && throw(ArgumentError("usage: jclp_comparison.jl OUTPUT.toml [passes] [scenarios] [stocks]"))
    options = merge(Dict(:passes => 11, :scenarios => 32, :stocks => 9),
                    Dict(key => parse(Int, arg) for (key, arg) in zip((:passes, :scenarios, :stocks), ARGS[2:end])))
    campaign(first(ARGS); options...)
end

end # module JClpComparison
