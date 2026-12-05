module ExecutionModesTests

using Test
using ReactiveModel

include("trim/workload.jl")
using .ReactiveModelTrimWorkload

# Track exact line numbers to verify @model preserves user LineNumberNodes in stacktraces.
const BROKEN_SETUP_LINE = @__LINE__() + 2
@model StacktraceProbe(data, p) begin
    bad_alias = data.vec[p.idx]
    @variable x[i in 1:data.n] in [0.0, 10.0]
    @constraint bad_row[i in 1:data.n] x[i] >= data.rhs_vec[i] + p.shift
    @objective Min sum(x[i] for i in 1:data.n) + 0.0 * bad_alias
end
const BROKEN_CTR_LINE = BROKEN_SETUP_LINE + 2

@model EquivalenceLP(data, p) begin
    scale = data.scales[p.step]
    @variable x[i in 1:data.n] in [0.0, data.cap[i] + p.extra] update_when :extra
    @variable tag[s in data.tags] in [0.0, 5.0]
    @variable empty_var[i in data.empty] in [0.0, 1.0]
    @constraint demand[i in 1:data.n] scale * (x[i] + 1.0) >= p.rhs + data.base[i]
    @constraint cap_tag[s in data.tags] tag[s] <= p.tag_cap update_rhs_when :tag_cap
    @constraint empty_ctr[i in data.empty] x[i] <= 0.0
    @objective Min sum(p.cost * x[i] for i in 1:data.n) - sum(tag[s] for s in data.tags) + p.offset
end

module ReviseSim
using ReactiveModel
end

@testset "Default mode and mode validation" begin
    @test execution_mode() === :dev
    @test ReactiveModel._normalize_mode(:dev) === Val(:dev)
    @test ReactiveModel._normalize_mode(:trim_safe) === Val(:trim_safe)
    @test_throws ArgumentError ReactiveModel._normalize_mode(:invalid_mode)
    @test_throws ArgumentError set_execution_mode!(:invalid_mode)

    d = (n=2, vec=[1.0, 2.0], rhs_vec=[1.0, 2.0])
    dev_def = StacktraceProbe(d; mode=:dev)
    ts_def = StacktraceProbe(d; mode=:trim_safe)
    @test dev_def.variables isa ReactiveModel._DevVariableCollection
    @test !(ts_def.variables isa ReactiveModel._DevVariableCollection)

    # Cannot build a :trim_safe LinearProblem from a :dev ProblemDefinition
    @test_throws ArgumentError LinearProblem(
        ConstData(dev_def, d), (idx=1, shift=0.0); mode=:trim_safe
    )
    # Can build a :dev LinearProblem from a :trim_safe ProblemDefinition
    lp_from_ts = LinearProblem(
        ConstData(ts_def, d), (idx=1, shift=0.0); backend=ClpBackend(), mode=:dev
    )
    @test lp_from_ts.numerical_updates.function_pointer == C_NULL
    @test objective_value(lp_from_ts, (idx=1, shift=0.5)) ≈ 4.0
end

@testset "Exact numerical and safe_mode equivalence between :dev and :trim_safe" begin
    data = (
        n=3,
        scales=[1.0, 2.0],
        cap=[10.0, 12.0, 15.0],
        tags=[:north, :south],
        base=[0.5, 1.5, 2.5],
        empty=Int[],
    )
    points = [
        (step=1, extra=0.0, rhs=2.0, tag_cap=3.0, cost=2.0, offset=5.0),
        (step=1, extra=0.0, rhs=3.0, tag_cap=3.0, cost=2.0, offset=5.0),
        (step=2, extra=1.0, rhs=4.0, tag_cap=1.5, cost=3.5, offset=-1.0),
        (step=1, extra=0.0, rhs=2.0, tag_cap=3.0, cost=2.0, offset=5.0),
    ]

    for backend_ctor in (HiGHSBackend, ClpBackend), safe in (false, true)
        lp_dev = LinearProblem(
            ConstData(EquivalenceLP(data; mode=:dev), data),
            points[1];
            backend=backend_ctor(),
            safe_mode=safe,
        )
        lp_ts = LinearProblem(
            ConstData(EquivalenceLP(data; mode=:trim_safe), data),
            points[1];
            backend=backend_ctor(),
            safe_mode=safe,
        )
        @test lp_dev.numerical_updates.function_pointer == C_NULL
        @test lp_ts.numerical_updates.function_pointer != C_NULL

        for pt in points
            s_dev = solve(lp_dev, pt)
            s_ts = solve(lp_ts, pt)
            @test objective_value(s_dev) ≈ objective_value(s_ts)
            for i in 1:data.n
                @test primal(s_dev, :x, i) ≈ primal(s_ts, :x, i)
                @test dual(s_dev, :demand, i) ≈ dual(s_ts, :demand, i)
                @test activity(s_dev, :demand, i) ≈ activity(s_ts, :demand, i)
            end
            for tag in data.tags
                @test s_dev.variables.tag[tag] ≈ s_ts.variables.tag[tag]
                @test s_dev.constraints.cap_tag[tag] ≈ s_ts.constraints.cap_tag[tag]
            end
            @test isempty(s_dev.variables.empty_var.values)
            @test isempty(s_dev.constraints.empty_ctr.activities)
        end

        if safe
            @test update_report(lp_dev) == update_report(lp_ts)
        end

        # Independent clones and cross-backend clones preserve mode and values
        clone_dev = similar(lp_dev)
        clone_ts = similar(lp_ts)
        @test clone_dev.numerical_updates.function_pointer == C_NULL
        @test clone_ts.numerical_updates.function_pointer != C_NULL
        @test objective_value(clone_dev, points[3]) ≈ objective_value(clone_ts, points[3])
    end
end

@testset "Preserved user LineNumberNodes in @model stacktraces (:dev and :trim_safe)" begin
    # rhs_vec has only 2 elements while n=3 -> BoundsError on @constraint bad_row!
    d_bad_ctr = (n=3, vec=[1.0, 2.0], rhs_vec=[1.0, 2.0])
    for mode in (:dev, :trim_safe)
        lp = LinearProblem(
            ConstData(StacktraceProbe(d_bad_ctr; mode), d_bad_ctr),
            (idx=1, shift=0.0);
            backend=ClpBackend(),
        )
        frames = try
            solve(lp, (idx=1, shift=0.0))
            StackTraces.StackFrame[]
        catch err
            @test err isa BoundsError
            stacktrace(catch_backtrace())
        end
        @test any(f -> String(f.file) == @__FILE__() && f.line == BROKEN_CTR_LINE, frames)
        @test !any(f -> occursin("codegen.jl", String(f.file)) && f.func === :rhs_value, frames)
    end

    # vec has 2 elements while idx=5 -> BoundsError on setup alias bad_alias!
    d_bad_setup = (n=2, vec=[1.0, 2.0], rhs_vec=[1.0, 2.0])
    lp_setup = LinearProblem(
        ConstData(StacktraceProbe(d_bad_setup; mode=:dev), d_bad_setup),
        (idx=5, shift=0.0);
        backend=ClpBackend(),
    )
    setup_frames = try
        solve(lp_setup, (idx=5, shift=0.0))
        StackTraces.StackFrame[]
    catch err
        @test err isa BoundsError
        stacktrace(catch_backtrace())
    end
    @test any(f -> String(f.file) == @__FILE__() && f.line == BROKEN_SETUP_LINE, setup_frames)
end

@testset "Deterministic @model identity and Revise-style method updates" begin
    Core.eval(
        ReviseSim,
        quote
            @model Editable(data, p) begin
                @variable x in [0.0, 10.0]
                @constraint c x >= p.rhs
                @objective Min x
            end
        end,
    )
    id1 = typeof(ReviseSim.Editable(nothing; mode=:trim_safe).objective.objective).parameters[1]
    lp = LinearProblem(ConstData(ReviseSim.Editable(nothing), nothing), (rhs=3.0,); backend=ClpBackend())
    @test objective_value(lp, (rhs=3.0,)) ≈ 3.0

    # Re-evaluating @model with a constant 0.0 RHS (previously emitted a 1-arg rhs_value)
    # must keep the exact same identity type and overwrite the 4-arg rhs_value cleanly!
    Core.eval(
        ReviseSim,
        quote
            @model Editable(data, p) begin
                @variable x in [-2.0, 10.0]
                @constraint c x >= 0.0
                @objective Min x
            end
        end,
    )
    id2 = typeof(ReviseSim.Editable(nothing; mode=:trim_safe).objective.objective).parameters[1]
    @test id1 === id2
    rebuild!(lp)
    @test objective_value(lp, (rhs=3.0,)) ≈ 0.0
end

@testset "Preferences.jl compile-time trim_safe mode in fresh Julia process" begin
    pref_dir = mktempdir(; prefix="rm-pref-trim-safe-")
    root_dir = dirname(dirname(pathof(ReactiveModel)))
    write(
        joinpath(pref_dir, "Project.toml"),
        "[extras]\nReactiveModel = \"b7b90d55-2cc5-4ce4-bf63-0f451c8b03b6\"\n",
    )
    write(
        joinpath(pref_dir, "LocalPreferences.toml"),
        "[ReactiveModel]\nexecution_mode = \"trim_safe\"\n",
    )
    probe_code = """
    using ReactiveModel, Test
    @test execution_mode() === :trim_safe
    @test !ReactiveModel._ALLOW_DEV_RUNTIME
    @model PrefModel(d, p) begin
        @variable x[i in 1:d.n] in [0.0, 10.0]
        @constraint c[i in 1:d.n] x[i] >= p.rhs
        @objective Min sum(x[i] for i in 1:d.n)
    end
    def = PrefModel((n=2,))
    @test !(def.variables isa ReactiveModel._DevVariableCollection)
    lp = LinearProblem(ConstData(def, (n=2,)), (rhs=2.5,); backend=ClpBackend())
    @test lp.numerical_updates.function_pointer != C_NULL
    @test objective_value(lp, (rhs=2.5,)) == 5.0
    function warm_sweep!(problem)
        for r in (3.5, 4.5, 2.5)
            objective_value(problem, (rhs=r,))
        end
        return nothing
    end
    warm_sweep!(lp)
    check_alloc(problem) = @allocated warm_sweep!(problem)
    check_alloc(lp)
    @test check_alloc(lp) == 0
    """
    env = copy(ENV)
    sep = Sys.iswindows() ? ";" : ":"
    env["JULIA_LOAD_PATH"] = string(pref_dir, sep, root_dir, sep, "@stdlib")
    delete!(env, "JULIA_PROJECT")
    cmd = setenv(`$(Base.julia_cmd()) --startup-file=no -e $probe_code`, env)
    @test success(cmd)
end

end # module
