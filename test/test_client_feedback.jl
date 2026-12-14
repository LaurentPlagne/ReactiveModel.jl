module ClientFeedbackTests

using Test
using ReactiveModel
using ReactiveModel: backend_write_to_file, variable_bounds_values, variable_column,
    constraint_row, variable_block_names, constraint_block_names
import ReactiveModel as RM

"""Docstring attached to a declarative ReactiveModel."""
@model DocumentedModel(data, point) begin
    @variable x in [0.0, data.limit]
    @constraint floor x >= point.rhs
    @objective Min 2.0 * x
end

@model OptionalMipModel(data, point) begin
    @variable y[i in 1:data.n_int] in [0.0, 5.0] domain=:integer
    @variable b[i in 1:data.n_bin] in [0.0, 1.0] domain=:binary
    @variable x[i in 1:2] in [0.0, 10.0]
    @constraint total x[1] + x[2] >= point.rhs
    @objective Min x[1] + 2.0 * x[2] + sum(y[i] for i in 1:data.n_int) + sum(b[i] for i in 1:data.n_bin)
end

@model InvalidateProbeModel(data, point) begin
    @variable x[i in 1:data.n] in [0.0, point.limit]
    @variable empty_v[i in 1:0] in [0.0, 1.0]
    @constraint floor[i in 1:data.n] x[i] >= data.rhs_ref[] update_when false
    @constraint cap sum(x[i] for i in 1:data.n) <= 100.0
    @objective Min sum(data.cost[i] * x[i] for i in 1:data.n)
end

# Programmatically emit a 36-variable, 38-constraint single @model for scale checks.
let
    stmts = Any[]
    for i in 1:36
        vname = Symbol(:x, i)
        push!(stmts, :(@variable $vname in [0.0, point.limit]))
    end
    for j in 1:38
        cname = Symbol(:c, j)
        v1 = Symbol(:x, mod1(j, 36))
        v2 = Symbol(:x, mod1(j + 1, 36))
        push!(stmts, :(@constraint $cname $v1 + 0.5 * $v2 >= point.rhs + $(0.05 * j)))
    end
    obj_terms = [:(($(1.0 + 0.02 * i)) * $(Symbol(:x, i))) for i in 1:36]
    push!(stmts, :(@objective Min +($(obj_terms...))))
    @eval @model LargeSingleModel(data, point) $(Expr(:block, stmts...))
end

# Emit 12 composable submodels totaling 96 constraint families (8 per submodel).
const SUBMODEL_CTORS = Function[]
for m in 1:12
    mname = Symbol(:MergedSubModel_, m)
    vname = Symbol(:v_, m)
    stmts = Any[:(@variable $vname[k in 1:data.k] in [0.0, point.limit])]
    for j in 1:8
        cname = Symbol(:c_, m, :_, j)
        push!(stmts, :(@constraint $cname[k in 1:data.k] $vname[k] >= point.rhs + $(0.01 * (m + j))))
    end
    push!(stmts, :(@objective Min sum($(Float64(m)) * $vname[k] for k in 1:data.k)))
    @eval @model $mname(data, point) $(Expr(:block, stmts...))
    push!(SUBMODEL_CTORS, getfield(@__MODULE__, mname))
end

function build_merged_system(data; mode)
    parts = [ctor(data; mode) for ctor in SUBMODEL_CTORS]
    vars = merge((p.variables for p in parts)...)
    ctrs = merge((p.constraints for p in parts)...)
    obj = compose_objectives((p.objective for p in parts)...)
    return ProblemDefinition(; variables=vars, constraints=ctrs, objective=obj, mode)
end

@testset "Docstrings on @model" begin
    doc_text = string(@doc(DocumentedModel))
    @test occursin("Docstring attached to a declarative ReactiveModel.", doc_text)
    lp = LinearProblem(ConstData(DocumentedModel((limit=10.0,)), (limit=10.0,)), (rhs=3.0,))
    @test objective_value(lp, (rhs=3.0,)) == 6.0
end

@testset "36+ variable/constraint @model and 12-submodel 96-constraint merge (:dev and :trim_safe)" begin
    for mode in (Val(:dev), Val(:trim_safe))
        # 1. Single @model with 36 variable families and 38 constraint families
        p1 = (limit=10.0, rhs=1.0)
        p2 = (limit=12.0, rhs=1.5)
        def_single = LargeSingleModel(nothing; mode)
        lp_h = LinearProblem(ConstData(def_single), p1; backend=HiGHSBackend(), mode)
        lp_c = LinearProblem(ConstData(def_single), p1; backend=ClpBackend(), mode)
        @test length(variable_block_names(lp_h)) == 36
        @test length(constraint_block_names(lp_h)) == 38
        @test objective_value(lp_h, p1) ≈ objective_value(lp_c, p1) atol=1e-8
        @test objective_value(lp_h, p2) ≈ objective_value(lp_c, p2) atol=1e-8

        # 2. 12-submodel merge + compose_objectives (96 constraint families, 12 variable families)
        data = (k=2,)
        def_merged = build_merged_system(data; mode)
        lp_mh = LinearProblem(ConstData(def_merged, data), p1; backend=HiGHSBackend(), mode)
        lp_mc = LinearProblem(ConstData(def_merged, data), p1; backend=ClpBackend(), mode)
        @test length(variable_block_names(lp_mh)) == 12
        @test length(constraint_block_names(lp_mh)) == 96
        @test variable_block_names(lp_mh) == [Symbol(:v_, m) for m in 1:12]
        @test objective_value(lp_mh, p1) ≈ objective_value(lp_mc, p1) atol=1e-8
        sol_m = solve(lp_mc, p2)
        expected_obj = sum(data.k * Float64(m) * (p2.rhs + 0.01 * (m + 8)) for m in 1:12)
        @test objective_value(sol_m) ≈ expected_obj atol=1e-8
        @test primal_values(sol_m, :v_12) ≈ [p2.rhs + 0.20, p2.rhs + 0.20] atol=1e-8

        # Filtered constraint collection above 32 blocks keeps tuple/named access in :trim_safe
        filtered = filter(n -> endswith(String(n), "_8"), def_merged.constraints)
        @test length(filtered.blocks) == 12
        @test haskey(filtered, :c_12_8)

        # Duplicate family name detection on merge
        @test_throws ArgumentError merge(SUBMODEL_CTORS[1](data; mode).variables,
                                         SUBMODEL_CTORS[1](data; mode).variables)
    end
end

@testset "Empty integer/binary families on ClpBackend and write-to-file guards" begin
    for mode in (Val(:dev), Val(:trim_safe))
        d_empty = (n_int=0, n_bin=0)
        def_e = OptionalMipModel(d_empty; mode)
        lp_clp = LinearProblem(ConstData(def_e, d_empty), (rhs=3.0,); backend=ClpBackend(), mode)
        @test objective_value(lp_clp, (rhs=3.0,)) ≈ 3.0

        d_int = (n_int=1, n_bin=0)
        def_i = OptionalMipModel(d_int; mode)
        lp_bad = LinearProblem(ConstData(def_i, d_int), (rhs=3.0,); backend=ClpBackend(), mode)
        @test_throws ArgumentError solve(lp_bad, (rhs=3.0,))

        d_bin = (n_int=0, n_bin=1)
        def_b = OptionalMipModel(d_bin; mode)
        lp_bad_b = LinearProblem(ConstData(def_b, d_bin), (rhs=3.0,); backend=ClpBackend(), mode)
        @test_throws ArgumentError solve(lp_bad_b, (rhs=3.0,))

        # HiGHSBackend accepts the populated integer/binary version
        lp_hi = LinearProblem(ConstData(def_i, d_int), (rhs=3.0,); backend=HiGHSBackend(), mode)
        @test objective_value(lp_hi, (rhs=3.0,)) ≈ 3.0

        # Uninitialized backend_write_to_file guards vs LinearProblem automatic assembly
        mktempdir() do dir
            for (Factory, ext) in ((ClpBackend, "mps"), (HiGHSBackend, "lp"))
                raw_b = Factory()
                @test_throws ArgumentError backend_write_to_file(raw_b, joinpath(dir, "raw.$ext"))
                lp_unbuilt = LinearProblem(ConstData(def_e, d_empty), (rhs=4.0,); backend=Factory(), mode)
                @test_throws ArgumentError backend_write_to_file(lp_unbuilt.backend, joinpath(dir, "unbuilt.$ext"))

                path = joinpath(dir, "auto.$ext")
                backend_write_to_file(lp_unbuilt, path)
                @test isfile(path) && filesize(path) > 0
                @test lp_unbuilt.built
                @test objective_value(lp_unbuilt, (rhs=4.0,)) ≈ 4.0
            end
        end
    end
end

@testset "invalidate!, primal_values, variable_bounds_values, indexing, and close" begin
    for mode in (Val(:dev), Val(:trim_safe)), Factory in (HiGHSBackend, ClpBackend)
        data = (n=3, cost=[1.0, 2.0, 3.0], rhs_ref=Ref(2.0))
        def = InvalidateProbeModel(data; mode)
        p1 = (limit=10.0,)
        p2 = (limit=8.0,)

        # 1. Pre-solve indexing and name metadata work before first solve
        backend = Factory === HiGHSBackend ?
                  HiGHSBackend(solver="ipm", presolve="off") :
                  ClpBackend(algorithm=:primal_simplex)
        lp = LinearProblem(ConstData(def, data), p1; backend, mode)
        @test variable_block_names(lp) == [:x, :empty_v]
        @test constraint_block_names(lp) == [:floor, :cap]
        @test variable_column(lp, :x, 1) == 1
        @test variable_column(lp, :x, 3) == 3
        @test constraint_row(lp, :floor, 1) == 1
        @test constraint_row(lp, :floor, 3) == 3
        @test constraint_row(lp, :cap) == 4
        @test constraint_row(lp, :cap, nothing) == 4
        @test_throws KeyError variable_column(lp, :missing, 1)
        @test_throws KeyError constraint_row(lp, :cap, 99)
        @test_throws ArgumentError primal_values(lp, :x)
        @test_throws ArgumentError variable_bounds_values(lp, :x)

        # 2. Solved views, zero allocations, and invalidation
        sol = solve(lp, p1)
        @test objective_value(sol) ≈ 12.0 atol=1e-6
        pv_lp = primal_values(lp, :x)
        pv_sol = primal_values(sol, :x)
        @test pv_lp ≈ [2.0, 2.0, 2.0] atol=1e-6
        @test pv_sol ≈ [2.0, 2.0, 2.0] atol=1e-6
        @test isempty(primal_values(lp, :empty_v))
        lo, hi = variable_bounds_values(lp, :x)
        @test lo == [0.0, 0.0, 0.0]
        @test hi == [10.0, 10.0, 10.0]
        lo_e, hi_e = variable_bounds_values(lp, :empty_v)
        @test isempty(lo_e) && isempty(hi_e)

        if mode isa Val{:trim_safe}
            primal_values(lp, :x)
            primal_values(sol, :x)
            variable_bounds_values(lp, :x)
            @test (@allocated primal_values(lp, :x)) == 0
            @test (@allocated primal_values(sol, :x)) == 0
            @test (@allocated variable_bounds_values(lp, :x)) == 0
        end

        # Without invalidate!, update_when false prevents noticing rhs_ref[] mutation
        data.rhs_ref[] = 4.0
        @test objective_value(lp, p1) ≈ 12.0 atol=1e-6
        @test objective_value(lp, p2) ≈ 12.0 atol=1e-6

        # With invalidate!, same point or another point forces full reevaluation
        @test invalidate!(lp) === lp
        @test isempty(update_report(lp))
        @test_throws ErrorException primal_values(sol, :x)
        @test_throws ArgumentError primal_values(lp, :x)
        @test objective_value(lp, p2) ≈ 24.0 atol=1e-6
        lo2, hi2 = variable_bounds_values(lp, :x)
        @test hi2 == [8.0, 8.0, 8.0]
        @test primal_values(lp, :x) ≈ [4.0, 4.0, 4.0] atol=1e-6
        @test primal_values(sol, :x) ≈ [4.0, 4.0, 4.0] atol=1e-6

        # 3. close(lp) and close(backend) are idempotent and allow transparent re-solve
        close(lp)
        close(lp) # idempotent
        @test !lp.built
        @test lp.backend.inner == C_NULL
        @test isempty(lp.backend.a_start)
        @test_throws ArgumentError primal_values(lp, :x)
        @test_throws ArgumentError variable_bounds_values(lp, :x)
        @test_throws ErrorException primal_values(sol, :x)

        data.rhs_ref[] = 3.0
        sol_rebuilt = solve(lp, p1)
        @test lp.built
        @test lp.backend.inner != C_NULL
        @test objective_value(sol_rebuilt) ≈ 18.0 atol=1e-6
        @test primal_values(lp, :x) ≈ [3.0, 3.0, 3.0] atol=1e-6

        b_standalone = Factory()
        close(b_standalone)
        close(b_standalone)
        @test b_standalone.inner == C_NULL
    end

    # invalidate! with safe_mode=true keeps safe-mode report accurate
    data_s = (n=2, cost=[1.0, 2.0], rhs_ref=Ref(2.0))
    lp_s = LinearProblem(
        ConstData(InvalidateProbeModel(data_s; mode=Val(:trim_safe)), data_s),
        (limit=10.0,);
        safe_mode=true,
    )
    @test objective_value(lp_s, (limit=10.0,)) == 6.0
    data_s.rhs_ref[] = 5.0
    invalidate!(lp_s)
    @test objective_value(lp_s, (limit=10.0,)) == 15.0
    rep = update_report(lp_s)
    floor_rhs = only(filter(c -> c.family === :floor && c.component === :rhs, rep))
    @test floor_rhs.missed == 1 && floor_rhs.changes == 1
end

end # module ClientFeedbackTests
