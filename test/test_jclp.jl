module JClpBackendTests

using Test, ReactiveModel
import JClp

@model ReactiveLP(data, p) begin
    @variable x[i in 1:4] in [p.lower, p.upper]
    @constraint cap[i in 1:4] 2x[i] <= p.rhs
    @objective Max sum(p.cost * x[i] for i in 1:4) + p.offset
end

@model ChangingMatrix(data, p) begin
    @variable x in [0.0, 10.0]
    @constraint cap p.coefficient * x <= 6.0
    @objective Max x
end

@model BoxLP(data, p) begin
    @variable x in [p.lower, p.upper]
    @objective Min p.cost * x
end

@model IntegerLP(data, p) begin
    @variable x in [0.0, 1.0] domain=:binary
    @objective Max x
end

@testset "JClp persistent LP, results and lifecycle" begin
    @test Base.get_extension(ReactiveModel, :ReactiveModelJClpExt) !== nothing
    original = (lower=0.0, upper=10.0, rhs=6.0, cost=3.0, offset=5.0)
    changed = (lower=1.0, upper=8.0, rhs=8.0, cost=4.0, offset=2.0)
    reversed = merge(changed, (cost=-3.0,))
    failed = merge(changed, (rhs=-1.0,))
    lp = LinearProblem(ConstData(ReactiveLP(nothing)), original; backend=JClpBackend())
    model = lp.backend.model
    for (p, x, price) in ((original, 3.0, 1.5), (changed, 4.0, 2.0), (reversed, 1.0, 0.0))
        sol = @inferred solve(lp, p)
        @test is_optimal(sol)
        @test objective_value(sol) ≈ 4p.cost * x + p.offset
        @test all(i -> primal(sol, :x, i) ≈ x, 1:4)
        @test all(i -> dual(sol, :cap, i) ≈ price, 1:4)
        @test all(i -> activity(sol, :cap, i) ≈ 2x, 1:4)
        @test lp.backend.model === model
    end
    @test_throws SolveError objective_value(lp, failed)
    @test ReactiveModel.backend_status(lp.backend) === :infeasible
    @test isnan(ReactiveModel.backend_objective_value(lp.backend))
    @test objective_value(lp, changed) ≈ 66.0
    clone = similar(lp, original)
    @test clone.backend.model !== model
    @test objective_value(clone, original) ≈ 41.0
    rebuild!(lp; parameters=original)
    @test objective_value(lp, original) ≈ 41.0
    @test objective_value(clone, changed) ≈ 66.0

    backend_change_col_bounds!(lp.backend, 1, 1.0, 10.0)
    backend_change_cols_bounds!(lp.backend, [2, 3, 4], fill(1.0, 3), fill(10.0, 3))
    backend_set_objective_sense!(lp.backend, :min)
    backend_reset_basis!(lp.backend)
    @test ReactiveModel.backend_status(lp.backend) === :not_solved
    @test !lp.backend.warm_start
    @test ReactiveModel._optimize_backend!(lp) == (true, 12.0)

    # Zero-allocation basis reset on a warmed-up model & cache
    _alloc_reset_basis(b) = @allocated backend_reset_basis!(b)
    _alloc_reset_basis(lp.backend)
    @test ReactiveModel._optimize_backend!(lp) == (true, 12.0)
    @test _alloc_reset_basis(lp.backend) == 0
    @test ReactiveModel._optimize_backend!(lp) == (true, 12.0)
end

@testset "JClp in-place matrix coefficient updates" begin
    p = (coefficient=2.0,)
    next = (coefficient=3.0,)
    zero_coeff = (coefficient=0.0,)
    matrix = LinearProblem(ConstData(ChangingMatrix(nothing)), p; backend=JClpBackend())
    model = matrix.backend.model
    cache = matrix.backend.basis_cache

    sol = solve(matrix, p)
    @test is_optimal(sol)
    @test objective_value(sol) ≈ 3.0
    @test primal(sol, :x) ≈ 3.0
    @test dual(sol, :cap) ≈ 0.5

    sol = solve(matrix, next)
    @test is_optimal(sol)
    @test objective_value(sol) ≈ 2.0
    @test primal(sol, :x) ≈ 2.0
    @test dual(sol, :cap) ≈ 1.0 / 3.0
    @test matrix.backend.model === model

    sol = solve(matrix, zero_coeff)
    @test is_optimal(sol)
    @test objective_value(sol) ≈ 10.0
    @test primal(sol, :x) ≈ 10.0
    @test dual(sol, :cap) ≈ 0.0
    @test matrix.backend.model === model

    sol = solve(matrix, p)
    @test is_optimal(sol)
    @test objective_value(sol) ≈ 3.0
    @test primal(sol, :x) ≈ 3.0
    @test dual(sol, :cap) ≈ 0.5

    # Resetting the basis keeps the updated matrix coefficients intact
    @test objective_value(matrix, next) ≈ 2.0
    ReactiveModel._invalidate_solution!(matrix)
    matrix.parameter_snapshot = ReactiveModel.Parameters((coefficient=-1.0,))
    matrix.workspace.last_status = :not_solved
    backend_reset_basis!(matrix.backend)
    @test ReactiveModel.backend_status(matrix.backend) === :not_solved
    @test !matrix.backend.warm_start
    @test objective_value(matrix, next) ≈ 2.0

    # Zero-allocation in-place matrix coefficient update on existing CSC entry
    _alloc_update_coeff(b, r, c) = @allocated ReactiveModel.update_constraint_variable_coefficients!(b, r, c)
    c_a = ReactiveModel._BackendConstraint([1], [2.5], 6.0, :le)
    c_b = ReactiveModel._BackendConstraint([1], [3.0], 6.0, :le)
    _alloc_update_coeff(matrix.backend, 1, c_a)
    @test _alloc_update_coeff(matrix.backend, 1, c_b) == 0
    @test ReactiveModel.backend_status(matrix.backend) === :not_solved
    @test ReactiveModel._optimize_backend!(matrix) == (true, 2.0)

    rebuild!(matrix; parameters=next)
    @test matrix.backend.basis_cache === cache
    @test objective_value(matrix, next) ≈ 2.0
end

@testset "JClp changing coefficient support" begin
    definition = ProblemDefinition(
        variables=(x=VariableBlock(:x; lower=0.0, upper=1.0),
                   y=VariableBlock(:y; lower=0.0, upper=1.0)),
        constraints=(cap=ConstraintBlock(
            :cap,
            (nothing,),
            :le,
            (emit, data, point, _) -> begin
                @coeff emit x ← 1.0
                point.extra && (@coeff emit y ← 1.0)
            end,
            (data, point, _) -> 1.0,
        ),),
        objective=Objective(:max, (emit, data, point) -> begin
            @coeff emit x ← 1.0
            point.extra && (@coeff emit y ← 2.0)
        end),
    )
    lp = LinearProblem(ConstData(definition), (extra=false,); backend=JClpBackend())
    model = lp.backend.model
    @test objective_value(solve(lp, (extra=false,))) ≈ 1.0
    @test objective_value(solve(lp, (extra=true,))) ≈ 2.0
    @test objective_value(solve(lp, (extra=false,))) ≈ 1.0
    @test lp.backend.model === model
end

@testset "JClp unsupported operations and nonoptimal statuses" begin
    p = (coefficient=2.0,)
    matrix = LinearProblem(ConstData(ChangingMatrix(nothing)), p; backend=JClpBackend())
    @test objective_value(matrix, p) ≈ 3.0
    @test_throws ArgumentError backend_write_to_file(matrix.backend, "unsupported.mps")

    integer = LinearProblem(ConstData(IntegerLP(nothing)), nothing; backend=JClpBackend())
    @test_throws ArgumentError solve(integer, nothing)

    finite = (lower=0.0, upper=2.0, cost=-1.0)
    box = LinearProblem(ConstData(BoxLP(nothing)), finite; backend=JClpBackend())
    @test objective_value(box, finite) ≈ -2.0
    @test_throws SolveError objective_value(box, merge(finite, (upper=Inf,)))
    @test ReactiveModel.backend_status(box.backend) === :unbounded
    @test_throws SolveError objective_value(box, merge(finite, (lower=3.0,)))
    @test ReactiveModel.backend_status(box.backend) === :infeasible
    @test objective_value(box, finite) ≈ -2.0
end

end # module JClpBackendTests
