module SchemaTests
using Test, ReactiveModel
import ReactiveModel as RM

@model Dispatch(data, point) begin
    @variable x[i in data.ids] in [0, data.ub[i]]
    @constraint floor[k in data.rows] sum(x[i] for i in data.ids) >= point.d
    @objective Min sum(data.price[i]*x[i] for i in data.ids)
end

@testset "Family names remain unambiguous after composition" begin
    for mode in (:dev, :trim_safe)
        x = RM.VariableBlock(:x; lower=0, upper=10)
        row = RM.ConstraintBlock(:x, (nothing,), :ge, (eq,d,p,k) -> RM.set_coeff!(eq,:x,1.0), 2)
        obj = RM.Objective(:min, (eq,d,p) -> RM.set_coeff!(eq,:x,1.0))
        v = RM.ProblemDefinition(; variables=(;x), constraints=(;), objective=obj, mode)
        c = RM.ProblemDefinition(; variables=(;), constraints=(x=row,), objective=obj, mode)
        @test_throws ArgumentError RM.ProblemDefinition(v.variables, c.constraints, obj)
        @test_throws ArgumentError RM.ProblemDefinition(; variables=(;x), constraints=(x=row,), objective=obj, mode)
        @test_throws ArgumentError RM.ProblemDefinition(; variables=(objective=RM.VariableBlock(:objective),),
            constraints=(;), objective=obj, mode)
    end
end

@testset "Rejected replacements preserve model, result and pending updates" begin
    for backend in (HiGHSBackend, ClpBackend), mode in (:dev, :trim_safe), safe_mode in (true,false)
        data = (ids=[1,2], rows=[1,2], ub=[3.,6.], price=[1.,10.])
        p = LinearProblem(Dispatch, data, (d=5.,); backend=backend(), mode, safe_mode)
        sol = solve(p)
        @test objective_value(sol) ≈ 23
        for keys in ([2,1], [1], [1,3]), replacement in ((ids=keys,), (rows=keys,))
            other = ConstData(Dispatch, merge(data,replacement); mode)
            @test_throws ArgumentError rebuild!(p, other)
            @test p.const_data.data === data
            @test objective_value(sol) ≈ 23
            @test primal(sol,:x,1) ≈ 3
            @test solve(p) === sol
        end
        data.ub[1] = 4
        invalidate!(p, :x, 1)
        @test_throws ArgumentError rebuild!(p, ConstData(Dispatch, merge(data,(ids=[2,1],)); mode))
        @test objective_value(p) ≈ 14
        replacement = merge(data, (ids=copy(data.ids), rows=copy(data.rows), ub=[5.,6.]))
        rebuild!(p, ConstData(Dispatch,replacement; mode))
        @test objective_value(p) ≈ 5
        close(p)
    end
end
end
