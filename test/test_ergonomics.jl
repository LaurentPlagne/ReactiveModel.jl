using Test
using ReactiveModel

@model ErgoDispatch(data, point) begin
    @variable p[g in 1:2] in [0.0, data.cap[g]]
    @constraint bal sum(p[g] for g in 1:2) == data.demand[point.t]
    @objective Min sum(data.cost[g] * p[g] for g in 1:2)
end

@model ErgoStatic(data) begin
    @variable x[i in 1:2] in [0.0, data.ub[i]]
    @constraint budget sum(x[i] for i in 1:2) <= data.budget
    @objective Max sum(data.c[i] * x[i] for i in 1:2)
end

@model ErgoCuts(data, point) begin
    @variable v in [0.0, 10.0]
    @variable theta in [0.0, Inf]
    @constraint init v == point.v0
    @constraint cuts[k in 1:2] begin
        theta - data.slope[k] * v >= data.rhs[k]
    end update_when false
    @objective Min theta
end

@testset "Ergonomic constructors, static models and targeted invalidate!" begin
    for backend in (HiGHSBackend, ClpBackend)
        data = (cap=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
        lp = LinearProblem(ErgoDispatch, data, (t=1,); backend=backend())
        @test objective_value(lp, (t=1,)) ≈ 4600.0
        @test objective_value(lp, (t=2,)) ≈ 5300.0
        @test ConstData(ErgoDispatch, data).data === data

        sdata = (ub=[3.0, 5.0], budget=4.0, c=[2.0, 1.0])
        slp = LinearProblem(ErgoStatic, sdata; backend=backend())
        @test objective_value(solve(slp)) ≈ 7.0
        @test objective_value(slp) ≈ 7.0

        cdata = (slope=[1.0, -1.0], rhs=[0.0, 0.0])
        clp = LinearProblem(ErgoCuts, cdata, (v0=2.0,); backend=backend(), safe_mode=true)
        @test objective_value(clp, (v0=2.0,)) ≈ 2.0
        cdata.rhs[2] = 5.0                       # theta >= 5 - v = 3
        invalidate!(clp, :cuts, 2)
        @test objective_value(clp, (v0=2.0,)) ≈ 3.0
        cdata.rhs[1] = 4.0                       # theta >= 4 + v = 6
        invalidate!(clp, :cuts)
        @test objective_value(clp, (v0=2.0,)) ≈ 6.0
        @test all(c.missed == 0 for c in update_report(clp))
        @test_throws ArgumentError invalidate!(clp, :unknown_family)
    end
end
