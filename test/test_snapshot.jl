module SnapshotTests
using Test, ReactiveModel

@model Dispatch(data, point) begin
    @variable x[k in data.keys] in [0, 3]
    @variable slack in [0, 2]
    @variable empty[i in 1:0] in [0,1]
    @constraint demand sum(x[k] for k in data.keys) + slack == point.d
    @constraint cap[k in data.keys] x[k] <= 3
    @objective Min x[(:a,1)] + 2 * x[(:b,2)] + 10 * slack + 1
end

@testset "Snapshots retain results independently of the live workspace" begin
    for backend in (HiGHSBackend, ClpBackend), mode in (:dev, :trim_safe)
        p = LinearProblem(Dispatch, (keys=[(:a,1),(:b,2)],), (d=4.,); mode, backend=backend())
        live = solve(p)
        saved = snapshot(live)
        @test saved isa ReactiveModel.SolutionSnapshot
        @test saved.variables.x.values !== live.variables.x.values
        @test saved.constraints.cap.duals !== live.constraints.cap.duals
        @test isempty(primal_values(saved, :empty))
        @test_throws KeyError primal(saved,:x)
        @test_throws KeyError dual(saved,:cap,(:c,3))
        @test objective_value(p, (d=7.,)) ≈ 20
        @test primal(live,:slack) ≈ 1
        @test_throws SolveError solve(p,(d=10.,))
        @test_throws ErrorException snapshot(live)
        @test termination_status(saved) === :optimal
        @test activity(saved,:demand) ≈ 4
        rebuild!(p; parameters=(d=2.,))
        @test_throws ErrorException snapshot(live)
        @test solve(p) === live
        @test objective_value(live) ≈ 3
        close(p)
        @test is_optimal(saved)
        @test objective_value(saved) ≈ 6
        @test primal_values(saved,:x) ≈ [3.,1.]
        @test primal(saved,:slack) ≈ 0
        @test primal(saved,:x,(:b,2)) ≈ 1
        @test dual(saved,:demand) ≈ 2
        @test activity(saved,:cap,(:a,1)) ≈ 3
    end
end
end
