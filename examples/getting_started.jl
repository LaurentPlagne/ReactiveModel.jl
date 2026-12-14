using ReactiveModel

@model Dispatch(data, point) begin
    @variable production[g in 1:2] in [0.0, data.capacity[g]]
    @constraint balance sum(production[g] for g in 1:2) == data.demand[point.t]
    @objective Min sum(data.cost[g] * production[g] for g in 1:2)
end

data = (capacity=[80.0, 60.0], cost=[40.0, 70.0], demand=[100.0, 110.0])
problem = LinearProblem(Dispatch, data, (t=1,); safe_mode=true)

saved = snapshot(solve(problem, (t=1,)))
first_cost = objective_value(saved)
solution = solve(problem, (t=2,))
second_cost = objective_value(solution)
production = copy(primal_values(solution, :production))
@assert primal_values(saved, :production) ≈ [80.0, 20.0]

@assert isapprox(first_cost, 4600.0)
@assert isapprox(second_cost, 5300.0)
@assert production ≈ [80.0, 30.0]
(first_cost, second_cost, production)
