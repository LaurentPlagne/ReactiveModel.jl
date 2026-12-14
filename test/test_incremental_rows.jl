module IncrementalRowTests
using Test, ReactiveModel

@model Rows(data, point) begin
    @variable x[i in 1:2] in [0, 20]
    @constraint floor[i in 1:2] (point.a + i) * x[i] >= point.rhs
    @objective Min x[1] + x[2]
end

function sweep(p, a, b)
    total = 0.0
    for i in 1:10
        total += objective_value(p, isodd(i) ? a : b)
    end
    return total
end

@testset "Changed rows retain independent reusable packets" begin
    a, b = (a=1.,rhs=12.), (a=2.,rhs=12.)
    for backend in (HiGHSBackend, ClpBackend), mode in (:dev, :trim_safe)
        p = LinearProblem(Rows, nothing, a; backend=backend(), mode)
        @test sweep(p, a, b) ≈ 85.0
        rows = only(p.backend_constraint_blocks).constraints
        @test rows[1].variable_indices == [1]
        @test rows[2].variable_indices == [2]
        @test rows[1].variable_coefficients == [3.]
        @test rows[2].variable_coefficients == [4.]
        packet = rows[1].variable_coefficients
        @test objective_value(p, a) ≈ 10.0
        @test packet === rows[1].variable_coefficients
        @test packet == [2.]
        if mode === :trim_safe
            sweep(p, a, b)
            @test (@allocated sweep(p, a, b)) == 0
        end
        close(p)
    end
end
end
