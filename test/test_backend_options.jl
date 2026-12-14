module BackendOptionTests

using Test
using ReactiveModel
using ReactiveModel: AbstractBackend
import ReactiveModel as RM

@model OptionCascadeModel(data, point) begin
    @variable x[i in 1:data.n] in [0.0, data.ub[i]]
    @constraint link[j in 1:(data.n - 2)] begin
        data.w[j] * x[j] + x[j + 1] + 0.5 * x[j + 2] >= point.rhs + 0.1 * j
    end
    @constraint cap sum(x[i] for i in 1:data.n) <= point.cap
    @objective Min sum((data.cost[i] + point.shift) * x[i] for i in 1:data.n)
end

function option_study_data(n::Int=16)
    return (
        n=n,
        ub=Float64[4.0 + 0.25 * mod(i, 5) for i in 1:n],
        w=Float64[1.0 + 0.15 * mod(j, 4) for j in 1:(n - 2)],
        cost=Float64[1.0 + 0.3 * mod(i, 7) for i in 1:n],
    )
end

function highs_int_info(backend::HiGHSBackend, name::AbstractString)
    val = Ref{Cint}(-1)
    status = RM._HiGHSCAPI.Highs_getIntInfoValue(backend, name, val)
    status == RM._HiGHSCAPI.kHighsStatusOk || error("Highs_getIntInfoValue($name) failed")
    return Int(val[])
end

function highs_string_option(backend::HiGHSBackend, name::AbstractString)
    buf = Vector{UInt8}(undef, 256)
    status = RM._HiGHSCAPI.Highs_getStringOptionValue(backend, name, buf)
    status == RM._HiGHSCAPI.kHighsStatusOk || error("Highs_getStringOptionValue($name) failed")
    return unsafe_string(pointer(buf))
end

function highs_bool_option(backend::HiGHSBackend, name::AbstractString)
    val = Ref{Cint}(-1)
    status = ccall(
        (:Highs_getBoolOptionValue, RM.HiGHS_jll.libhighs),
        Cint,
        (Ptr{Cvoid}, Cstring, Ptr{Cint}),
        backend,
        name,
        val,
    )
    status == RM._HiGHSCAPI.kHighsStatusOk || error("Highs_getBoolOptionValue($name) failed")
    return val[] != 0
end

function highs_double_option(backend::HiGHSBackend, name::AbstractString)
    val = Ref{Cdouble}(NaN)
    status = ccall(
        (:Highs_getDoubleOptionValue, RM.HiGHS_jll.libhighs),
        Cint,
        (Ptr{Cvoid}, Cstring, Ptr{Cdouble}),
        backend,
        name,
        val,
    )
    status == RM._HiGHSCAPI.kHighsStatusOk || error("Highs_getDoubleOptionValue($name) failed")
    return val[]
end

struct DummyUnsupportedBackend <: AbstractBackend end

function check_reference_parity(lp, p, ref_sol; atol=1e-6)
    sol = solve(lp, p)
    @test is_optimal(sol)
    @test isapprox(objective_value(sol), objective_value(ref_sol); atol=atol, rtol=1e-6)
    n = lp.const_data.data.n
    for i in 1:n
        @test isapprox(primal(sol, :x, i), primal(ref_sol, :x, i); atol=max(atol, 1e-4))
    end
    for j in 1:(n - 2)
        @test isapprox(dual(sol, :link, j), dual(ref_sol, :link, j); atol=max(atol, 1e-4))
    end
    @test isapprox(dual(sol, :cap), dual(ref_sol, :cap); atol=max(atol, 1e-4))
    return sol
end

@testset "HiGHSBackend options, IPM, crossover-off, PDLP, and hybrid warm start" begin
    data = option_study_data(16)
    p1 = (rhs=2.0, cap=40.0, shift=0.0)
    p2 = (rhs=2.4, cap=42.0, shift=0.25)
    p3 = (rhs=2.1, cap=39.0, shift=0.1)

    for mode in (Val(:dev), Val(:trim_safe))
        def = OptionCascadeModel(data; mode)
        cd = ConstData(def, data)

        ref = LinearProblem(cd, p1; backend=HiGHSBackend())
        ref1 = solve(ref, p1)
        ref2 = solve(ref, p2)
        ref3 = solve(ref, p3)
        # Re-read reference values across mutable Solution snapshots.
        ref_vals = map((p1, p2, p3)) do pt
            s = solve(ref, pt)
            (
                obj=objective_value(s),
                x=[primal(s, :x, i) for i in 1:data.n],
                link=[dual(s, :link, j) for j in 1:(data.n - 2)],
                cap=dual(s, :cap),
            )
        end

        # 1. HiGHSBackend(solver="ipm") with default crossover across multiple solves
        lp_ipm = LinearProblem(cd, p1; backend=HiGHSBackend(solver="ipm", presolve="off"))
        @test lp_ipm.backend.uses_non_simplex
        sol1 = solve(lp_ipm, p1)
        @test is_optimal(sol1)
        @test highs_string_option(lp_ipm.backend, "solver") == "ipm"
        @test highs_int_info(lp_ipm.backend, "ipm_iteration_count") > 0
        @test highs_int_info(lp_ipm.backend, "simplex_iteration_count") == 0
        @test highs_int_info(lp_ipm.backend, "basis_validity") == 1
        @test objective_value(sol1) ≈ ref_vals[1].obj atol=1e-6

        sol2 = solve(lp_ipm, p2)
        @test is_optimal(sol2)
        @test highs_int_info(lp_ipm.backend, "ipm_iteration_count") > 0
        @test highs_int_info(lp_ipm.backend, "simplex_iteration_count") == 0
        @test objective_value(sol2) ≈ ref_vals[2].obj atol=1e-6
        @test all(j -> isapprox(dual(sol2, :link, j), ref_vals[2].link[j]; atol=1e-5), 1:(data.n - 2))

        # 2. HiGHSBackend(solver="ipm", run_crossover="off") across 3 solves (obj, primal, dual)
        lp_nc = LinearProblem(
            cd,
            p1;
            backend=HiGHSBackend(
                solver="ipm", run_crossover="off", ipm_optimality_tolerance=1e-10
            ),
        )
        for (idx, pt) in enumerate((p1, p2, p3))
            sol = solve(lp_nc, pt)
            @test is_optimal(sol)
            @test highs_int_info(lp_nc.backend, "ipm_iteration_count") > 0
            @test highs_int_info(lp_nc.backend, "basis_validity") == 0
            @test objective_value(sol) ≈ ref_vals[idx].obj atol=1e-6
            @test all(i -> isapprox(primal(sol, :x, i), ref_vals[idx].x[i]; atol=1e-4), 1:data.n)
            @test all(j -> isapprox(dual(sol, :link, j), ref_vals[idx].link[j]; atol=1e-4), 1:(data.n - 2))
            @test isapprox(dual(sol, :cap), ref_vals[idx].cap; atol=1e-4)
        end

        # 3. HiGHSBackend(solver="pdlp")
        lp_pdlp = LinearProblem(
            cd,
            p1;
            backend=HiGHSBackend(solver="pdlp", pdlp_optimality_tolerance=1e-7),
        )
        for (idx, pt) in enumerate((p1, p2))
            sol = solve(lp_pdlp, pt)
            @test is_optimal(sol)
            @test highs_int_info(lp_pdlp.backend, "pdlp_iteration_count") > 0
            @test objective_value(sol) ≈ ref_vals[idx].obj atol=1e-3
            @test all(i -> isapprox(primal(sol, :x, i), ref_vals[idx].x[i]; atol=1e-2), 1:data.n)
        end

        # 4. Hybrid pattern: IPM + crossover at p1 -> switch to simplex -> warm-start at p2
        lp_hyb = LinearProblem(
            cd,
            p1;
            backend=HiGHSBackend(solver="ipm", run_crossover="on", presolve="off"),
        )
        sol_h1 = solve(lp_hyb, p1)
        @test highs_int_info(lp_hyb.backend, "ipm_iteration_count") > 0
        @test highs_int_info(lp_hyb.backend, "basis_validity") == 1
        @test objective_value(sol_h1) ≈ ref_vals[1].obj atol=1e-6

        @test set_backend_option!(lp_hyb, :solver, "simplex") === nothing
        @test !lp_hyb.backend.uses_non_simplex
        sol_h2 = solve(lp_hyb, p2)
        warm_spx_iters = highs_int_info(lp_hyb.backend, "simplex_iteration_count")
        @test highs_int_info(lp_hyb.backend, "ipm_iteration_count") == 0
        @test objective_value(sol_h2) ≈ ref_vals[2].obj atol=1e-6
        @test all(j -> isapprox(dual(sol_h2, :link, j), ref_vals[2].link[j]; atol=1e-6), 1:(data.n - 2))

        # Cold simplex solve at p2 for comparison
        lp_cold = LinearProblem(cd, p2; backend=HiGHSBackend(presolve="off"))
        solve(lp_cold, p2)
        cold_spx_iters = highs_int_info(lp_cold.backend, "simplex_iteration_count")
        @test warm_spx_iters <= cold_spx_iters

        # Switching solver and re-solving at the same point still forces a backend solve
        @test set_backend_option!(lp_hyb, "solver", "ipm") === nothing
        sol_h2_ipm = solve(lp_hyb, p2)
        @test highs_int_info(lp_hyb.backend, "ipm_iteration_count") > 0
        @test objective_value(sol_h2_ipm) ≈ ref_vals[2].obj atol=1e-6

        # 5. Option preservation after initial build, rebuild!, and similar()
        opts_backend = HiGHSBackend(
            solver="ipm",
            run_crossover="off",
            parallel="on",
            output_flag=true,
            time_limit=12.5,
            ipm_optimality_tolerance=1e-9,
        )
        lp_pres = LinearProblem(cd, p1; backend=opts_backend)
        # Suppress console noise when testing output_flag=true preservation: verify option value, then flip back.
        # Construct without stdout spam by testing output_flag on the option record after build/rebuild/similar,
        # OR capture stdout? Actually output_flag=true prints only briefly to stdout during solve; test with output_flag=false + non-default options and test output_flag=true directly on rebuild! with redirect_stdout(devnull).
        redirect_stdout(devnull) do
            solve(lp_pres, p1)
        end
        for opt_check in (lp_pres.backend,)
            @test highs_string_option(opt_check, "solver") == "ipm"
            @test highs_string_option(opt_check, "run_crossover") == "off"
            @test highs_string_option(opt_check, "parallel") == "on"
            @test highs_bool_option(opt_check, "output_flag") == true
            @test highs_double_option(opt_check, "time_limit") == 12.5
            @test highs_double_option(opt_check, "ipm_optimality_tolerance") == 1e-9
        end
        redirect_stdout(devnull) do
            rebuild!(lp_pres)
        end
        @test highs_string_option(lp_pres.backend, "solver") == "ipm"
        @test highs_string_option(lp_pres.backend, "run_crossover") == "off"
        @test highs_string_option(lp_pres.backend, "parallel") == "on"
        @test highs_bool_option(lp_pres.backend, "output_flag") == true
        @test highs_double_option(lp_pres.backend, "time_limit") == 12.5
        @test highs_double_option(lp_pres.backend, "ipm_optimality_tolerance") == 1e-9

        cloned = redirect_stdout(devnull) do
            similar(lp_pres)
        end
        @test cloned.backend !== lp_pres.backend
        @test cloned.backend.inner != lp_pres.backend.inner
        @test cloned.backend.options == lp_pres.backend.options
        @test cloned.backend.options !== lp_pres.backend.options
        @test highs_string_option(cloned.backend, "solver") == "ipm"
        @test highs_string_option(cloned.backend, "parallel") == "on"
        @test highs_bool_option(cloned.backend, "output_flag") == true
        set_backend_option!(cloned, :solver, "simplex")
        @test highs_string_option(cloned.backend, "solver") == "simplex"
        @test highs_string_option(lp_pres.backend, "solver") == "ipm"
    end

    @test_throws ErrorException set_backend_option!(HiGHSBackend(), :not_a_highs_option, 1)
end

@testset "ClpBackend keyword options, algorithms, set_backend_option!, and cloning" begin
    data = option_study_data(16)
    p1 = (rhs=2.0, cap=40.0, shift=0.0)
    p2 = (rhs=2.4, cap=42.0, shift=0.25)
    p3 = (rhs=2.1, cap=39.0, shift=0.1)
    pinf = (rhs=20.0, cap=10.0, shift=0.0)

    for mode in (Val(:dev), Val(:trim_safe))
        def = OptionCascadeModel(data; mode)
        cd = ConstData(def, data)

        ref = LinearProblem(cd, p1; backend=ClpBackend())
        ref_vals = map((p1, p2, p3)) do pt
            s = solve(ref, pt)
            (
                obj=objective_value(s),
                x=[primal(s, :x, i) for i in 1:data.n],
                link=[dual(s, :link, j) for j in 1:(data.n - 2)],
                cap=dual(s, :cap),
            )
        end

        # 1. :primal_simplex and :barrier across multiple solves & infeasible recovery
        for alg in (:primal_simplex, :barrier)
            lp = LinearProblem(
                cd,
                p1;
                backend=ClpBackend(
                    algorithm=alg,
                    log_level=0,
                    perturbation=50,
                    primal_tolerance=1e-8,
                    dual_tolerance=1e-8,
                    time_limit=10.0,
                    max_iterations=10000,
                ),
            )
            for (idx, pt) in enumerate((p1, p2, p3))
                sol = solve(lp, pt)
                @test is_optimal(sol)
                @test objective_value(sol) ≈ ref_vals[idx].obj atol=1e-6
                @test all(i -> isapprox(primal(sol, :x, i), ref_vals[idx].x[i]; atol=1e-4), 1:data.n)
                @test all(j -> isapprox(dual(sol, :link, j), ref_vals[idx].link[j]; atol=1e-4), 1:(data.n - 2))
                @test isapprox(dual(sol, :cap), ref_vals[idx].cap; atol=1e-4)
            end
            @test_throws SolveError solve(lp, pinf)
            @test lp.last_status === :infeasible
            sol_rec = solve(lp, p1)
            @test objective_value(sol_rec) ≈ ref_vals[1].obj atol=1e-6

            # Confirm Clp_maximumSeconds keeps a relative per-solve budget across repeated solves
            @test ccall((:Clp_maximumSeconds, RM._CLP_LIB), Cdouble, (Ptr{Cvoid},), lp.backend.inner) > 0
        end

        # 2. Zero-allocation warm sweep in :trim_safe mode
        if mode isa Val{:trim_safe}
            for alg in (:dual_simplex, :primal_simplex, :barrier)
                lp_z = LinearProblem(cd, p1; backend=ClpBackend(algorithm=alg))
                solve(lp_z, p1)
                solve(lp_z, p2)
                allocs = @allocated solve(lp_z, p1)
                @test allocs == 0
            end
        end

        # 3. Runtime switching via set_backend_option!
        lp_sw = LinearProblem(cd, p1; backend=ClpBackend(algorithm=:barrier))
        @test objective_value(lp_sw, p1) ≈ ref_vals[1].obj atol=1e-6
        @test set_backend_option!(lp_sw, :algorithm, :dual_simplex) === nothing
        @test objective_value(lp_sw, p1) ≈ ref_vals[1].obj atol=1e-6
        @test set_backend_option!(lp_sw, "algorithm", "primal_simplex") === nothing
        @test objective_value(lp_sw, p2) ≈ ref_vals[2].obj atol=1e-6
        @test set_backend_option!(lp_sw, :algorithm, :barrier) === nothing
        @test objective_value(lp_sw, p3) ≈ ref_vals[3].obj atol=1e-6

        # 4. Iteration limit and reset via -1 (cold solve needs ~12 iterations, so limit=1 stops)
        lp_limit = LinearProblem(cd, p1; backend=ClpBackend(algorithm=:dual_simplex, max_iterations=1))
        err = try
            solve(lp_limit, p1)
            nothing
        catch e
            e
        end
        @test err isa SolveError && err.status === :iteration_limit
        set_backend_option!(lp_limit, :max_iterations, -1)
        @test objective_value(lp_limit, p1) ≈ ref_vals[1].obj atol=1e-6

        # 5. Respecting user-configured log_level across build, rebuild!, and similar()
        b_opts = ClpBackend(
            algorithm=:primal_simplex,
            log_level=1,
            perturbation=100,
            primal_tolerance=1e-8,
            dual_tolerance=1e-9,
            time_limit=15.0,
            max_iterations=5000,
            accept_scaled_optimum=true,
        )
        lp_cfg = LinearProblem(cd, p1; backend=b_opts)
        redirect_stdout(devnull) do
            solve(lp_cfg, p1)
            rebuild!(lp_cfg)
        end
        @test ccall((:Clp_logLevel, RM._CLP_LIB), Cint, (Ptr{Cvoid},), lp_cfg.backend.inner) == 1
        @test ccall((:Clp_perturbation, RM._CLP_LIB), Cint, (Ptr{Cvoid},), lp_cfg.backend.inner) == 100
        @test ccall((:Clp_primalTolerance, RM._CLP_LIB), Cdouble, (Ptr{Cvoid},), lp_cfg.backend.inner) == 1e-8
        @test ccall((:Clp_dualTolerance, RM._CLP_LIB), Cdouble, (Ptr{Cvoid},), lp_cfg.backend.inner) == 1e-9

        clone = redirect_stdout(devnull) do
            similar(lp_cfg)
        end
        @test clone.backend !== lp_cfg.backend
        @test clone.backend.inner != lp_cfg.backend.inner
        @test clone.backend.algorithm === :primal_simplex
        @test clone.backend.log_level == 1
        @test clone.backend.log_level_set
        @test clone.backend.perturbation == 100
        @test clone.backend.primal_tolerance == 1e-8
        @test clone.backend.dual_tolerance == 1e-9
        @test clone.backend.time_limit == 15.0
        @test clone.backend.max_iterations == 5000
        @test clone.backend.accept_scaled_optimum
        @test ccall((:Clp_logLevel, RM._CLP_LIB), Cint, (Ptr{Cvoid},), clone.backend.inner) == 1

        set_backend_option!(clone, :algorithm, :barrier)
        set_backend_option!(clone, :log_level, 0)
        set_backend_option!(clone, :accept_scaled_optimum, false)
        @test lp_cfg.backend.algorithm === :primal_simplex
        @test lp_cfg.backend.log_level == 1
        @test lp_cfg.backend.accept_scaled_optimum
        @test !clone.backend.accept_scaled_optimum

        # 5b. Accepting scaled-only optima keeps every regular optimum and its value,
        # for each algorithm and across warm reoptimizations.
        for alg in (:dual_simplex, :primal_simplex, :barrier)
            lp_acc = LinearProblem(cd, p1; backend=ClpBackend(algorithm=alg, accept_scaled_optimum=true))
            for (p, r) in zip((p1, p2, p3), ref_vals)
                @test objective_value(lp_acc, p) ≈ r.obj atol=1e-6
            end
        end
    end

    # 6. Argument validation and unsupported fallback
    @test_throws ArgumentError ClpBackend(algorithm=:invalid)
    @test_throws ArgumentError ClpBackend(log_level=-1)
    @test_throws ArgumentError ClpBackend(perturbation=-1)
    @test_throws ArgumentError ClpBackend(primal_tolerance=0.0)
    @test_throws ArgumentError ClpBackend(dual_tolerance=-1e-6)
    @test_throws ArgumentError ClpBackend(time_limit=-2.0)
    @test_throws ArgumentError ClpBackend(max_iterations=-2)

    cb = ClpBackend()
    @test !cb.accept_scaled_optimum
    @test_throws ArgumentError set_backend_option!(cb, :accept_scaled_optimum, 1)
    @test_throws ArgumentError set_backend_option!(cb, :unknown_option, 1)
    @test_throws ArgumentError set_backend_option!(cb, :algorithm, :invalid)
    @test_throws ArgumentError set_backend_option!(cb, :log_level, true)
    @test_throws ArgumentError set_backend_option!(cb, :primal_tolerance, -1.0)
    @test_throws ArgumentError set_backend_option!(cb, :time_limit, NaN)
    @test_throws ArgumentError set_backend_option!(DummyUnsupportedBackend(), :solver, "ipm")
end

end # module BackendOptionTests
