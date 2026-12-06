"""
Self-contained hydro-thermal Stochastic Dual Dynamic Programming (SDDP)
benchmark comparing ReactiveModel (fixed cut pool and amortized doubling
cut pool) against dynamic cut addition in JuMP (`@constraint` /
`add_constraint`, following the standard SDDP.jl pattern) across HiGHS and
Clp in both 1T and 8T (`ThreadTeams`).

    julia --startup-file=no --project=benchmarks -t 8 \\
        benchmarks/sddp_benchmark.jl [passes_fast=5] [passes_clp=3]

Optional flags:
    --quick                 Run a 1-pass numerical parity and timing check
    --output=PATH           Write full JSON-compatible TOML results to PATH
    --variants=LIST         Comma-separated variant names, `fast`, `clp_jump`, or `all`
    --threads=LIST          Comma-separated thread counts (default `1,8` when `-t >= 8`)

Problem dimensions:
- R = 6 reservoirs across two 3-reservoir cascades (1->2->3 and 4->5->6)
- G = 4 thermal power plants
- H = 12 hourly steps per weekly stage
- T = 12 weekly stages
- S = 4 equiprobable stochastic realizations per stage
- N_ITER = 64 SDDP iterations x B = 8 forward paths/iter => K_MAX = 512 cuts/stage
- M = 64 out-of-sample Monte-Carlo trajectories after training
Total LPs per complete SDDP training + evaluation: 64 * (96 + 352 + 4) + 768 = 29,696 LPs.
"""
module SDDPBenchmark

import ReactiveModel
import ReactiveModel as RM
using ReactiveModel: @model, ConstData, LinearProblem, HiGHSBackend, ClpBackend,
                     execution_mode, update_report
import JuMP
using JuMP: @variable, @constraint, @objective, optimize!,
            set_normalized_rhs, set_upper_bound, set_objective_coefficient
import HiGHS
import Clp
import MathOptInterface as MOI
import ThreadTeams
using Statistics: mean, std, median
using Printf: @printf
using Dates
using TOML

const R = 6
const G = 4
const H = 12
const T = 12
const S = 4
const N_ITER = 64
const B = 8
const K_INIT = 64
const K_MAX = N_ITER * B   # 512 cuts per stage (stages 1..T-1)
const M = 64

const TRAIN_LPS = N_ITER * (B * T + (T - 1) * B * S + S)  # 64 * 452 = 28,928
const MC_LPS = M * T                                       # 768
const TOTAL_LPS = TRAIN_LPS + MC_LPS                       # 29,696

const NCOLS = R + 3 * R * H + G * H + H + 1               # 283
const NBASE_ROWS = R + R * H + H                          # 90

const PointT = NamedTuple{(:s, :ncuts, :v0),Tuple{Int,Int,NTuple{R,Float64}}}

const HIGHS_OPTIONS = (
    ("threads", 1),
    ("parallel", "off"),
    ("solver", "simplex"),
    ("simplex_max_concurrency", 1),
)
const CLP_WARM_OPTIONS = (
    "LogLevel" => 0,
    "SolveType" => 0,
    "PresolveType" => 1,
    "Perturbation" => 50,
    "PrimalTolerance" => 1e-7,
    "DualTolerance" => 1e-7,
)

const FAST_VARIANTS = (
    :rm_clp_doubling,
    :rm_clp_pool,
    :rm_highs_doubling,
    :rm_highs_pool,
    :jump_highs_flat_direct,
    :jump_highs_dynamic_guarded,
    :jump_highs_dynamic_idiomatic,
)
const CLP_JUMP_VARIANTS = (
    :jump_clp_reset_inner,
    :jump_clp_dynamic,
)
const ALL_VARIANTS = (FAST_VARIANTS..., CLP_JUMP_VARIANTS...)

# ---------------------------------------------------------------------------
# 1. Per-stage study data & deterministic scenarios
# ---------------------------------------------------------------------------

struct StageData
    t::Int
    cap::Int
    v_min::NTuple{R,Float64}
    v_max::NTuple{R,Float64}
    turb_max::NTuple{R,Float64}
    hydro_prod::NTuple{R,Float64}
    therm_max::NTuple{G,Float64}
    therm_cost::NTuple{G,Float64}
    deficit_cost::Float64
    spill_cost::Float64
    term_water_val::NTuple{R,Float64}
    inflow::Array{Float64,3}       # (R, H, S)
    demand::Matrix{Float64}        # (H, S)
    hydro_avail::Matrix{Float64}   # (R, S)
    therm_cap::NTuple{G,Float64}
    fuel_mult::Vector{Float64}     # (S,)
    cut_slope::Matrix{Float64}     # (R, cap)
    cut_rhs::Vector{Float64}       # (cap,)
end

struct SDDPStudy
    v_init::NTuple{R,Float64}
    init_cap::Int
    stages::Vector{StageData}      # length T
    train_scen::Array{Int,3}       # (N_ITER, B, T)
    mc_scen::Matrix{Int}           # (M, T)
end

@inline has_upstream(r::Int) = (r != 1 && r != 4)

function make_sddp_study(; init_cap::Int=K_MAX)
    v_min = (10.0, 15.0, 20.0, 12.0, 18.0, 22.0)
    v_max = (90.0, 120.0, 150.0, 100.0, 130.0, 160.0)
    v_init = ntuple(r -> 0.5 * (v_min[r] + v_max[r]), R)
    turb_max = (1.6, 2.2, 2.8, 1.8, 2.4, 3.0)
    hydro_prod = (150.0, 125.0, 105.0, 140.0, 120.0, 100.0)
    therm_max = (450.0, 400.0, 350.0, 350.0)
    # Costs in k$ so matrix, bounds, and cut RHS stay well-conditioned in [1e-4, 2e3].
    therm_cost = (0.028, 0.048, 0.075, 0.115)
    deficit_cost = 0.500
    spill_cost = 5e-5
    base_inf = (0.85, 0.65, 0.50, 0.90, 0.70, 0.55)
    term_vals_T = (19.0, 11.5, 5.25, 18.0, 11.0, 5.0)
    zero_vals = ntuple(_ -> 0.0, R)

    stages = Vector{StageData}(undef, T)
    for t in 1:T
        cap = (t == T) ? 0 : init_cap
        inflow = [
            base_inf[r] *
            (1.0 + 0.30 * sin(2π * (t - 1) / T + (r <= 3 ? 0.5 * r : 2.2 + 0.5 * (r - 3)))) *
            (1.0 + 0.35 * cos(1.1 * s + 0.4 * t + 0.6 * r)) *
            (1.0 + 0.08 * sin(2π * h / H))
            for r in 1:R, h in 1:H, s in 1:S
        ]
        demand = [
            (1750.0 + 260.0 * cos(2π * (t - 2) / T)) *
            (1.0 + 0.16 * sin(2π * (h - 3) / H) - 0.10 * cos(4π * (h - 1) / H)) *
            (1.0 + 0.12 * sin(1.3 * s + 0.5 * t))
            for h in 1:H, s in 1:S
        ]
        hydro_avail = [0.86 + 0.14 * sin(0.65 * t + 1.2 * s + 0.8 * r) for r in 1:R, s in 1:S]
        therm_cap = ntuple(g -> therm_max[g] * (0.88 + 0.12 * cos(0.55 * t + 1.3 * g)), G)
        fuel_mult = [1.0 + 0.18 * cos(0.5 * t + 1.2 * s) for s in 1:S]
        cut_slope = zeros(Float64, R, cap)
        # Dormant cuts `theta >= -1.0` maintain strict slack >= 1.0 when theta >= 0.0.
        cut_rhs = fill(-1.0, cap)

        stages[t] = StageData(
            t, cap, v_min, v_max, turb_max, hydro_prod, therm_max, therm_cost,
            deficit_cost, spill_cost, t == T ? term_vals_T : zero_vals,
            inflow, demand, hydro_avail, therm_cap, fuel_mult, cut_slope, cut_rhs,
        )
    end

    train_scen = [
        mod1(1 + Int((UInt(iter) * 2654435761 + UInt(b) * 2246822519 + UInt(t) * 3266489917) >> 16), S)
        for iter in 1:N_ITER, b in 1:B, t in 1:T
    ]
    mc_scen = [
        mod1(1 + Int((UInt(m) * 374761393 + UInt(t) * 668265263 + 1013904223) >> 16), S)
        for m in 1:M, t in 1:T
    ]
    SDDPStudy(v_init, init_cap, stages, train_scen, mc_scen)
end

function grow_stage_data(sd::StageData, new_cap::Int, ncuts_valid::Int)
    new_slope = zeros(Float64, R, new_cap)
    new_rhs = fill(-1.0, new_cap)
    if ncuts_valid > 0
        copyto!(view(new_slope, :, 1:ncuts_valid), view(sd.cut_slope, :, 1:ncuts_valid))
        copyto!(view(new_rhs, 1:ncuts_valid), view(sd.cut_rhs, 1:ncuts_valid))
    end
    StageData(
        sd.t, new_cap, sd.v_min, sd.v_max, sd.turb_max, sd.hydro_prod,
        sd.therm_max, sd.therm_cost, sd.deficit_cost, sd.spill_cost,
        sd.term_water_val, sd.inflow, sd.demand, sd.hydro_avail,
        sd.therm_cap, sd.fuel_mult, new_slope, new_rhs,
    )
end

function reset_cuts!(study::SDDPStudy)
    for st in study.stages
        fill!(st.cut_slope, 0.0)
        fill!(st.cut_rhs, -1.0)
    end
    nothing
end

# ---------------------------------------------------------------------------
# 2. ReactiveModel formulation (shared across HiGHS/Clp and fixed/doubling)
# ---------------------------------------------------------------------------

@model SDDPStage(data, point) begin
    @variable v0[r in 1:R] in [-Inf, Inf]
    @variable v[r in 1:R, h in 1:H] in [data.v_min[r], data.v_max[r]]
    @variable turb[r in 1:R, h in 1:H] in [0.0, data.turb_max[r] * data.hydro_avail[r, point.s]]
    @variable spill[r in 1:R, h in 1:H] in [0.0, Inf]
    @variable therm[g in 1:G, h in 1:H] in [0.0, data.therm_cap[g]]
    @variable deficit[h in 1:H] in [0.0, Inf]
    @variable theta in [0.0, Inf]

    @constraint init_stock[r in 1:R] v0[r] == point.v0[r]

    @constraint water_bal[r in 1:R, h in 1:H] begin
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) +
        turb[r, h] + spill[r, h] -
        (has_upstream(r) ? turb[r - 1, h] + spill[r - 1, h] : 0.0) ==
        data.inflow[r, h, point.s]
    end

    @constraint power_bal[h in 1:H] begin
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) +
        sum(therm[g, h] for g in 1:G) +
        deficit[h] == data.demand[h, point.s]
    end

    @constraint benders[k in 1:data.cap] begin
        theta - sum(data.cut_slope[r, k] * v[r, H] for r in 1:R) >= data.cut_rhs[k]
    end update_when :ncuts

    @objective Min begin
        sum(data.therm_cost[g] * data.fuel_mult[point.s] * therm[g, h] for g in 1:G, h in 1:H) +
        sum(data.deficit_cost * deficit[h] for h in 1:H) +
        sum(data.spill_cost * spill[r, h] for r in 1:R, h in 1:H) +
        sum(data.term_water_val[r] * (data.v_max[r] - v[r, H]) for r in 1:R) +
        theta
    end
end

# ---------------------------------------------------------------------------
# 3. JuMP dynamic stage formulations (Named Idiomatic / Guarded, Flat Direct)
# ---------------------------------------------------------------------------

function apply_highs_options!(m::JuMP.Model)
    for (name, val) in HIGHS_OPTIONS
        JuMP.set_optimizer_attribute(m, name, val)
    end
    nothing
end

mutable struct DynamicNamedJuMPStage{Guarded,M<:JuMP.Model,V1,V2,VT,C0,C1,C2}
    model::M
    v0::V1
    v::V2
    turb::V2
    spill::V2
    therm::V2
    deficit::V1
    theta::VT
    init_stock::C0
    water_bal::C2
    power_bal::C1
    data::StageData
    previous::PointT
    synced_cuts::Int
end

function build_jump_named_stage(data::StageData, point::PointT, optimizer; guarded::Bool)
    m = JuMP.Model(optimizer)
    JuMP.set_silent(m)
    optimizer === HiGHS.Optimizer && apply_highs_options!(m)

    s0 = point.s
    @variable(m, v0[r in 1:R])
    @variable(m, data.v_min[r] <= v[r in 1:R, h in 1:H] <= data.v_max[r])
    @variable(m, 0.0 <= turb[r in 1:R, h in 1:H] <= data.turb_max[r] * data.hydro_avail[r, s0])
    @variable(m, spill[r in 1:R, h in 1:H] >= 0.0)
    @variable(m, 0.0 <= therm[g in 1:G, h in 1:H] <= data.therm_cap[g])
    @variable(m, deficit[h in 1:H] >= 0.0)
    @variable(m, theta >= 0.0)

    @constraint(m, init_stock[r in 1:R], v0[r] == point.v0[r])
    @constraint(m, water_bal[r in 1:R, h in 1:H],
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) + turb[r, h] + spill[r, h] -
        (has_upstream(r) ? turb[r - 1, h] + spill[r - 1, h] : 0.0) == data.inflow[r, h, s0])
    @constraint(m, power_bal[h in 1:H],
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) + sum(therm[g, h] for g in 1:G) +
        deficit[h] == data.demand[h, s0])

    @objective(m, Min,
        sum(data.therm_cost[g] * data.fuel_mult[s0] * therm[g, h] for g in 1:G, h in 1:H) +
        sum(data.deficit_cost * deficit[h] for h in 1:H) +
        sum(data.spill_cost * spill[r, h] for r in 1:R, h in 1:H) +
        sum(data.term_water_val[r] * (data.v_max[r] - v[r, H]) for r in 1:R) + theta)

    DynamicNamedJuMPStage{guarded,typeof(m),typeof(v0),typeof(v),typeof(theta),
                          typeof(init_stock),typeof(power_bal),typeof(water_bal)}(
        m, v0, v, turb, spill, therm, deficit, theta, init_stock, water_bal, power_bal, data, point, 0)
end

@inline function sync_named_cuts!(st::DynamicNamedJuMPStage, ncuts::Int)
    if st.synced_cuts < ncuts
        d = st.data
        m = st.model
        for k in (st.synced_cuts + 1):ncuts
            @constraint(m, st.theta - sum(d.cut_slope[r, k] * st.v[r, H] for r in 1:R) >= d.cut_rhs[k])
        end
        st.synced_cuts = ncuts
    end
    nothing
end

function update_named_idiomatic!(st::DynamicNamedJuMPStage{false}, point::PointT)
    sync_named_cuts!(st, point.ncuts)
    d = st.data
    m = st.model
    s, v0p = point.s, point.v0
    for r in 1:R
        set_normalized_rhs(st.init_stock[r], v0p[r])
    end
    for r in 1:R, h in 1:H
        set_upper_bound(st.turb[r, h], d.turb_max[r] * d.hydro_avail[r, s])
        set_normalized_rhs(st.water_bal[r, h], d.inflow[r, h, s])
    end
    for h in 1:H
        set_normalized_rhs(st.power_bal[h], d.demand[h, s])
    end
    for g in 1:G, h in 1:H
        set_objective_coefficient(m, st.therm[g, h], d.therm_cost[g] * d.fuel_mult[s])
    end
    st.previous = point
    nothing
end

function update_named_guarded!(st::DynamicNamedJuMPStage{true}, point::PointT)
    sync_named_cuts!(st, point.ncuts)
    d = st.data
    m = st.model
    prev = st.previous
    s, v0p = point.s, point.v0
    if prev.v0 != v0p
        for r in 1:R
            set_normalized_rhs(st.init_stock[r], v0p[r])
        end
    end
    if prev.s != s
        for r in 1:R, h in 1:H
            set_upper_bound(st.turb[r, h], d.turb_max[r] * d.hydro_avail[r, s])
            set_normalized_rhs(st.water_bal[r, h], d.inflow[r, h, s])
        end
        for h in 1:H
            set_normalized_rhs(st.power_bal[h], d.demand[h, s])
        end
        for g in 1:G, h in 1:H
            set_objective_coefficient(m, st.therm[g, h], d.therm_cost[g] * d.fuel_mult[s])
        end
    end
    st.previous = point
    nothing
end

@inline col_v0(r) = r
@inline col_v(r, h) = R + (h - 1) * R + r
@inline col_turb(r, h) = R + R * H + (h - 1) * R + r
@inline col_spill(r, h) = R + 2 * R * H + (h - 1) * R + r
@inline col_therm(g, h) = R + 3 * R * H + (h - 1) * G + g
@inline col_deficit(h) = R + 3 * R * H + G * H + h
const COL_THETA = NCOLS

@inline eq_init(r) = r
@inline eq_water(r, h) = R + (h - 1) * R + r
@inline eq_power(h) = R + R * H + h

mutable struct FlatDynamicJuMPStage{ResetInner,M<:JuMP.Model,V,CEq}
    model::M
    x::V
    eq_rows::CEq
    cur_ub::Vector{Float64}
    cur_eq_rhs::Vector{Float64}
    cur_obj::Vector{Float64}
    data::StageData
    previous::PointT
    synced_cuts::Int
end

function build_jump_flat_stage(data::StageData, point::PointT, optimizer;
                               reset_inner::Bool=false, direct::Bool=false)
    m = direct ? JuMP.direct_model(optimizer()) : JuMP.Model(optimizer)
    JuMP.set_silent(m)
    optimizer === HiGHS.Optimizer && apply_highs_options!(m)

    @variable(m, x[1:NCOLS])
    cur_ub = fill(Inf, NCOLS)
    cur_obj = zeros(Float64, NCOLS)
    cur_eq_rhs = zeros(Float64, NBASE_ROWS)

    s0 = point.s
    for r in 1:R, h in 1:H
        c_v = col_v(r, h)
        JuMP.set_lower_bound(x[c_v], data.v_min[r])
        ub_v = data.v_max[r]
        JuMP.set_upper_bound(x[c_v], ub_v)
        cur_ub[c_v] = ub_v

        c_t = col_turb(r, h)
        JuMP.set_lower_bound(x[c_t], 0.0)
        ub_t = data.turb_max[r] * data.hydro_avail[r, s0]
        JuMP.set_upper_bound(x[c_t], ub_t)
        cur_ub[c_t] = ub_t

        c_sp = col_spill(r, h)
        JuMP.set_lower_bound(x[c_sp], 0.0)
        cur_obj[c_sp] = data.spill_cost
    end
    for g in 1:G, h in 1:H
        c_th = col_therm(g, h)
        JuMP.set_lower_bound(x[c_th], 0.0)
        ub_th = data.therm_cap[g]
        JuMP.set_upper_bound(x[c_th], ub_th)
        cur_ub[c_th] = ub_th
        cur_obj[c_th] = data.therm_cost[g] * data.fuel_mult[s0]
    end
    for h in 1:H
        c_def = col_deficit(h)
        JuMP.set_lower_bound(x[c_def], 0.0)
        cur_obj[c_def] = data.deficit_cost
    end
    for r in 1:R
        cur_obj[col_v(r, H)] -= data.term_water_val[r]
    end
    JuMP.set_lower_bound(x[COL_THETA], 0.0)
    cur_obj[COL_THETA] = 1.0

    init1_expr = JuMP.AffExpr(0.0)
    JuMP.add_to_expression!(init1_expr, 1.0, x[col_v0(1)])
    cur_eq_rhs[1] = point.v0[1]
    eq1 = JuMP.add_constraint(m, JuMP.ScalarConstraint(init1_expr, MOI.EqualTo(point.v0[1])))
    eq_rows = Vector{typeof(eq1)}(undef, NBASE_ROWS)
    eq_rows[1] = eq1
    for r in 2:R
        rhs_val = point.v0[r]
        cur_eq_rhs[eq_init(r)] = rhs_val
        expr = JuMP.AffExpr(0.0)
        JuMP.add_to_expression!(expr, 1.0, x[col_v0(r)])
        eq_rows[eq_init(r)] = JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.EqualTo(rhs_val)))
    end
    for r in 1:R, h in 1:H
        rhs_val = data.inflow[r, h, s0]
        cur_eq_rhs[eq_water(r, h)] = rhs_val
        expr = JuMP.AffExpr(0.0)
        JuMP.add_to_expression!(expr, 1.0, x[col_v(r, h)])
        JuMP.add_to_expression!(expr, -1.0, h == 1 ? x[col_v0(r)] : x[col_v(r, h - 1)])
        JuMP.add_to_expression!(expr, 1.0, x[col_turb(r, h)])
        JuMP.add_to_expression!(expr, 1.0, x[col_spill(r, h)])
        if has_upstream(r)
            JuMP.add_to_expression!(expr, -1.0, x[col_turb(r - 1, h)])
            JuMP.add_to_expression!(expr, -1.0, x[col_spill(r - 1, h)])
        end
        eq_rows[eq_water(r, h)] = JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.EqualTo(rhs_val)))
    end
    for h in 1:H
        rhs_val = data.demand[h, s0]
        cur_eq_rhs[eq_power(h)] = rhs_val
        expr = JuMP.AffExpr(0.0)
        for r in 1:R
            JuMP.add_to_expression!(expr, data.hydro_prod[r], x[col_turb(r, h)])
        end
        for g in 1:G
            JuMP.add_to_expression!(expr, 1.0, x[col_therm(g, h)])
        end
        JuMP.add_to_expression!(expr, 1.0, x[col_deficit(h)])
        eq_rows[eq_power(h)] = JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.EqualTo(rhs_val)))
    end
    isconcretetype(eltype(eq_rows)) || error("eq_rows must have concrete element type")

    obj_const = sum(data.term_water_val[r] * data.v_max[r] for r in 1:R)
    obj_expr = JuMP.AffExpr(obj_const)
    for j in 1:NCOLS
        c = cur_obj[j]
        c != 0.0 && JuMP.add_to_expression!(obj_expr, c, x[j])
    end
    JuMP.set_objective_sense(m, MOI.MIN_SENSE)
    JuMP.set_objective_function(m, obj_expr)

    FlatDynamicJuMPStage{reset_inner,typeof(m),typeof(x),typeof(eq_rows)}(
        m, x, eq_rows, cur_ub, cur_eq_rhs, cur_obj, data, point, 0)
end

function update_flat_stage!(st::FlatDynamicJuMPStage{ResetInner}, point::PointT) where ResetInner
    if ResetInner
        # Detach the non-incremental Clp.jl cache before batch mutations.
        MOI.Utilities.reset_optimizer(JuMP.backend(st.model).optimizer.model)
    end
    d = st.data
    m = st.model
    x = st.x
    if st.synced_cuts < point.ncuts
        for k in (st.synced_cuts + 1):point.ncuts
            expr = JuMP.AffExpr(0.0)
            JuMP.add_to_expression!(expr, 1.0, x[COL_THETA])
            for r in 1:R
                JuMP.add_to_expression!(expr, -d.cut_slope[r, k], x[col_v(r, H)])
            end
            JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.GreaterThan(d.cut_rhs[k])))
        end
        st.synced_cuts = point.ncuts
    end

    eq_rows = st.eq_rows
    cur_ub = st.cur_ub
    cur_eq_rhs = st.cur_eq_rhs
    cur_obj = st.cur_obj
    prev = st.previous
    s, v0p = point.s, point.v0

    if prev.v0 != v0p
        for r in 1:R
            idx = eq_init(r)
            val = v0p[r]
            if !isequal(val, cur_eq_rhs[idx])
                set_normalized_rhs(eq_rows[idx], val)
                cur_eq_rhs[idx] = val
            end
        end
    end
    if prev.s != s
        for r in 1:R, h in 1:H
            c = col_turb(r, h)
            ub = d.turb_max[r] * d.hydro_avail[r, s]
            if !isequal(ub, cur_ub[c])
                set_upper_bound(x[c], ub)
                cur_ub[c] = ub
            end
            ridx = eq_water(r, h)
            rhs = d.inflow[r, h, s]
            if !isequal(rhs, cur_eq_rhs[ridx])
                set_normalized_rhs(eq_rows[ridx], rhs)
                cur_eq_rhs[ridx] = rhs
            end
        end
        for h in 1:H
            ridx = eq_power(h)
            rhs = d.demand[h, s]
            if !isequal(rhs, cur_eq_rhs[ridx])
                set_normalized_rhs(eq_rows[ridx], rhs)
                cur_eq_rhs[ridx] = rhs
            end
        end
        for g in 1:G, h in 1:H
            c = col_therm(g, h)
            cost = d.therm_cost[g] * d.fuel_mult[s]
            if !isequal(cost, cur_obj[c])
                set_objective_coefficient(m, x[c], cost)
                cur_obj[c] = cost
            end
        end
    end
    st.previous = point
    nothing
end

# ---------------------------------------------------------------------------
# 4. Unified stage solve protocol
# ---------------------------------------------------------------------------

struct RMStage{LP}
    lp::LP
end

@inline function solve_stage!(st::RMStage, point::PointT, lam_out::AbstractVector{Float64},
                              v_out::AbstractVector{Float64}; read_dual::Bool=false,
                              read_v::Bool=false, subtract_theta::Bool=false)
    sol = RM.solve(st.lp, point)
    obj = RM.objective_value(sol)
    if read_dual
        for r in 1:R
            @inbounds lam_out[r] = RM.dual(sol, :init_stock, r)
        end
    end
    if read_v
        for r in 1:R
            @inbounds v_out[r] = RM.primal(sol, :v, (r, H))
        end
    end
    subtract_theta ? (obj - RM.primal(sol, :theta)) : obj
end

@inline function solve_stage!(st::DynamicNamedJuMPStage{Guarded}, point::PointT,
                              lam_out::AbstractVector{Float64}, v_out::AbstractVector{Float64};
                              read_dual::Bool=false, read_v::Bool=false,
                              subtract_theta::Bool=false) where Guarded
    Guarded ? update_named_guarded!(st, point) : update_named_idiomatic!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP named failed at $point: $(JuMP.termination_status(st.model))")
    obj = JuMP.objective_value(st.model)
    if read_dual
        for r in 1:R
            @inbounds lam_out[r] = JuMP.dual(st.init_stock[r])
        end
    end
    if read_v
        for r in 1:R
            @inbounds v_out[r] = JuMP.value(st.v[r, H])
        end
    end
    subtract_theta ? (obj - JuMP.value(st.theta)) : obj
end

@inline function solve_stage!(st::FlatDynamicJuMPStage, point::PointT,
                              lam_out::AbstractVector{Float64}, v_out::AbstractVector{Float64};
                              read_dual::Bool=false, read_v::Bool=false,
                              subtract_theta::Bool=false)
    update_flat_stage!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP flat failed at $point: $(JuMP.termination_status(st.model))")
    obj = JuMP.objective_value(st.model)
    if read_dual
        for r in 1:R
            @inbounds lam_out[r] = JuMP.dual(st.eq_rows[eq_init(r)])
        end
    end
    if read_v
        for r in 1:R
            @inbounds v_out[r] = JuMP.value(st.x[col_v(r, H)])
        end
    end
    subtract_theta ? (obj - JuMP.value(st.x[COL_THETA])) : obj
end

# ---------------------------------------------------------------------------
# 5. ThreadTeams parallel jobs, amortized doubling pool, & SDDP runner
# ---------------------------------------------------------------------------

mutable struct ForwardTrainJob{W}
    workers::W                  # Matrix{StageState} (T, nworkers)
    study::SDDPStudy
    iter::Int
    ncuts_prev::Int
    v_trial::Array{Float64,3}   # (R, B, T)
    v_tmp::Matrix{Float64}      # (R, nworkers)
    lam_dummy::Matrix{Float64}  # (R, nworkers)
end

function run_forward_worker!(job::ForwardTrainJob, b::Int, w::Int)
    st_mat = job.workers
    study = job.study
    iter = job.iter
    v_cur = view(job.v_tmp, :, w)
    lam_dummy = view(job.lam_dummy, :, w)
    @inbounds for r in 1:R
        v_cur[r] = study.v_init[r]
    end
    @inbounds for t in 1:T
        s = study.train_scen[iter, b, t]
        nc = t == T ? 0 : job.ncuts_prev
        v0p = ntuple(r -> v_cur[r], R)
        solve_stage!(st_mat[t, w], PointT((s, nc, v0p)), lam_dummy, v_cur;
                     read_dual=false, read_v=true, subtract_theta=false)
        for r in 1:R
            job.v_trial[r, b, t] = v_cur[r]
        end
    end
    nothing
end
@inline (job::ForwardTrainJob)(w::Int) = run_forward_worker!(job, w, w)

mutable struct BackwardStageJob{W}
    workers::W                  # Matrix{StageState} (T, nworkers)
    study::SDDPStudy
    t::Int
    iter::Int
    ncuts_cur::Int
    v_trial::Array{Float64,3}   # (R, B, T)
    lam_acc::Matrix{Float64}    # (R, nworkers)
    lam_tmp::Matrix{Float64}    # (R, nworkers)
    v_dummy::Matrix{Float64}    # (R, nworkers)
end

function run_backward_worker!(job::BackwardStageJob, b::Int, w::Int)
    t = job.t
    study = job.study
    st = job.workers[t, w]
    nc = t == T ? 0 : job.ncuts_cur
    v0p = ntuple(r -> job.v_trial[r, b, t - 1], R)
    lam_acc = view(job.lam_acc, :, w)
    lam_tmp = view(job.lam_tmp, :, w)
    v_dummy = view(job.v_dummy, :, w)
    @inbounds for r in 1:R
        lam_acc[r] = 0.0
    end
    q_sum = 0.0
    weight = 1.0 / S
    @inbounds for s in 1:S
        q_val = solve_stage!(st, PointT((s, nc, v0p)), lam_tmp, v_dummy;
                             read_dual=true, read_v=false, subtract_theta=false)
        q_sum += weight * q_val
        for r in 1:R
            lam_acc[r] += weight * lam_tmp[r]
        end
    end
    slot = (job.iter - 1) * B + b
    target = study.stages[t - 1]
    dot_lv = 0.0
    @inbounds for r in 1:R
        slope = lam_acc[r]
        target.cut_slope[r, slot] = slope
        dot_lv += slope * v0p[r]
    end
    target.cut_rhs[slot] = q_sum - dot_lv
    nothing
end
@inline (job::BackwardStageJob)(w::Int) = run_backward_worker!(job, w, w)

mutable struct LBJob{W}
    workers::W
    study::SDDPStudy
    ncuts_cur::Int
    q_parts::Vector{Float64}
    lam_dummy::Matrix{Float64}
    v_dummy::Matrix{Float64}
end

@inline function (job::LBJob)(s::Int)
    w = size(job.workers, 2) == 1 ? 1 : s
    st = job.workers[1, w]
    job.q_parts[s] = solve_stage!(st, PointT((s, job.ncuts_cur, job.study.v_init)),
                                  view(job.lam_dummy, :, w), view(job.v_dummy, :, w);
                                  read_dual=false, read_v=false, subtract_theta=false)
    nothing
end

mutable struct MCJob{W}
    workers::W
    study::SDDPStudy
    chunks::Vector{UnitRange{Int}}
    ncuts_final::Int
    costs::Vector{Float64}      # (M,)
    v_tmp::Matrix{Float64}      # (R, nworkers)
    lam_dummy::Matrix{Float64}  # (R, nworkers)
end

function run_mc_worker!(job::MCJob, w::Int)
    st_mat = job.workers
    study = job.study
    v_cur = view(job.v_tmp, :, w)
    lam_dummy = view(job.lam_dummy, :, w)
    @inbounds for m in job.chunks[w]
        for r in 1:R
            v_cur[r] = study.v_init[r]
        end
        tot = 0.0
        for t in 1:T
            s = study.mc_scen[m, t]
            nc = t == T ? 0 : job.ncuts_final
            v0p = ntuple(r -> v_cur[r], R)
            tot += solve_stage!(st_mat[t, w], PointT((s, nc, v0p)), lam_dummy, v_cur;
                                read_dual=false, read_v=true, subtract_theta=(t < T))
        end
        job.costs[m] = tot
    end
    nothing
end
@inline (job::MCJob)(w::Int) = run_mc_worker!(job, w)

function make_chunks(nitems::Int, nworkers::Int)
    base, rem = divrem(nitems, nworkers)
    chunks = Vector{UnitRange{Int}}(undef, nworkers)
    pos = 1
    for w in 1:nworkers
        len = base + (w <= rem ? 1 : 0)
        chunks[w] = pos:(pos + len - 1)
        pos += len
    end
    chunks
end

clp_optimizer() = JuMP.optimizer_with_attributes(Clp.Optimizer, CLP_WARM_OPTIONS...)

@inline is_rm_variant(v::Symbol) =
    v === :rm_highs_pool || v === :rm_highs_doubling ||
    v === :rm_clp_pool || v === :rm_clp_doubling

@inline is_doubling_variant(v::Symbol) =
    v === :rm_highs_doubling || v === :rm_clp_doubling

@inline function make_rm_backend(variant::Symbol)
    if variant === :rm_highs_pool || variant === :rm_highs_doubling
        return HiGHSBackend(; (Symbol(k) => v for (k, v) in HIGHS_OPTIONS)...)
    else
        return ClpBackend()
    end
end

function build_rm_stage_row(variant::Symbol, sd::StageData, p_sync::PointT, nworkers::Int;
                            safe_mode::Bool=false)
    base = LinearProblem(ConstData(SDDPStage(sd), sd), p_sync;
                         backend=make_rm_backend(variant), safe_mode=safe_mode)
    RM.solve(base, p_sync)
    row = Vector{RMStage{typeof(base)}}(undef, nworkers)
    row[1] = RMStage(base)
    for w in 2:nworkers
        cloned = similar(base)
        RM.solve(cloned, p_sync)
        row[w] = RMStage(cloned)
    end
    row
end

function build_stage_matrix(variant::Symbol, study::SDDPStudy, nworkers::Int; safe_mode::Bool=false)
    p0 = PointT((1, 0, study.v_init))
    if is_rm_variant(variant)
        rows = [build_rm_stage_row(variant, study.stages[t], p0, nworkers; safe_mode=safe_mode) for t in 1:T]
        mat = Matrix{eltype(rows[1])}(undef, T, nworkers)
        for t in 1:T, w in 1:nworkers
            mat[t, w] = rows[t][w]
        end
        return mat
    elseif variant === :jump_highs_dynamic_idiomatic
        first_st = build_jump_named_stage(study.stages[1], p0, HiGHS.Optimizer; guarded=false)
        mat = Matrix{typeof(first_st)}(undef, T, nworkers)
        for t in 1:T, w in 1:nworkers
            mat[t, w] = (t == 1 && w == 1) ? first_st :
                build_jump_named_stage(study.stages[t], p0, HiGHS.Optimizer; guarded=false)
        end
        return mat
    elseif variant === :jump_highs_dynamic_guarded
        first_st = build_jump_named_stage(study.stages[1], p0, HiGHS.Optimizer; guarded=true)
        mat = Matrix{typeof(first_st)}(undef, T, nworkers)
        for t in 1:T, w in 1:nworkers
            mat[t, w] = (t == 1 && w == 1) ? first_st :
                build_jump_named_stage(study.stages[t], p0, HiGHS.Optimizer; guarded=true)
        end
        return mat
    elseif variant === :jump_highs_flat_direct
        first_st = build_jump_flat_stage(study.stages[1], p0, HiGHS.Optimizer; reset_inner=false, direct=true)
        mat = Matrix{typeof(first_st)}(undef, T, nworkers)
        for t in 1:T, w in 1:nworkers
            mat[t, w] = (t == 1 && w == 1) ? first_st :
                build_jump_flat_stage(study.stages[t], p0, HiGHS.Optimizer; reset_inner=false, direct=true)
        end
        return mat
    elseif variant === :jump_clp_dynamic || variant === :jump_clp_reset_inner
        opt = clp_optimizer()
        reset_inner = (variant === :jump_clp_reset_inner)
        first_st = build_jump_flat_stage(study.stages[1], p0, opt; reset_inner=reset_inner, direct=false)
        mat = Matrix{typeof(first_st)}(undef, T, nworkers)
        for t in 1:T, w in 1:nworkers
            mat[t, w] = (t == 1 && w == 1) ? first_st :
                build_jump_flat_stage(study.stages[t], p0, opt; reset_inner=reset_inner, direct=false)
        end
        return mat
    end
    error("Unknown variant: $variant")
end

mutable struct SDDPRunner{W}
    variant::Symbol
    nworkers::Int
    safe_mode::Bool
    study::SDDPStudy
    workers::W
    fjob::ForwardTrainJob{W}
    bjob::BackwardStageJob{W}
    lbjob::LBJob{W}
    mcjob::MCJob{W}
    z_lb::Vector{Float64}
    safe_missed::Int
    safe_unnecessary::Int
end

function build_runner(variant::Symbol, nworkers::Int; safe_mode::Bool=false)
    init_cap = is_doubling_variant(variant) ? K_INIT : K_MAX
    study = make_sddp_study(; init_cap=init_cap)
    workers = build_stage_matrix(variant, study, nworkers; safe_mode=safe_mode)
    isconcretetype(eltype(workers)) || error("workers matrix for $variant must have concrete eltype")
    v_trial = zeros(Float64, R, B, T)
    fjob = ForwardTrainJob(workers, study, 1, 0, v_trial, zeros(R, nworkers), zeros(R, nworkers))
    bjob = BackwardStageJob(workers, study, T, 1, 0, v_trial, zeros(R, nworkers), zeros(R, nworkers), zeros(R, nworkers))
    lbjob = LBJob(workers, study, 0, zeros(S), zeros(R, nworkers), zeros(R, nworkers))
    mcjob = MCJob(workers, study, make_chunks(M, nworkers), K_MAX, zeros(M), zeros(R, nworkers), zeros(R, nworkers))
    SDDPRunner(variant, nworkers, safe_mode, study, workers, fjob, bjob, lbjob, mcjob, zeros(N_ITER), 0, 0)
end

function collect_safe_reports!(runner::SDDPRunner, stages_range=1:T)
    runner.safe_mode || return nothing
    for t in stages_range, w in 1:runner.nworkers
        rep = update_report(runner.workers[t, w].lp)
        runner.safe_missed += sum(c -> c.missed, rep; init=0)
        runner.safe_unnecessary += sum(c -> c.unnecessary, rep; init=0)
    end
    nothing
end

# Amortized doubling (64 -> 128 -> 256 -> 512) without Julia recompilation:
# only called 3 times across 64 iterations (iterations 9, 17, 33).
function ensure_stage_capacity!(runner::SDDPRunner, nc_prev::Int, nc_cur::Int)
    is_doubling_variant(runner.variant) || return nothing
    cur_cap = runner.study.stages[1].cap
    nc_cur <= cur_cap && return nothing
    new_cap = cur_cap
    while new_cap < nc_cur
        new_cap *= 2
    end
    collect_safe_reports!(runner, 1:(T - 1))
    p_sync = PointT((1, nc_prev, runner.study.v_init))
    for t in 1:(T - 1)
        new_sd = grow_stage_data(runner.study.stages[t], new_cap, nc_prev)
        runner.study.stages[t] = new_sd
        row = build_rm_stage_row(runner.variant, new_sd, p_sync, runner.nworkers;
                                 safe_mode=runner.safe_mode)
        for w in 1:runner.nworkers
            runner.workers[t, w] = row[w]
        end
    end
    nothing
end

function reset_runner!(runner::SDDPRunner)
    runner.safe_missed = 0
    runner.safe_unnecessary = 0
    if is_doubling_variant(runner.variant)
        p0 = PointT((1, 0, runner.study.v_init))
        for t in 1:(T - 1)
            new_sd = grow_stage_data(runner.study.stages[t], K_INIT, 0)
            runner.study.stages[t] = new_sd
            row = build_rm_stage_row(runner.variant, new_sd, p0, runner.nworkers;
                                     safe_mode=runner.safe_mode)
            for w in 1:runner.nworkers
                runner.workers[t, w] = row[w]
            end
        end
        for w in 1:runner.nworkers
            lp = runner.workers[T, w].lp
            RM.rebuild!(lp; parameters=p0)
            RM.solve(lp, p0)
        end
    elseif is_rm_variant(runner.variant)
        reset_cuts!(runner.study)
        p0 = PointT((1, 0, runner.study.v_init))
        for t in 1:T, w in 1:runner.nworkers
            lp = runner.workers[t, w].lp
            RM.rebuild!(lp; parameters=p0)
            RM.solve(lp, p0)
        end
    else
        reset_cuts!(runner.study)
        workers = build_stage_matrix(runner.variant, runner.study, runner.nworkers)
        runner.workers = workers
        runner.fjob = ForwardTrainJob(workers, runner.study, 1, 0, runner.fjob.v_trial, runner.fjob.v_tmp, runner.fjob.lam_dummy)
        runner.bjob = BackwardStageJob(workers, runner.study, T, 1, 0, runner.bjob.v_trial, runner.bjob.lam_acc, runner.bjob.lam_tmp, runner.bjob.v_dummy)
        runner.lbjob = LBJob(workers, runner.study, 0, runner.lbjob.q_parts, runner.lbjob.lam_dummy, runner.lbjob.v_dummy)
        runner.mcjob = MCJob(workers, runner.study, runner.mcjob.chunks, K_MAX, runner.mcjob.costs, runner.mcjob.v_tmp, runner.mcjob.lam_dummy)
    end
    nothing
end

function run_sddp!(runner::SDDPRunner; n_iter::Int=N_ITER, run_mc::Bool=true)
    nw = runner.nworkers
    fjob = runner.fjob
    bjob = runner.bjob
    lbjob = runner.lbjob
    mcjob = runner.mcjob

    for iter in 1:n_iter
        nc_prev = (iter - 1) * B
        nc_cur = iter * B

        # 1. Forward pass: B = 8 trajectories x T = 12 stages = 96 LPs
        fjob.iter = iter
        fjob.ncuts_prev = nc_prev
        if nw == 1
            for b in 1:B
                run_forward_worker!(fjob, b, 1)
            end
        else
            ThreadTeams.foreach_chunk(fjob, nw, nw)
        end

        # 2. Grow doubling cut pools on iterations 9, 17, 33 before writing new cuts
        ensure_stage_capacity!(runner, nc_prev, nc_cur)

        # 3. Backward pass: t = T:-1:2, B = 8 trial states x S = 4 scenarios = 352 LPs
        bjob.iter = iter
        bjob.ncuts_cur = nc_cur
        for t in T:-1:2
            bjob.t = t
            if nw == 1
                for b in 1:B
                    run_backward_worker!(bjob, b, 1)
                end
            else
                ThreadTeams.foreach_chunk(bjob, nw, nw)
            end
        end

        # 4. Exact stage-1 lower bound at v_init: S = 4 LPs
        lbjob.ncuts_cur = nc_cur
        if nw == 1
            for s in 1:S
                lbjob(s)
            end
        else
            ThreadTeams.foreach_chunk(lbjob, S, S)
        end
        runner.z_lb[iter] = sum(lbjob.q_parts) / S
    end

    # 5. Out-of-sample Monte-Carlo evaluation: M = 64 trajectories x T = 12 = 768 LPs
    if run_mc
        mcjob.ncuts_final = n_iter * B
        if nw == 1
            mcjob(1)
        else
            ThreadTeams.foreach_chunk(mcjob, nw, nw)
        end
        mc_mean = mean(mcjob.costs)
        mc_se = std(mcjob.costs) / sqrt(M)
        return (z_lb1=runner.z_lb[1], z_lb_end=runner.z_lb[n_iter], z_ub=mc_mean, mc_se=mc_se)
    else
        return (z_lb1=runner.z_lb[1], z_lb_end=runner.z_lb[n_iter], z_ub=NaN, mc_se=NaN)
    end
end

# ---------------------------------------------------------------------------
# 6. Safe-mode verification & Benchmark Campaign
# ---------------------------------------------------------------------------

function verify_safe_mode()
    # Test both fixed pool (4 iters) and doubling pool (10 iters, crossing 64 -> 128 at iter 9).
    results = NamedTuple[]
    for (v, n_it) in ((:rm_highs_pool, 4), (:rm_highs_doubling, 10))
        runner = build_runner(v, 1; safe_mode=true)
        res = run_sddp!(runner; n_iter=n_it, run_mc=true)
        collect_safe_reports!(runner, 1:T)
        runner.safe_missed == 0 ||
            error("safe_mode detected $(runner.safe_missed) missed updates on $v!")
        push!(results, (variant=v, n_iter=n_it, missed=runner.safe_missed,
                        unnecessary=runner.safe_unnecessary, z_lb=res.z_lb_end, z_ub=res.z_ub))
    end
    results
end

function parse_variants(spec::AbstractString)
    spec == "all" && return ALL_VARIANTS
    spec == "fast" && return FAST_VARIANTS
    spec == "clp_jump" && return CLP_JUMP_VARIANTS
    Tuple(Symbol(strip(s)) for s in split(spec, ",") if !isempty(strip(s)))
end

function run_campaign(; passes_fast::Int=5, passes_clp::Int=3,
                      variant_spec::AbstractString="all",
                      thread_counts::Tuple{Vararg{Int}}=Threads.nthreads() >= 8 ? (1, 8) : (1,),
                      output_path::Union{Nothing,AbstractString}=nothing)
    max_t = maximum(thread_counts)
    Threads.nthreads() >= max_t ||
        error("Requested threads=$thread_counts but Julia has $(Threads.nthreads()) threads; start with -t $max_t")

    println("Mode: $(execution_mode()), Julia $(VERSION), threads=$(Threads.nthreads()), TeamWorkers=$(ThreadTeams.nworkers())")
    println("Problem: R=$R (2x3 cascade), G=$G, H=$H, T=$T, S=$S, N_ITER=$N_ITER x B=$B -> K_MAX=$K_MAX cuts/stage, M=$M MC")
    println("LPs per full run: train=$TRAIN_LPS + mc=$MC_LPS = $TOTAL_LPS")
    flush(stdout)

    safe_checks = verify_safe_mode()
    for sc in safe_checks
        println("Safe mode ($(sc.variant), N_ITER=$(sc.n_iter)): missed=$(sc.missed), unnecessary=$(sc.unnecessary)")
    end
    flush(stdout)

    variants = parse_variants(variant_spec)
    configs = NamedTuple[]
    for nw in thread_counts, v in variants
        p = v in CLP_JUMP_VARIANTS ? passes_clp : passes_fast
        push!(configs, (variant=v, nworkers=nw, runner=build_runner(v, nw), passes=p))
    end

    # Warmup & numerical parity verification (Z_LB[1], Z_LB[64], Z_UB)
    ref = nothing
    parity = Dict{String,Any}[]
    for cfg in configs
        res = run_sddp!(cfg.runner)
        for i in 2:N_ITER
            cfg.runner.z_lb[i] >= cfg.runner.z_lb[i - 1] - 1e-4 ||
                error("Non-monotone Z_LB on $(cfg.variant) at iter $i: $(cfg.runner.z_lb[i-1]) -> $(cfg.runner.z_lb[i])")
        end
        if ref === nothing
            ref = res
        else
            isapprox(res.z_lb1, ref.z_lb1; rtol=1e-6) ||
                error("Z_LB[1] mismatch on $(cfg.variant) ($(cfg.nworkers)T): $(res.z_lb1) vs $(ref.z_lb1)")
            isapprox(res.z_lb_end, ref.z_lb_end; rtol=1e-6) ||
                error("Z_LB[64] mismatch on $(cfg.variant) ($(cfg.nworkers)T): $(res.z_lb_end) vs $(ref.z_lb_end)")
            isapprox(res.z_ub, ref.z_ub; rtol=1e-6) ||
                error("Z_UB mismatch on $(cfg.variant) ($(cfg.nworkers)T): $(res.z_ub) vs $(ref.z_ub)")
        end
        push!(parity, Dict(
            "variant" => String(cfg.variant),
            "threads" => cfg.nworkers,
            "z_lb1" => res.z_lb1,
            "z_lb64" => res.z_lb_end,
            "z_ub" => res.z_ub,
            "mc_se" => res.mc_se,
            "rel_diff_lb1" => abs(res.z_lb1 - ref.z_lb1) / abs(ref.z_lb1),
            "rel_diff_lb64" => abs(res.z_lb_end - ref.z_lb_end) / abs(ref.z_lb_end),
            "rel_diff_ub" => abs(res.z_ub - ref.z_ub) / abs(ref.z_ub),
        ))
        @printf("Validated %-28s (%dT): Z_LB[1]=%.2f -> Z_LB[64]=%.2f  Z_UB=%.2f +/- %.2f\n",
                String(cfg.variant), cfg.nworkers, res.z_lb1, res.z_lb_end, res.z_ub, 1.96 * res.mc_se)
        flush(stdout)
    end

    # Timed passes in rotating configuration order
    max_p = maximum(c.passes for c in configs)
    nconfigs = length(configs)
    samples = [Dict{String,Any}[] for _ in 1:nconfigs]
    for trial in 1:max_p
        for offset in 1:nconfigs
            idx = mod1(offset + trial - 1, nconfigs)
            cfg = configs[idx]
            trial <= cfg.passes || continue
            reset_runner!(cfg.runner)
            GC.gc()
            t = @timed run_sddp!(cfg.runner)
            res = t.value
            isapprox(res.z_lb1, ref.z_lb1; rtol=1e-6) || error("Unstable Z_LB[1] on $(cfg.variant)")
            isapprox(res.z_lb_end, ref.z_lb_end; rtol=1e-6) || error("Unstable Z_LB[64] on $(cfg.variant)")
            isapprox(res.z_ub, ref.z_ub; rtol=1e-6) || error("Unstable Z_UB on $(cfg.variant)")
            push!(samples[idx], Dict(
                "trial" => trial,
                "seconds" => t.time,
                "us_per_lp" => 1e6 * t.time / TOTAL_LPS,
                "julia_bytes" => t.bytes,
                "gc_seconds" => t.gctime,
            ))
        end
        println("Trial $trial/$max_p completed.")
        flush(stdout)
    end

    measurements = Dict{String,Any}[]
    for (idx, cfg) in enumerate(configs)
        s_list = samples[idx]
        med_sec = median(x["seconds"] for x in s_list)
        med_bytes = median(x["julia_bytes"] for x in s_list)
        push!(measurements, Dict{String,Any}(
            "variant" => String(cfg.variant),
            "threads" => cfg.nworkers,
            "passes" => length(s_list),
            "median_seconds" => med_sec,
            "median_us_per_lp" => 1e6 * med_sec / TOTAL_LPS,
            "median_timed_bytes" => Int(round(med_bytes)),
            "samples" => s_list,
        ))
    end

    report = Dict{String,Any}(
        "metadata" => Dict(
            "utc" => string(Dates.now(Dates.UTC)),
            "julia_version" => string(VERSION),
            "cpu" => Sys.cpu_info()[1].model,
            "execution_mode" => String(execution_mode()),
            "R" => R, "G" => G, "H" => H, "T" => T, "S" => S,
            "N_ITER" => N_ITER, "B" => B, "K_INIT" => K_INIT, "K_MAX" => K_MAX, "M" => M,
            "ncols" => NCOLS, "nbase_rows" => NBASE_ROWS,
            "train_lps" => TRAIN_LPS, "mc_lps" => MC_LPS, "total_lps" => TOTAL_LPS,
        ),
        "safe_mode" => [Dict("variant" => String(sc.variant), "n_iter" => sc.n_iter,
                             "missed" => sc.missed, "unnecessary" => sc.unnecessary) for sc in safe_checks],
        "convergence" => Dict(
            "z_lb1" => ref.z_lb1,
            "z_lb64" => ref.z_lb_end,
            "z_ub" => ref.z_ub,
            "mc_se" => ref.mc_se,
        ),
        "parity" => parity,
        "measurements" => measurements,
    )

    if output_path !== nothing
        mkpath(dirname(abspath(output_path)))
        open(output_path, "w") do io
            TOML.print(io, report; sorted=true)
        end
    end

    println("\n=== SDDP Benchmark Summary ($TOTAL_LPS LPs: $N_ITER iters x $B paths -> $K_MAX cuts/stage + $M MC) ===")
    @printf("Convergence: Z_LB[1]=%.2f -> Z_LB[64]=%.2f | Z_UB=%.2f +/- %.2f (95%% CI)\n",
            ref.z_lb1, ref.z_lb_end, ref.z_ub, 1.96 * ref.mc_se)
    has_1t = 1 in thread_counts
    has_8t = 8 in thread_counts
    if has_1t && has_8t
        println("\nVariant                      |  1T (s)  | 1T us/LP |  8T (s)  | 8T us/LP | 1T->8T | 1T allocs (B) | 8T allocs (B)")
        println("-----------------------------+----------+----------+----------+----------+--------+---------------+--------------")
        for v in variants
            m1 = only(filter(x -> x["variant"] == String(v) && x["threads"] == 1, measurements))
            m8 = only(filter(x -> x["variant"] == String(v) && x["threads"] == 8, measurements))
            sp = m1["median_seconds"] / m8["median_seconds"]
            @printf("%-28s | %8.3f | %8.2f | %8.3f | %8.2f | %5.2fx | %13d | %12d\n",
                    String(v), m1["median_seconds"], m1["median_us_per_lp"],
                    m8["median_seconds"], m8["median_us_per_lp"], sp,
                    m1["median_timed_bytes"], m8["median_timed_bytes"])
        end
    else
        println("\nVariant                      | Threads |  Time (s) |   us/LP |  Allocs (B)")
        println("-----------------------------+---------+-----------+---------+-------------")
        for nw in thread_counts, v in variants
            m = only(filter(x -> x["variant"] == String(v) && x["threads"] == nw, measurements))
            @printf("%-28s | %7d | %9.3f | %7.2f | %12d\n",
                    String(v), nw, m["median_seconds"], m["median_us_per_lp"], m["median_timed_bytes"])
        end
    end
    output_path === nothing || println("\nSaved TOML: ", abspath(output_path))
    report
end

function main(args=ARGS)
    pos = String[]
    quick = false
    output_path = nothing
    variant_spec = "all"
    thread_counts = Threads.nthreads() >= 8 ? (1, 8) : (1,)
    for arg in args
        if arg == "--quick"
            quick = true
        elseif startswith(arg, "--output=")
            output_path = String(split(arg, "="; limit=2)[2])
        elseif startswith(arg, "--variants=")
            variant_spec = String(split(arg, "="; limit=2)[2])
        elseif startswith(arg, "--threads=")
            ts = split(split(arg, "="; limit=2)[2], ",")
            thread_counts = Tuple(parse(Int, strip(x)) for x in ts if !isempty(strip(x)))
        else
            push!(pos, arg)
        end
    end
    passes_fast = quick ? 1 : (length(pos) >= 1 ? parse(Int, pos[1]) : 5)
    passes_clp = quick ? 1 : (length(pos) >= 2 ? parse(Int, pos[2]) : 3)
    run_campaign(; passes_fast=passes_fast, passes_clp=passes_clp,
                 variant_spec=variant_spec, thread_counts=thread_counts,
                 output_path=output_path)
end

end # module SDDPBenchmark

if abspath(PROGRAM_FILE) == @__FILE__
    SDDPBenchmark.main()
end
