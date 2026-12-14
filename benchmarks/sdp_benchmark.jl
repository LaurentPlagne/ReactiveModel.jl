"""
Self-contained hydro-thermal Stochastic Dynamic Programming (SDP) benchmark
comparing ReactiveModel (`HiGHSBackend` and `ClpBackend`, in `trim_safe` mode)
against three progressive JuMP update patterns (idiomatic, block-guarded,
flat-buffer diff) across HiGHS and Clp in both 1T and 8T (`ThreadTeams`).

    julia --startup-file=no --project=benchmarks -t 8 \\
        benchmarks/sdp_benchmark.jl [output.toml] [passes=7] [--modes]

Pass --modes in a default dev environment for the one-thread HiGHS
comparison (both RM modes and three JuMP update policies).

Dimensions (fixed):
- R = 3 reservoirs in cascade (r = 1 -> 2 -> 3)
- G = 4 thermal generators of increasing cost
- H = 24 hours per weekly stage
- T = 12 weekly stages
- K = 27 Bellman grid states (3^3) per stage
- S = 8 equiprobable stochastic scenarios per stage
- M = 64 deterministic Monte-Carlo forward trajectories
Total LPs per complete SDP resolution: 12 * 27 * 8 + 12 * 64 = 2592 + 768 = 3360 LPs.
"""
module SDPBenchmark

import ReactiveModel
import ReactiveModel as RM
using ReactiveModel: @model, ConstData, LinearProblem, HiGHSBackend, ClpBackend,
                     execution_mode, update_report
import JuMP
using JuMP: @variable, @constraint, @objective, optimize!,
            set_normalized_rhs, set_normalized_coefficient, set_upper_bound,
            set_objective_coefficient
import HiGHS
import Clp
import MathOptInterface as MOI
import ThreadTeams
using Statistics: mean, median
using Printf: @printf
using Dates
using TOML

const R = 3
const G = 4
const H = 24
const T = 12
const S = 8
const K = 27
const M = 64
const TOTAL_LPS = T * K * S + T * M
const NCOLS = R + 3 * R * H + G * H + H + 1      # 340
const NEQ_ROWS = R + R * H + H                    # 99
const NROWS = NEQ_ROWS + K                        # 126
const MID_GRID_IDX = 14                           # (0.50, 0.50, 0.50)

const PointT = NamedTuple{(:t, :s, :v0),Tuple{Int,Int,NTuple{R,Float64}}}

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

const VARIANTS = (
    :rm_highs,
    :jump_highs_idiomatic,
    :jump_highs_guarded,
    :jump_highs_flat,
    :rm_clp,
    :jump_clp_idiomatic,
    :jump_clp_flat,
    :jump_clp_reset_inner,
)

# ---------------------------------------------------------------------------
# 1. Self-contained deterministic hydro-thermal SDP data (~25 lines of math)
# ---------------------------------------------------------------------------

struct SDPData
    v_min::NTuple{R,Float64}
    v_max::NTuple{R,Float64}
    v_init::NTuple{R,Float64}
    turb_max::NTuple{R,Float64}
    hydro_prod::NTuple{R,Float64}
    therm_max::NTuple{G,Float64}
    therm_cost::NTuple{G,Float64}
    deficit_cost::Float64
    spill_cost::Float64
    inflow::Array{Float64,4}       # (R, H, T, S)
    demand::Array{Float64,3}       # (H, T, S)
    hydro_avail::Array{Float64,3}  # (R, T, S)
    therm_avail::Matrix{Float64}   # (G, T)
    fuel_mult::Matrix{Float64}     # (T, S)
    grid_stocks::Matrix{Float64}   # (R, K)
    cut_slope::Array{Float64,3}    # (R, K, T + 1)
    cut_rhs::Matrix{Float64}       # (K, T + 1)
    mc_scen::Matrix{Int}           # (M, T)
end

function make_sdp_data()
    v_min = (10.0, 15.0, 20.0)
    v_max = (90.0, 120.0, 150.0)
    v_init = ntuple(r -> 0.5 * (v_min[r] + v_max[r]), R)
    turb_max = (1.6, 2.2, 2.8)
    hydro_prod = (240.0, 200.0, 170.0)
    therm_max = (400.0, 350.0, 300.0, 300.0)
    therm_cost = (28.0, 48.0, 75.0, 115.0)
    deficit_cost = 500.0
    spill_cost = 0.05

    base_inf = (0.75, 0.55, 0.45)
    inflow = [
        base_inf[r] *
        (1.0 + 0.30 * sin(2π * (t - 1) / T + 0.5 * r)) *
        (1.0 + 0.35 * cos(0.75 * s + 0.35 * t + 0.6 * r)) *
        (1.0 + 0.08 * sin(2π * h / H))
        for r in 1:R, h in 1:H, t in 1:T, s in 1:S
    ]
    demand = [
        (1450.0 + 220.0 * cos(2π * (t - 2) / T)) *
        (1.0 + 0.16 * sin(2π * (h - 7) / H) - 0.10 * cos(4π * (h - 2) / H)) *
        (1.0 + 0.12 * sin(0.9 * s + 0.5 * t))
        for h in 1:H, t in 1:T, s in 1:S
    ]
    hydro_avail = [0.86 + 0.14 * sin(0.65 * t + 1.1 * s + 0.8 * r) for r in 1:R, t in 1:T, s in 1:S]
    therm_avail = [0.88 + 0.12 * cos(0.55 * t + 1.3 * g) for g in 1:G, t in 1:T]
    fuel_mult = [1.0 + 0.18 * cos(0.5 * t + 0.9 * s) for t in 1:T, s in 1:S]

    fracs = (0.15, 0.50, 0.85)
    grid_stocks = Matrix{Float64}(undef, R, K)
    idx = 0
    for i3 in 1:3, i2 in 1:3, i1 in 1:3
        idx += 1
        grid_stocks[1, idx] = v_min[1] + fracs[i1] * (v_max[1] - v_min[1])
        grid_stocks[2, idx] = v_min[2] + fracs[i2] * (v_max[2] - v_min[2])
        grid_stocks[3, idx] = v_min[3] + fracs[i3] * (v_max[3] - v_min[3])
    end

    # Terminal convex water-value tangents stored once in [:, T + 1] (never mutated).
    cut_slope = zeros(Float64, R, K, T + 1)
    cut_rhs = zeros(Float64, K, T + 1)
    alpha = (32000.0, 22000.0, 12000.0)
    beta = (8000.0, 6000.0, 4000.0)
    for k in 1:K
        q_val = 0.0
        dot_sv = 0.0
        for r in 1:R
            span = v_max[r] - v_min[r]
            shortfall = v_max[r] - grid_stocks[r, k]
            q_val += alpha[r] * shortfall + 0.5 * beta[r] * (shortfall^2) / span
            slope = -alpha[r] - beta[r] * shortfall / span
            cut_slope[r, k, T + 1] = slope
            dot_sv += slope * grid_stocks[r, k]
        end
        cut_rhs[k, T + 1] = q_val - dot_sv
    end

    mc_scen = [mod1(1 + mod(m * 7 + t * 5 + div(m * t, 3), S), S) for m in 1:M, t in 1:T]
    SDPData(
        v_min, v_max, v_init, turb_max, hydro_prod, therm_max, therm_cost,
        deficit_cost, spill_cost, inflow, demand, hydro_avail, therm_avail,
        fuel_mult, grid_stocks, cut_slope, cut_rhs, mc_scen,
    )
end

@inline grid_v0(data::SDPData, k::Int) =
    (data.grid_stocks[1, k], data.grid_stocks[2, k], data.grid_stocks[3, k])

# ---------------------------------------------------------------------------
# 2. ReactiveModel formulation (shared identically by HiGHSBackend & ClpBackend)
# ---------------------------------------------------------------------------

@model HydroThermalSDP(data, point) begin
    @variable v0[r in 1:R] in [-Inf, Inf]
    @variable v[r in 1:R, h in 1:H] in [data.v_min[r], data.v_max[r]]
    @variable turb[r in 1:R, h in 1:H] in [0.0, data.turb_max[r] * data.hydro_avail[r, point.t, point.s]]
    @variable spill[r in 1:R, h in 1:H] in [0.0, Inf]
    @variable therm[g in 1:G, h in 1:H] in [0.0, data.therm_max[g] * data.therm_avail[g, point.t]]
    @variable deficit[h in 1:H] in [0.0, Inf]
    @variable theta in [0.0, Inf]

    @constraint init_stock[r in 1:R] v0[r] == point.v0[r]

    @constraint water_bal[r in 1:R, h in 1:H] begin
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) +
        turb[r, h] + spill[r, h] -
        (r > 1 ? turb[r - 1, h] + spill[r - 1, h] : 0.0) ==
        data.inflow[r, h, point.t, point.s]
    end

    @constraint power_bal[h in 1:H] begin
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) +
        sum(therm[g, h] for g in 1:G) +
        deficit[h] == data.demand[h, point.t, point.s]
    end

    @constraint bellman[k in 1:K] begin
        theta - sum(data.cut_slope[r, k, point.t + 1] * v[r, H] for r in 1:R) >=
        data.cut_rhs[k, point.t + 1]
    end

    @objective Min begin
        sum(data.therm_cost[g] * data.fuel_mult[point.t, point.s] * therm[g, h] for g in 1:G, h in 1:H) +
        sum(data.deficit_cost * deficit[h] for h in 1:H) +
        sum(data.spill_cost * spill[r, h] for r in 1:R, h in 1:H) +
        theta
    end
end

# ---------------------------------------------------------------------------
# 3. JuMP Stage 1 (idiomatic) & Stage 2 (manual block guards)
# ---------------------------------------------------------------------------

function apply_highs_options!(m::JuMP.Model)
    for (name, val) in HIGHS_OPTIONS
        JuMP.set_optimizer_attribute(m, name, val)
    end
    nothing
end

struct NamedJuMPState{Guarded,M<:JuMP.Model,V1,V2,VT,C0,C1,C2,C3}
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
    bellman::C3
    data::SDPData
    previous::Base.RefValue{PointT}
end

function build_jump_named(data::SDPData, point::PointT, optimizer; guarded::Bool)
    m = JuMP.Model(optimizer)
    JuMP.set_silent(m)
    optimizer === HiGHS.Optimizer && apply_highs_options!(m)

    @variable(m, v0[r in 1:R])
    @variable(m, data.v_min[r] <= v[r in 1:R, h in 1:H] <= data.v_max[r])
    @variable(m, 0.0 <= turb[r in 1:R, h in 1:H] <= data.turb_max[r] * data.hydro_avail[r, point.t, point.s])
    @variable(m, spill[r in 1:R, h in 1:H] >= 0.0)
    @variable(m, 0.0 <= therm[g in 1:G, h in 1:H] <= data.therm_max[g] * data.therm_avail[g, point.t])
    @variable(m, deficit[h in 1:H] >= 0.0)
    @variable(m, theta >= 0.0)

    @constraint(m, init_stock[r in 1:R], v0[r] == point.v0[r])
    @constraint(m, water_bal[r in 1:R, h in 1:H],
        v[r, h] - (h == 1 ? v0[r] : v[r, h - 1]) + turb[r, h] + spill[r, h] -
        (r > 1 ? turb[r - 1, h] + spill[r - 1, h] : 0.0) == data.inflow[r, h, point.t, point.s])
    @constraint(m, power_bal[h in 1:H],
        sum(data.hydro_prod[r] * turb[r, h] for r in 1:R) + sum(therm[g, h] for g in 1:G) +
        deficit[h] == data.demand[h, point.t, point.s])
    @constraint(m, bellman[k in 1:K],
        theta - sum(data.cut_slope[r, k, point.t + 1] * v[r, H] for r in 1:R) >= data.cut_rhs[k, point.t + 1])

    @objective(m, Min,
        sum(data.therm_cost[g] * data.fuel_mult[point.t, point.s] * therm[g, h] for g in 1:G, h in 1:H) +
        sum(data.deficit_cost * deficit[h] for h in 1:H) +
        sum(data.spill_cost * spill[r, h] for r in 1:R, h in 1:H) + theta)

    NamedJuMPState{guarded,typeof(m),typeof(v0),typeof(v),typeof(theta),
                   typeof(init_stock),typeof(power_bal),typeof(water_bal),typeof(bellman)}(
        m, v0, v, turb, spill, therm, deficit, theta, init_stock, water_bal, power_bal, bellman, data, Ref(point))
end

# Stage 1: Idiomatic unconditional update (SDDP.parameterize style)
function update_jump_idiomatic!(st::NamedJuMPState{false}, point::PointT)
    d = st.data
    m = st.model
    t, s, v0p = point.t, point.s, point.v0
    for r in 1:R
        set_normalized_rhs(st.init_stock[r], v0p[r])
    end
    for r in 1:R, h in 1:H
        set_upper_bound(st.turb[r, h], d.turb_max[r] * d.hydro_avail[r, t, s])
        set_normalized_rhs(st.water_bal[r, h], d.inflow[r, h, t, s])
    end
    for h in 1:H
        set_normalized_rhs(st.power_bal[h], d.demand[h, t, s])
    end
    for g in 1:G, h in 1:H
        set_upper_bound(st.therm[g, h], d.therm_max[g] * d.therm_avail[g, t])
        set_objective_coefficient(m, st.therm[g, h], d.therm_cost[g] * d.fuel_mult[t, s])
    end
    for k in 1:K
        set_normalized_rhs(st.bellman[k], d.cut_rhs[k, t + 1])
        for r in 1:R
            set_normalized_coefficient(st.bellman[k], st.v[r, H], -d.cut_slope[r, k, t + 1])
        end
    end
    st.previous[] = point
    nothing
end

# Stage 2: Manual block guards around named references
function update_jump_guarded!(st::NamedJuMPState{true}, point::PointT)
    d = st.data
    m = st.model
    prev = st.previous[]
    t, s, v0p = point.t, point.s, point.v0
    if prev.v0 != v0p
        for r in 1:R
            set_normalized_rhs(st.init_stock[r], v0p[r])
        end
    end
    if prev.t != t
        for g in 1:G, h in 1:H
            set_upper_bound(st.therm[g, h], d.therm_max[g] * d.therm_avail[g, t])
        end
        for k in 1:K
            set_normalized_rhs(st.bellman[k], d.cut_rhs[k, t + 1])
            for r in 1:R
                set_normalized_coefficient(st.bellman[k], st.v[r, H], -d.cut_slope[r, k, t + 1])
            end
        end
    end
    if (prev.t, prev.s) != (t, s)
        for r in 1:R, h in 1:H
            set_upper_bound(st.turb[r, h], d.turb_max[r] * d.hydro_avail[r, t, s])
            set_normalized_rhs(st.water_bal[r, h], d.inflow[r, h, t, s])
        end
        for h in 1:H
            set_normalized_rhs(st.power_bal[h], d.demand[h, t, s])
        end
        for g in 1:G, h in 1:H
            set_objective_coefficient(m, st.therm[g, h], d.therm_cost[g] * d.fuel_mult[t, s])
        end
    end
    st.previous[] = point
    nothing
end

# ---------------------------------------------------------------------------
# 4. JuMP Stage 3: Flat buffers + elementwise diff (+ direct_model / reset)
# ---------------------------------------------------------------------------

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

struct FlatJuMPState{ResetInner,M<:JuMP.Model,V,CEq,CGe}
    model::M
    x::V
    eq_rows::CEq
    ge_rows::CGe
    cur_ub::Vector{Float64}
    cur_eq_rhs::Vector{Float64}
    cur_ge_rhs::Vector{Float64}
    cur_obj::Vector{Float64}
    cur_cut_slope::Matrix{Float64}
    data::SDPData
    previous::Base.RefValue{PointT}
end

function build_jump_flat(data::SDPData, point::PointT, optimizer; reset_inner::Bool=false, direct::Bool=false)
    m = direct ? JuMP.direct_model(optimizer()) : JuMP.Model(optimizer)
    JuMP.set_silent(m)
    optimizer === HiGHS.Optimizer && apply_highs_options!(m)

    @variable(m, x[1:NCOLS])
    cur_ub = fill(Inf, NCOLS)
    cur_obj = zeros(Float64, NCOLS)
    cur_eq_rhs = zeros(Float64, NEQ_ROWS)
    cur_ge_rhs = zeros(Float64, K)
    cur_cut_slope = zeros(Float64, R, K)

    t, s, v0p = point.t, point.s, point.v0
    for r in 1:R, h in 1:H
        c_v = col_v(r, h)
        JuMP.set_lower_bound(x[c_v], data.v_min[r])
        ub_v = data.v_max[r]
        JuMP.set_upper_bound(x[c_v], ub_v)
        cur_ub[c_v] = ub_v

        c_t = col_turb(r, h)
        JuMP.set_lower_bound(x[c_t], 0.0)
        ub_t = data.turb_max[r] * data.hydro_avail[r, t, s]
        JuMP.set_upper_bound(x[c_t], ub_t)
        cur_ub[c_t] = ub_t

        c_sp = col_spill(r, h)
        JuMP.set_lower_bound(x[c_sp], 0.0)
        cur_obj[c_sp] = data.spill_cost
    end
    for g in 1:G, h in 1:H
        c_th = col_therm(g, h)
        JuMP.set_lower_bound(x[c_th], 0.0)
        ub_th = data.therm_max[g] * data.therm_avail[g, t]
        JuMP.set_upper_bound(x[c_th], ub_th)
        cur_ub[c_th] = ub_th
        cur_obj[c_th] = data.therm_cost[g] * data.fuel_mult[t, s]
    end
    for h in 1:H
        c_def = col_deficit(h)
        JuMP.set_lower_bound(x[c_def], 0.0)
        cur_obj[c_def] = data.deficit_cost
    end
    JuMP.set_lower_bound(x[COL_THETA], 0.0)
    cur_obj[COL_THETA] = 1.0

    # Construct concrete-typed EqualTo and GreaterThan constraint vectors (no abstract ConstraintRef dispatch)
    init1_expr = JuMP.AffExpr(0.0)
    JuMP.add_to_expression!(init1_expr, 1.0, x[col_v0(1)])
    cur_eq_rhs[1] = v0p[1]
    eq1 = JuMP.add_constraint(m, JuMP.ScalarConstraint(init1_expr, MOI.EqualTo(v0p[1])))
    eq_rows = Vector{typeof(eq1)}(undef, NEQ_ROWS)
    eq_rows[1] = eq1
    for r in 2:R
        rhs_val = v0p[r]
        cur_eq_rhs[eq_init(r)] = rhs_val
        expr = JuMP.AffExpr(0.0)
        JuMP.add_to_expression!(expr, 1.0, x[col_v0(r)])
        eq_rows[eq_init(r)] = JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.EqualTo(rhs_val)))
    end
    for r in 1:R, h in 1:H
        rhs_val = data.inflow[r, h, t, s]
        cur_eq_rhs[eq_water(r, h)] = rhs_val
        expr = JuMP.AffExpr(0.0)
        JuMP.add_to_expression!(expr, 1.0, x[col_v(r, h)])
        JuMP.add_to_expression!(expr, -1.0, h == 1 ? x[col_v0(r)] : x[col_v(r, h - 1)])
        JuMP.add_to_expression!(expr, 1.0, x[col_turb(r, h)])
        JuMP.add_to_expression!(expr, 1.0, x[col_spill(r, h)])
        if r > 1
            JuMP.add_to_expression!(expr, -1.0, x[col_turb(r - 1, h)])
            JuMP.add_to_expression!(expr, -1.0, x[col_spill(r - 1, h)])
        end
        eq_rows[eq_water(r, h)] = JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.EqualTo(rhs_val)))
    end
    for h in 1:H
        rhs_val = data.demand[h, t, s]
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

    function add_bellman_row(k::Int)
        rhs_val = data.cut_rhs[k, t + 1]
        cur_ge_rhs[k] = rhs_val
        expr = JuMP.AffExpr(0.0)
        JuMP.add_to_expression!(expr, 1.0, x[COL_THETA])
        for r in 1:R
            slope = data.cut_slope[r, k, t + 1]
            cur_cut_slope[r, k] = slope
            JuMP.add_to_expression!(expr, -slope, x[col_v(r, H)])
        end
        JuMP.add_constraint(m, JuMP.ScalarConstraint(expr, MOI.GreaterThan(rhs_val)))
    end
    ge1 = add_bellman_row(1)
    ge_rows = Vector{typeof(ge1)}(undef, K)
    ge_rows[1] = ge1
    for k in 2:K
        ge_rows[k] = add_bellman_row(k)
    end
    isconcretetype(eltype(eq_rows)) || error("eq_rows must have concrete element type")
    isconcretetype(eltype(ge_rows)) || error("ge_rows must have concrete element type")

    obj_expr = JuMP.AffExpr(0.0)
    for j in 1:NCOLS
        c = cur_obj[j]
        c != 0.0 && JuMP.add_to_expression!(obj_expr, c, x[j])
    end
    JuMP.set_objective_sense(m, MOI.MIN_SENSE)
    JuMP.set_objective_function(m, obj_expr)

    FlatJuMPState{reset_inner,typeof(m),typeof(x),typeof(eq_rows),typeof(ge_rows)}(
        m, x, eq_rows, ge_rows, cur_ub, cur_eq_rhs, cur_ge_rhs, cur_obj, cur_cut_slope, data, Ref(point))
end

function update_jump_flat!(st::FlatJuMPState{ResetInner}, point::PointT) where ResetInner
    if ResetInner
        MOI.Utilities.reset_optimizer(JuMP.backend(st.model).optimizer.model)
    end
    d = st.data
    m = st.model
    x = st.x
    eq_rows = st.eq_rows
    ge_rows = st.ge_rows
    cur_ub = st.cur_ub
    cur_eq_rhs = st.cur_eq_rhs
    cur_ge_rhs = st.cur_ge_rhs
    cur_obj = st.cur_obj
    cur_cs = st.cur_cut_slope
    prev = st.previous[]
    t, s, v0p = point.t, point.s, point.v0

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
    if prev.t != t
        for g in 1:G, h in 1:H
            c = col_therm(g, h)
            val = d.therm_max[g] * d.therm_avail[g, t]
            if !isequal(val, cur_ub[c])
                set_upper_bound(x[c], val)
                cur_ub[c] = val
            end
        end
        for k in 1:K
            rval = d.cut_rhs[k, t + 1]
            if !isequal(rval, cur_ge_rhs[k])
                set_normalized_rhs(ge_rows[k], rval)
                cur_ge_rhs[k] = rval
            end
            for r in 1:R
                slope = d.cut_slope[r, k, t + 1]
                if !isequal(slope, cur_cs[r, k])
                    set_normalized_coefficient(ge_rows[k], x[col_v(r, H)], -slope)
                    cur_cs[r, k] = slope
                end
            end
        end
    end
    if (prev.t, prev.s) != (t, s)
        for r in 1:R, h in 1:H
            c = col_turb(r, h)
            ub = d.turb_max[r] * d.hydro_avail[r, t, s]
            if !isequal(ub, cur_ub[c])
                set_upper_bound(x[c], ub)
                cur_ub[c] = ub
            end
            ridx = eq_water(r, h)
            rhs = d.inflow[r, h, t, s]
            if !isequal(rhs, cur_eq_rhs[ridx])
                set_normalized_rhs(eq_rows[ridx], rhs)
                cur_eq_rhs[ridx] = rhs
            end
        end
        for h in 1:H
            ridx = eq_power(h)
            rhs = d.demand[h, t, s]
            if !isequal(rhs, cur_eq_rhs[ridx])
                set_normalized_rhs(eq_rows[ridx], rhs)
                cur_eq_rhs[ridx] = rhs
            end
        end
        for g in 1:G, h in 1:H
            c = col_therm(g, h)
            cost = d.therm_cost[g] * d.fuel_mult[t, s]
            if !isequal(cost, cur_obj[c])
                set_objective_coefficient(m, x[c], cost)
                cur_obj[c] = cost
            end
        end
    end
    st.previous[] = point
    nothing
end

# ---------------------------------------------------------------------------
# 5. Unified Worker Solve Protocol (1T & 8T)
# ---------------------------------------------------------------------------

struct RMState{LP}
    lp::LP
end

@inline function solve_backward!(st::RMState, point::PointT, lam_out::AbstractVector{Float64})
    sol = RM.solve(st.lp, point)
    for r in 1:R
        @inbounds lam_out[r] = RM.dual(sol, :init_stock, r)
    end
    RM.objective_value(sol)
end

@inline function solve_forward!(st::RMState, point::PointT, t::Int, v_out::AbstractMatrix{Float64}, m::Int)
    sol = RM.solve(st.lp, point)
    obj = RM.objective_value(sol)
    cost = (t < T) ? (obj - RM.primal(sol, :theta)) : obj
    for r in 1:R
        @inbounds v_out[r, m] = RM.primal(sol, :v, (r, H))
    end
    cost
end

@inline function solve_backward!(st::NamedJuMPState{Guarded}, point::PointT, lam_out::AbstractVector{Float64}) where Guarded
    Guarded ? update_jump_guarded!(st, point) : update_jump_idiomatic!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP named failed at $point: $(JuMP.termination_status(st.model))")
    for r in 1:R
        @inbounds lam_out[r] = JuMP.dual(st.init_stock[r])
    end
    JuMP.objective_value(st.model)
end

@inline function solve_forward!(st::NamedJuMPState{Guarded}, point::PointT, t::Int, v_out::AbstractMatrix{Float64}, m::Int) where Guarded
    Guarded ? update_jump_guarded!(st, point) : update_jump_idiomatic!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP named failed at $point: $(JuMP.termination_status(st.model))")
    obj = JuMP.objective_value(st.model)
    cost = (t < T) ? (obj - JuMP.value(st.theta)) : obj
    for r in 1:R
        @inbounds v_out[r, m] = JuMP.value(st.v[r, H])
    end
    cost
end

@inline function solve_backward!(st::FlatJuMPState, point::PointT, lam_out::AbstractVector{Float64})
    update_jump_flat!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP flat failed at $point: $(JuMP.termination_status(st.model))")
    for r in 1:R
        @inbounds lam_out[r] = JuMP.dual(st.eq_rows[eq_init(r)])
    end
    JuMP.objective_value(st.model)
end

@inline function solve_forward!(st::FlatJuMPState, point::PointT, t::Int, v_out::AbstractMatrix{Float64}, m::Int)
    update_jump_flat!(st, point)
    optimize!(st.model)
    JuMP.termination_status(st.model) == MOI.OPTIMAL ||
        error("JuMP flat failed at $point: $(JuMP.termination_status(st.model))")
    obj = JuMP.objective_value(st.model)
    cost = (t < T) ? (obj - JuMP.value(st.x[COL_THETA])) : obj
    for r in 1:R
        @inbounds v_out[r, m] = JuMP.value(st.x[col_v(r, H)])
    end
    cost
end

# ---------------------------------------------------------------------------
# 6. Parallel ThreadTeams jobs & SDP runner
# ---------------------------------------------------------------------------

mutable struct BackwardTeamJob{W,S}
    workers::W
    data::SDPData
    sk_pairs::Vector{Tuple{Int,Int}}
    chunks::Vector{UnitRange{Int}}
    t::Int
    q_buf::Matrix{Float64}      # (K, W)
    lam_buf::Array{Float64,3}   # (R, K, W)
    lam_tmp::Matrix{Float64}    # (R, W)
    scratch::S                  # nothing
end

function run_backward_worker!(workers, data::SDPData, sk_pairs::Vector{Tuple{Int,Int}},
                              range::UnitRange{Int}, t::Int,
                              q_buf::Matrix{Float64}, lam_buf::Array{Float64,3},
                              lam_tmp::Matrix{Float64}, w::Int)
    st = workers[w]
    weight = 1.0 / S
    @inbounds for k in 1:K
        q_buf[k, w] = 0.0
        for r in 1:R
            lam_buf[r, k, w] = 0.0
        end
    end
    lam_vec = view(lam_tmp, :, w)
    @inbounds for idx in range
        s, k = sk_pairs[idx]
        q_val = solve_backward!(st, PointT((t, s, grid_v0(data, k))), lam_vec)
        q_buf[k, w] += weight * q_val
        for r in 1:R
            lam_buf[r, k, w] += weight * lam_vec[r]
        end
    end
    nothing
end

@inline function (job::BackwardTeamJob)(w::Int)
    run_backward_worker!(job.workers, job.data, job.sk_pairs, job.chunks[w], job.t,
                         job.q_buf, job.lam_buf, job.lam_tmp, w)
end

mutable struct ForwardTeamJob{W}
    workers::W
    data::SDPData
    chunks::Vector{UnitRange{Int}}
    t::Int
    v_cur::Matrix{Float64}   # (R, M)
    costs::Vector{Float64}   # (M,)
end

function run_forward_worker!(workers, data::SDPData, range::UnitRange{Int}, t::Int,
                             v_cur::Matrix{Float64}, costs::Vector{Float64}, w::Int)
    st = workers[w]
    @inbounds for m in range
        s = data.mc_scen[m, t]
        v0m = (v_cur[1, m], v_cur[2, m], v_cur[3, m])
        costs[m] += solve_forward!(st, PointT((t, s, v0m)), t, v_cur, m)
    end
    nothing
end

@inline function (job::ForwardTeamJob)(w::Int)
    run_forward_worker!(job.workers, job.data, job.chunks[w], job.t, job.v_cur, job.costs, w)
end

struct SDPRunner{B,F}
    variant::Symbol
    nworkers::Int
    data::SDPData
    bjob::B
    fjob::F
end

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

function clp_optimizer()
    JuMP.optimizer_with_attributes(Clp.Optimizer, CLP_WARM_OPTIONS...)
end

function build_worker_states(variant::Symbol, data::SDPData, p0::PointT, nworkers::Int)
    if variant in (:rm_highs, :rm_clp, :rm_highs_dev, :rm_highs_trim_safe)
        backend = variant !== :rm_clp ?
            HiGHSBackend(; (Symbol(k) => v for (k, v) in HIGHS_OPTIONS)...) :
            ClpBackend()
        mode = variant === :rm_highs_trim_safe ? :trim_safe :
               variant === :rm_highs_dev ? :dev : execution_mode()
        base = LinearProblem(HydroThermalSDP, data, p0; backend, mode)
        RM.solve(base, p0)
        return [w == 1 ? RMState(base) : RMState(similar(base)) for w in 1:nworkers]
    elseif variant === :jump_highs_idiomatic
        return [build_jump_named(data, p0, HiGHS.Optimizer; guarded=false) for _ in 1:nworkers]
    elseif variant === :jump_highs_guarded
        return [build_jump_named(data, p0, HiGHS.Optimizer; guarded=true) for _ in 1:nworkers]
    elseif variant === :jump_highs_flat
        return [build_jump_flat(data, p0, HiGHS.Optimizer; reset_inner=false, direct=true) for _ in 1:nworkers]
    elseif variant === :jump_clp_idiomatic
        opt = clp_optimizer()
        return [build_jump_named(data, p0, opt; guarded=false) for _ in 1:nworkers]
    elseif variant === :jump_clp_flat
        opt = clp_optimizer()
        return [build_jump_flat(data, p0, opt; reset_inner=false, direct=false) for _ in 1:nworkers]
    elseif variant === :jump_clp_reset_inner
        opt = clp_optimizer()
        return [build_jump_flat(data, p0, opt; reset_inner=true, direct=false) for _ in 1:nworkers]
    end
    error("Unknown variant: $variant")
end

function build_runner(variant::Symbol, nworkers::Int)
    data = make_sdp_data()
    p0 = PointT((T, 1, data.v_init))
    workers = build_worker_states(variant, data, p0, nworkers)
    isconcretetype(eltype(workers)) || error("Worker container for $variant must be concrete")
    sk_pairs = [(s, k) for s in 1:S for k in 1:K]
    b_chunks = make_chunks(length(sk_pairs), nworkers)
    f_chunks = make_chunks(M, nworkers)
    bjob = BackwardTeamJob(
        workers, data, sk_pairs, b_chunks, T,
        zeros(Float64, K, nworkers),
        zeros(Float64, R, K, nworkers),
        zeros(Float64, R, nworkers),
        nothing,
    )
    fjob = ForwardTeamJob(
        workers, data, f_chunks, 1,
        zeros(Float64, R, M),
        zeros(Float64, M),
    )
    SDPRunner(variant, nworkers, data, bjob, fjob)
end

function run_sdp!(runner::SDPRunner)
    d = runner.data
    nw = runner.nworkers
    bjob = runner.bjob
    fjob = runner.fjob

    fill!(view(d.cut_slope, :, :, 1:T), 0.0)
    fill!(view(d.cut_rhs, :, 1:T), 0.0)

    # Backward Bellman recursion: t = T:-1:1 (216 LPs per stage = 2592 LPs)
    for t in T:-1:1
        bjob.t = t
        if nw == 1
            bjob(1)
        else
            ThreadTeams.foreach_chunk(bjob, nw, nw)
        end
        @inbounds for k in 1:K
            qk = 0.0
            for w in 1:nw
                qk += bjob.q_buf[k, w]
            end
            dot_lv = 0.0
            for r in 1:R
                slope = 0.0
                for w in 1:nw
                    slope += bjob.lam_buf[r, k, w]
                end
                d.cut_slope[r, k, t] = slope
                dot_lv += slope * d.grid_stocks[r, k]
            end
            d.cut_rhs[k, t] = qk - dot_lv
        end
    end

    q1 = d.cut_rhs[MID_GRID_IDX, 1] +
         sum(d.cut_slope[r, MID_GRID_IDX, 1] * d.v_init[r] for r in 1:R)

    # Forward Monte-Carlo simulation: t = 1:T (64 trajectories per stage = 768 LPs)
    @inbounds for m in 1:M
        fjob.costs[m] = 0.0
        for r in 1:R
            fjob.v_cur[r, m] = d.v_init[r]
        end
    end
    for t in 1:T
        fjob.t = t
        if nw == 1
            fjob(1)
        else
            ThreadTeams.foreach_chunk(fjob, nw, nw)
        end
    end
    mc_mean = sum(fjob.costs) / M
    (q1, mc_mean)
end

# ---------------------------------------------------------------------------
# 7. Validation: LP shape, Finite-Difference dual check, safe_mode, parity
# ---------------------------------------------------------------------------

function check_lp_dimensions(runner::SDPRunner)
    st = runner.bjob.workers[1]
    if st isa RMState
        ncols = length(st.lp.lower_values)
        nrows = length(st.lp.row_rhs)
        (ncols == NCOLS && nrows == NROWS) ||
            error("$(runner.variant): expected ($NCOLS, $NROWS), got ($ncols, $nrows)")
        return (ncols=ncols, nrows=nrows, total_constraints=nrows)
    else
        m = st.model
        ncols = JuMP.num_variables(m)
        affine_rows = JuMP.num_constraints(m; count_variable_in_set_constraints=false)
        total_cons = JuMP.num_constraints(m; count_variable_in_set_constraints=true)
        expected_affine = NROWS
        (ncols == NCOLS && affine_rows == expected_affine && total_cons >= NROWS) ||
            error("$(runner.variant): unexpected JuMP dimensions ($ncols, $affine_rows, $total_cons)")
        return (ncols=ncols, nrows=affine_rows, total_constraints=total_cons)
    end
end

function verify_dual_sign_finite_difference()
    data = make_sdp_data()
    p0 = PointT((T, 1, grid_v0(data, MID_GRID_IDX)))
    eps = 1e-4

    # Reference finite difference with HiGHSBackend
    lp_h = LinearProblem(ConstData(HydroThermalSDP(data), data), p0;
        backend=HiGHSBackend(; (Symbol(k) => v for (k, v) in HIGHS_OPTIONS)...))
    lam_fd = zeros(R)
    for r in 1:R
        vp = ntuple(j -> p0.v0[j] + (j == r ? eps : 0.0), R)
        vm = ntuple(j -> p0.v0[j] - (j == r ? eps : 0.0), R)
        qp = RM.objective_value(lp_h, PointT((T, 1, vp)))
        qm = RM.objective_value(lp_h, PointT((T, 1, vm)))
        lam_fd[r] = (qp - qm) / (2 * eps)
    end

    max_fd_err = 0.0
    max_dual_err = 0.0
    lam_tmp = zeros(R)

    # Check RM HiGHS, RM Clp, JuMP Named (HiGHS & Clp), JuMP Flat (HiGHS & Clp & reset)
    states = (
        rm_highs = RMState(lp_h),
        rm_clp = RMState(LinearProblem(ConstData(HydroThermalSDP(data), data), p0; backend=ClpBackend())),
        jump_highs_idiomatic = build_jump_named(data, p0, HiGHS.Optimizer; guarded=false),
        jump_highs_flat = build_jump_flat(data, p0, HiGHS.Optimizer; reset_inner=false, direct=true),
        jump_clp_idiomatic = build_jump_named(data, p0, clp_optimizer(); guarded=false),
        jump_clp_flat = build_jump_flat(data, p0, clp_optimizer(); reset_inner=false, direct=false),
        jump_clp_reset_inner = build_jump_flat(data, p0, clp_optimizer(); reset_inner=true, direct=false),
    )

    ref_lam = zeros(R)
    solve_backward!(states.rm_highs, p0, ref_lam)
    max_fd_err = maximum(abs.(ref_lam .- lam_fd))
    max_fd_err < 1e-4 || error("Finite difference dual mismatch: $ref_lam vs $lam_fd")

    for (name, st) in pairs(states)
        solve_backward!(st, p0, lam_tmp)
        err = maximum(abs.(lam_tmp .- ref_lam))
        err < 1e-7 || error("Dual sign/value mismatch on $name: $lam_tmp vs $ref_lam")
        max_dual_err = max(max_dual_err, err)
    end
    (fd_slope=copy(lam_fd), rm_highs_slope=ref_lam, max_fd_err=max_fd_err, max_solver_dual_err=max_dual_err)
end

function verify_safe_mode()
    data = make_sdp_data()
    p0 = PointT((T, 1, data.v_init))
    lp = LinearProblem(ConstData(HydroThermalSDP(data), data), p0;
        backend=HiGHSBackend(; (Symbol(k) => v for (k, v) in HIGHS_OPTIONS)...),
        safe_mode=true)
    workers = [RMState(lp)]
    sk_pairs = [(s, k) for s in 1:S for k in 1:K]
    bjob = BackwardTeamJob(workers, data, sk_pairs, [1:length(sk_pairs)], T,
                           zeros(K, 1), zeros(R, K, 1), zeros(R, 1), nothing)
    fjob = ForwardTeamJob(workers, data, [1:M], 1, zeros(R, M), zeros(M))
    runner = SDPRunner(:rm_highs_safe, 1, data, bjob, fjob)
    q1, mc = run_sdp!(runner)
    rep = update_report(lp)
    missed = sum(c.missed for c in rep)
    unnecessary = sum(c.unnecessary for c in rep)
    missed == 0 || error("safe_mode detected $missed missed updates!")
    (q1=q1, mc_mean=mc, total_missed=missed, total_unnecessary=unnecessary,
     entries=[Dict("family"=>String(c.family), "component"=>String(c.component),
                   "checks"=>c.checks, "changes"=>c.changes,
                   "missed"=>c.missed, "unnecessary"=>c.unnecessary) for c in rep])
end

# ---------------------------------------------------------------------------
# 8. Measurement Campaign
# ---------------------------------------------------------------------------

function kernel_allocations(runner::SDPRunner)
    GC.gc()
    @allocated run_sdp!(runner)
end

function run_campaign(; output_path=joinpath(@__DIR__, "sdp_results.toml"), passes::Int=7,
                      nworkers::Int=8, compare_modes::Bool=false)
    if compare_modes
        execution_mode() === :dev || error("Start in dev mode to compare both execution modes")
        nworkers = 1
    end
    variants = compare_modes ?
        (:rm_highs_dev, :rm_highs_trim_safe, :jump_highs_idiomatic, :jump_highs_guarded, :jump_highs_flat) :
        VARIANTS
    passes > 0 || throw(ArgumentError("passes must be positive"))
    Threads.nthreads() >= nworkers ||
        error("Need at least $nworkers Julia threads (got $(Threads.nthreads())); run with -t $nworkers")
    compare_modes || execution_mode() === :trim_safe ||
        @warn "ReactiveModel is NOT in trim_safe mode (current: $(execution_mode())). Set execution_mode=\"trim_safe\" in LocalPreferences.toml."

    dual_check = verify_dual_sign_finite_difference()
    safe_check = verify_safe_mode()

    configs = NamedTuple[]
    for nw in unique((1, nworkers)), v in variants
        push!(configs, (variant=v, nworkers=nw, runner=build_runner(v, nw)))
    end

    # Warmup (1 full SDP pass per configuration) + numerical parity verification
    ref_q1 = safe_check.q1
    ref_mc = safe_check.mc_mean
    parity_rows = Dict{String,Any}[]
    alloc_1t = Dict{Symbol,Int}()

    for cfg in configs
        dims = check_lp_dimensions(cfg.runner)
        q1, mc = run_sdp!(cfg.runner)
        rel_q1 = abs(q1 - ref_q1) / abs(ref_q1)
        rel_mc = abs(mc - ref_mc) / abs(ref_mc)
        isapprox(q1, ref_q1; rtol=1e-6) ||
            error("Bellman Q1 mismatch on $(cfg.variant) ($(cfg.nworkers)T): $q1 vs $ref_q1 (rtol=$rel_q1)")
        isapprox(mc, ref_mc; rtol=1e-6) ||
            error("MC mean mismatch on $(cfg.variant) ($(cfg.nworkers)T): $mc vs $ref_mc (rtol=$rel_mc)")
        if cfg.nworkers == 1
            alloc_1t[cfg.variant] = kernel_allocations(cfg.runner)
        end
        push!(parity_rows, Dict(
            "variant" => String(cfg.variant),
            "threads" => cfg.nworkers,
            "ncols" => dims.ncols,
            "nrows" => dims.nrows,
            "total_constraints" => dims.total_constraints,
            "q1" => q1,
            "mc_mean" => mc,
            "rel_diff_q1" => rel_q1,
            "rel_diff_mc" => rel_mc,
        ))
    end

    # Timed passes in rotating configuration order
    nconfigs = length(configs)
    samples = [Dict{String,Any}[] for _ in 1:nconfigs]
    for trial in 1:passes
        for offset in 1:nconfigs
            idx = mod1(offset + trial - 1, nconfigs)
            cfg = configs[idx]
            GC.gc()
            t = @timed run_sdp!(cfg.runner)
            q1, mc = t.value
            isapprox(q1, ref_q1; rtol=1e-6) || error("Unstable Q1 on $(cfg.variant)")
            isapprox(mc, ref_mc; rtol=1e-6) || error("Unstable MC on $(cfg.variant)")
            push!(samples[idx], Dict(
                "trial" => trial,
                "seconds" => t.time,
                "ms" => 1e3 * t.time,
                "us_per_lp" => 1e6 * t.time / TOTAL_LPS,
                "julia_bytes" => t.bytes,
                "gc_seconds" => t.gctime,
                "q1" => q1,
                "mc_mean" => mc,
            ))
        end
        println("Trial $trial/$passes completed.")
        flush(stdout)
    end

    measurements = Dict{String,Any}[]
    for (idx, cfg) in enumerate(configs)
        s_list = samples[idx]
        med_sec = median(x["seconds"] for x in s_list)
        med_ms = 1e3 * med_sec
        med_us_lp = 1e6 * med_sec / TOTAL_LPS
        med_bytes = median(x["julia_bytes"] for x in s_list)
        entry = Dict{String,Any}(
            "variant" => String(cfg.variant),
            "threads" => cfg.nworkers,
            "median_seconds" => med_sec,
            "median_ms" => med_ms,
            "median_us_per_lp" => med_us_lp,
            "median_timed_bytes" => med_bytes,
            "kernel_1t_alloc_bytes" => cfg.nworkers == 1 ? alloc_1t[cfg.variant] : nothing,
            "samples" => s_list,
        )
        # Filter nothing for TOML compatibility
        if entry["kernel_1t_alloc_bytes"] === nothing
            delete!(entry, "kernel_1t_alloc_bytes")
        end
        push!(measurements, entry)
    end

    report = Dict{String,Any}(
        "metadata" => Dict(
            "utc" => string(Dates.now(Dates.UTC)),
            "julia_version" => string(VERSION),
            "cpu" => Sys.cpu_info()[1].model,
            "julia_threads" => Threads.nthreads(),
            "threadteams_workers" => ThreadTeams.nworkers(),
            "execution_mode" => compare_modes ? "per_variant" : String(execution_mode()),
            "jump_version" => string(pkgversion(JuMP)),
            "highs_version" => string(pkgversion(HiGHS)),
            "highs_jll_version" => string(pkgversion(RM.HiGHS_jll)),
            "platform" => Sys.MACHINE,
            "passes" => passes,
            "R" => R, "G" => G, "H" => H, "T" => T, "S" => S, "K" => K, "M" => M,
            "ncols" => NCOLS, "nrows" => NROWS,
            "backward_lps" => T * K * S,
            "forward_lps" => T * M,
            "total_lps" => TOTAL_LPS,
            "highs_options" => Dict(HIGHS_OPTIONS),
            "clp_warm_options" => Dict(CLP_WARM_OPTIONS),
        ),
        "dual_verification" => Dict(
            "fd_slope" => dual_check.fd_slope,
            "rm_highs_slope" => dual_check.rm_highs_slope,
            "max_fd_err" => dual_check.max_fd_err,
            "max_solver_dual_err" => dual_check.max_solver_dual_err,
        ),
        "safe_mode_verification" => Dict(
            "q1" => safe_check.q1,
            "mc_mean" => safe_check.mc_mean,
            "total_missed" => safe_check.total_missed,
            "total_unnecessary" => safe_check.total_unnecessary,
            "entries" => safe_check.entries,
        ),
        "parity" => parity_rows,
        "measurements" => measurements,
    )

    mkpath(dirname(abspath(output_path)))
    open(output_path, "w") do io
        TOML.print(io, report; sorted=true)
    end

    println("\n=== SDP Benchmark Summary (T=$T, K=$K, S=$S, M=$M -> $TOTAL_LPS LPs, $NCOLS cols x $NROWS rows) ===")
    println("Mode: ", report["metadata"]["execution_mode"], ", Julia $(VERSION), Passes=$passes")
    @printf("Reference Q1(v_init)=%.6f  MC_mean=%.6f  (safe_mode missed=%d, unnecessary=%d)\n",
            ref_q1, ref_mc, safe_check.total_missed, safe_check.total_unnecessary)
    if nworkers == 1
        for row in measurements
            @printf("%-24s %8.2f ms  %12d Julia bytes\n",
                    row["variant"], row["median_ms"], row["median_timed_bytes"])
        end
        return report
    end
    println("\nVariant                 |  1T ms   | 1T us/LP |  8T ms   | 8T us/LP | 1T->8T | 1T Julia allocs")
    println("------------------------+----------+----------+----------+----------+--------+-----------------")
    for v in VARIANTS
        m1 = only(filter(x -> x["variant"] == String(v) && x["threads"] == 1, measurements))
        m8 = only(filter(x -> x["variant"] == String(v) && x["threads"] == nworkers, measurements))
        sp = m1["median_ms"] / m8["median_ms"]
        @printf("%-23s | %8.2f | %8.2f | %8.2f | %8.2f | %5.2fx | %12d B\n",
                String(v), m1["median_ms"], m1["median_us_per_lp"],
                m8["median_ms"], m8["median_us_per_lp"], sp, m1["kernel_1t_alloc_bytes"])
    end
    println("\nSaved TOML report to: ", abspath(output_path))
    report
end

function main(args=ARGS)
    output_path = isempty(args) ? joinpath(@__DIR__, "sdp_results.toml") : args[1]
    passes = length(args) >= 2 ? parse(Int, args[2]) : 7
    length(args) <= 2 || (length(args) == 3 && args[3] == "--modes") ||
        error("expected [output.toml] [passes] [--modes]")
    run_campaign(; output_path, passes, compare_modes=length(args) == 3)
end

end # module SDPBenchmark

if abspath(PROGRAM_FILE) == @__FILE__
    SDPBenchmark.main()
end
