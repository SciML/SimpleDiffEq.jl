using SimpleDiffEq, DiffEqBase, StaticArrays, OrdinaryDiffEq, OrdinaryDiffEqTsit5, Test

function loop(u, p, t)
    @inbounds begin
        σ = p[1]
        ρ = p[2]
        β = p[3]
        du1 = σ * (u[2] - u[1])
        du2 = u[1] * (ρ - u[3]) - u[2]
        du3 = u[1] * u[2] - β * u[3]
        return SVector{3}(du1, du2, du3)
    end
end
function liip(du, u, p, t)
    σ = p[1]
    ρ = p[2]
    β = p[3]
    du[1] = σ * (u[2] - u[1])
    du[2] = u[1] * (ρ - u[3]) - u[2]
    du[3] = u[1] * u[2] - β * u[3]
    return nothing
end

u0 = 10ones(3)
dt = 1.0e-2

odeoop = ODEProblem{false}(loop, SVector{3}(u0), (0.0, 100.0), [10, 28, 8 / 3])
odeiip = ODEProblem{true}(liip, u0, (0.0, 100.0), [10, 28, 8 / 3])

oop = init(odeoop, SimpleATsit5(), dt = dt)
step!(oop);
step!(oop);
iip = init(odeiip, SimpleATsit5(), dt = dt)
step!(iip);
step!(iip);

deoop = DiffEqBase.init(odeoop, Tsit5(); dt = dt)
step!(deoop);
step!(deoop);
@test oop.u ≈ deoop.u atol = 1.0e-5
@test oop.t ≈ deoop.t atol = 1.0e-5

deiip = DiffEqBase.init(odeiip, Tsit5(); dt = dt)
step!(deiip);
step!(deiip);
@test iip.u ≈ deiip.u atol = 1.0e-5
@test iip.t ≈ deiip.t atol = 1.0e-5

sol = solve(odeoop, SimpleATsit5(), dt = dt)

# Test keywords:
oop = init(odeoop, SimpleATsit5(), dt = dt, reltol = 1.0e-9, abstol = 1.0e-9)
step!(oop);
step!(oop);
deoop = DiffEqBase.init(odeoop, Tsit5(); dt = dt, reltol = 1.0e-9, abstol = 1.0e-9)
step!(deoop);
step!(deoop);

@test oop.u ≈ deoop.u atol = 1.0e-5
@test oop.t ≈ deoop.t atol = 1.0e-5

# Test reinit!
reinit!(oop, odeoop.u0; dt = dt)
reinit!(iip, odeiip.u0; dt = dt)
step!(oop);
step!(oop);
step!(iip);
step!(iip);

@test oop.u ≈ deoop.u atol = 1.0e-5
@test oop.t ≈ deoop.t atol = 1.0e-5
@test iip.u ≈ deiip.u atol = 1.0e-5
@test iip.t ≈ deiip.t atol = 1.0e-5

# Interpolation tests
uprev = copy(oop.u)
step!(oop)
@test uprev ≈ oop(oop.tprev) atol = 1.0e-12
@test oop(oop.t) ≈ oop.u atol = 1.0e-12

uprev = copy(iip.u)
step!(iip)
@test uprev ≈ iip(iip.tprev) atol = 1.0e-12
@test iip(iip.t) ≈ iip.u atol = 1.0e-12

# Interpolation tests comparing Tsit5 and SimpleATsit5
function f(du, u, p, t)
    du[1] = 2.0 * u[1] + 3.0 * u[2]
    return du[2] = 4.0 * u[1] + 5.0 * u[2]
end
tmp = [1.0; 1.0]
tspan = (0.0, 1.0)
prob = ODEProblem(f, tmp, tspan)
integ1 = init(
    prob, SimpleATsit5(), abstol = 1.0e-6, reltol = 1.0e-6, save_everystep = false,
    dt = 0.1
)
integ2 = init(prob, Tsit5(), abstol = 1.0e-6, reltol = 1.0e-6, save_everystep = false, dt = 0.1)
step!(integ2)
step!(integ1)
for i in 1:9
    x = i / 10
    y = 1 - x
    @test integ1(x * integ2.t + y * integ2.tprev) ≈ integ2(x * integ2.t + y * integ2.tprev) atol = 1.0e-7
end
step!(integ2)
step!(integ1)
for i in 1:9
    x = i / 10
    y = 1 - x
    @test integ1(x * integ2.t + y * integ2.tprev) ≈ integ2(x * integ2.t + y * integ2.tprev) atol = 1.0e-7
end
###################################################################################
# Internal norm test:
function moop(u, p, t)
    x = loop(u[:, 1], p, t)
    y = loop(u[:, 2], p, t)
    return hcat(x, y)
end
function miip(du, u, p, t)
    @views begin
        liip(du[:, 1], u[:, 1], p, t)
        liip(du[:, 2], u[:, 2], p, t)
    end
    return nothing
end

ran = rand(SVector{3})
odemoop = ODEProblem{false}(
    moop, SMatrix{3, 2}(hcat(u0, ran)), (0.0, 100.0),
    [10, 28, 8 / 3]
)
odemiip = ODEProblem{true}(miip, hcat(u0, ran), (0.0, 100.0), [10, 28, 8 / 3])

using LinearAlgebra

oop = init(odemoop, SimpleATsit5(), dt = dt, internalnorm = (u, t) -> norm(u[:, 1]))
step!(oop);
step!(oop);

iip = init(odemiip, SimpleATsit5(), dt = dt, internalnorm = (u, t) -> norm(u[:, 1]))
step!(iip);
step!(iip);

@test oop.u ≈ iip.u atol = 1.0e-5
@test oop.t ≈ iip.t atol = 1.0e-5

###################################################################################
# VectorVector test:
function vvoop(du, u, p, t) # takes Vector{SVector}
    @inbounds for j in 1:2
        du[j] = loop(u[j], p, t)
    end
    return nothing
end
function vviip(du, u, p, t) # takes Vector{Vector}
    @inbounds for j in 1:2
        liip(du[j], u[j], p, t)
    end
    return nothing
end

ran = rand(3)
odevoop = ODEProblem{true}(
    vvoop, [SVector{3}(u0), SVector{3}(ran)], (0.0, 100.0),
    [10, 28, 8 / 3]
)
odeviip = ODEProblem{true}(vviip, [u0, ran], (0.0, 100.0), [10, 28, 8 / 3])

viip = init(
    odeviip, SimpleATsit5(), dt = dt;
    internalnorm = (u, t) -> DiffEqBase.ODE_DEFAULT_NORM(u[1], t)
)
step!(viip);
step!(viip);

iip = init(odeiip, SimpleATsit5(), dt = dt)
step!(iip);
step!(iip);

@test iip.u ≈ viip.u[1] atol = 1.0e-5

voop = init(
    odevoop, SimpleATsit5(), dt = dt,
    internalnorm = (u, t) -> DiffEqBase.ODE_DEFAULT_NORM(u[1], t)
)
step!(voop);
step!(voop);

oop = init(odeoop, SimpleATsit5(), dt = dt)
step!(oop);
step!(oop);

@test oop.u ≈ voop.u[1] atol = 1.0e-5

# Final test that the states of both methods should be the same:
@test voop.u[2] ≈ viip.u[2] atol = 1.0e-5

# viip = init(odeviip,SimpleATsit5(),dt=dt; internalnorm = u -> SimpleDiffEq.defaultnorm(u[1]))
# step!(viip); step!(viip)
# x = Float64[]; y = Float64[]
# for i in 1:1000
#     step!(viip)
#     push!(x, viip.u[1][1])
#     push!(y, viip.u[1][2])
# end
# using PyPlot
# plot(x,y)

###################################################################################
# Issue #46 check (step!(integ, dt, true))
# see https://github.com/SciML/SimpleDiffEq.jl/issues/46
using SimpleDiffEq, OrdinaryDiffEq, StaticArrays

@inbounds function duffing_rule(x, p, t)
    ω, f, d, β = p
    dx1 = x[2]
    dx2 = f * cos(ω * t) - β * x[1] - x[1]^3 - d * x[2]
    return SVector(dx1, dx2)
end
prob = ODEProblem(duffing_rule, SVector(0.1, 0.2), (0.0, 1.0e12), [0.3, 0.1, 0.2, -1])

T = 2π / 0.3 # this is the period of the oscillator

integ2 = init(prob, SimpleATsit5(), reltol = 1.0e-9)
step!(integ2, T * 20, true)
v = zeros(200, 2)
for k in 1:200
    step!(integ2, T, true)
    v[k, :] = integ2.u
end

@test length(unique(round.(v; digits = 3))) == 2

#=
Solution seems to be sensitive at 100s,
hence changing the final tspan to test with save_everystep = false
=#

odeiip = remake(odeiip; tspan = (0.0, 10.0))
odeoop = remake(odeoop; tspan = (0.0, 10.0))

sol = solve(odeiip, Tsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)
sol1 = solve(odeiip, SimpleATsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)

@test sol.u ≈ sol1.u atol = 1.0e-5
@test sol.t ≈ sol1.t

sol = solve(odeoop, Tsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)
sol1 = solve(odeoop, SimpleATsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)

@test sol.u ≈ sol1.u atol = 1.0e-5
@test sol.t ≈ sol1.t

simple_f(u, p, t) = 1.01 * u
u0 = 1 / 2
tspan = (0.0, 1.0)
prob = ODEProblem(simple_f, u0, tspan)
sol = solve(prob, Tsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)
sol1 = solve(prob, SimpleATsit5(), reltol = 1.0e-9, abstol = 1.0e-9, save_everystep = false)
@test sol.u ≈ sol1.u atol = 1.0e-5
@test sol.t ≈ sol1.t

@testset "SimpleATsit5 saveat with runtime-sized time grids" begin
    decay(u, p, t) = -u
    function decay!(du, u, p, t)
        du .= -u
        return nothing
    end

    for (rhs, u0) in ((decay, SVector(1.0, 2.0)), (decay, [1.0, 2.0]), (decay!, [1.0, 2.0]))
        prob = ODEProblem(rhs, u0, (0.0, 1.0))
        for times in (collect(range(0.0, 1.0; length = 11)), collect(range(0.01, 1.0; length = 101)))
            sol = solve(prob, SimpleATsit5(); saveat = times, abstol = 1.0e-9, reltol = 1.0e-9)
            @test sol.t == times
            @test sol.u isa Vector{typeof(u0)}
            @test all(isapprox(sol.u[i], exp(-times[i]) * u0; rtol = 1.0e-7) for i in eachindex(times))
        end
    end
end

@testset "SimpleATsit5 btilde1 matches public Tsit5 reference" begin
    unit_stage1_oop(u, p, t) = SVector(iszero(t) ? one(eltype(u)) : zero(eltype(u)))
    function unit_stage1_iip(du, u, p, t)
        du[1] = iszero(t) ? one(eltype(du)) : zero(eltype(du))
        return nothing
    end

    # Capture Tsit5's first-stage error weight at high precision via public solver hooks.
    ref64 = setprecision(BigFloat, 256) do
        captured = Ref(BigFloat(0))
        prob = ODEProblem(unit_stage1_oop, SVector(BigFloat(0)), (BigFloat(0), BigFloat(1)))
        integ = init(
            prob, Tsit5(); dt = BigFloat(1), abstol = BigFloat(1), reltol = BigFloat(0),
            internalnorm = (u, t) -> (captured[] = u[1]; abs(u[1]))
        )
        step!(integ)
        return Float64(captured[])
    end

    prob_oop = ODEProblem(unit_stage1_oop, SVector(0.0), (0.0, 1.0))
    prob_iip = ODEProblem(unit_stage1_iip, [0.0], (0.0, 1.0))

    for prob in (prob_oop, prob_iip)
        captured = Ref(NaN)
        integ = init(
            prob, SimpleATsit5(); dt = 1.0, abstol = 1.0, reltol = 0.0,
            internalnorm = (u, t) -> (captured[] = u[1]; abs(u[1]))
        )
        step!(integ)
        @test captured[] == ref64
    end

    tol = nextfloat(abs(ref64))
    for (alg, prob) in (
            (SimpleATsit5(), prob_oop),
            (SimpleATsit5(), prob_iip),
            (GPUSimpleATsit5(), prob_oop),
        )
        sol = solve(prob, alg; dt = 1.0, abstol = tol, reltol = 0.0)
        @test sol.t[2] == 1.0
    end
    @test solve(
        prob_oop, GPUSimpleATsit5(); dt = 1.0, abstol = prevfloat(abs(ref64)), reltol = 0.0
    ).t[2] < 1.0
end
