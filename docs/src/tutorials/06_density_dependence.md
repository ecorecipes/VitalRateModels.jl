# Density-dependent vital rates
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Fitting density-dependent vital rates from
  data](#fitting-density-dependent-vital-rates-from-data)
- [Standard density-response
  functions](#standard-density-response-functions)
- [Using `DensityVitalRateSpec`](#using-densityvitalratespec)
- [Projecting with density feedback](#projecting-with-density-feedback)
- [Summary](#summary)
- [References](#references)

## Overview

Vital rates often depend not just on individual state, but also on
population density. Competition for light, nutrients, pollinators, or
safe sites can reduce survival and especially fecundity as abundance
increases. In IPMs this is naturally handled by adding density as a
covariate to the vital-rate regressions; in MPMs we often use explicit
density-response functions.

This vignette shows both perspectives.

## Setup

``` julia
using VitalRateModels
using DataFrames
using StatsModels
using Plots
using Distributions
using Random
using MatrixProjectionModels
using StructuredPopulationCore: lambda

Random.seed!(2031)
```

    TaskLocalRNG()

## Fitting density-dependent vital rates from data

We simulate field data where individual survival depends on both size
and local density.

``` julia
n = 500
size_t = clamp.(rand(Normal(5.0, 1.4), n), 0.8, 10.0)
density_t = rand(20.0:2.0:180.0, n)

surv_logit = @. -0.8 + 0.45 * size_t - 0.012 * density_t
surv_prob = @. 1 / (1 + exp(-surv_logit))
survived = rand.(Bernoulli.(surv_prob)) .== 1

data = DataFrame(size_t=size_t, density_t=density_t, survived=survived)

survival_fit = fit_vital_rate(
    SurvivalModel,
    data,
    @formula(survived ~ size_t + density_t),
)

println("Density-dependent survival AIC = ", round(survival_fit.aic, digits=2))
```

    Density-dependent survival AIC = 612.55

To visualize the fitted response we predict across size at low and high
density.

``` julia
size_domain = collect(range(0.8, 10.0; length=150))
low_density = DataFrame(size_t=size_domain, density_t=fill(30.0, length(size_domain)))
high_density = DataFrame(size_t=size_domain, density_t=fill(150.0, length(size_domain)))

surv_low = predict_vital_rate(survival_fit, low_density)
surv_high = predict_vital_rate(survival_fit, high_density)

plot(
    size_domain,
    surv_low,
    linewidth=3,
    color=:forestgreen,
    label="Low density (N = 30)",
    xlabel="Size at time t",
    ylabel="Survival probability",
    title="Density as a covariate in a vital-rate model",
)
plot!(size_domain, surv_high, linewidth=3, color=:firebrick, label="High density (N = 150)")
```

![](06_density_dependence_files/figure-commonmark/cell-4-output-1.svg)

## Standard density-response functions

`MatrixProjectionModels.jl` also provides reusable density modifiers for
matrix or kernel elements.

``` julia
N = collect(0.0:2.0:220.0)
ricker = RickerDensity(α=0.25, β=0.015).(N)
beverton = BevertonHoltDensity(α=1.8, β=0.01).(N)
logistic = LogisticDensity(r=1.0, K=160.0).(N)

plot(
    N,
    ricker,
    linewidth=3,
    label="Ricker",
    xlabel="Population density N",
    ylabel="Vital-rate multiplier",
    title="Common density-response functions",
    color=:royalblue,
)
plot!(N, beverton, linewidth=3, label="Beverton-Holt", color=:darkorange)
plot!(N, logistic, linewidth=3, label="Logistic", color=:black)
```

![](06_density_dependence_files/figure-commonmark/cell-5-output-1.svg)

These correspond to different ecological assumptions:

- **Ricker**: strong overcompensatory suppression at high density,
- **Beverton-Holt**: smooth contest competition, and
- **logistic**: linear decline to zero at carrying capacity.

## Using `DensityVitalRateSpec`

We now construct a simple 2-stage MPM and let fecundity decline
logistically with total abundance.

``` julia
U = [0.20  0.00
     0.55  0.75]
F = [0.00  4.20
     0.00  0.00]

spec = DensityVitalRateSpec(
    survival=ConstantDensity(),
    fecundity=LogisticDensity(r=1.0, K=150.0),
)

function dd_matrix(n, p, t)
    N = sum(n)
    U_dd, F_dd = apply_density(spec, U, F, N)
    U_dd + F_dd
end
```

    dd_matrix (generic function with 1 method)

## Projecting with density feedback

``` julia
n0 = [25.0, 12.0]
prob = MPMProblem(DensityDependent(), dd_matrix, n0, (0, 60))
sol = solve(prob, DirectIteration())

total_abundance = [sum(u) for u in sol.u]
A_eq = dd_matrix(sol.u[end], nothing, 0)

println("Final abundance ≈ ", round(total_abundance[end], digits=2))
println("λ at final abundance = ", round(lambda(A_eq), digits=4))
```

    Final abundance ≈ 121.11
    λ at final abundance = 1.1965

``` julia
plot(
    0:60,
    total_abundance,
    linewidth=3,
    xlabel="Time step",
    ylabel="Total abundance",
    title="Density-dependent projection with logistic fecundity feedback",
    label="N(t)",
    color=:purple,
)
```

![](06_density_dependence_files/figure-commonmark/cell-8-output-1.svg)

The trajectory rises when the population is rare, then levels off near
the carrying-capacity scale implied by the logistic response. This is
the demographic version of the familiar density-feedback picture from
classical population ecology.

## Summary

In this vignette we:

1.  fit a survival model with density as a GLM covariate,
2.  plotted Ricker, Beverton-Holt, and logistic density responses,
3.  encoded those responses with `DensityVitalRateSpec`, and
4.  projected a simple density-dependent MPM with feedback.

Exactly the same logic can be used when fitted IPM vital rates are
updated at each time step using current abundance or neighborhood
density.

## References

- Caswell, H. (2001). *Matrix Population Models*. Sinauer.
- Ellner, S. P., Childs, D. Z., & Rees, M. (2016). *Data-Driven
  Modelling of Structured Populations*. Springer.
- May, R. M. (1976). Simple mathematical models with very complicated
  dynamics. *Nature*, 261, 459-467.
