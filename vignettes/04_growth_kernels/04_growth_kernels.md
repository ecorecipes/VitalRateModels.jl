# From fitted vital rates to IPM kernels
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Simulating kernel-generating
  data](#simulating-kernel-generating-data)
- [Fitting vital rates](#fitting-vital-rates)
- [Constructing a continuous domain](#constructing-a-continuous-domain)
- [Building the P and F kernels](#building-the-p-and-f-kernels)
- [Analytically specified comparison
  kernel](#analytically-specified-comparison-kernel)
- [Visualizing the kernels](#visualizing-the-kernels)
- [Fitted versus analytic kernel](#fitted-versus-analytic-kernel)
- [Summary](#summary)
- [References](#references)

## Overview

Once survival, growth, fecundity, and recruitment models have been
fitted, the next step is to assemble them into an IPM kernel.
`VitalRateModels.jl` provides `vital_rates_to_kernel()` for exactly this
bridge between statistics and projection models.

In this vignette we:

- fit demographic models from simulated data,
- construct a survival-growth $P$ kernel and a fecundity $F$ kernel,
- connect the construction to
  `StructuredPopulationCore.ContinuousDomain`,
- compute $\lambda$ from the resulting kernel matrix, and
- compare the fitted kernel with the analytically specified truth.

## Setup

``` julia
using VitalRateModels
using DataFrames
using StatsModels
using Plots
using Distributions
using Random
using Statistics
using StructuredPopulationCore: ContinuousDomain, meshpoints, step_size, lambda

Random.seed!(2029)
```

    TaskLocalRNG()

## Simulating kernel-generating data

The simulated plant has size-dependent survival, approximately linear
growth, Poisson fecundity, and a recruit size distribution that is
weakly related to parent size.

``` julia
n = 600
size_t = clamp.(rand(Normal(5.0, 1.4), n), 0.7, 10.0)

surv_prob = @. 1 / (1 + exp(-(-2.1 + 0.55 * size_t)))
survived = rand.(Bernoulli.(surv_prob)) .== 1

size_t1 = similar(size_t)
for i in eachindex(size_t)
    mu = 1.1 + 0.88 * size_t[i]
    size_t1[i] = survived[i] ? rand(Normal(mu, 0.8)) : 0.0
end
size_t1 = clamp.(size_t1, 0.0, 12.0)

fec_mean = @. exp(-3.3 + 0.35 * size_t)
fecundity = [survived[i] ? rand(Poisson(fec_mean[i])) : 0 for i in eachindex(size_t)]

n_recruits = 250
parent_size = clamp.(rand(Normal(6.0, 1.1), n_recruits), 1.0, 10.0)
recruit_size = clamp.(rand.(Normal.(1.2 .+ 0.03 .* parent_size, 0.35)), 0.2, 3.0)

demo_data = DataFrame(size_t=size_t, size_t1=size_t1, survived=survived, fecundity=fecundity)
recruit_data = DataFrame(size_t=parent_size, recruit_size=recruit_size)
```

<div><div style = "float: left;"><span>250×2 DataFrame</span></div><div style = "float: right; font-style: italic;"><span>225 rows omitted</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  size_t | recruit_size |
|----:|--------:|-------------:|
|     | Float64 |      Float64 |
|   1 | 7.20779 |      1.07967 |
|   2 | 4.08388 |       1.1635 |
|   3 | 4.99868 |      1.65734 |
|   4 | 5.43157 |      1.84883 |
|   5 | 5.30643 |      1.38916 |
|   6 | 6.42904 |      1.22616 |
|   7 | 5.54452 |      1.94801 |
|   8 | 6.32231 |      1.20855 |
|   9 | 5.84933 |     0.808349 |
|  10 | 5.09764 |      1.15324 |
|  11 | 6.92162 |      1.89057 |
|  12 | 7.52068 |      1.59239 |
|  13 | 6.40466 |      1.88532 |
|   ⋮ |       ⋮ |            ⋮ |
| 239 | 5.20127 |       2.2009 |
| 240 | 7.62517 |      1.42955 |
| 241 | 5.58645 |      1.40082 |
| 242 |  5.6299 |      1.36894 |
| 243 | 5.33023 |     0.970365 |
| 244 | 6.65923 |      2.28013 |
| 245 | 4.68012 |      1.41487 |
| 246 | 6.87446 |     0.871546 |
| 247 |    10.0 |     0.938185 |
| 248 |   4.181 |      1.04491 |
| 249 | 7.52008 |      1.56046 |
| 250 | 5.80703 |      1.71638 |

</div>

## Fitting vital rates

``` julia
survival_fit = fit_vital_rate(SurvivalModel, demo_data, @formula(survived ~ size_t))
growth_fit = fit_vital_rate(GrowthModel, filter(:survived => identity, demo_data), @formula(size_t1 ~ size_t))
fecundity_fit = fit_vital_rate(FecundityModel, demo_data, @formula(fecundity ~ size_t), distribution=Poisson_())
recruitment_fit = fit_vital_rate(RecruitmentModel, recruit_data, @formula(recruit_size ~ size_t))
```

    FittedRecruitment{StatsModels.TableRegressionModel{GLM.GeneralizedLinearModel{GLM.GlmResp{Vector{Float64}, Normal{Float64}, GLM.IdentityLink}, GLM.DensePredChol{Float64, LinearAlgebra.CholeskyPivoted{Float64, Matrix{Float64}, Vector{Int64}}}}, Matrix{Float64}}}(StatsModels.TableRegressionModel{GLM.GeneralizedLinearModel{GLM.GlmResp{Vector{Float64}, Normal{Float64}, GLM.IdentityLink}, GLM.DensePredChol{Float64, LinearAlgebra.CholeskyPivoted{Float64, Matrix{Float64}, Vector{Int64}}}}, Matrix{Float64}}(GLM.GeneralizedLinearModel{GLM.GlmResp{Vector{Float64}, Distributions.Normal{Float64}, GLM.IdentityLink}, GLM.DensePredChol{Float64, LinearAlgebra.CholeskyPivoted{Float64, Matrix{Float64}, Vector{Int64}}}}:

    Coefficients:
    ──────────────────────────────────────────────────────────────────
             Coef.  Std. Error      z  Pr(>|z|)   Lower 95%  Upper 95%
    ──────────────────────────────────────────────────────────────────
    x1   1.49829     0.128165   11.69    <1e-30   1.24709    1.74948
    x2  -0.0173423   0.0208386  -0.83    0.4053  -0.0581853  0.0235007
    ──────────────────────────────────────────────────────────────────
    , ModelFrame{@NamedTuple{recruit_size::Vector{Float64}, size_t::Vector{Float64}}, GLM.GeneralizedLinearModel}(recruit_size ~ 1 + size_t, StatsModels.Schema with 2 entries:
      recruit_size => recruit_size
      size_t => size_t
    , (recruit_size = [1.0796736388607397, 1.1635049432936388, 1.657336866341543, 1.8488326726313784, 1.3891634722075001, 1.2261577679081685, 1.9480058849893631, 1.208551290229852, 0.8083492333187511, 1.1532446828006329  …  1.4008205950986696, 1.3689364201662557, 0.9703648543762897, 2.28012627041357, 1.414871613033269, 0.8715463644890296, 0.9381853915923982, 1.0449084576675682, 1.5604582174840202, 1.716383654562911], size_t = [7.207786455662974, 4.083880966955759, 4.998683982193777, 5.431568932634685, 5.30643141600315, 6.429042210131479, 5.544521892622184, 6.32230563990035, 5.8493320153281445, 5.097640115363795  …  5.586451945704259, 5.629895087058314, 5.3302296638740945, 6.659234539305051, 4.680121335458898, 6.874457973485819, 10.0, 4.180998880170413, 7.520083870303265, 5.807028345652239]), GLM.GeneralizedLinearModel), ModelMatrix{Matrix{Float64}}([1.0 7.207786455662974; 1.0 4.083880966955759; … ; 1.0 7.520083870303265; 1.0 5.807028345652239], [1, 2])), 0.35947595504286173, recruit_size ~ size_t, Gaussian(), 201.90722942773775, 250)

## Constructing a continuous domain

A `ContinuousDomain` defines the size range and the discretization used
to materialize the kernel.

``` julia
domain = ContinuousDomain(0.5, 10.5, 80)
z = meshpoints(domain)
h = step_size(domain)
```

    0.125

## Building the P and F kernels

The $P$ kernel combines survival and growth. The $F$ kernel combines
fecundity and recruit size.

``` julia
P_fit = vital_rates_to_kernel(survival_fit, growth_fit, domain)
F_fit = vital_rates_to_kernel(fecundity_fit, recruitment_fit, domain)
K_fit = P_fit + F_fit

println("Kernel dimension = ", size(K_fit))
println("λ from fitted kernel = ", round(lambda(K_fit), digits=4))
```

    Kernel dimension = (80, 80)
    λ from fitted kernel = 0.864

## Analytically specified comparison kernel

Because the data were simulated from known demographic relationships, we
can build a reference kernel directly and compare it with the fitted
one.

``` julia
true_survival(z) = 1 / (1 + exp(-(-2.1 + 0.55 * z)))
true_growth(zp, z) = pdf(Normal(1.1 + 0.88 * z, 0.8), zp)
true_fecundity(z) = exp(-3.3 + 0.35 * z)

recruit_center = mean(1.2 .+ 0.03 .* parent_size)
recruit_pdf = pdf.(Normal(recruit_center, 1.0), z)
recruit_pdf ./= sum(recruit_pdf) * h

P_true = zeros(length(z), length(z))
F_true = zeros(length(z), length(z))
for j in eachindex(z)
    for i in eachindex(z)
        P_true[i, j] = true_survival(z[j]) * true_growth(z[i], z[j]) * h
        F_true[i, j] = true_fecundity(z[j]) * recruit_pdf[i] * h
    end
end
K_true = P_true + F_true

println("λ from analytic kernel = ", round(lambda(K_true), digits=4))
println("Max |K_fit - K_true|   = ", round(maximum(abs.(K_fit .- K_true)), digits=4))
```

    λ from analytic kernel = 0.8872
    Max |K_fit - K_true|   = 0.1828

## Visualizing the kernels

``` julia
p1 = heatmap(
    z,
    z,
    P_fit,
    xlabel="Size at time t",
    ylabel="Size at time t+1",
    title="P kernel from fitted survival + growth",
    color=:viridis,
)

p2 = heatmap(
    z,
    z,
    F_fit,
    xlabel="Size at time t",
    ylabel="Recruit size",
    title="F kernel from fitted fecundity + recruitment",
    color=:magma,
)

p3 = heatmap(
    z,
    z,
    K_fit,
    xlabel="Size at time t",
    ylabel="Size at time t+1",
    title="Total kernel K = P + F",
    color=:plasma,
)

plot(p1, p2, p3, layout=(1, 3), size=(1200, 340))
```

![](04_growth_kernels_files/figure-commonmark/cell-8-output-1.svg)

## Fitted versus analytic kernel

``` julia
heatmap(
    z,
    z,
    K_fit .- K_true,
    xlabel="Size at time t",
    ylabel="Size at time t+1",
    title="Difference between fitted and analytic kernels",
    color=:balance,
)
```

![](04_growth_kernels_files/figure-commonmark/cell-9-output-1.svg)

The fitted kernel should recover the broad demographic structure of the
analytic kernel: low persistence at small sizes, a strong growth ridge
across the main diagonal, and a fecundity contribution concentrated
among larger parents.

## Summary

In this vignette we:

1.  fit four demographic submodels,
2.  used `ContinuousDomain` to define an IPM mesh,
3.  built $P$ and $F$ kernels with `vital_rates_to_kernel()`,
4.  computed $\lambda$ from the discretized kernel matrix, and
5.  compared the fitted result with the analytic truth.

This is the key bridge from statistical vital-rate estimation to full
projection modelling.

## References

- Ellner, S. P., Childs, D. Z., & Rees, M. (2016). *Data-Driven
  Modelling of Structured Populations*. Springer.
- Easterling, M. R., Ellner, S. P., & Dixon, P. M. (2000). Size-specific
  sensitivity: applying a new structured population model. *Ecology*,
  81, 694-708.
- Rees, M., Childs, D. Z., & Ellner, S. P. (2014). Building integral
  projection models: a user’s guide. *Journal of Animal Ecology*, 83,
  528-545.
