# Fitting fecundity models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Simulating overdispersed fecundity
  data](#simulating-overdispersed-fecundity-data)
- [Poisson fecundity model](#poisson-fecundity-model)
- [Negative-binomial fecundity
  model](#negative-binomial-fecundity-model)
- [Two-step fecundity model](#two-step-fecundity-model)
- [Predictions across size](#predictions-across-size)
- [Comparing fits](#comparing-fits)
- [Summary](#summary)
- [References](#references)

## Overview

Fecundity is often the noisiest part of a structured population
analysis. Counts can be zero-inflated, strongly overdispersed, or
naturally split into two biological components: the probability of
reproducing and the number of offspring produced conditional on
reproduction.

This vignette shows three common workflows with `VitalRateModels.jl`:

- Poisson fecundity with a log link,
- negative-binomial fecundity for overdispersed counts, and
- a two-step model using `repro_formula`.

## Setup

``` julia
using VitalRateModels
using DataFrames
using StatsModels
using Plots
using Distributions
using Random
using Statistics
using GLM

Random.seed!(2028)
```

    TaskLocalRNG()

## Simulating overdispersed fecundity data

We simulate a perennial herb where larger individuals are more likely to
flower and also produce more seeds once reproductive. Extra-Poisson
variation is generated with a gamma-Poisson mixture.

``` julia
n = 500
size_t = clamp.(rand(Normal(5.5, 1.3), n), 0.8, 10.5)

repro_prob = @. 1 / (1 + exp(-(-5.0 + 0.95 * size_t)))
reproduced = rand.(Bernoulli.(repro_prob)) .== 1

mean_seeds = @. exp(0.4 + 0.28 * size_t)
overdispersion = rand(Gamma(2.0, 0.5), n)
latent_mean = mean_seeds .* overdispersion
fecundity = [reproduced[i] ? rand(Poisson(latent_mean[i])) : 0 for i in eachindex(size_t)]

data = DataFrame(
    size_t = size_t,
    reproduced = reproduced,
    fecundity = fecundity,
)

println("Fraction reproducing = ", round(mean(data.reproduced), digits=3))
println("Mean fecundity       = ", round(mean(data.fecundity), digits=2))
println("Variance fecundity   = ", round(var(data.fecundity), digits=2))
```

    Fraction reproducing = 0.534
    Mean fecundity       = 4.53
    Variance fecundity   = 51.02

Because the variance is much larger than the mean, a simple Poisson
model is likely to be too restrictive.

## Poisson fecundity model

``` julia
fec_poisson = fit_vital_rate(
    FecundityModel,
    data,
    @formula(fecundity ~ size_t),
    distribution=Poisson_(),
)

println("Poisson AIC = ", round(fec_poisson.aic, digits=2))
```

    Poisson AIC = 4104.92

## Negative-binomial fecundity model

A negative-binomial model relaxes the equal-mean-equal-variance
assumption of the Poisson. In plant demography this is often more
appropriate for seed production, fruit counts, or inflorescence numbers.

``` julia
fec_negbin = fit_vital_rate(
    FecundityModel,
    data,
    @formula(fecundity ~ size_t),
    distribution=NegativeBinomial_(),
)

println("Negative-binomial AIC = ", round(fec_negbin.aic, digits=2))
```

    Negative-binomial AIC = 2250.4

## Two-step fecundity model

Many life histories are better represented as:

$$
E[F(z)] = P(\text{reproducing} \mid z) \times E[\text{seeds} \mid z, \text{reproducing}].
$$

The `repro_formula` argument lets us estimate the reproduction
probability separately from the seed-count model. Internally,
`fit_vital_rate` fits the count component on reproducing individuals
only (`reproduced == true`) so zeros are not double-counted, reports the
combined hurdle AIC (`aic(count) + aic(repro)`), and
`predict_vital_rate` returns the unconditional expected fecundity
$P(\text{reproducing} \mid z) \times E[\text{seeds} \mid z, \text{reproducing}]$.

``` julia
fec_two_step = fit_vital_rate(
    FecundityModel,
    data,
    @formula(fecundity ~ size_t),
    distribution=Poisson_(),
    repro_formula=@formula(reproduced ~ size_t),
)

println("Two-step combined hurdle AIC = ", round(fec_two_step.aic, digits=2))
println("Separate reproduction model fitted? ", fec_two_step.prob_repro !== nothing)
```

    Two-step combined hurdle AIC = 2873.92
    Separate reproduction model fitted? true

## Predictions across size

``` julia
size_domain = collect(range(0.8, 10.5; length=200))
newdata = DataFrame(size_t=size_domain)

poisson_hat = predict_vital_rate(fec_poisson, size_domain)
negbin_hat = predict_vital_rate(fec_negbin, size_domain)
two_step_hat = predict_vital_rate(fec_two_step, size_domain)
repro_hat = GLM.predict(fec_two_step.prob_repro, newdata)
```

    200-element Vector{Union{Missing, Float64}}:
     0.013250302732333106
     0.01388379325350768
     0.014547124144801766
     0.015241657387810803
     0.015968812868156858
     0.016730070418457147
     0.017526971890720416
     0.018361123253593025
     0.01923419670918592
     0.02014793282346213
     ⋮
     0.9912707648740064
     0.9916710494054429
     0.9920531257913214
     0.9924178090854316
     0.9927658790419384
     0.9930980815372591
     0.9934151299444952
     0.9937177064610474
     0.9940064633901471

``` julia
p1 = scatter(
    data.size_t,
    data.fecundity,
    alpha=0.22,
    ms=2.5,
    color=:gray55,
    label="Observed counts",
    xlabel="Size at time t",
    ylabel="Seeds produced",
    title="Fecundity models",
)
plot!(p1, size_domain, poisson_hat, linewidth=3, color=:black, label="Poisson")
plot!(p1, size_domain, negbin_hat, linewidth=3, color=:royalblue, label="Negative binomial")
plot!(p1, size_domain, two_step_hat, linewidth=3, color=:firebrick, label="Two-step expected seeds")

p2 = scatter(
    data.size_t,
    Float64.(data.reproduced) .+ rand(Normal(0, 0.03), n),
    alpha=0.18,
    ms=2.5,
    color=:gray55,
    label="Observed reproduction",
    xlabel="Size at time t",
    ylabel="Probability of reproducing",
    title="Reproduction probability",
)
plot!(p2, size_domain, repro_hat, linewidth=3, color=:firebrick, label="Logistic reproduction fit")

plot(p1, p2, layout=(1, 2), size=(980, 380))
```

![](03_fecundity_files/figure-commonmark/cell-8-output-1.svg)

## Comparing fits

A quick empirical check is whether the fitted mean-variance relationship
is sensible. The negative-binomial or two-step specification usually
better captures the combination of many zeros and occasional very large
counts.

``` julia
comparison = DataFrame(
    model = ["Poisson", "Negative binomial", "Two-step hurdle (Poisson, combined)"],
    AIC = round.([fec_poisson.aic, fec_negbin.aic, fec_two_step.aic], digits=2),
)
comparison
```

<div><div style = "float: left;">3×2 DataFrame</div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                               |     AIC |
|----:|:------------------------------------|--------:|
|     | String                              | Float64 |
|   1 | Poisson                             | 4104.92 |
|   2 | Negative binomial                   |  2250.4 |
|   3 | Two-step hurdle (Poisson, combined) | 2873.92 |

```@raw html
</div>
```

## Summary

In this vignette we:

1.  fit a Poisson fecundity model,
2.  fit an overdispersed negative-binomial alternative,
3.  separated reproduction probability from seed production with
    `repro_formula`, and
4.  compared predicted fecundity curves across size.

For many structured population analyses, the two-step formulation is the
most biologically interpretable because it distinguishes flowering from
seed output conditional on flowering.

## References

- Caswell, H. (2001). *Matrix Population Models*. Sinauer.
- Ellner, S. P., Childs, D. Z., & Rees, M. (2016). *Data-Driven
  Modelling of Structured Populations*. Springer.
- Rees, M., Childs, D. Z., & Ellner, S. P. (2014). Building integral
  projection models: a user’s guide. *Journal of Animal Ecology*, 83,
  528-545.
