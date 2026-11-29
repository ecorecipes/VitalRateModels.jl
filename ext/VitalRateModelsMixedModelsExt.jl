module VitalRateModelsMixedModelsExt

import VitalRateModels as VRM
using VitalRateModels: SurvivalModel, GrowthModel, FecundityModel, RecruitmentModel,
    FittedSurvival, FittedGrowth, FittedFecundity, FittedRecruitment,
    VitalRateDistribution, Gaussian, Binomial_, Poisson_, NegativeBinomial_,
    MixedModelsBackend
using DataFrames: DataFrame, nrow, propertynames
using Distributions: Normal, Bernoulli, Poisson
using GLM: IdentityLink, LogitLink, LogLink
import MixedModels
using MixedModels: MixedModel, LinearMixedModel, GeneralizedLinearMixedModel,
    RandomEffectsTerm, fit, fixef, fixefnames, vcov, aic, nobs, dof_residual, dispersion
using StatsModels: FormulaTerm

# ------------------------------------------------------------------------------
# Random-effects term detection
# ------------------------------------------------------------------------------

VRM._has_random_effects(::RandomEffectsTerm) = true

# ------------------------------------------------------------------------------
# Fitting helper (LMM for Gaussian, GLMM for Binomial/Poisson)
# ------------------------------------------------------------------------------

function _fit_mixed_model(formula::FormulaTerm, data::DataFrame,
                          distribution::VitalRateDistribution;
                          progress::Bool=false, kwargs...)
    if distribution isa Gaussian
        return fit(MixedModel, formula, data; progress=progress, kwargs...)
    elseif distribution isa Binomial_
        return fit(MixedModel, formula, data, Bernoulli(), LogitLink();
                   progress=progress, kwargs...)
    elseif distribution isa Poisson_
        return fit(MixedModel, formula, data, Poisson(), LogLink();
                   progress=progress, kwargs...)
    else
        throw(ArgumentError(
            "Distribution $(typeof(distribution)) is not supported by VitalRateModelsMixedModelsExt; " *
            "use Gaussian(), Binomial_(), or Poisson_()."))
    end
end

function _mixed_residual_sigma(m::LinearMixedModel)
    return Float64(dispersion(m))
end

_mixed_residual_sigma(::GeneralizedLinearMixedModel) = 0.0

# ------------------------------------------------------------------------------
# MixedModels backend fitting dispatches
# ------------------------------------------------------------------------------

function VRM._fit_vital_rate_backend(::MixedModelsBackend, ::Type{SurvivalModel},
                                     data::DataFrame, formula::FormulaTerm;
                                     distribution::VitalRateDistribution=Binomial_(),
                                     progress::Bool=false, kwargs...)
    m = _fit_mixed_model(formula, data, distribution; progress=progress, kwargs...)
    return FittedSurvival(m, formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

function VRM._fit_vital_rate_backend(::MixedModelsBackend, ::Type{GrowthModel},
                                     data::DataFrame, formula::FormulaTerm;
                                     distribution::VitalRateDistribution=Gaussian(),
                                     progress::Bool=false, kwargs...)
    m = _fit_mixed_model(formula, data, distribution; progress=progress, kwargs...)
    σ = distribution isa Gaussian ? _mixed_residual_sigma(m) : 0.0
    return FittedGrowth(m, σ, formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

function VRM._fit_vital_rate_backend(::MixedModelsBackend, ::Type{FecundityModel},
                                     data::DataFrame, formula::FormulaTerm;
                                     distribution::VitalRateDistribution=Poisson_(),
                                     repro_formula::Union{Nothing,FormulaTerm}=nothing,
                                     progress::Bool=false, kwargs...)
    m = _fit_mixed_model(formula, data, distribution; progress=progress, kwargs...)
    prob_repro = if repro_formula !== nothing
        _fit_mixed_model(repro_formula, data, Binomial_(); progress=progress, kwargs...)
    else
        nothing
    end
    return FittedFecundity(m, formula, distribution, Float64(aic(m)), Int(nobs(m)), prob_repro)
end

function VRM._fit_vital_rate_backend(::MixedModelsBackend, ::Type{RecruitmentModel},
                                     data::DataFrame, formula::FormulaTerm;
                                     distribution::VitalRateDistribution=Gaussian(),
                                     progress::Bool=false, kwargs...)
    m = _fit_mixed_model(formula, data, distribution; progress=progress, kwargs...)
    σ = distribution isa Gaussian ? _mixed_residual_sigma(m) : 0.0
    return FittedRecruitment(m, σ, formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

# ------------------------------------------------------------------------------
# Prediction (supports both group-conditional and population-level marginal)
# ------------------------------------------------------------------------------

function _unseen_level(levels)
    T = eltype(levels)
    if T <: AbstractString
        cand = "__vrm_population__"
        while cand in levels
            cand *= "_"
        end
        return cand
    elseif T <: Symbol
        cand = :__vrm_population__
        while cand in levels
            cand = Symbol(cand, :_)
        end
        return cand
    elseif T <: Integer
        cand = typemin(T)
        while cand in levels
            cand += one(T)
        end
        return cand
    else
        # Fallback for custom/Categorical level types
        return "__vrm_population__"
    end
end

function _prepare_mixed_newdata(model::MixedModel, newdata::DataFrame)
    df = copy(newdata)
    n = nrow(df)
    existing = Set(propertynames(df))

    # MixedModels.predict requires the response column to exist with non-missing numbers
    lhs = model.formula.lhs
    if hasproperty(lhs, :sym) && !(lhs.sym in existing)
        df[!, lhs.sym] = zeros(Float64, n)
        push!(existing, lhs.sym)
    end

    # When grouping columns (e.g. year, site) are omitted (such as meshpoint
    # predictions for IPM kernel construction), populate an unseen level so
    # `new_re_levels = :population` evaluates the population-average response.
    for rt in model.reterms
        gsym = rt.trm.sym
        if !(gsym in existing)
            sentinel = _unseen_level(rt.levels)
            df[!, gsym] = fill(sentinel, n)
            push!(existing, gsym)
        end
    end

    return df
end

function VRM._predict_model(model::MixedModel, newdata::DataFrame;
                            new_re_levels::Symbol=:population,
                            type::Union{Nothing,Symbol}=nothing,
                            kwargs...)
    df = _prepare_mixed_newdata(model, newdata)
    preds = if type === nothing
        MixedModels.predict(model, df; new_re_levels=new_re_levels, kwargs...)
    else
        MixedModels.predict(model, df; new_re_levels=new_re_levels, type=type, kwargs...)
    end
    return Float64.(preds)
end

# ------------------------------------------------------------------------------
# EcologicalInterfaces parameter-draw hooks (fixed-effect coefficients & vcov)
# ------------------------------------------------------------------------------

VRM._model_coef(model::MixedModel) = Float64.(fixef(model))
VRM._model_vcov(model::MixedModel) = Matrix{Float64}(vcov(model))
VRM._model_coefnames(model::MixedModel) = String.(fixefnames(model))
VRM._model_dof_residual(model::MixedModel) = Float64(dof_residual(model))

end # module VitalRateModelsMixedModelsExt
