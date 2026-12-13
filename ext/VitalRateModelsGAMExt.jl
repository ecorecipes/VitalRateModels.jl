module VitalRateModelsGAMExt

import VitalRateModels as VRM
using VitalRateModels: SurvivalModel, GrowthModel, FecundityModel, RecruitmentModel,
    FittedSurvival, FittedGrowth, FittedFecundity, FittedRecruitment,
    VitalRateDistribution, Gaussian, Binomial_, Poisson_, NegativeBinomial_,
    GAMBackend, AbstractFittedVitalRate
using DataFrames: DataFrame
using Distributions: Normal, Bernoulli, Poisson
import EcologicalInterfaces
import GAM
using GLM: IdentityLink, LogitLink, LogLink
using Random: AbstractRNG, default_rng
using StatsModels: FormulaTerm, FunctionTerm

# ------------------------------------------------------------------------------
# Smooth term detection for automatic GAMBackend dispatch
# ------------------------------------------------------------------------------

const _GAM_SMOOTH_FNS = (
    GAM.s, GAM.te, GAM.ti, GAM.t2,
    GAM.cr, GAM.tp, GAM.ts, GAM.cs, GAM.cc, GAM.ps, GAM.cps,
)

VRM._is_smooth_term(::GAM.SmoothTerm) = true
VRM._is_smooth_term(::GAM.SmoothSpec) = true
function VRM._is_smooth_term(t::FunctionTerm)
    return (t.f in _GAM_SMOOTH_FNS) || any(VRM._is_smooth_term, t.args)
end
VRM._detect_backend(::GAM.GamFormula) = GAMBackend()

const _GAMFormula = Union{FormulaTerm, GAM.GamFormula}

# ------------------------------------------------------------------------------
# Family mapping
# ------------------------------------------------------------------------------

function _get_gam_family(dist::VitalRateDistribution)
    if dist isa Gaussian
        return Normal(), IdentityLink()
    elseif dist isa Binomial_
        return Bernoulli(), LogitLink()
    elseif dist isa Poisson_
        return Poisson(), LogLink()
    elseif dist isa NegativeBinomial_
        return GAM.NegBinFamily(), LogLink()
    else
        throw(ArgumentError("Distribution $(typeof(dist)) is not supported by VitalRateModelsGAMExt; use Gaussian(), Binomial_(), Poisson_(), or NegativeBinomial_()."))
    end
end

function _gam_residual_sigma(m::GAM.GamModel)
    df_res = GAM.dof_residual(m)
    if isfinite(df_res) && df_res > 0
        return sqrt(max(GAM.deviance(m), 0.0) / df_res)
    end
    return sqrt(max(m.scale, 0.0))
end

function _fit_gam_model(
        formula::_GAMFormula, data::DataFrame, family, link, method::Symbol; kwargs...
    )
    m = GAM.gam(formula, data; family = family, link = link, method = method, kwargs...)
    if m isa GAM.GamModel
        return m
    end
    throw(
        ArgumentError(
            "GAM formula produced $(typeof(m)), which is not supported by VitalRateModelsGAMExt; expected a GAM.GamModel.",
        ),
    )
end

# ------------------------------------------------------------------------------
# GAM backend fitting dispatches
# ------------------------------------------------------------------------------

function VRM._fit_vital_rate_backend(
        ::GAMBackend, ::Type{SurvivalModel}, data::DataFrame,
        formula::_GAMFormula;
        distribution::VitalRateDistribution = Binomial_(),
        method::Symbol = :REML, kwargs...
    )
    family, link = _get_gam_family(distribution)
    m = _fit_gam_model(formula, data, family, link, method; kwargs...)
    return FittedSurvival(m, formula, distribution, Float64(GAM.aic(m)), Int(GAM.nobs(m)))
end

function VRM._fit_vital_rate_backend(
        ::GAMBackend, ::Type{GrowthModel}, data::DataFrame,
        formula::_GAMFormula;
        distribution::VitalRateDistribution = Gaussian(),
        method::Symbol = :REML, kwargs...
    )
    family, link = _get_gam_family(distribution)
    m = _fit_gam_model(formula, data, family, link, method; kwargs...)
    σ = distribution isa Gaussian ? _gam_residual_sigma(m) : 0.0
    return FittedGrowth(m, Float64(σ), formula, distribution, Float64(GAM.aic(m)), Int(GAM.nobs(m)))
end

function VRM._fit_vital_rate_backend(
        ::GAMBackend, ::Type{FecundityModel}, data::DataFrame,
        formula::_GAMFormula;
        distribution::VitalRateDistribution = Poisson_(),
        repro_formula::Union{Nothing, _GAMFormula} = nothing,
        method::Symbol = :REML, kwargs...
    )
    family, link = _get_gam_family(distribution)
    count_data = repro_formula !== nothing ? VRM._repro_subset(data, repro_formula) : data
    m = _fit_gam_model(formula, count_data, family, link, method; kwargs...)
    prob_repro = if repro_formula !== nothing
        _fit_gam_model(repro_formula, data, Bernoulli(), LogitLink(), method; kwargs...)
    else
        nothing
    end
    total_aic = prob_repro !== nothing ? Float64(GAM.aic(m)) + Float64(GAM.aic(prob_repro)) : Float64(GAM.aic(m))
    return FittedFecundity(m, formula, distribution, total_aic, Int(GAM.nobs(m)), prob_repro)
end

function VRM._fit_vital_rate_backend(
        ::GAMBackend, ::Type{RecruitmentModel}, data::DataFrame,
        formula::_GAMFormula;
        distribution::VitalRateDistribution = Gaussian(),
        method::Symbol = :REML, kwargs...
    )
    family, link = _get_gam_family(distribution)
    m = _fit_gam_model(formula, data, family, link, method; kwargs...)
    σ = distribution isa Gaussian ? _gam_residual_sigma(m) : 0.0
    return FittedRecruitment(m, Float64(σ), formula, distribution, Float64(GAM.aic(m)), Int(GAM.nobs(m)))
end

# ------------------------------------------------------------------------------
# Prediction & kernel helper dispatches
# ------------------------------------------------------------------------------

function VRM._predict_model(
        model::GAM.GamModel, newdata::DataFrame;
        type::Symbol = :response, kwargs...
    )
    return Float64.(GAM.predict(model, newdata; type = type))
end

VRM._negbin_r(model::GAM.GamModel) = Float64(model.family.theta)

# ------------------------------------------------------------------------------
# Parameter-draw hooks (Bayesian posterior covariance Vp from GAM.jl)
# ------------------------------------------------------------------------------

VRM._model_coef(model::GAM.GamModel) = Float64.(GAM.coef(model))
VRM._model_vcov(model::GAM.GamModel) = Matrix{Float64}(GAM.vcov(model))
VRM._model_coefnames(model::GAM.GamModel) = String.(GAM.coefnames(model))
VRM._model_dof_residual(model::GAM.GamModel) = Float64(GAM.dof_residual(model))

end # module VitalRateModelsGAMExt
