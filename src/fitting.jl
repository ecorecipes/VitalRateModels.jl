"""
Vital rate fitting using GLM.jl (core), GAM.jl (extension), and MixedModels.jl (extension).

Core fitting functionality for survival, growth, fecundity, and recruitment
models. GAM and mixed-effects extensions are loaded automatically via package
extensions when `GAM` or `MixedModels` are loaded.
"""

# --- Backend resolution & formula inspection hooks ---

function _resolve_backend(backend, formula)
    if backend === nothing || backend === :auto
        return _detect_backend(formula)
    elseif backend isa AbstractFittingBackend
        return backend
    elseif backend isa Symbol
        if backend === :glm
            return GLMBackend()
        elseif backend === :gam
            return GAMBackend()
        elseif backend in (:mixed, :mixedmodels, :lmm, :glmm)
            return MixedModelsBackend()
        else
            throw(ArgumentError("Unknown fitting backend :$backend. Use :auto, :glm, :gam, or :mixed."))
        end
    else
        throw(ArgumentError("Unsupported backend specification of type $(typeof(backend))."))
    end
end

_has_random_effects(t) = false
_has_random_effects(t::FunctionTerm) = (t.f === (|)) || any(_has_random_effects, t.args)
_has_random_effects(t::Tuple) = any(_has_random_effects, t)
_has_random_effects(t::MatrixTerm) = any(_has_random_effects, t.terms)
_has_random_effects(f::FormulaTerm) = _has_random_effects(f.rhs)

_is_smooth_term(t) = false
_has_smooth_terms(t::Tuple) = any(_has_smooth_terms, t)
_has_smooth_terms(t::MatrixTerm) = any(_has_smooth_terms, t.terms)
_has_smooth_terms(t) = _is_smooth_term(t)
_has_smooth_terms(f::FormulaTerm) = _has_smooth_terms(f.rhs)

function _detect_backend(formula)
    _has_smooth_terms(formula) && return GAMBackend()
    _has_random_effects(formula) && return MixedModelsBackend()
    return GLMBackend()
end

# Informative fallbacks if extension packages have not been loaded yet
function _fit_vital_rate_backend(
        ::GAMBackend, ::Type{T}, data::DataFrame,
        formula; kwargs...
    ) where {T <: AbstractVitalRateModel}
    error("Fitting vital rates with the GAM backend requires loading GAM.jl (`using GAM`).")
end

function _fit_vital_rate_backend(
        ::MixedModelsBackend, ::Type{T}, data::DataFrame,
        formula; kwargs...
    ) where {T <: AbstractVitalRateModel}
    error("Fitting vital rates with the MixedModels backend requires loading MixedModels.jl (`using MixedModels`).")
end

# --- Public fit_vital_rate API ---

"""
    fit_vital_rate(::Type{SurvivalModel}, data::DataFrame, formula;
                   distribution=Binomial_(), backend=:auto, kwargs...)

Fit a survival model from demographic data.

# Arguments
- `data`: DataFrame with response and predictor columns
- `formula`: StatsModels `FormulaTerm` or `GAM.GamFormula` (e.g., `@formula(survived ~ size_t)`,
  `@formula(survived ~ s(size_t))` with `GAM`, or
  `@formula(survived ~ size_t + (1 | year))` with `MixedModels`)
- `distribution`: Distribution family (default: `Binomial_()` for logistic regression)
- `backend`: `:auto` (detect from formula), `:glm` / `GLMBackend()`,
  `:gam` / `GAMBackend()`, or `:mixed` / `MixedModelsBackend()`

# Returns
A `FittedSurvival` object.
"""
function fit_vital_rate(
        ::Type{SurvivalModel}, data::DataFrame, formula;
        distribution::VitalRateDistribution = Binomial_(),
        backend = :auto, kwargs...
    )
    b = _resolve_backend(backend, formula)
    return _fit_vital_rate_backend(
        b, SurvivalModel, data, formula;
        distribution = distribution, kwargs...
    )
end

"""
    fit_vital_rate(::Type{GrowthModel}, data::DataFrame, formula;
                   distribution=Gaussian(), backend=:auto, kwargs...)

Fit a growth model (size at t+1 given size at t).
"""
function fit_vital_rate(
        ::Type{GrowthModel}, data::DataFrame, formula;
        distribution::VitalRateDistribution = Gaussian(),
        backend = :auto, kwargs...
    )
    b = _resolve_backend(backend, formula)
    return _fit_vital_rate_backend(
        b, GrowthModel, data, formula;
        distribution = distribution, kwargs...
    )
end

"""
    fit_vital_rate(::Type{FecundityModel}, data::DataFrame, formula;
                   distribution=Poisson_(), repro_formula=nothing,
                   backend=:auto, kwargs...)

Fit a fecundity model with optional separate P(reproducing) model.
"""
function fit_vital_rate(
        ::Type{FecundityModel}, data::DataFrame, formula;
        distribution::VitalRateDistribution = Poisson_(),
        repro_formula = nothing,
        backend = :auto, kwargs...
    )
    b = _resolve_backend(backend, formula)
    return _fit_vital_rate_backend(
        b, FecundityModel, data, formula;
        distribution = distribution,
        repro_formula = repro_formula, kwargs...
    )
end

"""
    fit_vital_rate(::Type{RecruitmentModel}, data::DataFrame, formula;
                   distribution=Gaussian(), backend=:auto, kwargs...)

Fit an offspring/recruit size distribution model.
"""
function fit_vital_rate(
        ::Type{RecruitmentModel}, data::DataFrame, formula;
        distribution::VitalRateDistribution = Gaussian(),
        backend = :auto, kwargs...
    )
    b = _resolve_backend(backend, formula)
    return _fit_vital_rate_backend(
        b, RecruitmentModel, data, formula;
        distribution = distribution, kwargs...
    )
end

# --- GLM backend implementations ---

function _fit_vital_rate_backend(
        ::GLMBackend, ::Type{SurvivalModel}, data::DataFrame,
        formula::FormulaTerm;
        distribution::VitalRateDistribution = Binomial_()
    )
    glm_dist, link = _get_glm_family(distribution)
    m = glm(formula, data, glm_dist, link)
    return FittedSurvival(m, formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

function _fit_vital_rate_backend(
        ::GLMBackend, ::Type{GrowthModel}, data::DataFrame,
        formula::FormulaTerm;
        distribution::VitalRateDistribution = Gaussian()
    )
    glm_dist, link = _get_glm_family(distribution)
    m = glm(formula, data, glm_dist, link)
    σ = distribution isa Gaussian ? sqrt(deviance(m) / dof_residual(m)) : 0.0
    return FittedGrowth(m, Float64(σ), formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

function _repro_subset(data::DataFrame, repro_formula)
    lhs = hasproperty(repro_formula, :lhs) ? repro_formula.lhs : nothing
    col = if lhs isa Symbol
        lhs
    elseif lhs !== nothing && hasproperty(lhs, :sym)
        lhs.sym
    else
        nothing
    end
    if col !== nothing && col in propertynames(data)
        vals = data[!, col]
        mask = [(!ismissing(v)) && (v === true || (v isa Real && v > 0)) for v in vals]
        any(mask) || throw(
            ArgumentError(
                "No positive/true observations in reproduction column :$col for hurdle fecundity count model"
            )
        )
        return data[mask, :]
    end
    return data
end

function _fit_vital_rate_backend(
        ::GLMBackend, ::Type{FecundityModel}, data::DataFrame,
        formula::FormulaTerm;
        distribution::VitalRateDistribution = Poisson_(),
        repro_formula::Union{Nothing, FormulaTerm} = nothing
    )
    count_data = repro_formula !== nothing ? _repro_subset(data, repro_formula) : data
    m = if distribution isa NegativeBinomial_
        negbin(formula, count_data, LogLink())
    else
        glm_dist, link = _get_glm_family(distribution)
        glm(formula, count_data, glm_dist, link)
    end

    prob_repro = if repro_formula !== nothing
        glm(repro_formula, data, Bernoulli(), LogitLink())
    else
        nothing
    end

    total_aic = prob_repro !== nothing ? Float64(aic(m)) + Float64(aic(prob_repro)) : Float64(aic(m))
    return FittedFecundity(m, formula, distribution, total_aic, Int(nobs(m)), prob_repro)
end

function _fit_vital_rate_backend(
        ::GLMBackend, ::Type{RecruitmentModel}, data::DataFrame,
        formula::FormulaTerm;
        distribution::VitalRateDistribution = Gaussian()
    )
    glm_dist, link = _get_glm_family(distribution)
    m = glm(formula, data, glm_dist, link)
    σ = distribution isa Gaussian ? sqrt(deviance(m) / dof_residual(m)) : 0.0
    return FittedRecruitment(m, Float64(σ), formula, distribution, Float64(aic(m)), Int(nobs(m)))
end

# --- Prediction ---

# Extensible prediction hook: overridden by GAM and MixedModels extensions
_predict_model(model, newdata::DataFrame; kwargs...) = Float64.(GLM.predict(model, newdata))

"""
    predict_vital_rate(fitted::AbstractFittedVitalRate, newdata::DataFrame; kwargs...)

Predict vital rate values on the response scale for new data.
"""
function predict_vital_rate(fitted::AbstractFittedVitalRate, newdata::DataFrame; kwargs...)
    return _predict_model(fitted.model, newdata; kwargs...)
end

function predict_vital_rate(fitted::FittedFecundity, newdata::DataFrame; kwargs...)
    pred = _predict_model(fitted.model, newdata; kwargs...)
    if fitted.prob_repro !== nothing
        p_rep = _predict_model(fitted.prob_repro, newdata; kwargs...)
        return pred .* p_rep
    end
    return pred
end

"""
    predict_vital_rate(fitted::AbstractFittedVitalRate, x::AbstractVector;
                       predictor_name::Symbol=:size_t, kwargs...)

Predict vital rate values for a vector of predictor values.
Convenience method that wraps values into a DataFrame.
"""
function predict_vital_rate(
        fitted::AbstractFittedVitalRate, x::AbstractVector;
        predictor_name::Symbol = :size_t, kwargs...
    )
    df = DataFrame(predictor_name => x)
    return predict_vital_rate(fitted, df; kwargs...)
end

"""
    predict_vital_rate(fitted::FittedGrowth, x::AbstractVector, y::AbstractVector;
                       predictor_name::Symbol=:size_t, kwargs...)

Predict growth kernel: P(size_t+1 = y | size_t = x) for Gaussian growth.
Returns a matrix of size (length(y), length(x)).
"""
function predict_vital_rate(
        fitted::FittedGrowth, x::AbstractVector, y::AbstractVector;
        predictor_name::Symbol = :size_t, kwargs...
    )
    μ = predict_vital_rate(fitted, x; predictor_name = predictor_name, kwargs...)
    σ = fitted.sigma
    kernel = zeros(length(y), length(x))
    for (j, μj) in enumerate(μ)
        d = Normal(μj, σ)
        for (i, yi) in enumerate(y)
            kernel[i, j] = pdf(d, yi)
        end
    end
    return kernel
end

# --- Internal helpers ---

"""Map VitalRateDistribution to GLM.jl distribution and link."""
function _get_glm_family(dist::VitalRateDistribution)
    if dist isa Gaussian
        return Normal(), IdentityLink()
    elseif dist isa Binomial_
        return Bernoulli(), LogitLink()
    elseif dist isa Poisson_
        return Poisson(), LogLink()
    elseif dist isa NegativeBinomial_
        return NegativeBinomial(), LogLink()
    elseif dist isa Union{ZeroInflatedPoisson, ZeroInflatedNegBin, TruncatedPoisson, TruncatedNegBin}
        throw(ArgumentError("$(typeof(dist)) fitting is not implemented by the GLM backend; use Poisson_()/NegativeBinomial_() or an extension backend that supports $(typeof(dist))."))
    else
        throw(ArgumentError("Unsupported vital-rate distribution $(typeof(dist))."))
    end
end
