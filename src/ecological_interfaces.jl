"""
EcologicalInterfaces.jl adapter for VitalRateModels.jl.

Implements `EcologicalInterfaces.parameter_draws` and
`EcologicalInterfaces.draw_weights` on fitted vital-rate models
(`FittedSurvival`, `FittedGrowth`, `FittedFecundity`, `FittedRecruitment`),
enabling fitted demographic models (GLM, GAM, MixedModels) to feed directly
into `DecisionAnalysis.SampleBelief`.
"""

# ------------------------------------------------------------------------------
# Extensible statistical-model parameter hooks (overridden by GAM / MixedModels exts)
# ------------------------------------------------------------------------------

_model_coef(model) = Float64.(StatsBase.coef(model))
_model_vcov(model) = Matrix{Float64}(StatsBase.vcov(model))
_model_coefnames(model) = String.(StatsBase.coefnames(model))
_model_dof_residual(model) = Float64(StatsBase.dof_residual(model))

function _sanitize_param_name(raw::AbstractString, idx::Int)
    s = strip(String(raw))
    if s == "(Intercept)" || lowercase(s) == "intercept"
        return :intercept
    end
    # Replace non-alphanumeric runs with underscores and trim edges
    cleaned = replace(s, r"[^A-Za-z0-9_]+" => "_")
    cleaned = strip(cleaned, '_')
    if isempty(cleaned) || isdigit(first(cleaned))
        cleaned = "p_$(idx)_" * cleaned
    end
    return Symbol(cleaned)
end

function _unique_param_symbols(raw_names::AbstractVector{<:AbstractString},
                               prefix::Union{Nothing,Symbol,AbstractString})
    pref = prefix === nothing ? "" : string(prefix)
    syms = Vector{Symbol}(undef, length(raw_names))
    seen = Dict{Symbol,Int}()
    for (i, nm) in enumerate(raw_names)
        base_sym = _sanitize_param_name(nm, i)
        cand = isempty(pref) ? base_sym : Symbol(pref, base_sym)
        cnt = get(seen, cand, 0)
        if cnt > 0
            seen[cand] = cnt + 1
            cand = Symbol(cand, "_", cnt + 1)
        else
            seen[cand] = 1
        end
        syms[i] = cand
    end
    return syms
end

function _mvn_draws(rng::AbstractRNG, μ::AbstractVector{Float64},
                    Σ::AbstractMatrix{Float64}, n::Int)
    p = length(μ)
    size(Σ) == (p, p) ||
        throw(DimensionMismatch("vcov size $(size(Σ)) does not match coef length $p"))
    # Eigendecomposition of symmetrized covariance handles positive semi-definite vcov cleanly
    eig = eigen(Symmetric(0.5 .* (Σ .+ Σ')))
    eig_vals = max.(real.(eig.values), 0.0)
    L = real.(eig.vectors) * Diagonal(sqrt.(eig_vals))

    draws = Matrix{Float64}(undef, n, p)
    z = Vector{Float64}(undef, p)
    for i in 1:n
        randn!(rng, z)
        @views draws[i, :] .= μ .+ L * z
    end
    return draws
end

function _sigma_draws(rng::AbstractRNG, σ::Float64, df::Float64, n::Int)
    if !(isfinite(σ) && σ > 0.0)
        return fill(max(σ, 0.0), n)
    end
    if isfinite(df) && df > 0.0
        d = Chisq(df)
        return [σ * sqrt(df / rand(rng, d)) for _ in 1:n]
    end
    return fill(σ, n)
end

"""
    EcologicalInterfaces.parameter_draws(fitted::AbstractFittedVitalRate;
                                         n::Int=1000,
                                         rng::AbstractRNG=Random.default_rng(),
                                         prefix=nothing) -> NamedTuple

Draw `n` parameter realizations from a fitted vital-rate model as a column table
(`NamedTuple` of equal-length `Vector{Float64}` columns), consumable directly by
`DecisionAnalysis.SampleBelief`.

- For GLM and MixedModels fits, draws fixed-effect coefficients from the
  asymptotic multivariate normal ``\\mathcal{N}(\\hat{\\beta}, \\widehat{\\mathrm{Cov}}(\\hat{\\beta}))``.
- For GAM fits (via `VitalRateModelsGAMExt`), draws from the Bayesian posterior
  covariance ``\\mathcal{N}(\\hat{\\beta}, V_p)``.
- For `FittedGrowth` and `FittedRecruitment` with positive residual standard
  deviation `sigma`, includes a `:sigma` (or prefixed) column sampled from its
  scaled inverse-chi-squared posterior distribution.
- For `FittedFecundity` with a `prob_repro` hurdle sub-model, also includes the
  reproduction-probability coefficients prefixed with `repro_`.
"""
function EcologicalInterfaces.parameter_draws(fitted::AbstractFittedVitalRate;
                                              n::Int=1000,
                                              rng::AbstractRNG=Random.default_rng(),
                                              prefix::Union{Nothing,Symbol,AbstractString}=nothing)
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))

    β = _model_coef(fitted.model)
    Σ = _model_vcov(fitted.model)
    raw_names = _model_coefnames(fitted.model)
    syms = _unique_param_symbols(raw_names, prefix)
    mat = _mvn_draws(rng, β, Σ, n)

    cols = Pair{Symbol,Vector{Float64}}[syms[j] => mat[:, j] for j in eachindex(syms)]

    # Include residual sigma for Gaussian growth / recruitment models
    if (fitted isa FittedGrowth || fitted isa FittedRecruitment) && fitted.sigma > 0.0
        df = _model_dof_residual(fitted.model)
        sig_sym = prefix === nothing ? :sigma : Symbol(string(prefix), "sigma")
        if any(p -> p.first == sig_sym, cols)
            sig_sym = Symbol(sig_sym, "_resid")
        end
        push!(cols, sig_sym => _sigma_draws(rng, fitted.sigma, df, n))
    end

    # Include reproduction-probability sub-model draws when present on FittedFecundity
    if fitted isa FittedFecundity && fitted.prob_repro !== nothing
        β_r = _model_coef(fitted.prob_repro)
        Σ_r = _model_vcov(fitted.prob_repro)
        r_pref = prefix === nothing ? "repro_" : string(prefix) * "repro_"
        r_syms = _unique_param_symbols(_model_coefnames(fitted.prob_repro), r_pref)
        r_mat = _mvn_draws(rng, β_r, Σ_r, n)
        for j in eachindex(r_syms)
            push!(cols, r_syms[j] => r_mat[:, j])
        end
    end

    keys_t = Tuple(p.first for p in cols)
    vals_t = Tuple(p.second for p in cols)
    return NamedTuple{keys_t}(vals_t)
end

"""
    EcologicalInterfaces.draw_weights(fitted::AbstractFittedVitalRate; n::Int=1000) -> Vector{Float64}

Return uniform normalized weights `fill(1/n, n)` corresponding to
[`EcologicalInterfaces.parameter_draws`](@ref)`(fitted; n=n)`.
"""
function EcologicalInterfaces.draw_weights(fitted::AbstractFittedVitalRate; n::Int=1000)
    n >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    return fill(1.0 / n, n)
end
