using Test
using VitalRateModels
using DataFrames
using Distributions
using EcologicalInterfaces
using Statistics
using StatsModels
using Random
using GLM: coef, dof, loglikelihood, nobs, vcov
using StructuredPopulationCore: ContinuousDomain, meshpoints

@testset "VitalRateModels" begin

    @testset "Types" begin
        @test SurvivalModel() isa AbstractVitalRateModel
        @test GrowthModel() isa AbstractVitalRateModel
        @test FecundityModel() isa AbstractVitalRateModel
        @test RecruitmentModel() isa AbstractVitalRateModel
        @test Gaussian() isa VitalRateDistribution
        @test Binomial_() isa VitalRateDistribution
        @test Poisson_() isa VitalRateDistribution
    end

    # Generate test data
    n = 200
    size_t = clamp.(randn(n) .* 2 .+ 5, 0.1, Inf)
    survived = [rand() < 1 / (1 + exp(-(s - 5))) for s in size_t]
    size_t1 = size_t .+ randn(n) .* 0.5 .+ 0.3
    fecundity = [max(0, round(Int, exp(0.5 * s - 2) + randn())) for s in size_t]

    data = DataFrame(
        size_t = size_t,
        size_t1 = size_t1,
        survived = survived,
        fecundity = fecundity
    )

    @testset "Fitting" begin
        surv = fit_vital_rate(SurvivalModel, data, @formula(survived ~ size_t))
        @test surv isa FittedSurvival
        @test surv.n_obs == n
        @test isfinite(surv.aic)

        growth = fit_vital_rate(GrowthModel, data, @formula(size_t1 ~ size_t))
        @test growth isa FittedGrowth
        @test growth.sigma > 0

        recruitment = fit_vital_rate(RecruitmentModel, data, @formula(size_t1 ~ size_t))
        @test recruitment isa FittedRecruitment
        @test recruitment.sigma > 0

        fec = fit_vital_rate(
            FecundityModel, data, @formula(fecundity ~ size_t);
            distribution = Poisson_()
        )
        @test fec isa FittedFecundity
    end

    @testset "Prediction" begin
        surv = fit_vital_rate(SurvivalModel, data, @formula(survived ~ size_t))
        pred = predict_vital_rate(surv, [3.0, 5.0, 7.0])
        @test length(pred) == 3
        @test all(0 .<= pred .<= 1)

        growth = fit_vital_rate(GrowthModel, data, @formula(size_t1 ~ size_t))
        kernel = predict_vital_rate(growth, [4.0, 5.0, 6.0], [4.0, 5.0, 6.0])
        @test size(kernel) == (3, 3)
        @test all(kernel .>= 0)
    end

    @testset "Model selection" begin
        formulas = [
            @formula(survived ~ size_t),
            @formula(survived ~ size_t + size_t^2),
        ]
        result = modelsearch(SurvivalModel, data, formulas)
        @test result isa ModelComparisonResult
        @test length(result.models) == 2
        @test length(result.aic_values) == 2
        @test length(result.bic_values) == 2
        @test result.best_idx in 1:2
        @test sum(result.weights) ≈ 1.0 atol = 1.0e-10
        @test all(result.delta_aic .>= 0)

        best = best_model(result)
        @test best isa FittedSurvival

        rng = MersenneTwister(1)
        n_bic = 25
        x_bic = collect(range(-1.0, 1.0; length = n_bic))
        y_bic = 0.05 .* x_bic .+ 0.02 .* x_bic .^ 2 .+ 0.45 .* randn(rng, n_bic)
        bic_data = DataFrame(x = x_bic, y = y_bic)
        bic_formulas = [
            @formula(y ~ x),
            @formula(y ~ x + x^2),
            @formula(y ~ x + x^2 + x^3),
            @formula(y ~ x + x^2 + x^3 + x^4),
        ]

        aic_result = modelsearch(GrowthModel, bic_data, bic_formulas; criterion = :aic)
        bic_result = modelsearch(GrowthModel, bic_data, bic_formulas; criterion = :bic)
        @test aic_result.criterion == :aic
        @test bic_result.criterion == :bic
        @test aic_result.criterion_values == aic_result.aic_values
        @test bic_result.criterion_values == bic_result.bic_values
        @test sortperm(aic_result.criterion_values) != sortperm(bic_result.criterion_values)
        first_model = bic_result.models[1].model
        k = dof(first_model)
        logL = loglikelihood(first_model)
        nobs_model = nobs(first_model)
        @test bic_result.bic_values[1] ≈ (k * log(nobs_model) - 2 * logL) atol = 1.0e-8

        poly_result = modelsearch(GrowthModel, bic_data, :y, [:x]; max_order = 3)
        @test poly_result isa ModelComparisonResult
        @test length(poly_result.models) == 3
        @test best_model(poly_result) isa FittedGrowth
    end


    @testset "Unsupported distribution errors" begin
        @test_throws ArgumentError fit_vital_rate(
            FecundityModel, data, @formula(fecundity ~ size_t);
            distribution = ZeroInflatedPoisson()
        )
        @test_throws ArgumentError fit_vital_rate(
            FecundityModel, data, @formula(fecundity ~ size_t);
            distribution = ZeroInflatedNegBin()
        )
        @test_throws ArgumentError fit_vital_rate(
            FecundityModel, data, @formula(fecundity ~ size_t);
            distribution = TruncatedPoisson()
        )
        @test_throws ArgumentError fit_vital_rate(
            FecundityModel, data, @formula(fecundity ~ size_t);
            distribution = TruncatedNegBin()
        )
    end

    @testset "Kernel and matrix construction" begin
        surv = fit_vital_rate(SurvivalModel, data, @formula(survived ~ size_t))
        growth_low = fit_vital_rate(GrowthModel, data, @formula(size_t1 ~ size_t))

        recruit_rng = MersenneTwister(11)
        recruit_x = repeat([1.0, 2.0, 3.0, 4.0], inner = 80)
        recruit_df_narrow = DataFrame(size_t = recruit_x, recruit_size = 1.5 .+ 0.1 .* randn(recruit_rng, length(recruit_x)))
        recruit_df_wide = DataFrame(size_t = recruit_x, recruit_size = 1.5 .+ 1.5 .* randn(recruit_rng, length(recruit_x)))
        fec_df = DataFrame(size_t = recruit_x, fecundity = round.(Int, 2 .+ recruit_x .+ abs.(randn(recruit_rng, length(recruit_x)))))
        fec = fit_vital_rate(FecundityModel, fec_df, @formula(fecundity ~ size_t); distribution = Poisson_())
        recruitment_narrow = fit_vital_rate(RecruitmentModel, recruit_df_narrow, @formula(recruit_size ~ size_t))
        recruitment_wide = fit_vital_rate(RecruitmentModel, recruit_df_wide, @formula(recruit_size ~ size_t))
        dom = ContinuousDomain(minimum(recruit_x), maximum(recruit_x), 40)
        F_narrow = vital_rates_to_kernel(fec, recruitment_narrow, dom)
        F_wide = vital_rates_to_kernel(fec, recruitment_wide, dom)
        mesh = meshpoints(dom)
        col = size(F_narrow, 2) ÷ 2
        mean_narrow = sum(mesh .* F_narrow[:, col]) / sum(F_narrow[:, col])
        var_narrow = sum(((mesh .- mean_narrow) .^ 2) .* F_narrow[:, col]) / sum(F_narrow[:, col])
        mean_wide = sum(mesh .* F_wide[:, col]) / sum(F_wide[:, col])
        var_wide = sum(((mesh .- mean_wide) .^ 2) .* F_wide[:, col]) / sum(F_wide[:, col])
        @test var_wide > var_narrow

        stages = [2.0, 3.5, 5.0]
        U = vital_rates_to_matrix(surv, growth_low, stages)
        A = vital_rates_to_matrix(surv, growth_low, fec, recruitment_narrow, stages)
        @test size(U) == (3, 3)
        @test size(A) == (3, 3)
        @test all(A .>= 0)
        @test any(A[1, :] .> U[1, :])
        @test all(vec(sum(U; dims = 1)) .<= predict_vital_rate(surv, stages) .+ 1.0e-8)
    end

    @testset "Data preparation" begin
        # Test StageFrame creation
        sf = create_stageframe(
            stage_names = [:seed, :small, :large],
            sizes = [0.0, 5.0, 20.0],
            reproductive = [false, false, true],
        )
        @test sf isa StageFrame
        @test length(sf.stage_names) == 3
        @test sf.reproductive == [false, false, true]

        # Test verticalize
        wide = DataFrame(
            id = 1:5,
            size_y1 = [1.0, 2.0, 3.0, 4.0, 5.0],
            size_y2 = [1.5, 2.5, 3.5, 4.5, 5.5],
            size_y3 = [2.0, 3.0, 4.0, 5.0, 6.0],
        )
        long = verticalize(
            wide; id_col = :id,
            size_cols = [:size_y1, :size_y2, :size_y3]
        )
        @test nrow(long) == 10  # 5 individuals × 2 transitions
        @test :size_t in propertynames(long)
        @test :size_t1 in propertynames(long)
        @test :survived in propertynames(long)
        @test all(long.survived)

        # VitalRateModels-001: alive-at-t check under both missing-coded and 0-coded deaths,
        # and preservation of missing fecundity
        wide_deaths_zero = DataFrame(
            id = 1:3,
            size_y1 = [2.0, 3.0, 4.0],
            size_y2 = [0.0, 3.5, 4.5],
            size_y3 = [0.0, 0.0, 5.0],
            size_y4 = [0.0, 0.0, 5.5],
            fec_y1 = Union{Float64, Missing}[missing, 2.0, 5.0],
            fec_y2 = Union{Float64, Missing}[missing, missing, 6.0],
            fec_y3 = Union{Float64, Missing}[missing, missing, 7.0],
        )
        long_zero = verticalize(
            wide_deaths_zero; id_col = :id,
            size_cols = [:size_y1, :size_y2, :size_y3, :size_y4],
            fec_cols = [:fec_y1, :fec_y2, :fec_y3],
        )
        # id 1: dies in y1->y2 (1 row); id 2: survives y1->y2, dies y2->y3 (2 rows); id 3: 3 rows => 6 total
        @test nrow(long_zero) == 6
        @test count(!, long_zero.survived) == 2
        @test all(ismissing, long_zero.size_t1[.!long_zero.survived])
        @test ismissing(long_zero.fecundity[1])

        wide_deaths_miss = DataFrame(
            id = 1:3,
            size_y1 = Union{Float64, Missing}[2.0, 3.0, 4.0],
            size_y2 = Union{Float64, Missing}[missing, 3.5, 4.5],
            size_y3 = Union{Float64, Missing}[missing, missing, 5.0],
            size_y4 = Union{Float64, Missing}[missing, missing, 5.5],
        )
        long_miss = verticalize(
            wide_deaths_miss; id_col = :id,
            size_cols = [:size_y1, :size_y2, :size_y3, :size_y4],
        )
        @test nrow(long_miss) == 6
        @test count(!, long_miss.survived) == 2

        # Tutorial-05 simulation: logit(s) = -2 + 0.5*z, 400 individuals, 5 intervals, 0-coded deaths
        rng_v = MersenneTwister(12345)
        n_ind = 400
        n_yrs = 6
        sz_mat = zeros(n_ind, n_yrs)
        sz_mat[:, 1] .= 1.0 .+ 7.0 .* rand(rng_v, n_ind)
        for i in 1:n_ind
            for t in 1:(n_yrs - 1)
                sz_mat[i, t] <= 0 && break
                p_surv = 1.0 / (1.0 + exp(-(-2.0 + 0.5 * sz_mat[i, t])))
                if rand(rng_v) < p_surv
                    sz_mat[i, t + 1] = max(0.5, sz_mat[i, t] + 0.3 + 0.4 * randn(rng_v))
                else
                    sz_mat[i, t + 1] = 0.0
                end
            end
        end
        wide_sim = DataFrame(id = 1:n_ind)
        scols = Symbol[]
        for t in 1:n_yrs
            c = Symbol(:size_y, t)
            wide_sim[!, c] = sz_mat[:, t]
            push!(scols, c)
        end
        long_sim = verticalize(wide_sim; id_col = :id, size_cols = scols)
        s_fit_sim = fit_vital_rate(SurvivalModel, long_sim, @formula(survived ~ size_t))
        β_sim = coef(s_fit_sim.model)
        @test isapprox(β_sim[1], -2.0; atol = 0.5)
        @test isapprox(β_sim[2], 0.5; atol = 0.12)

        # Test validation
        @test validate_demographic_data(data) == true
        data_missing = DataFrame(size_t = [1.0, missing, 3.0], survived = [true, false, true], fecundity = [0, 1, 2])
        @test validate_demographic_data(data_missing) == false
        # VitalRateModels-004 / -008: zero size & post-death rows flagged
        data_zero = DataFrame(size_t = [1.0, 0.0, 3.0], survived = [true, false, true], fecundity = [0, 0, 2])
        @test validate_demographic_data(data_zero) == false
        data_post_death = DataFrame(
            individual = [1, 1, 2], year = [1, 2, 1],
            size_t = [2.0, 1.0, 3.0], survived = [false, false, true]
        )
        @test validate_demographic_data(data_post_death) == false
    end

    @testset "EcologicalInterfaces parameter_draws & draw_weights" begin
        rng_ei = MersenneTwister(2026)
        n_ei = 250
        sz = collect(range(1.0, 9.0; length = n_ei))
        surv_y = [rand(rng_ei) < 1 / (1 + exp(-(-2.0 + 0.5 * x))) for x in sz]
        grow_y = 1.2 .+ 0.75 .* sz .+ 0.4 .* randn(rng_ei, n_ei)
        fec_y = [rand(rng_ei, Poisson(exp(-0.5 + 0.25 * x))) for x in sz]
        rep_y = fec_y .> 0
        rec_y = 1.8 .+ 0.05 .* sz .+ 0.3 .* randn(rng_ei, n_ei)
        df_ei = DataFrame(
            size_t = sz, survived = surv_y, size_t1 = grow_y,
            fecundity = fec_y, reproduced = rep_y, recruit_size = rec_y
        )

        surv_fit = fit_vital_rate(SurvivalModel, df_ei, @formula(survived ~ size_t))
        grow_fit = fit_vital_rate(GrowthModel, df_ei, @formula(size_t1 ~ size_t))
        fec_fit = fit_vital_rate(
            FecundityModel, df_ei, @formula(fecundity ~ size_t);
            distribution = Poisson_(),
            repro_formula = @formula(reproduced ~ size_t)
        )
        rec_fit = fit_vital_rate(RecruitmentModel, df_ei, @formula(recruit_size ~ size_t))

        # Survival draws & weights
        draws_s = EcologicalInterfaces.parameter_draws(surv_fit; n = 400, rng = MersenneTwister(1))
        w_s = EcologicalInterfaces.draw_weights(surv_fit; n = 400)
        @test draws_s isa NamedTuple
        @test haskey(draws_s, :intercept) && haskey(draws_s, :size_t)
        @test length(draws_s.intercept) == 400
        @test all(isfinite, draws_s.intercept)
        @test abs(mean(draws_s.intercept) - coef(surv_fit.model)[1]) < 0.2
        @test abs(mean(draws_s.size_t) - coef(surv_fit.model)[2]) < 0.1
        @test length(w_s) == 400
        @test sum(w_s) ≈ 1.0
        @test all(w_s .> 0)

        # Reproducibility with rng
        draws_s2 = EcologicalInterfaces.parameter_draws(surv_fit; n = 400, rng = MersenneTwister(1))
        @test draws_s == draws_s2

        # Growth draws include positive residual sigma & support prefix
        draws_g = EcologicalInterfaces.parameter_draws(grow_fit; n = 500, rng = MersenneTwister(2), prefix = :g_)
        @test haskey(draws_g, :g_intercept) && haskey(draws_g, :g_size_t) && haskey(draws_g, :g_sigma)
        @test all(draws_g.g_sigma .> 0)
        @test abs(mean(draws_g.g_sigma) - grow_fit.sigma) < 0.05

        # Fecundity hurdle draws include both fecundity and repro_ sub-model columns
        draws_f = EcologicalInterfaces.parameter_draws(fec_fit; n = 200, rng = MersenneTwister(3))
        @test haskey(draws_f, :intercept) && haskey(draws_f, :repro_intercept)
        # Hurdle prediction multiplies E[fec | repro] * P(repro) without double-counting zeros
        pf = predict_vital_rate(fec_fit, [2.0, 5.0, 8.0])
        @test length(pf) == 3 && all(pf .>= 0)

        # VitalRateModels-002: unbiased hurdle fecundity prediction without double-counting zeros
        rng_h = MersenneTwister(9876)
        sz_h = collect(range(1.0, 9.0; length = 2000))
        # (a) True two-part hurdle DGP: R ~ Bern(p(x)), Y | R=1 ~ Poisson(μ(x)), Y | R=0 = 0
        p_true(x) = 1.0 / (1.0 + exp(-(-1.0 + 0.4 * x)))
        μ_true(x) = exp(-0.2 + 0.25 * x)
        rep_h = [rand(rng_h) < p_true(x) for x in sz_h]
        fec_h = [r ? rand(rng_h, Poisson(μ_true(x))) : 0 for (r, x) in zip(rep_h, sz_h)]
        df_h = DataFrame(size_t = sz_h, fecundity = fec_h, reproduced = rep_h)
        fec_h_fit = fit_vital_rate(
            FecundityModel, df_h, @formula(fecundity ~ size_t);
            distribution = Poisson_(),
            repro_formula = @formula(reproduced ~ size_t)
        )
        fec_plain = fit_vital_rate(
            FecundityModel, df_h, @formula(fecundity ~ size_t);
            distribution = Poisson_()
        )
        # VitalRateModels-005 / -007: count submodel n_obs equals reproducers; combined hurdle AIC differs from plain Poisson
        @test fec_h_fit.n_obs == count(rep_h)
        @test fec_h_fit.aic ≈ aic(fec_h_fit.model) + aic(fec_h_fit.prob_repro)
        @test fec_h_fit.aic != fec_plain.aic
        pred_h = predict_vital_rate(fec_h_fit, [1.0, 5.0])
        @test pred_h[1] ≈ p_true(1.0) * μ_true(1.0) rtol = 0.08
        @test pred_h[2] ≈ p_true(5.0) * μ_true(5.0) rtol = 0.06

        # (b) Same Poisson DGP as lines 210-211 with rep_y = fec_y .> 0 (quadratic captures cloglog & ZTP curvature)
        fec_p = [rand(rng_h, Poisson(exp(-0.5 + 0.25 * x))) for x in sz_h]
        df_p = DataFrame(size_t = sz_h, fecundity = fec_p, reproduced = fec_p .> 0)
        fec_p_fit = fit_vital_rate(
            FecundityModel, df_p, @formula(fecundity ~ size_t + size_t^2);
            distribution = Poisson_(),
            repro_formula = @formula(reproduced ~ size_t + size_t^2)
        )
        pred_p = predict_vital_rate(fec_p_fit, [1.0, 5.0])
        @test pred_p[1] ≈ exp(-0.5 + 0.25 * 1.0) rtol = 0.08
        @test pred_p[2] ≈ exp(-0.5 + 0.25 * 5.0) rtol = 0.06

        # Recruitment draws include positive sigma
        draws_r = EcologicalInterfaces.parameter_draws(rec_fit; n = 200, rng = MersenneTwister(4))
        @test haskey(draws_r, :sigma) && all(draws_r.sigma .> 0)

        # Default 1-arg parameter_draws & draw_weights have matching length
        d_def = EcologicalInterfaces.parameter_draws(surv_fit)
        w_def = EcologicalInterfaces.draw_weights(surv_fit)
        @test length(first(d_def)) == length(w_def) == 1000
    end

    if Base.find_package("GAM") !== nothing
        include("test_gam_ext.jl")
    end

    if Base.find_package("MixedModels") !== nothing
        include("test_mixedmodels_ext.jl")
    end

    include("test_aqua.jl")
    include("test_jet.jl")
end
