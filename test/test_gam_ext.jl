import GAM
using GAM: s

@testset "VitalRateModelsGAMExt" begin
    ext = Base.get_extension(VitalRateModels, :VitalRateModelsGAMExt)
    @test ext !== nothing

    rng = MersenneTwister(31415)
    n_g = 300
    x = sort(rand(rng, Uniform(0.5, 9.5), n_g))

    # Nonlinear vital-rate ground truth:
    # - Dome-shaped survival peaking around size 5
    eta_s = 1.8 .- 0.25 .* (x .- 5.0) .^ 2
    p_s = @. 1 / (1 + exp(-eta_s))
    survived = [rand(rng) < pi for pi in p_s]

    # - Saturating nonlinear growth
    mu_g = @. 1.0 + 4.5 * (1 - exp(-0.35 * x)) + 0.35 * x
    size_t1 = mu_g .+ 0.35 .* randn(rng, n_g)

    # - Nonlinear Poisson fecundity & recruitment
    lam_f = @. exp(-0.8 + 0.7 * sin(x / 3.0) + 0.2 * x)
    fecundity = [rand(rng, Poisson(li)) for li in lam_f]
    reproduced = fecundity .> 0
    recruit_size = 1.5 .+ 0.2 .* sin.(x ./ 2.0) .+ 0.25 .* randn(rng, n_g)

    df_gam = DataFrame(
        size_t = x,
        survived = survived,
        size_t1 = size_t1,
        fecundity = fecundity,
        reproduced = reproduced,
        recruit_size = recruit_size,
    )

    @testset "Automatic and explicit GAM fitting (all 4 vital rates)" begin
        # Auto-detected from StatsModels.@formula positional smooth s(size_t, 8)
        surv_gam = fit_vital_rate(SurvivalModel, df_gam, StatsModels.@formula(survived ~ s(size_t, 8)))
        @test surv_gam isa FittedSurvival{<:GAM.GamModel}
        @test surv_gam.n_obs == n_g
        @test isfinite(surv_gam.aic)

        # Also works with GAM.@formula keyword syntax (GamFormula)
        surv_gam_kw = fit_vital_rate(SurvivalModel, df_gam, GAM.@formula(survived ~ s(size_t, k = 8)))
        @test surv_gam_kw isa FittedSurvival{<:GAM.GamModel}
        @test predict_vital_rate(surv_gam_kw, [1.0, 5.0, 9.0]) ≈
            predict_vital_rate(surv_gam, [1.0, 5.0, 9.0]) atol = 1.0e-6

        # Response-scale predictions lie strictly in [0, 1] and capture dome peak > edges
        ps_pred = predict_vital_rate(surv_gam, [1.0, 5.0, 9.0])
        @test length(ps_pred) == 3
        @test all(0.0 .<= ps_pred .<= 1.0)
        @test ps_pred[2] > ps_pred[1]
        @test ps_pred[2] > ps_pred[3]

        # Explicit backend=GAMBackend()
        growth_gam = fit_vital_rate(
            GrowthModel, df_gam, GAM.@formula(size_t1 ~ s(size_t, k = 8));
            backend = GAMBackend()
        )
        @test growth_gam isa FittedGrowth{<:GAM.GamModel}
        @test growth_gam.sigma > 0
        @test abs(growth_gam.sigma - 0.35) < 0.12

        # Growth kernel matrix prediction
        grid = collect(range(1.0, 9.0; length = 15))
        G_mat = predict_vital_rate(growth_gam, grid, grid)
        @test size(G_mat) == (15, 15)
        @test all(G_mat .>= 0)

        # Fecundity (Poisson + hurdle, and NegativeBinomial)
        fec_gam = fit_vital_rate(
            FecundityModel, df_gam, GAM.@formula(fecundity ~ s(size_t, k = 6));
            distribution = Poisson_(),
            repro_formula = GAM.@formula(reproduced ~ s(size_t, k = 6))
        )
        @test fec_gam isa FittedFecundity{<:GAM.GamModel, <:GAM.GamModel}
        pf_pred = predict_vital_rate(fec_gam, grid)
        @test length(pf_pred) == 15
        @test all(pf_pred .>= 0)

        fec_nb = fit_vital_rate(
            FecundityModel, df_gam, GAM.@formula(fecundity ~ s(size_t, k = 6));
            distribution = NegativeBinomial_(), backend = :gam
        )
        @test fec_nb isa FittedFecundity{<:GAM.GamModel}
        @test all(predict_vital_rate(fec_nb, grid) .>= 0)

        # Recruitment
        rec_gam = fit_vital_rate(RecruitmentModel, df_gam, StatsModels.@formula(recruit_size ~ s(size_t, 6)))
        @test rec_gam isa FittedRecruitment{<:GAM.GamModel}
        @test rec_gam.sigma > 0

        # IPM kernel & MPM matrix construction directly from GAM-fitted vital rates
        dom = ContinuousDomain(0.5, 9.5, 30)
        P_gam = vital_rates_to_kernel(surv_gam, growth_gam, dom)
        F_gam = vital_rates_to_kernel(fec_gam, rec_gam, dom)
        @test size(P_gam) == (30, 30)
        @test size(F_gam) == (30, 30)
        @test all(isfinite, P_gam) && all(P_gam .>= 0)
        @test all(isfinite, F_gam) && all(F_gam .>= 0)

        A_gam = vital_rates_to_matrix(surv_gam, growth_gam, fec_gam, rec_gam, [2.0, 5.0, 8.0])
        @test size(A_gam) == (3, 3)
        @test all(A_gam .>= 0)
    end

    @testset "GAM model selection & EcologicalInterfaces posterior draws" begin
        # Smooth GAM beats linear GLM on strongly nonlinear dome-shaped survival
        cmp = modelsearch(
            SurvivalModel, df_gam, [
                StatsModels.@formula(survived ~ size_t),
                GAM.@formula(survived ~ s(size_t, k = 8)),
            ]
        )
        @test best_model(cmp) isa FittedSurvival{<:GAM.GamModel}
        @test cmp.aic_values[2] < cmp.aic_values[1]

        growth_gam = fit_vital_rate(GrowthModel, df_gam, StatsModels.@formula(size_t1 ~ s(size_t, 6)))
        draws = EcologicalInterfaces.parameter_draws(growth_gam; n = 250, rng = MersenneTwister(9))
        w = EcologicalInterfaces.draw_weights(growth_gam; n = 250)
        @test draws isa NamedTuple
        @test haskey(draws, :intercept)
        @test haskey(draws, :sigma)
        @test length(draws.intercept) == 250
        @test all(isfinite, draws.intercept)
        @test all(draws.sigma .> 0)
        @test length(w) == 250 && sum(w) ≈ 1.0
    end
end
