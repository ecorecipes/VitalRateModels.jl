import MixedModels

@testset "VitalRateModelsMixedModelsExt" begin
    ext = Base.get_extension(VitalRateModels, :VitalRateModelsMixedModelsExt)
    @test ext !== nothing

    rng = MersenneTwister(27182)
    years = ["2018", "2019", "2020", "2021", "2022", "2023"]
    sites = ["North", "Central", "South"]
    yr_eff_s = Dict("2018" => -0.9, "2019" => -0.4, "2020" => 0.0,
                    "2021" => 0.3, "2022" => 0.6, "2023" => 0.9)
    yr_eff_g = Dict("2018" => -0.8, "2019" => -0.3, "2020" => 0.0,
                    "2021" => 0.2, "2022" => 0.5, "2023" => 0.8)
    site_eff = Dict("North" => -0.3, "Central" => 0.0, "South" => 0.3)

    n_per_cell = 20
    size_v = Float64[]
    year_v = String[]
    site_v = String[]
    surv_v = Bool[]
    grow_v = Float64[]
    fec_v  = Int[]
    rep_v  = Bool[]
    rec_v  = Float64[]

    for yr in years, st in sites, _ in 1:n_per_cell
        sz = rand(rng, Uniform(1.0, 9.0))
        push!(size_v, sz)
        push!(year_v, yr)
        push!(site_v, st)

        ps = 1.0 / (1.0 + exp(-(-1.5 + 0.45 * sz + yr_eff_s[yr] + site_eff[st])))
        push!(surv_v, rand(rng) < ps)

        g_next = 1.0 + 0.8 * sz + yr_eff_g[yr] + site_eff[st] + 0.35 * randn(rng)
        push!(grow_v, g_next)

        lam = exp(-0.4 + 0.22 * sz + 0.3 * yr_eff_g[yr])
        fc = rand(rng, Poisson(lam))
        push!(fec_v, fc)
        push!(rep_v, fc > 0)

        rc = 1.6 + 0.05 * sz + 0.2 * yr_eff_g[yr] + 0.25 * randn(rng)
        push!(rec_v, rc)
    end

    df_mm = DataFrame(
        size_t = size_v,
        year = year_v,
        site = site_v,
        survived = surv_v,
        size_t1 = grow_v,
        fecundity = fec_v,
        reproduced = rep_v,
        recruit_size = rec_v,
    )

    @testset "LMM and GLMM fitting (all 4 vital rates)" begin
        # Auto-detected from (1 | year)
        surv_mm = fit_vital_rate(SurvivalModel, df_mm,
                                 @formula(survived ~ size_t + (1 | year)))
        @test surv_mm isa FittedSurvival{<:MixedModels.GeneralizedLinearMixedModel}
        @test surv_mm.n_obs == nrow(df_mm)
        @test isfinite(surv_mm.aic)

        # Growth LMM with crossed random effects (year + site) and explicit backend
        growth_mm = fit_vital_rate(GrowthModel, df_mm,
                                   @formula(size_t1 ~ size_t + (1 | year) + (1 | site));
                                   backend=MixedModelsBackend())
        @test growth_mm isa FittedGrowth{<:MixedModels.LinearMixedModel}
        @test growth_mm.sigma > 0
        @test abs(growth_mm.sigma - 0.35) < 0.1

        # Fecundity GLMM (Poisson + hurdle repro_formula)
        fec_mm = fit_vital_rate(FecundityModel, df_mm,
                                @formula(fecundity ~ size_t + (1 | year));
                                distribution=Poisson_(),
                                repro_formula=@formula(reproduced ~ size_t + (1 | year)))
        @test fec_mm isa FittedFecundity{<:MixedModels.GeneralizedLinearMixedModel,
                                         <:MixedModels.GeneralizedLinearMixedModel}

        # Recruitment LMM
        rec_mm = fit_vital_rate(RecruitmentModel, df_mm,
                                @formula(recruit_size ~ size_t + (1 | year));
                                backend=:mixed)
        @test rec_mm isa FittedRecruitment{<:MixedModels.LinearMixedModel}
        @test rec_mm.sigma > 0

        # Unsupported NegBin distribution raises informative ArgumentError
        @test_throws ArgumentError fit_vital_rate(
            FecundityModel, df_mm, @formula(fecundity ~ size_t + (1 | year));
            distribution=NegativeBinomial_(),
        )

        # Population-level (marginal) prediction without grouping columns
        grid = [2.0, 5.0, 8.0]
        ps_pop = predict_vital_rate(surv_mm, grid)
        @test length(ps_pop) == 3
        @test all(0.0 .<= ps_pop .<= 1.0)
        @test ps_pop[3] > ps_pop[1]

        pg_pop = predict_vital_rate(growth_mm, grid)
        @test length(pg_pop) == 3
        @test pg_pop[3] > pg_pop[1]

        # Year-conditional prediction reflects random-effect differences (2023 > 2018)
        nd_2018 = DataFrame(size_t = [5.0], year = ["2018"], site = ["Central"])
        nd_2023 = DataFrame(size_t = [5.0], year = ["2023"], site = ["Central"])
        @test predict_vital_rate(surv_mm, nd_2023)[1] > predict_vital_rate(surv_mm, nd_2018)[1]
        @test predict_vital_rate(growth_mm, nd_2023)[1] > predict_vital_rate(growth_mm, nd_2018)[1]

        # Unseen year level falls back cleanly to population-level prediction
        nd_unseen = DataFrame(size_t = [5.0], year = ["2099"], site = ["Unknown"])
        @test predict_vital_rate(growth_mm, nd_unseen)[1] ≈ pg_pop[2] atol=1e-10

        # IPM kernels & MPM matrices directly from mixed-effects vital rates
        dom = ContinuousDomain(1.0, 9.0, 25)
        P_mm = vital_rates_to_kernel(surv_mm, growth_mm, dom)
        F_mm = vital_rates_to_kernel(fec_mm, rec_mm, dom)
        @test size(P_mm) == (25, 25)
        @test size(F_mm) == (25, 25)
        @test all(isfinite, P_mm) && all(P_mm .>= 0)
        @test all(isfinite, F_mm) && all(F_mm .>= 0)

        A_mm = vital_rates_to_matrix(surv_mm, growth_mm, fec_mm, rec_mm, [2.0, 5.0, 8.0])
        @test size(A_mm) == (3, 3)
        @test all(A_mm .>= 0)
    end

    @testset "MixedModels EcologicalInterfaces parameter_draws" begin
        growth_mm = fit_vital_rate(GrowthModel, df_mm, @formula(size_t1 ~ size_t + (1 | year)))
        surv_mm = fit_vital_rate(SurvivalModel, df_mm, @formula(survived ~ size_t + (1 | year)))

        draws_g = EcologicalInterfaces.parameter_draws(growth_mm; n=300, rng=MersenneTwister(17))
        w_g = EcologicalInterfaces.draw_weights(growth_mm; n=300)
        @test draws_g isa NamedTuple
        @test haskey(draws_g, :intercept) && haskey(draws_g, :size_t) && haskey(draws_g, :sigma)
        @test length(draws_g.intercept) == 300
        @test abs(mean(draws_g.size_t) - 0.8) < 0.1
        @test all(draws_g.sigma .> 0)
        @test length(w_g) == 300 && sum(w_g) ≈ 1.0

        draws_s = EcologicalInterfaces.parameter_draws(surv_mm; n=200, rng=MersenneTwister(18))
        @test haskey(draws_s, :intercept) && haskey(draws_s, :size_t)
        @test all(isfinite, draws_s.size_t)
    end
end
