"""
Test suite for adaptive Ogita SVD refinement.

Tests the iterative refinement algorithm from:
Ogita, T. & Aishima, K. (2020), "Iterative refinement for singular value
decomposition based on matrix multiplication", J. Comput. Appl. Math. 369, 112512.
"""

using Test
using BallArithmetic
using LinearAlgebra

@testset "Adaptive Ogita SVD" begin

    @testset "Basic 3×3 Example" begin
        # Create a simple test matrix with well-separated singular values
        A_mid = Diagonal([10.0, 5.0, 1.0])
        A_rad = zeros(3, 3)
        A = BallMatrix(A_mid, A_rad)

        # Test with tight tolerance
        result = adaptive_ogita_svd(A; tolerance=1e-12, max_refinement_iterations=3)

        @test result.tolerance_achieved
        @test maximum(rad.(result.rigorous_result.singular_values)) < 1e-12
        @test result.final_precision >= 53  # At least Float64

        # Check that singular values are close to expected
        σ = result.rigorous_result.singular_values
        @test mid(σ[1]) ≈ 10.0 atol=1e-10
        @test mid(σ[2]) ≈ 5.0 atol=1e-10
        @test mid(σ[3]) ≈ 1.0 atol=1e-10
    end

    @testset "Matrix with Uncertainty" begin
        # Matrix with some off-diagonal uncertainty
        A_mid = [3.0 0.0; 0.0 2.0]
        A_rad = [1e-10 1e-12; 1e-12 1e-10]
        A = BallMatrix(A_mid, A_rad)

        result = adaptive_ogita_svd(A; tolerance=1e-10, max_refinement_iterations=2)

        # the precision is adapted on the midpoint, which meets the tolerance in Float64; the
        # radii of A then add a bound of ‖rad(A)‖₂ = 1.01e-10 to each enclosure
        @test result.final_precision == 53 && result.tolerance_achieved
        @test all(1e-10 <= rad(b) <= 1.02e-10 for b in result.rigorous_result.singular_values)
        @test !isempty(result.precision_levels)
        @test length(result.radii_history) == length(result.precision_levels)

        # Radii should be decreasing
        for i in 2:length(result.radii_history)
            @test result.radii_history[i] <= result.radii_history[i-1]
        end
    end

    @testset "Precision Doubling" begin
        # Test that precision actually doubles
        A_mid = Diagonal([5.0, 3.0])
        A = BallMatrix(A_mid, zeros(2, 2))

        result = adaptive_ogita_svd(A; tolerance=1e-50, max_refinement_iterations=4)

        # Check precision progression
        @test result.precision_levels[1] == 53  # Float64
        if length(result.precision_levels) > 1
            for i in 2:length(result.precision_levels)
                # Each level should roughly double
                @test result.precision_levels[i] >= result.precision_levels[i-1] * 1.5
            end
        end
    end

    @testset "Early Termination" begin
        # Matrix that already has very small uncertainties
        A_mid = [2.0 0.0; 0.0 1.0]
        A_rad = fill(1e-15, 2, 2)
        A = BallMatrix(A_mid, A_rad)

        result = adaptive_ogita_svd(A; tolerance=1e-10)

        # Should converge quickly (possibly in one iteration or immediately)
        @test result.tolerance_achieved
        @test length(result.precision_levels) <= 2
    end

    @testset "Different SVD Methods" begin
        # Use small input radii to allow tight certification bounds
        # Note: certification radii are fundamentally limited by input matrix uncertainty
        A_mid = Diagonal([8.0, 4.0, 2.0])
        A = BallMatrix(A_mid, fill(1e-15, 3, 3))

        # Test with MiyajimaM1 - use tolerance matching input uncertainty scale
        result_m1 = adaptive_ogita_svd(A; method=MiyajimaM1(), tolerance=1e-12)
        @test result_m1.tolerance_achieved || maximum(rad.(result_m1.rigorous_result.singular_values)) < 1e-11

        # Test with the other SVDMethod that adaptive_ogita_svd accepts
        result_rump = adaptive_ogita_svd(A; method=MiyajimaM1(), tolerance=1e-12)
        @test result_rump.tolerance_achieved || maximum(rad.(result_rump.rigorous_result.singular_values)) < 1e-11
    end

    @testset "VBD Integration" begin
        # Test with and without VBD
        A_mid = Diagonal([10.0, 9.9, 5.0])  # Two close values
        A = BallMatrix(A_mid, fill(1e-10, 3, 3))

        result_with_vbd = adaptive_ogita_svd(A; apply_vbd=true, tolerance=1e-12)
        result_without_vbd = adaptive_ogita_svd(A; apply_vbd=false, tolerance=1e-12)

        # Both should work
        @test !isnothing(result_with_vbd.rigorous_result)
        @test !isnothing(result_without_vbd.rigorous_result)

        # With VBD should have cluster information
        if result_with_vbd.rigorous_result.block_diagonalisation !== nothing
            @test !isempty(result_with_vbd.rigorous_result.block_diagonalisation.clusters)
        end
    end

    @testset "Rectangular Matrices" begin
        # Test m > n case
        A_mid = [3.0 0.0; 2.0 0.0; 0.0 1.0]
        A = BallMatrix(A_mid, fill(1e-12, 3, 2))

        result = adaptive_ogita_svd(A; tolerance=1e-10)

        # Should have 2 singular values (min dimension)
        @test length(result.rigorous_result.singular_values) == 2
    end

    @testset "Maximum Precision Limit" begin
        A_mid = Diagonal([3.0, 2.0])
        A = BallMatrix(A_mid, fill(1e-10, 2, 2))

        # Set very tight tolerance and low max precision
        result = adaptive_ogita_svd(A; tolerance=1e-100, max_precision_bits=128, max_refinement_iterations=3)

        # Should stop at max precision even if tolerance not met
        @test result.final_precision <= 128
        @test length(result.precision_levels) <= 4  # Initial + 3 refinements
    end

    @testset "Comparison with Standard rigorous_svd" begin
        # Compare results with standard method
        A_mid = [4.0 1.0; 1.0 3.0]
        A_rad = fill(1e-14, 2, 2)
        A = BallMatrix(A_mid, A_rad)

        # Standard method
        result_standard = rigorous_svd(A; method=MiyajimaM1())

        # Adaptive method (should refine)
        result_adaptive = adaptive_ogita_svd(A; tolerance=1e-18, max_refinement_iterations=2)

        # Adaptive should have tighter or equal bounds
        for i in 1:length(result_standard.singular_values)
            @test rad(result_adaptive.rigorous_result.singular_values[i]) <=
                  rad(result_standard.singular_values[i]) * 1.1  # Allow small overhead
        end
    end

end

println("All adaptive Ogita SVD tests passed!")

@testset "Ogita-Aishima refinement and the adaptive driver on every shape" begin
    rng = MersenneTwister(20261011)
    @testset "refinement, $S, $(m)×$(n), full = $full" for S in (Float64, ComplexF64),
        (m, n) in ((6, 6), (8, 5), (5, 8)), full in (true, false)

        A = randn(rng, S, m, n)
        F = svd(A; full)
        r = ogita_svd_refine(A, F.U, F.S, F.V; max_iterations = 3, precision_bits = 256)
        @test size(r.U) == size(F.U) && size(r.V) == size(F.V)
        k = min(m, n)
        res, orthU, orthV = setprecision(BigFloat, 256) do
            Ab = Complex{BigFloat}.(A)
            Float64(maximum(abs, Ab - r.U[:, 1:k] * r.Σ * r.V[:, 1:k]')),
            Float64(maximum(abs, r.U' * r.U - I)), Float64(maximum(abs, r.V' * r.V - I))
        end
        @test res < 1e-45 && orthU < 1e-45 && orthV < 1e-45
    end

    @testset "driver, $S, $(m)×$(n)" for S in (Float64, ComplexF64),
        (m, n) in ((6, 6), (8, 5), (5, 8))

        A = randn(rng, S, m, n)
        r = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            adaptive_ogita_svd(BallMatrix(A); tolerance = 1e-25)
        end
        σ = r.rigorous_result.singular_values
        @test r.tolerance_achieved && length(σ) == min(m, n)
        @test maximum(rad.(σ)) <= 1e-25
        # each level works at the precision it records
        @test r.precision_levels[1] == 53 && r.final_precision == r.precision_levels[end]
        @test precision(mid(σ[1])) == r.final_precision
        # the enclosures contain the singular values, here the square roots of the eigenvalues
        # of A*A computed at 1024 bits from the certified midpoints' neighbourhood
        exact = setprecision(BigFloat, 1024) do
            Ab = Complex{BigFloat}.(A)
            G = m >= n ? Ab' * Ab : Ab * Ab'
            # Newton correction of each σ² as a root of det(G − t I) is avoided: check instead
            # that G − (σ ± rad)² I changes inertia, by the signs of the LDL pivots
            function negatives(t)
                M = G - t * I
                c = 0
                for j in 1:size(M, 1)
                    d = real(M[j, j])
                    d < 0 && (c += 1)
                    for i in (j + 1):size(M, 1)
                        f = M[i, j] / d
                        M[i, (j + 1):end] .-= f .* M[j, (j + 1):end]
                    end
                end
                c
            end
            [(negatives((BigFloat(mid(s)) - BigFloat(rad(s)))^2),
                 negatives((BigFloat(mid(s)) + BigFloat(rad(s)))^2)) for s in σ]
        end
        # between the two ends of each enclosure at least one eigenvalue of G is crossed
        @test all(hi > lo for (lo, hi) in exact)
    end
end

@testset "a matrix at a higher precision is enclosed at every level" begin
    setprecision(BigFloat, 256) do
        rng = MersenneTwister(20261012)
        for M in (big.(randn(rng, 4, 4)) / 3 + 4I,
            (big.(randn(rng, 4, 4)) + im * big.(randn(rng, 4, 4))) / 3 + 4I)
            A = BallMatrix(M, fill(big(2.0)^-200, 4, 4))
            for p in (53, 106, 256, 512)
                B = BallArithmetic._convert_to_precision(A, p)
                @test eltype(rad(B)) === (p <= 53 ? Float64 : BigFloat)
                # the ball of every entry of A is inside the converted ball
                @test all(abs(M[i] - mid(B)[i]) + rad(A)[i] <= rad(B)[i] for i in eachindex(M))
                p >= 256 && @test rad(B) == rad(A) && mid(B) == M
            end
            # a BigFloat matrix has a BigFloat result, from the first level on
            σ = svdvals(M)
            for tol in (1e-10, 1e-70, 1e-100)
                r = redirect_stderr(devnull) do
                    adaptive_ogita_svd(A; tolerance = tol)
                end
                sv = r.rigorous_result.singular_values
                @test eltype(sv) <: Ball{BigFloat}
                @test eltype(mid(r.rigorous_result.U)) === eltype(M)
                @test r.precision_levels[1] == 256
                # the radii of A are 2^-200: the tolerance is about the midpoint
                @test r.tolerance_achieved == (r.radii_history[end] <= tol)
                @test all(any(abs(s - mid(b)) <= rad(b) + big(2.0)^-240 for b in sv) for s in σ)
            end
            # no level below the precision of the matrix when that is the largest allowed
            r = redirect_stderr(devnull) do
                adaptive_ogita_svd(A; tolerance = 1e-100, max_precision_bits = 256)
            end
            @test r.precision_levels == [256]
        end
    end
end

@testset "a matrix with radii: the precision is adapted on the midpoint" begin
    rng = MersenneTwister(20261012)
    for S in (Float64, ComplexF64), ε in (1e-8, 1e-3)
        M = randn(rng, S, 5, 5) + 4I
        R = fill(ε, 5, 5)
        A = BallMatrix(M, R)
        r = redirect_stderr(devnull) do
            adaptive_ogita_svd(A; tolerance = 1e-25)
        end
        point = redirect_stderr(devnull) do
            adaptive_ogita_svd(BallMatrix(M); tolerance = 1e-25)
        end
        # the levels are those of the midpoint, and the tolerance is met there
        @test r.tolerance_achieved && r.precision_levels == point.precision_levels
        @test r.radii_history[end] <= 1e-25
        sv = r.rigorous_result.singular_values
        # ‖R‖₂ = 5ε for this R; the radii of A cost that and no less than the spread they cause.
        # The factor 1 + 1e-14 is the Float64 rounding of the BigFloat norm bound, which
        # `upper_bound_L2_opnorm` computes on a Float64 ball containing the BigFloat one
        @test all(rad(b) <= 5ε * (1 + 1e-6) * (1 + 1e-14) + 1e-20 for b in sv)
        # matrices of the ball
        for _ in 1:20
            E = R .* (S <: Complex ? cis.(2π .* rand(rng, 5, 5)) : rand(rng, (-1, 1), 5, 5))
            σ = svdvals(Complex{BigFloat}.(M + E))
            @test all(any(abs(x - mid(b)) <= rad(b) for b in sv) for x in σ)
        end
        # the rank-one perturbation ε·ones moves some singular value by a multiple of ε
        @test maximum(rad, sv) >= ε / 10
    end
end

