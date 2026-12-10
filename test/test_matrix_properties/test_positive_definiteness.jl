using Test
using BallArithmetic
using LinearAlgebra
using Random

@testset "is_positive_definite: Algorithm 1 of Rump (2006)" begin
    rng = MersenneTwister(2006)

    @testset "the threshold at the smallest eigenvalue, real and complex" begin
        for T in (Float64, ComplexF64), n in (10, 300)
            X = randn(rng, T, n, n)
            P = Matrix(Hermitian(X' * X))
            λ = eigmin(Hermitian(P))
            @test is_positive_definite(BallMatrix(P))
            @test is_positive_definite(BallMatrix(Matrix(Hermitian(P - 0.999λ * I))))
            # indefinite: never proved
            @test !is_positive_definite(BallMatrix(Matrix(Hermitian(P - 1.001λ * I))))
        end
    end

    @testset "Float32" begin
        X = randn(rng, Float32, 30, 30)
        P = Matrix(Symmetric(X' * X + 30I))
        @test is_positive_definite(BallMatrix(P))
        @test !is_positive_definite(BallMatrix(-P))
    end

    @testset "Corollary 2.7: the radius" begin
        n = 40
        X = randn(rng, n, n)
        P = Matrix(Symmetric(X' * X))
        λ = eigmin(Symmetric(P))
        # ‖R‖₂ = n·ρ for the constant radius ρ, so the shift of Corollary 2.7 is below λ for
        # ρ = λ/(2n) and above it for ρ = 2λ/n
        @test is_positive_definite(BallMatrix(P, fill(0.5λ / n, n, n)))
        @test !is_positive_definite(BallMatrix(P, fill(2λ / n, n, n)))
    end

    @testset "van der Sluis scaling: a badly scaled positive definite matrix" begin
        n = 100
        D = Diagonal(10.0 .^ range(-8, 8; length = n))
        X = randn(rng, n, n)
        P = D * (X' * X + n * I) * D
        P = (P + P') / 2
        @test is_positive_definite(BallMatrix(P))
    end

    @testset "input checks" begin
        @test !is_positive_definite(BallMatrix([1.0 0.0; 0.0 -1.0]))
        @test !is_positive_definite(BallMatrix([0.0 0.0; 0.0 1.0]))
        @test is_positive_definite(BallMatrix(zeros(0, 0)))
        @test_throws ArgumentError is_positive_definite(BallMatrix([2.0 1.0; 0.0 2.0]))
        @test_throws DimensionMismatch is_positive_definite(BallMatrix(ones(2, 3)))
    end
end
