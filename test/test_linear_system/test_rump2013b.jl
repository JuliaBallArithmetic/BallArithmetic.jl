using Test
using BallArithmetic
using LinearAlgebra
using Random

# a matrix with singular values from 1 to cond, geometrically spaced
function _randsvd(rng, T, n, cond)
    U = Matrix(qr(randn(rng, T, n, n)).Q)
    V = Matrix(qr(randn(rng, T, n, n)).Q)
    return U * Diagonal(exp10.(range(0, log10(cond); length = n))) * V
end

_contains(x, xt) = all(abs.(Complex{BigFloat}.(mid(x)) .- xt) .<= BigFloat.(rad(x)))

@testset "verifylss :rump2013b, Algorithm 4.2 of Rump (2013b)" begin
    setprecision(BigFloat, 512) do
        rng = MersenneTwister(2013)
        @testset "containment of the 512-bit solution, $T, cond $c" for (T, n, c) in (
                (Float64, 100, 1e2), (Float64, 100, 1e10), (Float64, 100, 1e15),
                (ComplexF64, 60, 1e8), (ComplexF64, 60, 1e14))
            A = _randsvd(rng, T, n, c)
            b = A * ones(T, n)
            xt = Complex{BigFloat}.(A) \ Complex{BigFloat}.(b)
            r = verifylss(BallMatrix(A), BallVector(b); method = :rump2013b)
            @test r.certified
            @test _contains(r.solution, xt)
            # relative radius: what the residual iteration and Theorem 2.1 give at cond ≤ 1e10
            c <= 1e10 && @test maximum(rad(r.solution) ./ abs.(mid(r.solution))) < 1e-14
        end

        @testset "illco: the second phase at cond 1e17" begin
            A = _randsvd(rng, Float64, 100, 1e17)
            b = A * ones(100)
            xt = Complex{BigFloat}.(A) \ Complex{BigFloat}.(b)
            r = verifylss(BallMatrix(A), BallVector(b); method = :rump2013b, illco = true)
            @test r.certified
            @test _contains(r.solution, xt)
        end

        @testset "ball data and a matrix right-hand side" begin
            A = randn(rng, 50, 50)
            B = randn(rng, 50, 3)
            r = verifylss(BallMatrix(A, fill(1e-10, 50, 50)), BallMatrix(B, fill(1e-12, 50, 3));
                method = :rump2013b)
            @test r.certified
            for _ in 1:10
                Ai = A .+ 1e-10 .* (2 .* rand(rng, 50, 50) .- 1)
                Bi = B .+ 1e-12 .* (2 .* rand(rng, 50, 3) .- 1)
                @test _contains(r.solution, big.(Ai) \ big.(Bi))
            end
        end
    end
end
