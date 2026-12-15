# Two-limb ball matrices (src/types/twolimb.jl). The entrywise operations are tested here; the
# product calls the GEMM kernel of ExpansionBalls.jl through ext/ExpansionBallsExt.jl, and its
# enclosure tests are in ExpansionBalls (test/test_twolimb_gemm.jl). Here the product is tested
# through the extension where ExpansionBalls can be loaded, against the kernel called directly and
# against the exact value. Every enclosure is checked in Rational{BigInt}.
using Test, LinearAlgebra, Random
using BallArithmetic
const _HAVE_EB = try
    @eval using ExpansionBalls
    true
catch
    false
end
const _BA = BallArithmetic
const _Q = Rational{BigInt}

_q(x) = _Q(x)
# A = A1 + A2 with |A2| ≤ 2^-53 |A1|, |A1| spread over exp(φ N(0,1))
function _twolimb_rand(rng, φ, m, n)
    A1 = (rand(rng, m, n) .- 0.5) .* exp.(φ .* randn(rng, m, n))
    A2 = (rand(rng, m, n) .- 0.5) .* abs.(A1) .* 2.0^-53
    return A1, A2
end
# exact (X Y)_ij for X = X1 + X2, Y = Y1 + Y2 given entrywise
_exact_entry(X1, X2, Y1, Y2, i, j) =
    sum((_q(X1[i, l]) + _q(X2[i, l])) * (_q(Y1[l, j]) + _q(Y2[l, j])) for l in axes(X1, 2))
# |exact − (C.hi + C.lo)| ≤ C.r at the entries `idx`; returns the largest ratio deviation / radius
function _enclosure_ratio(C, exact::Function, idx)
    worst = 0.0
    for (i, j) in idx
        d = abs(exact(i, j) - _q(C.hi[i, j]) - _q(C.lo[i, j]))
        r = C.r[i, j]
        isfinite(r) || continue
        @test d <= _q(r)
        r > 0 && (worst = max(worst, Float64(d / _q(r))))
    end
    return worst
end
_samples(rng, m, p, s) = [(rand(rng, 1:m), rand(rng, 1:p)) for _ in 1:s]

@testset "two-limb ball matrices" begin
    rng = MersenneTwister(20261214)

    @testset "the product through ExpansionBalls" begin
        if !_HAVE_EB
            @info "ExpansionBalls not available: the product of TwoLimbBallMatrix is not tested here"
            @test_throws ArgumentError TwoLimbBallMatrix(ones(2, 2), zeros(2, 2)) * TwoLimbBallMatrix(ones(2, 2), zeros(2, 2))
        else
            for φ in (0.5, 2.0), rel in (0.0, 2.0^-80), n in (16, 200)
                A1, A2 = _twolimb_rand(rng, φ, n, n)
                B1, B2 = _twolimb_rand(rng, φ, n, n)
                rA = rel .* abs.(A1); rB = rel .* abs.(B1)
                A = TwoLimbBallMatrix(A1, A2, rA); B = TwoLimbBallMatrix(B1, B2, rB)
                C = A * B
                K = ExpansionBalls.twolimb_gemm(A1, A2, rA, B1, B2, rB)
                @test isequal(C.hi, K[1]) && isequal(C.lo, K[2]) && isequal(C.r, K[3])
                idx = n <= 16 ? [(i, j) for i in 1:n for j in 1:n] : _samples(rng, n, n, 10)
                _enclosure_ratio(C, (i, j) -> _exact_entry(A1, A2, B1, B2, i, j), idx)
            end
        end
    end

    @testset "+, -, scalar *, conversion" begin
        n = 6
        A1, A2 = _twolimb_rand(rng, 2.0, n, n)
        B1, B2 = _twolimb_rand(rng, 2.0, n, n)
        A = TwoLimbBallMatrix(A1, A2, abs.(A1) .* 2.0^-90)
        B = TwoLimbBallMatrix(B1, B2, abs.(B1) .* 2.0^-90)
        x = -3.0 * (1 + 2.0^-30)
        for (C, f) in ((A + B, (a, b) -> a + b), (A - B, (a, b) -> a - b))
            for i in 1:n, j in 1:n, s in (-1, 1), t in (-1, 1)
                a = _q(A1[i, j]) + _q(A2[i, j]) + s * _q(A.r[i, j])
                b = _q(B1[i, j]) + _q(B2[i, j]) + t * _q(B.r[i, j])
                @test abs(f(a, b) - _q(C.hi[i, j]) - _q(C.lo[i, j])) <= _q(C.r[i, j])
            end
        end
        for C in (x * A, A * x), i in 1:n, j in 1:n, s in (-1, 1)
            a = _q(A1[i, j]) + _q(A2[i, j]) + s * _q(A.r[i, j])
            @test abs(_q(x) * a - _q(C.hi[i, j]) - _q(C.lo[i, j])) <= _q(C.r[i, j])
        end
        Bm = convert(BallMatrix, A)
        for i in 1:n, j in 1:n
            @test abs(_q(A1[i, j]) + _q(A2[i, j]) - _q(mid(Bm)[i, j])) + _q(A.r[i, j]) <= _q(rad(Bm)[i, j])
        end
        # underflow in the scalar product
        As = TwoLimbBallMatrix(fill(2.0^-1060, 2, 2), fill(2.0^-1070, 2, 2))
        Cs = 0.75 * As
        for i in 1:2, j in 1:2
            @test abs(_q(0.75) * (_q(2.0^-1060) + _q(2.0^-1070)) - _q(Cs.hi[i, j]) - _q(Cs.lo[i, j])) <= _q(Cs.r[i, j])
        end
        # from BigFloat: the limbs and the radius enclose the value
        Z = setprecision(BigFloat, 300) do
            BigFloat.(randn(rng, 3, 3)) ./ 3
        end
        Zt = TwoLimbBallMatrix(Z)
        for I in eachindex(Z)
            @test abs(_q(Z[I]) - _q(Zt.hi[I]) - _q(Zt.lo[I])) <= _q(Zt.r[I])
        end
    end

    @testset "a negative radius is refused" begin
        @test_throws ArgumentError TwoLimbBallMatrix(ones(2, 2), zeros(2, 2), -ones(2, 2))
    end
end
