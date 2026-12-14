# Two-limb ball matrices (src/types/twolimb.jl) and Algorithm 7 of Lange and Rump
# (`_lr_split_k_sum`, `_lange_rump_two_limb` in src/types/MMul/lange_rump.jl), see
# docs/src/twolimb.md. Every enclosure is checked against the exact value in Rational{BigInt}.
using Test, LinearAlgebra, Random
using BallArithmetic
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

    @testset "Algorithm 7: the splitting of a sum is exact" begin
        for φ in (0.5, 2.0), byrow in (true, false)
            A1, A2 = _twolimb_rand(rng, φ, 9, 11)
            Ahat = _BA.add_up.(abs.(A1), abs.(A2))
            μ, τ = _BA._lr_points(Ahat, byrow, sqrt(2.0^53), 11)
            parts, R1, R2, pts = _BA._lr_split_k_sum(A1, A2, byrow, 4, μ, τ)
            @test sum(_q.(P) for P in parts) + _q.(R1) + _q.(R2) == _q.(A1) + _q.(A2)
            for (P, pt) in zip(parts, pts)          # each part a multiple of its point
                for I in CartesianIndices(P)
                    w = byrow ? pt[I[1]] : pt[I[2]]
                    @test isinteger(_q(P[I]) / _q(w))
                end
            end
        end
    end

    @testset "the point product (A1 + A2)(B1 + B2)" begin
        for φ in (0.5, 2.0), (m, n, p) in ((7, 13, 5), (40, 64, 33)), k in (2, 3, 4)
            A1, A2 = _twolimb_rand(rng, φ, m, n)
            B1, B2 = _twolimb_rand(rng, φ, n, p)
            res = _BA._lange_rump_two_limb(A1, A2, B1, B2; k)
            @test res !== nothing
            P1, P2, R = res
            ex = (i, j) -> _exact_entry(A1, A2, B1, B2, i, j)
            C = TwoLimbBallMatrix(P1, P2, R)
            _enclosure_ratio(C, ex, [(i, j) for i in 1:m for j in 1:p])
        end
    end

    @testset "product of balls, n = $n" for n in (16, 1024)
        for φ in (0.5, 2.0), rel in (0.0, 2.0^-100, 2.0^-80)
            A1, A2 = _twolimb_rand(rng, φ, n, n)
            B1, B2 = _twolimb_rand(rng, φ, n, n)
            rA = rel .* abs.(A1); rB = rel .* abs.(B1)
            A = TwoLimbBallMatrix(A1, A2, rA); B = TwoLimbBallMatrix(B1, B2, rB)
            C = A * B
            @test all(isfinite, C.r)
            idx = n <= 16 ? [(i, j) for i in 1:n for j in 1:n] : _samples(rng, n, n, 12)
            # the centre product, and products of points of the balls (vertices)
            _enclosure_ratio(C, (i, j) -> _exact_entry(A1, A2, B1, B2, i, j), idx)
            if rel > 0
                SA = rand(rng, (-1.0, 1.0), n, n); SB = rand(rng, (-1.0, 1.0), n, n)
                X(i, l) = _q(A1[i, l]) + _q(A2[i, l]) + _q(SA[i, l]) * _q(rA[i, l])
                Y(l, j) = _q(B1[l, j]) + _q(B2[l, j]) + _q(SB[l, j]) * _q(rB[l, j])
                _enclosure_ratio(C, (i, j) -> sum(X(i, l) * Y(l, j) for l in 1:n), idx)
            end
        end
    end

    @testset "ill-conditioned: the Hilbert matrix times a two-limb inverse" begin
        n = 10
        H = setprecision(BigFloat, 512) do
            [BigFloat(1) / (i + j - 1) for i in 1:n, j in 1:n]
        end
        Hi = setprecision(BigFloat, 512) do
            inv(H)
        end
        A = TwoLimbBallMatrix(H); B = TwoLimbBallMatrix(Hi)
        C = A * B
        # the product of the centres
        _enclosure_ratio(C, (i, j) -> _exact_entry(A.hi, A.lo, B.hi, B.lo, i, j),
            [(i, j) for i in 1:n for j in 1:n])
        # the exact H * inv(H) = I lies in the ball too, since H and inv(H) are in A and B
        for i in 1:n, j in 1:n
            @test abs(_q(i == j) - _q(C.hi[i, j]) - _q(C.lo[i, j])) <= _q(C.r[i, j])
        end
    end

    @testset "underflow range" begin
        n = 20
        A1, A2 = _twolimb_rand(rng, 0.5, n, n)
        B1, B2 = _twolimb_rand(rng, 0.5, n, n)
        A1 .*= 2.0^-530; A2 .*= 2.0^-530; B1 .*= 2.0^-530; B2 .*= 2.0^-530
        C = TwoLimbBallMatrix(A1, A2) * TwoLimbBallMatrix(B1, B2)
        @test !any(isnan, C.r)
        _enclosure_ratio(C, (i, j) -> _exact_entry(A1, A2, B1, B2, i, j),
            [(i, j) for i in 1:n for j in 1:n])
    end

    @testset "non-finite inputs give radius Inf where they reach" begin
        n = 8
        A1, A2 = _twolimb_rand(rng, 0.5, n, n)
        B1, B2 = _twolimb_rand(rng, 0.5, n, n)
        A1[2, 3] = Inf
        B2[4, 5] = NaN
        C = TwoLimbBallMatrix(A1, A2) * TwoLimbBallMatrix(B1, B2)
        @test all(isinf, C.r[2, :])
        @test all(isinf, C.r[:, 5])
        @test all(isfinite, C.r[[1; 3:n], [1:4; 6:n]])
        A1[2, 3] = 1.0
        _enclosure_ratio(C, (i, j) -> _exact_entry(A1, A2, B1, B2, i, j),
            [(i, j) for i in [1; 3:n] for j in [1:4; 6:n]])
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
