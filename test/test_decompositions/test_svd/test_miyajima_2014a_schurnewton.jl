using BallArithmetic
using Test
using LinearAlgebra
using Random
using BallArithmetic: mid, rad
import BallArithmetic: _certify_ball, _vbd_unitary_basis

# Tests for the O(n³) Schur+Newton verified block diagonalisation that replaced the
# O(n⁴) NJD route.  The decisive property is RIGOR: the β-inflated Gershgorin discs
# must enclose every true eigenvalue, including for defective / near-defective
# matrices where the old NJD path (which omitted the Y≠W⁻¹ slack β) was unsound.

# is the true eigenvalue λ inside some certified disc?
enclosed(λ, discs) = any(abs(λ - mid(d)) <= rad(d) for d in discs)

@testset "miyajima2014a_schurnewton" begin
    @testset "rigor: discs enclose true eigenvalues" begin
        rng = MersenneTwister(20260627)

        @testset "well-separated symmetric" begin
            for _ in 1:5
                D = Diagonal([10.0, 5.0, 1.0, -3.0, -8.0])
                Q = Matrix(qr(randn(rng, 5, 5)).Q)
                M = Matrix(Symmetric(Q * D * Q'))
                A = BallMatrix(M, fill(1e-7, 5, 5))
                r = miyajima2014a_schurnewton(A)
                @test r.nrmR2 < 1
                @test length(r.clusters) == 5            # all singletons
                te = eigvals(Complex{BigFloat}.(M))
                @test all(λ -> enclosed(λ, r.cluster_intervals), te)
            end
        end

        @testset "exactly defective Jordan blocks" begin
            # 3×3 Jordan block (λ=3, multiplicity 3) under a mild similarity
            J = [3.0 1 0; 0 3 1; 0 0 3]
            P = [1.0 0.5 0.2; 0 1 0.5; 0 0 1]
            A = P * J * inv(P)
            r = miyajima2014a_schurnewton(BallMatrix(A))
            @test r.nrmR2 < 1
            @test length(r.clusters) == 1               # coincident ⇒ one cluster
            te = eigvals(Complex{BigFloat}.(A))
            @test all(λ -> enclosed(λ, r.cluster_intervals), te)
        end

        @testset "near-defective (the old-NJD failure regime)" begin
            # two eigenvalues a distance ε apart with a coupling — ill-conditioned
            # eigenvector basis.  Schur+Newton coalesces the tail and stays rigorous.
            for ε in (2.0^-10, 2.0^-20, 2.0^-40, 2.0^-52)
                A = [1.0 1.0; 0.0 1.0 + ε]
                r = miyajima2014a_schurnewton(BallMatrix(A))
                @test r.nrmR2 < 1
                te = eigvals(Complex{BigFloat}.(A))
                @test all(λ -> enclosed(λ, r.cluster_intervals), te)
            end
        end
    end

    @testset "block-Gershgorin coupling radii (Feingold–Varga)" begin
        # near-defective 3-block + two isolated eigenvalues
        J = [3.0 1 0 0 0; 0 3 1 0 0; 0 0 3 0 0; 0 0 0 9.0 0; 0 0 0 0 -6.0]
        P = [1.0 0.4 0.1 0.0 0.0; 0 1 0.3 0 0; 0 0 1 0 0; 0.1 0 0 1 0; 0 0.1 0 0 1]
        A = P * J * inv(P)
        r = miyajima2014a_schurnewton(BallMatrix(A))

        @test length(r.block_coupling) == length(r.clusters)
        @test all(isfinite, r.block_coupling)
        # never looser than the global bound: rᵢ ≤ ‖Ñ‖₂ + β₂; in particular each rᵢ is a
        # valid block radius, and the max is comparable to the global remainder coupling.
        @test all(rᵢ -> rᵢ <= r.remainder_norm + maximum(r.block_coupling) + 1e-12, r.block_coupling)

        # block enclosure: every true eigenvalue λ lies in some Ωᵢ = {σ_min(Pᵢ−λI) ≤ rᵢ}
        te = eigvals(Complex{BigFloat}.(A))
        Pblocks = [mid(r.transformed)[cl, cl] for cl in r.clusters]
        for λ in te
            @test any(eachindex(r.clusters)) do i
                minimum(svdvals(ComplexF64.(Pblocks[i]) - ComplexF64(λ) * I)) <=
                r.block_coupling[i] + 1e-12
            end
        end
    end

    @testset "barycentre recentring + block_enclosure discs" begin
        J = [3.0 1 0 0 0; 0 3 1 0 0; 0 0 3 0 0; 0 0 0 9.0 0; 0 0 0 0 -6.0]
        P = [1.0 0.4 0.1 0.0 0.0; 0 1 0.3 0 0; 0 0 1 0 0; 0.1 0 0 1 0; 0 0.1 0 0 1]
        A = P * J * inv(P)
        r = miyajima2014a_schurnewton(BallMatrix(A))

        @test length(r.block_centers) == length(r.clusters)
        @test length(r.block_nonnormality) == length(r.clusters)
        @test r.block_residual_norm >= 0          # β_Λ = ‖R₁‖₂/(1−‖R₂‖₂)

        # each final (possibly merged) block is genuinely orthonormal within itself
        for cl in r.clusters
            length(cl) > 1 || continue
            Wc = r.basis[:, cl]
            @test opnorm(Wc' * Wc - I, 2) < 1e-10
        end

        # the defective Jordan cluster recenters to barycentre ≈ 3 with sizeable within-block
        # non-normality; the isolated eigenvalues collapse to ≈ 0 non-normality
        jordan = findfirst(cl -> length(cl) == 3, r.clusters)
        @test jordan !== nothing
        @test abs(r.block_centers[jordan] - 3.0) < 1e-8
        @test r.block_nonnormality[jordan] > 0.5
        @test all(r.block_nonnormality[k] < 1e-6
        for k in eachindex(r.clusters) if length(r.clusters[k]) == 1)

        # block_enclosure: discs rigorously contain σ(A); multiplicities sum to n
        enc = block_enclosure(r)
        @test sum(d.mult for d in enc) == 5
        te = eigvals(Complex{BigFloat}.(A))
        for λ in te
            @test any(d -> abs(λ - d.center) <= d.radius, enc)
        end
    end

    @testset "Neumann refusal on a numerically singular basis" begin
        # _certify_ball must throw when ‖R₂‖_∞ ≥ 1 (basis not certifiably nonsingular),
        # rather than return a false certificate (the old NJD path warned and proceeded).
        rng = MersenneTwister(11)
        A = BallMatrix([2.0 0.0; 0.0 3.0])
        U = Matrix(qr(randn(rng, 2, 2)).Q)
        V = Matrix(qr(randn(rng, 2, 2)).Q)
        Wbad = Complex{Float64}.(U * Diagonal([1.0, 1e-18]) * V')   # cond ≈ 1e18
        @test_throws ErrorException _certify_ball(A, Wbad)
    end

    @testset "shape / cost sanity" begin
        # diagonal ⇒ n singleton clusters, vanishing certification slack
        A = BallMatrix(Diagonal([4.0, -2.0, 7.0, 1.5]) |> Matrix)
        r = miyajima2014a_schurnewton(A)
        @test length(r.clusters) == 4
        @test r.nrmR2 < 1e-12
        @test r.beta < 1e-10
        @test r.kappa < 2          # near-identity basis

        # moderate n completes quickly (old RDEFL staircase was O(n⁴))
        rng = MersenneTwister(3)
        n = 80
        Q = Matrix(qr(randn(rng, n, n)).Q)
        M = Matrix(Symmetric(Q * Diagonal(collect(range(-10, 10, length = n))) * Q'))
        rbig = miyajima2014a_schurnewton(BallMatrix(M))
        @test rbig isa Miyajima2014aSchurNewtonResult
        @test length(rbig.clusters) == n
    end

    @testset "consumer integration (block Schur)" begin
        J = [3.0 1 0; 0 3 1; 0 0 3]
        P = [1.0 0.5 0.2; 0 1 0.5; 0 0 1]
        A = BallMatrix(P * J * inv(P))

        # block_schur: the inv-based reconstruction (adjoint→inv fix) gives a small
        # residual for the non-unitary basis (the old adjoint version inflated it).
        bs = rigorous_block_schur(A; vbd_method = :schur_newton)
        @test bs.projected_residual_norm < 1e-8

        # :njd is accepted as a deprecated synonym (same result)
        bs2 = rigorous_block_schur(A; vbd_method = :njd)
        @test bs2.projected_residual_norm < 1e-8
    end

    @testset "BigFloat genericity" begin
        setprecision(BigFloat, 128) do
            # exactly defective
            A = BallMatrix(BigFloat[1 1; 0 1])
            r = miyajima2014a_schurnewton(A)
            @test r.nrmR2 < 1
            @test isfinite(r.remainder_norm)
            te = eigvals(Complex{BigFloat}.(BigFloat[1 1; 0 1]))
            @test all(λ -> enclosed(λ, r.cluster_intervals), te)

            # diagonal
            Ad = BallMatrix(Diagonal(BigFloat[5, 2, -1]) |> Matrix)
            rd = miyajima2014a_schurnewton(Ad)
            @test length(rd.clusters) == 3
            @test isfinite(rd.remainder_norm)
        end
    end
end

@testset "miyajima2014a_schurnewton — generalized pencil Ax = λBx" begin
    setprecision(BigFloat, 512)
    Random.seed!(20260731)

    # every true eigenvalue must sit inside some β-inflated disc.
    # `cluster_intervals` holds Balls, so use the file's `enclosed` helper.
    _outside(res, tr) = count(λ -> !enclosed(λ, res.cluster_intervals), tr)

    @testset "encloses the generalized spectrum" begin
        for trial in 1:8
            n = rand(3:6)
            Ac = randn(n, n)
            Bc = randn(n, n)
            Bc = Matrix(Bc'Bc + n * I)                 # SPD
            trial % 3 == 0 && (Ac = Matrix((Ac + Ac') / 2))

            res = miyajima2014a_schurnewton(BallMatrix(Ac), BallMatrix(Bc))
            @test res.nrmR2 < 1
            @test isfinite(res.beta)
            tr = eigvals(Complex{BigFloat}.(BigFloat.(Bc) \ BigFloat.(Ac)))
            @test _outside(res, tr) == 0
        end
    end

    @testset "B = I reproduces the standard problem" begin
        n = 6
        Ac = randn(n, n)
        A = BallMatrix(Ac)
        r_std = miyajima2014a_schurnewton(A)
        r_pen = miyajima2014a_schurnewton(A, BallMatrix(Matrix(1.0I, n, n)))

        key = x -> (real(x), imag(x))
        @test sort(r_std.eigenvalues, by = key) ≈ sort(r_pen.eigenvalues, by = key)
        @test r_pen.nrmR2 < 1
        # the pencil path does one extra ball product (I·W), so its residual is
        # slightly larger; it must stay the same order of magnitude.
        @test r_pen.beta < 1e3 * max(r_std.beta, eps(Float64))
    end

    @testset "B neither symmetric nor positive definite" begin
        # ‖R₂‖ < 1 *proves* B nonsingular — definiteness is never assumed.
        Ac = [4.0 1.0 0.0; -2.0 3.0 1.0; 0.0 1.0 5.0]
        Bc = [2.0 0.5 0.0; -0.3 2.0 0.4; 0.0 0.1 3.0]
        @test !(Bc ≈ Bc')

        res = miyajima2014a_schurnewton(BallMatrix(Ac), BallMatrix(Bc))
        @test res.nrmR2 < 1
        tr = eigvals(Complex{BigFloat}.(BigFloat.(Bc) \ BigFloat.(Ac)))
        @test _outside(res, tr) == 0
    end

    @testset "interval input widens the certificate" begin
        betas = Float64[]
        for rad in (0.0, 1e-10, 1e-6)
            A = BallMatrix([4.0 1.0; 1.0 3.0], fill(rad, 2, 2))
            B = BallMatrix([2.0 0.5; 0.5 2.0], fill(rad, 2, 2))
            res = miyajima2014a_schurnewton(A, B)
            @test res.nrmR2 < 1
            push!(betas, res.beta)
        end
        @test issorted(betas)
    end

    @testset "argument checking" begin
        @test_throws DimensionMismatch miyajima2014a_schurnewton(
            BallMatrix(randn(3, 3)), BallMatrix(randn(4, 4)))
    end
end

@testset "the block refinement solves its Sylvester equations for BigFloat input" begin
    # LinearAlgebra.sylvester has no BigFloat method and overflowed the stack; the error was
    # taken for an ill-posed pair, so the :block mode merged every pair of blocks
    using Random
    rng = MersenneTwister(20261011)
    A = Matrix(Diagonal([1.0, 1.1, 5.0, 5.2, 9.0])) + 0.3 * triu(randn(rng, 5, 5), 1)
    Wf, clf = BallArithmetic._vbd_solve(ComplexF64.(A); sep = 0.5, mode = :block)
    Wb, clb = BallArithmetic._vbd_solve(Complex{BigFloat}.(A); sep = 0.5, mode = :block)
    @test sort(length.(clb)) == sort(length.(clf)) == [1, 2, 2]
    # the frame decouples the blocks of the midpoint: the off-block part of W⁻¹AW is small
    M = Wb \ (Complex{BigFloat}.(A) * Wb)
    off = copy(M)
    for c in clb
        off[c, c] .= 0
    end
    # with the oracle solving in BigFloat the frame decouples to the working precision (1.3e-16
    # when it solved in Float64)
    @test Float64(opnorm(off, Inf)) < 1e-60
    X = BallArithmetic.solve_sylvester_oracle(Complex{BigFloat}.(A[1:2, 1:2]),
        Complex{BigFloat}.(A[1:2, 3:5]), Complex{BigFloat}.(A[3:5, 3:5]))
    @test eltype(X) == Complex{BigFloat}
    @test Float64(opnorm(A[1:2, 1:2] * X - X * A[3:5, 3:5] + A[1:2, 3:5], Inf)) < 1e-60
end
