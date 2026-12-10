# Tables 2, 3 and 9 of Rump (2022a), regenerated with `verifyeigall(B; method = :rump2022a)`.
#
#   S. M. Rump, Verified error bounds for all eigenvalues and eigenvectors of a matrix,
#   SIAM J. Matrix Anal. Appl. 43 (2022) 1736-1754, doi 10.1137/21M1451440.
#
# Two modes.
#
#   julia --project=. benchmarks/rump2022a_tables.jl run TABLE N K CASES [SEED]
#       TABLE is 2 (real cluster), 3 (complex cluster), 9c (cluster, as Section 3.1) or 9j (true
#       Jordan block, as Section 3.2); K is the cluster or block size, or 1/1 for a double
#       eigenvalue of geometric multiplicity 2 (9j only). Writes one row per test matrix to
#       $RUMP2022A_OUT/data/rump2022a_tables.table<TABLE>.n<N>.k<K>.<hostname>.tsv
#   julia --project=. benchmarks/rump2022a_tables.jl summary
#       Reads every such file and prints, beside the paper's numbers, the statistics the paper
#       reports: the median over the test matrices of the mean (and, for Tables 2 and 3, of the
#       median) of the relative errors, the number of failures, and the mean time ratio.
#
# RUMP2022A_OUT defaults to ~/ResearchData/BallArithmetic_Data/rump2022a_tables.
#
# What the paper fixes and what this driver chooses where it does not:
#
# - Relative error. "The relative error of an interval is the maximum relative distance between
#   two members of the interval" (Section 3, lines 304-306). For a disc of centre m and radius
#   r < |m| that is max |x - y|/|y| = 2r/(|m| - r). An entry whose disc contains 0 has no finite
#   relative error; such entries of the eigenvector inclusions are left out of the mean and the
#   median and counted in the column `xzero`. The paper does not say what it does with them.
# - Statistics (Section 3.1, lines 354-359 and 432-434): per test matrix, the mean and the
#   median of the relative errors of all eigenvalue inclusions and of all eigenvector or
#   invariant-subspace inclusions; per table row, the median of those over the test matrices.
#   Only certified clusters enter, the eigenvalue of a cluster of size p counted p times.
# - Failure: a test matrix for which not every index is in a certified cluster.
# - Time ratio: wall clock of `verifyeigall` over that of `eigen` on the midpoint, both after a
#   warm-up call; the paper's is against Matlab's `eig`.
# - Cluster matrices (Section 3, lines 312-314): J = diag(randn(n)) with a k x k block replaced by
#   lambda on the diagonal and ones on the superdiagonal, V = randn(n, n), B = V \ (J V) in floating
#   point. For k = 1 the paper says "just a random matrix" and B = randn(n, n). The paper does not
#   give the distributions; these are choices. For Table 3 ("complex cluster") lambda =
#   randn() + im*randn(), the rest real, and for k = 1 B = randn(ComplexF64, n, n).
# - True Jordan blocks (Section 3.2, lines 397-402): J diagonal with distinct entries drawn from
#   the integers -2n..2n divided by 8, a k x k block with equal diagonal and superdiagonal ones
#   (for 1/1, two 1 x 1 blocks with the same value), L and U unit lower and upper triangular with
#   off-diagonal entries in {-1, 0, 1}, nonzero with probability 2/n, A = U^-1 L^-1 J L U formed in
#   rational arithmetic and accepted only if every entry is a Float64 exactly. The density, the
#   ranges and the power of two are choices; the paper gives none of them.
# - Test cases per row: Tables 2 and 3 use 100 (Section 3.1); Table 9 uses Table 8, 100, 100, 50,
#   15, 10 for n = 50, 100, 200, 500, 1000.
#
# checked: readrows in CertifiedPseudospectra.jl/bench/certify_feasible.jl -- a bench script of
# another repository, not a package routine; read_tsv_rows below reads this driver's own files.

using BallArithmetic
using LinearAlgebra
using Random
using Printf
using Statistics: mean, median

const SCRIPT = splitext(basename(@__FILE__))[1]
const OUTDIR = get(ENV, "RUMP2022A_OUT",
    joinpath(homedir(), "ResearchData", "BallArithmetic_Data", "rump2022a_tables"))

# ---------------------------------------------------------------------------------------------
# test matrices
# ---------------------------------------------------------------------------------------------

function cluster_test_matrix(rng, n, k, complexcluster::Bool)
    if k == 1
        return complexcluster ? randn(rng, ComplexF64, n, n) : randn(rng, n, n)
    end
    λ = complexcluster ? randn(rng) + im * randn(rng) : randn(rng)
    J = complexcluster ? Matrix{ComplexF64}(Diagonal(randn(rng, n))) :
        Matrix(Diagonal(randn(rng, n)))
    for i in 1:k
        J[i, i] = λ
        i < k && (J[i, i + 1] = 1)
    end
    V = randn(rng, n, n)
    return V \ (J * V)
end

function sparse_unit_triangular_integer(rng, n, lower::Bool)
    M = Matrix{BigInt}(I, n, n)
    p = 2 / n
    for i in 1:n, j in 1:n
        (lower ? i > j : i < j) || continue
        rand(rng) < p && (M[i, j] = rand(rng, (-1, 1)))
    end
    return M
end

function jordan_test_matrix(rng, n, kspec::AbstractString; maxtries = 200)
    for _ in 1:maxtries
        vals = (shuffle(rng, collect(-2n:2n))[1:n]) .// 8
        J = Matrix{Rational{BigInt}}(Diagonal(vals))
        if kspec == "1/1"
            J[2, 2] = J[1, 1]
        else
            k = parse(Int, kspec)
            for i in 1:k
                J[i, i] = J[1, 1]
                i < k && (J[i, i + 1] = 1)
            end
        end
        L = sparse_unit_triangular_integer(rng, n, true)
        U = sparse_unit_triangular_integer(rng, n, false)
        # the inverses of unit triangular integer matrices are integer; `inv` of the Rational
        # matrices is exact
        Li = inv(Rational{BigInt}.(L))
        Ui = inv(Rational{BigInt}.(U))
        A = Ui * (Li * (J * (L * U)))
        all(a -> Float64(a) == a, A) && return Float64.(A)
    end
    error("no exactly representable matrix in $maxtries tries")
end

# ---------------------------------------------------------------------------------------------
# relative errors, as the paper defines them
# ---------------------------------------------------------------------------------------------

paper_relerr(m, r) = abs(m) > r ? 2r / (abs(m) - r) : Inf
med_or_nan(v) = isempty(v) ? NaN : median(v)
mean_or_nan(v) = isempty(v) ? NaN : mean(v)

function measure_one(B::Matrix)
    Bb = BallMatrix(B)
    t_new = @elapsed r = verifyeigall(Bb; method = :rump2022a)
    t_eig = @elapsed eigen(B)
    n = size(B, 1)
    eL = Float64[]
    eX = Float64[]
    xzero = 0
    covered = 0
    for (i, c) in enumerate(r.clusters)
        r.certified[i] || continue
        covered += length(c)
        append!(eL, fill(paper_relerr(r.centers[i], r.radii[i]), length(c)))
        Y = r.subspaces[i]
        for (m, ρ) in zip(mid(Y), rad(Y))
            q = paper_relerr(m, ρ)
            isfinite(q) ? push!(eX, q) : (xzero += 1)
        end
    end
    return (; fail = covered < n, covered, meanL = mean_or_nan(eL), medL = med_or_nan(eL),
        meanX = mean_or_nan(eX), medX = med_or_nan(eX), xzero, t_new, t_eig,
        nclusters = length(r.clusters))
end

# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------

function package_commit()
    dir = pkgdir(BallArithmetic)
    c = readchomp(`git -C $dir rev-parse --short HEAD`)
    dirty = !isempty(readchomp(`git -C $dir status --porcelain --untracked-files=no`))
    return dirty ? c * "-dirty" : c
end

function run_table(table::String, n::Int, kspec::String, cases::Int, seed::Int)
    table in ("2", "3", "9c", "9j") || error("TABLE is 2, 3, 9c or 9j")
    host = gethostname()
    mkpath(joinpath(OUTDIR, "data"))
    kname = replace(kspec, "/" => "-")
    path = joinpath(OUTDIR, "data", "$SCRIPT.table$table.n$n.k$kname.$host.tsv")
    # warm-up on a small matrix of the same kind, so that compilation is not timed
    warm = table == "9j" ? jordan_test_matrix(MersenneTwister(0), 12, kspec) :
           cluster_test_matrix(MersenneTwister(0), 12, min(parse(Int, kspec), 3), table == "3")
    measure_one(warm)
    t0 = time()
    open(path, "w") do io
        println(io, "# $SCRIPT.jl, BallArithmetic commit $(package_commit()), host $host, ",
            "julia threads $(Threads.nthreads()), BLAS threads $(BLAS.get_num_threads()), ",
            "julia $(VERSION), started $(Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))")
        println(io, "# table $table n $n k $kspec cases $cases seed $seed; relerr = 2r/(|m| - r) ",
            "over certified clusters; xzero = eigenvector entries whose disc contains 0")
        println(io, join(["case", "seed", "fail", "covered", "nclusters", "meanL", "medL",
            "meanX", "medX", "xzero", "t_new", "t_eig"], '\t'))
        for c in 1:cases
            s = seed + c
            rng = MersenneTwister(s)
            B = table == "9j" ? jordan_test_matrix(rng, n, kspec) :
                cluster_test_matrix(rng, n, parse(Int, kspec), table == "3")
            m = measure_one(B)
            println(io, join(Any[c, s, m.fail, m.covered, m.nclusters,
                    @sprintf("%.3e", m.meanL), @sprintf("%.3e", m.medL),
                    @sprintf("%.3e", m.meanX), @sprintf("%.3e", m.medX), m.xzero,
                    @sprintf("%.4f", m.t_new), @sprintf("%.4f", m.t_eig)], '\t'))
            flush(io)
        end
        println(io, @sprintf("# finished, wall clock %.1f s", time() - t0))
    end
    println(path)
end

# ---------------------------------------------------------------------------------------------
# the paper's numbers, read from the PDF in the library (Rump2022a.pdf, pp. 10 and 14)
# ---------------------------------------------------------------------------------------------

# Tables 2 and 3: (n, k) => (mean L, median L, mean X, median X, fail, t_new/t_eig)
const PAPER_T2 = Dict(
    (100, "1") => (3.2e-16, 3.2e-16, 1.2e-15, 1.1e-15, 0, 6.8),
    (200, "1") => (3.2e-16, 3.2e-16, 1.7e-15, 1.9e-15, 0, 5.0),
    (500, "1") => (3.3e-16, 3.3e-16, 2.6e-15, 2.6e-15, 0, 9.2),
    (1000, "1") => (3.1e-16, 3.1e-16, 3.4e-15, 3.8e-15, 0, 10.9),
    (100, "2") => (6.0e-9, 4.0e-14, 1.8e-11, 3.0e-12, 0, 12.1),
    (200, "2") => (3.1e-9, 4.5e-14, 4.7e-11, 6.9e-12, 0, 8.3),
    (500, "2") => (1.0e-9, 4.7e-14, 1.4e-10, 1.9e-11, 0, 9.2),
    (1000, "2") => (7.5e-10, 5.1e-14, 3.4e-10, 3.9e-11, 0, 19.6))
const PAPER_T3 = Dict(
    (100, "1") => (3.1e-16, 3.1e-16, 1.0e-15, 1.1e-15, 0, 3.7),
    (200, "1") => (3.3e-16, 3.3e-16, 1.4e-15, 1.4e-15, 0, 3.2),
    (500, "1") => (3.2e-16, 3.1e-16, 2.1e-15, 2.1e-15, 0, 4.5),
    (1000, "1") => (3.3e-16, 3.3e-16, 3.0e-15, 3.7e-15, 0, 5.0),
    (100, "2") => (7.4e-9, 4.3e-14, 1.7e-11, 3.0e-12, 0, 17.1),
    (200, "2") => (5.1e-9, 4.5e-14, 4.4e-11, 6.7e-12, 0, 11.7),
    (500, "2") => (3.6e-9, 4.9e-14, 1.4e-10, 1.9e-11, 0, 18.9),
    (1000, "2") => (1.9e-9, 5.2e-14, 3.3e-10, 4.0e-11, 0, 20.6))
# Table 9, the columns of the new method: (n, k) => (L, X, fail); the upper block is clusters
# (9c), the lower one true Jordan blocks (9j)
const PAPER_T9C = Dict(
    (50, "1") => (3.2e-16, 1.0e-15, 0), (100, "1") => (3.2e-16, 1.1e-15, 0),
    (200, "1") => (3.2e-16, 1.9e-15, 0), (500, "1") => (3.3e-16, 2.6e-15, 0),
    (1000, "1") => (3.1e-16, 3.8e-15, 0),
    (50, "2") => (3.5e-8, 2.3e-16, 0), (100, "2") => (2.8e-8, 1.5e-16, 0),
    (200, "2") => (5.2e-9, 2.0e-16, 0), (500, "2") => (9.4e-9, 2.6e-16, 0),
    (1000, "2") => (6.2e-8, 2.7e-16, 0),
    (50, "3") => (1.4e-5, 2.7e-16, 0), (100, "3") => (2.5e-6, 2.7e-16, 0),
    (200, "3") => (3.6e-6, 2.7e-16, 0), (500, "3") => (7.4e-7, 2.7e-16, 0),
    (50, "5") => (1.2e-3, 3.4e-16, 0), (100, "5") => (6.3e-4, 3.8e-16, 0),
    (200, "5") => (2.5e-4, 4.6e-16, 2), (500, "5") => (1.9e-4, 4.2e-16, 1),
    (50, "10") => (2.0e-2, 2.9e-15, 30), (100, "10") => (9.3e-3, 5.0e-15, 36),
    (200, "10") => (6.8e-4, 1.2e-15, 13), (500, "10") => (2.3e-4, 4.5e-15, 9))
const PAPER_T9J = Dict(
    (50, "1/1") => (5.1e-16, 1.4e-10, 0), (100, "1/1") => (1.4e-13, 4.3e-10, 0),
    (50, "2") => (2.6e-8, 1.9e-10, 0), (100, "2") => (1.9e-6, 4.8e-10, 0),
    (50, "3") => (1.6e-4, 3.1e-10, 0), (100, "3") => (5.6e-5, 6.5e-10, 0),
    (50, "5") => (3.9e-3, 5.4e-10, 2), (100, "5") => (1.7e-3, 1.2e-9, 4))

function read_tsv_rows(path)
    rows = Dict{Symbol, String}[]
    header = Symbol[]
    for line in eachline(path)
        startswith(line, "#") && continue
        f = split(line, '\t')
        if isempty(header)
            header = Symbol.(f)
            continue
        end
        push!(rows, Dict(zip(header, String.(f))))
    end
    return rows
end

function print_summary()
    dir = joinpath(OUTDIR, "data")
    files = filter(f -> startswith(f, SCRIPT * ".table") && endswith(f, ".tsv"), readdir(dir))
    fmt(x) = isnan(x) ? "NaN" : @sprintf("%.1e", x)
    for (table, paper) in (("2", PAPER_T2), ("3", PAPER_T3), ("9c", PAPER_T9C), ("9j", PAPER_T9J))
        println("\n## Table $table")
        for (n, k) in sort(collect(keys(paper)); by = x -> (length(x[2]), x[2], x[1]))
            kname = replace(k, "/" => "-")
            fs = filter(f -> occursin(".table$table.n$n.k$kname.", f), files)
            isempty(fs) && (println("n $n k $k: not run"); continue)
            rows = reduce(vcat, [read_tsv_rows(joinpath(dir, f)) for f in fs])
            ok = filter(r -> r[:covered] != "0", rows)
            g(s) = med_or_nan(filter(!isnan, [parse(Float64, r[s]) for r in ok]))
            nfail = count(r -> r[:fail] == "true", rows)
            ratio = mean_or_nan([parse(Float64, r[:t_new]) / parse(Float64, r[:t_eig]) for r in rows])
            xz = sum(parse(Int, r[:xzero]) for r in rows)
            p = paper[(n, k)]
            if table in ("2", "3")
                @printf("n %4d k %-3s cases %3d | meanL %s (%s) medL %s (%s) | meanX %s (%s) medX %s (%s) | fail %d (%d) | ratio %.1f (%.1f) | xzero %d\n",
                    n, k, length(rows), fmt(g(:meanL)), fmt(p[1]), fmt(g(:medL)), fmt(p[2]),
                    fmt(g(:meanX)), fmt(p[3]), fmt(g(:medX)), fmt(p[4]), nfail, p[5], ratio, p[6], xz)
            else
                @printf("n %4d k %-3s cases %3d | L %s (%s) | X %s (%s) | fail %d (%d) | ratio %.1f | xzero %d\n",
                    n, k, length(rows), fmt(g(:meanL)), fmt(p[1]), fmt(g(:meanX)), fmt(p[2]),
                    nfail, p[3], ratio, xz)
            end
        end
    end
    println("\nIn parentheses: Rump (2022a). Medians over the test matrices of the per-matrix mean ",
        "(and median) relative errors, certified clusters only.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode = isempty(ARGS) ? "" : ARGS[1]
    if mode == "run"
        length(ARGS) >= 5 || error("run TABLE N K CASES [SEED]")
        run_table(ARGS[2], parse(Int, ARGS[3]), ARGS[4], parse(Int, ARGS[5]),
            length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2022_0000)
    elseif mode == "summary"
        print_summary()
    else
        error("usage: rump2022a_tables.jl run TABLE N K CASES [SEED] | summary")
    end
end
