# The product of two-limb ball matrices (`twolimb_mul`) against the one-limb `BallMatrix` product
# (`*`, MMul4) and against the four point products of `_lange_rump_two_terms` (the fallback of
# `twolimb_mul`), on width and on cost.
#
# Inputs: A = A1 + A2 with A1 = (U − 1/2) exp(φ N(0,1)) and A2 = (U' − 1/2)|A1| 2^-53, the same for
# B; radius rel·|A1| (rel = 0 for point inputs). The BallMatrix product gets centre A1 (the
# leading limb) and radius rel|A1| + |A2|, an enclosure of the same set. Reported per n, φ, rel and
# method: the median wall clock of `reps` runs after one warm-up, the k used, and log2 of the
# median and of the largest radius divided by fl(|A1||B1|).
#
# Run: julia --project=. -t <threads> benchmarks/twolimb_product.jl
# Writes ~/ResearchData/BallArithmetic_Data/twolimb_product/data/twolimb_product.<host>.tsv and
# logs/twolimb_product.<host>.log, the first lines carrying host, threads, BLAS threads and commit.

using BallArithmetic
using LinearAlgebra
using Random
using Printf
using Statistics

const BA = BallArithmetic
const SCRIPT = splitext(basename(@__FILE__))[1]
const HOST = gethostname()
const COMMIT = readchomp(`git -C $(dirname(@__DIR__)) rev-parse --short HEAD`)
const DIRTY = !isempty(readchomp(`git -C $(dirname(@__DIR__)) status --porcelain --untracked-files=no`))
const OUT = joinpath(homedir(), "ResearchData", "BallArithmetic_Data", "twolimb_product")

function twolimb_rand(rng, φ, n)
    A1 = (rand(rng, n, n) .- 0.5) .* exp.(φ .* randn(rng, n, n))
    A2 = (rand(rng, n, n) .- 0.5) .* abs.(A1) .* 2.0^-53
    return A1, A2
end

function timed(f; reps = 3)
    f()
    ts = Float64[]
    local out
    for _ in 1:reps
        t = @elapsed (out = f())
        push!(ts, t)
    end
    return out, median(ts)
end

function main()
    mkpath(joinpath(OUT, "data")); mkpath(joinpath(OUT, "logs"))
    tsv = joinpath(OUT, "data", "$SCRIPT.$HOST.tsv")
    logf = joinpath(OUT, "logs", "$SCRIPT.$HOST.log")
    header = @sprintf("# %s commit %s%s | host %s | julia %s | threads %d | BLAS threads %d | %s",
        "benchmarks/$SCRIPT.jl", COMMIT, DIRTY ? " (dirty)" : "", HOST, VERSION,
        Threads.nthreads(), BLAS.get_num_threads(), Sys.cpu_info()[1].model)
    rng = MersenneTwister(20261215)
    t0 = time()
    open(logf, "w") do log
        open(tsv, "w") do io
            println(io, header)
            println(io, "n\tphi\trel\tmethod\tk\tseconds\tlog2_median_r\tlog2_max_r")
            println(log, header)
            for n in (256, 512, 1024), φ in (0.5, 2.0), rel in (0.0, 2.0^-80)
                A1, A2 = twolimb_rand(rng, φ, n); B1, B2 = twolimb_rand(rng, φ, n)
                rA, rB = rel .* abs.(A1), rel .* abs.(B1)
                AB = abs.(A1) * abs.(B1)
                A = TwoLimbBallMatrix(A1, A2, rA); B = TwoLimbBallMatrix(B1, B2, rB)
                k = BA._twolimb_default_k(n, Float64, BA._twolimb_target(A, B))
                Ab = BallMatrix(A1, BA.add_up.(rA, abs.(A2))); Bb = BallMatrix(B1, BA.add_up.(rB, abs.(B2)))
                rows = Tuple{String, Int, Float64, Matrix{Float64}}[]
                C, t = timed(() -> A * B); push!(rows, ("twolimb_mul", k, t, C.r))
                C, t = timed(() -> Ab * Bb); push!(rows, ("BallMatrix*", 0, t, rad(C)))
                if rel == 0
                    r, t = timed(() -> BA._lange_rump_two_terms(((A1, B1, 1), (A1, B2, 1), (A2, B1, 1), (A2, B2, 1)); k))
                    push!(rows, ("four_terms", k, t, r === nothing ? fill(Inf, n, n) : r[3]))
                end
                for (name, kk, t, R) in rows
                    q = R ./ AB
                    line = @sprintf("%d\t%.1f\t%s\t%s\t%d\t%.4f\t%.1f\t%.1f", n, φ, rel == 0 ? "0" : "2^-80",
                        name, kk, t, log2(median(q)), log2(maximum(q)))
                    println(io, line); println(log, line); println(line); flush(io)
                end
            end
            @printf(log, "# total wall %.1f s\n", time() - t0)
        end
    end
end

main()
