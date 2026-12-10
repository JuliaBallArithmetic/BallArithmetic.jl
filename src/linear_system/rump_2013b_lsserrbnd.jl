# Algorithm 4.2 (LssErrBnd) of
#
#   @Article{Rump2013b,
#     author  = {Rump, Siegfried M.},
#     title   = {Accurate solution of dense linear systems, Part II: Algorithms using directed
#                rounding},
#     journal = {Journal of Computational and Applied Mathematics},
#     year    = {2013}, volume = {242}, pages = {185--212},
#     doi     = {10.1016/j.cam.2012.09.024},
#   }
#
# with its residual iteration, Algorithm 4.13 (ResidIter) of Part I (Rump2013, same journal,
# pages 157-184), and its Perron vector iteration, Algorithm 3.2 (MVector). The extra-precise
# products of the paper (Algorithm 4.1, Dot2, and Algorithm 3.4 of Part I, Dot2Near) are the
# package's `_accurate_product_sum`, which encloses a sum of products as if accumulated in twice
# the working precision.

"""
    _rump2013b_mvector(E, d; iterations = 15) -> (u, v)

Algorithm 3.2 (MVector) of [Rump2013b](@cite): a power iteration on `D⁻¹E`, `D = diag(d)`, for a
positive vector `v` with `(D − E)v ≥ u`. All of it is rounded downward, so the `u` returned is a
lower bound of `(D − E)v`; `u > 0` and `v > 0` prove `D − E` an M-matrix when `E ≥ 0`.

The iterate is `v ← D⁻¹Ev + eps`, the `eps` keeping it positive where a row of `E` is zero; the
iteration stops when two successive iterates are proportional to within 0.1%, and `u` is then
either positive or no longer increasing.
"""
function _rump2013b_mvector(E::AbstractMatrix{T}, d::AbstractVector{T};
        iterations::Integer = 15) where {T <: AbstractFloat}
    vnew = T[div_down(one(T), di) for di in d]
    v = vnew
    u = similar(d)
    minu = T(-Inf)
    for _ in 1:iterations
        v = vnew
        minuold = minu
        # w ≤ −E v: E, v ≥ 0, so minus an upper bound of E v
        w = -_product_up(E, v)
        u = T[add_down(mul_down(d[i], v[i]), w[i]) for i in eachindex(d)]
        minu = minimum(u)
        vnew = T[add_down(div_down(-w[i], d[i]), eps(T)) for i in eachindex(d)]
        r = vnew ./ v
        (maximum(r) < 1.001 * minimum(r)) && (minu > 0 || minu < minuold) && break
    end
    return u, v
end

"""
    _rump2013b_residiter(A, b, R; iterations = 10) -> xs

Algorithm 4.13 (ResidIter) of Part I, [Rump2013](@cite): `xs = R b` improved by residual
iterations `xs ← xs − R(A xs − b)`, the residual accumulated in twice the working precision. A
correction is accepted only when its norm decreases, and the iteration stops after the first step
when the correction is below `1e-9‖xs‖`, when it is below `eps‖xs‖`, or when it decreases by less
than a factor 0.3. Nothing in the bounds depends on `xs`: it only has to be a good approximation.
"""
function _rump2013b_residiter(A::AbstractMatrix, b::AbstractVecOrMat, R::AbstractMatrix;
        iterations::Integer = 10)
    T = real(eltype(A))
    B = b isa AbstractVector ? reshape(b, :, 1) : b
    xs = R * B
    k = size(B, 2)
    Ik = Matrix{eltype(B)}(I, k, k)
    normxs = maximum(abs, xs; init = zero(T))
    N = T(Inf)
    for iter in 1:iterations
        Nold = N
        res = mid(_accurate_product_sum(((A, xs, one(T)), (B, Ik, -one(T)))))
        d = R * res
        N = maximum(abs, d; init = zero(T))
        N < Nold && (xs = xs - d)
        ((iter == 1 && N < 1e-9 * normxs) || N < eps(T) * normxs || N >= 0.3 * Nold) && break
    end
    return b isa AbstractVector ? vec(xs) : xs
end

"""
    _rump2013b_lsserrbnd(A::BallMatrix, b::BallArray; illco = false) -> VerifyLssResult

Algorithm 4.2 (LssErrBnd) of [Rump2013b](@cite), reached through [`verifylss`](@ref) with
`method = :rump2013b`. Encloses `A⁻¹b` for every matrix in the ball `A` and every right-hand side
in the ball `b`, proving every such matrix nonsingular.

The steps, numbered as the lines of the paper's algorithm:

- 4-5: `R ≈ mid(A)⁻¹` and `xs` from `R mid(b)` by the residual iteration of Part I,
  [`_rump2013b_residiter`](@ref);
- 6-11: `c ≥ |R(A xs − b)|`, with the residual enclosed in twice the working precision when `A` and
  `b` are point data and in ball arithmetic otherwise;
- 12-17: `C ∋ RA`, its splitting `⟨C⟩ ≥ diag(d) − E` (the package's [`comparison_matrix`](@ref)),
  and the proof that `C` is an H-matrix by a positive `v` with `(diag(d) − E)v ≥ u > 0`, from
  [`_rump2013b_mvector`](@ref);
- 18-21: the bound of Theorem 2.1, `|A⁻¹b − xs| ≤ (D⁻¹ + v wᵀ)c` with `w_k ≥ max_i E_ik/(u_i d_k)`;
- 22-28: up to 15 improvements `err ← min(err, D⁻¹(c + E err))`, which is (2.13);
- 34-35, when `illco = true`, the data are points and lines 4-33 failed: the algorithm applied
  again to the system `(RA) x = Rb`, with `RA` and `Rb` enclosed in twice the working precision
  (Section 6 of the paper, for condition numbers beyond `u⁻¹`).

Two places differ in form from the printed code, and neither changes the statement:

- `d` is a lower bound of `|C_ii|` ([`mig`](@ref)), where the printed line 13 takes the lower end
  of `C_ii` and requires it positive. For a real `C` with positive diagonal the two agree; for a
  negative or complex diagonal `⟨C⟩` is formed with `|C_ii|` all the same, and Lemma 2.2 of the
  paper is stated for complex `C`.
- In line 19, `w = max(E./(u*d'))` is evaluated in rounding upward, which rounds the denominator
  `u_i d_k` upward and the quotient therefore not always above `E_ik/(u_i d_k)`. The denominator
  is rounded downward here, so that `w_k ≥ max_i E_ik/(u_i d_k)` holds as (3.15) requires.

`spectral_radius_bound` in the result is an upper bound of `‖I − RA‖₂`, for comparison with the
other methods; it plays no part in the proof, and `iterations` counts the improvements of line 23.
"""
function _rump2013b_lsserrbnd(A::BallMatrix{T}, b::BallArray{T, N};
        illco::Bool = false) where {T <: AbstractFloat, N}
    n = size(A, 1)
    NT = promote_type(eltype(mid(A)), eltype(mid(b)))
    k = N == 1 ? 1 : size(b, 2)
    failed(spr = T(Inf), cnd = T(Inf)) = VerifyLssResult(
        N == 1 ? BallVector(zeros(NT, n), fill(T(Inf), n)) :
        BallMatrix(zeros(NT, n, k), fill(T(Inf), n, k)), false, 0, spr, cnd)

    Am = Matrix{NT}(mid(A))
    bm = N == 1 ? Vector{NT}(mid(b)) : Matrix{NT}(mid(b))
    # line 4
    R = try
        inv(Am)
    catch e
        e isa Union{SingularException, LAPACKException} || rethrow()
        return failed()
    end
    all(isfinite, R) || return failed()
    cond_A = opnorm(Am, 2) * opnorm(R, 2)
    # line 5
    xs = _rump2013b_residiter(Am, bm, R)
    all(isfinite, xs) || return failed(T(Inf), cond_A)
    Xs = N == 1 ? reshape(xs, :, 1) : xs
    Bb = N == 1 ? BallMatrix(reshape(mid(b), :, 1), reshape(rad(b), :, 1)) :
         BallMatrix(mid(b), rad(b))
    Rb = BallMatrix(R)
    # lines 6-11: c ≥ |R(A xs − b)|
    tol = any(!iszero, rad(A)) || any(!iszero, rad(b))
    res = if tol
        A * BallMatrix(Xs) - Bb
    else
        _accurate_product_sum(((Am, Xs, one(T)), (Matrix{NT}(mid(Bb)), Matrix{NT}(I, k, k),
            -one(T))))
    end
    cR = Rb * res
    c = [mag(cR[i, j]) for i in 1:n, j in 1:k]
    # line 12
    C = Rb * A
    spr = upper_bound_L2_opnorm(BallMatrix(Matrix{NT}(I, n, n)) - C)
    # lines 13-17
    M = comparison_matrix(C)
    d = T[M[i, i] for i in 1:n]
    ok = all(>(0), d) && all(isfinite, M) && all(isfinite, c)
    if ok
        E = T[i == j ? zero(T) : -M[i, j] for i in 1:n, j in 1:n]
        u, v = _rump2013b_mvector(E, d)
        ok = all(>(0), u) && all(>(0), v)
    end
    if ok
        # line 19: w_k ≥ max_i E_ik / (u_i d_k), the denominator rounded down
        w = zeros(T, n)
        @inbounds for kk in 1:n, i in 1:n
            w[kk] = max(w[kk], div_up(E[i, kk], mul_down(u[i], d[kk])))
        end
        # line 20
        dinv = T[div_up(one(T), di) for di in d]
        # line 21: err = dinv .* c + v (w c), w a row vector
        wc = _product_up(reshape(w, 1, n), c)
        err = T[add_up(mul_up(dinv[i], c[i, j]), mul_up(v[i], wc[1, j])) for i in 1:n, j in 1:k]
        # lines 22-28
        Nn = T(Inf)
        iters = 0
        for iter in 1:15
            iters = iter
            Eerr = _product_up(E, err)
            err = T[min(err[i, j], mul_up(dinv[i], add_up(c[i, j], Eerr[i, j])))
                    for i in 1:n, j in 1:k]
            Nold = Nn
            Nn = maximum(err)
            Nn >= 0.99 * Nold && break
            maximum(abs.(err) ./ abs.(Xs)) <= eps(T) && break
        end
        # line 29
        sol = N == 1 ? BallVector(xs, vec(err)) : BallMatrix(xs, err)
        return VerifyLssResult(sol, true, iters, spr, cond_A)
    end
    # lines 34-35: phase II on (RA) x = Rb for point data
    if illco && !tol
        RA = _accurate_product_sum(((R, Am, one(T)),))
        RB = _accurate_product_sum(((R, Matrix{NT}(mid(Bb)), one(T)),))
        rhs = N == 1 ? BallVector(vec(mid(RB)), vec(rad(RB))) : RB
        r2 = _rump2013b_lsserrbnd(RA, rhs; illco = false)
        return VerifyLssResult(r2.solution, r2.certified, r2.iterations, spr, cond_A)
    end
    return failed(spr, cond_A)
end
