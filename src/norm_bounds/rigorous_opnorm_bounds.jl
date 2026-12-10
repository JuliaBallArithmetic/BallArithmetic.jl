export collatz_upper_bound_L2_opnorm, definiteness_bound_L2_opnorm,
       upper_bound_L1_opnorm, upper_bound_L_inf_opnorm, upper_bound_L2_opnorm,
       svd_bound_L2_opnorm, upper_bound_frobenius, upper_abs

"""
    upper_abs(A)

Entrywise upper bound of `|C| + R` for a ball matrix with midpoint `C` and radius `R`, so that
`|X| ≤ upper_abs(A)` entrywise for every `X` in the ball; for a plain matrix, of `|A|`.

Every norm bound below goes through this matrix: the spectral, Frobenius, ℓ¹ and ℓ^∞ norms are
monotone in the moduli of the entries (Higham, *Accuracy and Stability of Numerical Algorithms*,
2nd ed., Lemma 6.6, for the spectral norm), so a bound on the norm of `|C| + R` bounds the norm of
every matrix in the ball, and it is never larger than the norm of `C` plus the norm of `R`.

For `Float32` and `Float64` the moduli are formed with [`abs_up`](@ref), as `√(re² + im²)` rounded
upward operation by operation, because the complex `abs` is `hypot`, which is not correctly
rounded and so is not a bound under `RoundUp`.
"""
function upper_abs(A::BallMatrix{T}) where {T <: Union{Float32, Float64}}
    C, R = A.c, A.r
    out = Matrix{T}(undef, size(C))
    @inbounds for j in axes(C, 2), i in axes(C, 1)
        out[i, j] = add_up(abs_up(C[i, j]), R[i, j])
    end
    return out
end
# BigFloat: the same construction with the MPFR directed operations, so no rounding mode is set
upper_abs(A::BallMatrix{BigFloat}) = add_up.(abs_up.(A.c), A.r)
upper_abs(A::BallMatrix{T}) where {T} = add_up.(abs_up.(A.c), A.r)
upper_abs(A::AbstractMatrix{<:Union{Float32, Float64, Complex{Float32}, Complex{Float64}}}) =
    [abs_up(x) for x in A]

# Collatz's inclusion for a nonnegative matrix M, applied through the map x ↦ Mx:
#
#     ρ(M) ≤ max_i (Mx)_i / x_i      for every positive vector x
#
# (L. Collatz, Einschließungssatz für die charakteristischen Zahlen von Matrizen, Math. Z. 48
# (1942) 221-226, doi 10.1007/BF01180013; used in this form in (3.3) of Rump (2011), quoted at
# `collatz_upper_bound_L2_opnorm`). The hypothesis is x > 0 in every component, so the iterate is
# kept strictly positive: it is normalised by its largest entry and floored at eps, which is
# allowed because ANY positive vector gives a bound, and the iteration only chooses a good one.
# What must be rounded is the last step alone: `mulM_up(x)` is an entrywise upper bound of `Mx`,
# formed by the callers with `_product_up` (a product of nonnegative arrays with the rounding mode
# upward, or its replacement where the BLAS does not follow the mode), and each quotient is
# taken with `div_up`. A result that is not a number is returned as Inf, never as NaN.
function _collatz_quotient_up(mulM, mulM_up, n::Integer, ::Type{RT},
        iterates::Integer) where {RT <: AbstractFloat}
    n == 0 && return zero(RT)
    x = ones(RT, n)
    for _ in 1:iterates
        y = mulM(x)::Vector{RT}
        smax = maximum(y)
        (isfinite(smax) && smax > 0) || break
        x = max.(y ./ smax, eps(RT))
    end
    # the assertion gives the compiler the type that the closure hides from it
    y = mulM_up(x)::Vector{RT}
    lam = zero(RT)
    for i in 1:n
        q = div_up(y[i], x[i])
        q >= 0 || return RT(Inf)               # NaN, or a negative entry that should not exist
        lam = max(lam, q)
    end
    return lam
end

"""
    collatz_upper_bound_L2_opnorm(A::BallMatrix; iterates = 5)

A rigorous upper bound on the spectral norm of every matrix in the ball `A`, by Collatz's
inclusion applied to `|A|ᵀ|A|`.

# Reference

S. M. Rump, *Verified bounds for singular values, in particular for the spectral norm of a matrix
and its inverse*, BIT Numer. Math. **51** (2011) 367-384, doi 10.1007/s10543-010-0294-0, Section 3:
for real or complex `A`,

    ‖A‖₂ ≤ ‖ |A| ‖₂                                                      (3.2)

and, for nonnegative `B`, since `‖B‖₂² = ρ(BᵀB)` and `BᵀB` is nonnegative, "Collatz' Theorem in
Perron-Frobenius Theory yields"

    ‖B‖₂² ≤ max_i (Bᵀ(Bx))_i / x_i      for every positive vector x.     (3.3)

"Few power set iterations starting with the vector of 1's" give the vector. Here `B` is
[`upper_abs`](@ref)`(A)`, an entrywise upper bound of `|M|` for every `M` in the ball, which is
enough because `ρ` is monotone on nonnegative matrices.

`iterates` is the number of power iterations used to choose `x`; any value, including zero, gives
a valid bound (with zero it is `√‖BᵀB‖_∞`). The result is `Inf` when the quotient is not finite.
"""
function collatz_upper_bound_L2_opnorm(A::BallMatrix{T}; iterates = 5) where {T}
    k = size(A, 2)
    RT = real(eltype(A.c))
    absA = upper_abs(A)
    lam = _collatz_quotient_up(x -> absA' * (absA * x),
        x -> _product_up(absA', _product_up(absA, x)), k, RT, iterates)
    # asserted: inference gives Union{Float64, BigFloat} for RoundingEmulator's sqrt_up
    return (isfinite(lam) ? sqrt_up(lam) : RT(Inf))::RT
end

using LinearAlgebra

# the largest column sum and the largest row sum of a nonnegative matrix, rounded upward
function _colrow_sums_up(M::AbstractMatrix{T}) where {T}
    m, n = size(M)
    c1 = zero(T)
    rs = zeros(T, m)
    @inbounds for j in 1:n
        s = zero(T)
        for i in 1:m
            s = add_up(s, M[i, j])
            rs[i] = add_up(rs[i], M[i, j])
        end
        c1 = max(c1, s)
    end
    return c1, (m == 0 ? zero(T) : maximum(rs))
end

"""
    upper_bound_L1_opnorm(A::BallMatrix{T})

Rigorous upper bound on the ℓ¹ operator norm (largest column sum) of every matrix in the ball
`A`: the largest column sum of [`upper_abs`](@ref)`(A)`, rounded upward.
"""
function upper_bound_L1_opnorm(A::BallMatrix{T}) where {T <: Union{Float32, Float64}}
    return _colrow_sums_up(upper_abs(A))[1]
end
# the same in any other arithmetic (BigFloat): no rounding mode is set
upper_bound_L1_opnorm(A::BallMatrix{T}) where {T} = _colrow_sums_up(upper_abs(A))[1]

"""
    upper_bound_L_inf_opnorm(A::BallMatrix{T})

Rigorous upper bound on the ℓ^∞ operator norm (largest row sum) of every matrix in the ball `A`:
the largest row sum of [`upper_abs`](@ref)`(A)`, rounded upward.
"""
function upper_bound_L_inf_opnorm(A::BallMatrix{T}) where {T <: Union{Float32, Float64}}
    return _colrow_sums_up(upper_abs(A))[2]
end
upper_bound_L_inf_opnorm(A::BallMatrix{T}) where {T} = _colrow_sums_up(upper_abs(A))[2]

"""
    upper_bound_frobenius(A::BallMatrix) -> T

Rigorous upper bound on the Frobenius norm of every matrix in the ball `A`: the Frobenius norm of
[`upper_abs`](@ref)`(A)`, accumulated with upward rounding.

The Frobenius norm is the entrywise ℓ² norm of the matrix, `√(Σ_ij |a_ij|²)`, and it is not an
operator norm; it bounds the spectral norm from above, which is how
[`upper_bound_L2_opnorm`](@ref) uses it. For a ball matrix
in any arithmetic other than `Float32` or `Float64` the value is that of
[`upper_bound_norm`](@ref)`(A, 2)`, the same quantity.
"""
function upper_bound_frobenius(A::BallMatrix{T}) where {T <: Union{Float32, Float64}}
    s = zero(T)
    @inbounds for x in upper_abs(A)
        s = add_up(s, mul_up(x, x))
    end
    return sqrt_up(s)::T
end
upper_bound_frobenius(A::BallMatrix) = upper_bound_norm(A, 2)

"""
    upper_bound_L2_opnorm(A::BallMatrix; svd = false, definite = false)
    upper_bound_L2_opnorm(A::BallMatrix{BigFloat}; svd = false, float64 = true,
        float64_rtol = 1e-10)

Rigorous upper bound on the spectral norm of every matrix in the ball `A`: the least of the
Collatz bound, the interpolation bound `√(‖·‖₁‖·‖∞)`, the Frobenius bound and, when `svd = true`,
the upper end of the largest singular value enclosed by [`svdbox`](@ref) (an O(n³) factorisation,
see [`svd_bound_L2_opnorm`](@ref)), and when `definite = true` the bound of
[`definiteness_bound_L2_opnorm`](@ref) (Rump 2011, (3.18) and (3.19); O(n³), Float32 and
Float64 only). The first three are computed on [`upper_abs`](@ref)`(A)`.

# BigFloat balls: Rump's bound in Float64

For a `BigFloat` ball, when `float64 = true`, the ball is scaled by the power of two `2^(-s)`
that brings its largest magnitude into `[1/2, 1)`, which is exact in `BigFloat`, and converted
entry by entry to a `Float64` ball containing it (the conversion `convert(Ball{Float64, …},
::Ball)` rounds the radius upward and adds a bound on the rounding of the midpoint). On that ball
[`definiteness_bound_L2_opnorm`](@ref) is computed, the method of (3.18) and (3.19) of Rump
(2011); it bounds every matrix of the converted ball, hence of `A`, and `2^s` times it, formed
exactly in `BigFloat`, is returned when

  - it is finite, and
  - `ρ ≤ float64_rtol · b`, where `b` is that bound and `ρ` an upward-rounded Frobenius norm of
    the radius added by the conversion, `rad(converted) − rad(scaled A)` entrywise with the
    second term rounded downward; `ρ` bounds in the spectral norm what the conversion added
    to the data.

Otherwise the bounds of the first paragraph are computed on `A` in BigFloat, with `svd`. The
scaling keeps entries out of overflow; an entry below the subnormal range after it costs a radius
of `2⁻¹⁰⁷³`, against a largest entry of at least `1/2`.
"""
function upper_bound_L2_opnorm(A::BallMatrix{T}; svd::Bool = false,
        definite::Bool = false) where {T}
    return _upper_bound_L2_opnorm_native(A, svd, definite)
end

function upper_bound_L2_opnorm(A::BallMatrix{BigFloat}; svd::Bool = false,
        float64::Bool = true, float64_rtol::Real = 1e-10)
    isempty(A.c) && return zero(BigFloat)
    if float64
        b = _float64_upper_bound_L2_opnorm(A, float64_rtol)
        b === nothing || return b
    end
    return _upper_bound_L2_opnorm_native(A, svd, false)
end

function _upper_bound_L2_opnorm_native(A::BallMatrix{T}, svd::Bool, definite::Bool) where {T}
    isempty(A.c) && return zero(real(T))
    norm1 = upper_bound_L1_opnorm(A)
    norminf = upper_bound_L_inf_opnorm(A)
    v = min(collatz_upper_bound_L2_opnorm(A), sqrt_up(mul_up(norm1, norminf))::real(T),
        upper_bound_frobenius(A))
    if svd
        s = svd_bound_L2_opnorm(A)
        isfinite(s) && (v = min(v, s))
    end
    if definite
        s = definiteness_bound_L2_opnorm(A)
        isfinite(s) && (v = min(v, s))
    end
    return v::real(T)
end

# Rump's bound in Float64 for a BigFloat ball, described at `upper_bound_L2_opnorm`; `nothing`
# when the bound is not accepted. ldexp of a BigFloat is exact (its exponent range is not reached here).
function _float64_upper_bound_L2_opnorm(A::BallMatrix{BigFloat}, rtol::Real)
    Am, Ar = mid(A), rad(A)
    mx = maximum(upper_abs(A))
    isfinite(mx) || return nothing
    iszero(mx) && return zero(BigFloat)
    s = exponent(mx) + 1                      # mx ∈ [2^(s−1), 2^s)
    CT = eltype(Am) <: Complex ? ComplexF64 : Float64
    m = Matrix{CT}(undef, size(Am))
    r = Matrix{Float64}(undef, size(Am))
    ρ2 = 0.0
    for idx in eachindex(Am)
        c = Am[idx]
        cs = c isa Complex ? complex(ldexp(real(c), -s), ldexp(imag(c), -s)) : ldexp(c, -s)
        rs = ldexp(Ar[idx], -s)
        b = convert(Ball{Float64, CT}, Ball(cs, rs))
        m[idx], r[idx] = mid(b), rad(b)
        added = sub_up(r[idx], Float64(rs, RoundDown))
        ρ2 = add_up(ρ2, mul_up(added, added))
    end
    b64 = definiteness_bound_L2_opnorm(BallMatrix(m, r))
    ρ = sqrt_up(ρ2)
    (isfinite(b64) && isfinite(ρ) && ρ <= mul_down(Float64(rtol, RoundDown), b64)) ||
        return nothing
    return ldexp(BigFloat(b64), s)
end

"""
    definiteness_bound_L2_opnorm(A::BallMatrix; e = 1e-6, attempts = 5, iterations = 100)

A rigorous upper bound of `‖X‖₂` over every matrix `X` of the ball `A`, by the fourth method of
Section 3 of Rump (2011): the norm of the midpoint is bounded through a proof of positive
definiteness, and the norm of the radius is added. `Inf` when no attempt succeeds. Float32 and
Float64 data, real or complex, square or rectangular.

# The method

For the midpoint `M`, an approximation `α̃ ≈ ‖M‖₂` is computed by `iterations` steps of power
iteration on `MᴴM` from `x⁽⁰⁾ = M·(1, …, 1)ᵀ` (for a rectangular `M`, from `Mᴴ M (1, …, 1)ᵀ`),
as the square root of the Rayleigh quotient, and `α := (1 + e)α̃`, rounded upward. Then, by (3.18) and (3.19) of the paper,

    α²I − MᴴM ⪰ 0                         ⇒   ‖M‖₂ ≤ α,
    Mᴴ = M:   αI − M ⪰ 0 and αI + M ⪰ 0   ⇒   ‖M‖₂ ≤ α.

For Hermitian `M`, `αI ∓ M` are formed with the diagonal rounded downward, so that each computed
matrix is `αI ∓ M − D` with `D ≥ 0` diagonal, as in the paper. Otherwise `MᴴM` is enclosed in
ball arithmetic and `α²I − MᴴM` is a ball matrix, replaced by its Hermitian part (which still
contains `α²I − MᴴM`, a Hermitian matrix). Positive definiteness is proved by
[`is_positive_definite`](@ref), Algorithm 1 of Rump (2006), the routine `isspd` that the paper
uses. When the proof fails, `iterations` more steps of power iteration are taken, `e` is
multiplied by ten when they change `α̃` by less than `e α̃`, and the test is repeated, up to
`attempts` times; the paper: "If the initial approximation is too weak and e too small, α has
to be increased and tested again". The approximation is a free choice and does not enter the
proof.

For the ball, `|X − M| ≤ R` entrywise gives `‖X‖₂ ≤ ‖M‖₂ + ‖R‖₂` (2.2) and (3.21) of the paper,
and `‖R‖₂` is bounded by [`collatz_upper_bound_L2_opnorm`](@ref), the bound (3.3) the paper
uses there.

The relative accuracy of the bound is set by `e`, about `10⁻⁶` by default as in the paper, and is
not improved by the factorisation; the cost is the `n³/3` of the Cholesky decomposition for
Hermitian `M` (twice) and the enclosure of `MᴴM` otherwise.

# Reference

S. M. Rump, *Verified bounds for singular values, in particular for the spectral norm of a matrix
and its inverse*, BIT Numer. Math. **51** (2011) 367-384, doi 10.1007/s10543-010-0294-0,
Section 3, (3.18)-(3.21). S. M. Rump, *Verification of positive definiteness*, BIT Numer. Math.
**46** (2006) 433-452, doi 10.1007/s10543-006-0056-1, Algorithm 1.
"""
function definiteness_bound_L2_opnorm(A::BallMatrix{T}; e::Real = 1e-6, attempts::Integer = 5,
        iterations::Integer = 100) where {T <: Union{Float32, Float64}}
    M, R = mid(A), rad(A)
    rR = iszero(R) ? zero(T) : collatz_upper_bound_L2_opnorm(BallMatrix(R))
    isfinite(rR) || return T(Inf)
    iszero(M) && return rR
    m, n = size(M)

    # the approximation α̃: power iteration on MᴴM, the Rayleigh quotient of the iterate
    x = m == n ? M * ones(T, n) : M' * (M * ones(T, n))
    iszero(x) && (x = M' * (M * ones(T, n)))
    iszero(x) && (x = ones(eltype(M), n))
    function power!(x, steps)
        α̃ = zero(T)
        for _ in 1:steps
            x = x / norm(x)
            z = M' * (M * x)
            α̃ = sqrt(max(real(dot(x, z)), zero(T)))
            x = z
        end
        return α̃, x
    end
    α̃, x = power!(x, iterations)

    hermitian = m == n && M == M'
    ee = T(e)
    for _ in 1:attempts
        (isfinite(α̃) && α̃ > 0) || return T(Inf)
        α = mul_up(α̃, add_up(one(T), ee))
        if hermitian
            ok = all(s -> is_positive_definite(BallMatrix(_shifted_hermitian(M, α, s))),
                (-1, 1))
        else
            Mb = BallMatrix(M)
            S = Mb' * Mb
            Sm, Sr = mid(S), rad(S)
            Cm, Cr = -Sm, copy(Sr)
            α2 = Ball(α, zero(T)) * Ball(α, zero(T))
            for i in 1:n
                b = α2 - Ball(Sm[i, i], Sr[i, i])
                Cm[i, i], Cr[i, i] = mid(b), rad(b)
            end
            ok = is_positive_definite(_symmetric_part_ball(BallMatrix(Cm, Cr), conj))
        end
        ok && return add_up(α, rR)
        # the approximation was too weak, or e too small: more iterations, and a larger e
        # when they no longer move α̃
        new, x = power!(x, iterations)
        abs(new - α̃) <= new * ee && (ee *= 10)
        α̃ = max(α̃, new)
    end
    return T(Inf)
end

# αI + sM for Hermitian M and s = ±1: off the diagonal exact, the diagonal rounded downward, so
# that the result is αI + sM − D with D ≥ 0 diagonal (Rump 2011, Section 3)
function _shifted_hermitian(M::AbstractMatrix, α::T, s::Integer) where {T}
    B = s > 0 ? Matrix(M) : -Matrix(M)
    for i in axes(B, 1)
        B[i, i] = add_down(α, real(B[i, i]))
    end
    return B
end

"""
    svd_bound_L2_opnorm(A::BallMatrix{T})

A rigorous upper bound of `‖A‖₂` over the matrices of the ball `A`, the largest singular value
of the enclosure [`rigorous_svd`](@ref) returns, rounded up. `Inf` is returned when that
enclosure does not certify, and [`upper_bound_L2_opnorm`](@ref) then keeps its cheaper bounds.

The cost is the `O(n³)` of the verified factorisation, against `O(k n²)` for
[`collatz_upper_bound_L2_opnorm`](@ref) and `O(n²)` for `√(‖A‖₁‖A‖_∞)`, and it is the
tightest of the three for a general matrix, since the other two bound the spectral norm through
quantities that do not attain it. How much tighter is a property of the matrix and is not
reported here: this docstring carried a table of overestimation percentages, "~0%" for the
singular value bound against "0-500%" for Collatz with figures per matrix type, which nothing in
the package measures; it was removed on 2026-11-08.

# Example
```julia
A = BallMatrix(randn(50, 50))
bound = svd_bound_L2_opnorm(A)  # Tight bound, slower
fast_bound = upper_bound_L2_opnorm(A)  # Looser bound, faster
```

See also: [`upper_bound_L2_opnorm`](@ref), [`collatz_upper_bound_L2_opnorm`](@ref),
[`rigorous_svd`](@ref)
"""
function svd_bound_L2_opnorm(A::BallMatrix{T}; method::Symbol = :auto) where {T}
    _, hi = svd_bounds(A; method)
    return isempty(hi) ? zero(real(T)) : hi[1]
end

"""
    svd_bound_L2_opnorm_inverse(A::BallMatrix)

An upper bound of the spectral norm of `M⁻¹` that holds for every matrix `M` of the ball `A`:
the reciprocal of the lower end of the smallest singular value enclosed by [`svdbox`](@ref),
rounded up. The enclosure covers the singular values of every matrix of the ball, and
`σ_min(M)⁻¹ = ‖M⁻¹‖₂`, so the bound is uniform over the ball; a matrix of the ball being
nonsingular is part of what is proved.

`Inf` is returned when that lower end is not positive, which happens when the ball may contain a
singular matrix and is not a statement that it does. For an empty matrix the value is zero.
"""
function svd_bound_L2_opnorm_inverse(A::BallMatrix{T}) where {T}
    σ = svdbox(A)
    isempty(σ) && return zero(T)
    # the lower end of the smallest singular value, rounded down; no bound when it is not positive
    lo = inf(σ[end])
    lo > 0 || return T(Inf)
    return div_up(one(T), lo)
end

using LinearAlgebra
"""
    svd_bound_L2_resolvent(A::BallMatrix, λ::Ball)

An upper bound of the spectral norm of the resolvent, `‖(M − zI)⁻¹‖₂`, holding for every matrix
`M` of the ball `A` and every `z` of the ball `λ` at once: the ball `A − λI` is formed first, so
that its entries enclose `M − zI` for every such pair, and
[`svd_bound_L2_opnorm_inverse`](@ref) is applied to it.

`Inf` is returned when the enclosure of the smallest singular value of `A − λI` reaches zero,
which is what happens near the spectrum; it does not say that some `M − zI` is singular.
"""
svd_bound_L2_resolvent(A::BallMatrix, λ::Ball) = svd_bound_L2_opnorm_inverse(A - λ * I)
