export is_positive_definite

"""
    is_positive_definite(A::BallMatrix) -> Bool

`true` when every Hermitian matrix `X̃` with `|X̃ − mid(A)| ≤ rad(A)` entrywise is proved
positive definite; `false` when this could not be proved, which says nothing about `A`. The
midpoint must be Hermitian and the radii symmetric. Float32 and Float64 data, real or complex.

This is Algorithm 1 (`isspd`) of Rump (2006), with the radius treated by Corollary 2.7: one
floating-point Cholesky decomposition of a shifted midpoint, whose completion proves the
statement. The cost is that of the Cholesky decomposition, `n³/3` flops for real data.

# The method

Theorem 2.3 of the paper: for Hermitian `A` whose floating-point Cholesky decomposition runs to
completion, `λ_min(A) > −‖Δ(A)‖₂`, where `Δ(A)ᵢⱼ = αᵢⱼ dᵢ dⱼ + M η` depends only on the
diagonal and the nonzero pattern of `A`, `M = 3(2n + max aᵥᵥ)` and `η` is the smallest positive
subnormal. Bound II of Section 3 is used for `‖Δ(A)‖₂`:

    ‖Δ(A)‖₂ ≤ δᵀδ + nMη,     δᵢ² = βᵢ (1 − βᵢ)⁻¹ aᵢᵢ,     βᵢ = γ_{tᵢ+2},

with `tⱼ = j − min{i : aᵢⱼ ≠ 0}` (3.2), the number of entries above the diagonal in the
envelope of column `j`, and `γₖ = k u/(1 − k u)`, `u` the unit roundoff. With `c` that bound and
`r ≥ ‖rad(A)‖₂`, Corollary 2.7: if the floating-point Cholesky decomposition of `Ã`, equal to
`mid(A)` off the diagonal and with `ãᵢᵢ ≤ aᵢᵢ − c − r`, runs to completion, then every `X̃` of
the ball is positive definite.

The steps of Algorithm 1, in order:

1. a diagonal entry of the midpoint that is not positive returns `false`;
2. van der Sluis scaling `A → DAD` by powers of two `Dᵢᵢ = 2^(−⌈log₂(aᵢᵢ)/2⌉)`, applied, as in
   the paper, when the largest and smallest `Dᵢᵢ` differ by more than a factor `√n` and none is
   extreme (here: outside `[floatmin^(1/3), floatmax^(1/3)]`, which is the paper's `1e±100` for
   Float64). `DAD` and `A` have the same inertia. The products are exact except where a
   component lands below the normal range, and there the radius is increased by `η`;
3. the minimum degree reordering `symamd` of the paper is not performed. A permutation is a free
   choice that does not enter the proof, and for a dense matrix every ordering has the same
   envelope, `tⱼ = j − 1`;
4. `tⱼ` from the pattern of the matrix factorised, and `αⱼ ≥ βⱼ/(1 − βⱼ)` with upward rounding;
5. `c ≥ δᵀδ + nMη`, with `M` formed from the largest diagonal entry of the matrix factorised
   before the shift, as in Theorem 2.3; the paper's listing passes `max(d)` there when it does
   not scale, `d` being its vector of scaling factors, which is not the quantity in the theorem;
6. `r` an upper bound of `‖rad(DAD)‖₂` by [`upper_bound_L2_opnorm`](@ref), which includes the
   bound of Lemma 2.6 of the paper, and the diagonal `aᵢᵢ − c − r` rounded downward: the
   paper's Algorithm 1 runs in rounding to nearest with the correction (2.11), and notes that
   INTLAB uses directed rounding, which is the form of Corollaries 2.4 and 2.7 used here;
7. LAPACK's Cholesky decomposition (`potrf`); completion with a finite factor returns `true`.

Theorem 2.3 holds whatever the order of evaluation inside the decomposition (Section 2 of the
paper), so the blocked LAPACK variant is covered; it assumes every operation is rounded once to
the working precision, as IEEE 754 binary32 and binary64 arithmetic does.

# Reference

S. M. Rump, *Verification of positive definiteness*, BIT Numer. Math. **46** (2006) 433-452,
doi 10.1007/s10543-006-0056-1: Theorem 2.3, Corollaries 2.4 and 2.7, bound II of Section 3,
Algorithm 1.
"""
function is_positive_definite(A::BallMatrix{T}) where {T <: Union{Float32, Float64}}
    n = size(A, 1)
    n == size(A, 2) || throw(DimensionMismatch("is_positive_definite: A must be square"))
    Am, Ar = mid(A), rad(A)
    (Am == Am' && Ar == transpose(Ar)) || throw(ArgumentError(
        "is_positive_definite: the midpoint must be Hermitian and the radii symmetric"))
    n == 0 && return true
    u = eps(T) / 2
    η = nextfloat(zero(T))

    # 1. diagonal check
    dA = T[real(Am[i, i]) for i in 1:n]
    all(>(0), dA) || return false

    # 2. van der Sluis scaling by powers of two
    S, R = Matrix(Am), Matrix(Ar)
    s = T[ldexp(one(T), -ceil(Int, log2(a) / 2)) for a in dA]
    smax, smin = maximum(s), minimum(s)
    if smax > smin * sqrt(T(n)) &&
       floatmin(T)^(one(T) / 3) <= smin && smax <= floatmax(T)^(one(T) / 3)
        @inbounds for j in 1:n, i in 1:n
            f = s[i] * s[j]                         # exact: a power of two in the normal range
            x = Am[i, j] * f
            r = mul_up(Ar[i, j], f)
            _scaling_inexact(Am[i, j], x) && (r = add_up(r, η))
            S[i, j], R[i, j] = x, r
        end
    end
    for i in 1:n
        S[i, i] = real(S[i, i])
    end

    # 4. envelope, and α_j ≥ γ_{t_j+2} / (1 − γ_{t_j+2})
    # 5. c ≥ δᵀδ + nMη, bound II of Section 3
    δδ = zero(T)
    maxdiag = zero(T)
    for j in 1:n
        first = j
        for i in 1:(j - 1)
            if S[i, j] != 0
                first = i
                break
            end
        end
        c1 = mul_up(T(j - first + 2), u)
        den1 = sub_down(one(T), c1)
        den1 > 0 || return false
        γ = div_up(c1, den1)
        den2 = sub_down(one(T), γ)
        den2 > 0 || return false
        α = div_up(γ, den2)
        a = real(S[j, j])
        a > 0 || return false
        δδ = add_up(δδ, mul_up(α, a))
        maxdiag = max(maxdiag, a)
    end
    M = mul_up(T(3), add_up(mul_up(T(2), T(n)), maxdiag))
    c = add_up(δδ, mul_up(mul_up(T(n), M), η))
    isfinite(c) || return false

    # 6. r ≥ ‖rad‖₂, and the shifted diagonal rounded downward
    r = iszero(R) ? zero(T) : upper_bound_L2_opnorm(BallMatrix(R))
    isfinite(r) || return false
    for i in 1:n
        S[i, i] = sub_down(sub_down(real(S[i, i]), c), r)
    end

    # 7. floating-point Cholesky decomposition
    F = cholesky!(Hermitian(S, :U), NoPivot(); check = false)
    return issuccess(F) && all(isfinite, F.factors)
end

# whether x = fl(a·f), f a power of two, may differ from a·f: only when a nonzero component of
# the product lands below the normal range, where the error is at most η/2 per component
function _scaling_inexact(a, x)
    T = typeof(real(x))
    return (real(a) != 0 && abs(real(x)) < floatmin(T)) ||
           (imag(a) != 0 && abs(imag(x)) < floatmin(T))
end
