# Upper bounds for the norm of the inverse of an upper triangular matrix, without forming the
# inverse, and the norm of the unit block triangular similarity S(X) = [I X; 0 I].
#
# Every operation is rounded outward with the emulated directed operations; no rounding mode is
# changed.

# |x| is exact for a real float; for a complex one it is rounded in the direction asked
_abs_lo(x::Real) = abs(x)
_abs_lo(x::Complex) = abs_down(x)
_abs_hi(x::Real) = abs(x)
_abs_hi(x::Complex) = abs_up(x)

# The two recursions behind the bounds below. `dlo[i]` is a lower bound of |u_ii| and `absU[i, j]`,
# j > i, an upper bound of |u_ij|; the entries of `absU` on and below the diagonal are not read.
# Returns upper bounds of (‖U⁻¹‖_∞, ‖U⁻¹‖₁), or (Inf, Inf) when some `dlo[i]` is not positive.
#
# Proof. Let M be the matrix with m_ii = dlo[i], m_ij = −absU[i, j] for j > i, and zero below the
# diagonal. Back substitution gives, by induction on the columns from the diagonal outward,
# |U⁻¹| ≤ M⁻¹ entrywise, and M⁻¹ ≥ 0. Hence ‖U⁻¹‖_∞ ≤ ‖M⁻¹e‖_∞ with e the vector of ones, and
# y = M⁻¹e is the solution of dlo[i]·y_i = 1 + Σ_{j>i} absU[i, j]·y_j, computed from the last row
# upward. Each y_i is rounded up, which keeps it above the exact solution because the recursion is
# increasing in the y_j already computed. The 1-norm is the ∞-norm of the transpose, a lower
# triangular matrix, and the same argument runs from the first row downward.
function _triangular_inverse_bounds(dlo::AbstractVector{T}, absU::AbstractMatrix{T}) where {T}
    m = length(dlo)
    all(d -> isfinite(d) && d > 0, dlo) || return T(Inf), T(Inf)
    y = zeros(T, m)
    for i in m:-1:1
        s = one(T)
        for j in (i + 1):m
            s = add_up(s, mul_up(absU[i, j], y[j]))
        end
        y[i] = div_up(s, dlo[i])
    end
    w = zeros(T, m)
    for j in 1:m
        s = one(T)
        for i in 1:(j - 1)
            s = add_up(s, mul_up(absU[i, j], w[i]))
        end
        w[j] = div_up(s, dlo[j])
    end
    return maximum(y; init = zero(T)), maximum(w; init = zero(T))
end

# the data of the recursion for a matrix whose entries are exact
function _triangular_data(U::AbstractMatrix)
    size(U, 1) == size(U, 2) || throw(DimensionMismatch("U must be square"))
    istriu(U) || throw(ArgumentError("U must be upper triangular"))
    return [_abs_lo(float(U[i, i])) for i in axes(U, 1)], _abs_hi.(float.(U))
end

# the same data for a ball matrix: a lower bound of |u_ii| and an upper bound of |u_ij| over the
# balls. The balls below the diagonal must be the point zero, so that every matrix of the ball
# is upper triangular.
function _triangular_data(U::BallMatrix{T}) where {T}
    size(U, 1) == size(U, 2) || throw(DimensionMismatch("U must be square"))
    Uc, Ur = mid(U), rad(U)
    all(iszero(Uc[i, j]) && iszero(Ur[i, j]) for j in axes(U, 2) for i in (j + 1):size(U, 1)) ||
        throw(ArgumentError("U must be upper triangular: a ball below the diagonal is not the " *
                            "point zero"))
    dlo = [max(zero(T), sub_down(_abs_lo(Uc[i, i]), Ur[i, i])) for i in axes(U, 1)]
    return dlo, add_up.(_abs_hi.(Uc), Ur)
end

"""
    triangular_inverse_inf_norm_bound(U)

An upper bound of `‖U⁻¹‖_∞`, the largest row sum of the moduli of the entries of the inverse, for
an upper triangular matrix `U` with exact entries, `Inf` when a
diagonal entry is zero. For a ball matrix `U`, upper triangular with the balls below the diagonal
equal to the point zero, the bound holds for every matrix of the ball, and it is `Inf` when a
ball on the diagonal contains zero: the recursion below is then run with a lower bound of
`|u_ii|` and upper bounds of `|u_ij|` over the balls. With `y` the solution of

    |u_ii| y_i = 1 + Σ_{j>i} |u_ij| y_j,    i = m, m−1, …, 1,

the bound is `max_i y_i`: `y = M⁻¹e` for the matrix `M` with diagonal `|u_ii|` and off-diagonal
entries `−|u_ij|`, and `|U⁻¹| ≤ M⁻¹` entrywise. The recursion is evaluated with every operation
rounded up and the moduli on the diagonal rounded down.
"""
triangular_inverse_inf_norm_bound(U::AbstractMatrix) =
    _triangular_inverse_bounds(_triangular_data(U)...)[1]

"""
    triangular_inverse_one_norm_bound(U)

An upper bound of `‖U⁻¹‖₁`, the largest column sum of the moduli of the entries of the inverse:
the bound of [`triangular_inverse_inf_norm_bound`](@ref) for the transpose, and `Inf` under the
same conditions. `U` may be a matrix with exact entries or an upper triangular `BallMatrix` whose
balls below the diagonal are the point zero, and in the second case the bound holds for every
matrix of the ball.
"""
triangular_inverse_one_norm_bound(U::AbstractMatrix) =
    _triangular_inverse_bounds(_triangular_data(U)...)[2]

"""
    triangular_inverse_two_norm_bound(U)

An upper bound of the spectral norm `‖U⁻¹‖₂`, by `‖M‖₂ ≤ √(‖M‖₁‖M‖_∞)` applied to the two bounds
above, and `Inf` when either of them is. `U` may be a matrix with exact entries or an upper
triangular `BallMatrix` whose balls below the diagonal are the point zero, and in the second case
the bound holds for every matrix of the ball.
"""
triangular_inverse_two_norm_bound(U::AbstractMatrix) =
    _two_norm_from_one_inf(_triangular_inverse_bounds(_triangular_data(U)...)...)

function _two_norm_from_one_inf(a::T, b::T) where {T}
    (isfinite(a) && isfinite(b)) || return T(Inf)
    return sqrt_up(mul_up(a, b))
end

"""
    henrici_inverse_two_norm_bound(U)

An upper bound of the spectral norm `‖U⁻¹‖₂` for an upper triangular matrix `U`, from its
diagonal and the norm of its strictly upper triangular part only, and `Inf` when a diagonal entry
may vanish. `U` may be a matrix with exact entries or an upper triangular `BallMatrix` whose balls
below the diagonal are the point zero, and in the second case the bound holds for every matrix of
the ball.

Write `U = D + N` with `D` diagonal and `N` strictly upper triangular, and let
`δ ≤ min_i |u_ii|`, `ν ≥ ‖N‖₂` and `x = ν/δ`. Then `U = D(I + D⁻¹N)`, the matrix `D⁻¹N` is strictly
upper triangular, hence `(D⁻¹N)^m = 0` for `U` of order `m`, so
`U⁻¹ = Σ_{j=0}^{m−1} (−D⁻¹N)^j D⁻¹` and

    ‖U⁻¹‖₂ ≤ (1 + x + ⋯ + x^{m−1}) / δ.

This is Theorem 3 of Henrici (1962), whose proof is this series, for the Schur form `U` of itself:
the theorem is stated with the departure from normality `Δ_σ(U)`, the least `‖N‖₂` over the Schur
forms of `U`, and `Δ_σ(U) ≤ ‖N‖₂` for the strictly upper triangular part of `U` itself. For `U`
in a Schur form `A = QUQ*` the bound is one of `‖A⁻¹‖₂` when `Q` is unitary; with `U = T − zI` it
bounds the resolvent of `A` at `z`. `δ` is the least of the lower bounds of `|u_ii|` used by
[`triangular_inverse_inf_norm_bound`](@ref), `ν` is [`upper_bound_L2_opnorm`](@ref) of the
strictly upper triangular part, and the sum is evaluated by Horner's rule with every operation
rounded up.

# Reference
P. Henrici, *Bounds for iterates, inverses, spectral variation and fields of values of non-normal
matrices*, Numer. Math. **4** (1962), 24-40, doi 10.1007/BF01386294 ([Henrici1962](@cite)),
Theorem 3 (p. 30).
"""
function henrici_inverse_two_norm_bound(U::AbstractMatrix)
    dlo, _ = _triangular_data(U)
    T = eltype(dlo)
    m = length(dlo)
    δ = minimum(dlo)
    (isfinite(δ) && δ > 0) || return T(Inf)
    m == 1 && return div_up(one(T), δ)
    N = U isa BallMatrix ? BallMatrix(triu(mid(U), 1), triu(rad(U), 1)) :
        BallMatrix(triu(float.(U), 1))
    x = div_up(T(upper_bound_L2_opnorm(N)), δ)
    s = one(T)
    for _ in 2:m
        s = add_up(one(T), mul_up(x, s))
    end
    bound = div_up(s, δ)
    return isfinite(bound) ? bound : T(Inf)
end

"""
    psi_squared(μ)

An upper bound of `ψ(μ)² = 1 + μ²/2 + (μ/2)√(μ² + 4)`, rounded up.

For `S(X) = [I X; 0 I]` and `μ = ‖X‖₂`, `‖S(X)‖₂ = ‖S(X)⁻¹‖₂ = ψ(μ)`, so `ψ(μ)²` is the condition
number of `S(X)` in the spectral norm: with the singular value decomposition of `X` the matrix
`S(X)*S(X)` splits into blocks `[1 σ; σ 1 + σ²]`, whose largest eigenvalue is
`1 + σ²/2 + (σ/2)√(σ² + 4)`, increasing in `σ`; and `S(X)⁻¹ = S(−X)`. Being increasing, the
function may be evaluated at an upper bound of `‖X‖₂`.
"""
function psi_squared(μ::T) where {T <: AbstractFloat}
    μ ≤ zero(T) && return one(T)
    μ2 = mul_up(μ, μ)
    return add_up(add_up(one(T), div_up(μ2, T(2))),
        mul_up(div_up(μ, T(2)), sqrt_up(add_up(μ2, T(4)))::T))
end

"""
    similarity_condition_number(X)

An upper bound of `κ₂(S(X)) = ‖S(X)‖₂‖S(X)⁻¹‖₂` for the unit block triangular matrix
`S(X) = [I X; 0 I]`: [`psi_squared`](@ref) evaluated at [`upper_bound_L2_opnorm`](@ref) of `X`,
which is legitimate because `ψ` is increasing. `X` may be a matrix with exact entries or a
`BallMatrix`, and in the second case the bound holds for every `X` of the ball.
"""
similarity_condition_number(X::AbstractMatrix) = similarity_condition_number(BallMatrix(float.(X)))
similarity_condition_number(X::BallMatrix) = psi_squared(upper_bound_L2_opnorm(X))
