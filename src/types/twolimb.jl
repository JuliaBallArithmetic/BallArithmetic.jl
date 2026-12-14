# Two-limb ball matrices: the centre is the unevaluated sum hi + lo of two matrices, the radius
# one matrix. The product is stated in docs/src/twolimb.md; the routines it uses are
# `_lange_rump_two_limb` and `_lange_rump_two_terms` in MMul/lange_rump.jl and
# `_product_up_nearest` in MMul/MMul4.jl.
#
# checked: mmul -- MMul3, MMul4, MMul5, mmul_ogita_rump_oishi_2005 and oishi_MMul multiply one-limb BallMatrix{T, T}; none takes a centre given as a sum of two matrices, and MMul4's _product_up changes the rounding mode, which this type does not do.
#
# The methods of Base functions below extend them to the new type; each forwards to a _twolimb_
# function that holds the code.

"""
    TwoLimbBallMatrix(hi, lo, r)
    TwoLimbBallMatrix(hi, lo)
    TwoLimbBallMatrix(A::BallMatrix)
    TwoLimbBallMatrix(A::AbstractMatrix{BigFloat}, T = Float64)

A matrix of balls whose centres carry two limbs: the set of real matrices `X` with
`|X − (hi + lo)| ≤ r` entrywise, `hi + lo` the exact sum (the limbs need not be normalised).
`hi`, `lo` and `r` are real `Float32` or `Float64` matrices of one size, `r ≥ 0`. From a
`BigFloat` matrix the limbs are its two leading floating-point parts and `r` bounds the rest.
A non-finite limb or radius stands for the whole line at that entry, and the operations give
radius `Inf` wherever it reaches.

Operations: `+`, `-`, multiplication by a floating-point number, and the product `A * B`
([`twolimb_mul`](@ref)). `convert(BallMatrix, A)` encloses `A` in a one-limb `BallMatrix`:
centre `fl(hi + lo)`, radius `r` plus the exact error of that sum (`two_sum`), added upward.
See the page "Two-Limb Ball Matrices" of the documentation for the statements.
"""
struct TwoLimbBallMatrix{T <: AbstractFloat}
    hi::Matrix{T}
    lo::Matrix{T}
    r::Matrix{T}
    function TwoLimbBallMatrix(hi::Matrix{T}, lo::Matrix{T}, r::Matrix{T}) where {T <: AbstractFloat}
        size(hi) == size(lo) == size(r) ||
            throw(DimensionMismatch("TwoLimbBallMatrix: hi, lo and r have sizes $(size(hi)), $(size(lo)), $(size(r))"))
        all(x -> !(x < 0), r) || throw(ArgumentError("TwoLimbBallMatrix: a radius is negative"))
        return new{T}(hi, lo, r)
    end
end
TwoLimbBallMatrix(hi::AbstractMatrix{T}, lo::AbstractMatrix{T}) where {T <: AbstractFloat} =
    TwoLimbBallMatrix(Matrix(hi), Matrix(lo), zeros(T, size(hi)))
TwoLimbBallMatrix(A::BallMatrix{T, T}) where {T <: AbstractFloat} =
    TwoLimbBallMatrix(Matrix(mid(A)), zeros(T, size(A)), Matrix(rad(A)))
TwoLimbBallMatrix(A::AbstractMatrix{BigFloat}, ::Type{T} = Float64) where {T <: AbstractFloat} =
    _twolimb_from_bigfloat(A, T)

function _twolimb_from_bigfloat(A::AbstractMatrix{BigFloat}, ::Type{T}) where {T}
    hi = T.(A)
    lo = T.(A .- hi)
    r = map(A, hi, lo) do a, h, l
        isfinite(a) || return T(Inf)
        d = abs(Rational{BigInt}(a) - Rational{BigInt}(h) - Rational{BigInt}(l))
        T(BigFloat(d, RoundUp; precision = 256), RoundUp)
    end
    return TwoLimbBallMatrix(Matrix(hi), Matrix(lo), Matrix(r))
end

Base.size(A::TwoLimbBallMatrix) = size(A.hi)
Base.size(A::TwoLimbBallMatrix, d) = size(A.hi, d)
Base.convert(::Type{BallMatrix}, A::TwoLimbBallMatrix) = _twolimb_to_ballmatrix(A)

function _twolimb_to_ballmatrix(A::TwoLimbBallMatrix{T}) where {T}
    c = similar(A.hi)
    r = similar(A.r)
    @inbounds for i in eachindex(c)
        c[i], e = two_sum(A.hi[i], A.lo[i])
        r[i] = _twolimb_radius(add_up(A.r[i], abs(e)), (A.hi[i], A.lo[i]))
    end
    return BallMatrix(c, r)
end

# Inf where an input is not finite or the computed radius is NaN
@inline _twolimb_radius(r, xs) = (all(isfinite, xs) && !isnan(r)) ? r : oftype(r, Inf)

# The exact sum of four numbers as two limbs and a bound on what is not kept:
# x1 + y1 = s + e, x2 + y2 = t + f1, e + t = v + f2, s + v = h + l (each a two_sum), so
# x1 + x2 + y1 + y2 = h + l + f1 + f2; returns (h, l, |f1| + |f2| rounded upward).
@inline function _twolimb_add4(x1, x2, y1, y2)
    s, e = two_sum(x1, y1)
    t, f1 = two_sum(x2, y2)
    v, f2 = two_sum(e, t)
    h, l = two_sum(s, v)
    return h, l, add_up(abs(f1), abs(f2))
end

"""
    A + B, A - B

Entrywise: the four limbs are added by `two_sum`s into two limbs, and the radius is `rA + rB`
plus the two `two_sum` errors that are not kept, added upward.
"""
Base.:+(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T} = _twolimb_add(A, B)
Base.:-(B::TwoLimbBallMatrix) = TwoLimbBallMatrix(-B.hi, -B.lo, copy(B.r))
Base.:-(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T} = _twolimb_add(A, -B)

function _twolimb_add(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T}
    size(A) == size(B) || throw(DimensionMismatch("TwoLimbBallMatrix +: sizes $(size(A)) and $(size(B))"))
    hi, lo, r = similar(A.hi), similar(A.hi), similar(A.hi)
    @inbounds for i in eachindex(hi)
        h, l, f = _twolimb_add4(A.hi[i], A.lo[i], B.hi[i], B.lo[i])
        hi[i], lo[i] = h, l
        r[i] = _twolimb_radius(add_up(add_up(A.r[i], B.r[i]), f),
            (A.hi[i], A.lo[i], B.hi[i], B.lo[i], A.r[i], B.r[i]))
    end
    return TwoLimbBallMatrix(hi, lo, r)
end

"""
    x * A, A * x

Multiplication by a floating-point number `x`: `x hi` and `x lo` by `two_product`, the four
results added into two limbs as in `+`, and the radius `|x| r` plus the `two_sum` errors not
kept plus `2η` for each `two_product`, added upward (η the smallest positive subnormal).
`two_product(a, b)` (one FMA) is exact unless `ab` is in the underflow range, where its error is
at most `2η`: with `p = fl(ab)`, `|ab − p| ≤ u|p| + η/2`, the FMA rounds `ab − p` once more to
`e`, `|ab − p − e| ≤ u|e| + η/2`, and there `|e| ≤ 2^(emin+1)`, so `u|e| ≤ η`.
"""
Base.:*(x::T, A::TwoLimbBallMatrix{T}) where {T <: AbstractFloat} = _twolimb_scale(x, A)
Base.:*(A::TwoLimbBallMatrix{T}, x::T) where {T <: AbstractFloat} = _twolimb_scale(x, A)

function _twolimb_scale(x::T, A::TwoLimbBallMatrix{T}) where {T}
    η = subnormal_min(T)
    hi, lo, r = similar(A.hi), similar(A.hi), similar(A.hi)
    ax = abs(x)
    @inbounds for i in eachindex(hi)
        p1, e1 = two_product(x, A.hi[i])
        p2, e2 = two_product(x, A.lo[i])
        h, l, f = _twolimb_add4(p1, p2, e1, e2)
        hi[i], lo[i] = h, l
        r[i] = _twolimb_radius(add_up(add_up(mul_up(ax, A.r[i]), f), 4η), (x, A.hi[i], A.lo[i], A.r[i]))
    end
    return TwoLimbBallMatrix(hi, lo, r)
end

# The smallest k with the error estimate of [LangeRump2026] in the display after their line 497,
# n u (√n/(2q))^k with q = √(2^p) (balanced splitting), at most `target`.
function _twolimb_default_k(n::Integer, ::Type{T}, target) where {T}
    p = precision(T)
    ratio = sqrt(big(n)) / (2 * sqrt(big(2.0)^p))
    for k in 1:64
        n * big(2.0)^(-p) * ratio^k <= target && return k
    end
    return 64
end

# The target for the default k: 2^(2−2p), or a quarter of a rank-one estimate of the smallest
# relative input radius (max over a row of rA by max over that row of |cA|, plus the same for the
# columns of B) if that is larger. It only chooses k.
function _twolimb_target(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T}
    rel(r, c, dims) = vec(maximum(r; dims)) ./ max.(vec(maximum(abs, c; dims)), floatmin(T))
    ra = filter(isfinite, rel(A.r, A.hi, 2))
    rb = filter(isfinite, rel(B.r, B.hi, 1))
    ρ = Float64(minimum(ra; init = T(Inf))) + Float64(minimum(rb; init = T(Inf)))
    return max(ldexp(1.0, 2 - 2 * precision(T)), isfinite(ρ) ? ρ / 4 : 0.0)
end

"""
    twolimb_mul(A::TwoLimbBallMatrix, B::TwoLimbBallMatrix; k = nothing) -> TwoLimbBallMatrix
    A * B

The product, as stated on the documentation page "Two-Limb Ball Matrices": the centre product
`(A.hi + A.lo)(B.hi + B.lo)` and its error by Algorithm 7 of [LangeRump2026](@cite)
(`_lange_rump_two_limb`), plus `rA(|cB| + rB) + |cA| rB` bounded by one product of non-negative
matrices of inner size `2n` (`_product_up_nearest`), all added upward, in rounding to nearest
throughout.

Where a hypothesis of Algorithm 7 fails, the centre product is formed as the four point
products `A.hi B.hi + A.hi B.lo + A.lo B.hi + A.lo B.lo` by `_lange_rump_two_terms` (the paper's
Section 8.2); where that declines as well, the centre is `fl(A.hi B.hi)` with radius `Inf`. An
entry whose row of `A` or column of `B` holds a non-finite value has radius `Inf`.

`k` is the number of splitting points of each factor; by default the smallest `k` whose error
estimate `n u (√n/(2q))^k` (the paper's display after line 497) is below `max(2^(2−2p), ρ/4)`, `ρ`
a rank-one estimate of the smallest relative input radius. Any `k` gives an enclosure; `k` only
decides how tight it is.
"""
function twolimb_mul(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T};
        k::Union{Nothing, Integer} = nothing) where {T <: Union{Float32, Float64}}
    m, n = size(A)
    n2, p = size(B)
    n == n2 || throw(DimensionMismatch("twolimb_mul: A is $m × $n and B is $n2 × $p"))
    badA = falses(m)
    badB = falses(p)
    A1, A2, rA = (_twolimb_sanitise(M, badA, true) for M in (A.hi, A.lo, A.r))
    B1, B2, rB = (_twolimb_sanitise(M, badB, false) for M in (B.hi, B.lo, B.r))
    kk = k === nothing ? _twolimb_default_k(n, T, _twolimb_target(A, B)) : k

    res = _lange_rump_two_limb(A1, A2, B1, B2; k = kk)
    res === nothing &&
        (res = _lange_rump_two_terms(((A1, B1, 1), (A1, B2, 1), (A2, B1, 1), (A2, B2, 1)); k = kk))
    C1, C2, R = res === nothing ? (A1 * B1, zeros(T, m, p), fill(T(Inf), m, p)) : res

    if any(!iszero, rA) || any(!iszero, rB)
        Ahat = add_up.(abs.(A1), abs.(A2))
        Bhat = add_up.(abs.(B1), abs.(B2))
        R = add_up.(R, _product_up_nearest(hcat(rA, Ahat), vcat(add_up.(Bhat, rB), rB)))
    end
    R = map(x -> isnan(x) ? T(Inf) : x, R)
    R[badA, :] .= T(Inf)
    R[:, badB] .= T(Inf)
    return TwoLimbBallMatrix(C1, C2, R)
end
Base.:*(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T <: Union{Float32, Float64}} =
    twolimb_mul(A, B)

# a copy of M with the non-finite entries set to zero, their rows (`byrow`) or columns marked in `bad`
function _twolimb_sanitise(M::Matrix{T}, bad::BitVector, byrow::Bool) where {T}
    out = copy(M)
    @inbounds for j in axes(M, 2), i in axes(M, 1)
        if !isfinite(M[i, j])
            bad[byrow ? i : j] = true
            out[i, j] = zero(T)
        end
    end
    return out
end
