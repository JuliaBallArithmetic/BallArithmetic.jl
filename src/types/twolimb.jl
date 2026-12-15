# Two-limb ball matrices: the centre is the unevaluated sum hi + lo of two matrices, the radius
# one matrix. The product is the two-limb GEMM kernel `twolimb_gemm` of ExpansionBalls.jl, called
# through the package extension ext/ExpansionBallsExt.jl: GEMM kernels live outside BallArithmetic
# (Isaia, 2026-12-15). See docs/src/twolimb.md.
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

"""
    twolimb_mul(A::TwoLimbBallMatrix, B::TwoLimbBallMatrix; k = nothing) -> TwoLimbBallMatrix
    A * B

The product: for every `X` in `A` and `Y` in `B`, `XY` lies in the result. It is computed by
`twolimb_gemm` of ExpansionBalls.jl (Algorithm 7 of [LangeRump2026](@cite) for the centres, in
rounding to nearest only; the statements are on its documentation page "Two-limb GEMM kernel"),
through the package extension `ExpansionBallsExt`, so it needs `using ExpansionBalls`. `k` is
the number of splitting points of each factor, `nothing` for the kernel's default.
"""
twolimb_mul(A::TwoLimbBallMatrix, B::TwoLimbBallMatrix; k::Union{Nothing, Integer} = nothing) =
    _twolimb_mul(A, B, k)
Base.:*(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T}) where {T <: Union{Float32, Float64}} =
    twolimb_mul(A, B)

# the method for TwoLimbBallMatrix{Float32 or Float64} is in ext/ExpansionBallsExt.jl
_twolimb_mul(A, B, k) = throw(ArgumentError(
    "the product of TwoLimbBallMatrix needs the GEMM kernel of ExpansionBalls.jl: `using ExpansionBalls`"))
