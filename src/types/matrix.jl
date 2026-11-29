# struct BallMatrix{T <: AbstractFloat, NT <: Union{T, Complex{T}}, BT <: Ball{T, NT},
#     CM <: AbstractMatrix{NT}, RM <: AbstractMatrix{T}} <: AbstractMatrix{BT}
#     c::CM
#     r::RM
#     function BallMatrix(c::AbstractMatrix{T},
#             r::AbstractMatrix{T}) where {T <: AbstractFloat}
#         new{T, T, Ball{T, T}, typeof(c), typeof(r)}(c, r)
#     end
#     function BallMatrix(c::AbstractMatrix{Complex{T}},
#             r::AbstractMatrix{T}) where {T <: AbstractFloat}
#         new{T, Complex{T}, Ball{T, Complex{T}}, typeof(c), typeof(r)}(c, r)
#     end
# end

"""
    BallMatrix{T, NT, BT, CM, RM}

Alias for the two-dimensional [`BallArray`](@ref) used to represent
matrices with rigorous error control. The type parameters mirror those of
`BallArray` and describe the base floating-point type `T`, the element
type `NT`, the [`Ball`](@ref) container `BT`, and the concrete matrix
types used for the midpoints (`CM`) and radii (`RM`).

Users typically construct instances through the `BallMatrix`
constructors below rather than specifying these parameters explicitly.

# What set of matrices a ball matrix is

A ball matrix is the set of the matrices whose stored entries lie in the stored balls: an entry
with midpoint `m` and radius `r` ranges over `|x − m| ≤ r`, and an entry that is not stored has
no tolerance of its own. The storage types `CM` and `RM` therefore say what the set is, and the
routines dispatch on them.

- Midpoint and radius stored as plain matrices: every entry is stored, and the set is the
  matrices `X` with `|X − M| ≤ R` entrywise. With positive radii it is an open set of matrices,
  whatever `M` is: it contains matrices that are not Hermitian, not symmetric, not triangular.
  Enclosures of its eigenvalues are discs of the complex plane.
- Midpoint and radius stored as `Diagonal`, or as triangular: the entries outside the structure
  are zero and are not stored, so every matrix of the set is diagonal, or triangular.
- Midpoint stored as `Hermitian` (or real `Symmetric`) and radius stored as `Symmetric`: one
  triangle is stored, with one tolerance for each pair `{i, j}`, and the other triangle is
  determined by it. Every matrix of the set is Hermitian: it is the Hermitian matrices `X` with
  `|X − M| ≤ R`, a [`HermitianBallMatrix`](@ref). Enclosures of its eigenvalues are real
  intervals, and the statements of the routines are for these Hermitian matrices.
- Midpoint stored as `Hermitian` and radius stored as a plain matrix: every entry has its own
  tolerance, so the perturbation has no structure and the set is the full entrywise ball around a
  Hermitian midpoint. The enclosures are discs; what the storage of the midpoint changes is the
  approximation that is certified, which is that of a Hermitian matrix.

A routine that writes a structured ball matrix out as a dense one computes on a larger set for the
Hermitian kind (the two triangles then vary independently) and on the same set for the diagonal
and triangular kinds; the statement it returns is the one of the kind it was given.

Sums, differences and real multiples of Hermitian ball matrices are Hermitian ball matrices;
products are not, and are returned with plain storage.
"""
const BallMatrix{T, NT, BT, CM, RM} = BallArray{T, 2, NT, BT, CM, RM}

# A midpoint stored as Hermitian, or as real Symmetric; a radius stored as Symmetric (a real
# Hermitian matrix is the same thing).
const _HermitianCentre{T} = Union{Hermitian{T, <:AbstractMatrix{T}},
    Hermitian{Complex{T}, <:AbstractMatrix{Complex{T}}}, Symmetric{T, <:AbstractMatrix{T}}}
const _SymmetricRadius{T} = Union{Symmetric{T, <:AbstractMatrix{T}},
    Hermitian{T, <:AbstractMatrix{T}}}

# A point matrix that is Hermitian by its type, or real symmetric.
const _HermitianPointMatrix{T <: AbstractFloat} = _HermitianCentre{T}

"""
    HermitianBallMatrix{T}

The [`BallMatrix`](@ref) whose midpoint is stored as `Hermitian` (or real `Symmetric`) and whose
radius is stored as `Symmetric`: the set of the Hermitian matrices `X` with `|X − M| ≤ R`
entrywise. Building one states the hypothesis that the matrix is Hermitian; the routines that
receive it return real intervals for its eigenvalues, and their statements are for the Hermitian
matrices within the tolerances. See [`BallMatrix`](@ref) for the definition of the set.

    HermitianBallMatrix(M, R; uplo = :U)
    HermitianBallMatrix(M; uplo = :U)
    HermitianBallMatrix(A::BallMatrix; uplo = :U)

`BallMatrix(Hermitian(M, uplo), Symmetric(R, uplo))`, with radius zero in the second form and
`M = mid(A)`, `R = rad(A)` in the third. Only the triangle `uplo` of `M` and of `R` is read, as
`Hermitian` and `Symmetric` do; the other triangle is not compared with it. On the diagonal the
midpoint is the real part of that of `M`, with the same radius.
"""
const HermitianBallMatrix{T} = BallMatrix{
    T, NT, BT, CM, RM} where {NT, BT, CM <: _HermitianCentre{T}, RM <: _SymmetricRadius{T}}

function HermitianBallMatrix(M::AbstractMatrix{NT}, R::AbstractMatrix{T};
        uplo::Symbol = :U) where {T <: AbstractFloat, NT <: Union{T, Complex{T}}}
    size(M) == size(R) || throw(DimensionMismatch("midpoint $(size(M)) and radius $(size(R))"))
    size(M, 1) == size(M, 2) || throw(DimensionMismatch("a Hermitian matrix is square"))
    # `Hermitian` reads the real part of the diagonal of `M`. A Hermitian matrix has a real
    # diagonal entry d, and |d − Re m| ≤ |d − m| ≤ r, so the radius is kept as it is.
    return BallMatrix(Hermitian(Matrix{NT}(M), uplo), Symmetric(Matrix{T}(R), uplo))
end
HermitianBallMatrix(M::AbstractMatrix{NT}; uplo::Symbol = :U) where {NT <: Union{AbstractFloat, Complex{<:AbstractFloat}}} =
    HermitianBallMatrix(M, zeros(real(NT), size(M)); uplo)
HermitianBallMatrix(A::BallMatrix; uplo::Symbol = :U) =
    HermitianBallMatrix(Matrix(mid(A)), Matrix(rad(A)); uplo)
# already of the kind
HermitianBallMatrix(A::HermitianBallMatrix) = A
# a point matrix that is Hermitian by its type keeps its own triangle
HermitianBallMatrix(H::_HermitianCentre{T}) where {T <: AbstractFloat} =
    BallMatrix(H, Symmetric(zeros(T, size(H)), Symbol(H.uplo)))

# The dense ball matrix that contains every matrix of the set: for a Hermitian ball matrix the two
# triangles are written out, so every Hermitian matrix within the tolerances is in it.
_dense_hull(A::BallMatrix) = A
_dense_hull(A::HermitianBallMatrix) = BallMatrix(Matrix(mid(A)), Matrix(rad(A)))

export HermitianBallMatrix

"""
    DenseBallMatrix{T, NT}

The [`BallMatrix`](@ref) whose midpoints and radii are stored in a `Matrix`. Unlike
`BallMatrix{T, NT}`, which leaves the storage types free, it is a concrete type; the fields of
the result structs are declared with it, and a ball matrix with other storage is converted to it
when the struct is built.
"""
const DenseBallMatrix{T <: AbstractFloat, NT <: Union{T, Complex{T}}} = BallArray{
    T, 2, NT, Ball{T, NT}, Matrix{NT}, Matrix{T}}

Base.convert(::Type{DenseBallMatrix{T, NT}}, B::DenseBallMatrix{T, NT}) where {T, NT} = B
function Base.convert(::Type{DenseBallMatrix{T, NT}}, B::BallArray{T, 2}) where {T, NT}
    return BallArray(Matrix{NT}(B.c), Matrix{T}(B.r))
end
# NOTE: we keep a short comment block that mirrors the five parameters of
# the alias.  This keeps the mapping between the abstract type variables
# and the physical storage (midpoints/radii) fresh when reading the code
# below.
# * `T`  – the real floating-point type used for the radius entries.
# * `NT` – the numeric type stored in the midpoint matrix.
# * `BT` – the concrete `Ball` element type corresponding to the matrix.
# * `CM` – the concrete container used for the midpoint matrix.
# * `RM` – the concrete container used for the radius matrix.

"""
    BallMatrix(M::AbstractMatrix)

Create a `BallMatrix` from an existing matrix of midpoint values. The
radius of every entry defaults to zero, corresponding to exact entries.
"""
function BallMatrix(M::AbstractMatrix)
    # Construction delegates to the `BallArray` helper so that we reuse the
    # validation of midpoint/radius consistency implemented there.
    #
    # For plain matrices the midpoint is the matrix itself (`mid(M) == M`),
    # while `rad(M)` returns a zero matrix of the appropriate floating-point
    # type.  The combination therefore produces the exact enclosure `M ± 0`.
    return BallArray(mid(M), rad(M))
end

"""
    BallMatrix(M::AbstractMatrix{<:Ball})

Convert a matrix of `Ball` elements to a `BallMatrix` by extracting midpoints and radii into
separate arrays, as [`BallVector`](@ref) does for a vector of balls.  (Without this method a
matrix of balls went to `BallMatrix(M::AbstractMatrix)`, whose `mid(M)` is `M` itself.)
"""
function BallMatrix(M::AbstractMatrix{<:Ball})
    return BallArray([x.c for x in M], [x.r for x in M])
end

"""
    BallMatrix(c::AbstractMatrix, r::AbstractMatrix)

Create a `BallMatrix` from a matrix of midpoints `c` and a matrix of
non-negative radii `r`. Each entry of the resulting `BallMatrix`
contains the ball `c[i, j] ± r[i, j]`.

The axes of `c` and `r` must agree; that is checked. The entries of `r` must be
non-negative, and that is **not** checked — it is left to the caller, since the
scan would cost more than the arithmetic it guards. Use
[`isvalid_enclosure`](@ref) or [`check_enclosure`](@ref) on radii of external
provenance.
"""
function BallMatrix(c::AbstractMatrix, r::AbstractMatrix)
    # The two-argument form exposes the storage order explicitly.  The inner
    # constructor checks that the two containers have matching axes; the sign
    # of `r` is the caller's responsibility (see `isvalid_enclosure`).
    return BallArray(c, r)
end

"""
    mid(A::AbstractMatrix)

Return the midpoint matrix associated with `A`. For plain matrices the
midpoint equals the matrix itself; for `BallMatrix` values this method is
extended elsewhere to extract the stored midpoint data.
"""
mid(A::AbstractMatrix) = A

"""
    rad(A::AbstractMatrix{T})

Return a matrix of radii matching the size of `A`. For non-ball matrices
this defaults to a zero matrix, while for `BallMatrix` values the method
is overloaded to provide the stored uncertainty information.

The storage layout of `A` is preserved, so a `Diagonal`, triangular or sparse
midpoint matrix yields a radius matrix of the same type; see
[`_zero_radius`](@ref).
"""
rad(A::AbstractMatrix{T}) where {T <: AbstractFloat} = _zero_radius(A, T)
# Complex matrices still report a real-valued radius since the uncertainty
# is measured in the underlying real field.
"""
    rad(A::AbstractMatrix{Complex{T}})

Return a matrix of real radii matching the size of the complex matrix `A`.
Even for complex entries the radius is measured over the underlying real
field, hence the resulting matrix has element type `T`.
"""
rad(A::AbstractMatrix{Complex{T}}) where {T <: AbstractFloat} = _zero_radius(A, T)

# LinearAlgebra functions
"""
    adjoint(M::BallMatrix)

Return the conjugate transpose of `M`, preserving rigorous enclosures by
transposing both the midpoint and the radius matrices.
"""
function LinearAlgebra.adjoint(M::BallMatrix)
    # The midpoint and radius matrices are transposed separately.  The
    # radii remain real-valued, so taking the conjugate transpose simply
    # coincides with the transpose of the stored radii.
    return BallMatrix(mid(M)', rad(M)')
end

"""
    transpose(M::BallMatrix)

The transpose of `M`: midpoint and radius transposed. Without this method the generic one
returns a lazy wrapper around `M`, which is not a `BallMatrix`.
"""
LinearAlgebra.transpose(M::BallMatrix) = BallMatrix(transpose(mid(M)), transpose(rad(M)))

# The radius of an entrywise operation, formed entry by entry with `f`. Broadcasting over a
# `Symmetric` or `Hermitian` matrix returns a dense matrix; here, when every argument is stored as
# `Symmetric` or `Hermitian` on the same triangle, `f` is applied to the stored data and the result
# is `Symmetric` on that triangle. `f` must give the same value at (i, j) and (j, i) for arguments
# with that symmetry, which holds when it depends on its arguments through their moduli. On the
# diagonal a `Hermitian` matrix is the real part of its stored entry, whose modulus is not larger
# than that of the stored entry, so the value is an upper bound there too.
# Diagonal and triangular storage: the entries outside the structure are zero with radius zero and
# stay so, where broadcasting `f` over them would give them the radius `f(0, …)`; `f` is applied
# to the stored entries only. The storage is chosen by dispatch on the arguments, so that the type
# of the result is inferred.
_radius_entrywise(f, Xs...) = f.(Xs...)
function _radius_entrywise(f, Xs::Union{Symmetric, Hermitian}...)
    allequal(X.uplo for X in Xs) || return f.(Xs...)
    return Symmetric(f.(map(parent, Xs)...), Symbol(first(Xs).uplo))
end
_radius_entrywise(f, Xs::Diagonal...) = Diagonal(f.(map(X -> X.diag, Xs)...))
_radius_entrywise(f, Xs::UpperTriangular...) = UpperTriangular(f.(map(parent, Xs)...))
_radius_entrywise(f, Xs::LowerTriangular...) = LowerTriangular(f.(map(parent, Xs)...))

# The radius of a sum or difference with computed midpoint `C`: `ϵ|C|` for the rounding of the
# midpoint plus the radii of the operands, with the rounding mode upward (Isaia, 2026-10-13: the
# rounding mode is trusted here as it is for the products). The moduli are taken outside the block
# and keep the storage of `C`, and the sums are matrix sums, so for a `Hermitian` or `Symmetric`
# `C` and `Symmetric` radii only the stored triangle is worked on and the result is `Symmetric`.
function _sum_radius(::Type{T}, ϵ, C, radii...) where {T}
    absC = abs_preserving_structure(C)
    # where the check run at load time found that Julia's array sums do not follow the rounding
    # mode on this machine, entry by entry with the directed operations
    NumericalTest.ARRAY_ROUNDING_OK[] ||
        return _radius_entrywise((c, rs...) -> foldl(add_up, rs; init = mul_up(ϵ, c)), absC, radii...)
    R = setrounding(T, RoundUp) do
        foldl(+, radii; init = ϵ * absC)
    end
    return R isa Hermitian ? Symmetric(parent(R), Symbol(R.uplo)) : R
end

# Operations
"""
    Base.:+(A::BallMatrix, B::BallMatrix)

Combine two `BallMatrix` values elementwise using addition while tracking
floating-point and enclosure errors. The midpoint matrices are added
directly and the radii are enlarged using outward rounding to maintain a
rigorous enclosure.
"""
function Base.:+(A::BallMatrix{T}, B::BallMatrix{T}) where {T <: AbstractFloat}
    mA, rA = mid(A), rad(A)
    mB, rB = mid(B), rad(B)

    C = mA + mB
    ϵ = machine_epsilon(T)
    R = _sum_radius(T, ϵ, C, rA, rB)
    BallMatrix(C, R)
end

# The opposite of a ball matrix: exact. Without this method `-A` falls to the generic array
# method and returns a `Matrix` of balls.
Base.:-(A::BallMatrix) = BallMatrix(-A.c, copy(A.r))

"""
    Base.:-(A::BallMatrix, B::BallMatrix)

Combine two `BallMatrix` values elementwise using subtraction while
tracking floating-point and enclosure errors. The midpoint matrices are
subtracted directly and the radii are enlarged using outward rounding to
maintain a rigorous enclosure.
"""
function Base.:-(A::BallMatrix{T}, B::BallMatrix{T}) where {T <: AbstractFloat}
    mA, rA = mid(A), rad(A)
    mB, rB = mid(B), rad(B)

    C = mA - mB
    ϵ = machine_epsilon(T)
    R = _sum_radius(T, ϵ, C, rA, rB)
    BallMatrix(C, R)
end

# The scalar factor of a product λ·A as a midpoint in the working type and a radius: a ball gives
# its own, and a plain number is converted, with the rounding of the conversion as radius (zero for
# a float of the working type).
_scalar_factor(::Type{T}, lam::Ball{T}) where {T} = (mid(lam), rad(lam))
function _scalar_factor(::Type{T}, lam::Number) where {T}
    m = lam isa Real ? convert(T, lam) : convert(Complex{T}, lam)
    return m, _conversion_error(m, lam)
end

# Midpoint and radius of λ·A for λ in the ball (m, r) and A in the ball array (Ac, Ar), entrywise:
#   |λa − m·a_c| ≤ roundoff(m a_c) + (|a_c| + a_r) r + a_r |m|,
# every modulus bounded above and every operation rounded upward by emulation.
function _scale_ball_array(m, r::T, Ac, Ar) where {T}
    B = m * Ac
    am = abs_up(m)
    R = _radius_entrywise(
        (b, ac, ar) -> add_up(_product_roundoff(b),
            add_up(mul_up(add_up(abs_up(ac), ar), r), mul_up(ar, am))), B, Ac, Ar)
    return B, R
end

"""
    *(λ::Number, A::BallMatrix)

Scale the `BallMatrix` `A` by the scalar `λ`. Both the midpoint and the
radius are scaled, and an outward-rounded padding proportional to
floating-point error is added so the result remains a rigorous enclosure.
"""
function Base.:*(lam::Number, A::BallMatrix{T}) where {T}
    m, r = _scalar_factor(T, lam)
    B, R = _scale_ball_array(m, r, A.c, A.r)
    return BallMatrix(B, R)
end

"""
    *(λ::Ball, A::BallMatrix)

Scale `A` by a scalar `Ball`. The midpoint is scaled by the midpoint of
`λ` and the radius is enlarged to account for both the uncertainty in
`λ` and floating-point rounding.
"""
function Base.:*(lam::Ball{T, NT}, A::BallMatrix{T}) where {T, NT <: Union{T, Complex{T}}}
    B, R = _scale_ball_array(mid(lam), rad(lam), A.c, A.r)
    return BallMatrix(B, R)
end

"""
    *(A::BallMatrix, λ::Number)

Right-multiplication of `BallMatrix` by a scalar. Delegates to left-multiplication.
"""
Base.:*(A::BallMatrix, lam::Number) = lam * A

"""
    *(A::BallMatrix, λ::Ball)

Right-multiplication of `BallMatrix` by a scalar Ball. Delegates to left-multiplication.
"""
Base.:*(A::BallMatrix{T}, lam::Ball{T, NT}) where {T, NT <: Union{T, Complex{T}}} = lam * A

# function Base.:*(lam::NT, A::BallMatrix{T}) where {T, NT<:Union{T,Complex{T}}}
#     B = LinearAlgebra.copymutable_oftype(A.c, Base._return_type(+, Tuple{eltype(A.c),typeof(mid(lam))}))

#     B = lam * A.c

#     R = setrounding(T, RoundUp) do
#         return (η .+ ϵp * abs.(B)) + (A.r * abs(mid(lam)))
#     end

#     return BallMatrix(B, R)
# end

"""
    Base.:+(A::BallMatrix, B::AbstractMatrix)

Add a plain matrix to a `BallMatrix` by combining the midpoints directly
and inflating the radii to account for the existing uncertainty in `A`
and the floating-point error introduced by the addition.
"""
function Base.:+(A::BallMatrix{T},
        B::AbstractMatrix{<:Union{T, Complex{T}}}) where {T <: AbstractFloat}
    mA, rA = mid(A), rad(A)

    # Apply the operation directly to the midpoint data.
    C = mA + B

    ϵ = machine_epsilon(T)
    R = _sum_radius(T, ϵ, C, rA)
    BallMatrix(C, R)
end

"""
    Base.:+(B::AbstractMatrix, A::BallMatrix)

Commutative counterpart of [`+(::BallMatrix, ::AbstractMatrix)`](@ref),
allowing the plain matrix to appear on the left-hand side.
"""
function Base.:+(B::AbstractMatrix{<:Union{T, Complex{T}}},
        A::BallMatrix{T}) where {T <: AbstractFloat}
    # Swap the arguments so both orders share the same code path.
    return A + B
end

"""
    Base.:-(A::BallMatrix, B::AbstractMatrix)

Subtract a plain matrix from a `BallMatrix`. The midpoint subtraction is
performed elementwise while the radius is enlarged to remain enclosure
safe.
"""
function Base.:-(A::BallMatrix{T},
        B::AbstractMatrix{<:Union{T, Complex{T}}}) where {T <: AbstractFloat}
    mA, rA = mid(A), rad(A)

    # Subtract the midpoint data directly.
    C = mA - B

    ϵ = machine_epsilon(T)
    R = _sum_radius(T, ϵ, C, rA)
    BallMatrix(C, R)
end

"""
    Base.:-(B::AbstractMatrix, A::BallMatrix)

Subtract a `BallMatrix` from a plain matrix, reusing the implementation
of [`-(::BallMatrix, ::AbstractMatrix)`](@ref) by swapping the argument
order.
"""
function Base.:-(B::AbstractMatrix{<:Union{T, Complex{T}}},
        A::BallMatrix{T}) where {T <: AbstractFloat}
    mA, rA = mid(A), rad(A)

    # Compute the midpoint part of `B - A` directly.
    C = B - mA

    ϵ = machine_epsilon(T)
    R = _sum_radius(T, ϵ, C, rA)
    BallMatrix(C, R)
end

# Mutable copies of the midpoint (with entries of type TT, negated for λI − A) and of the radius,
# for A ± λI. A midpoint stored as Hermitian or as real Symmetric keeps that storage under a real
# shift; a shift that is not real gives a matrix that is not Hermitian, and the copies are dense.
function _shift_storage(A::BallMatrix, ::Type{TT}, real_shift::Bool; negate::Bool = false) where {TT}
    c = negate ? -A.c : A.c
    if !real_shift && c isa Union{Hermitian, Symmetric{<:Real}}
        return Matrix{TT}(c), Matrix(A.r)
    end
    return LinearAlgebra.copymutable_oftype(c, TT), copy(A.r)
end

"""
    +(A::BallMatrix, J::UniformScaling)

Add a `UniformScaling` operator (such as `I`) to a square `BallMatrix`.
The diagonal of the midpoint is shifted by `J` and the corresponding
radii are enlarged to maintain a valid enclosure.
"""
function Base.:+(A::BallMatrix{T}, J::UniformScaling) where {T}
    # Uniform scalings only apply to square matrices.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(+, Tuple{eltype(A.c), typeof(J)}),
        J.λ isa Real)
    @inbounds for i in axes(A, 1)
        # Shift the diagonal by the uniform scaling value.
        B[i, i] += J
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], mul_up(ϵ, abs(B[i, i])))
    end
    return BallMatrix(B, R)
end

"""
    +(A::BallMatrix, J::UniformScaling{Ball})

Add a ball-valued `UniformScaling` to a `BallMatrix`, incorporating both
the midpoint and the radius of the scaling into the resulting enclosure.
"""
function Base.:+(A::BallMatrix{T},
        J::UniformScaling{Ball{T, NT}}) where {T, NT <: Union{T, Complex{T}}}
    # Uniform scalings require square matrices regardless of scalar type.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(+, Tuple{eltype(A.c), NT}), NT <: Real)
    @inbounds for i in axes(A, 1)
        # The midpoint of the scaling updates the diagonal entries.
        B[i, i] += J.λ.c
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], add_up(mul_up(ϵ, abs(B[i, i])), J.λ.r))
    end
    return BallMatrix(B, R)
end

"""
    +(J::UniformScaling, A::BallMatrix)

Symmetric counterpart to [`+(::BallMatrix, ::UniformScaling)`](@ref),
allowing the uniform scaling to appear on the left-hand side.
"""
function Base.:+(J::UniformScaling, A::BallMatrix)
    # Delegate to the right-addition overload so both orders share the
    # same implementation.
    return A + J
end

"""
    -(A::BallMatrix, J::UniformScaling)

Subtract a `UniformScaling` operator from a `BallMatrix` while updating
the stored radii so that the result remains enclosure-safe.
"""
function Base.:-(A::BallMatrix{T}, J::UniformScaling) where {T}
    # Subtracting a uniform scaling also requires a square input.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(-, Tuple{eltype(A.c), typeof(J)}),
        J.λ isa Real)
    @inbounds for i in axes(A, 1)
        # Subtract the scaling value from the diagonal entries.
        B[i, i] -= J
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], mul_up(ϵ, abs(B[i, i])))
    end
    return BallMatrix(B, R)
end

"""
    -(A::BallMatrix, J::UniformScaling{Ball})

Subtract a ball-valued `UniformScaling` from a `BallMatrix`, accounting
for both the midpoint and radius of the scaling in the resulting
enclosure.
"""
function Base.:-(A::BallMatrix{T},
        J::UniformScaling{Ball{T, NT}}) where {T, NT <: Union{T, Complex{T}}}
    # Same square check for the subtractive variant.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(+, Tuple{eltype(A.c), NT}), NT <: Real)
    @inbounds for i in axes(A, 1)
        # Remove the midpoint contribution of the scaling from the diagonal.
        B[i, i] -= J.λ.c
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], add_up(mul_up(ϵ, abs(B[i, i])), J.λ.r))
    end
    return BallMatrix(B, R)
end

"""
    -(J::UniformScaling, A::BallMatrix)

Subtract a `BallMatrix` from a uniform scaling operator, useful for
forming expressions such as `λ * I - A` with rigorous error bounds.
"""
function Base.:-(J::UniformScaling, A::BallMatrix{T}) where {T}
    # Enforce the square requirement before forming `J - A`.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(-, Tuple{eltype(A.c), typeof(J)}),
        J.λ isa Real; negate = true)
    # EVERY entry is negated, not only the diagonal (done in `_shift_storage`): `J - A` had left
    # the off-diagonal entries equal to `+A[i,j]`, so `I - A` returned the wrong matrix for any A
    # with off-diagonal entries, and `z*I - A` with it.
    @inbounds for i in axes(A, 1)
        # then the scaling lands on the diagonal
        B[i, i] += J.λ
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], mul_up(ϵ, abs(B[i, i])))
    end
    return BallMatrix(B, R)
end

"""
    -(J::UniformScaling{Ball}, A::BallMatrix)

Subtract a `BallMatrix` from a ball-valued uniform scaling operator,
expanding the resulting radii by both the uncertainty in `J` and the
rounding performed during the subtraction.
"""
function Base.:-(J::UniformScaling{Ball{T, NT}},
        A::BallMatrix{T}
) where {T, NT <: Union{T, Complex{T}}}
    # Validate the shape before computing the difference.
    LinearAlgebra.checksquare(A)
    B, R = _shift_storage(A, Base._return_type(+, Tuple{eltype(A.c), NT}), NT <: Real; negate = true)
    # every entry is negated, not only the diagonal: see the real-scaling method above
    @inbounds for i in axes(A, 1)
        # then the midpoint of the scaling lands on the diagonal
        B[i, i] += J.λ.c
    end

    ϵ = machine_epsilon(T)
    @inbounds for i in axes(A, 1)
        R[i, i] = add_up(R[i, i], add_up(mul_up(ϵ, abs(B[i, i])), J.λ.r))
    end
    return BallMatrix(B, R)
end

include("MMul/abs_preserving_structure.jl")
include("MMul/MMul3.jl")
include("MMul/MMul4.jl")
include("MMul/MMul5.jl")
include("MMul/oishi_mmul.jl")
include("MMul/ogita_rump_oishi.jl")
include("MMul/lange_rump.jl")
# The specialised kernels above expose rigorous, rounded matrix
# multiplication routines of increasing blocking order.  The fourth-order
# variant is currently used by default in the high-level `*` methods, while
# the others remain available for experimentation and benchmarking.

"""
    *(A::BallMatrix, B::BallMatrix)

Multiply two compatible `BallMatrix` values using the rigorously rounded
matrix multiplication kernels provided in the `MMul` submodule.
"""
function Base.:*(A::BallMatrix{T, S}, B::BallMatrix{T, S}) where {S, T <: AbstractFloat}
    return MMul4(A, B)
end

"""
    *(A::BallMatrix, B::AbstractMatrix)

Multiply a `BallMatrix` by an arbitrary dense or structured matrix,
propagating the midpoint product and rigorously bounding the resulting
radii.
"""
function Base.:*(A::BallMatrix{T, S}, B::AbstractMatrix{S}) where {S, T <: AbstractFloat}
    return MMul4(A, B)
end

"""
    *(A::AbstractMatrix, B::BallMatrix)

Multiply an arbitrary dense or structured matrix with a `BallMatrix`.
The enclosure of the result is obtained using the same rigorous matrix
multiplication kernel as in the purely ball-valued case.
"""
function Base.:*(A::AbstractMatrix{S}, B::BallMatrix{T, S}) where {S, T <: AbstractFloat}
    # Symmetric case of the mixed overload above.
    return MMul4(A, B)
end

"""
    *(A::BallMatrix{T, Complex{T}}, B::BallMatrix{T, T})

Multiply a complex `BallMatrix` by a real one by dispatching to the real
and imaginary parts separately.
"""
function Base.:*(
        A::BallMatrix{T, Complex{T}},
        B::BallMatrix{T, T}) where {T <: AbstractFloat}
    # Evaluate the complex product componentwise to reuse the rigorous
    # kernels for real-valued multiplications.
    return real(A) * B + im * (imag(A) * B)
end

"""
    *(A::BallMatrix{T, T}, B::BallMatrix{T, Complex{T}})

Multiply a real `BallMatrix` by a complex one, computing the product of
midpoint matrices componentwise and rigorously propagating the radii.
"""
function Base.:*(
        A::BallMatrix{T, T},
        B::BallMatrix{T, Complex{T}}) where {T <: AbstractFloat}
    # Symmetric case: operate on the real and imaginary parts separately to
    # keep the propagation logic identical.
    return A * real(B) + im * (A * imag(B))
end

"""
    *(A::AbstractMatrix{T}, B::BallMatrix{T, Complex{T}})

Multiply a real floating-point matrix, dense or sparse, by a complex `BallMatrix`, through the
real kernel on the real and imaginary parts of `B`, so a sparse `A` stays sparse.
"""
function Base.:*(A::AbstractMatrix{T}, B::BallMatrix{T, Complex{T}}) where {T <: AbstractFloat}
    return A * real(B) + im * (A * imag(B))
end

"""
    *(A::AbstractMatrix{Complex{T}}, B::BallMatrix{T, T})

Multiply a complex floating-point matrix, dense or sparse, by a real `BallMatrix`, through the
real kernel on the real and imaginary parts of `A`.
"""
function Base.:*(A::AbstractMatrix{Complex{T}}, B::BallMatrix{T, T}) where {T <: AbstractFloat}
    return real(A) * B + im * (imag(A) * B)
end

"""
    *(A::AbstractMatrix{Complex{T}}, B::BallMatrix{T, Complex{T}})

Multiply a complex floating-point matrix, dense or sparse, by a complex `BallMatrix`, through the
real-times-complex products of the real and imaginary parts of `A`; the generic plain-times-ball
method reaches `MMul4`, which has real methods only.
"""
function Base.:*(A::AbstractMatrix{Complex{T}}, B::BallMatrix{T, Complex{T}}) where {T <: AbstractFloat}
    return real(A) * B + im * (imag(A) * B)
end

"""
    *(A::BallMatrix{T, Complex{T}}, B::BallMatrix{T, Complex{T}})

Multiply two complex `BallMatrix` values. The product is formed by
combining the real and imaginary parts via the previously defined real
matrix multiplications.
"""
function Base.:*(
        A::BallMatrix{T, Complex{T}},
        B::BallMatrix{T, Complex{T}}) where {T <: AbstractFloat}
    # Fall back to the mixed overloads so each component uses the same
    # rigorous kernels as the purely real case.
    return A * real(B) + im * (A * imag(B))
end
