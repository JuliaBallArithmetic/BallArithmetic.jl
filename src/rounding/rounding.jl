# Import RoundingEmulator functions to extend them with BigFloat methods
import RoundingEmulator: add_up, add_down, sub_up, sub_down,
                         mul_up, mul_down, div_up, div_down,
                         sqrt_up, sqrt_down

#############################
# MACHINE EPSILON FUNCTIONS #
#############################

"""
    machine_epsilon(::Type{T}) where T <: AbstractFloat

Return the machine epsilon `eps(T)` of the floating-point type `T`, the spacing of the floats
in `[1, 2)`. It is TWICE the unit roundoff `u` of round-to-nearest ([`unit_roundoff`](@ref)), so
`machine_epsilon(T)·|c|` bounds the error of one correctly rounded operation with a factor two to
spare; the radii of the scalar ball operations are inflated with it.

For Float64, this equals 2^-52 ≈ 2.22e-16.
For Float32, this equals 2^-23 ≈ 1.19e-7.
For BigFloat, this is `eps(BigFloat) = 2^(1 − precision)`, with the same factor two as the others
(it was `2^(−precision)`, the unit roundoff itself, which left the complex operations short).

# Examples
```julia
machine_epsilon(Float64)  # 2.220446049250313e-16
machine_epsilon(Float32)  # 1.1920929f-7
setprecision(256); machine_epsilon(BigFloat)  # ≈ 1.7e-77
```
"""
machine_epsilon(::Type{Float64}) = 2.0^-52
machine_epsilon(::Type{Float32}) = Float32(2.0^-23)
machine_epsilon(::Type{BigFloat}) = eps(BigFloat)
machine_epsilon(::Type{Complex{T}}) where T = machine_epsilon(T)

"""
    subnormal_min(::Type{T}) where T <: AbstractFloat

Return the smallest positive subnormal value for floating-point type `T`.
Adding this to a computed radius guarantees that results remain strictly
positive even in edge cases where an operation underflows to zero.

For Float64, this equals 2^-1074 ≈ 4.94e-324.
For Float32, this equals 2^-149 ≈ 1.40e-45.
For BigFloat, this depends on the current precision and exponent settings.

# Examples
```julia
subnormal_min(Float64)  # 4.9406564584124654e-324
subnormal_min(Float32)  # 1.0f-45
```
"""
subnormal_min(::Type{Float64}) = 2.0^-1074
subnormal_min(::Type{Float32}) = Float32(2.0^-149)
# For BigFloat, use the smallest representable positive number
function subnormal_min(::Type{BigFloat})
    # BigFloat doesn't have subnormals in the IEEE sense, but we need
    # a small positive value. Use 2^(emin - p + 1) where emin is the
    # minimum exponent and p is the precision.
    emin = BigFloat(2)^(Base.MPFR.get_emin() + 1)
    return emin
end
subnormal_min(::Type{Complex{T}}) where T = subnormal_min(T)

"""
    ϵp

Unit roundoff for `Float64` values. This is a convenience constant
equal to `machine_epsilon(Float64)` for backwards compatibility.
For type-generic code, prefer `machine_epsilon(T)`.
"""
const ϵp = machine_epsilon(Float64)

"""
    η

Smallest positive subnormal `Float64` value. This is a convenience constant
equal to `subnormal_min(Float64)` for backwards compatibility.
For type-generic code, prefer `subnormal_min(T)`.
"""
const η = subnormal_min(Float64)


################################
# BIGFLOAT ROUNDING OPERATIONS #
################################

"""
    add_up(x::BigFloat, y::BigFloat)

Add two BigFloat values with rounding toward +∞.
"""
function add_up(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundUp) do
        x + y
    end
end

"""
    add_down(x::BigFloat, y::BigFloat)

Add two BigFloat values with rounding toward -∞.
"""
function add_down(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundDown) do
        x + y
    end
end

"""
    sub_up(x::BigFloat, y::BigFloat)

Subtract two BigFloat values with rounding toward +∞.
"""
function sub_up(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundUp) do
        x - y
    end
end

"""
    sub_down(x::BigFloat, y::BigFloat)

Subtract two BigFloat values with rounding toward -∞.
"""
function sub_down(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundDown) do
        x - y
    end
end

"""
    mul_up(x::BigFloat, y::BigFloat)

Multiply two BigFloat values with rounding toward +∞.
"""
function mul_up(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundUp) do
        x * y
    end
end

"""
    mul_down(x::BigFloat, y::BigFloat)

Multiply two BigFloat values with rounding toward -∞.
"""
function mul_down(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundDown) do
        x * y
    end
end

"""
    div_up(x::BigFloat, y::BigFloat)

Divide two BigFloat values with rounding toward +∞.
"""
function div_up(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundUp) do
        x / y
    end
end

"""
    div_down(x::BigFloat, y::BigFloat)

Divide two BigFloat values with rounding toward -∞.
"""
function div_down(x::BigFloat, y::BigFloat)
    setrounding(BigFloat, RoundDown) do
        x / y
    end
end

"""
    sqrt_up(x::BigFloat)

Compute the square root of a BigFloat value with rounding toward +∞.
"""
function sqrt_up(x::BigFloat)
    setrounding(BigFloat, RoundUp) do
        sqrt(x)
    end
end

"""
    sqrt_down(x::BigFloat)

Compute the square root of a BigFloat value with rounding toward -∞.
"""
function sqrt_down(x::BigFloat)
    setrounding(BigFloat, RoundDown) do
        sqrt(x)
    end
end

"""
    abs_up(x::BigFloat)

Compute the absolute value of a BigFloat with guaranteed upper bound.
For positive x, this is just x. For negative x, this rounds -x upward.
"""
function abs_up(x::BigFloat)
    if x >= 0
        return x
    else
        setrounding(BigFloat, RoundUp) do
            -x
        end
    end
end

"""
    abs_down(x::BigFloat)

A lower bound of `|x|` for a `BigFloat`, not an approximation of it: for `x ≥ 0` the value is
`x`, which is exact, and for `x < 0` it is `-x` rounded toward `-∞`, so `abs_down(x) ≤ |x|` in
either case. The upper bound is [`abs_up`](@ref).
"""
function abs_down(x::BigFloat)
    if x >= 0
        return x
    else
        setrounding(BigFloat, RoundDown) do
            -x
        end
    end
end


#######################################
# COMPLEX BIGFLOAT ROUNDING HELPERS   #
#######################################

"""
    add_up(x::Complex{BigFloat}, y::Complex{BigFloat})

Add two Complex{BigFloat} values with outward rounding for real and imaginary parts.
"""
function add_up(x::Complex{BigFloat}, y::Complex{BigFloat})
    Complex(add_up(real(x), real(y)), add_up(imag(x), imag(y)))
end

"""
    add_down(x::Complex{BigFloat}, y::Complex{BigFloat})

A componentwise lower bound of `x + y` for two `Complex{BigFloat}`, each part rounded toward
`-∞`, so `real` and `imag` of the result are below those of the exact sum. The upper bound is
[`add_up`](@ref). As for [`add_up`](@ref), the pair of bounds is componentwise and says nothing
about the modulus.
"""
function add_down(x::Complex{BigFloat}, y::Complex{BigFloat})
    Complex(add_down(real(x), real(y)), add_down(imag(x), imag(y)))
end

"""
    sub_up(x::Complex{BigFloat}, y::Complex{BigFloat})

Subtract two Complex{BigFloat} values with outward rounding.
"""
function sub_up(x::Complex{BigFloat}, y::Complex{BigFloat})
    Complex(sub_up(real(x), real(y)), sub_up(imag(x), imag(y)))
end

"""
    sub_down(x::Complex{BigFloat}, y::Complex{BigFloat})

A componentwise lower bound of `x - y` for two `Complex{BigFloat}`, each part rounded toward
`-∞`. The upper bound is [`sub_up`](@ref).
"""
function sub_down(x::Complex{BigFloat}, y::Complex{BigFloat})
    Complex(sub_down(real(x), real(y)), sub_down(imag(x), imag(y)))
end

"""
    mul_up(x::Complex{BigFloat}, y::Complex{BigFloat})

Multiply two Complex{BigFloat} values with outward rounding.
Uses the formula (a+bi)(c+di) = (ac-bd) + (ad+bc)i with careful rounding.
"""
function mul_up(x::Complex{BigFloat}, y::Complex{BigFloat})
    a, b = real(x), imag(x)
    c, d = real(y), imag(y)
    # Real part: ac - bd (need upper bound)
    # For upper bound of ac - bd, we need upper(ac) - lower(bd) if ac > bd, etc.
    # Conservative approach: use interval arithmetic
    ac_up = mul_up(a, c)
    bd_down = mul_down(b, d)
    real_part = sub_up(ac_up, bd_down)

    # Imaginary part: ad + bc (need upper bound)
    ad_up = mul_up(a, d)
    bc_up = mul_up(b, c)
    imag_part = add_up(ad_up, bc_up)

    Complex(real_part, imag_part)
end

"""
    mul_down(x::Complex{BigFloat}, y::Complex{BigFloat})

A componentwise lower bound of `x * y` for two `Complex{BigFloat}`, from
`(a+bi)(c+di) = (ac-bd) + (ad+bc)i`: the real part is `ac` from below less `bd` from above, the
imaginary part is `ad` and `bc` both from below, each subtraction and addition rounded toward
`-∞`, so `real` and `imag` of the result are below those of the exact product. The upper bound
is [`mul_up`](@ref), and as there the pair is componentwise and says nothing about the modulus.
"""
function mul_down(x::Complex{BigFloat}, y::Complex{BigFloat})
    a, b = real(x), imag(x)
    c, d = real(y), imag(y)
    real_part = sub_down(mul_down(a, c), mul_up(b, d))
    imag_part = add_down(mul_down(a, d), mul_down(b, c))
    Complex(real_part, imag_part)
end


##########################
# MACROS FOR ROUNDING    #
##########################

const op_up = Dict(:+ => :add_up, :- => :sub_up, :* => :mul_up, :/ => :div_up)

"""
    @up expr

Rewrite arithmetic in `expr` so that every operation rounds toward `+∞`: `+`, `-`, `*` and `/`
are replaced by `add_up`, `sub_up`, `mul_up` and `div_up`. Each operation of the rewritten
expression returns a bound and not an approximation, so the value of the whole expression is an
upper bound of the exact one whenever every operation in it is monotone increasing in its
arguments, which a subtraction and a division by a quantity that is itself only bounded are not;
those are bracketed by hand, as [`dist_up`](@ref) does.

The rewriting is syntactic and rounds nothing by itself: `@up` on an expression whose operands
are not floating-point numbers of a type these operations accept is an error rather than a loose
bound. For `BigFloat` the named operations above are defined here and may be used directly.
"""
macro up(ex)
    esc(MacroTools.postwalk(x -> get(op_up, x, x), ex))
end

const op_down = Dict(:+ => :add_down, :- => :sub_down, :* => :mul_down, :/ => :div_down)

"""
    @down expr

Mirror of [`@up`](@ref) that rewrites arithmetic so that each operation rounds toward `-∞`:
`add_down`, `sub_down`, `mul_down`, `div_down` in place of `+`, `-`, `*`, `/`. The same caveat
applies, that the result is a lower bound of the exact expression only where each operation is
monotone increasing in its arguments.
"""
macro down(ex)
    esc(MacroTools.postwalk(x -> get(op_down, x, x), ex))
end

###########################################
# SCALAR BOUNDS BUILT ON THE OPERATIONS   #
###########################################
#
# Moved here from CertifiedPseudospectra, which computed them with its own one-ulp-outward helpers.
# They are built on the correctly rounded `add_up`, ..., `sqrt_down` above (RoundingEmulator for
# Float32 and Float64, MPFR for BigFloat), which never change the hardware rounding mode, so they
# are safe inside `Threads.@threads`.

export add_up, add_down, sub_up, sub_down, mul_up, mul_down, div_up, div_down, sqrt_up, sqrt_down
export machine_epsilon, subnormal_min, unit_roundoff, sum_up, abs_up, abs_down, pow_up, pow_down, root_up, dist_up, dist_down

"""
    unit_roundoff(T) -> T

The unit roundoff `u = eps(T)/2` of round-to-nearest, the bound on the relative error of one
correctly rounded operation; for a complex type, that of its real type.
"""
unit_roundoff(::Type{T}) where {T <: AbstractFloat} = eps(T) / 2
unit_roundoff(::Type{Complex{T}}) where {T} = unit_roundoff(T)

# Mixed-type arguments: an integer or a float of another format is converted by promotion, which
# is exact for integers below 2^53 and for widening float conversions, and the operation is done
# in the common type. A pair that promotes to itself and still has no method is an error rather
# than a loop.
for f in (:add_up, :add_down, :sub_up, :sub_down, :mul_up, :mul_down, :div_up, :div_down)
    @eval function $f(a::Union{Integer, AbstractFloat}, b::Union{Integer, AbstractFloat})
        x, y = promote(float(a), float(b))
        (typeof(x) === typeof(a) && typeof(y) === typeof(b)) && throw(MethodError($f, (a, b)))
        return $f(x, y)
    end
end

"""
    sum_up(xs) -> T

Upper bound of `x₁ + x₂ + …`, accumulated with `add_up` from zero in the order the iterable
yields its elements. Every partial sum is an upper bound of the corresponding exact partial sum,
so the result is an upper bound of the exact sum whatever that order is, and it is a bound and
not an approximation: it is not the correctly rounded sum, and it is larger the more terms there
are. An empty iterable of unknown element type gives `0.0`.
"""
function sum_up(xs)
    T = eltype(xs)
    # an array knows its element type; a generator reports `Any`, and then the sum starts from
    # its first element
    (T <: Number && isconcretetype(T)) && return foldl(add_up, xs; init = zero(float(T)))
    isempty(xs) && return 0.0
    return foldl(add_up, xs)
end

"""
    abs_up(x) / abs_down(x)

Upper and lower bounds of `|x|`. For a real `x` the modulus is exact. For a complex `z` it is
`√(re² + im²)` with every operation rounded in the stated direction, and not `hypot`, whose
result is not correctly rounded.
"""
abs_up(x::Union{Float32, Float64}) = abs(x)
abs_down(x::Union{Float32, Float64}) = abs(x)
function abs_up(z::Complex{T}) where {T <: Union{Float32, Float64, BigFloat}}
    a, b = real(z), imag(z)
    return sqrt_up(add_up(mul_up(a, a), mul_up(b, b)))
end
function abs_down(z::Complex{T}) where {T <: Union{Float32, Float64, BigFloat}}
    a, b = real(z), imag(z)
    return sqrt_down(add_down(mul_down(a, a), mul_down(b, b)))
end

"""
    pow_up(x, e) / pow_down(x, e)

Upper and lower bounds of `xᵉ` for `x ≥ 0` and an integer `e ≥ 0`, by `e` directed products of a
running value by `x`: each product is monotone in the running value because `x ≥ 0`, so the
bound propagates. For `x < 0` the sign alternates and neither result is a bound.
"""
function pow_up(x::T, e::Integer) where {T <: AbstractFloat}
    r = one(T)
    for _ in 1:e
        r = mul_up(r, x)
    end
    return r
end
"""
    pow_down(x, e)

Lower bound of `xᵉ` for `x ≥ 0` and an integer `e ≥ 0`, by `e` products rounded downward; see
[`pow_up`](@ref).
"""
function pow_down(x::T, e::Integer) where {T <: AbstractFloat}
    r = one(T)
    for _ in 1:e
        r = mul_down(r, x)
    end
    return r
end

"""
    root_up(x, e) -> T

Upper bound of `x^(1/e)` for `x ≥ 0` and an integer `e ≥ 1`: start from the floating-point root
and step up by `nextfloat` until `pow_down(r, e) ≥ x`, which certifies `rᵉ ≥ x` and so
`r ≥ x^(1/e)`. The exit test is a certificate rather than an estimate, which is why the result
is a bound; `x ≤ 0` returns zero and `x` not finite returns `Inf`.
"""
function root_up(x::T, e::Integer) where {T <: AbstractFloat}
    x <= 0 && return zero(T)
    isfinite(x) || return T(Inf)
    r = x^(one(T) / e)
    while pow_down(r, e) < x
        r = nextfloat(r)
    end
    return r
end

"""
    dist_up(a, b) / dist_down(a, b)

Upper and lower bounds of `|a − b|` for real or complex `a`, `b`. The difference is bracketed
componentwise by directed subtractions, so the rounding of `a − b` is accounted for, and the
modulus of the bracket is bounded with [`abs_up`](@ref) and [`abs_down`](@ref).
"""
function dist_up(a::Number, b::Number)
    a, b = promote(complex(float(a)), complex(float(b)))
    x = max(abs(sub_up(real(a), real(b))), abs(sub_down(real(a), real(b))))
    y = max(abs(sub_up(imag(a), imag(b))), abs(sub_down(imag(a), imag(b))))
    return abs_up(complex(x, y))
end
"""
    dist_down(a, b)

Lower bound of `|a − b|` for real or complex `a`, `b`: each component of the difference is bounded
below in modulus by directed subtractions, and the modulus of that pair with [`abs_down`](@ref);
see [`dist_up`](@ref).
"""
function dist_down(a::Number, b::Number)
    a, b = promote(complex(float(a)), complex(float(b)))
    T = real(typeof(a))
    x = max(sub_down(real(a), real(b)), sub_down(real(b), real(a)), zero(T))
    y = max(sub_down(imag(a), imag(b)), sub_down(imag(b), imag(a)), zero(T))
    return abs_down(complex(x, y))
end

"""
    _float_up(RT, x)

A float of type `RT` not below `x`: `RT(x)`, rounded to nearest, and its `nextfloat` when the
exact comparison `RT(x) < x` holds.
"""
function _float_up(::Type{RT}, x::Real) where {RT <: AbstractFloat}
    y = RT(x)
    return y < x ? nextfloat(y) : y
end
"""
    _float_down(RT, x)

A float of type `RT` not above `x`: `RT(x)`, rounded to nearest, and its `prevfloat` when the
exact comparison `RT(x) > x` holds.
"""
function _float_down(::Type{RT}, x::Real) where {RT <: AbstractFloat}
    y = RT(x)
    return y > x ? prevfloat(y) : y
end
