```@meta
CurrentModule = BallArithmetic
```

# Balls and Ball Matrices

## The types

- [`Ball`](@ref)`{T, NT}`: a scalar ball, the set `{x : |x - c| ≤ r}` with centre `c` of type
  `NT`, real or complex, and radius `r` of type `T`.
- [`BallMatrix`](@ref)`{T, NT}`: a matrix of balls, stored as a matrix of centres and a separate
  matrix of radii, so that products can be formed by BLAS on the centres.
- [`BallVector`](@ref)`{T, NT}`: a vector of balls, stored in the same way.
- [`HermitianBallMatrix`](@ref): a ball matrix that is Hermitian by type, which
  [`verifyeigall`](@ref) treats by the method of [RumpLange2023](@cite).

`BallMatrix` is the midpoint-radius companion of the scalar [`Ball`](@ref)
type.  The midpoint matrix stores the approximation we would normally
compute in floating-point arithmetic, whereas the radius matrix captures
all sources of uncertainty (input radii, floating-point error, subnormal
padding, …).  Every operation updates both components, so that the result
contains the result of the operation on every matrix of the input balls.

## Constructors

The constructors delegate to the underlying [`BallArray`](@ref), which checks
that the two arrays have the same axes and that the centres are of the
radius type or of its complex counterpart.

```@example balls
using BallArithmetic

a = Ball(1.0, 0.5)                    # the interval [0.5, 1.5]
z = Ball(1.0 + 2.0im, 0.1)            # a complex disc
A = BallMatrix([1.0 2.0; 3.0 4.0])    # radius zero
B = BallMatrix([1.0 2.0; 3.0 4.0], fill(1e-3, 2, 2))
v = BallVector([1.0, 2.0])
mid(B), rad(B)
```

The radii are not checked on construction, since the scan would cost more than the arithmetic it
guards; the axes of the midpoint and radius containers are. Radii of external provenance go
through [`isvalid_enclosure`](@ref) or [`check_enclosure`](@ref) first.

### Conversions

With IntervalArithmetic.jl loaded, intervals and matrices of intervals convert to balls that
contain them, and balls back to intervals:

```julia
using BallArithmetic, IntervalArithmetic

b = Ball(interval(1.0, 2.0))
A_ball = BallMatrix([interval(1.0, 1.1) interval(2.0, 2.1); interval(3.0, 3.1) interval(4.0, 4.1)])
interval(b)
```

With ArbNumerics.jl loaded, matrices of `ArbReal` and `ArbComplex` convert to ball matrices whose
balls contain the Arb balls: `BallMatrix(A)` gives a `BallMatrix{BigFloat}` with the Arb radii,
and `BallMatrix(Float64, A)` a `BallMatrix{Float64}` whose radii also hold the rounding of the
midpoints to Float64:

```julia
using BallArithmetic, ArbNumerics

setprecision(ArbReal, 256)
A_arb = [ArbReal("1.1") ArbReal("2.2"); ArbReal("3.3") ArbReal("4.4")]
A_ball = BallMatrix(A_arb)             # BigFloat midpoints and radii
A_ball64 = BallMatrix(Float64, A_arb)   # Float64, the rounding of the midpoints in the radii
```

## Arithmetic

Every operation returns an enclosure: the midpoint is the floating-point result and the radius
carries the radii of the operands together with a bound on the rounding of the midpoint,
accumulated with the directed operations of [Arithmetic and Rounding](api/arithmetic.md). The
comparisons are the exception, and the one place where a result is *not* a proof of anything
about the enclosed sets: they compare midpoints, so that balls can be sorted, and a rigorous
"certainly less than" is `sup(a) < inf(b)`.

Binary operations follow a common pattern: operate on the midpoint data as
if the values were exact, then grow the radius using outward rounding.
The comments inside `src/types/matrix.jl` walk through the steps in more
detail.

```@repl
using BallArithmetic
A = ones((2, 2))
bA = BallMatrix(A, A/128)
bA^2
```

## Products

`*` of two ball matrices is `BallArithmetic.MMul4`; `MMul3` and `MMul5` are two further
products, for real ball matrices only. [`mmul_ogita_rump_oishi_2005`](@ref) computes the midpoint
of the product with error-free accumulation; it is listed with the other products on the
[Arithmetic and Rounding](api/arithmetic.md) page.

### Rounding-mode controlled products

Some matrix enclosures benefit from explicitly steering the floating-point
rounding mode.  The wrapper `BallArithmetic.oishi_MMul`
implements the product of Oishi (2001), which evaluates the real and imaginary
parts of `F*G` with downward and upward rounding and returns the result as a
`BallMatrix`.  The routine is particularly useful when replicating the
eigenvalue and singular value enclosures described in Ref.
[Oishi2001](@cite).

The kernels of Ref. [Miyajima2010](@cite) built on it, which pass between
rectangular and midpoint-radius bounds of a product, are listed under
[The rounding-mode controlled complex products](@ref).

```@example oishi
using BallArithmetic
setprecision(BigFloat, 128) do
    F = Complex{BigFloat}[1 + im 2; 3 - im 4]
    G = Complex{BigFloat}[2 - im 1; -1 3 + im]
    B = BallArithmetic.oishi_MMul(F, G)
    (mid(B), rad(B))
end
```

The reference for the types and their `Base` interface is [Core Types](api/core.md).
