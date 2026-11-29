```@meta
CurrentModule = BallArithmetic
```

# BallArithmetic

Documentation for [BallArithmetic](https://github.com/JuliaBallArithmetic/BallArithmetic.jl).

In this package we use the techniques first introduced in Ref. [Rump1999](@cite), following the
more recent work Ref. [RevolTheveny2013](@cite), to implement a rigorous matrix product in
midpoint-radius arithmetic.

This allows us to implement numerous algorithms developed by Rump, Miyajima, Ogita and
collaborators to obtain a posteriori guaranteed bounds.

## Installation

BallArithmetic requires Julia 1.12 or later. From the Julia REPL:

```julia
] add BallArithmetic
```

The changes of version 0.4.0, among them the move of the pseudospectra code to
[CertifiedPseudospectra.jl](https://github.com/JuliaBallArithmetic/CertifiedPseudospectra.jl), are
listed in [Changes in 0.4.0](@ref).

## The types

- [`Ball`](@ref)`{T, NT}`: a scalar ball, the set `{x : |x - c| ≤ r}` with centre `c` of type
  `NT`, real or complex, and radius `r` of type `T`.
- [`BallMatrix`](@ref)`{T, NT}`: a matrix of balls, stored as a matrix of centres and a separate
  matrix of radii, so that products can be formed by BLAS on the centres.
- [`BallVector`](@ref)`{T, NT}`: a vector of balls, stored in the same way.

## A first example

```@example quickstart
using BallArithmetic
using LinearAlgebra

# a ball matrix with radius zero
A = BallMatrix([1.0 2.0; 3.0 4.0])

# the same matrix with every diagonal entry widened by 0.01
A_uncertain = A + Ball(0.0, 0.01) * I

# discs whose union contains the eigenvalues of every matrix of the ball
result = rigorous_eigenvalues(A_uncertain)
result.eigenvalues
```

```@example quickstart
# an enclosure of the solution of A x = b
b = BallVector([1.0, 2.0])
x = krawczyk_linear_system(A, b)
iscertified(x), x.solution
```

When `iscertified(x)` is `true`, the solution of every system of the ball lies in `x.solution`;
[Whether a Result Is Proved](@ref) describes the flag that every result type carries.

## Rounding mode

The bounds are obtained with the IEEE 754 directed rounding modes, set by
`setrounding(T, RoundUp)` and `setrounding(T, RoundDown)`, and so they need a BLAS that respects
the rounding mode in every thread. By default OpenBLAS does not synchronise the floating-point
control and status register across its threads; the documentation of INTLAB,
[INTLAB for GNU Octave](https://www.tuhh.de/ti3/rump/intlab/Octave/INTLAB_for_GNU_Octave.shtml),
gives two remedies, OpenBLAS compiled with `CONSISTENT_FPCSR=1` or one computation thread. On
x86_64 the package loads an OpenBLAS built with that option (`OpenBLASConsistentFPCSR_jll`) and,
when it is loaded, checks one 1024 × 1024 product under `RoundUp` and `RoundDown` on all BLAS
threads; where the check fails, and on other architectures, where the option does not exist, it
sets the number of BLAS threads to one. The checks are documented on the
[NumericalTest](api/numericaltest.md) page.

## Sylvester equations

[`sylvester_miyajima_enclosure`](@ref) provides a componentwise enclosure for
solutions of the Sylvester equation following the fast verification method of
Ref. [Miyajima2013](@cite).  When the data originate from an upper
triangular Schur factor `T`, [`triangular_sylvester_miyajima_enclosure`](@ref)
extracts the blocks `T₁₁`, `T₁₂`, and `T₂₂`, solves the associated Sylvester
system `T₂₂' Y₂ - Y₂ T₁₁' = T₁₂'`, and returns the Miyajima enclosure for the
unknown block `Y₂`.

## `BallMatrix`

`BallMatrix` is the midpoint-radius companion of the scalar [`Ball`](@ref)
type.  The midpoint matrix stores the approximation we would normally
compute in floating-point arithmetic, whereas the radius matrix captures
all sources of uncertainty (input radii, floating-point error, subnormal
padding, …).  Every operation updates both components, so that the result
contains the result of the operation on every matrix of the input balls.

The constructors delegate to the underlying [`BallArray`](@ref), which checks
that the two arrays have the same axes and that the centres are of the
radius type or of its complex counterpart.

### Arithmetic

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
