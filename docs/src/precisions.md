```@meta
CurrentModule = BallArithmetic
```

# BigFloat and Other Precisions

The types are parametric in the radius type `T`, and their arithmetic accepts `BigFloat`
midpoints and radii, `BallMatrix{BigFloat}`; the products are then computed by Julia's generic
matrix product under the directed rounding modes of `BigFloat`, not by BLAS, at the precision set
by `setprecision(BigFloat, ...)`.

Where the precision is a choice of the routine rather than of the input:

- The verified decompositions take the arithmetic of the enclosure as their leading type
  argument, `BigFloat` (the default, at `precision_bits = 256`) or `Float64`, and the keyword
  `oracle` for the type in which the approximate factorisation is computed; see
  [The arithmetic](@ref) on the [Matrix Decompositions](decompositions.md) page.
- [`solve_sylvester_oracle`](@ref) solves in the precision of its data: by LAPACK for `Float64`
  and `ComplexF64`, and by `MatrixEquations.sylvc` for `BigFloat` and every other element type.
- [`refine_schur_decomposition`](@ref) refines a Float64 Schur pair to BigFloat, and
  [`rigorous_schur_bigfloat`](@ref) runs that refinement on the midpoint of a ball matrix; both
  return floating-point factors, not enclosures.
- [`svd_bigfloat`](@ref) computes the SVD of a `BigFloat` matrix with GenericLinearAlgebra.jl, in
  floating point.

Matrices of Arb balls (ArbNumerics.jl) convert to `BallMatrix{BigFloat}` or
`BallMatrix{Float64}`; see [Conversions](@ref) on the [Balls and Ball Matrices](balls.md) page.
