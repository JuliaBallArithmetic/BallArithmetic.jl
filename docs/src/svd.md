# Singular Value Decomposition

This page documents verified SVD computation and related tools. Every enclosure holds for every
matrix of the ball.

## All singular values and singular subspaces

[`verifysvdall`](@ref) takes a `BallMatrix` and returns a [`VerifySvdAllResult`](@ref) with
enclosures of all the singular values of every matrix of the ball and of bases of the left and
right singular subspaces, clusters of close singular values being enclosed together, by the
method of [RumpLange2023](@cite). [`verified_svd`](@ref) applies it to a matrix with exact
entries, `Float64` or `BigFloat`, real or complex, computed in the arithmetic given as its
leading argument (BigFloat by default).

```julia
using BallArithmetic

A = randn(30, 20)
r = verifysvdall(BallMatrix(A))       # A as a ball matrix of radius zero
r.values                              # balls holding the 20 singular values
s = verified_svd(Float64, A)          # the same result type, for the exact matrix A
```

## One ball per singular value

[`svdbox`](@ref) returns verified enclosures of all the singular values, one ball each, by the
theorem chosen with `method` (by default Theorem 10 of [Miyajima2014](@cite), widened by a bound
of `‖rad(A)‖₂` for a matrix with radii), with no claim on the singular subspaces. [`rigorous_svd`](@ref) certifies the midpoint SVD by Theorem 3.1 of
[Rump2011](@cite) and, optionally, applies [`schur_gershgorin_enclosure`](@ref) to `Σ'Σ`; it
returns a [`RigorousSVDResult`](@ref).

## Adaptive precision

[`adaptive_ogita_svd`](@ref) computes the enclosures of [`rigorous_svd`](@ref) and, while their
radii exceed a tolerance, refines the SVD of the midpoint by the method of
[OgitaAishima2020](@cite) at doubled precision; the enclosures are widened by a bound of
`‖rad(A)‖₂`, so that they hold for every matrix of the ball. [`ogita_svd_refine`](@ref) is one
refinement, in floating point.

- [`OgitaSVDRefinementResult`](@ref) - Result type for refinement
- [`AdaptiveSVDResult`](@ref) - Result type for adaptive SVD

The bounds of the spectral norm, [`upper_bound_L2_opnorm`](@ref) and
[`collatz_upper_bound_L2_opnorm`](@ref) among them, are on the [Norm Bounds](norms.md) page.
