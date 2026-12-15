# API - Norm Bounds and Matrix Classes

The rigorous norm and singular value bounds, and the tests that classify a matrix.

This page holds the bounds on the entrywise, ℓ¹, ℓ^∞, spectral and Frobenius norms of a whole ball matrix and on
the matrix of entrywise moduli they are computed from, `upper_abs`; the bounds for the norm of an
inverse and of a resolvent; the Schur complement bounds of Oishi and of Rump and Oishi on the
smallest singular value, with their steps; and the two matrices the M-matrix and H-matrix tests
are built from.

## Norm Bounds

```@docs
upper_bound_norm
upper_bound_L1_opnorm
upper_bound_L2_opnorm
upper_bound_L_inf_opnorm
collatz_upper_bound_L2_opnorm
definiteness_bound_L2_opnorm
svd_bound_L2_opnorm
BallArithmetic.svd_bound_L2_opnorm_inverse
triangular_inverse_two_norm_bound
henrici_inverse_two_norm_bound
rump_oishi_2024_triangular_bound
BallArithmetic.upper_abs
```

What each of the L2 bounds costs is compared on the [Norm Bounds](../norms.md) page.

## The Frobenius Norm

```@docs
upper_bound_frobenius
```

## The Inverse of a Triangular Matrix

Operator norms of `U⁻¹`, bounded by a recursion on the entries of `U` and without forming the
inverse.

```@docs
triangular_inverse_inf_norm_bound
triangular_inverse_one_norm_bound
```

## The Resolvent

```@docs
BallArithmetic.svd_bound_L2_resolvent
```

## A Block Triangular Similarity

```@docs
similarity_condition_number
```

## The Rounding of an Inner Product

The constant `γ_n` of an inner product, [`gamma_bound`](@ref), is on the
[Arithmetic & Rounding](arithmetic.md) page, beside the error-free transformations.

## Oishi 2023 Schur Complement Bounds

Lower bounds on minimum singular values using the Schur complement method
of [Oishi2023](@cite).

```@docs
Oishi2023Result
oishi_2023_sigma_min_bound
oishi_2023_optimal_block_size
```

## Rump-Oishi 2024 Improved Schur Complement Bounds

Improved bounds from [RumpOishi2024](@cite).

How these bounds differ from those of Oishi (2023), with an example, is on the
[Norm Bounds](../norms.md) page.

### API Reference

```@docs
RumpOishi2024Result
rump_oishi_2024_sigma_min_bound
rump_oishi_2024_optimal_block_size
psi_schur_factor
psi_squared
pi_norm
```

## Steps of the Schur Complement Bounds

The quantities that `oishi_2023_sigma_min_bound` and `rump_oishi_2024_sigma_min_bound` form from
the blocks of `G`, each reached through those routines rather than called directly.

```@docs
BallArithmetic._fast_gamma_bound
BallArithmetic._inverse_diagonal_norm
BallArithmetic._diagonal_scale_left
BallArithmetic._solve_ball_system
BallArithmetic._solve_ball_system_transpose
```

## Matrix Classes

The two matrices read by `BallArithmetic.is_M_matrix` and `BallArithmetic.is_H_matrix`.

```@docs
BallArithmetic.off_diagonal_abs
BallArithmetic.diagonal_abs_lower_bound
is_positive_definite
```

## The Rounding Mode of the Array Operations

The test that the sums of matrices respect the rounding mode,
[`BallArithmetic.NumericalTest.array_rounding_test`](@ref), is on the
[NumericalTest](numericaltest.md) page.
