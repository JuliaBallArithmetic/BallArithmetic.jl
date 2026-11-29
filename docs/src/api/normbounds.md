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
svd_bound_L2_opnorm
BallArithmetic.svd_bound_L2_opnorm_inverse
triangular_inverse_two_norm_bound
rump_oishi_2024_triangular_bound
BallArithmetic.upper_abs
```

### The L2 Operator Norm: What Each Bound Costs

The package offers four routes to an upper bound of `‖A‖₂`, and they differ in cost:

| Method | Complexity | What it bounds the norm by |
|--------|------------|----------------------------|
| `svd_bound_L2_opnorm` | O(n³) | the largest singular value of a verified factorisation, rounded up |
| `collatz_upper_bound_L2_opnorm` | O(k·n²) | the Collatz-Wielandt bound after `k` iterations on \|A\|ᵀ\|A\| |
| `sqrt(‖·‖₁·‖·‖∞)` | O(n²) | `‖A‖₂ ≤ √(‖A‖₁·‖A‖_∞)` |
| `upper_bound_L2_opnorm` | O(k·n²) | the least of the cheap bounds, and of the singular value bound when asked for it |

The first is the tightest for a general matrix, since the other three bound the spectral norm
through quantities that do not attain it. How much tighter is a property of the matrix, and this
page carried a table of overestimation percentages per matrix type, together with a block of
benchmark figures, which nothing in the package measures; both were removed on 2026-11-08
rather than left for a reader to rely on. The same claims were in the docstring of
`svd_bound_L2_opnorm` and went with them.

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

### Key Improvements over Oishi 2023

1. **Removes conditions 1 & 2**: No longer requires `‖A⁻¹B‖ < 1` and `‖CA⁻¹‖ < 1`.
   Only condition 3 (`‖Dd⁻¹(Df - CA⁻¹B)‖ < 1`) is needed.

2. **Uses exact ψ(N) formula**: Instead of `1/(1-‖N‖)`, uses
   `ψ(μ) = √(1 + 2αμ√(1-α²) + α²μ²)` which is tighter and works for any `μ ≥ 0`.

3. **Fast γ bound** (optional): Uses `π(N) = √(‖N‖₁·‖N‖∞)` to quickly check
   if the method will succeed, avoiding expensive matrix products and reducing
   complexity from O((n-m)²m) to O((n-m)m²).

### Example

```julia
using BallArithmetic, LinearAlgebra

# Create a diagonally dominant matrix (Example 3 from paper)
k, n = 0.9, 50
G_mid = [i == j ? Float64(i) : k^abs(i-j) for i in 1:n, j in 1:n]
G = BallMatrix(G_mid, zeros(n, n))

# Compute bounds with optimal block size
best_m, result = rump_oishi_2024_optimal_block_size(G; max_m=30)

if result.certified
    println("σ_min(G) ≥ ", result.sigma_min_lower)
    println("‖G⁻¹‖ ≤ ", result.G_inv_upper)
    println("Optimal block size: m = ", best_m)
    println("Used fast γ bound: ", result.used_fast_gamma)
end
```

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
```

## The Rounding Mode of the Array Operations

The test that the sums of matrices respect the rounding mode,
[`BallArithmetic.NumericalTest.array_rounding_test`](@ref), is on the
[NumericalTest](numericaltest.md) page.
