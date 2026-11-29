```@meta
CurrentModule = BallArithmetic
```

# Norm Bounds

Upper bounds of the entrywise, ℓ¹, ℓ^∞, spectral and Frobenius norms of a ball matrix, valid for
every matrix of the ball, are given by [`upper_bound_norm`](@ref),
[`upper_bound_L1_opnorm`](@ref), [`upper_bound_L_inf_opnorm`](@ref),
[`upper_bound_L2_opnorm`](@ref) and [`upper_bound_frobenius`](@ref); the norms of the inverse of a
triangular matrix are bounded without forming the inverse; and the Schur complement bounds of
[Oishi2023](@cite) and [RumpOishi2024](@cite) give lower bounds of the smallest singular value.
The docstrings are on the [Norm Bounds and Matrix Classes](api/normbounds.md) page.

## The L2 operator norm: what each bound costs

The package offers four routes to an upper bound of `‖A‖₂`, and they differ in cost:

| Method | Complexity | What it bounds the norm by |
|--------|------------|----------------------------|
| `svd_bound_L2_opnorm` | O(n³) | the largest singular value of a verified factorisation, rounded up |
| `collatz_upper_bound_L2_opnorm` | O(k·n²) | the Collatz-Wielandt bound after `k` iterations on \|A\|ᵀ\|A\| |
| `sqrt(‖·‖₁·‖·‖∞)` | O(n²) | `‖A‖₂ ≤ √(‖A‖₁·‖A‖_∞)` |
| `upper_bound_L2_opnorm` | O(k·n²) | the least of the cheap bounds, and of the singular value bound when asked for it |

The first is the tightest for a general matrix, since the other three bound the spectral norm
through quantities that do not attain it; how much tighter is a property of the matrix.

## Lower bounds of the smallest singular value

[`oishi_2023_sigma_min_bound`](@ref) and [`rump_oishi_2024_sigma_min_bound`](@ref) split the matrix
into blocks and bound `σ_min` from below through its Schur complement.

### What Rump and Oishi (2024) change

1. **Removes conditions 1 & 2**: No longer requires `‖A⁻¹B‖ < 1` and `‖CA⁻¹‖ < 1`.
   Only condition 3 (`‖Dd⁻¹(Df - CA⁻¹B)‖ < 1`) is needed.

2. **Uses exact ψ(N) formula**: Instead of `1/(1-‖N‖)`, uses
   `ψ(μ) = √(1 + 2αμ√(1-α²) + α²μ²)` which is tighter and works for any `μ ≥ 0`.

3. **Fast γ bound** (optional): Uses `π(N) = √(‖N‖₁·‖N‖∞)` to quickly check
   if the method will succeed, avoiding expensive matrix products and reducing
   complexity from O((n-m)²m) to O((n-m)m²).

### An example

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

