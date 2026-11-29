# Certified Matrix Decompositions

The decompositions below take a matrix with exact entries, real or complex, and return ball
matrices that contain the factors of a decomposition of that matrix, together with a flag that
says whether this was proved.

## Overview

| Decomposition | Function | What it returns |
|---------------|----------|-----------------|
| LU | [`verified_lu`](@ref) | enclosures of `L`, `U` with `A[p, q] = LU` |
| Cholesky | [`verified_cholesky`](@ref) | an enclosure of the upper triangular `G` with `A = G*G`; positive definiteness is proved, not assumed |
| QR | [`verified_qr`](@ref) | enclosures of `Q`, `R` with `A = QR` |
| Polar | [`verified_polar`](@ref) | enclosures of `Q`, `P` with `A = QP` (or `A = PQ`) |
| Takagi | [`verified_takagi`](@ref) | enclosures of `U` and of the diagonal of `Σ` with `A = UΣUᵀ`, for a complex symmetric `A` |
| SVD | [`verified_svd`](@ref) | enclosures of all singular values and of bases of the singular subspaces |

The first five follow [RumpOgita2024a](@cite), and `verified_svd` is [`verifysvdall`](@ref),
after [RumpLange2023](@cite), applied to a matrix with exact entries.

The Schur form is treated on the [Eigenvalues](eigenvalues.md) page.
[`refine_schur_decomposition`](@ref) refines a Float64 Schur pair to BigFloat by the iteration
of [BujanovicEtAl2023](@cite), and [`rigorous_schur_bigfloat`](@ref) runs that refinement on the
midpoint of a ball matrix; both return floating-point factors, not enclosures, and the defects of
the pair are bounded by [`ordschur_ball`](@ref) or [`compute_spectral_projector_schur`](@ref).
[`rigorous_block_schur`](@ref) returns a block form in the basis of a verified block
diagonalisation.

## What a result proves

Each routine returns a result struct ([`VerifiedLUResult`](@ref), [`VerifiedQRResult`](@ref),
[`VerifiedCholeskyResult`](@ref), [`VerifiedPolarResult`](@ref), [`VerifiedTakagiResult`](@ref))
with the enclosures of the factors, a boolean field `certified`, and `residual_norm`, an upper
bound of the relative residual `‖·‖_∞ / ‖A‖_∞` of the factorisation over all matrices in the
enclosures. [`VerifiedQRResult`](@ref) also carries `orthogonality_defect`, an upper bound of
`‖Q̃*Q̃ − I‖₂` over all `Q̃` in the enclosure of `Q`.

When `certified` is `true`, the statement in the docstring of the result type holds; when it is
`false`, the radii are infinite and nothing is proved. The flag is read with
[`iscertified`](@ref), whatever the type; see [Whether a Result Is Proved](@ref).
`verified_svd` returns a [`VerifySvdAllResult`](@ref), which carries no such flag: an enclosure
that could not be obtained has infinite radius.

## The arithmetic

The leading type argument is the arithmetic in which the enclosure is computed, `BigFloat` (the
default, at `precision_bits = 256`) or `Float64`. In BigFloat the factors are enclosed to about
that precision; in Float64 the radii are of the order of the rounding unit times the size of the
factors. `Float64` with a BigFloat input raises an `ArgumentError`.

The keyword `oracle` takes a floating-point type in which the approximate factorisation the
method starts from is computed; it has no part in the verification and only decides how small
the radii come out. BallArithmetic does not depend on any such type: to use `Double64` or a
`MultiFloat`, load DoubleFloats.jl or MultiFloats.jl first.

## Examples

```julia
using BallArithmetic
using LinearAlgebra

A = randn(100, 100) + 5I

# LU decomposition, in BigFloat at 256 bits
result_lu = verified_lu(A)
iscertified(result_lu)       # A[p, q] = L U with L in result_lu.L and U in result_lu.U
result_lu.residual_norm      # upper bound of ‖L̃Ũ − A[p, q]‖_∞ / ‖A‖_∞

# the same in Float64
result_lu64 = verified_lu(Float64, A)

# QR decomposition
result_qr = verified_qr(A)
result_qr.orthogonality_defect   # upper bound of ‖Q̃*Q̃ − I‖₂ over the enclosure of Q

# Cholesky factorisation
A_spd = A'A + 100I
result_chol = verified_cholesky(A_spd)   # A_spd = G*G with G in result_chol.G

# Polar decomposition A = QP
result_polar = verified_polar(A)

# Takagi factorisation A = U Σ Uᵀ of a complex symmetric matrix
Ac = complex(A)
A_symm = Ac + transpose(Ac)
result_takagi = verified_takagi(A_symm)

# singular values and singular subspaces
result_svd = verified_svd(A)             # a VerifySvdAllResult
```

With DoubleFloats.jl installed, the starting factorisation can be computed in `Double64`:

```julia
using DoubleFloats
result_d64 = verified_lu(A; oracle = Double64)
```

## Schur Complement Bounds

For a matrix `G` split into blocks after its first `m` rows and columns,
[`oishi_2023_sigma_min_bound`](@ref) bounds the smallest singular value from below by the method
of [Oishi2023](@cite), and [`rump_oishi_2024_sigma_min_bound`](@ref) by the improved bound of
[RumpOishi2024](@cite), which drops some of the assumptions of the former:

```julia
using BallArithmetic

k, n = 0.9, 50
G = BallMatrix([i == j ? Float64(i) : k^abs(i - j) for i in 1:n, j in 1:n])
result = rump_oishi_2024_sigma_min_bound(G, 10)
iscertified(result), result.sigma_min_lower
```

[`rump_oishi_2024_optimal_block_size`](@ref) and [`oishi_2023_optimal_block_size`](@ref) search
for the block size `m`. These routines are documented with the norm bounds, under
[API - Norm Bounds and Matrix Classes](api/normbounds.md).
