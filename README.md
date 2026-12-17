# BallArithmetic.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaBallArithmetic.github.io/BallArithmetic.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaBallArithmetic.github.io/BallArithmetic.jl/dev/)
[![Build Status](https://github.com/JuliaBallArithmetic/BallArithmetic.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaBallArithmetic/BallArithmetic.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaBallArithmetic/BallArithmetic.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaBallArithmetic/BallArithmetic.jl)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19748846.svg)](https://doi.org/10.5281/zenodo.19748846)

A Julia package for **rigorous numerical linear algebra** using midpoint-radius (ball) arithmetic.

## Overview

Ball Arithmetic represents real and complex numbers as balls: a center `c` and radius `r` defining the set `{x : |x - c| ≤ r}`. All arithmetic operations are implemented to guarantee that the result contains the true mathematical result, accounting for floating-point rounding errors.

This package focuses on **verified numerical linear algebra**, implementing algorithms from the research of Rump, Miyajima, Ogita, Oishi, and collaborators to provide a posteriori guaranteed error bounds for matrix computations.

## Installation

BallArithmetic requires Julia 1.12 or later. From the Julia REPL:

```julia
] add BallArithmetic
```

### Related Packages

- [IntervalArithmetic.jl](https://github.com/JuliaIntervals/IntervalArithmetic.jl) - Interval arithmetic with inf-sup representation
- [ArbNumerics.jl](https://github.com/JeffreySarnoff/ArbNumerics.jl) - Wraps the [Arb](https://arblib.org/) library for arbitrary-precision ball arithmetic
- [CertifiedPseudospectra.jl](https://github.com/JuliaBallArithmetic/CertifiedPseudospectra.jl) - Certified pseudospectra and resolvent bounds, built on BallArithmetic; it holds `CertifScripts` and the code that left this package in version 0.4.0

## Features

### Core Types

- **`Ball{T, NT}`** - Scalar ball with center of type `NT` (real or complex) and radius of type `T`
- **`BallMatrix{T, NT}`** - Matrix of balls stored as separate center and radius matrices for efficient BLAS operations
- **`BallVector{T, NT}`** - Vector of balls with the same storage strategy

### Rigorous Matrix Arithmetic

Matrix products are computed using rounding-mode-controlled algorithms following [Rump 1999](https://link.springer.com/article/10.1023/A:1022374804152):

- **MMul3, MMul4, MMul5** - Different precision/speed tradeoffs for matrix multiplication
- **Oishi product** - Rounding-controlled complex matrix multiplication (`oishi_MMul`)
- Supports both `Float64` and `BigFloat` precision

### Verified Eigenvalue Enclosures

Multiple algorithms for computing rigorous eigenvalue bounds:

| Routine | Reference | What it returns |
|---------|-----------|-----------------|
| `rigorous_eigenvalues`, `evbox` | Miyajima (2010), Theorem 1 | Discs with one common radius whose union contains the eigenvalues of every matrix of the ball |
| `rigorous_generalized_eigenvalues`, `gevbox`, `miyajima_gev_enclosure` | Miyajima (2010), Theorem 1 | The same for the pencil `Ax = λBx` |
| `verifyeigall` | Rump (2022); Miyajima (2014) for a pencil | Discs with the number of eigenvalues each holds, and enclosures of bases of the invariant subspaces |
| `verify_generalized_eigenpairs` | Miyajima, Ogita, Rump and Oishi (2010) | Error bounds for all the eigenpairs of a symmetric definite pencil |
| `certify_eigenpairs` | a contraction argument, stated in the docstring | Enclosure of each eigenpair |
| `verifysvdall` | Rump and Lange (2023) | Enclosures of all singular values and of bases of the singular subspaces |

A ball matrix with positive radii is an open set of matrices, so the enclosures of its
eigenvalues are discs of the complex plane; real intervals are returned for a point matrix that
is `Hermitian`, or real `Symmetric`, by its type.

Features include:
- Standard eigenvalue problem (Ax = λx)
- Generalized eigenvalue problem (Ax = λBx)
- Schur decomposition refinement
- Spectral projector computation

### Verified SVD and Norm Bounds

- **`rigorous_svd`** - Verified singular value decomposition
- **`adaptive_ogita_svd`** - Adaptive precision SVD following Ogita et al.
- **`schur_gershgorin_enclosure`** - Block Gershgorin spectral enclosure in the Schur basis
- **Operator norm bounds**: L1, L2, L∞ norms with rigorous error control
- **Collatz iteration** with underflow protection

### Linear System Solvers

- **Krawczyk method** - Interval Newton for verified solutions
- **HBR method** - Hansen-Bliek-Rohn enclosure
- **Gaussian elimination** with interval pivoting
- **Backward substitution** for triangular systems
- **Sylvester equation solvers** following Miyajima 2013
- Overdetermined system support

### Additional Features

- **Pseudospectra**: moved to [CertifiedPseudospectra.jl](https://github.com/JuliaBallArithmetic/CertifiedPseudospectra.jl), together with `CertifScripts` and its Distributed extension
- **Matrix regularity verification**
- **Determinant enclosures**
- **M-matrix classification**

## Quick Start

```julia
using BallArithmetic
using LinearAlgebra

# Create a ball matrix
A = BallMatrix([1.0 2.0; 3.0 4.0])

# Add uncertainty
A_uncertain = A + Ball(0.0, 0.01) * I

# Discs whose union contains the eigenvalues of every matrix of the ball
result = rigorous_eigenvalues(A_uncertain)
println("Eigenvalue enclosures: ", result.eigenvalues)

# Solve a linear system with verification
b = BallVector([1.0, 2.0])
x = krawczyk_linear_system(A, b)
x.certified        # the solution of every system of the ball lies in x.solution
```

## Precision Support

The library supports multiple floating-point types:

```julia
# Float64 (default)
A = BallMatrix([1.0 2.0; 3.0 4.0])

# BigFloat for extended precision
setprecision(BigFloat, 256) do
    A_big = BallMatrix(BigFloat[1 2; 3 4])
    # Operations maintain BigFloat precision
end
```

## Package Extensions

BallArithmetic provides optional extensions that are automatically loaded when the corresponding packages are available:

### IntervalArithmetic.jl Extension

Seamless conversion between `IntervalArithmetic.Interval` and `Ball` types:

```julia
using BallArithmetic, IntervalArithmetic

# Convert Interval to Ball
iv = interval(1.0, 2.0)
b = Ball(iv)

# Convert matrices
A_interval = [interval(1.0, 1.1) interval(2.0, 2.1); interval(3.0, 3.1) interval(4.0, 4.1)]
A_ball = BallMatrix(A_interval)

# Convert Ball back to Interval
iv_back = interval(b)
```

### ArbNumerics.jl Extension

Convert matrices of `ArbReal` and `ArbComplex` to ball matrices whose balls contain the Arb balls: `BallMatrix(A)` gives a `BallMatrix{BigFloat}` with the Arb radii, and `BallMatrix(Float64, A)` a `BallMatrix{Float64}` whose radii also hold the rounding of the midpoints to Float64:

```julia
using BallArithmetic, ArbNumerics

# High-precision Arb computation
setprecision(ArbReal, 256)
A_arb = [ArbReal("1.1") ArbReal("2.2"); ArbReal("3.3") ArbReal("4.4")]

A_ball = BallMatrix(A_arb)             # BigFloat midpoints and radii
A_ball64 = BallMatrix(Float64, A_arb)   # Float64, the rounding of the midpoints in the radii
```

### Discrete Fourier transform, and the FFTW.jl extension

`ball_fft` is in the package and needs no extension. It computes the transform of the midpoints
by the radix-2 algorithm of Brisebarre, Muller and Picot (ARITH 2023), for sizes that are powers
of two, and its radii are the a priori bound that paper proves for that algorithm.

```julia
using BallArithmetic

v = BallVector(randn(ComplexF64, 1024), fill(1e-12, 1024))
y = ball_fft(v)            # every transform of a vector in v is in y
```

A transform needs the roots of unity of its size, rounded to nearest, which is what the proof of
the bound assumes. They are computed once per size and kept for the rest of the session; the first octant is evaluated in `BigFloat` with 64 guard bits and rounded once, and the
rest of the half-circle follows from a swap of the two parts and a change of sign, both exact. A
plan, from `plan_ball_fft`, holds the table and the rounding constant of one size, and transforms
vectors of that length only.

```julia
p = plan_ball_fft(1024)             # the table of the roots of unity of order 1024
y = ball_fft(v, p)                  # as ball_fft(v), with that table
```

With FFTW.jl loaded, `fft(v)` on a ball vector or matrix is `ball_fft(v)`, and a second method
takes the midpoint from FFTW:

```julia
using BallArithmetic, FFTW

y = fft(v)                                         # the same as ball_fft(v)
z = fft(v; method = :brisebarreetal2023fftw)       # midpoint by FFTW, the same radius
```

**The second method is not a verified enclosure.** The bound is proved for the radix-2 algorithm
with correctly rounded roots of unity, and FFTW uses other algorithms. We are auditing the FFTW
source to find which bound holds for what it computes; that work is in progress and not
published. Until it is, the radius of this method is a hypothesis, and results that must be
rigorous should use `ball_fft`.

## Implementation Notes

### Rounding Mode Control

The library uses IEEE 754 directed rounding modes via `setrounding(T, RoundUp)` and `setrounding(T, RoundDown)` to obtain rigorous bounds. This requires a BLAS that respects the rounding mode in every thread. By default OpenBLAS does not synchronise the floating-point control and status register across its threads; the documentation of INTLAB, [INTLAB for GNU Octave](https://www.tuhh.de/ti3/rump/intlab/Octave/INTLAB_for_GNU_Octave.shtml), gives two remedies, OpenBLAS compiled with `CONSISTENT_FPCSR=1` or one computation thread. On x86_64 the package loads an OpenBLAS built with that option (`OpenBLASConsistentFPCSR_jll`) and, when it is loaded, checks one 1024 × 1024 product under `RoundUp` and `RoundDown` on all BLAS threads; where the check fails, and on other architectures, where the option does not exist, it sets the number of BLAS threads to one.

## References

Key papers implemented in this package:

- Rump, S.M. (1999). "Fast and Parallel Interval Arithmetic". *BIT Numerical Mathematics* 39(3), 534-554.
- Miyajima, S. (2010). "Fast enclosure for all eigenvalues in generalized eigenvalue problems". *Journal of Computational and Applied Mathematics* 233(11), 2994-3004.
- Miyajima, S. (2013). "Fast enclosure for solutions of Sylvester equations". *Linear Algebra and its Applications* 439(4), 856-878.
- Rump, S.M. (2022). "Verified Error Bounds for All Eigenvalues and Eigenvectors of a Matrix". *SIAM Journal on Matrix Analysis and Applications* 43(4), 1736-1754.
- Rump, S.M., Lange, M. (2023). "Fast computation of error bounds for all eigenpairs of a Hermitian and all singular pairs of a rectangular matrix with emphasis on eigen- and singular value clusters". *Journal of Computational and Applied Mathematics* 434, 115332.
- Rump, S.M., Oishi, S. (2024). "A note on Oishi's lower bound for the smallest singular value of linearized Galerkin equations". *Japan Journal of Industrial and Applied Mathematics* 41(2), 1097-1104.
- Rump, S.M., Ogita, T. (2024). "Verified Error Bounds for Matrix Decompositions". *SIAM Journal on Matrix Analysis and Applications* 45(4), 2155-2183.

See the [documentation](https://JuliaBallArithmetic.github.io/BallArithmetic.jl/stable/) for the complete reference list.

## Contributing

Contributions are welcome! Please open issues for bugs or feature requests on the [GitHub repository](https://github.com/JuliaBallArithmetic/BallArithmetic.jl).

## License

This package is licensed under the MIT License.

## How to cite

If you use BallArithmetic.jl, please cite it (`CITATION.cff` has the same information). The DOI 10.5281/zenodo.19748846 is the Zenodo concept DOI, which resolves to the latest archived version; version 0.4.2 is archived as 10.5281/zenodo.25332503. The routines that implement a published algorithm name it in their docstrings; please cite that paper too.

```bibtex
@software{BallArithmetic.jl,
  author  = {Ferranti, Luca and Nisoli, Isaia},
  title   = {{BallArithmetic.jl}},
  url     = {https://github.com/JuliaBallArithmetic/BallArithmetic.jl},
  version = {0.4.2},
  doi     = {10.5281/zenodo.19748846},
  year    = {2026}
}
```
