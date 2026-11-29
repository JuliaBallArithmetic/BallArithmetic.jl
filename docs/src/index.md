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

A ball matrix stands for the set of all matrices whose entries lie in its balls, and the
arithmetic of the package returns balls that contain the exact result for every matrix of that
set (the comparisons, which compare midpoints, are the exception); a routine that can fail to
prove what it claims says whether it did, through the flag described in
[Rounding and What Is Proved](rounding.md).

## Installation

BallArithmetic requires Julia 1.12 or later. From the Julia REPL:

```julia
] add BallArithmetic
```

The changes of each version, among them the move of the pseudospectra code to
[CertifiedPseudospectra.jl](https://github.com/JuliaBallArithmetic/CertifiedPseudospectra.jl) in
0.4.0, are listed in [Changes](changes.md).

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

When `iscertified(x)` is `true`, the solution of every system of the ball lies in `x.solution`.

## The manual

- [Balls and Ball Matrices](balls.md): the types, their constructors and conversions, and the
  arithmetic.
- [Rounding and What Is Proved](rounding.md): the rounding modes the bounds rest on, the check
  made when the package is loaded, and the `certified` flag of the result types.
- [Norm Bounds](norms.md): upper bounds of matrix norms and lower bounds of the smallest singular
  value.
- [Linear Systems](linearsystems.md), including Sylvester equations.
- [Matrix Decompositions](decompositions.md), [Eigenvalues](eigenvalues.md),
  [SVD](svd.md) and the [Discrete Fourier Transform](fft.md).
- [BigFloat and Other Precisions](precisions.md).
- The API reference, page by page in the same order, with every docstring of the package.
