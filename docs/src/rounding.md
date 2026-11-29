```@meta
CurrentModule = BallArithmetic
```

# Rounding and What Is Proved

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

The scalar operations with directed rounding (`add_up`, `mul_down`, `sqrt_up`, …), the
error-free transformations and the rounding constants are on the
[Arithmetic and Rounding](api/arithmetic.md) page.

## The certified flag

Every result type whose computation can fail to prove what it claims carries one boolean field,
`certified`. [`iscertified`](@ref) reads it whatever the type. When it is `true`, the statement in
the docstring of the result type holds; when it is `false`, nothing is proved.

```@example certified
using BallArithmetic
A = BallMatrix([1.0 2.0; 3.0 4.0])
x = krawczyk_linear_system(A, BallVector([1.0, 2.0]))
iscertified(x)
```
