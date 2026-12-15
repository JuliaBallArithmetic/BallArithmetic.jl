# Two-limb ball matrices

`TwoLimbBallMatrix(hi, lo, r)` stores the centre of a ball matrix as an unevaluated sum of two
floating-point matrices and its radius as one, so that the centre carries about twice the
precision of a `BallMatrix`. It stands for the real matrices `X` with `|X - (hi + lo)| <= r`
entrywise, `hi + lo` the exact sum; the limbs need not be normalised. A non-finite limb or
radius makes the entries it reaches have radius `Inf`.

Everything below is in rounding to nearest; the rounding mode is never changed.

## Entrywise operations

`A + B` and `A - B` add the four limbs of an entry by `two_sum`s into two limbs: with
`x1 + y1 = s + e`, `x2 + y2 = t + f1`, `e + t = v + f2` and `s + v = h + l`, each a `two_sum`,
the sum is exactly `h + l + f1 + f2`, and the radius is `rA + rB + |f1| + |f2|`, added upward.

`x * A` for a floating-point `x` forms `x hi` and `x lo` by `two_product`, adds the four results
as above, and charges `|x| r`, the two `two_sum` errors and `2 eta` for each `two_product`, whose
error is at most `2 eta` in the underflow range (see the docstring of `*`).

`convert(BallMatrix, A)` gives the one-limb enclosure: centre `fl(hi + lo)`, radius `r` plus the
exact error of that sum.

## The product

`A * B` (`twolimb_mul`) is computed by the two-limb GEMM kernel `twolimb_gemm` of
ExpansionBalls.jl, through the package extension `ExpansionBallsExt`, so it needs
`using ExpansionBalls`. GEMM kernels live outside this package: BallArithmetic is the certified
linear algebra built on them. The kernel uses Algorithm 7 of [LangeRump2026](@cite) for the
centres, with every hypothesis it relies on checked on the computed numbers, and an upper bound
of a product of non-negative matrices in rounding to nearest for the input radii; the
statements and their proofs are on the page "Two-limb GEMM kernel" of the ExpansionBalls.jl
documentation (`docs/src/twolimb_gemm.md` there).
