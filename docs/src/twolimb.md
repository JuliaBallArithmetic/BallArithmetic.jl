# Two-limb ball matrices

A two-limb ball matrix stores its centre as an unevaluated sum of two `Float64` matrices and
its radius as one, so that the centre carries about twice the precision of a `BallMatrix`.
This page states how the product of two of them is computed and why the radius it returns
encloses the product. Everything is in rounding to nearest; the rounding mode is never
changed.

Notation: `u = 2^-53`, `eta = 2^-1074`, `p = 53`; `|M|`, `max` over a row or a column, and
inequalities between matrices are entrywise.

## The object

`(A1, A2, rA)`, three `m x n` matrices with `rA >= 0`, stands for the matrices `X` with
`|X - (A1 + A2)| <= rA`; `cA = A1 + A2` is the exact sum and the limbs need not be
normalised. A non-finite value in a row of `A` (or a column of `B`) gives radius `Inf` to the
entries of the product it reaches.

For `X` in `A` and `Y` in `B`, `XY - cA cB = (X - cA) Y + cA (Y - cB)`, so the product is
returned as `(C1, C2, rC)` with

    rC >= |cA cB - (C1 + C2)| + Ein,     Ein := rA (|cB| + rB) + |cA| rB.

## The centre: Algorithm 7 of [LangeRump2026](@cite)

The point product `cA cB` is computed by the splitting scheme already used for `Float64`
matrices (`_lange_rump_two_terms`, the paper's Algorithms 1 to 5 and equation (27)), with
the splitting of each factor replaced by the paper's Algorithm 7, which splits an
unevaluated sum. For two summands and `k` splitting points `mu(1) > ... > mu(k)` of the rows
of `A` it reads: at each level, renormalise `(A1, A2) <- Fast2Sum(A1, A2)`; if no point is
left, return `A1` as the remainder; otherwise split `A1` at the next point by Algorithm Split,
`(A^(i), A1) <- Split(A1, mu(i))`, and continue with `(A1, A2)`. The columns of `B` are split
in the same way at `nu(1) > ... > nu(k)`.

The paper states the algorithm and, for its application, a bound on the parts without proof
(the display after its line 1327), and leaves the conditions for exact products "to be
adapted accordingly". The implementation does not rely on that bound; it checks the
hypothesis of every lemma it uses on the numbers it computes, and falls back (below) where
one fails.

1. **Renormalisation.** `Fast2Sum(a, b)` is error-free only under a condition on `a` and
   `b`. The implementation computes `TwoSum(a, b)`, which is error-free for all finite `a`,
   `b` and returns the same pair whenever `Fast2Sum` is error-free; so the output is
   Algorithm 7's wherever its step is valid, and the identity `A1 + A2 = s + e` holds in
   every case.
2. **Split.** By Lemma 2 and Corollary 3 of the paper, `Split(a, mu)` with
   `t_mu = fl((2^p - 2^(p-2)) mu)` returns a splitting of `a` at `mu` (Definition 1:
   `a = a' + a''`, `a'` an integer multiple of `mu`, `|a''| <= mu/2`) when
   `mu >= 2^(2-p) |a|`. This is checked for every row before each call.
3. **Exact products.** The slices are multiples of their points by step 2. Lemma 4 of the
   paper, with `lambda = 1`, gives `fl(a'^T b') = a'^T b'` in any order of evaluation when
   `mu nu` is a floating-point number and `||a'||_2 ||b'||_2 <= 2^p mu nu`. Both are checked
   for every pair `(i, j)` of slices and every row of `A^(i)` and column of `B^(j)`, the norms
   bounded above as in `_lr_split_k`.

The points are those of (25) with `q_a = fl(sqrt(2^p))`, `q_b = fl((1 - u) 2^p / q_a)`,
computed from an upper bound of the row norms of `|A1| + |A2|` (columns of `|B1| + |B2|`);
the checks above, not the choice of points, carry the proof.

**What the splitting leaves.** Write `SA = sum_i A^(i)` and let `R1A` be the matrix returned
at the bottom of the recursion and `R2A` the second summand left there, so that
`cA = SA + R1A + R2A` exactly (each step is error-free by 1 and 2); the same for `B`. Then

    cA cB = sum_{i,j<=k} A^(i) B^(j) + SA (R1B + R2B) + (R1A + R2A) cB.

**Evaluation.** As in the paper's display after its line 1307,

    C ~ sum_{i,j<=k} A^(i) B^(j) + fl(Ah R1B) + fl(R1A Bh),    Ah = fl(SA), Bh = fl(SB),

where `Ah` is formed by `TwoSum` over the slices, so that `SA = Ah + dA` with `|dA|`
bounded by the sum of the `TwoSum` errors; the same for `Bh`, `dB`. The `k^2 + 2` matrices
are summed into two terms `(C1, C2)` by the cascade of `TwoSum`s already used
(`_lr_cascade!`), whose errors are bounded as there.

**Error of the centre.** Subtracting,

    cA cB - sum_{i,j} A^(i) B^(j) - fl(Ah R1B) - fl(R1A Bh)
      = [Ah R1B - fl(Ah R1B)] + dA R1B + SA R2B
        + [R1A Bh - fl(R1A Bh)] + R1A (cB - Bh) + R2A cB,

with `cB - Bh = dB + R1B + R2B` and `|SA| <= |Ah| + |dA|`. The two bracketed roundings are
bounded by `gamma_n |X||Y|` [Higham2002](@cite) (Section 3.1; any order of evaluation, no
Strassen-type method) plus an underflow term `2 n eta`, as in `_lange_rump_two_terms`. Every
product of absolute values is bounded by a rank-one matrix, the one-norm of a row of the left
factor times the largest entry of a column of the right factor (or the converse), as in
`_lange_rump_two_terms`. With the cascade error this gives `Ectr >= |cA cB - (C1 + C2)|`.

## The input-radius term

`Ein <= [rA  Ahat] [Bhat + rB ; rB]`, `Ahat >= |A1| + |A2|` and `Bhat >= |B1| + |B2|`
rounded upward: one product `P` of non-negative matrices, of inner size `N = 2n`, bounded by
the following lemma, which needs no check for underflow.

**Lemma.** Let `x, y` be non-negative floating-point vectors of length `N` with `N u < 1`,
and `P` the result of evaluating `x^T y` in rounding to nearest in any order, with or
without fused multiply-adds. Then `x^T y <= (P + N eta)/(1 - N u)`.

*Proof.* For every real `z >= 0`, `|fl(z) - z| <= u fl(z) + eta/2`, so
`fl(z) >= (1 - u) z - eta/2`. The evaluation is a tree whose leaves are the products
`x_j y_j` and whose internal nodes are roundings of a product, of a sum of two node values,
or of `x_j y_j + v` (fused); each leaf passes through at most `N` roundings on its way to the
root, and there are at most `2N - 1` roundings. By induction on the tree, each node value is
at least `(1 - u)^d` times the exact value of its subtree, `d` the largest number of
roundings on a path below it, minus `eta/2` for each rounding in the subtree, since the
factors `(1 - u)` applied to those `eta/2` are at most 1. Hence
`P >= (1 - u)^N x^T y - N eta`, and `(1 - u)^N >= 1 - N u` by Bernoulli's inequality.

This is the argument behind `gamma_N` [Higham2002](@cite) with the underflow term written
out. It is used in place of the bound with `ufp` of Rump (BIT 2012, Theorem 4.3), which
assumes recursive summation of the products and of their absolute values in the same order,
which a BLAS product does not promise.

## The radius and the fallback

`rC` is `Ectr + f P + f N eta`, `f >= 1/(1 - N u)`, summed with upward bounds (`_product_up_nearest`), and `Inf` at
the entries reached by a non-finite input. Where a check of steps 2 or 3 fails, the product
is computed instead as the four point products `A1 B1 + A1 B2 + A2 B1 + A2 B2` by
`_lange_rump_two_terms` (the paper's Section 8.2, each summand split separately), with the
same input-radius term.

## The number of splitting points

`k` is a keyword. Its default is the smallest `k` for which the paper's error estimate (the
display after its line 497), `n u (sqrt(n)/(2 q))^k`, is at most `2^-104`; any `k` gives an
enclosure, `k` only decides how tight it is.
