# Eigenvalues and Projectors

This page documents verified eigenvalue computation and spectral projectors; the Sylvester
equations are on the [Linear Systems](linearsystems.md) page.

The routines give two kinds of statement about the eigenvalues of every matrix of a ball. The
first is a union of balls that contains all of them, with no claim on how many lie in each ball;
the second is a family of sets, each with a certified number of eigenvalues counted with
multiplicity, together with enclosures of bases of the invariant subspaces. The interested reader
may refer to the treatment in
[Eigenvalues in Arb](https://fredrikj.net/blog/2018/12/eigenvalues-in-arb/) for a deeper
discussion on the topic.

## Standard eigenvalue problems

[`rigorous_eigenvalues`](@ref) returns balls centred at the computed eigenvalues, with one common
radius, whose union contains every eigenvalue of every matrix of the ball, by Theorem 1 of
[Miyajima2010](@cite) with `B = I`; a single ball need not contain an eigenvalue. The result is a
[`RigorousEigenvaluesResult`](@ref).

[`verifyeigall`](@ref) returns discs holding all the eigenvalues, with the number each holds, and
enclosures of bases of the invariant subspaces, after [Rump2022a](@cite); its
[`VerifyEigAllResult`](@ref) says, cluster by cluster, which of them are certified. The argument
is a `BallMatrix`; a plain matrix is not accepted, and is passed as `BallMatrix(M)`. For a
[`HermitianBallMatrix`](@ref), or a point matrix wrapped as `Hermitian(M)`, the method of
[RumpLange2023](@cite) is used. `verifyeigall(A, B)`, with `A` and `B` ball matrices, treats the
pencil `Ax = λBx` after [Miyajima2014a](@cite).

### Block diagonalisations

[`schur_gershgorin_enclosure`](@ref) encloses the spectrum by inflated Gershgorin discs in a
unitary basis of the midpoint matrix, grouped into clusters, and returns a
[`SchurGershgorinResult`](@ref). The basis is permuted, not transformed, so the remainder is the
off-block part of `Z*AZ`; [`miyajima2014a_schurnewton`](@ref) computes a basis that decouples the
blocks, and its discs are re-clustered so that each cluster holds exactly its number of
eigenvalues.

## Generalized eigenvalue problems

For the generalized eigenvalue problem ``Ax = \lambda Bx``:

- [`rigorous_generalized_eigenvalues`](@ref) returns balls whose union contains every eigenvalue of
  every pair of matrices of the balls, by Theorem 1 of [Miyajima2010](@cite), with no claim on how
  many lie in each; result [`RigorousGeneralizedEigenvaluesResult`](@ref).
- [`verify_generalized_eigenpairs`](@ref) bounds the errors of all the approximate eigenpairs when
  `A` is symmetric and `B` symmetric positive definite, by Algorithm 1 of Miyajima, Ogita, Rump
  and Oishi (2010); the symmetry is stated by the types of the arguments, and the positive
  definiteness of `B` is proved. Result [`GEVResult`](@ref).
- [`compute_beta_bound`](@ref) bounds `√‖B⁻¹‖₂` for every matrix of the ball `B`.

## Spectral projectors

The spectral projector of a matrix for a group of eigenvalues, from an approximate Schur pair
and a bound of the resolvent on a contour around the group:
[`compute_spectral_projector_schur`](@ref), and [`compute_spectral_projector_hermitian`](@ref) for a
Hermitian matrix, with the eigenvectors of the midpoint as the Schur pair. Result
[`SchurSpectralProjectorResult`](@ref).

## The Schur form

An approximate Schur pair is computed and refined in floating point; what is proved about it is
the size of its defects `‖Q*Q − I‖₂` and `‖AQ − QT‖₂`, bounded in ball arithmetic.

- [`refine_schur_decomposition`](@ref) refines a Float64 Schur pair to BigFloat by the iteration of
  [BujanovicEtAl2023](@cite), and [`rigorous_schur_bigfloat`](@ref) runs that refinement on the
  midpoint of a ball matrix; [`certify_schur_decomposition`](@ref) returns the refined pair as ball
  matrices of radius zero, which are not enclosures. The fields of the
  [`SchurRefinementResult`](@ref) are floating-point diagnostics.
- [`ordschur_ball`](@ref) reorders a Schur pair in floating point and bounds the defects of the
  reordered pair.
- [`rigorous_block_schur`](@ref) returns a block form `T` of `A` in the basis of a verified block
  diagonalisation, with the residuals that bound its distance from a similarity
  ([`RigorousBlockSchurResult`](@ref)); [`extract_cluster_block`](@ref) reads one block.
- [`newton_schulz_orthogonalize!`](@ref) orthogonalises a matrix by the Newton-Schulz iteration,
  in floating point.

## Limitations of Mixed-Precision Schur Refinement

The iterative Schur refinement algorithm ([BujanovicEtAl2023](@cite)) achieves
fast convergence by solving the triangular matrix equation ``\operatorname{stril}(TL - LT) = -E``
in **low precision** (Float64). This works well when the eigenvalues of ``T`` are
well-separated in Float64 arithmetic. However, the approach can fail on
matrices with extreme eigenvalue clustering.

### When does it fail?

The triangular solve requires dividing by eigenvalue differences
``T_{ii} - T_{jj}``. When these differences fall below Float64 machine epsilon
(``\approx 2.2 \times 10^{-16}``), the low-precision solver cannot distinguish
them and zeroes out the corresponding entries of ``L``. This prevents the
correction ``W = L - L^H`` from fixing the associated components of the residual.

**Symptom:** the orthogonality defect ``\|Q^H Q - I\|`` converges quadratically
(Newton-Schulz keeps working), but the **residual**
``\|\operatorname{stril}(Q^H A Q)\|_2 / \|A\|_F`` **stalls** at a fixed value,
typically around ``10^{-22}`` to ``10^{-16}``, far above the target tolerance.

Solving the triangular equation in BigFloat instead does not help either: when
eigenvalue gaps are tiny (e.g. ``10^{-60}``), the entries of ``L`` become enormous
(``\|L\| \gg 1``), violating the small-perturbation assumption of the Newton-like
iteration, which then diverges.

### Example: GKW transfer operator (257 × 257)

A concrete example arises from Gauss-Kuzmin-Wirsing transfer operators truncated
at ``K = 256``. The resulting matrix has:

| Property | Value |
|----------|-------|
| Condition number | ``\approx 1.5 \times 10^{61}`` |
| Eigenvalues with ``|\lambda| < 10^{-60}`` | 42 out of 257 |
| Eigenvalues with ``|\lambda| < 10^{-20}`` | 209 out of 257 |
| Minimum eigenvalue separation | ``\approx 3.5 \times 10^{-60}`` |
| Spectral radius | ``\approx 1.0`` |

With a Float64 Schur seed, refinement stalls at residual ``\approx 3.75 \times 10^{-22}``
(target: ``\approx 8.9 \times 10^{-160}``), because Float64 cannot resolve 80%
of the eigenvalue spectrum.

### Recommended alternatives

For matrices where the eigenvalue separation is below Float64 resolution:

1. **Direct BigFloat Schur** via `GenericSchur.jl`: compute the Schur decomposition
   directly at the target precision, bypassing iterative refinement entirely.
   Pass the result via the `schur_seed` keyword argument of
   [`rigorous_schur_bigfloat`](@ref); the defects of the pair are then measured by
   [`ordschur_ball`](@ref) or [`compute_spectral_projector_schur`](@ref).

2. **Block Schur refinement**: group nearly-degenerate eigenvalue clusters into
   blocks and refine the block structure, avoiding division by small eigenvalue
   differences. See [`rigorous_block_schur`](@ref).

