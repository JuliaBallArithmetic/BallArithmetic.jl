# Changes in 0.4.1

Documentation only; no code changes.

- The manual of 0.4.0: installation, a first example, the changes page, the FFT and norm-bound pages, and the examples and statements that were stale or false (#81).
- The package that holds the pseudospectra code is named CertifiedPseudospectra.jl.

# Changes in 0.4.0

## Breaking changes

- **Julia 1.12 is the minimum version** (was 1.10).
- **Pseudospectra moved to [CertifiedPseudospectra.jl](https://github.com/JuliaBallArithmetic/CertifiedPseudospectra.jl).** `CertifScripts`, `Enclosure`, `compute_enclosure`, `bound_resolvent`, `run_certification`, `sylvester_resolvent_precompute`, `parametric_resolvent_bound`, the resolvent-bound configurations and estimators, the `Distributed` extension and the JLD2 dependency are no longer in BallArithmetic. Use `CertifiedPseudospectra.CertifScripts` instead.
- **Result types: one proof flag, `certified`.** Fields such as `precomputation_success`, `success` and `is_regular` are renamed `certified`; the 0.3 names still resolve with a deprecation warning. `iscertified(result)` works on every result type.
- **Verified decompositions** (`verified_lu`, `verified_qr`, `verified_cholesky`, `verified_polar`, `verified_takagi`) now follow Rump and Ogita (2024) and take the arithmetic of the enclosure as a leading type argument; the suffixed variants are removed.
- **Eigenvalue enclosures are chosen by dispatch:** complex discs for a ball matrix, real intervals for a point matrix that is Hermitian by type. The `hermitian` keywords are removed.
- **Removed routines** that verified nothing or implemented no theorem, among them `rump_lange_2023_cluster_bounds`, `refine_cluster_bounds`, `krawczyk_sylvester`/`sylvester_krawczyk_enclosure`, `MMul2`, `qi_intervals`, `rigorous_symmetric_eigen_bigfloat`, `gev_invariant_subspaces` and `miyajima_spectral_projectors`. Replacements: `verifyeigall(A; method = :rumplange2023)`, `sylvester_miyajima_enclosure`, `verifyeigall(A, B)`.
- `MMul3` and `MMul5` take real ball matrices only, as the algorithms of Rump (2012) are stated. `MMul4` is the default product behind `*`.
- `ball_fft` is the package's own FFT of ball vectors; the FFTW extension keeps the name `fft`.
- DoubleFloats.jl and MultiFloats.jl are no longer dependencies, and their extensions are removed. `Double64` or a `MultiFloat` can still be passed as the `oracle` of the verified decompositions once the user has loaded the package that defines it.
- No `@assert` in the package: violated hypotheses are explicit errors, and routines for exact matrices refuse ball input with an `ArgumentError`.

## Fixes

- `mmul_ogita_rump_oishi_2005` returned balls that did not enclose the product when called under a directed rounding mode (visible on Julia nightly, where `@threads` workers inherit the caller's rounding). It now computes the midpoint in round-to-nearest and checks it in every task (#78).
- `ball_hull` encloses both inputs (#73); integer promotion for `Int32` and other widths (#71); BigFloat `A*transpose(A)` (#31); `verified_sylvester_enclosure` takes ball coefficients (#64).
- `schur_sylvester_midpoint` no longer overflows the stack on BigFloat.

## New

- BigFloat Sylvester oracle through MatrixEquations.jl (`sylvc`): the Schur–Newton SVD path is accurate to the working precision at BigFloat (#77).
- Rump and Lange (2023) for the Hermitian eigenproblem and the SVD; Rump–Ogita (2024) polar and Takagi decompositions; sums of products by the splitting scheme of Lange and Rump; Dot2Err of Ogita, Rump and Oishi (2005).
- Horáček (2019): regularity tests, determinant bounds, Jacobi/Gauss–Seidel/HBR, interval shaving, least squares and subsquares.
- Generalized eigenpairs after Miyajima, Ogita, Rump and Oishi (2010); `verified_linear_solve_hmatrix` after Minamihata, Ogita, Rump and Oishi (2020).
