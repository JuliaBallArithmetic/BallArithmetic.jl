# Linear Systems

A ball matrix `A` and a ball vector `b` stand for every system `Â x = b̂` with `Â` in `A` and `b̂`
in `b`. The routines of this page enclose the solutions of all of them at once: they return a box
that contains the solution set, or, for the iterative methods, the part of it that lies in a given
box, and a flag `certified` that says whether the hypotheses of the theorem behind the box were
proved. Most of them also prove, as a conclusion, that every matrix of `A` is nonsingular.

## Square systems

[`verifylss`](@ref) is the general solver: by Algorithm 10.7 of [Rump2010](@cite), the iteration
of [Krawczyk1969](@cite) with the inflation of Rump, it encloses the solution of `A x = b` for
every matrix of the ball `A` and every vector or matrix of the ball `b`; when `certified` is
`true`, every matrix of `A` is nonsingular. [`krawczyk_linear_system`](@ref) is the same
algorithm with its result in a [`KrawczykResult`](@ref).

[`verified_linear_solve_hmatrix`](@ref) bounds entrywise the error of an approximate solution
`x̃`, `|Â⁻¹ b̂ − x̃| ≤ ε` for every `Â` and `b̂`, after Minamihata, Ogita, Rump and Oishi (2020);
its hypothesis is that `R Â` is an H-matrix for an approximate inverse `R`, which it proves, and
the result is a [`VerifiedLinearSystemResult`](@ref).

The methods of [Horacek2019](@cite) for a real square interval system:

- [`hbr_method`](@ref), Theorem 5.12, the Hansen-Bliek-Rohn enclosure of the solution set when
  `A` (after preconditioning) is an H-matrix; [`hbr_method_simple`](@ref) without
  preconditioning; result [`HBRResult`](@ref).
- [`interval_gaussian_elimination`](@ref), Algorithms 5.9 and 5.10: when it runs to the end with no
  pivot containing zero, every matrix of `A` is nonsingular and the box contains the solution
  set; `false` says only that it stopped. Result [`GaussianEliminationResult`](@ref).
- [`interval_jacobi`](@ref) and [`interval_gauss_seidel`](@ref), Algorithms 5.15 and 5.17: from a
  box, a box containing the part of the solution set that lies in it; result
  [`IterativeResult`](@ref).
- [`interval_shaving`](@ref), Section 5.9: slices of an enclosure that contain no solution are cut
  off, and the result is again an enclosure; result [`ShavingResult`](@ref).

### Preconditioning

[`compute_preconditioner`](@ref) computes an approximate inverse `C` of the midpoint, in floating
point (the strategies are those of [`PreconditionerType`](@ref)); nothing in its
[`PreconditionerResult`](@ref) is verified. [`is_well_preconditioned`](@ref) proves
`‖I − C A‖_∞ < threshold` for every matrix of the ball, and [`apply_preconditioner`](@ref) forms
`C v`. [`sherman_morrison_inverse_update`](@ref) updates an inverse by the Sherman-Morrison
formula, in floating point.

## Overdetermined systems

The solution set of an overdetermined system lies in the solution set of each of its square
subsystems (Proposition 6.5 of [Horacek2019](@cite)):

- [`subsquares_method`](@ref), Algorithm 6.12: the intersection of the enclosures of square
  subsystems, chosen by [`select_subsquares`](@ref) (Algorithm 6.14), at random, or all;
- [`multi_jacobi_method`](@ref), Section 6.8.3: one Jacobi step on every subsquare from the
  current box, the results intersected, repeated;
- [`interval_least_squares`](@ref), Section 6.2: an enclosure of the set of least squares
  solutions.

The result is an [`OverdeterminedResult`](@ref).

## Regularity and determinants

A ball matrix is regular when every matrix in it is nonsingular. Each test below is sufficient
only: `certified = true` in the [`RegularityResult`](@ref) proves regularity, and `false` leaves
the question open.

- [`is_regular`](@ref) tries sufficient conditions in turn (by default diagonal dominance,
  Gershgorin, the H-matrix test, Theorem 11.12 and a spectral radius test) and returns the first
  that proves regularity;
- [`is_regular_diagonal_dominance`](@ref), strict diagonal dominance (Definition 4.24 of
  [Horacek2019](@cite)), and [`is_regular_gershgorin`](@ref), the same on the rows or the columns;
- [`is_regular_sufficient_condition`](@ref), Theorem 11.12;
- [`is_regular_gaussian_elimination`](@ref), whether interval Gaussian elimination runs to the end.

[`is_singular_sufficient_condition`](@ref), Theorem 11.13, proves the opposite: that the ball
contains a singular matrix.

[`interval_det`](@ref) encloses the determinant of every matrix of the ball, by the methods of
Section 8.4 of [Horacek2019](@cite): Gaussian elimination
([`interval_gaussian_elimination_det`](@ref)), Gershgorin discs ([`det_gershgorin`](@ref)),
Hadamard's inequality ([`det_hadamard`](@ref)) and Cramer's rule ([`det_cramer`](@ref)), or the
Laplace expansion ([`det_cofactor`](@ref)) for orders up to three. The result is a
[`DeterminantResult`](@ref); [`contains_zero`](@ref) returning `false` proves regularity, and
`true` proves nothing.

## Sylvester equations

[`sylvester_miyajima_enclosure`](@ref) provides a componentwise enclosure for the solution of the
Sylvester equation ``AX + XB = C``, following the fast verification method of
Ref. [Miyajima2013](@cite); with ball data, the enclosure holds for every equation with data in
the balls.  When the data originate from an upper
triangular Schur factor `T`, [`triangular_sylvester_miyajima_enclosure`](@ref)
extracts the blocks `T₁₁`, `T₁₂`, and `T₂₂`, solves the associated Sylvester
system `T₂₂' Y₂ - Y₂ T₁₁' = T₁₂'`, and returns the Miyajima enclosure for the
unknown block `Y₂`.
