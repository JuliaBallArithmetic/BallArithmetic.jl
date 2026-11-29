# Discrete Fourier Transform

[`ball_fft`](@ref) is in the package and needs no extension. It computes the transform of the
midpoints by the radix-2 algorithm of [BrisebarreEtAl2023](@cite), for sizes that are powers of
two, and its radii are the a priori bound that paper proves for that algorithm; the transform of
every vector in the input ball lies in the output.

```julia
using BallArithmetic

v = BallVector(randn(ComplexF64, 1024), fill(1e-12, 1024))
y = ball_fft(v)            # every transform of a vector in v is in y
```

A size that is not a power of two raises an `ArgumentError`.

A transform needs the roots of unity of its size, rounded to nearest, which is what the proof of
the bound assumes. They are computed once per size and kept for the rest of the session; the first octant is evaluated in `BigFloat` with 64 guard bits and rounded once, and the
rest of the half-circle follows from a swap of the two parts and a change of sign, both exact. A
plan, from [`plan_ball_fft`](@ref), holds the table and the rounding constant of one size, and transforms
vectors of that length only.

```julia
p = plan_ball_fft(1024)             # the table of the roots of unity of order 1024
y = ball_fft(v, p)                  # as ball_fft(v), with that table
```

## The FFTW.jl extension

With FFTW.jl loaded, `fft(v)` on a ball vector or matrix is `ball_fft(v)`, and a second method
takes the midpoint from FFTW:

```julia
using BallArithmetic, FFTW

y = fft(v)                                         # the same as ball_fft(v)
z = fft(v; method = :brisebarreetal2023fftw)       # midpoint by FFTW, the same radius
```

**The second method is not a verified enclosure.** The bound is proved for the radix-2 algorithm
with the roots of unity rounded to nearest, and FFTW uses other algorithms. An audit of the FFTW
source, to find which bound holds for what it computes, is in progress and not published; until
it is, the radius of this method is a hypothesis, and results that must be proved should use
`ball_fft`.

The docstrings are on the [Arithmetic & Rounding](api/arithmetic.md) page, under
[The transforms](@ref).
