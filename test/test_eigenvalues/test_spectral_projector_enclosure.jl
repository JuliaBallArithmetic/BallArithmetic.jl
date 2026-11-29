using BallArithmetic
using LinearAlgebra
using Random
using Test

# The enclosure of the projector against `run_certification` moved with the pseudospectra code
# to CertifiedPseudospectra.jl (test/dense/test_from_eigenvalues.jl).
@testset "Spectral projector and coefficient: enclosure of the projector of A" begin
    @testset "a real matrix with complex eigenvalues is refused in real form" begin
        A = BallMatrix([0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 3.0])
        @test_throws ArgumentError compute_spectral_projector_schur(A, 1:1)
    end
end
