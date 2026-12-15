# The product of TwoLimbBallMatrix by the two-limb GEMM kernel of BallKernels.jl
# (`twolimb_gemm`, statements in its docs/src/twolimb_gemm.md). GEMM kernels live outside
# BallArithmetic (Isaia, 2026-12-15); this extension is the only place BallArithmetic calls one.
module BallKernelsExt

using BallArithmetic
using BallKernels

function BallArithmetic._twolimb_mul(A::TwoLimbBallMatrix{T}, B::TwoLimbBallMatrix{T},
        k) where {T <: Union{Float32, Float64}}
    C1, C2, rC = BallKernels.twolimb_gemm(A.hi, A.lo, A.r, B.hi, B.lo, B.r; k)
    return TwoLimbBallMatrix(C1, C2, rC)
end

end
