module MultivariateOrthogonalPolynomials
using StaticArrays: iszero
using QuasiArrays: AbstractVector
using ClassicalOrthogonalPolynomials, FastTransforms, BlockBandedMatrices, BlockArrays, DomainSets,
      QuasiArrays, StaticArrays, ContinuumArrays, InfiniteArrays, InfiniteLinearAlgebra,
      LazyArrays, SpecialFunctions, LinearAlgebra, BandedMatrices, LazyBandedMatrices, ArrayLayouts,
      HarmonicOrthogonalPolynomials, RecurrenceRelationships

import Base: axes, in, ==, +, -, /, *, ^, \, inv, copy, copyto!, OneTo, getindex, size, oneto, all, _all, resize!, BroadcastStyle, similar, fill!, setindex!, convert, show, summary, diff, real, imag, isreal
import Base.Broadcast: Broadcasted, broadcasted, DefaultArrayStyle
import DomainSets: boundary, EuclideanDomain

import QuasiArrays: LazyQuasiMatrix, LazyQuasiArrayStyle, domain, vec_layout, reshape_layout, pointchoice, _getindex
import ContinuumArrays: @simplify, Weight, weight, grid, plotgrid, TransformFactorization, ExpansionLayout, plotvalues, unweighted, plan_transform, plan_itransform, checkpoints, transform_ldiv, AbstractBasisLayout, basis_axes, Inclusion, grammatrix, weaklaplacian, layout_broadcasted, laplacian, abslaplacian, laplacian_axis, abslaplacian_axis, diff_layout, operatororder, broadcastbasis, KronExpansionLayout, ApplyPlan

import ArrayLayouts: MemoryLayout, sublayout, sub_materialize, mul, colsupport
import BlockArrays: block, blockindex, BlockSlice, viewblock, blockcolsupport, AbstractBlockStyle, BlockStyle
import BlockBandedMatrices: _BandedBlockBandedMatrix, AbstractBandedBlockBandedMatrix, _BandedMatrix, blockbandwidths, subblockbandwidths
import LinearAlgebra: factorize
import LazyArrays: arguments, paddeddata, LazyArrayStyle, LazyLayout, PaddedLayout, AbstractPaddedLayout, PaddedVector, applylayout, LazyMatrix, ApplyMatrix, ApplyLayout, BroadcastLayout, simplifiable
import LazyBandedMatrices: LazyBandedBlockBandedLayout, AbstractBandedBlockBandedLayout, AbstractLazyBandedBlockBandedLayout, _krontrav_axes, DiagTravLayout, diagtrav, invdiagtrav, ApplyBandedBlockBandedLayout, krontrav
import InfiniteArrays: InfiniteCardinal, OneToInf

import ClassicalOrthogonalPolynomials: jacobimatrix, Weighted, orthogonalityweight, HalfWeighted, WeightedBasis, pad, recurrencecoefficients, clenshaw, weightedgrammatrix, Clenshaw, OPLayout, AbstractOPLayout, normalized, normalizationconstant, polynomialtype
import HarmonicOrthogonalPolynomials: BivariateOrthogonalPolynomial, MultivariateOrthogonalPolynomial, Plan,
                                          AngularMomentum, angularmomentum, BlockOneTo, BlockRange1, interlace,
                                          MultivariateOPLayout, AbstractMultivariateOPLayout, MAX_PLOT_BLOCKS,
                                          FirstInclusion, LastInclusion

export MultivariateOrthogonalPolynomial, BivariateOrthogonalPolynomial,
       UnitTriangle, UnitDisk,
       JacobiTriangle, TriangleWeight, WeightedTriangle,
       DunklXuDisk, DunklXuDiskWeight, WeightedDunklXuDisk,
       Zernike, ZernikeWeight, zerniker, zernikez, normalizedzerniker, normalizedzernikez,
       ComplexZernike, complexzernikez, normalizedcomplexzernikez,
       plan_zerniketransform, plan_izerniketransform, plan_normalizedzerniketransform, plan_inormalizedzerniketransform,
       plan_complexzerniketransform, plan_icomplexzerniketransform, plan_normalizedcomplexzerniketransform, plan_inormalizedcomplexzerniketransform,
       zerniketransform, izerniketransform, normalizedzerniketransform, inormalizedzerniketransform,
       complexzerniketransform, icomplexzerniketransform, normalizedcomplexzerniketransform, inormalizedcomplexzerniketransform,
       plan_zernikeitransform, plan_normalizedzernikeitransform, plan_complexzernikeitransform, plan_normalizedcomplexzernikeitransform,
       zernikeitransform, normalizedzernikeitransform, complexzernikeitransform, normalizedcomplexzernikeitransform,
       AngularMomentum,
       RadialCoordinate, Weighted, Block, jacobimatrix, KronInterlace, RectInterlace,
       grammatrix, oneto, coordinates, Laplacian, AbsLaplacian, laplacian, abslaplacian, angularmomentum, weaklaplacian


laplacian_axis(::Inclusion{<:SVector{2}}, A; dims...) = diff(A, (2,0); dims...) + diff(A, (0, 2); dims...)
abslaplacian_axis(::Inclusion{<:SVector{2}}, A; dims...) = -(diff(A, (2,0); dims...) + diff(A, (0, 2); dims...))
coordinates(P::AbstractQuasiArray) = (first.(axes(P,1)), last.(axes(P,1)))
coordinates(P::Domain) = coordinates(Inclusion(P))

function diff_layout(::AbstractBasisLayout, a, (k,j)::NTuple{2,Int}; dims...)
    (k < 0 || j < 0) && throw(ArgumentError("order must be non-negative"))
    k == j == 0 && return a
    ((k,j) == (1,0) || (k,j) == (0,1)) && return diff(a, Val((k,j)); dims...)
    k ≥ j && return diff(diff(a, (1,0)), (k-1,j))
    diff(diff(a, (0,1)), (k,j-1))
end


include("ModalInterlace.jl")
include("clenshawkron.jl")
include("rect.jl")
include("disk.jl")
include("rectdisk.jl")
include("triangle.jl")

Base.@deprecate_binding KronPolynomial KronInterlace
Base.@deprecate_binding RectPolynomial RectInterlace


end # module
