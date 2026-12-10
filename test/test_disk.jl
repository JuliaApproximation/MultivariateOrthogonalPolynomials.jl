using MultivariateOrthogonalPolynomials, ClassicalOrthogonalPolynomials, StaticArrays, BlockArrays, BandedMatrices, FastTransforms, LinearAlgebra, Test, SpecialFunctions, LazyArrays, InfiniteArrays, Base64, QuasiArrays
using RecipesBase
import MultivariateOrthogonalPolynomials: ModalTrav, grid, ZernikeTransform, ZernikeITransform, NormalizedZernikeTransform, NormalizedZernikeITransform,
                                          ComplexZernikeTransform, ComplexZernikeITransform, NormalizedComplexZernikeTransform, NormalizedComplexZernikeITransform, *, ModalInterlace,
                                          RadialUnitDisk, zernikegrid, pointchoice, checkpoints, zernikelower!, zernikeraise!
import ClassicalOrthogonalPolynomials: HalfWeighted, expand
import ForwardDiff: hessian
import ContinuumArrays: broadcastbasis, basis, coefficients, itransform, plan_itransform

@testset "Disk" begin
    @testset "Transform" begin
        N = 5
        T = ZernikeTransform{Float64}(N, 0)
        Ti = ZernikeITransform{Float64}(N, 0)

        v = BlockedArray(randn(sum(1:N)),1:N)
        V = (Ti * v)
        # the transforms return the matrix of a ModalTrav
        @test T * V isa Matrix{Float64}
        @test ModalTrav(T * V) ≈ ModalTrav(T * Matrix{Any}(V)) ≈ v
        @test Ti * ModalTrav(v).matrix ≈ V

        @test T * (V + im*V) ≈ T * Matrix{Any}(V + im*V) ≈ (T*V) * (1+im)

        @test inv(T) * (T * V) ≈ V
        @test inv(T) isa ZernikeITransform

        @test_throws MethodError T * randn(15)

        @testset "matrix-output transforms" begin
            for b in (0, 0.2, 1),
                (Z, Trans, ITrans) in ((Zernike(b), ZernikeTransform, ZernikeITransform),
                                       (Normalized(Zernike(b)), NormalizedZernikeTransform, NormalizedZernikeITransform),
                                       (ComplexZernike(b), ComplexZernikeTransform, ComplexZernikeITransform),
                                       (Normalized(ComplexZernike(b)), NormalizedComplexZernikeTransform, NormalizedComplexZernikeITransform))
                P = Trans{Float64}(N, b)
                Pi = ITrans{Float64}(N, b)
                @test inv(P) isa ITrans
                @test inv(Pi) isa Trans
                @test Trans(N, b) isa Trans{Float64}
                @test ITrans(N, b) isa ITrans{Float64}
                @test size(P) == size(Pi) == size(grid(Z, Block(N))) == (3,9)
                @test size(P,1) == size(Pi,1) == 3
                @test size(P,2) == size(Pi,2) == 9
                @test size(P,3) == 1
                for c in (BlockedArray(randn(sum(1:N)),1:N), BlockedArray(randn(ComplexF64, sum(1:N)),1:N))
                    V = [(Z * [c; zeros(∞)])[SVector(𝐱)] for 𝐱 in grid(Z, Block(N))]
                    C = P * V
                    @test C isa Matrix
                    @test ModalTrav(C) ≈ plan_transform(Z, Block(N)) * V ≈ c
                    @test Pi * C ≈ Pi * c ≈ inv(P) * C ≈ V
                    @test inv(Pi) * V ≈ C
                end
            end
            # generic matrices are converted before synthesis
            Pi = NormalizedZernikeITransform{Float64}(N, 0)
            C = ModalTrav(BlockedArray(1:sum(1:N), 1:N)).matrix
            @test C isa Matrix{Int}
            @test Pi * C ≈ Pi * Matrix{Float64}(C)
        end

        @testset "default parameters" begin
            @test ZernikeTransform(N) isa ZernikeTransform{Float64}
            @test ZernikeITransform(N) isa ZernikeITransform{Float64}
            f = Zernike() * [BlockedArray(randn(sum(1:N)),1:N); zeros(∞)]
            V = [f[SVector(𝐱)] for 𝐱 in grid(Zernike(), Block(N))]
            @test ZernikeITransform(N) * (ZernikeTransform(N) * V) ≈ V
            @test zernikegrid(N) == zernikegrid(Float64, N) == grid(Zernike(), Block(N))
        end

        @testset "size" begin
            for n in 1:6
                P, Pi = ZernikeTransform{Float64}(n, 0), ZernikeITransform{Float64}(n, 0)
                g = grid(Zernike(), Block(n))
                C = ModalTrav(BlockedArray(randn(sum(1:n)), 1:n)).matrix
                @test size(P) == size(Pi) == size(g) == size(C) == size(P * randn(size(g))) == size(Pi * C)
            end
        end

        @testset "Zernike(-1)" begin
            # converting coefficients in Zernike(0) to Zernike(-1) is exact
            n = 9
            C = ModalTrav(BlockedArray(randn(sum(1:n)), 1:n)).matrix
            D = zernikelower!(copy(C), -1)
            for 𝐱 in (SVector(0.3,-0.4), SVector(0.0,0.0), SVector(0.6,0.8))
                @test dot(Zernike(-1)[𝐱, Block.(1:n)], ModalTrav(D)) ≈ dot(Zernike()[𝐱, Block.(1:n)], ModalTrav(C))
            end
            @test zernikelower!(big.(C), -1) ≈ D
            @test zernikelower!(C + im*C, -1) ≈ (1+im)*D

            # raising inverts lowering
            @test zernikeraise!(copy(D), -1) ≈ C
            @test zernikeraise!(big.(D), -1) ≈ C
            @test zernikeraise!(D + im*D, -1) ≈ (1+im)*C

            # the transform for Zernike(-1)
            f = (x,y) -> exp(x*cos(y)) + x^3*y
            for n in (20, 21)
                C = ZernikeTransform(n, -1) * [f(𝐱...) for 𝐱 in SVector.(grid(Zernike(), Block(n)))]
                N = (size(C,2)+1) ÷ 2
                𝐱 = SVector(0.1, 0.2)
                @test dot(Zernike(-1)[𝐱, Block.(1:N)], ModalTrav(C)) ≈ f(𝐱...)
            end

            # the inverse transform for Zernike(-1)
            for n in (20, 21)
                g = SVector.(grid(Zernike(), Block(n)))
                V = [f(𝐱...) for 𝐱 in g]
                P, Pi = ZernikeTransform(n, -1), ZernikeITransform(n, -1)
                @test inv(P) isa ZernikeITransform
                @test Pi * (P * V) ≈ V
                @test inv(P) * (P * V) ≈ V
                @test inv(Pi) * (Pi * (P * V)) ≈ P * V
                c = BlockedArray(randn(sum(1:n)), 1:n)
                Vc = Pi * c
                @test Vc ≈ [dot(Zernike(-1)[𝐱, Block.(1:n)], c) for 𝐱 in g]
                @test Pi * (c + im*c) ≈ (1+im)*Vc
                @test Pi * ModalTrav(BlockedArray(1:sum(1:n), 1:n)).matrix ≈ Pi * Vector{Float64}(1:sum(1:n))
            end
        end

        @testset "plans with dims" begin
            n = 4 # the transforms act on n × (4n-3) slices
            m, N = 4n-3, 2n-1
            for b in (0, 1, -1),
                (plan_f, plan_if, Trans, ITrans) in ((plan_zerniketransform, plan_izerniketransform, ZernikeTransform, ZernikeITransform),
                                                     (plan_normalizedzerniketransform, plan_inormalizedzerniketransform, NormalizedZernikeTransform, NormalizedZernikeITransform),
                                                     (plan_complexzerniketransform, plan_icomplexzerniketransform, ComplexZernikeTransform, ComplexZernikeITransform),
                                                     (plan_normalizedcomplexzerniketransform, plan_inormalizedcomplexzerniketransform, NormalizedComplexZernikeTransform, NormalizedComplexZernikeITransform))
                F, Fi = Trans{Float64}(N, b), ITrans{Float64}(N, b)
                @test plan_f(randn(n, m), b) isa Trans{Float64}
                @test plan_if(randn(n, m), b) isa ITrans{Float64}
                # the plans can be given the element type and size of the arrays
                @test plan_f(Float64, (n, m), b) isa Trans{Float64}
                @test plan_if(ComplexF64, (n, m), b) isa ITrans{Float64}

                for A in (randn(n, 3, m), randn(ComplexF64, n, 3, m))
                    P, Pi = plan_f(A, b, ((1,3),)), plan_if(A, b, ((1,3),))
                    @test size(P) == size(Pi) == size(A)
                    B, Bi = similar(A, ComplexF64), similar(A, ComplexF64)
                    for k in axes(A,2)
                        B[:,k,:] = F * A[:,k,:]
                        Bi[:,k,:] = Fi * A[:,k,:]
                    end
                    @test P * A ≈ B
                    @test Pi * A ≈ Bi
                    @test Pi * (P * A) ≈ inv(P) * (P * A) ≈ P \ (P * A) ≈ A
                    Q, Qi = plan_f(eltype(A), size(A), b, ((1,3),)), plan_if(eltype(A), size(A), b, (1,3))
                    @test Q isa FastTransforms.NDimsPlan && Q.dims == Qi.dims == ((1,3),)
                    @test size(Q) == size(Qi) == size(A)
                    @test Q * A ≈ B
                    @test Qi * A ≈ Bi
                end

                # 4-array: A[:,k,:,j] then A[k,:,j,:]
                A = randn(n, n, m, m)
                P = plan_f(A, b, ((1,3), (2,4)))
                B = similar(A, ComplexF64)
                for k in axes(A,2), j in axes(A,4)
                    B[:,k,:,j] = F * A[:,k,:,j]
                end
                for k in axes(A,1), j in axes(A,3)
                    B[k,:,j,:] = F * B[k,:,j,:]
                end
                @test P * A ≈ B
                @test plan_if(A, b, ((1,3), (2,4))) * B ≈ A
                @test plan_if(ComplexF64, size(A), b, ((1,3), (2,4))) * B ≈ A
            end

            A = randn(n, 3, m)
            @test plan_zerniketransform(A, ((1,3),)) * A ≈ plan_zerniketransform(A, 0, ((1,3),)) * A
            @test plan_zerniketransform(A[:,2,:]) * A[:,2,:] ≈ (plan_zerniketransform(A, ((1,3),)) * A)[:,2,:]
            # rows along dimension 3, columns along dimension 1
            Aᵀ = permutedims(A, (3,2,1))
            @test plan_zerniketransform(Aᵀ, ((3,1),)) * Aᵀ ≈ permutedims(plan_zerniketransform(A, ((1,3),)) * A, (3,2,1))
            # transforming values on the grid of a function on the cylinder in the disk variables
            f = (x,y,z) -> exp(x*cos(y+z)) + x^3*y*z
            g, z = grid(Zernike(), Block(N)), [0.1, 0.2, 0.3]
            V = [f(𝐱..., z_k) for 𝐱 in SVector.(g), z_k in z]
            C = plan_zerniketransform(V, ((1,2),)) * V
            @test ModalTrav(C[:,:,2]) ≈ plan_transform(Zernike(), Block(N)) * [f(𝐱..., z[2]) for 𝐱 in SVector.(g)]

            # a single pair is shorthand for a tuple containing it
            for b in (0, 1)
                P = plan_izerniketransform(A, b, (1,3))
                @test P isa FastTransforms.NDimsPlan
                @test P.dims == ((1,3),)
                @test P * A ≈ plan_izerniketransform(A, b, ((1,3),)) * A
                @test plan_zerniketransform(A, b, (1,3)) * (P * A) ≈ inv(P) * (P * A) ≈ P \ (P * A) ≈ A
            end
            @test plan_zerniketransform(A, (1,3)) * A ≈ plan_zerniketransform(A, ((1,3),)) * A
            @test plan_zerniketransform(Aᵀ, (3,1)) * Aᵀ ≈ plan_zerniketransform(Aᵀ, ((3,1),)) * Aᵀ
            @test plan_zerniketransform(A[:,2,:], (1,2)) * A[:,2,:] ≈ plan_zerniketransform(A[:,2,:]) * A[:,2,:]

            @test_throws ArgumentError plan_zerniketransform(A, (1,))
            @test_throws ArgumentError plan_zerniketransform(A, (1,2,3))
            @test_throws ArgumentError plan_zerniketransform(A, (1,4))
            @test_throws ArgumentError plan_zerniketransform(A, (1,1))
            @test_throws ArgumentError plan_zerniketransform(A, ((1,4),))
            @test_throws ArgumentError plan_zerniketransform(A, ((1,1),))
            @test_throws DimensionMismatch plan_zerniketransform(A, ((1,2),))
            @test_throws DimensionMismatch plan_zerniketransform(randn(n, m+1))

            # without b, and for integer values
            @test plan_zerniketransform(Float64, (n, m)) * A[:,2,:] ≈ plan_zerniketransform(A[:,2,:]) * A[:,2,:]
            @test plan_zerniketransform(Float64, size(A), (1,3)) * A ≈ plan_zerniketransform(A, (1,3)) * A
            @test plan_zerniketransform(Float64, size(A), ((1,3),)) * A ≈ plan_zerniketransform(A, ((1,3),)) * A
            @test plan_zerniketransform(Int, (n, m)) isa ZernikeTransform{Float64}
            @test plan_zerniketransform(Int, size(A), (1,3)) * A ≈ plan_zerniketransform(A, (1,3)) * A
            @test_throws ArgumentError plan_zerniketransform(Float64, size(A), (1,4))
            @test_throws ArgumentError plan_zerniketransform(Float64, size(A), ((1,1),))
            @test_throws DimensionMismatch plan_zerniketransform(Float64, size(A), ((1,2),))
            @test_throws DimensionMismatch plan_zerniketransform(Float64, (n, m+1))
        end

        @testset "planning and applying transforms" begin
            n = 4 # the transforms act on n × (4n-3) slices
            m, N = 4n-3, 2n-1
            for b in (0, 1, -1),
                (f, fi, plan_f, plan_if) in ((zerniketransform, izerniketransform, plan_zerniketransform, plan_izerniketransform),
                                             (normalizedzerniketransform, inormalizedzerniketransform, plan_normalizedzerniketransform, plan_inormalizedzerniketransform),
                                             (complexzerniketransform, icomplexzerniketransform, plan_complexzerniketransform, plan_icomplexzerniketransform),
                                             (normalizedcomplexzerniketransform, inormalizedcomplexzerniketransform, plan_normalizedcomplexzerniketransform, plan_inormalizedcomplexzerniketransform))
                A, A3 = randn(n, m), randn(n, 3, m)
                @test f(A, b) ≈ plan_f(A, b) * A
                @test fi(A, b) ≈ plan_if(A, b) * A
                @test fi(f(A, b), b) ≈ A
                @test f(A3, b, ((1,3),)) ≈ plan_f(A3, b, ((1,3),)) * A3
                @test fi(A3, b, ((1,3),)) ≈ plan_if(A3, b, ((1,3),)) * A3
                @test fi(f(A3, b, ((1,3),)), b, ((1,3),)) ≈ A3
            end

            g = grid(Zernike(), Block(N))
            V = [exp(x*cos(y)) for (x,y) in SVector.(g)]
            @test ModalTrav(zerniketransform(V)) ≈ ModalTrav(zerniketransform(V, 0)) ≈ plan_transform(Zernike(), Block(N)) * V
            @test izerniketransform(zerniketransform(V)) ≈ V
            A3 = randn(n, 3, m)
            @test zerniketransform(A3, ((1,3),)) ≈ zerniketransform(A3, 0, ((1,3),))
            @test zerniketransform(complex.(V, 2V)) ≈ complex.(zerniketransform(V), 2zerniketransform(V))
            @test zerniketransform(ones(Int, n, m)) ≈ zerniketransform(ones(n, m))
            @test_throws DimensionMismatch zerniketransform(randn(n, m+1))
            @test zerniketransform(A3, (1,3)) ≈ zerniketransform(A3, 0, (1,3)) ≈ zerniketransform(A3, ((1,3),))
            @test izerniketransform(zerniketransform(A3, 1, (1,3)), 1, (1,3)) ≈ A3
            @test_throws ArgumentError zerniketransform(A3, (1,))

            # the inverse transforms are also named after their plans, eg, zernikeitransform for ZernikeITransform
            @test zernikeitransform === izerniketransform
            @test normalizedzernikeitransform === inormalizedzerniketransform
            @test complexzernikeitransform === icomplexzerniketransform
            @test normalizedcomplexzernikeitransform === inormalizedcomplexzerniketransform
            @test plan_zernikeitransform === plan_izerniketransform
            @test plan_normalizedzernikeitransform === plan_inormalizedzerniketransform
            @test plan_complexzernikeitransform === plan_icomplexzerniketransform
            @test plan_normalizedcomplexzernikeitransform === plan_inormalizedcomplexzerniketransform
            @test zernikeitransform(zerniketransform(V)) ≈ V
            @test complexzernikeitransform(complexzerniketransform(A3, -1, (1,3)), -1, (1,3)) ≈ A3
            @test plan_complexzernikeitransform(A3, (1,3)) * A3 ≈ icomplexzerniketransform(A3, (1,3))
        end

        @testset "transform values on the grid" begin
            f = splat((x,y) -> 1 + x - 2y^2 + 3x*y)
            𝐱 = SVector(0.1, 0.2)
            for Z in (Zernike(), Zernike(1), ComplexZernike(), Normalized(Zernike()), Normalized(ComplexZernike()))
                for n in (1, 10, 16)
                    g = grid(Z, n)
                    N = 2size(g,1)-1 # the values determine the first N blocks of coefficients
                    c = transform(Z, f.(g))
                    @test c isa ModalTrav
                    @test blocklength(c) == N
                    @test c ≈ plan_transform(Z, Block(N)) * f.(g)
                end
                c = transform(Z, f.(grid(Z, 10)))
                @test transpose(Z[𝐱, 1:length(c)]) * Vector(c) ≈ f(𝐱) # f is a polynomial of degree 2
                @test_throws DimensionMismatch transform(Z, randn(3, 8))
            end
        end

        @testset "itransform" begin
            for Z in (Zernike(), Zernike(1), Zernike(-1), ComplexZernike(), Normalized(Zernike()), Normalized(ComplexZernike()))
                for n in (1, 10, 12, 15) # 12 coefficients do not fill a block, and are padded with zeros
                    c = randn(n)
                    N = Int(findblock(axes(Z,2), n))
                    g = grid(Z, Block(N))
                    V = itransform(Z, c)
                    @test V ≈ plan_itransform(Z, c) * c ≈ plan_itransform(Z, Block(N)) * c
                    @test V ≈ [transpose(Z[SVector(𝐱), 1:n]) * c for 𝐱 in g] # values of the expansion on the grid
                    C = transform(Z, V)
                    @test C[1:n] ≈ c
                    @test itransform(Z, C) ≈ itransform(Z, C.matrix) ≈ V
                end
                @test_throws DimensionMismatch plan_itransform(Z, Block(3)) * randn(7)
                @test_throws DimensionMismatch itransform(Z, randn(3, 8))
            end
        end
    end
    @testset "Basics" begin
        @test checkpoints(UnitDisk()) == [SVector(0.1,0.2), SVector(0.2,0.3)]
        @test checkpoints(RadialUnitDisk{Float64}()) == [RadialCoordinate(0.1,0.2), RadialCoordinate(0.2,0.3)]
        @test pointchoice(UnitDisk()) == SVector(0.0,0.0)
        @test pointchoice(RadialUnitDisk{Float64}()) == RadialCoordinate(0.0,0.0)
        @test pointchoice(RadialUnitDisk{Float64}()) isa RadialCoordinate{Float64}
        @test ZernikeWeight(1)[SVector(0.1,0.2)] ≈ (1 - 0.1^2 - 0.2^2)
        @test ZernikeWeight(1) == ZernikeWeight(1)

        @test Zernike() == Zernike()
        @test Zernike(1) ≠ Zernike()
        @test Zernike() ≡ copy(Zernike())

        @test ZernikeWeight() == ZernikeWeight() == ZernikeWeight(0) ==
                ZernikeWeight{Float64}() == ZernikeWeight{Float64}(0)
        @test ZernikeWeight(1) ≠ ZernikeWeight()
        @test ZernikeWeight() ≡ copy(ZernikeWeight())
        @test all(isone, ZernikeWeight())
        @test !all(isone, ZernikeWeight(1))

        @test AbstractQuasiArray{ComplexF64}(Zernike()) ≡ AbstractQuasiMatrix{ComplexF64}(Zernike()) ≡ Zernike{ComplexF64}()
        @test AbstractQuasiArray{ComplexF64}(Zernike(0.2)) ≡ AbstractQuasiMatrix{ComplexF64}(Zernike(0.2)) ≡ Zernike{ComplexF64}(0.2)

        # lazy diagonal scalings broadcast lazily
        @test Base.BroadcastStyle(typeof(Diagonal(MultivariateOrthogonalPolynomials.ZernikeNormalizationConstant{Float64}(0)))) == LazyArrays.LazyArrayStyle{2}()
        @test Base.BroadcastStyle(typeof(Diagonal(MultivariateOrthogonalPolynomials.WeightedZernikeFractionalLaplacianDiag{Float64}(0.5)))) == LazyArrays.LazyArrayStyle{2}()
    end

    @testset "Evaluation" begin
        r,θ = 0.1, 0.2
        rθ = RadialCoordinate(r,θ)
        xy = SVector(rθ)
        @test Zernike()[rθ,1] ≈ Zernike()[xy,1] ≈ 1 ≈ zernikez(0, 0, rθ)
        @test Zernike()[rθ,Block(1)] ≈ Zernike()[xy,Block(1)] ≈ [1]
        @test Zernike()[rθ,Block(2)] ≈ [r*sin(θ), r*cos(θ)] ≈ [zernikez(1, -1, rθ), zernikez(1, 1, rθ)]
        @test Zernike()[rθ,Block(3)] ≈ [2r^2-1, r^2*sin(2θ), r^2*cos(2θ)] ≈ [zernikez(2, 0, rθ), zernikez(2, -2, rθ), zernikez(2, 2, rθ)]
        @test Zernike()[rθ,Block(4)] ≈ [zernikez(3, -1, rθ), zernikez(3, 1, rθ), zernikez(3, -3, rθ), zernikez(3, 3, rθ)]
        for Z in (Zernike(), Zernike(0.2), ComplexZernike())
            v = Z[xy,Block.(Base.OneTo(5))]
            @test v ≈ [Z[xy,k] for k in 1:15]
            @test blockisequal(axes(v,1), blockedrange(1:5))
        end

        @test zerniker(5, 0, norm(xy)) ≈ zernikez(5, 0, xy)
        @test zerniker(5, 1, 0.3, 0.2, r) ≈ r * jacobip(2, 0.2, 1.3, 2r^2-1)

        @testset "first N blocks via recurrence" begin
            N = 20
            n = sum(1:N)
            for Z in (Zernike(), Zernike(0.2), ComplexZernike(), ComplexZernike(0.2)), 𝐱 in (xy, SVector(0.0,0.0), SVector(-0.6,0.8))
                v = Z[𝐱,Block.(Base.OneTo(N))]
                @test v isa ModalTrav{eltype(Z)}
                @test blockisequal(axes(v,1), blockedrange(1:N))
                # compare with evaluating entry-by-entry
                @test v ≈ [Z[𝐱,Block(J)[k]] for J in 1:N for k in 1:J]
                # other points and ranges reduce to the first N blocks
                @test Z[𝐱,Block.(1:N)] == Z[Tuple(𝐱),Block.(1:N)] == Z[RadialCoordinate(𝐱),Block.(1:N)] == v
                @test Z[𝐱,Block.(3:N)] == Z[Tuple(𝐱),Block.(3:N)] == v[Block.(3:N)]
                @test Z[𝐱,1:n] == Z[Tuple(𝐱),1:n] == v
                @test Z[𝐱,5:n-3] == v[5:n-3]
                @test Z[Tuple(𝐱),Block(N)] == v[Block(N)]
                @test Z[𝐱,n] == Z[Tuple(𝐱),n] ≈ v[n]
            end
            @test Zernike()[SVector(0.1f0,0.2f0),Block.(Base.OneTo(3))] ≈ Zernike()[SVector(0.1,0.2),Block.(Base.OneTo(3))] atol=1E-6
            @test Zernike()[SVector(big(1)/10,big(2)/10),Block.(Base.OneTo(N))] isa AbstractVector{BigFloat}
            @test Zernike()[SVector(big(1)/10,big(2)/10),Block.(Base.OneTo(N))] ≈ Zernike()[SVector(0.1,0.2),Block.(Base.OneTo(N))]

            @test_throws BoundsError Zernike()[(2.0,0.0),Block.(1:3)]
            @test_throws BoundsError Zernike()[SVector(2.0,0.0),1:3]
            @test_throws BoundsError Zernike()[(2.0,0.0),1]
            @test_throws BoundsError Zernike()[(0.1,0.2),0:3]
        end

        Q = Normalized(Zernike())
        @test Q[rθ,1] ≈ Q[xy,1] ≈ inv(sqrt(π)) ≈ normalizedzernikez(0, 0, rθ)
        @test Q[rθ,Block(1)] ≈ Q[xy,Block(1)] ≈ [inv(sqrt(π))]
        @test Q[rθ,Block(2)] ≈ [2r/sqrt(π)*sin(θ), 2r/sqrt(π)*cos(θ)] ≈ [normalizedzernikez(1, -1, rθ), normalizedzernikez(1, 1, rθ)]
        @test Q[rθ,Block(3)] ≈ [sqrt(3/π)*(2r^2-1),sqrt(6/π)*r^2*sin(2θ),sqrt(6/π)*r^2*cos(2θ)] ≈ [normalizedzernikez(2, 0, rθ), normalizedzernikez(2, -2, rθ), normalizedzernikez(2, 2, rθ)]
        @test Q[rθ,Block(4)] ≈ [normalizedzernikez(3, -1, rθ), normalizedzernikez(3, 1, rθ), normalizedzernikez(3, -3, rθ), normalizedzernikez(3, 3, rθ)]
        @test Q[xy,1:6] ≈ Q[xy,Block.(1:3)]
        @test Q[xy,Block.(2:3)] ≈ Q[xy,2:6]

        @test normalizedzerniker(5, 0, norm(xy)) ≈ normalizedzernikez(5, 0, xy)
    end

    @testset "Normalized" begin
        xy = SVector(0.1,0.2)
        for b in (0, 0.2, 1)
            Z = Zernike(b)
            Q = Normalized(Z)
            @test Q[xy,Block.(1:10)] ≈ Z[xy,Block.(1:10)] .* Q.scaling[1:55]
        end
        @test Normalized(Zernike()) == Normalized(Zernike())
        @test Normalized(Zernike()) ≠ Normalized(Zernike(1))
        @test Normalized(Zernike()) ≠ Zernike()
        @test Zernike() ≠ Normalized(Zernike())
        @test copy(Normalized(Zernike())) ≡ Normalized(Zernike())
        @test stringmime("text/plain", Normalized(Zernike(1))) == "Normalized(Zernike(1.0))"
    end

    @testset "ModalTrav" begin
        @test ModalTrav(reshape([1],1,1)) == [1]
        @test ModalTrav([1 2 3]) == 1:3
        @test ModalTrav([1 2 3 5 6;
                        4 0 0 0 0]) == 1:6
        @test ModalTrav([1 2 3 5 6 9 10;
                        4 7 8 0 0 0  0]) == 1:10

        @test ModalTrav([1 2 3 5 6 9 10; 4 7 8 0 0 0  0])[Block(3)] == 4:6

        @test_throws ArgumentError ModalTrav([1 2])
        @test_throws ArgumentError ModalTrav([1 2 3 4])
        @test_throws ArgumentError ModalTrav([1 2 3; 4 5 6])
        @test_throws ArgumentError ModalTrav([1 2 3 4; 5 6 7 8])

        for N = 1:10
            v = BlockedArray(1:sum(1:N),1:N)
            if iseven(N)
                @test ModalTrav(v) == [v; zeros(N+1)]
            else
                @test ModalTrav(v) == v
            end
        end

        @testset "block indexing" begin
            v = ModalTrav(BlockedArray(1:sum(1:7),1:7)) # 7 blocks
            @test [v[Block(K)[j]] for K = 1:7 for j = 1:K] == 1:28
            @test v[Block.(Base.OneTo(4))] isa ModalTrav{Int}
            @test v[Block.(Base.OneTo(4))] == 1:10
            @test v[Block.(Base.OneTo(4))].matrix == [1 2 3 5 6 9 10; 4 7 8 0 0 0 0]
            @test v[Block.(Base.OneTo(7))] == v
            for N = 1:7 # entries of higher blocks are zeroed
                @test v[Block.(Base.OneTo(N))].matrix == ModalTrav(BlockedArray(1:sum(1:N),1:N)).matrix[1:(N+1)÷2,1:2N-1]
            end
            @test v[Block.(3:5)] == 4:15
            @test blockisequal(axes(v[Block.(3:5)],1), blockedrange(3:5))
            @test v[5:20] == 5:20
            @test_throws BoundsError v[Block(8)[1]]
            @test_throws BoundsError v[Block(3)[4]]
            @test_throws BlockBoundsError v[Block.(Base.OneTo(8))]
            @test_throws BlockBoundsError v[Block.(2:8)]
        end
    end
    
    @testset "expand" begin
        @test expand(Zernike(), splat((x,y) -> exp(x*cos(y))))[SVector(0.1,0.2)] ≈ expand(Zernike{ComplexF64}(), splat((x,y) -> exp(x*cos(y))))[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2))
        @test expand(Zernike{ComplexF64}(), splat((x,y) -> exp(x*cos(y)+im*y)))[SVector(0.1,0.2)] ≈ expand(Zernike(), splat((x,y) -> exp(x*cos(y)+im*y)))[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2)+im*0.2)
        @test expand(Normalized(Zernike()), splat((x,y) -> exp(x*cos(y))))[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2))
        @test expand(Normalized(Zernike()), splat((x,y) -> exp(x*cos(y)+im*y)))[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2)+im*0.2)
        @test expand(Zernike(0.2), splat((x,y) -> exp(x*cos(y)+im*y)))[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2)+im*0.2)

        @testset "evaluation via Clenshaw" begin
            g = (x,y) -> exp(x - 2y) + x*y^3
            for B in (Zernike(), Zernike(1.5), ComplexZernike(), ComplexZernike(0.5), Normalized(Zernike()), Normalized(Zernike(0.2)), Normalized(ComplexZernike()), Normalized(ComplexZernike(0.5)))
                f = expand(B, splat(g))
                c = coefficients(f)
                N = Int(findblock(axes(B,2), last(LazyArrays.colsupport(c))))
                for xy in (SVector(0.1,0.2), SVector(0.0,0.0), SVector(-0.6,0.8), SVector(0.3,-0.9))
                    @test f[xy] isa eltype(f)
                    @test f[xy] ≈ g(xy...)
                    # compare with summing the coefficients times the basis evaluated entry-by-entry
                    @test f[xy] ≈ sum(c[k] * B[xy,k] for k = 1:sum(1:N))
                    @test f[Tuple(xy)] == f[RadialCoordinate(xy)] == f[xy]
                end
                @test_throws BoundsError f[(2.0,0.0)]
                @test_throws BoundsError f[SVector(0.8,0.8)]
            end
            f = expand(cos(exp(10x*y^2)) for (x,y) in UnitDisk())
            @test f[(0.1,0.2)] ≈ cos(exp(10*0.1*0.2^2))

            # coefficients that are not a ModalTrav, including ones whose last block is incomplete
            for N in (2, 3, 4, 7), Z in (Zernike(0.2), ComplexZernike(), Normalized(Zernike()))
                w = randn(sum(1:N)-1)
                xy = SVector(0.3,-0.4)
                @test (Z * [w; zeros(∞)])[xy] ≈ sum(w[k] * Z[xy,k] for k in eachindex(w))
            end
            @test (Zernike() * zeros(∞))[SVector(0.1,0.2)] == 0
        end
    end

    @testset "Jacobi matrices" begin
        # Setup
        α = 10 * rand()
        for Z in (Normalized(Zernike(α)), Zernike(α))
            x, y = coordinates(Z)
            n = 150

            # X tests
            JX = zeros(n,n)
            for j = 1:n
                JX[1:n,j] = (Z \ (x .* Z[:,j]))[1:n]
            end 
            X = Z \ (x .* Z)
            # The Zernike Jacobi matrices are symmetric for the orthonormal polynomials
            @test issymmetric(X) == (Z isa Normalized)
            # Consistency with expansion
            @test X[1:150,1:150] ≈ JX
            # Multiplication by x
            f = Z \ (sin.(x.*y) .+ x.^2 .- y)
            xf = Z \ (x.*sin.(x.*y) .+ x.^3 .- x.*y)
            @test X[Block.(1:20),Block.(1:20)]*f[Block.(1:20)] ≈ xf[Block.(1:20)]

            # Y tests
            JY = zeros(n,n)
            for j = 1:n
                JY[1:n,j] = (Z \ (y .* Z[:,j]))[1:n]
            end 
            Y = Z \ (y .* Z)
            # The Zernike Jacobi matrices are symmetric for the orthonormal polynomials
            @test issymmetric(Y) == (Z isa Normalized)
            # Consistency with expansion
            @test Y[1:150,1:150] ≈ JY
            # Multiplication by y
            f = Z \ (sin.(x.*y) .+ x.^2 .- y)
            yf = Z \ (y.*sin.(x.*y) .+ y .* x.^2 .- y.^2)
            @test Y[Block.(1:20),Block.(1:20)]*f[Block.(1:20)] ≈ yf[Block.(1:20)]
            
            # Multiplication of Jacobi matrices
            @test (X*X)[Block.(1:6),Block.(1:6)] ≈ (X[Block.(1:10),Block.(1:10)]*X[Block.(1:10),Block.(1:10)])[Block.(1:6),Block.(1:6)]
            @test (X*Y)[Block.(1:6),Block.(1:6)] ≈ (X[Block.(1:10),Block.(1:10)]*Y[Block.(1:10),Block.(1:10)])[Block.(1:6),Block.(1:6)]

            # Addition of Jacobi matrices
            @test (X+Y)[Block.(1:6),Block.(1:6)] ≈ X[Block.(1:6),Block.(1:6)]+Y[Block.(1:6),Block.(1:6)]
            @test (Y+Y)[Block.(1:6),Block.(1:6)] ≈ Y[Block.(1:6),Block.(1:6)]+Y[Block.(1:6),Block.(1:6)]
        end

    end

    @testset "Transform" begin
        for b in (0, 0.2, 1), Z in (Zernike(b), Normalized(Zernike(b)))
            Zn = Z[:,Block.(Base.OneTo(3))]
            for k = 1:6
                @test factorize(Zn) \ Z[:,k] ≈ [zeros(k-1); 1; zeros(6-k)]
            end

            x,y = coordinates(Z)
            u = Z * (Z \ exp.(x .* cos.(y)))
            @test u[SVector(0.1,0.2)] ≈ exp(0.1cos(0.2))
        end

        # coefficients differ by the normalization constants
        Z = Zernike(0.2)
        x,y = coordinates(Z)
        f = exp.(x .* cos.(y))
        @test (Z \ f)[1:55] ≈ Normalized(Z).scaling[1:55] .* (Normalized(Z) \ f)[1:55]

        P = plan_transform(Z, Block(5))
        c = BlockedArray(randn(sum(1:5)), 1:5)
        V = [(Z * [c; zeros(∞)])[SVector(𝐱)] for 𝐱 in grid(Z, Block(5))]
        @test P * V ≈ c
    end

    @testset "Laplacian" begin
        # u = r^m*f(r^2) * cos(m*θ)
        # u_r = (m*r^(m-1)*f(r^2) + 2r^(m+1)*f'(r^2)) * cos(m*θ)
        # u_rr = (m*(m-1)*r^(m-2)*f(r^2) + (4m+2)*r^m*f'(r^2) + 2r^(m+1)*f''(r^2)) * cos(m*θ)
        # u_rr + u_r/r + u_θθ/r^2 = (4*(m+1)*f'(r^2) + 2r*f''(r^2)) * r^m * cos(m*θ)
        # t = r^2, dt = 2r * dr, 4*(m+1)*f'(t) + 2sqrt(t)*f''(t) = 4 t^(-m) * d/dt * t^(m+1) f'(t)
        # d/ds * (1-s) * P_n^(1,m)(s) = -n*P_n^(0,m+1)(s)
        # use L^6 and L^6'
        # 2t-1 = s, 2dt = ds


        ℓ, m, b = 6, 2, 1
        x,y = 0.1,0.2
        r = sqrt(x^2+y^2)
        θ = atan(y,x)
        t = r^2
        u = xy -> zernikez(ℓ, m, b, xy)
        ur = r -> zerniker(ℓ, m, b, r)

        f = t -> sqrt(2^(m+b+2-iszero(m))/π) * normalizedjacobip((ℓ-m) ÷ 2, b, m, 2t-1)
        ur = r -> r^m*f(r^2)
        @test ur(r) ≈ normalizedzerniker(ℓ, m, b, r)
        @test f(r^2) ≈ r^(-m) * normalizedzerniker(ℓ, m, b, r)
        # u = xy -> ((x,y) = xy; ur(norm(xy)) * cos(m*atan(y,x)))
        # t = r^2; 4*(m+1)*derivative(f,t) + 4t*derivative2(f,t)

        # @test derivative(ur,r) ≈  m*r^(m-1)*f(r^2) + 2r^(m+1)*derivative(f,r^2)
        # @test derivative2(ur,r) ≈ m*(m-1)*r^(m-2)*f(r^2) + (4m+2)*r^m * derivative(f,r^2) + 4r^(m+2)*derivative2(f,r^2)
        # @test lapr(ur, m, r) ≈ 4*((m+1) * derivative(f,r^2) + r^2*derivative2(f,r^2)) * r^m
        # @test lapr(ur, m, r) ≈ 4*((m+1) * derivative(f,t) + t*derivative2(f,t)) * t^(m/2)


        ℓ, m, b = 1, 1, 1

        f = t -> sqrt(2^(m+b+2-iszero(m))/π) * (1-t) * normalizedjacobip((ℓ-m) ÷ 2, b, m, 2t-1)
        ur = r -> r^m*f(r^2)
        @test ur(r) ≈ (1-r^2) * normalizedzerniker(ℓ, m, b, r)

        D = Derivative(Chebyshev())
        D1 = Normalized(Jacobi(0, m+1)) \ (D * (HalfWeighted{:a}(Normalized(Jacobi(1, m)))))
        D2 = HalfWeighted{:b}(Normalized(Jacobi(1, m))) \ (D * (HalfWeighted{:b}(Normalized(Jacobi(0, m+1)))))

        @test (D1 * D2)[band(0)][1:10] ≈ -((1:∞) .* ((1+m):∞))[1:10]


        ℓ = m = 0; b= 1
        d = -4*((1:∞) .* ((m+1):∞))
        xy = SVector(0.1,0.2)
        # ℓ = m = 0; b= 1
        # u = xy -> (1 - norm(xy)^2) * zernikez(0, 0, 1, xy)
        # @test lap(u, xy...) ≈ Zernike(1)[xy,1] * (-4)

        # u = xy -> (1 - norm(xy)^2) * zernikez(1 , -1, 1, xy)
        # @test lap(u, xy...) ≈ Zernike(1)[xy,2] * (-4) * 1 * 2
        # u = xy -> (1 - norm(xy)^2) * zernikez(1 , 1, 1, xy)
        # @test lap(u, xy...) ≈ Zernike(1)[xy,3] * (-4) * 1 * 2

        # u = xy -> (1 - norm(xy)^2) * zernikez(2 , 0, 1, xy) # eval at 2
        # @test lap(u, xy...) ≈ Zernike(1)[xy,4] * (-4) * 2^2
        # u = xy -> (1 - norm(xy)^2) * zernikez(2 , -2, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,5] * (-4) * 3
        # u = xy -> (1 - norm(xy)^2) * zernikez(2 , 2, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,6] * (-4) * 3

        # u = xy -> (1 - norm(xy)^2) * zernikez(3 , -1, 1, xy) # eval at 2
        # @test lap(u, xy...) ≈ Zernike(1)[xy,7] * (-4) * 2 * 3
        # u = xy -> (1 - norm(xy)^2) * zernikez(3 , 1, 1, xy)
        # @test lap(u, xy...) ≈ Zernike(1)[xy,8] * (-4) * 2 * 3
        # u = xy -> (1 - norm(xy)^2) * zernikez(3 , -3, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,9] * (-4) * 4 * 1
        # u = xy -> (1 - norm(xy)^2) * zernikez(3 , 3, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,10] * (-4) * 4 * 1

        # u = xy -> (1 - norm(xy)^2) * zernikez(4 , 0, 1, xy) # eval at 3
        # @test lap(u, xy...) ≈ Zernike(1)[xy,11] * (-4) * 3^2
        # u = xy -> (1 - norm(xy)^2) * zernikez(4 , -2, 1, xy) # eval at 2
        # @test lap(u, xy...) ≈ Zernike(1)[xy,12] * (-4) * 4 * 2
        # u = xy -> (1 - norm(xy)^2) * zernikez(4 , 2, 1, xy) # eval at 2
        # @test lap(u, xy...) ≈ Zernike(1)[xy,13] * (-4) * 4 * 2
        # u = xy -> (1 - norm(xy)^2) * zernikez(4 , -4, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,14] * (-4) * 5 * 1
        # u = xy -> (1 - norm(xy)^2) * zernikez(4 , 4, 1, xy) # eval at 1
        # @test lap(u, xy...) ≈ Zernike(1)[xy,15] * (-4) * 5 * 1

        for Z in (Zernike(1), Normalized(Zernike(1)))
            WZ = Weighted(Z) # Z weighted by (1-r^2)
            Δ = Laplacian(WZ)
            Δ_Z = Z \ (Δ * WZ)
            @test exp.(Δ_Z)[1:10,1:10] == exp.(Δ_Z[1:10,1:10])

            x,y = coordinates(WZ)
            u = @. (1 - x^2 - y^2) * exp(x*cos(y))
            Δu = @. (-exp(x*cos(y)) * (4 - x*(-5 + x^2 + y^2)cos(y) + (-1 + x^2 + y^2)cos(y)^2 - 4x*y*sin(y) + x^2*(x^2 + y^2-1)*sin(y)^2))
            @test (WZ * (WZ \ u))[SVector(0.1,0.2)] ≈ u[SVector(0.1,0.2)]
            @test (Δ_Z * (WZ \ u))[1:100]  ≈ (Z \ Δu)[1:100]
        end

        @testset "Unweighted" begin
            c = [randn(100); zeros(∞)]
            for b in (0, 0.2), normalize in (identity, Normalized)
                Z = normalize(Zernike(b))
                Z₂ = normalize(Zernike(b+2))
                Δ = Z₂ \ (Laplacian(Z) * Z)
                @test tr(hessian(xy -> (normalize(Zernike{eltype(xy)}(b))*c)[xy], SVector(0.1,0.2))) ≈ (Z₂*(Δ*c))[SVector(0.1,0.2)]
            end
        end
    end

    @testset "Conversion" begin
        xy = SVector(0.1,0.2)

        # orthonormal
        R0 = Normalized(Jacobi(1, 0)) \ Normalized(Jacobi(0, 0))
        R1 = Normalized(Jacobi(1, 1)) \ Normalized(Jacobi(0, 1))
        R2 = Normalized(Jacobi(1, 2)) \ Normalized(Jacobi(0, 2))
        R3 = Normalized(Jacobi(1, 3)) \ Normalized(Jacobi(0, 3))

        Q, Q₁ = Normalized(Zernike()), Normalized(Zernike(1))
        @test Q[xy,Block(1)[1]] ≈ Q₁[xy,Block(1)[1]]/sqrt(2)

        @test Q[xy,Block(2)[1]] ≈ Q₁[xy,Block(2)[1]]*R1[1,1]/sqrt(2)
        @test Q[xy,Block(2)[2]] ≈ Q₁[xy,Block(2)[2]]*R1[1,1]/sqrt(2)

        @test Q[xy,Block(3)[1]] ≈ R0[1:2,2]'*Q₁[xy,getindex.(Block.(1:2:3),1)]/sqrt(2)
        @test Q[xy,Block(3)[2]] ≈ R2[1,1]*Q₁[xy,Block(3)[2]]/sqrt(2)
        @test Q[xy,Block(3)[3]] ≈ R2[1,1]*Q₁[xy,Block(3)[3]]/sqrt(2)

        @test Q[xy,Block(4)[1]] ≈ R1[1:2,2]'*Q₁[xy,getindex.(Block.(2:2:4),1)]/sqrt(2)
        @test Q[xy,Block(4)[2]] ≈ R1[1:2,2]'*Q₁[xy,getindex.(Block.(2:2:4),2)]/sqrt(2)
        @test Q[xy,Block(4)[3]] ≈ R3[1,1]*Q₁[xy,Block(4)[3]]/sqrt(2)
        @test Q[xy,Block(4)[4]] ≈ R3[1,1]*Q₁[xy,Block(4)[4]]/sqrt(2)

        @test Q[xy,Block(5)[1]] ≈ R0[2:3,3]'*Q₁[xy,getindex.(Block.(3:2:5),1)]/sqrt(2)

        # unnormalized
        R0 = Jacobi(1, 0) \ Jacobi(0, 0)
        R1 = Jacobi(1, 1) \ Jacobi(0, 1)
        R2 = Jacobi(1, 2) \ Jacobi(0, 2)

        @test Zernike()[xy,Block(1)[1]] ≈ Zernike(1)[xy,Block(1)[1]]
        @test Zernike()[xy,Block(2)[1]] ≈ Zernike(1)[xy,Block(2)[1]]*R1[1,1]
        @test Zernike()[xy,Block(3)[1]] ≈ R0[1:2,2]'*Zernike(1)[xy,getindex.(Block.(1:2:3),1)]
        @test Zernike()[xy,Block(3)[2]] ≈ R2[1,1]*Zernike(1)[xy,Block(3)[2]]
        @test Zernike()[xy,Block(4)[1]] ≈ R1[1:2,2]'*Zernike(1)[xy,getindex.(Block.(2:2:4),1)]
        @test Zernike()[xy,Block(5)[1]] ≈ R0[2:3,3]'*Zernike(1)[xy,getindex.(Block.(3:2:5),1)]

        R = Zernike(1) \ Zernike()
        @test R[Block.(Base.OneTo(6)), Block.(Base.OneTo(7))] == R[Block.(1:6), Block.(1:7)]

        for (A,B) in ((Zernike(1), Zernike()), (Zernike(2), Zernike()), (Zernike(1.2), Zernike(0.2)),
                      (Normalized(Zernike(1)), Normalized(Zernike())), (Normalized(Zernike(2)), Normalized(Zernike())),
                      (Zernike(), Normalized(Zernike())), (Normalized(Zernike()), Zernike()),
                      (Zernike(1), Normalized(Zernike())), (Normalized(Zernike(2)), Zernike()))
            R = A \ B
            @test B[xy,Block.(1:6)]' ≈ A[xy,Block.(1:6)]'*R[Block.(1:6),Block.(1:6)]
        end
        @test Zernike() \ Zernike() isa Eye
        @test Normalized(Zernike()) \ Normalized(Zernike()) isa Eye
        @test (Zernike() \ Normalized(Zernike()))[1:10,1:10] ≈ Diagonal(Normalized(Zernike()).scaling[1:10])
    end

    @testset "Lowering" begin
        xy = SVector(0.1,0.2)
        r = norm(xy)
        w = 1 - r^2

        # orthonormal
        L0 = Normalized(Jacobi(0, 0)) \ HalfWeighted{:a}(Normalized(Jacobi(1, 0)))
        L1 = Normalized(Jacobi(0, 1)) \ HalfWeighted{:a}(Normalized(Jacobi(1, 1)))
        L2 = Normalized(Jacobi(0, 2)) \ HalfWeighted{:a}(Normalized(Jacobi(1, 2)))

        Q, Q₁ = Normalized(Zernike()), Normalized(Zernike(1))
        @test w*Q₁[xy,Block(1)[1]] ≈ L0[1:2,1]'*Q[xy,getindex.(Block.(1:2:3),1)] / sqrt(2)

        @test w*Q₁[xy,Block(2)[1]] ≈ L1[1:2,1]'*Q[xy,getindex.(Block.(2:2:4),1)]/sqrt(2)
        @test w*Q₁[xy,Block(2)[2]] ≈ L1[1:2,1]'*Q[xy,getindex.(Block.(2:2:4),2)]/sqrt(2)

        @test w*Q₁[xy,Block(3)[1]] ≈ L0[2:3,2]'*Q[xy,getindex.(Block.(3:2:5),1)]/sqrt(2)
        @test w*Q₁[xy,Block(3)[2]] ≈ L2[1:2,1]'*Q[xy,getindex.(Block.(3:2:5),2)]/sqrt(2)
        @test w*Q₁[xy,Block(3)[3]] ≈ L2[1:2,1]'*Q[xy,getindex.(Block.(3:2:5),3)]/sqrt(2)

        # unnormalized: (1-r^2) == (1-s)/2 where s = 2r^2-1
        L0 = Jacobi(0, 0) \ HalfWeighted{:a}(Jacobi(1, 0))
        L1 = Jacobi(0, 1) \ HalfWeighted{:a}(Jacobi(1, 1))
        L2 = Jacobi(0, 2) \ HalfWeighted{:a}(Jacobi(1, 2))

        @test w*Zernike(1)[xy,Block(1)[1]] ≈ L0[1:2,1]'*Zernike()[xy,getindex.(Block.(1:2:3),1)]/2
        @test w*Zernike(1)[xy,Block(2)[1]] ≈ L1[1:2,1]'*Zernike()[xy,getindex.(Block.(2:2:4),1)]/2
        @test w*Zernike(1)[xy,Block(3)[1]] ≈ L0[2:3,2]'*Zernike()[xy,getindex.(Block.(3:2:5),1)]/2
        @test w*Zernike(1)[xy,Block(3)[2]] ≈ L2[1:2,1]'*Zernike()[xy,getindex.(Block.(3:2:5),2)]/2

        L = Zernike() \ Weighted(Zernike(1))
        @test exp.(L)[1:10,1:10] == exp.(L[1:10,1:10])

        for normalize in (identity, Normalized)
            A, B = normalize(Zernike()), normalize(Zernike(1))
            L = A \ Weighted(B)
            @test w*B[xy,Block.(1:5)] ≈ transpose(L[Block.(1:7),Block.(1:5)])*A[xy,Block.(1:7)]

            L = B \ Weighted(B)
            @test w*B[xy,Block.(1:5)] ≈ transpose(L[Block.(1:7),Block.(1:5)])*B[xy,Block.(1:7)]

            B = normalize(Zernike(2))
            L = A \ Weighted(B)
            @test w^2*B[xy,Block.(1:5)] ≈ transpose(L[Block.(1:9),Block.(1:5)])*A[xy,Block.(1:9)]
        end

        L = Zernike() \ Weighted(Normalized(Zernike(1)))
        @test w*Q₁[xy,Block.(1:5)] ≈ transpose(L[Block.(1:7),Block.(1:5)])*Zernike()[xy,Block.(1:7)]
        @test Zernike() \ Weighted(Zernike()) isa Eye
    end

    @testset "broadcastbasis" begin
        𝐱 = SVector(0.1,0.2)
        c = [1; 2; 3; zeros(∞)]
        A,B = Zernike(), Zernike(1)
        @test broadcastbasis(+, A, B) == broadcastbasis(+, B, A) == B
        @test broadcastbasis(+, Zernike(0.5), Zernike(2)) == Zernike(2)
        f,g = A*c, B*c
        @test basis(f+g) == B
        @test (f+g)[𝐱] ≈ (g+f)[𝐱] ≈ f[𝐱] + g[𝐱]
        @test (f-g)[𝐱] ≈ f[𝐱] - g[𝐱]
        @test (expand(A, splat((x,y) -> exp(x*cos(y)))) + expand(B, splat((x,y) -> sin(x+y))))[𝐱] ≈ exp(0.1cos(0.2)) + sin(0.3)

        k = Normalized(A)*c
        @test (k+g)[𝐱] ≈ k[𝐱] + g[𝐱]

        W = Weighted(B)
        @test broadcastbasis(+, B, W) == broadcastbasis(+, W, B) == B
        @test broadcastbasis(+, A, W) == broadcastbasis(+, W, A) == A
        h = W*c
        @test (f+h)[𝐱] ≈ (h+f)[𝐱] ≈ f[𝐱] + h[𝐱]
        @test (g+h)[𝐱] ≈ (h+g)[𝐱] ≈ g[𝐱] + h[𝐱]
    end

    @testset "plotting" begin
        for Z in (Zernike(), Normalized(Zernike()))
            u = Z * [1; 2; zeros(∞)];
            rep = RecipesBase.apply_recipe(Dict{Symbol, Any}(), u);
            g = MultivariateOrthogonalPolynomials.plotgrid(Z[:,1:3])
            @test all(rep[1].args .≈ (first.(g),last.(g),u[g]))
        end

        for W in (Weighted(Zernike(1)), Weighted(Normalized(Zernike(1))))
            u = W * [1; 2; zeros(∞)];
            rep = RecipesBase.apply_recipe(Dict{Symbol, Any}(), u)
            g = MultivariateOrthogonalPolynomials.plotgrid(W[:,1:3])
            @test all(rep[1].args .≈ (first.(g),last.(g),u[g]))
        end
    end

    @testset "sum" begin
        for P in (Zernike(), Normalized(Zernike()))
            x,y = coordinates(P)
            @test sum(expand(P, 𝐱 -> 1)) ≈ π
            @test sum(expand(P, 𝐱 -> let (x,y) = 𝐱; exp(x*cos(y)) end)) ≈ sum(exp.(x.*cos.(y))) ≈ sum(exp.(x.*cos.(y)) for (x,y) in UnitDisk()) ≈ 3.4898933353782744
        end
        Q = Normalized(Zernike())
        @test [sum(Q[:,k] .* Q[:,j]) for k=1:10, j=1:10] ≈ I
        Z = Zernike()
        @test [sum(Z[:,k] .* Z[:,j]) for k=1:10, j=1:10] ≈ Diagonal(inv.(Q.scaling[1:10]).^2)
    end

    @testset "Show" begin
        @test stringmime("text/plain", Zernike()) == "Zernike(0.0)"
    end
end

@testset "ComplexZernike" begin
    xy = SVector(0.1,0.2)
    r,θ = norm(xy), atan(xy[2], xy[1])
    rθ = RadialCoordinate(xy)

    @testset "Basics" begin
        C = ComplexZernike()
        @test C == ComplexZernike(0) == ComplexZernike{ComplexF64}() == ComplexZernike{ComplexF64}(0)
        @test C ≠ ComplexZernike(1)
        @test C ≠ Zernike() && Zernike() ≠ C
        @test C ≡ copy(C)
        @test eltype(C) == ComplexF64
        @test eltype(ComplexZernike(1f0)) == ComplexF32
        @test axes(C) == axes(Zernike())
        @test ClassicalOrthogonalPolynomials.orthogonalityweight(ComplexZernike(0.2)) == ZernikeWeight(0.2)
        @test AbstractQuasiArray{ComplexF32}(ComplexZernike(1)) ≡ AbstractQuasiMatrix{ComplexF32}(ComplexZernike(1)) ≡ ComplexZernike{ComplexF32}(1)
        @test stringmime("text/plain", ComplexZernike()) == "ComplexZernike(0.0)"
        @test stringmime("text/plain", Normalized(ComplexZernike(1))) == "Normalized(ComplexZernike(1.0))"
    end

    @testset "Evaluation" begin
        C = ComplexZernike()
        @test C[rθ,1] ≈ C[xy,1] ≈ 1 ≈ complexzernikez(0, 0, rθ)
        @test C[xy,Block(2)] ≈ [r*exp(-im*θ), r*exp(im*θ)] ≈ [complexzernikez(1, -1, rθ), complexzernikez(1, 1, rθ)]
        @test C[xy,Block(3)] ≈ [2r^2-1, r^2*exp(-2im*θ), r^2*exp(2im*θ)]
        @test C[xy,Block(4)] ≈ [complexzernikez(3, -1, rθ), complexzernikez(3, 1, rθ), complexzernikez(3, -3, rθ), complexzernikez(3, 3, rθ)]
        @test C[xy,1:6] ≈ C[xy,Block.(1:3)]
        for (a,b) in ((0,0), (0.1,0.2), (0,1))
            # same radial parts as Zernike
            @test complexzernikez(5, -3, a, b, rθ) ≈ zerniker(5, 3, a, b, r) * exp(-3im*θ)
            @test complexzernikez(5, 3, a, b, rθ) ≈ zernikez(5, 3, a, b, rθ) + im*zernikez(5, -3, a, b, rθ)
        end

        Q = Normalized(ComplexZernike())
        @test Q[xy,1] ≈ inv(sqrt(π)) ≈ normalizedcomplexzernikez(0, 0, rθ)
        @test Q[xy,Block(2)] ≈ [sqrt(2/π)*r*exp(-im*θ), sqrt(2/π)*r*exp(im*θ)]
        @test Q[xy,Block(4)] ≈ [normalizedcomplexzernikez(3, -1, rθ), normalizedcomplexzernikez(3, 1, rθ), normalizedcomplexzernikez(3, -3, rθ), normalizedcomplexzernikez(3, 3, rθ)]
        @test Q[rθ,Block(4)[3]] ≈ Q[xy,Block(4)[3]] ≈ normalizedcomplexzernikez(3, -3, rθ)
        for b in (0, 0.2, 1)
            C = ComplexZernike(b)
            @test Normalized(C)[xy,Block.(1:10)] ≈ C[xy,Block.(1:10)] .* Normalized(C).scaling[1:55]
        end
    end

    @testset "Orthogonality" begin
        Q = Normalized(ComplexZernike())
        @test [sum(conj(Q[:,k]) .* Q[:,j]) for k=1:10, j=1:10] ≈ I
        C = ComplexZernike()
        @test [sum(conj(C[:,k]) .* C[:,j]) for k=1:10, j=1:10] ≈ Diagonal(inv.(Q.scaling[1:10]).^2)
    end

    @testset "Zernike conversion" begin
        for b in (0, 0.2), normalize in (identity, Normalized)
            Z, C = normalize(Zernike(b)), normalize(ComplexZernike(b))
            R = C \ Z
            @test transpose(Z[xy,Block.(1:6)]) ≈ transpose(C[xy,Block.(1:6)])*R[Block.(1:6),Block.(1:6)]
            R = Z \ C
            @test transpose(C[xy,Block.(1:6)]) ≈ transpose(Z[xy,Block.(1:6)])*R[Block.(1:6),Block.(1:6)]
        end
        # orthonormal bases are related by a unitary matrix
        U = Normalized(ComplexZernike()) \ Normalized(Zernike())
        @test U[Block.(1:5),Block.(1:5)]' * U[Block.(1:5),Block.(1:5)] ≈ I
        # different parameters
        for (A,B) in ((ComplexZernike(1), Zernike()), (Zernike(1), ComplexZernike()))
            R = A \ B
            @test transpose(B[xy,Block.(1:6)]) ≈ transpose(A[xy,Block.(1:6)])*R[Block.(1:6),Block.(1:6)]
        end
    end

    @testset "real/imag" begin
        for b in (0, 0.2)
            Z = ComplexZernike(b)
            @test !isreal(Z)
            R, I = real(Z), imag(Z)
            @test eltype(R) == eltype(I) == Float64
            for 𝐱 in (xy, SVector(0.0,0.0), SVector(-0.6,0.3))
                @test R[𝐱,1:30] ≈ real(Z[𝐱,1:30])
                @test I[𝐱,1:30] ≈ imag(Z[𝐱,1:30])
                @test real.(Z)[𝐱,Block.(1:5)] ≈ real(Z[𝐱,Block.(1:5)])
                @test imag.(Z)[𝐱,Block.(1:5)] ≈ imag(Z[𝐱,Block.(1:5)])

                f = Z * [1; 2im; 3-im; 4+2im; 5im; 6; zeros(∞)]
                @test real(f)[𝐱] ≈ real(f[𝐱])
                @test imag(f)[𝐱] ≈ imag(f[𝐱])
            end
        end
    end

    @testset "broadcastbasis" begin
        𝐱 = SVector(0.1,0.2)
        c = [1; 2im; 3; zeros(∞)]
        A,B,Z = ComplexZernike(), ComplexZernike(1), Zernike()
        @test broadcastbasis(+, A, B) === broadcastbasis(+, B, A) === B
        @test broadcastbasis(+, Z, B) === broadcastbasis(+, B, Z) === B
        @test broadcastbasis(+, Zernike(1), A) === B
        f,g,h = A*c, B*c, Z*[1; 2; 3; zeros(∞)]
        @test basis(f+g) == basis(h+g) == B
        @test (f+g)[𝐱] ≈ (g+f)[𝐱] ≈ f[𝐱] + g[𝐱]
        @test (h+g)[𝐱] ≈ (g+h)[𝐱] ≈ h[𝐱] + g[𝐱]
        @test (h+f)[𝐱] ≈ h[𝐱] + f[𝐱]

        W = Weighted(B)
        @test broadcastbasis(+, B, W) === broadcastbasis(+, W, B) === B
        k = W*c
        @test (g+k)[𝐱] ≈ (k+g)[𝐱] ≈ g[𝐱] + k[𝐱]
    end

    @testset "Conversion and lowering" begin
        w = 1 - r^2
        for (A,B) in ((ComplexZernike(1), ComplexZernike()), (ComplexZernike(1.2), ComplexZernike(0.2)),
                      (Normalized(ComplexZernike(1)), Normalized(ComplexZernike())), (ComplexZernike(), Normalized(ComplexZernike())))
            R = A \ B
            @test transpose(B[xy,Block.(1:6)]) ≈ transpose(A[xy,Block.(1:6)])*R[Block.(1:6),Block.(1:6)]
        end
        @test ComplexZernike() \ ComplexZernike() isa Eye
        @test ComplexZernike() \ Weighted(ComplexZernike()) isa Eye

        for normalize in (identity, Normalized)
            A, B = normalize(ComplexZernike()), normalize(ComplexZernike(1))
            L = A \ Weighted(B)
            @test w*B[xy,Block.(1:5)] ≈ transpose(L[Block.(1:7),Block.(1:5)])*A[xy,Block.(1:7)]
        end
    end

    @testset "expand" begin
        for C in (ComplexZernike(), ComplexZernike(0.2), Normalized(ComplexZernike()))
            @test expand(C, splat((x,y) -> exp(x*cos(y))))[xy] ≈ exp(0.1cos(0.2))
            @test expand(C, splat((x,y) -> exp(x*cos(y)+im*y)))[xy] ≈ exp(0.1cos(0.2)+im*0.2)
            @test expand(C, splat((x,y) -> exp(x+2im*y)))[xy] ≈ exp(0.1+0.4im)
        end

        # coefficients of Zernike and ComplexZernike are related by the conversion
        Z, C = Zernike(0.2), ComplexZernike(0.2)
        x,y = coordinates(C)
        f = exp.(x .* cos.(y) .+ im .* y)
        @test (C \ f)[1:55] ≈ (C \ Z)[1:55,1:55] * (Z \ f)[1:55]
        @test (C \ f)[1:55] ≈ Normalized(C).scaling[1:55] .* (Normalized(C) \ f)[1:55]

        P = plan_transform(C, Block(5))
        c = BlockedArray(randn(ComplexF64, sum(1:5)), 1:5)
        V = [(C * [c; zeros(∞)])[SVector(𝐱)] for 𝐱 in grid(C, Block(5))]
        @test P * V ≈ c
    end

    @testset "Jacobi matrices" begin
        for C in (ComplexZernike(), ComplexZernike(0.3), Normalized(ComplexZernike(0.3)))
            x,y = coordinates(C)
            X = C \ (x .* C)
            Y = C \ (y .* C)
            @test xy[1]*transpose(C[xy,Block.(1:5)]) ≈ transpose(C[xy,Block.(1:6)])*X[Block.(1:6),Block.(1:5)]
            @test xy[2]*transpose(C[xy,Block.(1:5)]) ≈ transpose(C[xy,Block.(1:6)])*Y[Block.(1:6),Block.(1:5)]

            f = C \ (sin.(x.*y) .+ x.^2 .- y)
            @test X[Block.(1:20),Block.(1:21)]*f[Block.(1:21)] ≈ (C \ (x.*sin.(x.*y) .+ x.^3 .- x.*y))[Block.(1:20)]
            @test Y[Block.(1:20),Block.(1:21)]*f[Block.(1:21)] ≈ (C \ (y.*sin.(x.*y) .+ y .* x.^2 .- y.^2))[Block.(1:20)]

            if C isa Normalized
                # multiplication by x is real symmetric and by y is Hermitian
                @test X[Block.(1:6),Block.(1:6)] ≈ real(X[Block.(1:6),Block.(1:6)]) ≈ transpose(X[Block.(1:6),Block.(1:6)])
                @test Y[Block.(1:6),Block.(1:6)] ≈ Y[Block.(1:6),Block.(1:6)]'
            end
        end
    end

    @testset "Laplacian" begin
        for C in (ComplexZernike(1), Normalized(ComplexZernike(1)))
            WC = Weighted(C)
            Δ_C = C \ (Laplacian(WC) * WC)
            x,y = coordinates(WC)
            u = @. (1 - x^2 - y^2) * exp(x*cos(y))
            Δu = @. (-exp(x*cos(y)) * (4 - x*(-5 + x^2 + y^2)cos(y) + (-1 + x^2 + y^2)cos(y)^2 - 4x*y*sin(y) + x^2*(x^2 + y^2-1)*sin(y)^2))
            @test (Δ_C * (WC \ u))[1:100] ≈ (C \ Δu)[1:100]
        end

        c = [randn(ComplexF64, 100); zeros(∞)]
        for b in (0, 0.2), normalize in (identity, Normalized)
            C = normalize(ComplexZernike(b))
            C₂ = normalize(ComplexZernike(b+2))
            Δ = C₂ \ (Laplacian(C) * C)
            f = 𝐱 -> (normalize(ComplexZernike{complex(eltype(𝐱))}(b))*c)[𝐱]
            @test tr(hessian(𝐱 -> real(f(𝐱)), xy)) + im*tr(hessian(𝐱 -> imag(f(𝐱)), xy)) ≈ (C₂*(Δ*c))[xy]
        end

        WC = Weighted(ComplexZernike(1.))
        @test (ComplexZernike(1) \ (Laplacian(WC) * WC))[1:100,1:100] ≈ -(ComplexZernike(1) \ (AbsLaplacian(WC,1.) * WC))[1:100,1:100]
    end

    @testset "sum" begin
        for C in (ComplexZernike(), Normalized(ComplexZernike()))
            @test sum(expand(C, 𝐱 -> 1)) ≈ π
            @test sum(expand(C, splat((x,y) -> exp(x*cos(y))))) ≈ 3.4898933353782744
        end
    end
end

@testset "Fractional Laplacian on Unit Disk" begin
    @testset "Fractional Laplacian on Disk: (-Δ)^(β) == -Δ when β=1" begin
        WZ = Weighted(Zernike(1.))
        Δ = Laplacian(WZ)
        Δ_Z = Zernike(1) \ (Δ * WZ)
        Δfrac = AbsLaplacian(WZ,1.)
        Δ_Zfrac = Zernike(1) \ (Δfrac * WZ)
        @test Δ_Z[1:100,1:100] ≈ -Δ_Zfrac[1:100,1:100]
    end

    @testset "Fractional Laplacian on Disk: Computing f where (-Δ)^(β) u = f" begin
        @testset "Set 1 - Explicitly known constant f" begin
            # set up basis
            β = 1.34
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^β
            # explicit and computed solutions
            fexplicit0(d,α) = 2^α*gamma(α/2+1)*gamma((d+α)/2)/gamma(d/2) # note that here, α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit0(2,2*β) ≈ f[(0.1,0.4)] ≈ f[(0.1137,0.001893)] ≈ f[(0.3721,0.3333)]

            # again for different β
            β = 2.11
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^β
            # computed solution
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit0(2,2*β) ≈ f[(0.14,0.41)] ≈ f[(0.1731,0.091893)] ≈ f[(0.3791,0.333333)]

            # again for different β
            β = 3.14159
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^β
            # computed solution
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit0(2,2*β) ≈ f[(0.14,0.41)] ≈ f[(0.1837,0.101893)] ≈ f[(0.37222,0.2222)]
        end
        @testset "Set 2 - Explicitly known radially symmetric f" begin
            β = 1.1
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β+1)
            # explicit and computed solutions
            fexplicit1(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2)/gamma(d/2)*(1-(1+α/d)*norm(x)^2) # α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit1(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit1(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit1(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]

            # again for different β
            β = 2.71999
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β+1)
            # explicit and computed solutions
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit1(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit1(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit1(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]
        end
        @testset "Set 3 - Explicitly known f, not radially symmetric" begin
            # dependence on x
            β = 2.71999
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β)*x
            # explicit and computed solutions
            fexplicit2(d,α,x) = 2^α*gamma(α/2+1)*gamma((d+α)/2+1)/gamma(d/2+1)*x[1] # α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit2(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit2(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit2(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]

            # different β, dependence on y
            β = 1.91239
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β)*y
            # explicit and computed solutions
            fexplicit3(d,α,x) = 2^α*gamma(α/2+1)*gamma((d+α)/2+1)/gamma(d/2+1)*x[2] # α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit3(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit3(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit3(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]
        end
        @testset "Set 4 - Explicitly known f, different non-radially-symmetric example" begin
            # dependence on x
            β = 1.21999
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β+1)*x
            # explicit and computed solutions
            fexplicit4(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2+1)/gamma(d/2+1)*(1-(1+α/(d+2))*norm(x)^2)*x[1] # α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit4(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit4(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit4(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]

            # different β, dependence on y
            β = 0.141
            Z = Zernike(β)
            WZ = Weighted(Z)
            x,y = coordinates(WZ)
            # generate fractional Laplacian
            Δfrac = AbsLaplacian(WZ,β)
            Δ_Zfrac = Z \ (Δfrac * WZ)
            # define function whose fractional Laplacian is known
            u = @. (1 - x^2 - y^2).^(β+1)*y
            # explicit and computed solutions
            fexplicit5(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2+1)/gamma(d/2+1)*(1-(1+α/(d+2))*norm(x)^2)*x[2] # α = 2*β
            f = Z*(Δ_Zfrac*(WZ \ u))
            # compare
            @test fexplicit5(2,2*β,(0.94,0.01)) ≈ f[(0.94,0.01)]
            @test fexplicit5(2,2*β,(0.14,0.41)) ≈ f[(0.14,0.41)]
            @test fexplicit5(2,2*β,(0.221,0.333)) ≈ f[(0.221,0.333)]
        end

        @testset "Fractional Poisson equation on Disk: Comparison with explicitly known solutions" begin
            @testset "Set 1 - Radially symmetric solution" begin
                # define basis
                β = 1.1812
                Z = Zernike(β)
                WZ = Weighted(Z)
                xy = axes(WZ,1)
                x,y = coordinates(WZ)
                # generate fractional Laplacian
                Δfrac = AbsLaplacian(WZ,β)
                Δ_Zfrac = Z \ (Δfrac * WZ)
                # define function whose fractional Laplacian is known
                uexplicit = @. (1 - x^2 - y^2).^(β+1)
                uexplicitcfs = WZ \ uexplicit
                # RHS
                RHS(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2)/gamma(d/2)*(1-(1+α/d)*norm(x)^2) # α = 2*β
                RHScfs = Z \ @. RHS.(2,2*β,xy)
                # compute solution
                ucomputed = Δ_Zfrac \ RHScfs
                @test uexplicitcfs[1:100] ≈ ucomputed[1:100]
            end
            @testset "Set 2 - Non-radially-symmetric solutions" begin
                # dependence on y
                β = 0.98812
                Z = Zernike(β)
                WZ = Weighted(Z)
                xy = axes(WZ,1)
                x,y = coordinates(WZ)
                # generate fractional Laplacian
                Δfrac = AbsLaplacian(WZ,β)
                Δ_Zfrac = Z \ (Δfrac * WZ)
                # define function whose fractional Laplacian is known
                uexplicit = @. (1 - x^2 - y^2).^(β+1)*y
                uexplicitcfs = WZ \ uexplicit
                # RHS
                RHS2(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2+1)/gamma(d/2+1)*(1-(1+α/(d+2))*norm(x)^2)*x[2] # α = 2*β
                RHS2cfs = Z \ @. RHS2.(2,2*β,xy)
                # compute solution
                ucomputed = Δ_Zfrac \ RHS2cfs
                @test uexplicitcfs[1:100] ≈ ucomputed[1:100]

                # different β, dependence on x
                β = 0.506
                Z = Zernike(β)
                WZ = Weighted(Z)
                xy = axes(WZ,1)
                x,y = coordinates(WZ)
                # generate fractional Laplacian
                Δfrac = AbsLaplacian(WZ,β)
                Δ_Zfrac = Z \ (Δfrac * WZ)
                # define function whose fractional Laplacian is known
                uexplicit = @. (1 - x^2 - y^2).^(β+1)*x
                uexplicitcfs = WZ \ uexplicit
                # RHS
                RHS3(d,α,x) = 2^α*gamma(α/2+2)*gamma((d+α)/2+1)/gamma(d/2+1)*(1-(1+α/(d+2))*norm(x)^2)*x[1] # α = 2*β
                RHS3cfs = Z \ @. RHS3.(2,2*β,xy)
                # compute solution
                ucomputed = Δ_Zfrac \ RHS3cfs
                @test uexplicitcfs[1:100] ≈ ucomputed[1:100]
            end
        end
    end
end
