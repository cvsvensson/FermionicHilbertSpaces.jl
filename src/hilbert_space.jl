"""
    GenericHilbertSpace(label, basisstates[, state_index])
    GenericHilbertSpace{B}(label, basisstates[, state_index])

Atomic Hilbert space whose basis states are given explicitly by `basisstates`, indexed by integers.
`label` identifies the space, and an operator acts on it if the operator's mode equals `label`, as in `GenericHilbertSpace(c[1], states)` for a field `c`.
`state_index` gives the integer index of a basis state. It is either an `AbstractDict` from basis states
to indices, or a function that takes a basis state and returns its index. By default it is a dictionary
built from `basisstates`.

`B` is the basis-state type and defaults to `eltype(basisstates)`. When `B` is given and `basisstates`
is an `AbstractVector` or `Tuple`, its elements are converted to `B`.
"""
struct GenericHilbertSpace{B,L,S,SI} <: AbstractAtomicHilbertSpace{B}
    label::L
    basisstates::S
    state_index::SI
    GenericHilbertSpace{B,L,S,SI}(label, basisstates, state_index) where {B,L,S,SI} = new{B,L,S,SI}(label, basisstates, state_index)
end
GenericHilbertSpace(label, basisstates, args...) = GenericHilbertSpace{eltype(basisstates)}(label, basisstates, args...)
function GenericHilbertSpace{B}(label, basisstates) where B
    states = _convert_basisstates(B, basisstates)
    return GenericHilbertSpace{B}(label, states, position_dict(states))
end
function GenericHilbertSpace{B}(label, basisstates, state_index) where B
    states = _convert_basisstates(B, basisstates)
    GenericHilbertSpace{B,typeof(label),typeof(states),typeof(state_index)}(label, states, state_index)
end
_convert_basisstates(::Type{B}, states::Union{AbstractVector,BasisStates}) where B = convert(AbstractVector{B}, _stored_states(states))::AbstractVector{B}
_convert_basisstates(::Type{B}, states::Tuple) where B = map(s -> convert(B, s)::B, states)
_convert_basisstates(::Type, states) = states
Base.:(==)(H1::GenericHilbertSpace, H2::GenericHilbertSpace) = H1 === H2 || (H1.label == H2.label && H1.basisstates == H2.basisstates)
Base.hash(H::GenericHilbertSpace, h::UInt) = hash((H.label, H.basisstates), h)
basisstates(H::GenericHilbertSpace) = H.basisstates isa AbstractVector ? BasisStates(H, H.basisstates) : H.basisstates
dim(H::GenericHilbertSpace) = length(H.basisstates)
Base.@propagate_inbounds basisstate(ind::Integer, H::GenericHilbertSpace) = H.basisstates[ind]
_state_index(state::B, H::GenericHilbertSpace{B,<:Any,<:Any,<:AbstractDict}) where B = get(H.state_index, state, 0)
_state_index(state::B, H::GenericHilbertSpace{B}) where {B} = H.state_index(state)
atomic_id(H::GenericHilbertSpace) = H.label
add_tag(H::GenericHilbertSpace, tag) = GenericHilbertSpace(tag_label(H.label, tag), H.basisstates, H.state_index)

@testitem "GenericHilbertSpace, ProductSpace" begin
    using FermionicHilbertSpaces: Kets, fast_path
    using LinearAlgebra
    H1 = GenericHilbertSpace(:A, [:a, :b])
    custom_state_index(s) = begin
        s == :c && return 1
        s == :d && return 2
        return 0
    end
    H2 = GenericHilbertSpace(:B, (:c, :d), custom_state_index)
    @test all(state_index(b, H1) == n for (n, b) in enumerate(basisstates(H1)))
    @test all(state_index(b, H2) == n for (n, b) in enumerate(basisstates(H2)))

    # Basis-state type parameter
    @test GenericHilbertSpace(:a, [1, 2, 3]) == GenericHilbertSpace{Int}(:a, [1, 2, 3])
    @test GenericHilbertSpace(:a, [1, 2, 3]) isa GenericHilbertSpace{Int}
    Hf64 = GenericHilbertSpace{Float64}(:a, [1, 2])
    @test Hf64 isa GenericHilbertSpace{Float64}
    @test basisstates(Hf64) == [1.0, 2.0] && eltype(basisstates(Hf64)) == Float64
    @test state_index(2.0, Hf64) == 2
    Ht = GenericHilbertSpace{Float64}(:t, (1, 2), s -> Int(s))
    @test basisstates(Ht) === (1.0, 2.0)
    @test state_index(2.0, Ht) == 2
    @test GenericHilbertSpace(:r, 1:3) isa GenericHilbertSpace{Int,Symbol,UnitRange{Int}}

    P = tensor_product(H1, H2)
    @test dim(P) == dim(H1) * dim(H2)
    @test 2 * I(2) == partial_trace(1.0 * I(4), P => H1)

    @test embed(I, H1 => P) == I(4)

    @fermions f
    Hf = hilbert_space(f, 1:2)
    P2 = tensor_product(Hf, H1, H2)
    @test dim(P2) / dim(H1) * I(2) == partial_trace(1.0 * I(dim(P2)), P2 => H1)

    P3 = tensor_product(Hf, P)
    @test P3 == P2
    @test_throws ArgumentError tensor_product(Hf, P2)

    # GenericHilbertSpace does not define internal_rep/physical_rep,
    # so constrained product spaces must dispatch through the slow operator path.
    Hmixed = tensor_product(constrain_space(Hf, NumberConservation()), H1)
    @test ismissing(fast_path(Hmixed))
    vg = Kets(H1)
    opg = vg(:a) * vg(:b)'
    op = opg * (f[1]' * f[1])
    M = representation(op, Hmixed)
    Mexpected = embed(representation(opg, H1), H1 => Hmixed) *
                embed(representation(f[1]' * f[1], Hf), Hf => Hmixed)
    @test M == Mexpected

    # A group without states, in any position
    @spin s 1 // 2
    Hempty = GenericHilbertSpace(s, Int[])
    for H in (tensor_product(Hf, Hempty), tensor_product(Hempty, Hf))
        @test size(representation(f[1]' * f[1] + s[:z], H)) == (0, 0)
    end
end

@testitem "Invalid space inputs" begin
    @test_throws ArgumentError GenericHilbertSpace(:a, [1, 1, 2])
    @majoranas γ
    @test_throws ArgumentError hilbert_space(γ, [1, 1])
    @test_throws ArgumentError hilbert_space(γ, [1, 2, 2, 3])
    @test dim(hilbert_space(γ, [1, 2, 3, 4])) == 4
    @fermions f
    @test_throws ArgumentError hilbert_space(f, 1:2, NumberConservation(1; weights = [1, 2, 3]))
    @test_throws ArgumentError hilbert_space(f, 1:2, NumberConservation(1; weights = [1]))
    @test dim(hilbert_space(f, 1:2, NumberConservation(2; weights = [1, 2]))) == 1
    @test_throws ArgumentError constrain_space(hilbert_space(f, 1:2), NumberConservation(2; weights = [1, 2]))
    @test_throws ArgumentError hilbert_space(f, [f[1]])
    using FermionicHilbertSpaces: Kets
    @spin s
    @test_throws ArgumentError Kets(hilbert_space(s, 1))("up")
    @test_throws ArgumentError Kets(hilbert_space(s, 0))("down")
    @test Kets(hilbert_space(s, 1 // 2))("up") == Kets(hilbert_space(s, 1 // 2))("1/2")
end


"""
    dim(H)

Return the Hilbert-space dimension of `H`, i.e. the number of basis states. A product space with more than `typemax(Int)` states and a fermionic space of more than 62 modes give a wider integer. A fermionic space whose Fock states are stored in an integer type too narrow for its modes throws an `OverflowError`.
"""
dim(H::AbstractHilbertSpace) = Int(length(basisstates(H)))


@testitem "Hilbert space subsystem and ordering" begin
    import FermionicHilbertSpaces: isorderedsubsystem, issubsystem
    @fermions f
    # Simple Hilbert spaces
    H = hilbert_space(f, [1, 2, 3])
    Hsub1 = hilbert_space(f, [1, 2])
    Hsub2 = hilbert_space(f, [2, 3])
    Hsub3 = hilbert_space(f, [2, 1])
    Hsub4 = hilbert_space(f, [3, 2])
    Hsub5 = hilbert_space(f, [4])

    # issubsystem
    @test issubsystem(Hsub1, H)
    @test issubsystem(Hsub2, H)
    @test !issubsystem(Hsub5, H)

    # isorderedsubsystem
    @test isorderedsubsystem(Hsub1, H)
    @test !isorderedsubsystem(Hsub3, H)
    @test !isorderedsubsystem(Hsub4, H)
    @test !isorderedsubsystem(Hsub5, H)

    # ispartition and isorderedpartition
    import FermionicHilbertSpaces: ispartition, isorderedpartition
    # Partition of Hilbert spaces (as required by isorderedpartition(Hs, H))
    H = hilbert_space(f, [1, 2, 3])
    Hs1 = [hilbert_space(f, [1]), hilbert_space(f, [2, 3])]
    Hs2 = [hilbert_space(f, [2]), hilbert_space(f, [1, 3])]
    Hs3 = [hilbert_space(f, [1, 2, 3])]
    Hs4 = [hilbert_space(f, [1]), hilbert_space(f, [2])]
    @test ispartition(Hs1, H)
    @test ispartition(Hs2, H)
    @test !ispartition(Hs4, H)
    @test isorderedpartition(Hs1, H)
    @test isorderedpartition(Hs3, H)
    @test !isorderedpartition(Hs4, H)
end


statetype(::AbstractHilbertSpace{F}) where F = F
statetype(::Nothing) = Nothing

@testitem "Subregion of fermionic spaces with conservation laws" begin
    using FermionicHilbertSpaces: atomic_factors
    @fermions f
    H = hilbert_space(f, [1, 2, 3])
    Hsub = hilbert_space(f, [1, 2])
    Hsubcons = subregion(Hsub, H)
    @test atomic_factors(Hsubcons) == atomic_factors(Hsub)

    focks = [FockNumber(1), FockNumber(3)]
    HF = hilbert_space(f, [1, 2], focks)
    HFsub = subregion(hilbert_space(f, [1]), HF)
    @test basisstates(HFsub) == [FockNumber(1)]

    constraint = ParityConservation()
    HS = hilbert_space(f, [1, 2], constraint)
    HSsub = subregion(hilbert_space(f, [1]), HS)
    @test all(in([FockNumber(0), FockNumber(1)]), basisstates(HSsub))
    # Error on non-subsystem
    @test_throws ArgumentError subregion(hilbert_space(f, [4]), H)
end


@testitem "Hilbert space printing" begin
    # Check that printing of Hilbert spaces doesn't error
    using FermionicHilbertSpaces
    io = IOBuffer()
    @fermions f
    H_simple = hilbert_space(f, 1:3)
    @test begin
        show(io, H_simple)
        true
    end
    # FockHilbertSpace
    focks = [FockNumber(0), FockNumber(1), FockNumber(2)]
    H_fock = hilbert_space(f, 1:2, focks)
    @test begin
        show(io, H_fock)
        true
    end
    # SymmetricFockHilbertSpace
    qn = ParityConservation()
    H_sym = hilbert_space(f, 1:2, qn)
    @test begin
        show(io, H_sym)
        true
    end
    @test !occursin('\n', sprint(show, FermionicHilbertSpaces.Axes(H_sym, H_simple)))
    @majoranas γ
    @test !occursin('\n', sprint(show, hilbert_space(γ, 1:4); context = :compact => true))
end

@testitem "Complementary system" begin
    using FermionicHilbertSpaces: complementary_subsystem
    @fermions f
    H = hilbert_space(f, 1:4)
    H1 = hilbert_space(f, 1:2, NumberConservation(1))
    H2 = complementary_subsystem(H, H1)
    H20 = hilbert_space(f, 3:4, NumberConservation(1))
    H2qn = constrain_space(H2, NumberConservation(1))
    @test dim(H2) == 4
    @test dim(H20) == 2
    @test H20 == H2qn
end
