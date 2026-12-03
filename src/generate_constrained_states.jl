abstract type AbstractBranchConstraint <: AbstractConstraint end
"""
    BranchConstraint(f)

Constraint for pruning branches while generating basis states.
`f(partial_state, depth, spaces) -> Bool` is evaluated during
backtracking by [`generate_states`](@ref), after the state at position `depth`
has been assigned. Entries after `depth` in `partial_state` have not yet been
assigned.

Returning `true` continues exploring the branch, while returning `false`
prunes it. The callback should therefore accept partial states and reject a
branch only when no valid completion can satisfy the constraint.

`tensor_product(spaces; constraint)` prunes with the given `spaces`. `constrain_space(H, constraint)`
instead keeps the states of `H` for which `f` accepts every prefix, with `spaces` the [`factors`](@ref) of `H`.
"""
struct BranchConstraint{F, H} <: AbstractBranchConstraint
    f::F
    spaces::H # the spaces that `f` is called with, or `missing` for the factors of the constrained space
end
BranchConstraint(f) = BranchConstraint(f, missing)
supports_branch_pruning(::BranchConstraint) = true
supports_filtering(::BranchConstraint) = true
supports_sector_grouping(::BranchConstraint) = false
supply_missing_constraint_info(constraint::BranchConstraint{<:Any, Missing}, space, spaces) = BranchConstraint(constraint.f, spaces)
supply_missing_constraint_info(constraint::BranchConstraint, space, spaces) = constraint
map_spaces(f, c::BranchConstraint) = BranchConstraint(c.f, _map_spaces(f, c.spaces))
branch_constraint(constraint::BranchConstraint, space) = constraint
"""
    valid_branch(constraint, partial_state, depth, spaces) -> Bool

Return `true` if the branch should be explored, `false` to prune.
For a `BranchConstraint` this calls `constraint.f(partial_state, depth, spaces)`.
"""
valid_branch(constraint::BranchConstraint, partial_state, depth, spaces) = constraint.f(partial_state, depth, spaces)
valid_branch(constraint::ProductConstraint, partial_state, depth, spaces) = all(Iterators.map(c -> valid_branch(c, partial_state, depth, spaces), constraint.constraints))

process_partial(::Nothing, partial_state, depth, spaces) = nothing
process_partial(processor, partial_state, depth, spaces) = processor(partial_state, depth, spaces)

"""
    generate_states(spaces, constraints; partial_processor=nothing, process_result=(state, space) -> state)

Generate all tensor product states from `spaces` satisfying `constraint`.
Uses backtracking with pruning via `valid_branch`.

`partial_processor(partial_state, depth, spaces)` is called whenever a branch is accepted.
`process_result(full_state, spaces)` can transform each completed state before storing it.
"""
function generate_states(spaces, constraint, full_space::AbstractHilbertSpace{B}; partial_processor = nothing) where {B}
    offsets = code_offsets(full_space, spaces)
    if !isnothing(offsets)
        codes = eltype(full_space.radices)[]
        generate!((_, code) -> push!(codes, code), spaces, constraint, partial_processor, offsets)
        return ProductCodes(full_space, codes)
    end
    mapper = state_mapper(full_space, spaces)
    process_result = (state, spaces) -> only(first(combine_states(state, mapper)))
    valid_final_state = if isconstrained(full_space)
        state -> !iszero(state_index(state, full_space)) # This might be redundant, if full_space is always constructed to only include valid states
    else
        state -> true
    end
    return generate_states(spaces, constraint, B; process_result, valid_final_state, partial_processor)
end
# For each of `spaces`, the contribution of each of its states to the codes of `full_space` (see `ProductCodes`), if each
# space covers consecutive groups of `full_space` and has codes in their radices.
code_offsets(full_space, spaces) = nothing
function code_offsets(full_space::ProductSpace, spaces)
    offsets = map(space -> _code_offsets(full_space, space), spaces)
    return any(isnothing, offsets) ? nothing : Vector{eltype(full_space.radices)}[offsets...]
end
function _code_offsets(full_space, space)
    gs = groups(space)
    p = findfirst(==(first(gs)), full_space.factors)
    range = something(p, 0):(something(p, 0) + length(gs) - 1)
    !isnothing(p) && last(range) <= length(full_space.factors) && all(map(==, gs, full_space.factors[range])) || return nothing
    codes = _group_codes(space, full_space.radices[range])
    return isnothing(codes) ? nothing : collect(codes .* _code_stride(full_space.radices, p))
end
# The codes of the states of `space` in the mixed radix `radices` of its groups, or `nothing` if it has no such codes.
# The code of a state of a single group is its digit.
function _group_codes(space, radices)
    T = eltype(radices)
    coords = code_coordinates(space)
    !isnothing(coords) && coords.radices == radices && return T.(coords.codes)
    length(radices) == 1 || return nothing
    group = only(groups(space))
    statetype(space) <: statetype(group) || return nothing
    return space == group ? (zero(T):(T(dim(group)) - one(T))) : T[state_index(s, group) - 1 for s in basisstates(space)]
end
default_process_result(state, spaces) = copy(state)
function generate_states(spaces, constraint, ::Type{B} = Any; partial_processor = nothing, process_result = default_process_result, valid_final_state = state -> true) where {B}
    results = B[]
    emit = (partial, _) -> (state = process_result(partial, spaces); valid_final_state(state) && push!(results, state))
    generate!(emit, spaces, constraint, partial_processor, [zeros(Int, length(basisstates(space))) for space in spaces])
    return results
end
# Calls `emit(partial, code)` for each accepted state, where `code` sums `offsets[depth][i]` over the positions `i` of its
# substates in their spaces.
function generate!(emit, spaces, constraint, partial_processor, offsets)
    partial = Vector{Union{statetype.(spaces)...}}(undef, length(spaces))
    backtrack!(emit, partial, spaces, 1, branch_constraint(constraint, spaces), partial_processor, offsets, zero(eltype(first(offsets))))
    return nothing
end

function backtrack!(emit, partial, spaces, depth, constraint, partial_processor, offsets, code)
    if depth > length(spaces)
        emit(partial, code)
        return
    end
    for (i, state) in enumerate(basisstates(spaces[depth]))
        partial[depth] = state
        if valid_branch(constraint, partial, depth, spaces)
            process_partial(partial_processor, partial, depth, spaces)
            backtrack!(emit, partial, spaces, depth + 1, constraint, partial_processor, offsets, code + offsets[depth][i])
        end
    end
end

# Accepts a state exactly when `generate_states` over `spaces` would reach it: the prefixes are replayed
# in order, so that entries after `depth` are unassigned as during the search.
function filter_function(constraint::BranchConstraint, space::AbstractHilbertSpace)
    spaces = ismissing(constraint.spaces) ? factors(space) : constraint.spaces
    mapper = state_mapper(space, spaces)
    T = Union{statetype.(spaces)...}
    return function replay(state)
        partial = Vector{T}(undef, length(spaces))
        for (depth, substate) in enumerate(unique_split_state(state, mapper))
            partial[depth] = substate
            constraint.f(partial, depth, spaces) || return false
        end
        return true
    end
end

_normalize_constraint_values(values::AbstractVector) = values
_normalize_constraint_values(values::Tuple) = values
_normalize_constraint_values(value) = [value]
_normalize_constraint_values(::Missing) = missing


hilbert_space(space::AbstractHilbertSpace) = space
function _subspace_positions(subspaces, allspaces)
    space_ids = map(collect ∘ atom_ids, allspaces) # collect, since spaces may be given as symbols
    return map(subspaces) do subspace
        pos = findfirst(==(collect(atom_ids(subspace))), space_ids)
        isnothing(pos) && throw(ArgumentError("All subspaces of a constraint must be present in the generated space, but `$subspace` is not."))
        pos
    end
end
# The contribution of each space is a table over its states, and a modulus `m` is pruned by the residues it allows.
function _sum_terms(c::AbstractAdditiveConstraint, allspaces)
    allowed, m = _normalize_constraint_values(allowed_values(c)), modulus(c)
    S = _sum_type(allowed)
    spaces = constraint_spaces(c)
    positions = ismissing(spaces) ? eachindex(allspaces) : _subspace_positions(map(hilbert_space, spaces), allspaces)
    tables = map(enumerate(positions)) do (k, p)
        table = [_summand(S, contribution(c, k, s)) for s in basisstates(allspaces[p])]
        isempty(table) && throw(ArgumentError("Cannot build an `AdditiveConstraint` from a space with no basis states."))
        table
    end
    targets = isnothing(m) ? allowed : filter(r -> label(c, r) in allowed, 0:(m - 1))
    return (; constant = zero(S), positions = [[p] for p in positions], strides = [[1] for _ in positions], tables, allowed = targets, modulus = something(m, 0))
end
# Whether a sum in `lo:hi` can equal one of the sorted `targets`, or, with a nonzero modulus `m`, be congruent to one.
function _reachable(lo, hi, targets, m)
    iszero(m) || return any(r -> lo + mod(r - lo, m) <= hi, targets)
    i = searchsortedfirst(targets, lo)
    return i <= length(targets) && targets[i] <= hi
end
# Integer contributions are summed in the allowed values' type promoted with `Int`, with a checked
# conversion, since `UInt + Int` is a `UInt` and negative sums would wrap around.
_sum_type(allowed_values) = promote_type(eltype(allowed_values), Int)
_sum_type(::Missing) = Int
_summand(S, x::Integer) = convert(S, x)
_summand(S, x) = x


@testitem "generate_states with BranchConstraint" begin
    using FermionicHilbertSpaces: generate_states, BranchConstraint, AdditiveConstraint, basisstate, hilbert_space, _bit, CombineFockNumbersProcessor, constrain_space, quantumnumbers, particle_number, combine_states

    # Define a simple constraint: only allow states where the first space is in its first basis state
    @fermions f
    H1 = hilbert_space(f, 1:1)  # Basis states: |0>, |1>
    H2 = hilbert_space(f, 2:2)  # Basis states: |0>, |1>
    Hs = (H1, H2)

    constraint = BranchConstraint((partial, depth, spaces) -> partial[1] == basisstate(1, H1))
    states = generate_states((H1, H2), constraint)

    # Should only get states where the first space is in its first basis state (|0>)
    expected = [[basisstate(1, H1), basisstate(1, H2)], [basisstate(1, H1), basisstate(2, H2)]]
    @test sort(states) == sort(expected)

    # Partial and full processors are both applied
    visited_depths = Int[]
    process_result = CombineFockNumbersProcessor{FockNumber{Int}}()
    states_as_int = map(f -> f.f, generate_states(
        Hs,
        BranchConstraint((partial, depth, spaces) -> true);
        partial_processor=(partial, depth, spaces) -> push!(visited_depths, depth),
        process_result))
    @test count(==(1), visited_depths) == 2
    @test count(==(2), visited_depths) == 4
    @test sort(states_as_int) == [0x00, 0x01, 0x02, 0x03]


    masks = [0b1010, 0b0101]
    allowed_ones = [[0], [2]]
    Hs = [hilbert_space(f, n:n) for n in 1:5]
    c1 = NumberConservation(allowed_ones[1], [Hs[2], Hs[4]])
    c2 = NumberConservation(allowed_ones[2], [Hs[1], Hs[3]])
    constraint = c1 * c2
    states = generate_states(Hs, constraint)
    # verify particle numbers 
    for state in states
        @test count_ones(state[2].f) + count_ones(state[4].f) in allowed_ones[1]
        @test count_ones(state[1].f) + count_ones(state[3].f) in allowed_ones[2]
    end
    states = generate_states(Hs, constraint; process_result) #Now for states combined into focknumbers
    for state in states
        @test count_ones(state.f & masks[1]) in allowed_ones[1]
        @test count_ones(state.f & masks[2]) in allowed_ones[2]
    end

    cons2 = NumberConservation(allowed_ones[1], [Hs[2], Hs[4]]) * NumberConservation(allowed_ones[2], [Hs[1], Hs[3]])
    @test states == generate_states(Hs, cons2; process_result)

    @test all([[[0], [2]], [[1], [1]], [[0], [0]], [[2], [2]]]) do allowed
        c1 = NumberConservation(allowed[1], [Hs[2], Hs[4]])
        c2 = NumberConservation(allowed[2], [Hs[1], Hs[3]])
        constraint = c1 * c2
        states = generate_states(Hs, constraint; process_result)
        for state in states
            count_ones(state.f & masks[1]) in allowed[1] || return false
            count_ones(state.f & masks[2]) in allowed[2] || return false
        end
        true
    end


    # Test that large number of modes works
    N = 80
    H = hilbert_space(f, 1:N)
    allowed_ones = [[0, 1], [-1, 0], [2]]
    constraint = prod(NumberConservation(allowed) for allowed in allowed_ones)
    states = generate_states(FermionicHilbertSpaces.atomic_factors(H), constraint, H)
    @test all(s -> s.f >= 0, states)

    weights = [Int.(floor.(2sin.(1:N))), Int.(sign.((1:N) .- div(N, 2))), ones(Int, N)]
    constraint = prod(NumberConservation(allowed, missing, w) for (allowed, w) in zip(allowed_ones, weights))
    states = generate_states(FermionicHilbertSpaces.atomic_factors(H), constraint, H)
    @test all(s -> s.f >= 0, states)

    H = tensor_product(Hs)
    additive = AdditiveConstraint([1];
        spaces=(Hs[1], Hs[2], Hs[3]),
        maps=(s -> 2 * particle_number(s),
            s -> -particle_number(s),
            s -> particle_number(s))
    )
    numcon = NumberConservation([1], (Hs[1], Hs[2], Hs[3]), (2, -1, 1))
    Hnum = tensor_product(Hs; constraint=numcon)
    Hadd = tensor_product(Hs; constraint=additive)
    @test Hnum == Hadd
    # states = generate_states(Hs, additive, H; process_result)
    @test all(state -> begin
        n1 = count_ones(state.f & 0b00001)
        n2 = count_ones(state.f & 0b00010)
        n3 = count_ones(state.f & 0b00100)
        2n1 - n2 + n3 == 1
    end, basisstates(Hadd))

    additive_with_shared_function = AdditiveConstraint([0, 2]; spaces=(Hs[4], Hs[5]), maps=particle_number)
    states = generate_states(Hs, additive_with_shared_function; process_result)
    @test all(state -> begin
        n4 = count_ones(state.f & 0b01000)
        n5 = count_ones(state.f & 0b10000)
        n4 + n5 in (0, 2)
    end, states)

    Hc = tensor_product(Hs; constraint=additive)
    @test collect(quantumnumbers(Hc)) == [1]

    compound = additive * AdditiveConstraint([1]; spaces=(Hs[4], Hs[5]), maps=particle_number)
    states = generate_states(Hs, compound; process_result)
    @test all(state -> begin
        n1 = count_ones(state.f & 0b00001)
        n2 = count_ones(state.f & 0b00010)
        n3 = count_ones(state.f & 0b00100)
        n4 = count_ones(state.f & 0b01000)
        n5 = count_ones(state.f & 0b10000)
        2n1 - n2 + n3 == 1 && n4 + n5 == 1
    end, states)

    # Test with composite and mixed spaces
    H1 = hilbert_space(f, 1:2)
    H2 = hilbert_space(f, 3:3)
    @boson b
    Hb = hilbert_space(b, 3)
    H = tensor_product((H1, H2, Hb))
    mapper = FermionicHilbertSpaces.state_mapper(H, (H1, H2, Hb))
    constraint = NumberConservation(1)
    _states = generate_states((H1, H2, Hb), constraint)
    states = map(s -> only(first(combine_states(s, mapper))), _states)
    states2 = basisstates(constrain_space(H, constraint))
    @test Set(states) == Set(states2)
end
@testitem "BranchConstraint keeps the same states when filtering as when pruning" begin
    using FermionicHilbertSpaces: FilterConstraint, particle_number
    @fermions f
    H = hilbert_space(f, 1:6)
    blockade = BranchConstraint((p, d, s) -> d == 1 || count_ones(p[d].f) + count_ones(p[d - 1].f) < 2)
    @test Set(basisstates(hilbert_space(f, 1:6, blockade))) == Set(basisstates(constrain_space(H, blockade)))
    @test dim(constrain_space(H, NumberConservation(2) * BranchConstraint((p, d, s) -> false))) == 0

    Hup, Hdn = hilbert_space(f, 1:3), hilbert_space(f, 4:6)
    balanced = BranchConstraint((p, d, s) -> d == 1 || particle_number(p[1]) == particle_number(p[2]))
    reference = constrain_space(H, FilterConstraint(allequal; maps = particle_number, spaces = (Hup, Hdn)))
    @test Set(basisstates(tensor_product(Hup, Hdn; constraint = balanced))) == Set(basisstates(reference))
end

@testitem "Additive constraints on subsets of mixed spaces" begin
    using FermionicHilbertSpaces: AdditiveConstraint, particle_number
    @fermions f
    @spin s1 1
    @spin s2 1 // 2
    @boson b
    Hs = (hilbert_space(f[1]), hilbert_space(s1), hilbert_space(b, 3), hilbert_space(f[2]), hilbert_space(s2))
    H = tensor_product(Hs)
    spin_sum = AdditiveConstraint([1 // 2, 3 // 2]; spaces=(Hs[5], Hs[2]), maps=(s -> s.m, s -> 2 * s.m))
    weighted = NumberConservation([1, 2], (Hs[4], Hs[3]), (1, 2))
    bool_count = AdditiveConstraint([2]; spaces = (Hs[1], Hs[4]), maps = s -> isodd(particle_number(s)))
    for constraint in (spin_sum, weighted, bool_count, spin_sum * weighted)
        expected = basisstates(constrain_space(H, constraint))
        @test !isempty(expected)
        @test Set(basisstates(tensor_product(Hs; constraint))) == Set(expected)
    end
    unsigned_and_negative = AdditiveConstraint([-2, 1]; spaces = Hs[1:2], maps = (s -> UInt(particle_number(s)), s -> Int(2s.m)))
    H12 = tensor_product(Hs[1:2])
    expected = filter(s -> particle_number(s.states[1]) + Int(2s.states[2].m) in (-2, 1), collect(basisstates(H12)))
    @test Set(basisstates(tensor_product(Hs[1:2]; constraint = unsigned_and_negative))) == Set(expected)
    @test Set(basisstates(constrain_space(H12, unsigned_and_negative))) == Set(expected)
    unrepresentable = AdditiveConstraint([0]; spaces = Hs[1:2], maps = (s -> typemax(UInt), s -> Int(2s.m)))
    @test_throws InexactError tensor_product(Hs[1:2]; constraint = unrepresentable)
    @test_throws InexactError constrain_space(H12, unrepresentable)
    Hfs = map(hilbert_space, (f[1], f[2], f[3]))
    weighted_all = NumberConservation([2]; weights=(1, 2, 1))
    @test Set(basisstates(tensor_product(Hfs; constraint=weighted_all))) == Set(FockNumber.([0b010, 0b101]))
end
@testitem "AdditiveConstraint without allowed values keeps all sectors" begin
    using FermionicHilbertSpaces: AdditiveConstraint
    @spins S 1 // 2
    Hs = [hilbert_space(S[k]) for k in 1:3]
    H = tensor_product(Hs; constraint = AdditiveConstraint(missing; maps = s -> s.m))
    full = collect(basisstates(tensor_product(Hs)))
    @test dim(H) == length(full)
    for qn in quantumnumbers(H)
        @test Set(basisstates(sector(qn, H))) == Set(filter(s -> sum(x -> x.m, s.states) == qn, full))
    end
end
