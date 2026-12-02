atomic_factors(op::AbstractSym) = throw(ArgumentError("The operator `$op` is not a space. Use `hilbert_space(...)` to construct the space it acts on."))
# The unconstrained product of `spaces`.
function product_space(spaces)
    atoms = collect(Iterators.flatten(Iterators.map(atomic_factors, spaces)))
    ids = unique(map(group_id, atoms))
    allunique(Iterators.flatten(map(_members, ids))) || throw(ArgumentError("Some of the spaces describe the same degrees of freedom in different ways, so they cannot be combined, got the supports $ids."))
    factors = map(ids) do id
        group = map(identity, filter(a -> group_id(a) == id, atoms))
        any(_acts_by_matrix, group) || return combine_into_group(id, group)
        # A space whose basis is given in another space is a factor by itself, whatever kind its groups are
        length(group) == 1 ? only(group) : throw(ArgumentError("`$(first(filter(_acts_by_matrix, group)))` cannot be combined with other spaces of its groups. Build it on all of them."))
    end
    space = if length(factors) == 1
        only(factors)
    else
        ProductSpace(Tuple(factors))
    end
    return space
end
"""
    tensor_product(spaces...; constraint=NoConstraint())
    tensor_product(spaces; constraint=NoConstraint())

Construct the composite Hilbert space from the spaces in `spaces`, with optional keyword argument `constraint`.
The sectors of the factors combine, unless `constraint` labels sectors.

Spaces of the same group, such as fermions of one `@fermions` basis, merge into one factor where
the group first appears. The first factor varies fastest, so an operator `A` on the first of two spaces has the matrix
`kron(I, A)`; use `embed` to build it.

```jldoctest
julia> using FermionicHilbertSpaces; @fermions f;

julia> H = tensor_product(hilbert_space(f, 1:1), hilbert_space(f, 2:2));

julia> state_index("10", H)
2
```
"""
tensor_product(spaces...; kwargs...) = tensor_product(spaces; kwargs...)
tensor_product(H::AbstractHilbertSpace; kwargs...) = tensor_product((H,); kwargs...)
function tensor_product(spaces; @nospecialize(constraint = NoConstraint()))
    constraint = as_constraint(constraint)
    constraint, symmetry = _split_symmetry(constraint)
    isnothing(symmetry) || return constrain_space(tensor_product(spaces; constraint), symmetry)
    if length(spaces) == 1
        return constrain_space(only(spaces), constraint)
    end
    space = product_space(spaces)
    constrained = any(isconstrained, spaces)
    # Only computed when needed, since a large product space has no `basisstates`, and `generate_states` does not use them
    all_states() = constrained ? _find_combined_states(space, spaces) : basisstates(space)
    labels = _combined_sector_constraint(spaces)
    if constraint == NoConstraint()
        !ismissing(labels) && return sector_space(space, all_states(), sector_function(labels, space), labels)
        return constrained ? ConstrainedSpace(space, all_states()) : space
    end

    constraint = supply_missing_constraint_info(constraint, space, spaces)
    supports_branch_pruning(constraint) || return constrain_states(space, constraint, all_states(), nothing, labels)
    return constrain_states(space, constraint, generate_states(spaces, constraint, space), unpruned_part(constraint), labels)
end

size_compatible(m, H) = size(m) == ntuple(_ -> dim(H), ndims(m))
size_compatible(m, ax::Axes) = size(m) == map(dim, ax.spaces)
size_compatible(m::UniformScaling, H) = true
size_compatible(m::UniformScaling, ax::Axes) = length(ax.spaces) == 2 && ax.spaces[1] == ax.spaces[2]
check_size(m, H) = size_compatible(m, H) || throw(DimensionMismatch("Expected an array of size $(ntuple(_ -> dim(H), ndims(m))), got $(size(m))."))
kron_sizes_compatible(ms, Hs) = length(ms) == length(Hs) && all(size_compatible(m, H) for (m, H) in zip(ms, Hs))
check_kron_sizes(ms, Hs) = kron_sizes_compatible(ms, Hs) || throw(ArgumentError("`ms` must have one array per space in `Hs`, with sizes matching their dimensions, got sizes $(map(m -> m isa UniformScaling ? m : size(m), ms)) and dimensions $(map(dim, Hs))."))

@testitem "Kron size compatibility and error handling" begin
    using LinearAlgebra, Random
    import FermionicHilbertSpaces: kron_sizes_compatible
    Random.seed!(1234)
    @fermions a
    H1 = hilbert_space(a, 1:2)
    H2 = hilbert_space(a, 3:3)
    H3 = hilbert_space(a, 4:6)
    Hs = [H1, H2, H3]
    ms = m1, m2, m3 = [rand(dim(H), dim(H)) for H in Hs]
    vs = v1, v2, v3 = [rand(dim(H)) for H in Hs]
    @test kron_sizes_compatible(ms, Hs)
    @test kron_sizes_compatible([I, I, m3], Hs)
    @test !kron_sizes_compatible(ms, reverse(Hs))
    @test !kron_sizes_compatible([I, I, m2], Hs)
    @test kron_sizes_compatible(vs, Hs)
    @test !kron_sizes_compatible(vs, reverse(Hs))
    @test_throws ArgumentError generalized_kron(ms, reverse(Hs))
    H12 = tensor_product(H1, H2)
    m_too_large = rand(dim(H12) + 1, dim(H12) + 1)
    @test_throws DimensionMismatch partial_trace(m_too_large, H12 => H1)

    Hfull = hilbert_space(a, 1:4)
    c = representation(a[1], H1)
    @test_throws ArgumentError generalized_kron((c,), (H1,) => Hfull)

    H123 = tensor_product(Hs)
    for ms_wrong in (ms[1:2], [ms; [m1]]), op in (tensor_product, generalized_kron)
        @test_throws ArgumentError op(ms_wrong, Hs => H123)
        @test_throws ArgumentError op(Hs => H123)(ms_wrong...)
    end
    @test_throws ArgumentError tensor_product(vs[1:2], Hs => H123)
    @test_throws DimensionMismatch embed(rand(3, 3), H1 => H123)
    @test_throws ArgumentError tensor_product((rand(3, 3), m2, m3), Hs => H123)
end

"""
    generalized_kron(ms, Hs, H::AbstractHilbertSpace=tensor_product(Hs))
    generalized_kron(ms, Hs => H)
    generalized_kron(Hs => H)  # -> function of ms

Compute the fermionic tensor product of the matrices or vectors `ms` on the spaces `Hs`, as an array on `H`.
Each local basis operator is written as a product of single-mode factors, and the factors of all spaces are multiplied
in the mode order of `H`, so the result does not depend on the order of `ms`. It equals `tensor_product(ms, Hs => H)`
when each space covers consecutive modes of `H` and `Hs` is listed in that order; see
[Tensor products of arrays](@ref tensor_product_arrays). Use `tensor_product` for product states and local observables.
Unless `projection=true`, throws an `ArgumentError` if the result has weight outside `H`.
`ms` can be dense GPU arrays, for which `alg` defaults to [`NoScalarIndexingAlg`](@ref).
"""
function generalized_kron(ms, Hs, H::AbstractHilbertSpace = tensor_product(Hs); alg = default_indexing_alg(first(ms)), kwargs...)
    check_kron_sizes(ms, Hs)
    _check_kron_alg(alg)
    if alg isa NoScalarIndexingAlg
        ispartition(Hs, H) || throw(ArgumentError("The spaces $Hs must split $H into subsystems that contain each of its atoms exactly once."))
        return _kron_by_gather(ms, Hs, H, false; kwargs...)
    end
    N = ndims(first(ms))
    mout = allocate_tensor_product_result(ms, Hs, H)
    extend_state = state_mapper(H, Hs)
    if N == 1
        return generalized_kron_vec!(mout, Tuple(ms), Tuple(Hs), H, extend_state; kwargs...)
    elseif N == 2
        return generalized_kron_mat!(mout, Tuple(ms), Tuple(Hs), H, extend_state; kwargs...)
    end
    throw(ArgumentError("Only 1D or 2D arrays are supported, got $(N)D."))
end

_check_kron_alg(alg) = alg isa Union{ScalarIndexingAlg, NoScalarIndexingAlg} ||
    throw(ArgumentError("`generalized_kron` and `tensor_product` support `alg = ScalarIndexingAlg()` or `NoScalarIndexingAlg()`, got $alg."))

generalized_kron(Hs::Pair; kwargs...) = (ms...) -> generalized_kron(ms, Hs; kwargs...)
generalized_kron(ms, Hs::Pair; kwargs...) = generalized_kron(ms, first(Hs), last(Hs); kwargs...)

uniform_to_sparse_type(::Type{UniformScaling{T}}) where {T} = SparseMatrixCSC{T,Int}
uniform_to_sparse_type(::Type{T}) where {T} = T
function allocate_tensor_product_result(ms, Hs, H)
    T = Base.promote_eltype(ms...)
    N = ndims(first(ms))
    types = map(uniform_to_sparse_type ∘ typeof, ms)
    MT = Base.promote_op(kron, types...)
    Nout = dim(H)
    _mout = Zeros(T, ntuple(j -> Nout, N))
    try
        convert(MT, _mout)
    catch
        Array(_mout)
    end
end

tensor_product_iterator(m::SparseArrays.AbstractSparseVecOrMat, ::AbstractHilbertSpace) = zip(findnz(m)[1:2]...)
tensor_product_iterator(m::AbstractArray, ::AbstractHilbertSpace) = CartesianIndices(m)
tensor_product_iterator(::UniformScaling, H::AbstractHilbertSpace) = diagind(I(length(basisstates(H))), IndexCartesian())

"""
    _foreach_kron_term(op, inds, ms, Hs, H, extend_state; phase_factors, projection)

Kernel shared by the dense and sparse generalized matrix kron. Calls `op(K1, K2, v)` for each
output matrix element in `H`, where `v` is the product of the selected input elements, the
recombination weights and the phase factor. `inds` supplies one row/column index pair per
local matrix. Terms whose column state is not in `H` are skipped. When `projection=false`, a
nonzero term from a state of `H` to a state that is not in `H` throws `ArgumentError`.
"""
function _foreach_kron_term(op, inds, ms::Tuple, Hs::Tuple, H::AbstractHilbertSpace, extend_state;
        phase_factors = true, projection = false
    )
    pfh = phase_factors ? kron_phase_factor(extend_state) : (f1, f2) -> 1
    for I in inds
        I1 = map(i -> i[1], I)
        I2 = map(i -> i[2], I)
        state1 = map(basisstate, I1, Hs)
        state2 = map(basisstate, I2, Hs)
        fullstates1, amps1 = combine_states(state1, extend_state)
        fullstates2, amps2 = combine_states(state2, extend_state)
        v = prod(ntuple(i -> ms[i][I1[i], I2[i]], length(ms)))
        for (fullstate2, w2) in zip(fullstates2, amps2)
            K2 = state_index(fullstate2, H)
            iszero(K2) && continue
            for (fullstate1, w1) in zip(fullstates1, amps1)
                K1 = state_index(fullstate1, H)
                if iszero(K1)
                    (projection || iszero(v)) && continue
                    throw(ArgumentError("The state `$fullstate2` is mapped to `$fullstate1`, which is not in the full Hilbert space. Pass `projection=true` to drop such terms."))
                end
                op(K1, K2, w1 * w2 * v * pfh(fullstate1, fullstate2))
            end
        end
    end
    return nothing
end

function generalized_kron_mat!(mout::AbstractMatrix{T}, ms::Tuple, Hs::Tuple, H::AbstractHilbertSpace, extend_state; phase_factors::Bool = true, projection = false) where {T}
    fill!(mout, zero(T))
    inds = Base.product(map(tensor_product_iterator, ms, Hs)...)
    _foreach_kron_term(inds, ms, Hs, H, extend_state; phase_factors, projection) do K1, K2, v
        mout[K1, K2] += v
    end
    return mout
end

function generalized_kron_mat!(mout::SparseMatrixCSC{T}, ms::Tuple, Hs::Tuple, H::AbstractHilbertSpace, extend_state; phase_factors::Bool = true, projection = false) where {T}
    inds = Base.product(map(tensor_product_iterator, ms, Hs)...)
    Is, Js, Vs = Int[], Int[], T[]
    sizehint!(Is, length(inds))
    sizehint!(Js, length(inds))
    sizehint!(Vs, length(inds))
    _foreach_kron_term(inds, ms, Hs, H, extend_state; phase_factors, projection) do K1, K2, v
        push!(Is, K1)
        push!(Js, K2)
        push!(Vs, v)
    end
    return mout .= SparseArrays.sparse!(Is, Js, Vs, size(mout, 1), size(mout, 2))
end

"""
    _foreach_kron_vec_term(op, inds, ms, Hs, H, extend_state; phase_factors, projection)

Kernel for the generalized vector kron. Calls `op(K, v)` for each output vector entry in `H`,
where `v` is the product of the selected input entries, the recombination weight and the
phase factor. When `projection=false`, a nonzero term on a state that is not in `H` throws
`ArgumentError`.
"""
function _foreach_kron_vec_term(op, inds, ms::Tuple, Hs::Tuple, H::AbstractHilbertSpace, extend_state;
        phase_factors = true, projection = false
    )
    mapper = state_mapper(H, Hs)
    pfu = phase_factors ? phase_factor_u(mapper) : state -> 1
    for I in inds
        TI = Tuple(I)
        fock = map(basisstate, TI, Hs)
        states, amps = combine_states(fock, extend_state)
        v = mapreduce((i1, m) -> m[i1], *, TI, ms)
        for (fullfock, w) in zip(states, amps)
            K = state_index(fullfock, H)
            if iszero(K)
                (projection || iszero(v)) && continue
                throw(ArgumentError("The state `$fullfock` is not in the full Hilbert space."))
            end
            op(K, w * v * pfu(fullfock))
        end
    end
    return nothing
end

function generalized_kron_vec!(mout, ms::Tuple, Hs::Tuple, H::AbstractHilbertSpace, extend_state; phase_factors = true, projection = false)
    fill!(mout, zero(eltype(mout)))
    inds = CartesianIndices(Tuple(map(length ∘ basisstates, Hs)))
    _foreach_kron_vec_term(inds, ms, Hs, H, extend_state; phase_factors, projection) do K, v
        mout[K] += v
    end
    return mout
end


@testitem "Vector tensor product of a fermion group split across spin-carrying targets" begin
    using LinearAlgebra
    @fermions f
    @spin s 1 // 2
    Hs1 = tensor_product(hilbert_space(f, 2:2), hilbert_space(s))
    Hs2 = hilbert_space(f, 1:1)
    H = tensor_product(hilbert_space(f, 1:2), hilbert_space(s))
    rep(op, H) = representation(op, H, Matrix)
    # the fermion vacuum with the given amplitudes on the spin states
    function vacuum(H, n, amplitudes)
        v = zeros(dim(H))
        v[findall(iszero, diag(rep(n, H)))] .= amplitudes
        v
    end
    ψ1 = rep(f[2]', Hs1) * vacuum(Hs1, f[2]' * f[2], [0.6, 0.8])
    ψ2 = rep(f[1]', Hs2) * vacuum(Hs2, f[1]' * f[1], [1.0])
    reference = rep(f[2]', H) * (rep(f[1]', H) * vacuum(H, f[1]' * f[1] + f[2]' * f[2], [0.6, 0.8]))
    @test tensor_product((ψ1, ψ2), (Hs1, Hs2), H) ≈ reference
end

@testitem "generalized_kron_vec! direct call" begin
    using Random
    Random.seed!(1234)
    @fermions a
    H1 = hilbert_space(a, 1:1)
    H2 = hilbert_space(a, 2:3)
    Hs = (H1, H2)
    H = tensor_product(Hs)

    v1 = rand(ComplexF64, dim(H1))
    v2 = rand(ComplexF64, dim(H2))
    v2 = FermionicHilbertSpaces.project_on_parity(v2, H2, 1)
    mout = zeros(ComplexF64, dim(H))
    mapper = FermionicHilbertSpaces.state_mapper(H, Hs)
    rho1 = v1 * v1'
    rho2 = v2 * v2'

    v12 = FermionicHilbertSpaces.generalized_kron_vec!(mout, (v1, v2), Hs, H, mapper)
    @test v12 ≈ tensor_product((v1, v2), Hs, H)
    @test v12 ≈ generalized_kron((v1, v2), Hs, H)

    rho12 = tensor_product((rho1, rho2), Hs, H)
    rho_v12 = v12 * v12'
    @test rho12 ≈ rho_v12 # only true because we projected v2 to a definite parity sector

    ## test mixed spaces
    @boson b
    Hb = hilbert_space(b, 2)
    Hmix = tensor_product(H1, Hb)
    H = tensor_product(H1, H2, Hb)
    vb = rand(ComplexF64, dim(Hb))
    vmix = tensor_product((v1, vb), (H1, Hb) => Hmix)
    v12b = tensor_product((v1, v2, vb), (H1, H2, Hb) => H)
    vmix2 = tensor_product((vmix, v2), (Hmix, H2) => H)
    @test v12b ≈ vmix2

    # test error handling for missing states
    @fermions a
    H1 = hilbert_space(a, 1:1)
    H2 = hilbert_space(a, 2:2)
    Hfull = tensor_product(H1, H2)                    # |00>, |01>, |10>, |11>
    H = hilbert_space(a, 1:2, NumberConservation(1))  # only |01>, |10>
    v1 = rand(ComplexF64, dim(H1))
    v2 = rand(ComplexF64, dim(H2))
    # the combinations |00> and |11> do not exist in H
    @test_throws ArgumentError generalized_kron((v1, v2), (H1, H2) => H)
end

@testitem "generalized_kron of more than two factors on mixed spaces" begin
    rep(op, H) = representation(op, H, Matrix)
    @fermions f
    @spins S 1 // 2
    @boson b
    HS = hilbert_space(S, 1:2)
    Hb = hilbert_space(b, 2)
    ms = (rand(2, 2), rand(2, 2), rand(2, 2))
    Hs = (factors(HS)..., Hb)
    @test generalized_kron(ms, Hs => tensor_product(HS, Hb)) ≈ tensor_product(ms, Hs => tensor_product(HS, Hb))

    # the local factors are multiplied in the mode order of H
    spaces = (hilbert_space(f, [1, 4]), hilbert_space(f, [2, 5]), hilbert_space(f, 3:3), hilbert_space(S[1]), Hb)
    ops = (f[1]' * f[4], f[2]' * f[5], f[3], S[1][:x], b')
    H = tensor_product(hilbert_space(f, 1:5), hilbert_space(S[1]), Hb)
    @test generalized_kron(map(rep, ops, spaces), spaces => H) ≈ rep(f[1]' * f[2]' * f[3] * f[4] * f[5] * S[1][:x] * b', H)
end

@testitem "Tensor products of arrays by gather" begin
    import FermionicHilbertSpaces: NoScalarIndexingAlg
    using LinearAlgebra
    alg = NoScalarIndexingAlg()
    @fermions f
    @fermions g
    @boson b
    H = tensor_product(hilbert_space(f, 1:3), hilbert_space(g, 1:2), hilbert_space(b, 2))
    Hs = (tensor_product(hilbert_space(f, [1, 3]), hilbert_space(g, 2:2)), hilbert_space(b, 2), tensor_product(hilbert_space(f, 2:2), hilbert_space(g, 1:1)))
    ms = map(Hk -> rand(ComplexF64, dim(Hk), dim(Hk)), Hs)
    vs = map(Hk -> rand(ComplexF64, dim(Hk)), Hs)
    for (op, xs) in ((generalized_kron, ms), (tensor_product, ms), (tensor_product, vs)), phase_factors in (true, false)
        @test op(xs, Hs => H; alg, phase_factors) ≈ op(xs, Hs => H; phase_factors)
    end
    @test_throws ArgumentError generalized_kron((ms[1], I, ms[3]), Hs => H; alg)
    @test_throws ArgumentError tensor_product(ms, Hs => H; alg = :fast)
end

"""
    tensor_product(ms, Hs, H::AbstractHilbertSpace; kwargs...)
    tensor_product(ms, Hs => H; kwargs...)
    tensor_product(Hs => H; kwargs...)

Compute the ordered product of the fermionic embeddings of the matrices `ms` in the spaces `Hs` into the space `H`.
If `H` is unconstrained, `tensor_product((A, B), (HA, HB) => H) == embed(A, HA => H) * embed(B, HB => H)`.
If `H` is constrained, the result is the ordered product on the unconstrained space restricted to `H`, as `representation`
of the corresponding symbolic product. Terms that take a state of `H` outside `H` throw an `ArgumentError` unless `projection=true`,
which drops them. A matrix on a constrained space in `Hs` acts as zero on states outside that space.
For vectors, the result is the product state: if each `ms[k] = ψₖ|0⟩` with `ψₖ` an operator on the modes of `Hs[k]`,
the result is `ψ₁ψ₂⋯|0⟩`. Swapping two odd states flips the sign.
`kwargs` can be passed a bool `phase_factors`. The last form returns a function of `ms`.
`Hs => H` reads input => output; see [Pair arguments](@ref pair_convention).
`ms` can be dense GPU arrays, for which `alg` defaults to [`NoScalarIndexingAlg`](@ref).
"""
function tensor_product(ms::Union{<:AbstractVector, <:Tuple}, Hs, H::AbstractHilbertSpace; alg = default_indexing_alg(first(ms)), kwargs...)
    # See eq. 26 in J. Phys. A: Math. Theor. 54 (2021) 393001
    _check_kron_alg(alg)
    if all(_issquare, ms)
        check_kron_sizes(ms, Hs)
        alg isa NoScalarIndexingAlg && ispartition(Hs, H) && return _kron_by_gather(ms, Hs, H, true; kwargs...)
        # on an unconstrained space, the product of embeddings is used
        isconstrained(H) || return mapreduce(((m, fine_basis),) -> embed(m, fine_basis, H; alg, kwargs...), *, zip(ms, Hs))
        return ordered_product(Tuple(ms), Tuple(Hs), H; kwargs...)
    elseif all(_isket, ms)
        return generalized_kron(map(vec, ms), Hs, H; alg, kwargs...)
    elseif all(_isbra, ms)
        # All matrices are row vectors, so we can treat them as vectors and then reshape the result
        return transpose(generalized_kron(map(vec, ms), Hs, H; alg, kwargs...))
    end
    throw(ArgumentError("The elements of `ms` must be either all square matrices, all column vectors or all row vectors, got sizes $(map(size, ms))."))
end

# Entry (K1, K2) of the result is the product of the entries of `ms` at the indices in `Hs` of the parts of the
# states K1 and K2 of `H`, times a phase, so the result is one broadcast. A vector is a matrix with one column.
# With `ordered` the phase is that of the ordered product of embeddings. `Hs` must be a partition of `H`.
function _kron_by_gather(ms, Hs, H, ordered; phase_factors = true, projection = false)
    ms, Hs = map(_gather_input, Tuple(ms)), Tuple(Hs)
    isvec = ndims(first(ms)) == 1
    mapper = state_mapper(H, Hs)
    states = basisstates(H)
    inds = map(state -> map(state_index, unique_split_state(state, mapper), Hs), states)
    present = map(I -> !any(iszero, I), inds)
    u = phase_factors && (isvec || ordered) ? map(phase_factor_u(mapper), states) : true
    bits = phase_factors && !isvec ? map(state -> _kron_phase_bits(mapper, state, ordered), states) : [()]
    adapt(A) = _adapt_like(first(ms), A)
    rows, w, bits = adapt((map(I -> max.(I, 1), inds), Int8.(present .* u), bits))
    cols, wc = isvec ? adapt(([map(Returns(1), Hs)], Int8[1])) : (rows, w)
    col(A) = reshape(A, 1, :)
    if !projection && count(present) < prod(dim, Hs)
        # The nonzero products of entries in the columns of `H` are counted, and those that also have their row in `H`.
        nonzero = map(m -> .!iszero.(m), ms)
        counts = map(nz -> sum(nz; dims = 1), nonzero)
        from_H = sum(_masked_mul.(.!iszero.(col(wc)), _entry_prod.(Ref(counts), Ref(map(Returns(1), Hs)), col(cols))))
        within_H = sum(_masked_mul.(.!iszero.(w .* col(wc)), _entry_prod.(Ref(nonzero), rows, col(cols))))
        from_H == within_H || throw(ArgumentError("The tensor product has weight outside `H`. Pass `projection=true` to drop such terms."))
    end
    out = _masked_mul.(w .* col(wc) .* _kron_sign.(bits, col(bits)), _entry_prod.(Ref(ms), rows, col(cols)))
    return isvec ? vec(out) : out
end
_gather_input(m) = m
_gather_input(::UniformScaling) = throw(ArgumentError("`UniformScaling` is not supported with `alg = NoScalarIndexingAlg()`."))
_entry_prod(ms, I, J) = prod(map((m, i, j) -> m[i, j], ms, I, J))
_kron_sign(b1, b2) = isodd(sum(map((p1, p2) -> count_ones(p2[1] & (p1[2] ⊻ p2[2])), b1, b2); init = 0)) ? Int8(-1) : Int8(1)

# Apply the factors right to left to each basis state of H. Only the final states are looked up in H.
function ordered_product(ms, Hs, H; phase_factors = true, projection = false)
    factors = map(ms, Hs) do m, Hk
        complement = complementary_subsystem(H, Hk)
        mapper = state_mapper(H, isnothing(complement) ? (Hk,) : (Hk, complement))
        phase = phase_factors && !isnothing(complement) ? kron_phase_factor(mapper) : (f1, f2) -> 1
        (sparse(m isa UniformScaling ? m(dim(Hk)) : m), Hk, mapper, phase)
    end
    return _ordered_product(factors, H, promote_type(Int, Base.promote_eltype(ms...)), projection)
end
function _ordered_product(factors, H, ::Type{T}, projection) where {T}
    Is, Js, Vs = Int[], Int[], T[]
    for (K2, state) in enumerate(basisstates(H))
        _apply_factors(factors, state, 1) do fullstate, v
            K1 = state_index(fullstate, H)
            if iszero(K1)
                (projection || iszero(v)) && return
                throw(ArgumentError("The product takes a state of the Hilbert space to `$fullstate`, which is not in it. Pass `projection=true` to drop such terms."))
            end
            push!(Is, K1)
            push!(Js, K2)
            push!(Vs, v)
        end
    end
    return sparse(Is, Js, Vs, dim(H), dim(H))
end

_apply_factors(op, ::Tuple{}, state, v) = op(state, v)
function _apply_factors(op::F, factors, state, v) where {F}
    m, Hk, mapper, phase = last(factors)
    for (parts, w) in zip(split_state(state, mapper)...)
        j = state_index(first(parts), Hk)
        iszero(j) && continue
        for p in nzrange(m, j)
            newstates, ws = combine_states((basisstate(rowvals(m)[p], Hk), Base.tail(parts)...), mapper)
            for (newstate, w2) in zip(newstates, ws)
                _apply_factors(op, Base.front(factors), newstate, v * w * w2 * nonzeros(m)[p] * phase(newstate, state))
            end
        end
    end
end

_issquare(m) = size(m, 1) == size(m, 2)
_issquare(m::UniformScaling) = true
_isket(m::AbstractVecOrMat) = ndims(m) == 1 || (ndims(m) == 2 && size(m, 2) == 1)
_isket(m::UniformScaling) = false
_isbra(m::AbstractVecOrMat) = ndims(m) == 2 && size(m, 1) == 1
_isbra(m::UniformScaling) = false

tensor_product(ms::Union{<:AbstractVector,<:Tuple}, HsH::Pair{<:Any,<:AbstractHilbertSpace}; kwargs...) = tensor_product(ms, first(HsH), last(HsH); kwargs...)
tensor_product(HsH::Pair{<:Any,<:AbstractHilbertSpace}; kwargs...) = (ms...) -> tensor_product(ms, first(HsH), last(HsH); kwargs...)

@testitem "Ordered product on constrained spaces" begin
    @fermions f
    H1, H3 = hilbert_space(f, 1:1), hilbert_space(f, 3:3)
    cdag1, c3 = representation(f[1]', H1), representation(f[3], H3)
    H = hilbert_space(f, 1:4, NumberConservation(2))
    @test tensor_product((cdag1, c3), (H1, H3) => H) ≈ representation(f[1]' * f[3], H)
    @test tensor_product((c3, cdag1), (H3, H1) => H) ≈ representation(f[3] * f[1]', H)
    @test_throws ArgumentError tensor_product((cdag1, c3'), (H1, H3) => H)
    Hs = hilbert_space(f, 1:4, NumberConservation(1:3))
    @test tensor_product((cdag1, c3), (H1, H3) => Hs) ≈ representation(f[1]' * f[3], Hs)
    H13, H24 = hilbert_space(f, [1, 3]), hilbert_space(f, [2, 4])
    cdag3, c2 = representation(f[3]', H13), representation(f[2], H24)
    @test tensor_product((cdag3, c2), (H13, H24) => H) ≈ representation(f[3]' * f[2], H)

    @bosons b
    Hb = hilbert_space(b, 1:3, 3)
    B1, B3 = factors(Hb)[1], factors(Hb)[3]
    HbN = constrain_space(Hb, NumberConservation(2))
    @test tensor_product((representation(b[1]', B1), representation(b[3], B3)), (B1, B3) => HbN) ≈ representation(b[1]' * b[3], HbN)
end

function partial_trace(v::AbstractVector, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace; complement = Base.inferencebarrier(complementary_subsystem(H, Hsub)), alg = default_partial_trace_alg(v, Hsub, H, complement), kwargs...)
    alg isa NoScalarIndexingAlg && return _partial_trace_by_gather(v, H, Hsub, complement; kwargs...)
    return partial_trace(vec_to_density_matrix(v), H, Hsub; complement, alg, kwargs...)
end
function _partial_trace_by_gather(m, H, Hsub, complement; projection = false, phase_factors = true)
    check_size(m, H)
    if isnothing(complement)
        φ = change_basis(m, H, Hsub; projection, alg = NoScalarIndexingAlg())
        return m isa AbstractVector ? φ * φ' : φ
    end
    return _partial_trace_by_gather(m, H, Hsub, complement, _partial_trace_mapper(H, Hsub, complement); projection, phase_factors)
end
_partial_trace_by_gather(::UniformScaling, H, Hsub, complement, mapper; kwargs...) = throw(ArgumentError("`UniformScaling` is not supported with `alg = NoScalarIndexingAlg()`."))
function _partial_trace_by_gather(m, H, Hsub, complement, mapper; projection = false, phase_factors = true)
    splits = _full_partial_trace_splits(H, Hsub, complement, mapper, phase_factors)
    projection || _check_covered(m, _covered_states(splits), _copied_support_on)
    return _gather_partial_trace(m, splits, dim(Hsub), dim(complement))
end
function partial_trace(m, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace; complement = Base.inferencebarrier(complementary_subsystem(H, Hsub)), alg = default_partial_trace_alg(m, Hsub, H, complement), kwargs...)
    check_size(m, H)
    alg isa NoScalarIndexingAlg && return _partial_trace_by_gather(m, H, Hsub, complement; kwargs...)
    isnothing(complement) && return Base.inferencebarrier(change_basis)(m, H, Hsub; kwargs...)
    mout = zeros(promote_type(eltype(m), partial_trace_phase_factor_eltype(H)), dim(Hsub), dim(Hsub))
    partial_trace!(mout, m, H, Hsub, complement, alg; kwargs...)
end

"""
    basis_transformation(Hfrom, Hto)

Return `(U, dropped)`, the basis change `U` from `Hfrom` to `Hto` and the dropped states.

`U` is the sparse `dim(Hto) × dim(Hfrom)` matrix with `U[i, j] = 1` if basis state `j` of
`Hfrom` is basis state `i` of `Hto`, and `dropped` are the indices of the states of `Hfrom`
that do not exist in `Hto`. States of `Hto` that do not exist
in `Hfrom` give zero rows. `Hfrom` and `Hto` must have the same atoms (see `match_same_atoms`),
but their groups may come in different orders.
"""
function basis_transformation(Hfrom, Hto)
    if !issetequal(atom_ids(Hfrom), atom_ids(Hto))
        _same_groups(Hfrom, Hto) && return _groupwise_transformation(Hfrom, Hto)
        _acts_by_matrices(Hfrom) && return _transformation_through_parents(Hfrom, Hto)
        _acts_by_matrices(Hto) && return _adjoint_transformation(Hfrom, Hto)
    end
    match_same_atoms(Hfrom, Hto)
    # the mapper puts each state of Hfrom in the group order of Hto
    return _basis_transformation(Hfrom, Hto, state_mapper(Hto, (Hfrom,)))
end
# A group that acts by matrices has basis states given by the columns of `_basis_vectors(group)` in `parent(group)`.
# A space with such groups changes basis through the product of their parents.
function _transformation_through_parents(Hfrom, Hto)
    gs = groups(Hfrom)
    parents = map(g -> _acts_by_matrix(g) ? parent(g) : g, gs)
    P = length(gs) == 1 ? only(parents) : tensor_product(parents...)
    T = mapreduce(g -> _acts_by_matrix(g) ? eltype(_basis_vectors(g)) : Int, promote_type, gs)
    Is, Js, Vs = Int[], Int[], T[]
    for (j, state) in enumerate(basisstates(Hfrom))
        parts = map(_parent_components, gs, length(gs) == 1 ? (state,) : state.states)
        for combo in Iterators.product(parts...)
            push!(Is, state_index(_joined_state(map(first, combo)), P))
            push!(Js, j)
            push!(Vs, prod(last, combo))
        end
    end
    K = sparse(Is, Js, Vs, dim(P), dim(Hfrom))
    U, dropped = basis_transformation(P, Hto)
    return U * K, findall(j -> !iszero(K[dropped, j]), axes(K, 2))
end
# Between subspaces of products of the same groups, a basis state goes to the product of the columns of the
# transformations of its groups, which is cheaper than going through the product of their parents.
function _same_groups(Hfrom, Hto)
    Pf, Pt = _product_parent(Hfrom), _product_parent(Hto)
    return Pf isa ProductSpace && Pt isa ProductSpace && has_arithmetic_state_index(Pt) && map(group_id, groups(Pf)) == map(group_id, groups(Pt))
end
_groupwise_transformation(Hfrom, Hto) = _groupwise_transformation(Hfrom, Hto, map(basis_transformation, groups(_product_parent(Hfrom)), groups(_product_parent(Hto))))
function _groupwise_transformation(Hfrom, Hto, transformations)
    Pf, Pt = _product_parent(Hfrom), _product_parent(Hto)
    Us = map(first, transformations)
    rows = zeros(Int, dim(Pt))
    foreach(((k, state),) -> rows[state_index(state, Pt)] = k, enumerate(basisstates(Hto)))
    Is, Js, Vs = Int[], Int[], promote_type(map(eltype, Us)...)[]
    dropped = Int[]
    for (j, state) in enumerate(basisstates(Hfrom))
        inds = _factor_indices(state, Pf)
        # The first group varies fastest in the order of the product
        column = reduce(kron, reverse(map((U, i) -> U[:, i], Us, inds)))
        isdropped = any(map((i, (_, d)) -> i in d, inds, transformations))
        for (k, v) in zip(findnz(column)...)
            i = rows[k]
            iszero(i) ? (isdropped = true) : (push!(Is, i); push!(Js, j); push!(Vs, v))
        end
        isdropped && push!(dropped, j)
    end
    return sparse(Is, Js, Vs, dim(Hto), dim(Hfrom)), dropped
end
_parent_components(g, s) = _acts_by_matrix(g) ? [(basisstate(i, parent(g)), v) for (i, v) in zip(findnz(_basis_vectors(g)[:, state_index(s, g)])...)] : [(s, 1)]
_joined_state(parts) = length(parts) == 1 ? only(parts) : ProductState(Tuple(Iterators.flatten(p isa ProductState ? p.states : (p,) for p in parts)))
# The adjoint of the transformation back, which is an isometry. A state of `Hfrom` is dropped if part of it is outside `Hto`.
function _adjoint_transformation(Hfrom, Hto)
    U = sparse(first(basis_transformation(Hto, Hfrom))')
    tol = sqrt(eps(real(float(eltype(U)))))
    return U, findall(j -> norm(U[:, j]) < 1 - tol, axes(U, 2))
end
function _basis_transformation(Hfrom, Hto, mapper)
    Is = Int[]
    Js = Int[]
    dropped = Int[]
    _to_state(f)  = only(first(combine_states((f,), mapper)))
    for (j, f) in enumerate(basisstates(Hfrom))
        i = state_index(_to_state(f), Hto)
        if iszero(i)
            push!(dropped, j)
        else
            push!(Is, i)
            push!(Js, j)
        end
    end
    U = SparseArrays.sparse!(Is, Js, ones(Int, length(Is)), dim(Hto), dim(Hfrom))
    return U, dropped
end

"""
    change_basis(m, Hfrom => Hto; projection=false, alg)
    change_basis(m, Hfrom, Hto; projection=false, alg)
    change_basis(Hfrom => Hto; projection=false)

Express `m` in the basis of `Hto`, where `Hfrom` and `Hto` have the same atoms but possibly
different (or differently ordered) basis states. Unless `projection=true`, throws an
`ArgumentError` if `m` has nonzero elements involving states of `Hfrom` that are not in `Hto`.

Either side can be an [`Axes`](@ref), one space per axis of `m`: `change_basis(m, H => Axes(Hout, Hin))`
extracts the block of `m` with rows on `Hout` and columns on `Hin`, and `change_basis(blk, Axes(Hout, Hin) => H)`
places it in a matrix on `H` that is zero elsewhere.

Without `m`, `change_basis(Hfrom => Hto)` computes the change once and returns an operation applied as `op(m)` or
`op(out, m)`; `sparse(op)` is the matrix `U` with `op(v) == U * v`.

```julia
Ud = change_basis(Ed => Ed2)
v2 = Ud(v)
```

A vector or matrix `m` can be a dense GPU array, for which `alg` defaults to [`NoScalarIndexingAlg`](@ref).
"""
change_basis(m, Hs::Pair; kwargs...) = change_basis(m, first(Hs), last(Hs); kwargs...)
change_basis(Hs::Pair; projection = false) = ChangeBasisMap(first(Hs), last(Hs); projection)
change_basis(m, Hfrom::Union{AbstractHilbertSpace, Axes}, Hto::Union{AbstractHilbertSpace, Axes}; projection = false, alg = default_indexing_alg(m), kwargs...) =
    ChangeBasisMap(Hfrom, Hto; projection)(m; alg)

struct ChangeBasisMap{F, T, U}
    from::F
    to::T
    # `(U, dropped)` of each axis, or one for all axes between two spaces
    transformations::U
    projection::Bool
end
function ChangeBasisMap(Hfrom, Hto; projection = false)
    projection || _check_projection(Hfrom, Hto)
    n = max(_naxes(Hfrom), _naxes(Hto))
    from, to = _per_axis(Hfrom, Val(n)), _per_axis(Hto, Val(n))
    U1 = basis_transformation(first(from.spaces), first(to.spaces))
    # a bare space gives every axis the same transformation, so it is computed once
    transformation(Hf, Ht) = Hf === first(from.spaces) && Ht === first(to.spaces) ? U1 : basis_transformation(Hf, Ht)
    return ChangeBasisMap(Hfrom, Hto, map(transformation, from.spaces, to.spaces), projection)
end
_naxes(H::AbstractHilbertSpace) = 1
_naxes(ax::Axes) = length(ax.spaces)
SparseArrays.sparse(op::ChangeBasisMap{<:AbstractHilbertSpace, <:AbstractHilbertSpace}) = first(only(op.transformations))
(op::ChangeBasisMap)(m; alg = default_indexing_alg(m)) = _transform(m, _checked_transformations(op, m, alg), alg)
function (op::ChangeBasisMap)(out, m; alg = default_indexing_alg(m))
    Us = _checked_transformations(op, m, alg)
    return alg isa NoScalarIndexingAlg ? copyto!(out, _transform(m, Us, alg)) : _change_basis!(out, m, Us)
end
function _checked_transformations(op::ChangeBasisMap, m, alg)
    alg isa Union{ScalarIndexingAlg, NoScalarIndexingAlg} || throw(ArgumentError("`change_basis` supports `alg = ScalarIndexingAlg()` or `NoScalarIndexingAlg()`, got $alg."))
    alg isa NoScalarIndexingAlg && m isa UniformScaling && throw(ArgumentError("`UniformScaling` is not supported with `alg = NoScalarIndexingAlg()`."))
    n = m isa UniformScaling ? 2 : ndims(m)
    from, to = _per_axis(op.from, Val(n)), _per_axis(op.to, Val(n))
    size_compatible(m, from) || throw(ArgumentError("The size of `m` must match the dimensions $(map(dim, from.spaces)) of the input spaces, and a `UniformScaling` needs the same space on both axes, got $(summary(m))."))
    length(to.spaces) == n || throw(ArgumentError("The output needs one space per axis of `m`, got $(length(to.spaces)) spaces for $n axes."))
    transformations = length(op.transformations) == n ? op.transformations : ntuple(_ -> only(op.transformations), n)
    if !op.projection
        has_support_on = alg isa NoScalarIndexingAlg ? _copied_support_on : _has_support_on
        for (axis, Hf, (U, dropped)) in zip(1:n, from.spaces, transformations)
            has_support_on(m, axis, dropped) || continue
            alg isa ScalarIndexingAlg && _stays_inside(m, axis, U) && continue
            j = first(Iterators.filter(j -> has_support_on(m, axis, j:j), dropped))
            throw(ArgumentError("The state $(basisstate(j, Hf)) has nonzero weight but is not in the target Hilbert space. Pass `projection=true` to drop it."))
        end
    end
    return map(first, transformations)
end
_transform(m, Us, alg) = alg isa NoScalarIndexingAlg ? _gather_transform(m, map(U -> _basis_gather_table(m, U), Us)...) : _change_basis(m, Us)
# Rejects targets, such as symmetric sectors, that `m` can leak out of without weight on a dropped basis state.
_check_projection(Hfrom, Hto) = nothing
_per_axis(H::AbstractHilbertSpace, n::Val) = Axes(ntuple(_ -> H, n))
_per_axis(ax::Axes, n::Val) = ax
_change_basis(m::AbstractMatrix, (Uout, Uin)) = Uout * m * Uin'
_change_basis(m::LowRankMatrix, (Uout, Uin)) = Uout * Matrix(m) * Uin'
_change_basis(v::AbstractVector, (U,)) = U * v
_change_basis(m::UniformScaling, (Uout, Uin)) = m.λ * (Uout * Uin')
_change_basis!(out, v::AbstractVector, (U,)) = mul!(out, U, v)
_change_basis!(out, m::AbstractMatrix, (Uout, Uin)) = mul!(out, Uout, m * Uin')
_change_basis!(out, m, Us) = copyto!(out, _change_basis(m, Us))

# Between different bases, a superposition of states that are partly outside the target can lie inside it. `U` is then a
# partial isometry, which keeps `m` when undone.
_stays_inside(m, axis, U) = false
_stays_inside(m::AbstractVecOrMat, axis, U::AbstractMatrix{<:Union{AbstractFloat, Complex{<:AbstractFloat}}}) =
    norm(m - (axis == 1 ? U' * (U * m) : (m * U') * U)) <= 100 * eps(real(eltype(U))) * size(U, 2) * norm(m)
# Whether `m` is nonzero on any of the indices `js` along `axis`
_has_support_on(m, axis, js) = !iszero(selectdim(m, axis, js))
_has_support_on(m::AbstractSparseArray, axis, js) = _copied_support_on(m, axis, js)
# A view of a sparse array visits every element, a copy only the stored ones, and a copy of a GPU
# array needs no scalar indexing
_copied_support_on(m, axis, js) = !iszero(m[ntuple(d -> d == axis ? js : (:), Val(ndims(m)))...])
_has_support_on(m::UniformScaling, axis, js) = !isempty(js) && !iszero(m.λ)

function _checked_basis_transformation(Hfrom, Hto; projection = false)
    U, dropped = basis_transformation(Hfrom, Hto)
    if !projection && !isempty(dropped)
        throw(ArgumentError("The state $(basisstate(first(dropped), Hfrom)) is not in the target Hilbert space. Pass `projection=true` to drop such states."))
    end
    return U
end
function basis_transformation_map(Hfrom, Hto; projection = false, kwargs...)
    U = _checked_basis_transformation(Hfrom, Hto; projection)
    kron(conj(U), U)
end
# transpose(basis_transformation_map(Hfrom, Hto)), whose column pointer runs over dim(Hto)^2 instead of dim(Hfrom)^2 columns
function transposed_basis_transformation_map(Hfrom, Hto; projection = false, kwargs...)
    U = _checked_basis_transformation(Hfrom, Hto; projection)
    kron(sparse(U'), sparse(transpose(U)))
end

"""
    partial_trace(m, H => Hsub; complement=complementary_subsystem(H, Hsub))
    partial_trace(H => Hsub; kwargs...)  # -> PartialTraceMap

Compute the partial trace of `m` from `H` to `Hsub`, with fermionic phase factors unless `phase_factors=false`.
`H => Hsub` reads input => output; see [Pair arguments](@ref pair_convention).
A vector `m` is treated as a pure state `ψ`, and the result is the reduced density matrix of `ψψ†`.
`Hsub` can also be given as symbols naming its modes, meaning [`subregion`](@ref)`(Hsub, H)`, as in `H => [f[1], f[3]]`.
Unless `projection=true`, throws an `ArgumentError` if `m` has weight on a state of `H` that does not
split into a state of `Hsub` and a state of `complement`. The map `partial_trace(H => Hsub)` skips this check.

```jldoctest
julia> using FermionicHilbertSpaces; @fermions f;

julia> H = hilbert_space(f, 1:2); Hsub = hilbert_space(f, 1:1);

julia> partial_trace(representation(f[1]' * f[1], H), H => Hsub) == [0 0; 0 2]
true
```
"""
partial_trace(m, Hs::Pair{<:AbstractHilbertSpace}; kwargs...) = partial_trace(m, Hs...; kwargs...)
partial_trace(m, H::AbstractHilbertSpace, Hsub; kwargs...) = partial_trace(m, H, _subsystem(Hsub, H); kwargs...)

"""
    von_neumann_entropy(ρ)

The von Neumann entropy `-tr(ρ log ρ)` of a density matrix `ρ`, such as the reduced state `partial_trace(ψ * ψ', H => Hsub)`.
"""
von_neumann_entropy(ρ) = -sum(_xlogx, eigvals(Hermitian(ρ)))
# Clamps the round-off negative eigenvalues of a positive semidefinite matrix
_xlogx(x) = x > 0 ? x * log(x) : zero(x)

abstract type AbstractPartialTraceAlg end
"""
    SubsystemPartialTraceAlg()

Partial-trace algorithm that combines every basis state of the subsystem with every basis state
of the complement. It is an option for the `alg` keyword of [`partial_trace`](@ref) and of the
maps `partial_trace(H => Hsub)` and `embed(Hsub => H)`.
"""
struct SubsystemPartialTraceAlg <: AbstractPartialTraceAlg end
"""
    FullPartialTraceAlg()

Partial-trace algorithm that visits pairs of basis states of the full space, or the stored
elements of a sparse input. It is an option for the `alg` keyword of [`partial_trace`](@ref)
and of the maps `partial_trace(H => Hsub)` and `embed(Hsub => H)`.
"""
struct FullPartialTraceAlg <: AbstractPartialTraceAlg end
"""
    NoScalarIndexingAlg()

Algorithm that avoids scalar indexing, which is what makes GPU arrays work: it uses only array
indexing, broadcasting and reductions, and returns an array of the input's kind. A pure state `ψ`
is traced as `A * A'`, with `A` gathered from `ψ`, without forming `ψ * ψ'`. It is not specific to
the partial trace; the operations that accept it as `alg` are [`partial_trace`](@ref),
[`partial_trace!`](@ref), [`partial_transpose`](@ref), [`embed`](@ref), [`change_basis`](@ref), `reshape`,
[`generalized_kron`](@ref) and [`tensor_product`](@ref) of arrays, and it is their default for dense GPU arrays. GPU sparse
arrays are not supported.
"""
struct NoScalarIndexingAlg end
"""
    ScalarIndexingAlg()

The element-wise code path of an operation, and the default `alg` of [`embed`](@ref), [`change_basis`](@ref), `reshape`,
[`generalized_kron`](@ref) and [`tensor_product`](@ref) of arrays for inputs other than GPU arrays.
"""
struct ScalarIndexingAlg end

# GPUArraysExt adds the methods for GPU arrays
default_indexing_alg(m) = ScalarIndexingAlg()

_effective_dim(m::AbstractMatrix, H) = length(m)
_effective_dim(m::AbstractSparseMatrix, H) = nnz(m)
_effective_dim(m::LowRankMatrix, H) = length(m.U) + length(m.V)
# A pure state ψ is traced as `vec_to_density_matrix(ψ)`
_effective_dim(v::AbstractVector, H) = 2 * length(v)
_effective_dim(v::SparseVector, H) = nnz(v)^2
_effective_dim(::UniformScaling, H) = dim(H)

# Costs in units of one input-element visit by FullPartialTraceAlg, which visits the stored elements.
# SubsystemPartialTraceAlg combines every subsystem state with every complement state, then visits
# about d^2 ÷ dcomp terms, each reading the input (a binary search if `m` is sparse).
function default_partial_trace_alg(m::Union{AbstractVecOrMat, UniformScaling}, Hsub, H, Hcomp)
    dsub, d, dcomp = dim(Hsub), dim(H), dim(Hcomp)
    readcost = m isa AbstractSparseArray ? 20 : 5
    subcost = 16 * dsub * dcomp + readcost * (d^2 ÷ max(dcomp, 1))
    return subcost < _effective_dim(m, H) ? SubsystemPartialTraceAlg() : FullPartialTraceAlg()
end
default_partial_trace_alg(m::Union{AbstractVecOrMat, UniformScaling}, Hsub, H, ::Nothing) = dim(Hsub)^2 < _effective_dim(m, H) ? SubsystemPartialTraceAlg() : FullPartialTraceAlg()
# Building a map, both algorithms emit the same terms, so only the states they visit differ:
# every combination of a subsystem and a complement state, each costing about as much as
# 8 pairs, or every pair of basis states of H.
default_partial_trace_alg(Hsub, H, Hcomp) = 8 * dim(Hsub) * dim(Hcomp) < dim(H)^2 ? SubsystemPartialTraceAlg() : FullPartialTraceAlg()
default_partial_trace_alg(Hsub, H, ::Nothing) = dim(Hsub)^2 < dim(H)^2 ? SubsystemPartialTraceAlg() : FullPartialTraceAlg()

partial_trace_phase_factor_eltype(::AbstractAtomicHilbertSpace) = Int

"""
    _foreach_partial_trace_term(op, inds, H, Hsub, complement, mapper, alg; phase_factors)

Kernel of the partial-trace map builders, and of the direct partial trace with
`SubsystemPartialTraceAlg`. Calls `op(J1, J2, K1, K2, v)` for
each contribution, where `(J1, J2)` indexes the input matrix in `H`, `(K1, K2)` the output
matrix in `Hsub`, and `v` excludes the input matrix element. `inds` is ignored by
`SubsystemPartialTraceAlg`; `FullPartialTraceAlg` visits the index pairs in `inds`. States
that are not in `H` or `Hsub` are skipped.
"""
function _foreach_partial_trace_term(op::F, inds, H, Hsub, complement, mapper, ::SubsystemPartialTraceAlg;
    phase_factors=true) where {F}
    # `inds` is unused: this algorithm enumerates subsystem and complement states directly.
    substates = basisstates(Hsub)
    barstates = basisstates(complement)
    (isempty(substates) || isempty(barstates)) && return nothing
    # (K, J, w) for each state of H formed with one complement state, where w includes the phase
    # factor σ of the pair (this state, the first such state), so that the phase factor of a pair is σ1 * conj(σ2).
    f0 = first(substates)
    fullstates0, amps0 = combine_states((f0, first(barstates)), mapper)
    hits = Tuple{Int,Int,eltype(amps0)}[]
    for fbar in barstates
        empty!(hits)
        ref = nothing
        for f in substates
            K = state_index(f, Hsub)
            fullstates, amps = combine_states((f, fbar), mapper)
            for (fullf, w) in zip(fullstates, amps)
                J = state_index(fullf, H)
                iszero(J) && continue
                isnothing(ref) && (ref = (fullf, f))
                σ = phase_factors ? _partial_trace_state_sign(fullf, f, ref[1], ref[2], H, Hsub) : 1
                push!(hits, (K, J, w * σ))
            end
        end
        for (K1, J1, s1) in hits, (K2, J2, s2) in hits
            op(J1, J2, K1, K2, s1 * conj(s2))
        end
    end
    return nothing
end

# The phase factor of the pair (f, fref) of states of `H`, whose parts on `Hsub` are fsub and fsubref.
# For states with the same complement state, the phase factor of a pair (f1, f2) is
# σ(f1) * conj(σ(f2)), where σ(f) is the phase factor of (f, fref) for any fref with that complement state.
_partial_trace_state_sign(f, fsub, fref, fsubref, H, Hsub) =
    partial_trace_phase_factor(fsub, fsubref, Hsub) * conj(partial_trace_phase_factor(f, fref, H))

function _foreach_partial_trace_term(op::F, inds, H, Hsub, complement, mapper, ::FullPartialTraceAlg;
    phase_factors=true) where {F}
    splits = _full_partial_trace_splits(H, Hsub, complement, mapper, phase_factors)
    for I in inds
        _foreach_full_partial_trace_pair_term(op, I[1], I[2], splits)
    end
    return nothing
end

# For each basis state f of `H`: `((K, Kbar, w), ...)`, with one entry per split of f into
# (fsub, fbar), where K and Kbar are the indices of fsub in `Hsub` and of fbar in `complement`,
# and K is 0 if fsub is not in `Hsub` or fbar is not in `complement`. w includes the phase factor
# σ of f with the first state split off the same complement state, so that the phase factor of a
# pair of states is σ1 * conj(σ2).
function _full_partial_trace_splits(H, Hsub, complement, mapper, phase_factors)
    refs = Vector{Union{Nothing,Tuple{eltype(basisstates(H)),eltype(basisstates(Hsub))}}}(nothing, dim(complement))
    map(basisstates(H)) do f
        substates, amps = split_state(f, mapper)
        map(substates, amps) do (fsub, fbar), w
            Kbar = state_index(fbar, complement)
            iszero(Kbar) && return (0, Kbar, w)
            ref = refs[Kbar]
            isnothing(ref) && (ref = refs[Kbar] = (f, fsub))
            σ = phase_factors ? _partial_trace_state_sign(f, fsub, ref[1], ref[2], H, Hsub) : 1
            (state_index(fsub, Hsub), Kbar, w * σ)
        end
    end
end

# The FullPartialTraceAlg contributions of the input matrix element (J1, J2).
# `splits` has one entry per basis state of `H`, so indexing it bounds-checks J1 and J2.
# Inlining it into the loops over (J1, J2) matters: most pairs have no contribution.
@inline function _foreach_full_partial_trace_pair_term(op, J1, J2, splits)
    for (K1, b1, s1) in splits[J1]
        iszero(K1) && continue
        for (K2, b2, s2) in splits[J2]
            b1 != b2 && continue
            iszero(K2) && continue
            op(J1, J2, K1, K2, s1 * conj(s2))
        end
    end
    return nothing
end

# Throw if `m` has weight on a state of `H` that the partial trace drops, as `change_basis` does
function _check_covered(m, covered, has_support_on = _has_support_on)
    all(covered) && return nothing
    dropped = findall(!, covered)
    (has_support_on(m, 1, dropped) || (!(m isa AbstractVector) && has_support_on(m, 2, dropped))) && throw(ArgumentError("`m` has nonzero weight on a state of `H` whose part on `Hsub` or on the complement is missing. Pass `projection=true` to drop it."))
    return nothing
end

_check_no_alias(mout, m) = Base.mightalias(mout, m) && throw(ArgumentError("output matrix must not be aliased with input matrix"))
function _check_partial_trace_output(mout, m, Hsub)
    size(mout) == (dim(Hsub), dim(Hsub)) || throw(DimensionMismatch("The output matrix must have size ($(dim(Hsub)), $(dim(Hsub))), got $(size(mout))"))
    return _check_no_alias(mout, m)
end

# The kernels index `complement` by the states that `mapper` splits off `H`, so a complement
# that misses atoms of `H` would silently drop them. The atoms are looked up by name, as
# `ispartition(Hs, H)` builds a space per atom, which costs as much as a small partial trace.
function _partial_trace_mapper(H, Hsub, complement)
    positions = map(Hs -> Iterators.map(a -> atom_position(a, H), _fock_atoms(Hs)), (Hsub, complement))
    ispartition(positions, nbr_of_atoms(H)) || throw(ArgumentError("`complement` must contain exactly the atoms of `H` that are not in `Hsub`, got `$complement`."))
    return state_mapper(H, (Hsub, complement))
end

"""
    partial_trace!(mout, m, H, Hsub; complement=complementary_subsystem(H, Hsub), alg, phase_factors=true, projection=false)
    partial_trace!(mout, m, H => Hsub; kwargs...)

In-place partial trace of `m` (an operator on `H` or a pure state) from `H` to `Hsub`, written
to `mout`, which must have size `(dim(Hsub), dim(Hsub))`. See [`partial_trace`](@ref).

`alg` is `SubsystemPartialTraceAlg()`, `FullPartialTraceAlg()` or [`NoScalarIndexingAlg()`](@ref NoScalarIndexingAlg).
By default it is one of the first two, chosen from the dimensions and sparsity of `m`, or the last for a dense GPU array `m`.
"""
function partial_trace!(mout, v::AbstractVector, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace; complement = Base.inferencebarrier(complementary_subsystem(H, Hsub)), alg = default_partial_trace_alg(v, Hsub, H, complement), kwargs...)
    alg isa NoScalarIndexingAlg || return partial_trace!(mout, vec_to_density_matrix(v), H, Hsub; complement, alg, kwargs...)
    _check_partial_trace_output(mout, v, Hsub)
    return copyto!(mout, _partial_trace_by_gather(v, H, Hsub, complement; kwargs...))
end
function partial_trace!(mout, m, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace; complement = Base.inferencebarrier(complementary_subsystem(H, Hsub)), alg = default_partial_trace_alg(m, Hsub, H, complement), kwargs...)
    check_size(m, H)
    _check_partial_trace_output(mout, m, Hsub)
    alg isa NoScalarIndexingAlg && return copyto!(mout, _partial_trace_by_gather(m, H, Hsub, complement; kwargs...))
    isnothing(complement) && return copyto!(mout, change_basis(m, H, Hsub; kwargs...))
    partial_trace!(mout, m, H, Hsub, complement, alg; kwargs...)
end
partial_trace!(mout, m, H::AbstractHilbertSpace, Hsub; kwargs...) = partial_trace!(mout, m, H, _subsystem(Hsub, H); kwargs...)
partial_trace!(mout, m, Hs::Pair{<:AbstractHilbertSpace}; kwargs...) = partial_trace!(mout, m, Hs...; kwargs...)

function partial_trace!(mout, m, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace, complement, alg, mapper = _partial_trace_mapper(H, Hsub, complement); projection = false, phase_factors = true)
    alg isa NoScalarIndexingAlg && return copyto!(mout, _partial_trace_by_gather(m, H, Hsub, complement, mapper; projection, phase_factors))
    alg isa AbstractPartialTraceAlg || throw(ArgumentError("`partial_trace` supports `alg = SubsystemPartialTraceAlg()`, `FullPartialTraceAlg()` or `NoScalarIndexingAlg()`, got $alg."))
    fill!(mout, zero(eltype(mout)))
    covered = if alg isa FullPartialTraceAlg
        splits = _full_partial_trace_splits(H, Hsub, complement, mapper, phase_factors)
        _full_partial_trace!(mout, m, splits, H)
        _covered_states(splits)
    else
        _subsystem_partial_trace!(mout, m, H, Hsub, complement, mapper, phase_factors)
    end
    projection || _check_covered(m, covered)
    return mout
end
_covered_states(splits) = BitVector([any(!iszero ∘ first, s) for s in splits])
# Returns which states of `H` the trace keeps: each of them appears as some J1
function _subsystem_partial_trace!(mout, m, H, Hsub, complement, mapper, phase_factors)
    covered = falses(dim(H))
    _foreach_partial_trace_term(nothing, H, Hsub, complement, mapper, SubsystemPartialTraceAlg(); phase_factors) do J1, J2, K1, K2, v
        covered[J1] = true
        mout[K1, K2] += v * m[J1, J2]
    end
    return covered
end
function _full_partial_trace!(mout, m, splits, H)
    for I in tensor_product_iterator(m, H)
        _foreach_full_partial_trace_pair_term(I[1], I[2], splits) do J1, J2, K1, K2, v
            mout[K1, K2] += v * m[J1, J2]
        end
    end
    return mout
end
# Low-rank input m = U * transpose(V). The complement states that split off the same subsystem
# states Ks form a group. With BU[k, (i, r)] = s * U[J, r] for the state J that splits into
# (Ks[k], the i-th complement state of the group) with weight s, and BV likewise with conj(s) in
# place of s, each group adds BU * transpose(BV) to mout[Ks, Ks].
function _full_partial_trace!(mout, m::LowRankMatrix, splits, H)
    # (K, J, s) for each state J that splits into (K, b), grouped by b in ranges[b] and sorted by K
    nb = maximum(((K, b, _),) -> iszero(K) ? 0 : b, Iterators.flatten(splits); init = 0)
    ptr = zeros(Int, nb + 1)
    for ss in splits, (K, b, _) in ss
        iszero(K) || (ptr[b + 1] += 1)
    end
    ptr[1] = 1
    cumsum!(ptr, ptr)
    next = ptr[1:nb]
    entries = Vector{Tuple{Int, Int, fieldtype(eltype(eltype(splits)), 3)}}(undef, ptr[end] - 1)
    for (J, ss) in pairs(splits), (K, b, s) in ss
        iszero(K) && continue
        entries[next[b]] = (K, J, s)
        next[b] += 1
    end
    ranges = [ptr[b]:(ptr[b + 1] - 1) for b in 1:nb]
    foreach(r -> sort!(view(entries, r); by = first), ranges)
    Kall = first.(entries)
    groups = Dict{typeof(view(Kall, 1:0)), Vector{Int}}() # Ks => the complement states in the group
    for (b, r) in pairs(ranges)
        isempty(r) || push!(get!(Vector{Int}, groups, view(Kall, r)), b)
    end
    (; U, V) = m
    T = promote_type(eltype(U), eltype(V), partial_trace_phase_factor_eltype(H))
    for (Ks, bs) in groups
        BU = Array{T}(undef, length(Ks), length(bs), size(U, 2))
        BV = similar(BU)
        for r in axes(BU, 3), (i, b) in pairs(bs), (k, p) in pairs(ranges[b])
            (_, J, s) = entries[p]
            BU[k, i, r] = s * U[J, r]
            BV[k, i, r] = conj(s) * V[J, r]
        end
        mout[Ks, Ks] .+= reshape(BU, length(Ks), :) * transpose(reshape(BV, length(Ks), :))
    end
    return mout
end
# Sparse input: visit the stored entries with nzrange and pass the stored value to the kernel
function _full_partial_trace!(mout, m::SparseMatrixCSC, splits, H)
    rows = rowvals(m)
    vals = nonzeros(m)
    for J2 in axes(m, 2), p in nzrange(m, J2)
        x = vals[p]
        _foreach_full_partial_trace_pair_term(rows[p], J2, splits) do _, _, K1, K2, v
            mout[K1, K2] += v * x
        end
    end
    return mout
end

# `sum(W .* x[inds]; dims)` from array operations only, so that it runs on GPU arrays.
# Zero weights mark padding, and are masked so that a NaN in `x` does not leak into the result.
_gather_reduce(W, dims, x, inds) = sum(_masked_mul.(W, x[inds]); dims)
_masked_mul(w, x) = iszero(w) ? zero(w * x) : w * x

# `L[K, r, b]` and `W[K, r, b]` are the index J and weight w of the r-th entry `(J, (K, b), w)` of
# `entries`, padded with index 1 and weight 0. `W` has eltype `T`.
function _gather_table(T, entries, dK, nb)
    counts = zeros(Int, dK, nb)
    for (_, Kb, _) in entries
        counts[Kb...] += 1
    end
    L = ones(Int, dK, maximum(counts; init = 0), nb)
    W = zeros(T, size(L))
    fill!(counts, 0)
    for (J, (K, b), w) in entries
        r = counts[K, b] += 1
        L[K, r, b] = J
        W[K, r, b] = w
    end
    return L, W
end
# The r-th state of `H` that splits into the K-th state of `Hsub` and the b-th complement state
_partial_trace_gather_table(splits, dsub, nb) = _gather_table(_split_weight_type(splits), ((J, (K, b), s) for (J, ss) in pairs(splits) for (K, b, s) in ss if !iszero(K)), dsub, nb)

_adapt_like(x, A) = copyto!(similar(x, eltype(A), size(A)), A)
_adapt_like(x, table::Tuple) = map(A -> _adapt_like(x, A), table)
# A basis change `U * m * U'` is a partial trace with a single complement state
_basis_gather_table(x, U) = _adapt_like(x, _gather_table(eltype(U), ((j, (i, 1), s) for (i, j, s) in zip(findnz(U)...)), size(U, 1), 1))

# `sum(Wout[K, r, b] * m[Lout[K, r, b], Lin[K', r', b]] * conj(Win[K', r', b]))`, over r, r' and b
function _gather_transform(m::AbstractMatrix, (Lout, Wout), (Lin, Win))
    dout, Rout, nb = size(Lout)
    din, Rin, _ = size(Lin)
    row(A) = reshape(A, dout, Rout, 1, 1, nb)
    col(A) = reshape(A, 1, 1, din, Rin, nb)
    LL = row(Lout) .+ size(m, 1) .* (col(Lin) .- 1)
    WW = row(Wout) .* conj.(col(Win))
    return reshape(_gather_reduce(WW, (2, 4, 5), m, LL), dout, din)
end
_gather_transform(ψ::AbstractVector, (L, W)) = vec(_gather_reduce(W, 2, ψ, L))
function _gather_partial_trace(m::AbstractMatrix, splits, dsub, nb)
    table = _adapt_like(m, _partial_trace_gather_table(splits, dsub, nb))
    return _gather_transform(m, table, table)
end
# ψψ† gives A * A' with A[K, b] the sum of s * ψ[J] over the splits (K, b, s) of the states J of `H`.
function _gather_partial_trace(ψ::AbstractVector, splits, dsub, nb)
    A = fill!(similar(ψ, promote_type(eltype(ψ), _split_weight_type(splits)), dsub, nb), 0)
    for (I, J, W) in _partial_trace_gather_layers(splits, dsub, nb)
        view(A, _adapt_like(ψ, I)) .+= _adapt_like(ψ, W) .* view(ψ, _adapt_like(ψ, J))
    end
    return A * A'
end
# Index lists `(I, J, W)` with A[I[e]] += W[e] * ψ[J[e]]. They hold only the existing entries of A, which a
# sector leaves mostly empty. Broadcasting to a repeated index in I would lose a term, so each repeat of an
# entry goes in a further layer.
function _partial_trace_gather_layers(splits, dsub, nb)
    layer(n) = (sizehint!(Int[], n), sizehint!(Int[], n), sizehint!(_split_weight_type(splits)[], n))
    layers = [layer(length(splits))]
    counts = zeros(Int32, dsub, nb)
    for (J, ss) in pairs(splits), (K, b, s) in ss
        iszero(K) && continue
        I = K + dsub * (b - 1)
        r = counts[I] += 1
        r > length(layers) && push!(layers, layer(0))
        Is, Js, Ws = layers[r]
        push!(Is, I)
        push!(Js, J)
        push!(Ws, s)
    end
    return layers
end
_split_weight_type(splits) = fieldtype(eltype(eltype(splits)), 3)

"""
    _transposed_superoperator(Is, Js, Vs, nout, nin)

Return `sparse(Is, Js, Vs, nout, nin)` stored as `transpose(St)`, so the column pointer has length `nout + 1`
rather than `nin + 1`. A counting sort over the output index avoids the `O(nin)` scratch space of `sparse`.
"""
function _transposed_superoperator(Is::AbstractVector{<:Integer}, Js::AbstractVector{<:Integer}, Vs::AbstractVector{T}, nout::Integer, nin::Integer) where T
    N = length(Vs)
    length(Is) == length(Js) == N || throw(DimensionMismatch("Is, Js and Vs must have the same length"))
    colptr = zeros(Int, nout + 1)
    colptr[1] = 1
    for (I, J) in zip(Is, Js)
        1 <= I <= nout || throw(ArgumentError("row index $I out of range 1:$nout"))
        1 <= J <= nin || throw(ArgumentError("column index $J out of range 1:$nin"))
        colptr[I+1] += 1
    end
    cumsum!(colptr, colptr)
    next = colptr[1:nout]
    perm = Vector{Int}(undef, N)
    for p in 1:N
        perm[next[Is[p]]] = p
        next[Is[p]] += 1
    end
    # sort each column of St by row and sum repeated entries
    rows = sizehint!(Int[], N)
    vals = sizehint!(T[], N)
    newptr = similar(colptr)
    newptr[1] = 1
    for K in 1:nout
        r = colptr[K]:(colptr[K+1]-1)
        length(r) > 1 && sort!(view(perm, r); by=p -> Js[p])
        for q in r
            p = perm[q]
            if length(vals) >= newptr[K] && rows[end] == Js[p]
                vals[end] += Vs[p]
            else
                push!(rows, Js[p])
                push!(vals, Vs[p])
            end
        end
        newptr[K+1] = length(vals) + 1
    end
    return transpose(SparseMatrixCSC(nin, nout, newptr, rows, vals))
end

# The adjoint of a stored superoperator, materialized so that it is again a SparseMatrixCSC or its transpose
_adjoint_superop(S::LinearAlgebra.Transpose{<:Any,<:SparseMatrixCSC}) = conj(parent(S))
_adjoint_superop(S::SparseMatrixCSC) = transpose(conj(S))

# w = S * vec(ψψ†) for S = transpose(St), without forming ψψ†
function _apply_superop_on_pure_state!(w::AbstractVector, S::LinearAlgebra.Transpose{<:Any,<:SparseMatrixCSC}, ψ::AbstractVector)
    D = length(ψ)
    size(S, 2) == D^2 || throw(DimensionMismatch("The map must have `length(ψ)^2` = $(D^2) columns, got $(size(S, 2))"))
    length(w) == size(S, 1) || throw(DimensionMismatch("The output vector must have length $(size(S, 1)), got $(length(w))"))
    St = parent(S)
    rows = rowvals(St)
    vals = nonzeros(St)
    @inbounds for K in axes(St, 2)
        acc = zero(eltype(w))
        for p in nzrange(St, K)
            k, j = divrem(rows[p] - 1, D) .+ 1 # rows[p] is the column-major linear index of (j, k) in ψψ†
            acc += vals[p] * (ψ[j] * conj(ψ[k]))
        end
        w[K] = acc
    end
    return w
end

# y = S * vec(m) for S = transpose(St) and a sparse D × D matrix m
function _superop_mul_matrix!(y::AbstractVector, S::LinearAlgebra.Transpose{<:Any,<:SparseMatrixCSC}, m::SparseMatrixCSC)
    D = size(m, 1)
    size(m, 2) == D && size(S, 2) == D^2 || throw(DimensionMismatch("The input matrix must be square with $(size(S, 2)) entries, got size $(size(m))"))
    length(y) == size(S, 1) || throw(DimensionMismatch("The output vector must have length $(size(S, 1)), got $(length(y))"))
    St = parent(S)
    rows = rowvals(St)
    vals = nonzeros(St)
    mrows = rowvals(m)
    mvals = nonzeros(m)
    @inbounds for K in axes(St, 2)
        acc = zero(eltype(y))
        for p in nzrange(St, K)
            k, j = divrem(rows[p] - 1, D) .+ 1
            rng = nzrange(m, k)
            i = searchsortedfirst(view(mrows, rng), j)
            if i <= length(rng) && mrows[rng[i]] == j
                acc += vals[p] * mvals[rng[i]]
            end
        end
        y[K] = acc
    end
    return y
end

# A precomputed superoperator `map` from operators on `Hin` to operators on `Hout`, applied as `map * vec(m)`.
# `K` names the kind and `Hsub` is the subsystem the map acts on.
struct SuperoperatorMap{K, HI, HO, HS, C, KW, M}
    Hin::HI
    Hout::HO
    Hsub::HS
    complement::C
    kwargs::KW
    map::M
end
SuperoperatorMap{K}(Hin, Hout, Hsub, complement, kwargs, map) where {K} =
    SuperoperatorMap{K, typeof(Hin), typeof(Hout), typeof(Hsub), typeof(complement), typeof(kwargs), typeof(map)}(Hin, Hout, Hsub, complement, kwargs, map)

const PartialTraceMap = SuperoperatorMap{:PartialTraceMap}
const EmbedMap = SuperoperatorMap{:EmbedMap}
const PartialTransposeMap = SuperoperatorMap{:PartialTransposeMap}

# The map checks nothing, so `projection` has no effect.
function PartialTraceMap(H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace; complement = Base.inferencebarrier(complementary_subsystem(H, Hsub)), alg = default_partial_trace_alg(Hsub, H, complement), projection = false, kwargs...)
    map = partial_trace_map(H, Hsub, complement, alg; kwargs...)
    return PartialTraceMap(H, Hsub, Hsub, complement, kwargs, map)
end

vec_to_density_matrix(v::AbstractVector) = LowRankMatrix(v, conj(v))
vec_to_density_matrix(v::SparseVector) = v*v'

# Vectorize into a type the sparse map can multiply without the generic getindex fallback
_vectorize_pt_density_matrix(rho::DenseMatrix) = vec(rho)
_vectorize_pt_density_matrix(rho::SparseMatrixCSC) = rho[:]
_vectorize_pt_density_matrix(rho::AbstractMatrix) = vec(Matrix(rho)) # Adjoint, Hermitian, Diagonal, LowRankMatrix, ...

_devectorize_pt_output(w::AbstractVector, n) = reshape(w, n, n)
function _devectorize_pt_output(w::SparseVector, n)
    idx = SparseArrays.nonzeroinds(w)
    sparse(rem.(idx .- 1, n) .+ 1, div.(idx .- 1, n) .+ 1, nonzeros(w), n, n)
end

function _canonicalize_pt_input(v::AbstractVector, H::AbstractHilbertSpace)
    if length(v) == dim(H)
        return _vectorize_pt_density_matrix(vec_to_density_matrix(v))
    elseif length(v) == dim(H)^2
        return v
    else
        throw(DimensionMismatch("The input vector must have length $(dim(H)^2) (interpreted as a vectorized density matrix) or $(dim(H)) (interpreted as a pure state, which is then converted to a density matrix), got $(length(v))"))
    end
end
function _canonicalize_pt_input(m::AbstractMatrix, H::AbstractHilbertSpace)
    check_size(m, H)
    return _vectorize_pt_density_matrix(m)
end
function _canonicalize_pt_input(m::UniformScaling, H::AbstractHilbertSpace)
    return _vectorize_pt_density_matrix(m.λ * I(dim(H)))
end
function _canonicalize_pt_output(v::AbstractVector, Hsub::AbstractHilbertSpace)
    length(v) == dim(Hsub)^2 || throw(DimensionMismatch("The output vector must have length $(dim(Hsub)^2), got $(length(v))"))
    return v
end
function _canonicalize_pt_output(m::AbstractMatrix, Hsub::AbstractHilbertSpace)
    check_size(m, Hsub)
    return vec(m)
end

_is_pure_state(op::SuperoperatorMap, in) = in isa AbstractVector && length(in) == dim(op.Hin)
_map_input(op::SuperoperatorMap, in) = _canonicalize_pt_input(in, op.Hin)

function (op::SuperoperatorMap)(in)
    n = dim(op.Hout)
    _is_pure_state(op, in) && return reshape(_apply_superop_on_pure_state(op.map, in), n, n)
    return _devectorize_pt_output(op.map * _map_input(op, in), n)
end
function (op::SuperoperatorMap)(out, in)
    vout = _canonicalize_pt_output(out, op.Hout)
    if _is_pure_state(op, in)
        _apply_superop_on_pure_state!(vout, op.map, in)
    else
        mul!(vout, op.map, _map_input(op, in))
    end
    return out
end
SparseArrays.sparse(op::SuperoperatorMap) = op.map

_apply_superop_on_pure_state(S, ψ) = _apply_superop_on_pure_state!(zeros(promote_type(eltype(S), eltype(ψ)), size(S, 1)), S, ψ)

function (op::PartialTraceMap)(in::SparseMatrixCSC)
    check_size(in, op.Hin)
    n = dim(op.Hout)
    w = _superop_mul_matrix!(zeros(promote_type(eltype(op.map), eltype(in)), n^2), op.map, in)
    return sparse(reshape(w, n, n))
end
function (op::PartialTraceMap)(out, in::SparseMatrixCSC)
    vout = _canonicalize_pt_output(out, op.Hout)
    check_size(in, op.Hin)
    _superop_mul_matrix!(vout, op.map, in)
    out
end

"""
    partial_trace(H => Hsub; kwargs...)

Create a callable partial-trace operation from `H` to `Hsub`.

The operation can be applied directly as `op(m)` and can be converted to a sparse
matrix map with `sparse(op)`. It skips the states of `H` that [`partial_trace`](@ref) drops and,
unlike `partial_trace`, does not check its input.
"""
partial_trace((H, Hsub)::Pair{<:AbstractHilbertSpace}; kwargs...) = PartialTraceMap(H, _subsystem(Hsub, H); kwargs...)
function partial_trace_map(H, Hsub; complement=complementary_subsystem(H, Hsub), alg=default_partial_trace_alg(Hsub, H, complement), kwargs...)
    partial_trace_map(H, Hsub, complement, alg; kwargs...)
end

# The map skips missing states.
partial_trace_map(H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace, ::Nothing, ::AbstractPartialTraceAlg; kwargs...) = transpose(transposed_basis_transformation_map(H, Hsub; projection = true, kwargs...))
function partial_trace_map(H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace, complement::AbstractHilbertSpace, alg::AbstractPartialTraceAlg, mapper = _partial_trace_mapper(H, Hsub, complement); phase_factors = true)
    indK = LinearIndices((1:dim(Hsub), 1:dim(Hsub)))
    indJ = LinearIndices((1:dim(H), 1:dim(H)))
    T = partial_trace_phase_factor_eltype(H)
    Is = Int[]
    Js = Int[]
    Vs = T[]
    # When every combination of a subsystem state and a complement state is in H, the number of terms is exactly dim(H) * dim(Hsub).
    if dim(H) == dim(Hsub) * dim(complement)
        n = dim(H) * dim(Hsub)
        sizehint!(Is, n)
        sizehint!(Js, n)
        sizehint!(Vs, n)
    end
    _foreach_partial_trace_term(CartesianIndices((dim(H), dim(H))), H, Hsub, complement, mapper, alg; phase_factors) do J1, J2, K1, K2, v
        push!(Is, indK[K1, K2])
        push!(Js, indJ[J1, J2])
        push!(Vs, v)
    end
    return _transposed_superoperator(Is, Js, Vs, dim(Hsub)^2, dim(H)^2)
end


function project_on_parities(op::AbstractArray, H, Hs, parities)
    length(Hs) == length(parities) || throw(ArgumentError("The number of `parities` must match the number of subsystems, got $(length(parities)) parities and $(length(Hs)) subsystems."))
    for (bsub, parity) in zip(Hs, parities)
        op = project_on_subparity(op, H, bsub, parity)
    end
    return op
end

function project_on_subparity(op::AbstractArray, H::AbstractHilbertSpace, Hsub::AbstractHilbertSpace, parity)
    P = embed(parityoperator(Hsub), Hsub, H)
    return project_on_parity(op, P, parity)
end

project_on_parity(op::AbstractArray, H::AbstractHilbertSpace, parity) = project_on_parity(op, parityoperator(H), parity)

function project_on_parity(op::AbstractMatrix, P::AbstractMatrix, parity)
    parity in (-1, 1) ||
        throw(ArgumentError("`parity` must be either `1` or `-1`, got $parity."))
    return (op + parity * (P * op * P)) / 2
end
function project_on_parity(op::AbstractVector, P::AbstractMatrix, parity)
    if parity == 1
        return (op .+ P * op) ./ 2
    elseif parity == -1
        return (op .- P * op) ./ 2
    else
        throw(ArgumentError("`parity` must be either `1` or `-1`, got $parity."))
    end
end

@testitem "Parity projection" begin
    import FermionicHilbertSpaces: project_on_parity, project_on_parities
    @fermions f
    Hs = [hilbert_space(f, (2k-1):2k) for k in 1:3]
    H = tensor_product(Hs)
    op = rand(ComplexF64, dim(H), dim(H))
    local_parity_iter = (1, -1)
    all_parities = Base.product([local_parity_iter for _ in 1:length(Hs)]...)
    @test sum(project_on_parities(op, H, Hs, parities) for parities in all_parities) ≈ op

    ops = [rand(ComplexF64, dim(H), dim(H)) for H in Hs]
    for parities in all_parities
        projected_ops = [project_on_parity(op, Hsub, parity) for (op, Hsub, parity) in zip(ops, Hs, parities)]
        local op = tensor_product(projected_ops, Hs, H)
        @test op ≈ project_on_parities(op, H, Hs, parities)
    end
end

@testitem "Entanglement entropy" begin
    import FermionicHilbertSpaces: von_neumann_entropy
    @fermions f
    H = hilbert_space(f, 1:2)
    ψ = [0, 1, 1, 0] / sqrt(2)
    @test von_neumann_entropy(partial_trace(ψ * ψ', H => hilbert_space(f, 1:1))) ≈ log(2)
    @test von_neumann_entropy(ψ * ψ') ≈ 0 atol = 1.0e-12
end

@testitem "Partial trace with missing states" begin
    using LinearAlgebra
    @fermions a
    H1 = hilbert_space(a, 1:2, NumberConservation(1))
    H2 = hilbert_space(a, 3:4, NumberConservation(1))
    H = hilbert_space(a, 1:4, NumberConservation(2))
    m1 = rand(ComplexF64, dim(H1), dim(H1))
    m2 = rand(ComplexF64, dim(H2), dim(H2))
    p = FermionicHilbertSpaces.state_mapper(H, (H1, H2))

    m12 = tensor_product((m1, m2), (H1, H2) => H)
    m1ext = embed(m1, H1 => H)
    m2ext = embed(m2, H2 => H)
    @test m1ext * m2ext ≈ m12
    m21 = tensor_product((m2, m1), (H2, H1) => H)
    @test m2ext * m1ext ≈ m21
    alg1 = FermionicHilbertSpaces.FullPartialTraceAlg()
    alg2 = FermionicHilbertSpaces.SubsystemPartialTraceAlg()
    m12_traced1_alg1 = partial_trace(m12, H => H1; alg=alg1)
    m12_traced2_alg1 = partial_trace(m12, H => H2; alg=alg1)
    m12_traced1_alg2 = partial_trace(m12, H => H1; alg=alg2)
    m12_traced2_alg2 = partial_trace(m12, H => H2; alg=alg2)
    @test m12_traced1_alg1 ≈ m1 * tr(m2)
    @test m12_traced2_alg1 ≈ m2 * tr(m1)
    @test m12_traced1_alg2 ≈ m1 * tr(m2)
    @test m12_traced2_alg2 ≈ m2 * tr(m1)

    m12full = rand(ComplexF64, dim(H), dim(H))
    Hsub, Hcomp = hilbert_space(a, 1:2), hilbert_space(a, 3:4) # together they form states that are not in H
    msub = rand(ComplexF64, dim(Hsub), dim(Hsub))
    for alg in (alg1, alg2)
        # m12full has weight on states of H whose part on modes 1:2 is not in H1
        @test_throws ArgumentError partial_trace(m12full, H => H1; alg)
        # the trace drops nothing from combinations of Hsub and Hcomp that are not in H, but msub ⊗ I maps states of H there
        @test partial_trace(m12full, H => Hsub; complement=Hcomp, alg) ≈ partial_trace(m12full, H => Hsub; alg=alg1)
        @test embed(Hsub => H; complement = Hcomp, alg)(msub) ≈ embed(msub, Hsub => H; complement = Hcomp, projection = true)
        # H2 lacks the parts on modes 3:4 with zero or two particles
        @test_throws ArgumentError partial_trace(m12full, H => Hsub; complement=H2, alg)
        # misses mode 4
        @test_throws ArgumentError partial_trace(m12full, H => Hsub; complement = hilbert_space(a, 3:3), alg)
        @test_throws ArgumentError partial_trace(H => Hsub; complement = hilbert_space(a, 3:3), alg)
    end
    @test_throws ArgumentError embed(msub, Hsub => H; complement=Hcomp)

    @bosons b
    Hp = tensor_product(hilbert_space(a, 1:2), hilbert_space(b, 1:2, 3); constraint=NumberConservation(2))
    Hpsub = subregion(tensor_product(hilbert_space(a[1]), hilbert_space(b[1], 3)), Hp)
    mp = rand(ComplexF64, dim(Hp), dim(Hp))
    @test partial_trace(mp, Hp => Hpsub; alg=alg2) ≈ partial_trace(mp, Hp => Hpsub; alg=alg1)

    H = hilbert_space(a, 1:4, NumberConservation(1))
    v1, v2 = [0, 1, 0, 0], [1, 0, 0, 0] # one particle on mode 1, and the vacuum
    Hfull = hilbert_space(a, 1:4)
    @test generalized_kron((v1, v2), (Hsub, Hcomp) => H) == FermionicHilbertSpaces.change_basis(generalized_kron((v1, v2), (Hsub, Hcomp) => Hfull), Hfull => H)
    @test_throws ArgumentError generalized_kron((ones(4), v2), (Hsub, Hcomp) => H)
end

@testitem "Partial trace and embed of sparse matrices" begin
    using SparseArrays
    @fermions f
    Hcons = hilbert_space(f, 1:4, NumberConservation(2))
    Hfull = hilbert_space(f, 1:2)
    # a subsystem, and a space with the same atoms (a basis transformation)
    for (H, Hsub) in ((Hcons, subregion(Hfull, Hcons)), (Hfull, hilbert_space(f, 1:2, ParityConservation())))
        pt = partial_trace(H => Hsub)
        emb = embed(Hsub => H; projection = true)
        m = sprand(ComplexF64, dim(H), dim(H), 0.3)
        msub = sprand(ComplexF64, dim(Hsub), dim(Hsub), 0.5)
        @test pt(m) ≈ partial_trace(Matrix(m), H => Hsub)
        for alg in (FermionicHilbertSpaces.FullPartialTraceAlg(), FermionicHilbertSpaces.SubsystemPartialTraceAlg())
            @test partial_trace(m, H => Hsub; alg) ≈ partial_trace(Matrix(m), H => Hsub)
        end
        @test pt(zeros(ComplexF64, dim(Hsub), dim(Hsub)), m) ≈ partial_trace(Matrix(m), H => Hsub)
        @test emb(msub) ≈ embed(Matrix(msub), Hsub => H; projection = true)
        @test_throws DimensionMismatch pt(sprand(dim(H) + 1, dim(H) + 1, 0.5))
    end

    # basis states 2 and 3 of Hfull form Hsec
    Hsec = hilbert_space(f, 1:2, NumberConservation(1))
    m = sparse([2, 2, 3], [2, 3, 3], [1.0, 2.0, 3.0], 4, 4)
    m[1, 1] = 0 # a stored zero is no weight
    @test FermionicHilbertSpaces.change_basis(m, Hfull => Hsec) == m[2:3, 2:3]
    @test FermionicHilbertSpaces.change_basis(m[:, 3], Hfull => Hsec) == m[2:3, 3]
    for (i, j) in ((4, 2), (2, 4))
        mleak = copy(m)
        mleak[i, j] = 1
        @test_throws ArgumentError FermionicHilbertSpaces.change_basis(mleak, Hfull => Hsec)
        @test FermionicHilbertSpaces.change_basis(mleak, Hfull => Hsec; projection = true) == m[2:3, 2:3]
    end
    @test_throws ArgumentError FermionicHilbertSpaces.change_basis(sparsevec([4], [1.0], 4), Hfull => Hsec)
end

@testitem "Partial trace of a low-rank matrix" begin
    import FermionicHilbertSpaces: LowRankMatrix, FullPartialTraceAlg, SubsystemPartialTraceAlg
    @fermions f
    H = hilbert_space(f, 1:6, NumberConservation(3))
    Hsub = subregion(hilbert_space(f, [1, 3, 5]), H)
    L = LowRankMatrix(rand(ComplexF64, dim(H), 2), rand(ComplexF64, dim(H), 2))
    ref = partial_trace(Matrix(L), H => Hsub; alg=FullPartialTraceAlg())
    for alg in (FullPartialTraceAlg(), SubsystemPartialTraceAlg())
        @test partial_trace(L, H => Hsub; alg) ≈ ref
    end
end

@testitem "change_basis by gather" begin
    using LinearAlgebra: I
    import FermionicHilbertSpaces: change_basis, partial_trace!, NoScalarIndexingAlg
    using FermionicHilbertSpaces: Axes
    alg = NoScalarIndexingAlg()
    @fermions f
    @bosons b
    H = hilbert_space(f, 1:4)
    Hsec = hilbert_space(f, 1:4, NumberConservation(2))
    Hout = hilbert_space(f, 1:4, NumberConservation(1))
    Hfb, Hbf = tensor_product(hilbert_space(f, 1:2), hilbert_space(b[1], 3)), tensor_product(hilbert_space(b[1], 3), hilbert_space(f, 1:2))
    for (Hfrom, Hto, projection) in ((Hsec, H, false), (Axes(Hout, Hsec), H, false), (Hfb, Hbf, false), (H, Axes(Hout, Hsec), true))
        n = Hto isa Axes ? 2 : 1
        xs = Hfrom isa Axes ? (rand(ComplexF64, dim(Hout), dim(Hsec)),) : (rand(ComplexF64, dim(Hfrom)), rand(ComplexF64, dim(Hfrom), dim(Hfrom)))
        for x in xs
            ndims(x) < n && continue
            @test change_basis(x, Hfrom => Hto; projection, alg) == change_basis(x, Hfrom => Hto; projection)
        end
    end
    @test_throws ArgumentError change_basis(rand(dim(H), dim(H)), H => Hsec; alg)
    @test_throws ArgumentError change_basis(rand(dim(H)), H => Hsec; alg)
    @test_throws ArgumentError change_basis(rand(dim(H)), H => Hsec; alg = :sparse)
    @test_throws ArgumentError change_basis(I, H => H; alg)

    # `H` and `Hsub` have the same atoms, so there is no complement
    Hsub = hilbert_space(f, 1:4, NumberConservation(1:2))
    ρ = rand(dim(H), dim(H))
    ψ = rand(dim(H))
    @test partial_trace(ρ, H => Hsub; alg, projection = true) == partial_trace(ρ, H => Hsub; projection = true)
    @test partial_trace!(zeros(dim(Hsub), dim(Hsub)), ρ, H => Hsub; alg, projection = true) == partial_trace(ρ, H => Hsub; projection = true)
    @test partial_trace(ψ, H => Hsub; alg, projection = true) ≈ partial_trace(ψ, H => Hsub; projection = true)
    @test_throws ArgumentError partial_trace(I, H => Hsub; alg)
end

@testitem "Partial trace by gather" begin
    using LinearAlgebra: I
    import FermionicHilbertSpaces: NoScalarIndexingAlg, partial_trace!, state_index
    alg = NoScalarIndexingAlg()
    @fermions f
    @spins s
    @bosons b
    Hcons = hilbert_space(f, 1:6, NumberConservation(3))
    Hprod = tensor_product(hilbert_space(f, 1:3), hilbert_space(s[1], 1 // 1), hilbert_space(b[1], 3))
    Hsmall = hilbert_space(f, 1:3)
    @majoranas y
    Hmaj = hilbert_space(y, 1:6)
    for (H, Hsub) in (
            (hilbert_space(f, 1:5), hilbert_space(f, [2, 4])),
            (Hcons, subregion(hilbert_space(f, [1, 4]), Hcons)),
            (Hprod, tensor_product(hilbert_space(f, 2:2), hilbert_space(b[1], 3))),
            (Hsmall, Hsmall),
            (Hmaj, subregion(hilbert_space(y, 3:4), Hmaj)),
        )
        ρ = rand(ComplexF64, dim(H), dim(H))
        ψ = rand(ComplexF64, dim(H))
        @test partial_trace(ρ, H => Hsub; alg) ≈ partial_trace(ρ, H => Hsub)
        @test partial_trace(ψ, H => Hsub; alg) ≈ partial_trace(ψ, H => Hsub)
        @test partial_trace!(zeros(ComplexF64, dim(Hsub), dim(Hsub)), ψ, H => Hsub; alg) ≈ partial_trace(ψ, H => Hsub)
        @test partial_trace!(zeros(ComplexF64, dim(Hsub), dim(Hsub)), ρ, H => Hsub; alg) ≈ partial_trace(ρ, H => Hsub)
    end

    # the state with modes 1 and 2 occupied has no part in Hsub
    H = hilbert_space(f, 1:4, NumberConservation(2))
    Hsub = hilbert_space(f, 1:2, NumberConservation(1))
    ρ = rand(dim(H), dim(H))
    ψ = rand(dim(H))
    @test_throws ArgumentError partial_trace(ρ, H => Hsub; alg)
    @test_throws ArgumentError partial_trace(ψ, H => Hsub; alg)
    ρ[state_index(FockNumber(3), H), :] .= NaN
    @test partial_trace(ρ, H => Hsub; alg, projection = true) ≈ partial_trace(ρ, H => Hsub; projection = true)
    @test_throws ArgumentError partial_trace(I, H => Hsub; alg)
    @test_throws ArgumentError partial_trace(rand(dim(H), dim(H)), H => Hsub; alg = :other)
end

@testitem "Partial trace and embed across truncations" begin
    import FermionicHilbertSpaces: FullPartialTraceAlg, SubsystemPartialTraceAlg
    @fermions f
    @bosons b
    @spin s
    Hb1, Hb2 = (hilbert_space(b[1], n) for n in 2:3)
    Hf2 = hilbert_space(f, 1:2)
    Hf1 = hilbert_space(f, 1:2, NumberConservation(1))
    Hs1 = hilbert_space(s, 1//2)
    Hs2 = hilbert_space(s, 3//2)
    tp(h) = h
    tp((h1, h2)::Tuple) = tensor_product((h1, h2))
    for (hsmall, hbig) in [(Hb1, Hb2), (Hb1, (Hb2, Hf1)),
        (Hf1, Hf2), (Hf1, (Hb1, Hf2)),
            ((Hb1, Hf1), (Hb2, Hf1)), ((Hb1, Hf1), (Hb1, Hf2)), ((Hb1, Hf1), (Hb2, Hf2)),
        ((Hb1, Hf2), (Hb2, Hf2)),
        (Hs1, Hs2), ((Hs1, (Hs2, Hf1)))]
        Hsmall = tp(hsmall)
        Hbig = tp(hbig)
        dsmall = dim(Hsmall)
        dbig = dim(Hbig)
        Msmall = rand(dsmall, dsmall)
        Mbig = rand(dbig, dbig)

        for alg in (FullPartialTraceAlg(), SubsystemPartialTraceAlg())
            @test_throws ArgumentError partial_trace(Mbig, Hbig => Hsmall; alg)
            @test size(partial_trace(Mbig, Hbig => Hsmall; alg, projection = true)) == (dsmall, dsmall)
            @test embed(Hsmall => Hbig; alg)(Msmall) ≈ embed(Msmall, Hsmall => Hbig)
        end
        @test size(embed(Msmall, Hsmall => Hbig)) == (dim(Hbig), dim(Hbig))


        same_space = try
            FermionicHilbertSpaces.match_atoms(Hbig, Hsmall)
            true
        catch e
            false
        end
        if same_space # if Hsmall has the same labels, but smaller basis set:
            @test size(partial_trace(Msmall, Hsmall => Hbig)) == (dim(Hbig), dim(Hbig))

            pt = partial_trace(Hsmall => Hbig)
            emb = embed(Hsmall => Hbig)

            inds = indices(Hsmall, Hbig)[:]
            Mbigrestricted = zeros(eltype(Mbig), dim(Hbig), dim(Hbig))
            Mbigrestricted[inds, inds] = Mbig[inds, inds]
            ptM = partial_trace(Mbigrestricted, Hbig => Hsmall, alg = FullPartialTraceAlg(), projection = false)
            @test ptM == Mbigrestricted[inds, inds]
            @test partial_trace(Mbigrestricted, Hbig => Hsmall, alg = SubsystemPartialTraceAlg(), projection = false) == ptM

            @test embed(Mbigrestricted, Hbig => Hsmall) ≈ Mbigrestricted[inds, inds]
            @test_throws ArgumentError embed(Mbig, Hbig => Hsmall) # drops states, so errors
            @test emb(Msmall) ≈ pt(Msmall) ≈ partial_trace(Msmall, Hsmall => Hbig) ≈ embed(Msmall, Hsmall => Hbig)
        end
    end
end

@testitem "In-place partial trace onto the same atoms" begin
    import FermionicHilbertSpaces: partial_trace!
    @fermions f
    H = hilbert_space(f, 1:2)
    Hsub = hilbert_space(f, 1:2, ParityConservation()) # the same states, ordered by parity
    m = rand(ComplexF64, dim(H), dim(H))
    mout = zeros(ComplexF64, dim(Hsub), dim(Hsub))
    @test partial_trace!(mout, m, H => Hsub) === mout
    @test mout ≈ partial_trace(m, H => Hsub)
    H4 = hilbert_space(f, 1:4)
    M = rand(dim(H4), dim(H4))
    @test_throws ArgumentError partial_trace!(view(M, 1:4, 1:4), M, H4 => H)
    @test_throws ArgumentError partial_trace!(m, m, H => Hsub)
end

@testitem "change_basis requires the same atoms" begin
    import FermionicHilbertSpaces: change_basis, basis_transformation
    @fermions f
    @bosons b
    Hb1 = hilbert_space(b[1], 3)
    Hb2 = hilbert_space(b[2], 3)
    Hf = hilbert_space(f, 1:2)

    # Different atoms with identical basis states
    @test_throws ArgumentError basis_transformation(Hb1, Hb2)
    @test_throws ArgumentError change_basis(rand(3, 3), Hb1, Hb2)
    @test_throws ArgumentError indices(Hb1, Hb2)
    # Missing or extra atoms
    @test_throws ArgumentError change_basis(rand(3, 3), Hb1, tensor_product(Hb1, Hf))
    @test_throws ArgumentError change_basis(rand(12, 12), tensor_product(Hb1, Hf), Hb1)

    # Pair syntax
    m = rand(3, 3)
    @test change_basis(m, Hb1 => hilbert_space(b[1], 4)) == change_basis(m, Hb1, hilbert_space(b[1], 4))

    # Groups in different orders
    Hfb = tensor_product(Hf, Hb1)
    Hbf = tensor_product(Hb1, Hf)
    op = f[1]' * f[2] * b[1]' + hc
    mfb = representation(op, Hfb)
    mbf = representation(op, Hbf)
    @test change_basis(mfb, Hfb => Hbf) ≈ mbf
    @test change_basis(mbf, Hbf => Hfb) ≈ mfb
    v = rand(dim(Hfb))
    @test change_basis(change_basis(v, Hfb => Hbf), Hbf => Hfb) == v
end

@testitem "change_basis with Axes" begin
    using LinearAlgebra
    import FermionicHilbertSpaces: change_basis
    using FermionicHilbertSpaces: Axes
    @fermions f
    H = hilbert_space(f, 1:3)
    Hout = hilbert_space(f, 1:3, NumberConservation(1))
    Hin = hilbert_space(f, 1:3, NumberConservation([1, 2]))
    rows, cols = indices(Hout, H), indices(Hin, H)
    m = rand(dim(H), dim(H))

    @test_throws ArgumentError change_basis(m, H => Axes(Hout, Hin))
    blk = change_basis(m, H => Axes(Hout, Hin); projection = true)
    @test blk == m[rows, cols]

    @test change_basis(change_basis(blk, Axes(Hout, Hin) => H), H => Axes(Hout, Hin)) == blk

    @test change_basis(2I, H => Axes(Hout, Hin); projection = true) == 2I(dim(H))[rows, cols]
    @test_throws ArgumentError change_basis(2I, Axes(Hout, Hin) => H)
    v = rand(dim(H))
    @test change_basis(v, H => Axes(Hout); projection = true) == v[rows]
end
