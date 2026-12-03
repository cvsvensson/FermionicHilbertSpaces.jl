"""
    EagerDenseRepr{T}()
    EagerDenseRepr()

Internal format, selected by `Matrix{T}` in [`representation`](@ref), that builds a dense `Matrix` with element type `T`.
Without `T`, the element type follows from the operator, see [`mat_eltype`](@ref).
"""
struct EagerDenseRepr{T} end
"""
    EagerSparseRepr{T}()
    EagerSparseRepr()

Internal format, selected by `SparseMatrixCSC{T}` in [`representation`](@ref), that builds a `SparseMatrixCSC` with element type `T`.
This is the default format. Without `T`, the element type follows from the operator, see [`mat_eltype`](@ref).
"""
struct EagerSparseRepr{T} end
EagerSparseRepr() = EagerSparseRepr{Missing}()
EagerDenseRepr() = EagerDenseRepr{Missing}()
"""
    PartitionedSparseRepr(; backend, row_partition=nothing, col_partition=nothing, nparts=4)

Format argument of [`representation`](@ref) that builds a distributed sparse matrix with
PartitionedArrays.jl. `backend` is applied to the part indices, for example `DebugArray`
or `distribute_with_mpi`. Without explicit partitions, rows and columns are split uniformly
into `nparts` parts. Requires `using PartitionedArrays`.
"""
struct PartitionedSparseRepr{B,R,C}
    backend::B
    row_partition::R
    col_partition::C
    nparts::Int
end

PartitionedSparseRepr(; backend=nothing, row_partition=nothing, col_partition=nothing, nparts::Int=4) =
    PartitionedSparseRepr{typeof(backend),typeof(row_partition),typeof(col_partition)}(backend, row_partition, col_partition, nparts)

"""
    LazyRepr(input=missing)

Internal format, selected by `:lazy` in [`representation`](@ref), that gives a matrix-free `SciMLOperators`
operator wrapping a [`LazyOperator`](@ref). `input` is the kind of
vector the operator is prepared for: `:dense`, `:sparse`, or an array whose type and size
are used. With `missing`, a dense vector is used for small spaces and a sparse one otherwise.
"""
struct LazyRepr{T}
    input::T
end
LazyRepr() = LazyRepr(missing)

abstract type AbstractChunkingStrategy end
"""
    NoChunking()

Chunking strategy for the `chunking` keyword of [`representation`](@ref) that builds the
matrix, or applies a lazy operator, serially. This is the default.
"""
struct NoChunking <: AbstractChunkingStrategy end
"""
    TermChunking(scheduler)

Chunking strategy for the `chunking` keyword of [`representation`](@ref) that runs in
parallel with an OhMyThreads.jl `scheduler`. Lazy operators split the work by terms of the
operator. Requires `using OhMyThreads`.
"""
struct TermChunking{S} <: AbstractChunkingStrategy
    scheduler::S
end
"""
    StateChunking(scheduler)

Chunking strategy for the `chunking` keyword of [`representation`](@ref) that runs in
parallel with an OhMyThreads.jl `scheduler`. Lazy operators split the work by basis states.
Requires `using OhMyThreads`.
"""
struct StateChunking{S} <: AbstractChunkingStrategy
    scheduler::S
end

# A factor type that is not concrete, as in a product of different operator types, says nothing about the
# matrix elements, so the factors are promoted one by one.
function mat_eltype(x::NCAdd{C, NCMul{C2, S, F}}) where {C, C2, S, F}
    isconcretetype(S) && return _term_eltype(C, S)
    return _factors_eltype(C, Iterators.flatten(term.factors for term in keys(x.dict)))
end
function mat_eltype(x::NCMul{C, S}) where {C, S}
    isconcretetype(S) && return _term_eltype(C, S)
    return _factors_eltype(C, x.factors)
end
_factors_eltype(C, factors) = mapreduce(f -> _term_eltype(C, typeof(f)), promote_type, factors; init = C)
mat_eltype(::S) where {S} = mat_eltype(S)
"""
    mat_eltype(::Type{K})

Element type of the matrix elements of operators of kind `K`. Matrix
representations promote it with the coefficients of the expression, after giving its floats
the precision of float coefficients. The fallback is `Float64`, so a kind with
complex matrix elements must add a method, for example `mat_eltype(::Type{MyKind}) = ComplexF64`.
"""
mat_eltype(::Type{S}) where {S} = Float64

_term_eltype(::Type{C}, ::Type{S}) where {C, S} = promote_type(C, _with_precision(mat_eltype(S), _precision(C)))
# The float type of `T`, and `nothing` for a type such as `Int`, which doesn't request a precision
_precision(::Type{P}) where {P <: AbstractFloat} = P
_precision(::Type{Complex{P}}) where {P <: AbstractFloat} = P
_precision(::Type) = nothing
_with_precision(::Type{T}, ::Nothing) where {T} = T
_with_precision(::Type{<:AbstractFloat}, ::Type{P}) where {P} = P
_with_precision(::Type{<:Complex{<:AbstractFloat}}, ::Type{P}) where {P} = Complex{P}
_with_precision(::Type{T}, ::Type) where {T} = T
_amp_at_precision(amp, ::Type{P}) where {P} = convert(_with_precision(typeof(amp), P), amp)

# Gives the coefficients the precision of the element type of the format, so that the amplitudes are computed in it
_at_format_precision(op, repr) = _at_precision(op, _precision(_repr_eltype(Nothing, repr)))
_at_precision(op, ::Nothing) = op
_at_precision(op, ::Type) = op
_at_precision(op::AbstractSym, ::Type{P}) where {P} = NCMul(one(P), [op])
_at_precision(op::NCMul, ::Type{P}) where {P} = NCMul(_coeff_at_precision(op.coeff, P), op.factors)
_at_precision(op::NCAdd, ::Type{P}) where {P} =
    NCAdd(_coeff_at_precision(op.coeff, P), Dict(k => _coeff_at_precision(v, P) for (k, v) in pairs(op.dict)))
_coeff_at_precision(c::Union{Integer, Rational, AbstractFloat}, ::Type{P}) where {P} = P(c)
_coeff_at_precision(c::Complex{<:Union{Integer, Rational, AbstractFloat}}, ::Type{P}) where {P} = Complex{P}(c)
_coeff_at_precision(c, ::Type) = c


function operator_indices_and_amplitudes!(accumulator, op, space; kwargs...)
    precomp = precomputation_before_operator_application(op, space)
    return operator_indices_and_amplitudes_generic!(accumulator, op, space, precomp; kwargs...)
end

# Whether `outind` lies outside the space and `projection` allows skipping it. Throws if it lies outside and `projection` is false.
function _skip_outside(outind, projection)
    iszero(outind) || return false
    projection || throw(ArgumentError("The operator maps basis states of this space to states outside it. Pass `projection=true` to drop those matrix elements (correct when the operator should act within this subspace), or use a space that also contains the output states (e.g. one including the neighbouring sectors)."))
    return true
end
# On a transposed group, `newstate` holds the transposed action: an output outside the space is an element
# ⟨state|op|t⟩ with t outside the space, which is not part of the matrix. Only the other groups can leave the space.
# On the transpose of `Axes(Hout, Hin)`, all groups are transposed and `state` lies outside the output space.
_skip_outside(outind, projection, newstate, state, space) =
    _skip_outside(outind, projection || iszero(outind) && (_istransposed(space) || isbasisstate(_keep_transposed_parts(newstate, state, space), space)))

function operator_indices_and_amplitudes_generic!(accumulator, op, space, precomp; projection)
    Hin, Hout = _input_space(space), _output_space(space)
    for (inind, state) in enumerate(basisstates(Hin))
        newstate, amp = _apply_local_operators(op, state, Hin, precomp)
        if !iszero(amp)
            outind = state_index(newstate, Hout)
            if !_skip_outside(outind, projection, newstate, state, Hout)
                push_inds_amps!(accumulator, outind, inind, amp)
            end
        end
    end
    return accumulator
end
@inline function chunked_operator_indices_and_amplitudes_generic!(accumulator, op, space, precomp, input_inds, col_offset; projection)
    Hin, Hout = _input_space(space), _output_space(space)
    for inind in input_inds
        state = basisstate(inind, Hin)
        newstate, amp = _apply_local_operators(op, state, Hin, precomp)
        if !iszero(amp)
            outind = !(space isa Axes) && newstate == state ? inind : state_index(newstate, Hout)
            if !_skip_outside(outind, projection, newstate, state, Hout)
                push_inds_amps!(accumulator, outind, inind - col_offset, amp)
            end
        end
    end
    return accumulator
end
function push_inds_amps!((outinds, ininds, amps), outind, inind, amp)
    push!(outinds, outind)
    push!(ininds, inind)
    push!(amps, amp)
    return nothing
end
function push_inds_amps!(m::AbstractMatrix, outind, inind, amp)
    m[outind, inind] += amp
end


# The term application chain is inlined down to `apply_local_operator`: a non-inlined call copies the
# term, whose labels are heap references, to a GC-rooted stack slot, which costs more than applying it.
@inline function _apply_local_operators(op, state, space, precomp)
    apply_local_operators(op, state, space, precomp; transpose=false)
end

"""
    apply_local_operators(op::NCMul, state, space, precomps; transpose) -> (newstate, amplitude)

Apply the product `op`, including its coefficient, to the basis state `state` of `space`.
`precomps` holds one value per factor, from [`_precomputation_before_operator_application`](@ref).
With `transpose=true`, apply the transpose of `op` instead. The generic method applies the factors one by one with
[`apply_local_operator`](@ref). A method for products of one operator type can be faster,
as for fermions, where the whole product acts on a Fock state with bit operations.
"""
@inline function apply_local_operators(op::NCMul{C, S}, state, space, precomps; transpose) where {C, S}
    # Accumulate in the element type of the matrix so that `amp` keeps one type through the loop. It is taken from the
    # factor type so that it costs nothing per state; with factors of different types, `amp` is promoted by their amplitudes.
    T = _term_eltype(C, S)
    P = something(_precision(T), Float64)
    amp = convert(T, op.coeff)
    if !transpose
        for (factor, precomp) in Iterators.reverse(zip(op.factors, precomps))
            state, _amp = apply_local_operator(factor, state, space, precomp, P)
            iszero(_amp) && return state, zero(T)
            amp *= _amp_at_precision(_amp, P)
        end
    else
        for (factor, precomp) in zip(op.factors, precomps)
            state, _amp = apply_local_operator(adjoint(factor), state, space, precomp, P)
            iszero(_amp) && return state, zero(T)
            amp *= conj(_amp_at_precision(_amp, P))
        end
    end
    return state, amp
end

struct TupleConcretizer end
struct NoConcretizer end
___concretize(factors, ::TupleConcretizer) = Tuple(factors)
___concretize(factors, ::NoConcretizer) = factors
__concretize(x::NCMul, concr) = NCMul(x.coeff, ___concretize(x.factors, concr))
__concretize(x::NCAdd, concr) = sum(__concretize(term, concr) for term in NCterms(x)) + x.coeff
__concretize(x::ProductOperator, concr) = ProductOperator(map(op -> __concretize(op, concr), x.ops), x.spaces, x.inds)

"""
    partition_product(op::NCMul, bases, spaces)

Split `op` into a `ProductOperator` with one `NCMul` per basis it acts on.
"""
function partition_product(op::NCMul, bases, spaces)
    parts = NonCommutativeProducts.split_by_group(op)
    group_inds = map(((_, part),) -> _basis_index(symbolic_group(first(part.factors)), bases), parts)
    any(iszero, group_inds) && throw(ArgumentError("Not all factors of the operator belong to a basis of the provided space."))
    inds = sort!(unique(group_inds))
    ops = ntuple(k -> _part_on_basis(parts, group_inds, inds[k]), length(inds))
    return ProductOperator(ops, spaces[inds], inds)
end
# A product that isn't sorted can have several runs of factors on one basis. Operators on different bases commute, so
# the runs can be joined.
function _part_on_basis(parts, group_inds, ind)
    runs = [last(part) for (part, i) in zip(parts, group_inds) if i == ind]
    length(runs) == 1 && return only(runs)
    return NCMul(prod(run -> run.coeff, runs), reduce(vcat, [run.factors for run in runs]))
end
_basis_index(basis, bases) = something(findfirst(==(basis), bases), 0)

# Other formats have no identity matrices for the groups without factors
function _matrix_representation(op::NCMul, bases, space::ProductSpace, repr::Union{EagerDenseRepr, EagerSparseRepr}, chunking; kwargs...)
    spaces = groups(space)
    length(spaces) == 1 && return _term_matrix_representation(op, only(spaces), repr, chunking; kwargs...)
    prodop = partition_product(op, bases, spaces)
    matrices = map(enumerate(spaces)) do (n, local_space)
        m = findfirst(==(n), prodop.inds)
        local_op = !isnothing(m) ? prodop.ops[m] : missing
        _term_matrix_representation(local_op, local_space, repr, chunking; kwargs...)
    end
    return _kron_groups(matrices, prodop.inds, repr)
end
# Kronecker product of the group matrices, with the first group as the fastest-varying index.
# Only the groups in `active` have a matrix other than the identity.
_kron_groups(matrices, active, repr) = _kron_groups_generic(matrices)
function _kron_groups_generic(matrices)
    mergedmatrices = _merge_diags(matrices)
    return foldl(kron, Iterators.reverse(mergedmatrices))
end
function _kron_groups(matrices, active, repr::EagerSparseRepr)
    if isempty(active) || !all(n -> matrices[n] isa SparseMatrixCSC, active)
        return _kron_groups_generic(matrices)
    end
    first_active, last_active = extrema(active)
    # Bool identities between the active groups keep the element type and the values of the other factors
    inner = map(first_active:last_active) do n
        n in active ? matrices[n] : sparse(I(size(matrices[n], 1)))
    end
    core = foldl(kron, Iterators.reverse(inner))
    # The element type also includes that of the identity matrices of the inactive groups
    n_identity = findfirst(!in(active), eachindex(matrices))
    T = isnothing(n_identity) ? eltype(core) : promote_type(eltype(core), eltype(matrices[n_identity]))
    r = prod(n -> size(matrices[n], 1), 1:first_active-1; init=1)
    l = prod(n -> size(matrices[n], 1), last_active+1:length(matrices); init=1)
    l == r == 1 && return convert(SparseMatrixCSC{T,Int}, core)
    return _kron_identities(core, l, r, T)
end
# kron(I(l), A, I(r)) for a SparseMatrixCSC `A`, with element type `T`
function _kron_identities(A, l, r, ::Type{T}) where {T}
    m, n = size(A)
    rows = rowvals(A)
    vals = nonzeros(A)
    nzA = nnz(A)
    colptr = Vector{Int}(undef, l * n * r + 1)
    rowval = Vector{Int}(undef, l * nzA * r)
    nzval = Vector{T}(undef, l * nzA * r)
    colptr[1] = 1
    k = 1
    col = 1
    for b in 0:l-1, j in 1:n, q in 1:r
        for p in nzrange(A, j)
            rowval[k] = (b * m + rows[p] - 1) * r + q
            nzval[k] = vals[p]
            k += 1
        end
        col += 1
        colptr[col] = k
    end
    return SparseMatrixCSC(l * m * r, l * n * r, colptr, rowval, nzval)
end
# Bool keeps the element type of the factors it is multiplied with
function _term_matrix_representation(::Missing, space::AbstractHilbertSpace, repr::Union{EagerDenseRepr,EagerSparseRepr}, chunking; kwargs...)
    return Eye{_repr_eltype(Bool, repr)}(dim(space))
end
function _merge_diags(matrices)
    # go through list of matrices and merge consecutive Diagonals with kron
    newmats = Any[]
    n = 1
    while n <= length(matrices)
        if matrices[n] isa Diagonal
            m = 1
            while m + n <= length(matrices) && matrices[n+m] isa Diagonal
                m += 1
            end
            m > 1 ? push!(newmats, kron(matrices[n:n+m-1]...)) : push!(newmats, matrices[n])
            n += m
        else
            push!(newmats, matrices[n])
            n += 1
        end
    end
    return newmats
end

function _matrix_representation(op::NCMul, bases, space, repr, chunking; kwargs...)
    if isempty(op.factors)
        return _convert_repr_eltype(op.coeff * I(dim(space)), repr)
    else
        newop = length(bases) > 1 ? partition_product(op, bases, groups(_input_space(space))) : op
        return _term_matrix_representation(newop, space, repr, chunking; kwargs...)
    end
end
function _matrix_representation(op::NCAdd, bases, space, repr, chunking; kwargs...)
    if length(bases) == 1
        return _matrix_representation_single_space(op, space, repr, chunking; kwargs...)
    end
    __matrix_representation(op, bases, space, repr, chunking; kwargs...)
end
# The largest dimension of the local matrices that sum terms, and of the diagonal blocks of lazy operators
const MAX_SUM_DIM = 2^12
# The codes of the states of a space (see `ProductCodes`) and the index of their positions, keyed by `code + 1`.
# `nothing` for a space without codes.
struct CodeCoordinates{V, I, R}
    codes::V
    index::I
    radices::R
end
# The coordinates of a product space: all codes `0:dim-1`, at the positions `code + 1`
const FullCodes = CodeCoordinates{<:AbstractUnitRange, Nothing}
code_coordinates(space) = nothing
# On a product space with more than `typemax(Int)` states, positions are not `code + 1`
code_coordinates(space::ProductSpace) = _exact_codes(space) ? CodeCoordinates(0:(dim(space) - 1), nothing, space.radices) : nothing
code_coordinates(space::AbstractSubspace) = _code_coordinates(subspace_states(space), subspace_index(space))
# The codes of `Hin` with the index of `Hout`, when both number their states by codes of the same parent
function code_coordinates(ax::Axes)
    cin, cout = code_coordinates(_input_space(ax)), code_coordinates(_output_space(ax))
    (isnothing(cin) || isnothing(cout) || cin.radices != cout.radices) && return nothing
    return CodeCoordinates(cin.codes, cout.index, cin.radices)
end
_code_coordinates(states, index) = nothing
_code_coordinates(states::ProductCodes, index::RootKeyedIndex) = CodeCoordinates(states.codes, index, states.parent.radices)
# Codes of a subspace with the index of its product space, from `Axes`, have no index either
_position(::CodeCoordinates{<:Any, Nothing}, code) = code + 1
_position(coords::CodeCoordinates, code) = _key_position(coords.index, code + 1)
# The terms of `op` on the groups of `space`, as `KronTerm`s with factors of element type `T` acting on the codes of its
# states (see `code_coordinates`), with their diagonals merged as in `_split_diagonals`. Terms are summed on their
# supports (see `_sum_supports`), so each sum is embedded with identities once instead of once per term. Terms on groups
# with a larger matrix, and on a product space terms on groups that are not consecutive, are products of factors on
# single groups. Terms on a group whose matrix is not built are products of computed factors (`LocalOperator`s).
function _grouped_terms(op::NCAdd, bases, space, ::Type{T}; projection = false, diagonal_dim = MAX_SUM_DIM, tree_split = 10, kwargs...) where {T}
    spaces = groups(_input_space(space))
    terms = _partitioned_terms(NCterms(op), bases, spaces)
    coords = code_coordinates(space)
    isnothing(coords) && return terms
    # A group's matrix is built when it is no larger than the matrices the caller builds anyway. Without `projection`,
    # the matrix of a constrained group would throw for group states that the subspace does not contain.
    tabulated(n) = dim(spaces[n]) <= max(MAX_SUM_DIM, dim(_input_space(space))) &&
        (projection || !(isconstrained(_input_space(space)) || isconstrained(_output_space(space))) || !isconstrained(spaces[n]))
    symbolic = filter(p -> !all(tabulated, p.inds), terms)
    # A sum on all groups would be the whole matrix, which the caller then builds a second time
    maxdim = min(MAX_SUM_DIM, dim(_input_space(space)) ÷ 2)
    by_support = _sum_supports(filter(p -> all(tabulated, p.inds), terms), spaces, coords, maxdim)
    # The factors of the KronTerms are sparse, so the local matrices are built sparse whatever the output format
    local_repr = EagerSparseRepr{T}()
    sums = [(_support_sum(ps, support, spaces, local_repr; tree_split, projection, kwargs...), support) for (support, ps) in by_support if _summable(support, spaces, coords, maxdim)]
    sums = [KronTerm(((A, _layout(coords, spaces, support)),)) for (A, support) in _split_diagonals(sums, spaces, diagonal_dim)]
    rest = Any[p for (support, ps) in by_support if !_summable(support, spaces, coords, maxdim) for p in ps]
    return [sums; _kron_terms(rest, coords, spaces, local_repr; projection, kwargs...); [_computed_term(p, coords) for p in symbolic]]
end
# The products `prodops` by the support of their sum: the groups from their first to their last group, or their own
# groups when the matrix on that range has more than `maxdim` columns. Products on fewer groups join the smallest
# summable support that contains theirs.
function _sum_supports(prodops, spaces, coords, maxdim)
    by_support = Dict{Vector{Int}, Vector{Any}}()
    for prodop in prodops
        range = collect(first(prodop.inds):last(prodop.inds))
        push!(get!(() -> [], by_support, _support_dim(spaces, range) <= maxdim ? range : prodop.inds), prodop)
    end
    supports = sort!([(_support_dim(spaces, s), s) for s in keys(by_support)])
    targets = [(d, t) for (d, t) in supports if _summable(d, t, coords, maxdim)]
    for (d, support) in supports
        i = findfirst(((_, t),) -> t != support && support ⊆ t && haskey(by_support, t), targets)
        isnothing(i) || append!(by_support[last(targets[i])], pop!(by_support, support))
    end
    return by_support
end
# Only compared with limits of at most `MAX_SUM_DIM`, so a float product is exact enough and cannot overflow
_support_dim(spaces, support) = prod(n -> Float64(dim(spaces[n])), support; init = 1.0)
# On full codes, `_kron_mul!` and the counting fold of `_foldl_columns` read the local state of each factor with a
# stride, so a sum on groups that are not consecutive needs listed codes.
_summable(support, spaces, coords, maxdim) = _summable(_support_dim(spaces, support), support, coords, maxdim)
_summable(d::Float64, support, coords, maxdim) = d <= maxdim && (_contiguous(support) || !(coords isa FullCodes))
# The sparse sum of the products `prodops` on the sorted groups `support`
function _support_sum(prodops, support, spaces, repr; tree_split, kwargs...)
    A = _sum_matrices([_support_matrix(p, support, spaces, repr; kwargs...) for p in prodops], repr; tree_split)
    return convert(SparseMatrixCSC, A)
end
_product_terms(op::NCAdd, bases, space, repr::Union{EagerDenseRepr, EagerSparseRepr}; kwargs...) =
    _grouped_terms(op, bases, space, _repr_eltype(Missing, repr); diagonal_dim = dim(_input_space(space)), kwargs...)
_contiguous(support) = last(support) - first(support) + 1 == length(support)
# Where a matrix on the sorted groups `support` finds its local state in a code. A stride needs consecutive groups with
# exact codes, as it reads the radix from the size of the matrix.
_layout(coords, spaces, support) = _exact_codes(coords) && _contiguous(support) ? _code_stride(coords.radices, first(support)) : code_layout(coords, spaces, support)
# The matrix of `prodop` on the sorted groups `support`
function _support_matrix(prodop, support, spaces, repr; kwargs...)
    matrices = map(support) do n
        m = findfirst(==(n), prodop.inds)
        _term_matrix_representation(isnothing(m) ? missing : prodop.ops[m], spaces[n], repr, NoChunking(); kwargs...)
    end
    return _kron_groups(matrices, map(n -> searchsortedfirst(support, n), prodop.inds), repr)
end
_code_stride(radices, n) = prod(m -> radices[m], 1:(n - 1); init = one(eltype(radices)))
# The products `prodops` as `KronTerm`s with a factor per group. Products that differ only in their factor on the first
# group are one term.
function _kron_terms(prodops, coords, spaces, repr; kwargs...)
    products = OrderedDict{Any, Vector{Any}}()
    for p in prodops
        push!(get!(() -> [], products, (p.inds, map(op -> op.factors, Base.tail(p.ops)))), p)
    end
    return [_kron_term(ps, coords, spaces, repr; kwargs...) for ps in values(products)]
end
# The sum of the products `prodops`, which differ only in their factor on the first group
function _kron_term(prodops, coords, spaces, repr; kwargs...)
    matrix(op, n) = _term_matrix_representation(op, spaces[n], repr, NoChunking(); kwargs...)
    p = first(prodops)
    inds = Tuple(p.inds)
    A1 = sum(q -> prod(op -> op.coeff, Base.tail(q.ops); init = true) * matrix(first(q.ops), first(inds)), prodops)
    rest = map((op, n) -> matrix(NCMul(one(op.coeff), op.factors), n), Base.tail(p.ops), Base.tail(inds))
    factors = map((A, n) -> (convert(SparseMatrixCSC, A), _layout(coords, spaces, n:n)), (A1, rest...), inds)
    T = mapreduce(eltype ∘ first, promote_type, factors)
    return KronTerm(map(((A, r),) -> (convert(SparseMatrixCSC{T, Int}, A), r), factors))
end
# The sums `(A, s)` on the sorted groups `s`, with the diagonals of the sums on consecutive groups added into diagonal
# matrices on ranges of groups, since the entries that several sums share are mostly on the diagonal. A range grows
# while its dimension stays at most `maxdim`, so neighbouring sums share one diagonal.
function _split_diagonals(sums, spaces, maxdim)
    ranged = sort!(filter(_contiguous ∘ last, sums); by = first ∘ last)
    isempty(ranged) && return sums
    T = mapreduce(eltype ∘ first, promote_type, ranged)
    rangedim(r) = prod(n -> dim(spaces[n]), r; init = 1)
    diagonals = Tuple{Vector{T}, UnitRange{Int}}[]
    for (A, s) in ranged
        iszero(size(A, 1)) && continue
        (isempty(diagonals) || rangedim(first(last(diagonals[end])):last(s)) > maxdim) && push!(diagonals, (zeros(T, size(A, 1)), first(s):last(s)))
        d, r = diagonals[end]
        if last(r) < last(s)
            d, r = repeat(d, rangedim((last(r) + 1):last(s))), first(r):last(s)
            diagonals[end] = (d, r)
        end
        reshape(d, rangedim(first(r):(first(s) - 1)), size(A, 1), :) .+= transpose(Vector(diag(A)))
    end
    return [[(A - Diagonal(diag(A)), s) for (A, s) in ranged]; [(sparse(Diagonal(d)), r) for (d, r) in diagonals]; filter(!_contiguous ∘ last, sums)]
end
# The term kron(…, A_2, I, A_1, I) of a sum, with identities on the groups that no factor acts on. Each pair `(A, r)` in
# the tuple `factors` is a square matrix on one group or a range of groups, and the stride `r` of the first of them (the
# product of the dimensions of the groups before it), or a `CodeLayout` (see `_layout`).
struct KronTerm{F <: Tuple}
    factors::F
end
mat_eltype(term::KronTerm) = mapreduce(eltype ∘ first, promote_type, term.factors)
__concretize(term::KronTerm, _) = term
# A factor whose column for the local digit `c` is the image of `basisstate(c + 1, space)` under `op`. `radix` is the
# radix of the group's digit in the codes.
struct LocalOperator{O, S, P, R}
    op::O
    space::S
    precomp::P
    radix::R
end
LocalOperator(op, space, radix) = LocalOperator(op, space, precomputation_before_operator_application(op, space), radix)
Base.eltype(F::LocalOperator) = mat_eltype(F.op)
# Every product is one term of factors on single groups, with tuple factors so that it is isbits on a GPU
_computed_term(p::ProductOperator, coords) = KronTerm(
    map(
        (op, space, n) -> (
            LocalOperator(__concretize(op, TupleConcretizer()), space, coords.radices[n]),
            _code_stride(coords.radices, n),
        ), p.ops, p.spaces, Tuple(p.inds)
    )
)
# The image `(state, newstate, amp)` of the state with the local digit `c` of `space`
@inline function _local_image(op, space, precomp, c)
    # Callers pass a digit of a basis state of `space`, from a code or `state_index - 1`, so `0 <= c < dim(space)`
    state = @inbounds basisstate(_digit_index(c, space), space)
    return (state, _apply_local_operators(op, state, space, precomp)...)
end
# Calls `f(row, amp)` for the entries of column `c + 1` of a factor. Row `0` is a state outside a constrained group.
@inline function _foreach_entry(f, A::SparseMatrixCSC, c)
    rows, vals = rowvals(A), nonzeros(A)
    for p in nzrange(A, c + 1)
        f(rows[p], vals[p])
    end
    return
end
@inline function _foreach_entry(f, F::LocalOperator, c)
    state, newstate, amp = _local_image(F.op, F.space, F.precomp, c)
    iszero(amp) && return
    row = state_index(newstate, F.space)
    # As in `_skip_outside`, an image outside a transposed group is an element of a column outside the space
    iszero(row) && isbasisstate(_keep_transposed_parts(newstate, state, F.space), F.space) && return
    return f(row, amp)
end
_ncols(A::SparseMatrixCSC) = size(A, 2)
_ncols(F::LocalOperator) = F.radix
_max_column_entries(A::SparseMatrixCSC) = maximum(diff(SparseArrays.getcolptr(A)); init = 0)
_max_column_entries(::LocalOperator) = 1
const StoredKronTerm = KronTerm{<:Tuple{Vararg{Tuple{SparseMatrixCSC, Any}}}}
precomputation_before_operator_application(::KronTerm, space::AbstractHilbertSpace) = code_coordinates(space)
# Symbolic terms act on the states of the input space
precomputation_before_operator_application(op, ax::Axes) = precomputation_before_operator_application(op, _input_space(ax))
precomputation_before_operator_application(::KronTerm, ax::Axes) = code_coordinates(ax)
function chunked_operator_indices_and_amplitudes_generic!(accumulator, term::KronTerm, space, coords, input_inds, col_offset; projection = false, _...)
    Hout = _output_space(space)
    column = @inline function (acc, j, col_code, cols)
        # On one space, an entry whose code is `col_code` is in row `j`
        # `code === nothing` for an image outside a constrained group
        emit = @inline function (code, amp)
            out = isnothing(code) ? 0 : !(space isa Axes) && code == col_code ? j : _position(coords, code)
            return iszero(out) ? _skip_outside_code(projection, code, col_code, Hout) : push_inds_amps!(acc, out, j - col_offset, amp)
        end
        _push_kron_entries!(emit, term.factors, cols, col_code, true)
        return acc
    end
    return _foldl_columns(column, accumulator, coords, term.factors, input_inds)
end
# `_skip_outside` for an entry with the code `code` outside the space, decoding the states only to throw
_skip_outside_code(projection::Bool, ::Nothing, col_code, space) = _skip_outside(0, projection)
_skip_outside_code(projection::Bool, code, col_code, space) = projection || _skip_outside(0, projection, _code_state(code, space), _code_state(col_code, space), space)
_nentries(term::StoredKronTerm, coords::FullCodes, incols) =
    _foldl_columns((n, _, _, cols) -> n + prod(map(((A, _), c) -> length(nzrange(A, c + 1)), term.factors, cols)), 0, coords, term.factors, incols)
_total_nentries(term::StoredKronTerm, ::FullCodes, N) = prod(map(((A, _),) -> nnz(A), term.factors)) * div(N, prod(map(((A, _),) -> size(A, 2), term.factors)))
# An upper bound on a subspace, where the columns hold different numbers of entries, or for computed factors
_total_nentries(term::KronTerm, coords, N) = N * prod(map(_max_column_entries ∘ first, term.factors))

# `acc = f(acc, j, code, cols)` for the columns `j` in `incols`, with codes `code`, where column `j` of the term
# draws on the 0-based local column `cols[k]` of factor k.
function _foldl_columns(f, acc, coords::CodeCoordinates, factors, incols)
    for j in incols
        code = coords.codes[j]
        acc = f(acc, j, code, map(((A, layout),) -> _local_column(layout, _ncols(A), code), factors))
    end
    return acc
end
# On full codes the local columns are counted up instead of divided out of the codes, as divisions dominate.
# The strides `r` are integers here, as `_summable` allows a `CodeLayout` only for listed codes.
function _foldl_columns(f, acc, coords::FullCodes, factors, incols)
    first_code = first(coords.codes) + first(incols) - 1
    counters = map(((A, r),) -> (rem(first_code, r), rem(div(first_code, r), _ncols(A))), factors)
    for j in incols
        acc = f(acc, j, first_code + j - first(incols), map(last, counters))
        counters = map(factors, counters) do (A, r), (q, c)
            q + 1 < r && return (q + 1, c)
            return (0, c + 1 == _ncols(A) ? 0 : c + 1)
        end
    end
    return acc
end
# Calls `emit(code, amp)` for the entries of the column of a term whose factors draw on their 0-based local columns
# `cols`, starting from the code `code` and amplitude `amp`.
@inline _push_kron_entries!(emit, ::Tuple{}, ::Tuple{}, code, amp) = (emit(code, amp); nothing)
@inline function _push_kron_entries!(emit, factors, cols, code, amp)
    (A, layout), c = first(factors), first(cols)
    _foreach_entry(A, c) do row, val
        @inline # as the loop over the entries, which a call per entry slows several times
        if iszero(row)
            emit(nothing, amp * val)
        else
            _push_kron_entries!(emit, Base.tail(factors), Base.tail(cols), code + _code_shift(layout, row, c), amp * val)
        end
    end
    return nothing
end
_code_state(code, space::AbstractSubspace) = _product_basisstate(code, parent(space))
# The change of the code when a factor maps its 0-based local column `c` to its row `row`
_code_shift(stride::Integer, row, c) = (row - 1 - c) * stride
_code_shift(layout, row, c) = layout.offsets[row] - layout.offsets[c + 1]

# Where a factor on the groups `support` of a product space finds its local state in a code: the local column is the
# sum of the digits of runs of consecutive groups, `(a, b, local stride)` each, and `offsets[i]` is the code of local
# state `i` with zero digits on the other groups. A run continues past a group only if the group is not padded, so its
# digit is the local column on the run. On exact codes a digit is `(code stride, radix)`, and on padded codes it is the
# bit field `(shift, mask)`, as dividing a wide integer is slow. A layout lets a subspace sum the terms on groups that are
# not consecutive, such as long-range couplings, and apply them in one pass instead of one per term.
struct CodeLayout{T}
    digits::Vector{NTuple{3, Int}}
    offsets::Vector{T}
end
function code_layout(coords, spaces, support)
    runs = _code_runs(coords, spaces, support)
    T = eltype(coords.radices)
    offsets = [sum(((s, d, l),) -> T(rem(div(i, l), d)) * s, runs) for i in 0:(prod(r -> r[2], runs; init = 1) - 1)]
    return CodeLayout(_layout_digits(runs, coords), offsets)
end
# The runs `(code stride, radix, local stride)` of the groups `support`, in this order (see `CodeLayout`)
function _code_runs(coords, spaces, support)
    T = eltype(coords.radices)
    runs = Tuple{T, Int, Int}[]
    k, localstride = 1, 1
    while k <= length(support)
        m = k
        while m < length(support) && support[m + 1] == support[m] + 1 && coords.radices[support[m]] == dim(spaces[support[m]])
            m += 1
        end
        radix = prod(n -> dim(spaces[n]), support[k]:support[m])
        push!(runs, (_code_stride(coords.radices, support[k]), radix, localstride))
        k, localstride = m + 1, localstride * radix
    end
    return runs
end
_layout_digits(runs, coords) = _exact_codes(coords) ? runs : [(trailing_zeros(s), nextpow(2, d) - 1, l) for (s, d, l) in runs]
# The groups of a factor with a stride are consecutive, so its local column is one digit of radix `d`, their dimension.
@inline _local_column(stride::Integer, d, code) = _split_digit(code, stride, d)
@inline _local_column(layout::CodeLayout, _, code) = _local_column(layout.digits, code)
@inline function _local_column(digits::Vector{NTuple{3, Int}}, code)
    c = 0
    for (a, b, l) in digits
        c += _layout_digit(code, a, b) * l
    end
    return c
end
_layout_digit(code::Int, stride, radix) = _split_digit(code, stride, radix)
_layout_digit(code, shift, mask) = (code >> shift) % Int & mask
operator_indices_and_amplitudes_generic!(accumulator, term::KronTerm, space, precomp; kwargs...) =
    chunked_operator_indices_and_amplitudes_generic!(accumulator, term, space, precomp, 1:dim(_input_space(space)), 0; kwargs...)
# `_terms_matrix` builds the sum of the terms: `KronTerm`s on spaces with codes for the eager formats, and the symbolic
# terms otherwise.
__matrix_representation(op::NCAdd, bases, space, repr, chunking; tree_split = 10, kwargs...) =
    _sum_terms_matrix(_product_terms(op, bases, space, repr; tree_split, kwargs...), op.coeff, space, repr, chunking; kwargs...)
_product_terms(op::NCAdd, bases, space, repr; _...) = _partitioned_terms(NCterms(op), bases, groups(_input_space(space)))
_partitioned_terms(terms, bases, spaces) = [length(bases) > 1 ? partition_product(term, bases, spaces) : term for term in terms]
# The terms are summed in the element type of their matrices, and the identity term is added in that element type
# promoted with the type of `coeff`.
function _sum_terms_matrix(terms, coeff, space, repr, chunking; kwargs...)
    terms, coeff = _with_identity(terms, coeff, space)
    Tterms = _repr_eltype(mapreduce(mat_eltype, promote_type, terms), repr)
    T = _repr_eltype(promote_type(Tterms, typeof(coeff)), repr)
    Tterms == T && return _terms_matrix(Tterms, terms, coeff, space, repr, chunking; kwargs...)
    summed = _terms_matrix(Tterms, terms, zero(coeff), space, repr, chunking; kwargs...)
    iszero(coeff) && return convert(AbstractMatrix{T}, summed)
    return summed + _terms_matrix(T, (), coeff, space, repr, NoChunking(); kwargs...)
end

function _matrix_representation(op, bases, space, repr, chunking; kwargs...) #Assume op is a single symbolic operator
    _matrix_representation(NCMul(1, [op]), bases, space, repr, chunking; kwargs...)
end


matrix_accumulator(op::ProductOperator, space, repr) = matrix_accumulator(_repr_eltype(mat_eltype(op), repr), 1, _matrix_size(space), repr)
matrix_accumulator(op, space, repr) = matrix_accumulator(_repr_eltype(mat_eltype(op), repr), length(NCterms(op)), _matrix_size(space), repr)
_matrix_size(space) = (dim(_output_space(space)), dim(_input_space(space)))

# The element type given in the format (e.g. `EagerSparseRepr{ComplexF64}()`) takes precedence over the operator's
_repr_eltype(default, ::Union{EagerSparseRepr{T},EagerDenseRepr{T}}) where T = T === Missing ? default : T
_repr_eltype(default, _) = default

function matrix_accumulator(::Type{T}, N::Int, (d1, d2)::Tuple{Int,Int}, ::EagerSparseRepr) where T
    return sparse_matrix_accumulator(T, _sparse_length_guess.(N, (d1, d2)))
end
# Initial number of entries reserved for N terms on d states, mildly increasing with the number of terms
_sparse_length_guess(N, d) = ndigits(N + 1; base=2) * d

function sparse_matrix_accumulator(::Type{T}, (N, M)) where T
    outinds = Int[]
    ininds = Int[]
    amps = T[]
    sizehint!(outinds, N)
    sizehint!(ininds, M)
    sizehint!(amps, N)
    return (outinds, ininds, amps)
end
# Adds `coeff` at the diagonal entries of the columns `cols`, stored at the column indices `cols .- col_offset`
function add_identity!!((outinds, ininds, amps), coeff, space, cols = 1:dim(space), col_offset = 0)
    append!(outinds, cols)
    append!(ininds, cols .- col_offset)
    append!(amps, Fill(coeff, length(cols)))
end
finalize!(accumulator, space) = finalize!(accumulator, dim(_output_space(space)), dim(_input_space(space)))
function finalize!((outinds, ininds, amps), N, M)
    L = length(outinds)
    # `sparse!` throws a BoundsError for zero rows
    iszero(N) && return spzeros(eltype(amps), N, M)
    isconcretetype(eltype(amps)) && return _trimmed!(SparseArrays.sparse!(outinds, ininds, amps, N, M), L)
    return _trimmed!(SparseArrays.sparse!(outinds, ininds, identity.(amps), N, M), L)
end
# `sparse!` stores the matrix in the vectors of its L input entries. Releases their unused room unless L is small.
function _trimmed!(S, L)
    L > 2^12 && foreach(v -> sizehint!(v, length(v)), (SparseArrays.getcolptr(S), rowvals(S), nonzeros(S)))
    return S
end

function matrix_accumulator(::Type{T}, N::Int, (d1, d2), ::EagerDenseRepr) where T
    zeros(T, d1, d2)
end
function add_identity!!(m::Matrix{T}, coeff, space::AbstractHilbertSpace; _...) where T
    view(m, LinearAlgebra.diagind(m)) .+= coeff
    return m
end
# Between two spaces, `coeff * I` is a term that maps each state of `Hin` to its position in `Hout`, on codes when the
# spaces have them
_with_identity(terms, coeff, space) = terms, coeff
_with_identity(terms, coeff, ax::Axes) = iszero(coeff) ? (terms, coeff) : (push!(collect(Any, terms), _identity_term(coeff, ax)), zero(coeff))
_identity_term(coeff, ax::Axes) = isnothing(code_coordinates(ax)) ? NCMul(coeff, Any[]) : KronTerm(((sparse(fill(coeff, 1, 1)), 1),))
function finalize!(m::Matrix, space)
    return m
end


function _matrix_representation_single_space(op::NCAdd, space, repr, chunking; kwargs...)
    return _terms_matrix(_repr_eltype(mat_eltype(op), repr), _with_identity(NCterms(op), op.coeff, space)..., space, repr, chunking; kwargs...)
end

# The matrix of `sum(terms) + coeff * I` with element type `T`. A new format defines a method of this and of
# `_canonicalize_repr`, and of `_convert_repr_eltype` for operators that are a multiple of the identity.
_terms_matrix(::Type{T}, terms, coeff, space, repr::EagerDenseRepr, ::NoChunking; kwargs...) where {T} = _accumulated_matrix(T, terms, coeff, space, repr; kwargs...)

function _accumulated_matrix(::Type{T}, terms, coeff, space, repr; kwargs...) where T
    accumulator = matrix_accumulator(T, length(terms), _matrix_size(space), repr)
    for term in terms
        operator_indices_and_amplitudes!(accumulator, term, space; kwargs...)
    end
    iszero(coeff) || add_identity!!(accumulator, coeff, space)
    return finalize!(accumulator, space)
end

_term_matrix_representation(op, H, repr, chunking; kwargs...) = _terms_matrix(_repr_eltype(mat_eltype(op), repr), (op,), 0, H, repr, chunking; kwargs...)
function _term_matrix_representation(op, H, repr::Union{EagerSparseRepr, EagerDenseRepr}, chunking; kwargs...)
    _accumulator = matrix_accumulator(op, H, repr)
    accumulator = operator_indices_and_amplitudes!(_accumulator, op, H; kwargs...)
    finalize!(accumulator, H)
end

## Automatic basis inference from operator
"""
    symbolic_groups(op)

Extract all unique groups from an operator expression.
Returns a set of the groups found in the operator.
"""
function symbolic_groups(op)
    combine(x, y) = nothing
    reducer = (combine, combine)
    accum = Set()
    f(op) = push!(accum, symbolic_group(op))
    NonCommutativeProducts.ncmapreduce(f, reducer, op)
    return accum
end

"""
    representation(op_or_state, space::AbstractHilbertSpace, [repr]; kwargs...)
    representation(op, Axes(Hout, Hin), [repr]; kwargs...)
    representation(state_expression; kwargs...)

Return the matrix of an operator, or the vector of a state, on `space`. This is the main entry point, which calls
[`matrix_representation`](@ref) or [`vector_representation`](@ref). With `Axes(Hout, Hin)`, `op` is represented as a map
from `Hin` to `Hout`. Without `space`, the expression must consist of symbolic states, and the space is taken from them.

The result is sparse by default. `repr` selects another format: an array type such as `Matrix` or `Matrix{ComplexF64}`
(or a GPU array type such as `CuArray`), a number type such as `Float64` for a sparse result of that element type,
or `:lazy` for a matrix-free operator. Coefficients are converted to the element type of `repr` (a complex coefficient
with `Float64` throws an `InexactError`), and matrix elements are computed in its precision.

```jldoctest
julia> @fermions f;

julia> representation(f[1]' * f[1], hilbert_space(f, 1:1)) == [0 0; 0 1]
true
```
"""
representation

"""
    matrix_representation(op, space::AbstractHilbertSpace, [repr]; kwargs...)
    matrix_representation(op, Axes(Hout, Hin), [repr]; kwargs...)

Return the matrix of the symbolic operator `op` on `space`; see [`representation`](@ref) for `repr`. With
[`Axes`](@ref)`(Hout, Hin)` it maps `Hin` to `Hout`; the two must have the same groups, such as two sectors of the
same modes.

`projection=true` drops matrix elements to states outside the space (outside `Hout` with `Axes`) instead of throwing.
`chunking` is `NoChunking()`, `TermChunking(scheduler)` or `StateChunking(scheduler)`.
"""
function matrix_representation(op, space::AbstractHilbertSpace, repr = EagerSparseRepr(); projection = false, chunking = NoChunking(), kwargs...)
    # The barrier keeps inference from compiling every format a runtime Symbol could select
    repr isa Symbol && return Base.inferencebarrier(matrix_representation)(op, space, _canonicalize_repr(repr); projection, chunking, kwargs...)
    format = _matrix_format(repr)
    # A lazy operator applies to sparse vectors on any space, except for the identity, which is `I(dim)`
    format isa LazyRepr && !trivial_operator(op) || _check_matrix_size(space)
    if trivial_operator(op)
        return _convert_repr_eltype(get_trivial_op_coeff(op) * I(dim(space)), repr)
    end
    _check_operator(op, space)
    format, kwargs = _with_amplitude_eltype(format, op, space, kwargs)
    M = _with_format_eltype(_matrix_representation(_at_format_precision(op, format), _checked_group_ids(op, space), space, format, chunking; projection, kwargs...), format)
    return _symmetrize(M, op, space)
end
function matrix_representation(op, ax::Axes, repr=EagerSparseRepr(); projection=false, chunking=NoChunking(), kwargs...)
    Hout, Hin = _operator_axes(ax)
    Hout == Hin && return matrix_representation(op, Hin, repr; projection, chunking, kwargs...)
    repr = _matrix_format(repr)
    repr isa Union{EagerSparseRepr, EagerDenseRepr, LazyRepr} || throw(ArgumentError("With `Axes(Hout, Hin)`, the format must be sparse, dense or lazy, got $(nameof(typeof(repr)))."))
    _check_operator(op, ax)
    _check_matrix_size(Hin)
    _check_matrix_size(Hout)
    if trivial_operator(op)
        coeff = get_trivial_op_coeff(op)
        repr isa LazyRepr && (repr = EagerSparseRepr())
        return _accumulated_matrix(_repr_eltype(typeof(coeff), repr), _with_identity((), coeff, ax)..., ax, repr; projection)
    end
    repr, kwargs = _with_amplitude_eltype(repr, op, Hin, kwargs)
    return _with_format_eltype(_matrix_representation(_at_format_precision(op, repr), _checked_group_ids(op, Hin), ax, repr, chunking; projection, kwargs...), repr)
end
_check_matrix_size(space) = dim(space) isa Int || throw(ArgumentError("A space with $(dim(space)) states has no stored matrix representation; constrain it first."))
# A space whose basis states are not product states, such as a `SymmetricSector`, can throw for operators it cannot
# represent with `_check_operator` and give the amplitudes of its basis vectors with `_amplitude_eltype`, which is
# given the float precision of the operator and promoted with its element type. `_symmetrize` adjusts the assembled matrix.
_check_operator(op, space) = nothing
_check_operator(op, space::AbstractSubspace) = _check_operator(op, parent(space))
_check_operator(op, ax::Axes) = _check_operator(op, _input_space(ax))
_symmetrize(M, op, space) = M
_amplitude_eltype(space) = nothing
_amplitude_eltype(space::AbstractSubspace) = _amplitude_eltype(parent(space))
_with_amplitude_eltype(format, op, space, kwargs) = _with_amplitude_eltype(format, op, _amplitude_eltype(space), kwargs)
_with_amplitude_eltype(format, op, ::Nothing, kwargs) = format, kwargs
_with_amplitude_eltype(format, op, ::Type{S}, kwargs) where {S} = _with_eltype(format, _promote_amplitude_eltype(mat_eltype(op), S), kwargs)
_promote_amplitude_eltype(::Type{T}, ::Nothing) where {T} = T
_promote_amplitude_eltype(::Type{T}, ::Type{S}) where {T, S} = promote_type(T, _with_precision(S, _precision(T)))
_with_eltype(format::EagerSparseRepr{Missing}, ::Type{T}, kwargs) where {T} = EagerSparseRepr{T}(), kwargs
_with_eltype(format::EagerDenseRepr{Missing}, ::Type{T}, kwargs) where {T} = EagerDenseRepr{T}(), kwargs
_with_eltype(format::LazyRepr, ::Type{T}, kwargs) where {T} = format, (; T, kwargs...)
_with_eltype(format, _, kwargs) = format, kwargs
function _checked_group_ids(op, space)
    op_groups = symbolic_groups(op)
    space_groups = group_ids(space)
    all(in(space_groups), op_groups) || throw(ArgumentError("The symbolic groups of the operator must match the groups of the provided space, got operator groups $op_groups and space groups $space_groups."))
    return space_groups
end

"""
    fragment(op, H, seeds; projection = false, depth = typemax(Int), cutoff = 0)

Return the smallest subspace of `H` spanned by basis states that contains `seeds` and is closed under `op`, e.g.
`FermionicHilbertSpaces.fragment(pxp, H, ["↓↓↓↓"])`. With a finite `depth`, only states within `depth` steps of the
seeds are included, and amplitudes with `abs(amp) <= cutoff` count as zero. Unless `projection=true`, `op` mapping a
state out of `H` throws an error.
"""
function fragment(op, H::AbstractHilbertSpace, seeds; projection = false, depth = typemax(Int), cutoff = 0)
    states = unique!(collect(_states_of(H, seeds)))
    all(s -> isbasisstate(s, H), states) || throw(ArgumentError("The seeds must be basis states of the space."))
    col = _matrix_column(op, H)
    found = Set(states)
    frontier = 1:length(states)
    for _ in 1:depth
        isempty(frontier) && break
        n = length(states)
        for k in frontier, (newstate, amp) in last(col(states[k]))
            (abs(amp) <= cutoff || newstate in found) && continue
            _skip_outside(isbasisstate(newstate, H), projection) && continue
            push!(found, newstate)
            push!(states, newstate)
        end
        frontier = (n + 1):length(states)
    end
    return constrain_space(H, states[sortperm([state_key(s, H) for s in states])])
end

"""
    matrix_column(op, H; projection = false)

Return a function `col` where `col(state)` gives the nonzero elements `newstate => ⟨newstate|op|state⟩` in the column
of the basis state `state` of `H`, without building the matrix, with the diagonal element first if it is nonzero.
Elements to states outside `H` throw an error, or are dropped with `projection = true`.

    @fermions f; H = hilbert_space(f, 1:2); matrix_column(f[1]' * f[2], H)(FockNumber(2))  # [FockNumber(1) => 1]
"""
function matrix_column(op, H::AbstractHilbertSpace; projection = false)
    col = _matrix_column(op, H)
    return function (state)
        diagonal, elements = col(state)
        filter!(((s, _),) -> !_skip_outside(isbasisstate(s, H), projection, s, state, H), elements)
        return iszero(diagonal) ? elements : pushfirst!(elements, state => diagonal)
    end
end

# Returns a function of a basis state giving the diagonal element and the other nonzero elements of its column,
# including those to states outside `H`.
function _matrix_column(op, H)
    terms, coeff = trivial_operator(op) ? ((), get_trivial_op_coeff(op)) : _operator_terms(op)
    prodops = isempty(terms) ? terms : _partitioned_terms(terms, _checked_group_ids(op, H), groups(H))
    T = _promote_amplitude_eltype(promote_type(typeof(coeff), mapreduce(mat_eltype, promote_type, prodops; init = Bool)), _amplitude_eltype(H))
    termgroups = _grouped_by_type(_precomputed_terms(map(t -> __concretize(t, TupleConcretizer()), prodops), H))
    diagonal = convert(T, coeff)
    return function (state)
        isbasisstate(state, H) || throw(ArgumentError("`$state` is not a basis state of the space."))
        elements = Pair{statetype(H), T}[]
        d = _apply_term_groups!(elements, diagonal, termgroups, state, H)
        return d, _sum_duplicates!(elements, H)
    end
end

# One concretely typed vector per type of the elements, so that a loop over each vector is type stable
_grouped_by_type(xs) = Tuple(T[x for x in xs if x isa T] for T in unique!(map(typeof, xs)))

_apply_term_groups!(elements, diagonal, ::Tuple{}, state, H) = diagonal
function _apply_term_groups!(elements, diagonal, termgroups::Tuple, state, H)
    for (term, precomp) in first(termgroups)
        newstate, amp = _apply_local_operators(term, state, H, precomp)
        iszero(amp) && continue
        newstate == state ? (diagonal += convert(typeof(diagonal), amp)) : push!(elements, newstate => amp)
    end
    return _apply_term_groups!(elements, diagonal, Base.tail(termgroups), state, H)
end

# Distinct states outside `H` can have equal keys, so duplicates of them need not be adjacent
function _sum_duplicates!(elements, H)
    sort!(elements; by = p -> state_key(first(p), H))
    n = 0
    for (s, a) in elements
        j = n
        while j > 0 && first(elements[j]) != s && state_key(first(elements[j]), H) == state_key(s, H)
            j -= 1
        end
        if j > 0 && first(elements[j]) == s
            elements[j] = s => last(elements[j]) + a
        else
            n += 1
            elements[n] = s => a
        end
    end
    return filter!(!iszero ∘ last, resize!(elements, n))
end

@testitem "matrix_column" begin
    using LinearAlgebra
    using FermionicHilbertSpaces: matrix_column
    function matches_matrix(op, H)
        col = matrix_column(op, H)
        M = representation(op, H, Matrix)
        return all(basisstates(H)) do x
            v = zeros(eltype(M), dim(H))
            elements = col(x)
            foreach(((s, a),) -> v[state_index(s, H)] += a, elements)
            j = state_index(x, H)
            length(elements) == count(!iszero, M[:, j]) && v ≈ M[:, j] && (iszero(M[j, j]) || first(first(elements)) == x)
        end
    end
    @fermions f
    @bosons b
    @spins S 1 // 2
    Hn = constrain_space(hilbert_space(f, 1:4), NumberConservation(2))
    @test matches_matrix(sum(f[k]' * f[k + 1] + hc for k in 1:3) + f[1]' * f[4] - 2f[1]' * f[1] * f[3]' * f[3] + 3, Hn)
    Hp = tensor_product(hilbert_space(f, 1:2), hilbert_space(S, 1:2))
    @test matches_matrix(f[1]' * f[2] * S[1][:+] + hc + f[2]' * S[2][:x] + S[1][:z] * S[2][:z] + 1, Hp)
    @test matches_matrix(sum(b[k]' * b[k + 1] + hc for k in 1:2) + b[1]' * b[1]' * b[1] * b[1] + b[2]' * b[2], hilbert_space(b, 1:3, 3))

    x = first(basisstates(Hn))
    @test matrix_column(2I, Hn)(x) == [x => 2]
    @test_throws ArgumentError matrix_column(f[1]' + f[4]', Hn)(x)
    @test isempty(matrix_column(f[1]' + f[4]', Hn; projection = true)(x))

    Hc = hilbert_space(f, 1:3, FermionicHilbertSpaces.Relabel(j -> mod1(j + 1, 3)) => cispi(2 / 3))
    @test matches_matrix(sum(f[j]' * f[mod1(j + 1, 3)] + hc for j in 1:3), Hc)
end

@testitem "fragment" begin
    using LinearAlgebra
    using FermionicHilbertSpaces: fragment, FilterConstraint
    @spins S 1 // 2
    N = 6
    H = hilbert_space(S, 1:N)
    P(k) = 1 // 2 - S[k][:z]
    X(k) = 2S[k][:x]
    pxp = X(1) * P(2) + sum(P(k - 1) * X(k) * P(k + 1) for k in 2:(N - 1)) + P(N - 1) * X(N)
    no_neighbours(m) = !any(k -> m[k] > 0 && m[k + 1] > 0, 1:(N - 1))
    blockade = constrain_space(H, FilterConstraint(m -> no_neighbours(collect(m)); maps = s -> s.m, spaces = factors(H)))
    F = fragment(pxp, H, ["↓"^N])
    @test basisstates(F) == basisstates(blockade)
    @test collect(basisstates(fragment(pxp, H, ["↓"^N]; depth = 2))) == filter(s -> count(t -> t.m > 0, s.states) <= 2, collect(basisstates(blockade)))
    @test basisstates(fragment(1, H, ["↓"^N, "↓"^N])) == basisstates(constrain_space(H, ["↓"^N]))
    @test_throws ArgumentError fragment(pxp, blockade, ["↑"^N])
    flips = sum(X(k) for k in 1:N)
    @test_throws ArgumentError fragment(flips, blockade, ["↓"^N])
    @test basisstates(fragment(flips, blockade, ["↓"^N]; projection = true)) == basisstates(blockade)

    # The terms cancel on |↓↓⟩, though each flips spin 1.
    H2 = hilbert_space(S, 1:2)
    @test basisstates(fragment(S[1][:x] * (1 // 2 + S[2][:z]), H2, ["↓↓"])) == basisstates(constrain_space(H2, ["↓↓"]))

    H1 = hilbert_space(S, 1:1)
    rounding = (0.1 + 0.2) * S[1][:x] - 0.3 * S[1][:x]
    @test basisstates(fragment(rounding, H1, ["↓"])) == basisstates(H1)
    @test basisstates(fragment(rounding, H1, ["↓"]; cutoff = 1.0e-12)) == basisstates(constrain_space(H1, ["↓"]))

    # A product of more than `typemax(Int)` states
    N = 64
    spins = [hilbert_space(S[k]) for k in 1:N]
    hop = sum(S[k][:+] * S[k + 1][:-] + hc for k in 1:(N - 1))
    F = fragment(hop, tensor_product(spins), ["↑" * "↓"^(N - 1)])
    @test dim(F) == N && all(s -> count(t -> t.m > 0, s.states) == 1, basisstates(F))
    @test ishermitian(representation(hop, F))
    # Elements to states outside the space that cancel are not an error
    @test dim(fragment(sum(S[k][:x] * (1 // 2 + S[mod1(k + 1, 3)][:z]) for k in 1:3), constrain_space(hilbert_space(S, 1:3), ["↓↓↓"]), ["↓↓↓"])) == 1
end

"""
    expectation(op, state, H)

Return the expectation value of `op` in the normalized state vector `ψ` (`ψ' * M * ψ`) or density matrix `ρ`
(`tr(ρ * M)`) on `H`, where `M = representation(op, H)`.

On the single-particle, BdG and Majorana spaces of `FreeFermions`, `state` is a correlation matrix as returned by
`FreeFermions.correlation_matrix`, and `op` of any degree is evaluated with Wick's theorem in that Gaussian state. Terms
that break the particle number (single-particle space) or the parity (BdG and Majorana spaces) throw unless
`projection=true` drops them. A vector on the single-particle space is the one-particle state `Σᵢ ψ[i] f_i'|0⟩`.

# Examples
```julia
@fermions f
H = hilbert_space(f, 1:2)
ψ = representation("10", H)
expectation(f[1]' * f[1] + 2, ψ, H) == 3
```
"""
expectation(op, ψ::AbstractVector, H::AbstractHilbertSpace) = dot(ψ, representation(op, H, :lazy), ψ)
expectation(op, ρ::AbstractMatrix, H::AbstractHilbertSpace) = dot(ρ', representation(op, H))

@testitem "Expectation values" begin
    using LinearAlgebra, SparseArrays
    @fermions f
    H = hilbert_space(f, 1:4, NumberConservation(2))
    op = f[1]' * f[2] * f[3]' * f[4] + 1im * f[2]' * f[3] + hc + 2
    M = representation(op, H, Matrix)
    ψ = normalize(rand(ComplexF64, dim(H)))
    @test expectation(op, ψ, H) ≈ ψ' * M * ψ
    ρ = rand(ComplexF64, dim(H), dim(H))
    @test expectation(op, ρ, H) ≈ tr(ρ * M)
    ρs = sprand(ComplexF64, dim(H), dim(H), 0.3)
    @test expectation(op, ρs, H) ≈ tr(ρs * M)

    N = 30
    Hlarge = hilbert_space(f, 1:N)
    occupied = [1, 5, 7]
    ψs = representation(join(i in occupied ? "1" : "0" for i in 1:N), Hlarge, SparseVector)
    @test expectation(sum(i * f[i]' * f[i] for i in 1:N), ψs, Hlarge) ≈ sum(occupied)
    Hsp = hilbert_space(f, 1:4, FermionicHilbertSpaces.FreeFermions.SingleParticle())
    @test expectation(f[1]' * f[2] + hc, [1, 1, 0, 0] / sqrt(2), Hsp) ≈ 1
end

@testitem "Expectation values with symbolic coefficients" begin
    using Symbolics
    @variables t
    @fermions f
    H = hilbert_space(f, 1:2)
    ψ = representation("10", H)
    @test isequal(Symbolics.simplify(expectation(t * f[1]' * f[1] + f[1]' * f[2] + 2, ψ, H)), t + 2)
end
_canonicalize_repr(repr::Union{EagerSparseRepr, EagerDenseRepr, LazyRepr, PartitionedSparseRepr}) = repr
_canonicalize_repr(::Union{Type{Array}, Type{Matrix}, Type{Vector}}) = EagerDenseRepr()
_canonicalize_repr(::Union{Type{Array{T}}, Type{Matrix{T}}, Type{Vector{T}}}) where {T} = EagerDenseRepr{T}()
_canonicalize_repr(::Union{Type{SparseArrays.SparseMatrixCSC}, Type{SparseArrays.SparseVector}}) = EagerSparseRepr()
_canonicalize_repr(::Union{Type{SparseArrays.SparseMatrixCSC{T}}, Type{SparseArrays.SparseMatrixCSC{T, Int}}, Type{SparseArrays.SparseVector{T}}, Type{SparseArrays.SparseVector{T, Int}}}) where {T} = EagerSparseRepr{T}()
_canonicalize_repr(::Type{T}) where T<:Number = EagerSparseRepr{T}()
_canonicalize_repr(repr) = throw(ArgumentError("Unknown representation format `$(repr)`. Use `:sparse`, `:lazy`, a number type, or `Array`, `Matrix`, `Vector`, `SparseMatrixCSC` or `SparseVector`, optionally with an element type."))
_matrix_format(repr) = _canonicalize_repr(repr)
_matrix_format(repr::Type{<:AbstractVector}) = throw(ArgumentError("`$(repr)` is a vector format, but this representation is a matrix. Use a matrix type or `Array`."))
function _vector_format(repr)
    r = _canonicalize_repr(repr)
    r isa Union{EagerSparseRepr, EagerDenseRepr, LazyRepr} || throw(ArgumentError("Kets and bras have no `$repr` format. Use `Vector` or `SparseVector`."))
    return r
end
_vector_format(repr::Type{<:AbstractMatrix}) = throw(ArgumentError("`$(repr)` is a matrix format, but kets and bras give vectors. Use a vector type or `Array`."))
function _canonicalize_repr(s::Symbol)
    s == :sparse && return EagerSparseRepr()
    s == :dense && return EagerDenseRepr()
    s == :lazy && return LazyRepr()
    throw(ArgumentError("The representation type must be `:sparse`, `:dense` or `:lazy`, got `:$s`."))
end


group_ids(space::AbstractHilbertSpace) = map(group_id, groups(space))

# The default sparse format keeps the structured identity; the other formats give the matrix type they name
_convert_repr_eltype(M, ::EagerSparseRepr{Missing}) = M
_convert_repr_eltype(M, ::EagerDenseRepr{Missing}) = Matrix(M)
_convert_repr_eltype(M, ::EagerSparseRepr{T}) where T = SparseArrays.sparse(T.(M))
_convert_repr_eltype(M, ::EagerDenseRepr{T}) where T = Matrix{T}(M)
_convert_repr_eltype(M, ::Union{LazyRepr, PartitionedSparseRepr}) = M
_convert_repr_eltype(M, repr::Type) = _convert_repr_eltype(M, _canonicalize_repr(repr))
_convert_repr_eltype(M, ::Type{A}) where {A <: SparseArrays.AbstractSparseArray} = SparseArrays.sparse(_convert_repr_eltype(M, _canonicalize_repr(A)))

# A concrete element type fixes the matrix type, also where inference cannot follow the assembly
_with_format_eltype(M, ::Any) = M
_with_format_eltype(M, ::EagerDenseRepr{T}) where {T <: Number} = isconcretetype(T) ? convert(Matrix{T}, M)::Matrix{T} : M
_with_format_eltype(M, ::EagerSparseRepr{T}) where {T <: Number} = isconcretetype(T) ? convert(SparseArrays.SparseMatrixCSC{T, Int}, M)::SparseArrays.SparseMatrixCSC{T, Int} : M

trivial_operator(op::Union{UniformScaling,Number}) = true
trivial_operator(op::NCMul) = length(op.factors) == 0
trivial_operator(op::NCAdd) = length(op.dict) == 0
trivial_operator(op) = false
get_trivial_op_coeff(op::NCMul) = op.coeff
get_trivial_op_coeff(op::NCAdd) = op.coeff
get_trivial_op_coeff(op::UniformScaling) = op.λ
get_trivial_op_coeff(op) = op

@testitem "Multi-space matrix representation" begin
    using SparseArrays, LinearAlgebra
    using FermionicHilbertSpaces: SpinSpace, SpinState

    # Test 1: Fermion ⊗ Spin system
    @fermions f
    @spin s

    Nf = 2
    Hf = hilbert_space(f, 1:Nf)
    Hs = SpinSpace(s, 1 // 2)
    H = tensor_product(Hf, Hs)

    # Test simple product operator: f[1]' * f[1] ⊗ S_z
    op = f[1]' * f[1] * s[:z]
    M = representation(op, H)
    @test M == kron(representation(s[:z], Hs), representation(f[1]' * f[1], Hf))

    # Verify dimensions: (2^2) × 2 = 8×8
    @test size(M) == (8, 8)

    # Check that the matrix is sparse
    @test M isa SparseMatrixCSC

    # Test 2: Sum of mixed operators
    ops = [f[1]' * f[1] * s[:z], f[2]' * f[2] * s[:+], 2im]
    op_mixed = sum(ops)
    M_mixed = representation(op_mixed, H)
    @test size(M_mixed) == (8, 8)
    @test M_mixed == sum(representation(op, H) for op in ops)


    # Test 3: Verify the result is hermitian for hermitian operators
    op_herm = f[1]' * f[2] * s[:z] + hc
    M_herm = representation(op_herm, H)
    @test M_herm ≈ M_herm'  # Should be hermitian
    @test M_herm == representation(op_herm', H)
end

@testitem "Three-space product" begin
    using SparseArrays, LinearAlgebra

    @fermions f
    @fermions g  # Different fermion species, commuting with f
    @spin s

    Hf = hilbert_space(f[1])
    Hg = hilbert_space(g[1])
    Hs = hilbert_space(s, 1 // 2)
    H = tensor_product(Hf, Hg, Hs)
    # Operator acting on all three spaces
    op = f[1]' * f[1] * g[1]' * g[1] * s[:z]
    M = representation(op, H)
    @test M == kron(reverse([representation(f[1]' * f[1], Hf), representation(g[1]' * g[1], Hg), representation(s[:z], Hs)])...)

    # Should have dimension 2 × 2 × 2 = 8
    @test size(M) == (8, 8)
    @test M isa SparseMatrixCSC

    @test_throws ArgumentError representation(op, Hs)
    @test_throws ArgumentError representation(op, Hf)
    @test_throws ArgumentError representation(op, Hg)
end


@testitem "Constrained product space agrees with the unconstrained one" begin
    using SparseArrays, LinearAlgebra
    using FermionicHilbertSpaces: EagerDenseRepr
    @fermions f
    @spin s 1 // 2
    @bosons b
    H = tensor_product(hilbert_space(f, 1:2), hilbert_space(s), hilbert_space(b, 1:2, 3))
    states = collect(basisstates(H))[1:2:end]
    inds = [state_index(state, H) for state in states]
    Hc = constrain_space(H, states)
    ops = [f[1]' * f[2] * s[:+] + hc + 2 * b[1]' * b[2] + hc + 1,
        0.5 * f[1]' * f[1] * b[1]' * b[1] + s[:z] * b[2]' * b[2],
        1im * f[1]' * s[:-] * b[2] + hc + 2.5,
        f[1]' * f[2] + f[2]' * f[1],
        sum(0.3n * (b[1]' + b[1]) * f[n]' * f[n] for n in 1:2) + 1im * s[:x] * f[1]' * f[2] * b[2],
    ]
    for op in ops, repr in (:sparse, :dense, EagerDenseRepr())
        M = representation(op, H, repr)
        Mc = representation(op, Hc, repr; projection=true)
        @test typeof(Mc) == typeof(M)
        @test Mc ≈ M[inds, inds]
    end
    # Integer terms and an integer identity term keep their element type.
    op_int = 2 * f[1]' * f[2] * b[1]' + hc
    @test typeof(representation(op_int, Hc; projection=true)) == typeof(representation(op_int, H))
    @test typeof(representation(op_int + 1, Hc; projection=true)) == typeof(representation(op_int + 1, H))
    @test representation(op_int + 1, Hc; projection=true) ≈ representation(op_int + 1, H)[inds, inds]
end

@testitem "Requested element type on a constrained product space" begin
    using SparseArrays
    using FermionicHilbertSpaces: EagerSparseRepr, EagerDenseRepr
    @fermions f
    @boson b
    H = tensor_product(hilbert_space(f, 1:3), hilbert_space(b, 3); constraint=NumberConservation(1:2))
    op = f[1]' * f[2] + b' * f[1] + 1
    for (Repr, T) in ((EagerSparseRepr, ComplexF32), (EagerDenseRepr, Float32))
        M = representation(op, H, Repr{T}())
        @test eltype(M) == T
        @test M ≈ representation(op, H)
    end
end

@testitem "Requested element type on a product space" begin
    using FermionicHilbertSpaces: EagerSparseRepr, EagerDenseRepr
    @fermions f
    @spin s 1 // 2
    H = tensor_product(hilbert_space(f, 1:2), hilbert_space(s))
    reprs = ((Float32, Float32), (Matrix{ComplexF32}, ComplexF32), (EagerSparseRepr{Float32}(), Float32), (EagerDenseRepr{ComplexF32}(), ComplexF32))
    for op in (f[1]' * f[2], s[:z] + 1.0, 2.0 * f[1]' * f[2] * s[:z]), (repr, T) in reprs
        M = representation(op, H, repr)
        @test eltype(M) == T
        @test M == representation(op, H, Matrix)
    end
    @test eltype(representation(f[1]' * f[2] + 1, H)) == Int
end

@testitem "Matrix elements are computed in the requested precision" begin
    @fermions f
    @boson b
    @spin s 1 // 2
    @spin t
    Hb = hilbert_space(b, 3)
    Hs = hilbert_space(s)
    Hmixed = tensor_product(hilbert_space(f, 1:1), Hb)

    @test representation(b', Hb, Matrix{BigFloat})[3, 2] == sqrt(big(2))
    @test representation(0.5 * b', Hb, Matrix{BigFloat})[3, 2] == sqrt(big(2)) / 2
    @test representation(b' + 1, Hb, Matrix{BigFloat})[3, 2] == sqrt(big(2))
    @test representation(f[1]' * b', Hmixed, Matrix{BigFloat})[6, 3] == sqrt(big(2))
    @test representation(t[:+], hilbert_space(t, 3 // 2), Matrix{BigFloat})[2, 1] == sqrt(big(3))

    for op in (b' * b + b, 0.5 * b' + 1), T in (Float32, ComplexF32)
        M = @inferred representation(op, Hb, Matrix{T})
        @test M isa Matrix{T}
        @test M ≈ representation(op, Hb, Matrix)
    end
    @test representation(1 // 3 * s[:z], Hs, Matrix{Float32}) ≈ representation(1 // 3 * s[:z], Hs, Matrix)
    @test eltype(representation(0.5f0 * b', Hb)) == Float32
    @test eltype(representation(0.5f0 * s[:z] + 1.0f0im * s[:+], Hs)) == ComplexF32
    @test eltype(representation(0.5 * b', Hb)) == Float64
    @test eltype(representation(b', Hb)) == Float64
end

@testitem "Amplitudes of custom operators in the requested precision" begin
    import FermionicHilbertSpaces as FHS
    struct Root end
    struct PreciseRoot end
    Base.adjoint(k::Union{Root, PreciseRoot}) = k
    FHS.apply_local_operator(::Root, state, space, precomp) = (state, sqrt(2.0))
    FHS.apply_local_operator(::PreciseRoot, state, space, precomp, ::Type{T}) where {T} = (state, sqrt(T(2)))

    @boson b
    H = hilbert_space(b, 3)
    amplitude(kind, ::Type{T}, H, transpose) where {T} =
        last(FHS.apply_local_operators(FHS.NCMul(one(T), [FHS.Op(kind, b.mode)]), FHS.basisstate(1, H), H, (nothing,); transpose))

    @test (@inferred amplitude(Root(), Float32, H, false)) === Float32(sqrt(2.0))
    @test (@inferred amplitude(Root(), Float32, H, true)) === Float32(sqrt(2.0))
    @test amplitude(PreciseRoot(), BigFloat, H, false) == sqrt(big(2))

    struct BigRoot end
    Base.adjoint(k::BigRoot) = k
    FHS.mat_eltype(::Type{BigRoot}) = BigFloat
    FHS.apply_local_operator(::BigRoot, state, space, precomp) = (state, sqrt(big(2)))
    @test representation(FHS.Op(BigRoot(), b.mode), H)[1, 1] == sqrt(big(2))
end

@testitem "Products of operator types with different matrix element types" begin
    using LinearAlgebra
    import FermionicHilbertSpaces: @field, Op, AbstractBasisState, apply_local_operator, mat_eltype
    struct Shift
        k::Int
    end
    struct Phase end
    Base.adjoint(s::Shift) = Shift(-s.k)
    Base.adjoint(p::Phase) = p
    struct Site <: AbstractBasisState
        n::Int
    end
    apply_local_operator(s::Shift, state::Site, space, precomp) = (Site(mod(state.n + s.k, 3)), 1)
    apply_local_operator(::Phase, state::Site, space, precomp) = (state, im^state.n)
    mat_eltype(::Type{Shift}) = Int
    mat_eltype(::Type{Phase}) = ComplexF64

    @field c::Shift
    H = hilbert_space(c[1], Site.(0:2))
    shift, phase = c[1][1], Op(Phase(), c[1])
    S = representation(shift, H, Matrix)
    @test representation(phase * shift, H, Matrix) ≈ Diagonal(im .^ (0:2)) * S
    @test representation(phase * shift + shift, H) ≈ (Diagonal(im .^ (0:2)) + I) * S
end

@testitem "Operators between two spaces with Axes" begin
    using LinearAlgebra
    using FermionicHilbertSpaces: Axes
    @fermions f
    H = hilbert_space(f, 1:3)
    Hin = hilbert_space(f, 1:3, NumberConservation([1, 2]))
    Hout = hilbert_space(f, 1:3, NumberConservation([0, 1]))
    sliced(op) = representation(op, H)[indices(Hout, H), indices(Hin, H)]

    op = f[1]' * f[2] + hc + 2
    @test representation(op, Axes(H, H)) == representation(op, H)

    @test_throws ArgumentError representation(f[2] + 3, Axes(Hout, Hin))
    @test representation(f[2] + 3, Axes(Hout, Hin); projection=true) == sliced(f[2] + 3)
    @test representation(2I, Axes(Hout, Hin); projection=true) == sliced(2)

    @test_throws ArgumentError representation(f[1], Axes(hilbert_space(f, 1:2), Hin))
    @boson b
    @test_throws ArgumentError representation(b', Axes(hilbert_space(b, 5), hilbert_space(b, 3)))

    @majoranas γ
    Hγb = tensor_product(hilbert_space(γ, 1:2), hilbert_space(b, 3))
    states = collect(basisstates(Hγb))
    Kout, Kin = constrain_space(Hγb, states[1:4]), constrain_space(Hγb, states[3:6])
    op = γ[1] * γ[2] + b' * b
    @test representation(op, Axes(Kout, Kin); projection=true) == representation(op, Hγb)[indices(Kout, Hγb), indices(Kin, Hγb)]

    ket = Ket(basisstate(1, Hout), Hout)
    bra = Ket(basisstate(2, Hin), Hin)'
    @test representation(ket * bra, Axes(Hout, Hin)) == representation(ket, Hout) * representation(bra, Hin)

    @test representation(ket, Axes(Hout)) == representation(ket, Hout)
    @test representation("010", Axes(H)) == representation("010", H)
    @test_throws ArgumentError representation(f[1], Axes(H))
    @test_throws ArgumentError representation(ket, Axes(Hout, Hout))
end

@testitem "Operators between sectors of one parent" begin
    using LinearAlgebra, SparseArrays, OhMyThreads
    using FermionicHilbertSpaces: Axes, StateChunking, LazyRepr, change_basis
    @spins S 1 // 2
    @bosons b
    Sz = sum(S[k][:z] for k in 1:6)
    Hspin = hilbert_space(S, 1:6)
    Hb = hilbert_space(b, 1:3, 4)
    cases = [
        (sum(S[k][:+] for k in 1:6), Hspin, hilbert_space(S, 1:6, Sz => 1), hilbert_space(S, 1:6, Sz => 0), false),
        (sum(S[k][:+] for k in 1:6), Hspin, hilbert_space(S, 1:6, Sz => 1:2), hilbert_space(S, 1:6, Sz => 0), false),
        (S[1][:+] * S[2][:+] + S[1][:-] * S[2][:-], Hspin, hilbert_space(S, 1:6, Sz => 1), hilbert_space(S, 1:6, Sz => -1), true),
        (b[1]' + 0.5 * b[2]' * b[3]' * b[3] + 0.1, Hb, hilbert_space(b, 1:3, 4, NumberConservation(3)), hilbert_space(b, 1:3, 4, NumberConservation(2)), true),
        (1im * S[1][:+] * S[2][:z] + 0.3, Hspin, hilbert_space(S, 1:6, Sz => -1:1), Hspin, true),
    ]
    for (op, H, Hout, Hin, projection) in cases
        blk = change_basis(representation(op, H), H => Axes(Hout, Hin); projection = true)
        L = representation(op, Axes(Hout, Hin), :lazy; projection)
        v, w = randn(ComplexF64, dim(Hin)), randn(ComplexF64, dim(Hout))
        @test representation(op, Axes(Hout, Hin); projection) == blk
        @test representation(op, Axes(Hout, Hin), Matrix; projection) == blk
        @test representation(op, Axes(Hout, Hin); projection, chunking = StateChunking(DynamicScheduler())) == blk
        @test L * v ≈ blk * v && L' * w ≈ blk' * w && transpose(L) * w ≈ transpose(blk) * w
        @test representation(op, Axes(Hout, Hin), :lazy; projection, chunking = StateChunking(DynamicScheduler())) * v ≈ blk * v
        X = randn(dim(Hin), 2)
        @test representation(op, Axes(Hout, Hin), LazyRepr(X); projection) * X ≈ blk * X
    end
    @test size(representation(Sz, Axes(hilbert_space(S, 1:6, Sz => 10), Hspin); projection = true)) == (0, 64)
    @test_throws ArgumentError representation(Sz, Axes(hilbert_space(S, 1:6, Sz => 0), Hspin), FermionicHilbertSpaces.PartitionedSparseRepr())
end

@testitem "Product-space term matrices padded by identities" begin
    using SparseArrays, LinearAlgebra
    @fermions f
    @spin s 1 // 2
    @bosons b
    Hf = hilbert_space(f, 1:2)
    Hs = hilbert_space(s)
    Hb = hilbert_space(b, 1:2, 3)
    H = tensor_product(Hf, Hs, Hb)
    Mf = representation(f[1]' * f[2], Hf)
    Mb = representation(2 * b[1]' * b[2], Hb)
    Ms = representation(s[:z], Hs)
    @test representation(2 * f[1]' * f[2] * b[1]' * b[2], H) == kron(Mb, I(dim(Hs)), Mf)
    @test representation(f[1]' * f[2], H) == kron(I(dim(Hb) * dim(Hs)), Mf)
    @test representation(2 * b[1]' * b[2], H) == kron(Mb, I(dim(Hs) * dim(Hf)))
    @test representation(s[:z], H) == kron(I(dim(Hb)), Ms, I(dim(Hf)))
    op = f[1]' * f[2] * s[:z] + 2 * b[1]' * b[2] + hc
    M = representation(op, H)
    @test M isa SparseMatrixCSC{Float64}
    @test M ≈ kron(I(dim(Hb)), Ms, Mf) + kron(Mb, I(dim(Hs) * dim(Hf))) + adjoint(kron(I(dim(Hb)), Ms, Mf) + kron(Mb, I(dim(Hs) * dim(Hf))))
    @test representation(2 * f[1]' * f[2] * b[1]' + hc, H) isa SparseMatrixCSC{Float64}
end

@testitem "Products on a group whose matrix is not built" begin
    @fermions f
    @boson b
    # The fermion group has more states than `H`, so its matrix is not built
    H = tensor_product(hilbert_space(f, 1:13, NumberConservation(2)), hilbert_space(b, 2))
    Hfull = tensor_product(hilbert_space(f, 1:13), hilbert_space(b, 2))
    op = (1 + 2im) * f[1]' * f[13] * b' + f[2]' * f[5]' * f[3] * f[4] + hc
    inds = [state_index(s, Hfull) for s in basisstates(H)]
    ref = representation(op, Hfull)[inds, inds]
    L = representation(op, H, :lazy)
    x = rand(ComplexF64, dim(H))
    @test representation(op, H) ≈ ref
    @test L * x ≈ ref * x
    @test transpose(L) * x ≈ transpose(ref) * x
end

@testitem "Dense/sparse/lazy matrix representation agree" begin
    using SparseArrays, LinearAlgebra
    import FermionicHilbertSpaces.SciMLOperators: concretize
    @fermions f
    @spin s 1 // 2

    Hf = hilbert_space(f, 1:2)
    op = f[1]' * f[2] + 1im * f[2]' * f[1] + 2
    Md = representation(op, Hf, Matrix)
    Ms = representation(op, Hf)
    Ml = concretize(representation(op, Hf, :lazy))
    @test Md isa Matrix
    @test Md == Matrix(Ms)
    @test Md == Ms
    @test Md == Ml
    Md_single = Md

    Hs = hilbert_space(s)
    Hprod = tensor_product(Hf, Hs)
    op_prod = f[1]' * f[2] * s[:z] + 2 * f[2]' * f[1] * s[:x] + 1im
    Md = representation(op_prod, Hprod, Matrix)
    Ms = representation(op_prod, Hprod)
    Ml = concretize(representation(op_prod, Hprod, :lazy))
    @test Md isa Matrix
    @test Md == Matrix(Ms)
    @test Md == Ms
    @test Md == Ml

    trivial = representation(2, Hf, Matrix)
    @test trivial isa Matrix
    @test trivial == Matrix(2I, dim(Hf), dim(Hf))

    direct_dense = representation(op, Hf, FermionicHilbertSpaces.EagerDenseRepr())
    @test direct_dense isa Matrix
    @test direct_dense == Md_single
end

@testitem "Array types as representation formats" begin
    using SparseArrays, LinearAlgebra
    @fermions f
    H = hilbert_space(f, 1:2)
    op = f[1]' * f[2] + hc
    k = Ket(basisstate(2, H), H)
    ket = representation("10", H, Vector)
    formats = (
        (Matrix, Vector, Matrix{Int}, Vector{Int}), (Array, Array, Matrix{Int}, Vector{Int}),
        (Matrix{ComplexF64}, Vector{ComplexF64}, Matrix{ComplexF64}, Vector{ComplexF64}),
        (SparseMatrixCSC, SparseVector, SparseMatrixCSC{Int, Int}, SparseVector{Int, Int}),
        (SparseMatrixCSC{Float64}, SparseVector{Float64}, SparseMatrixCSC{Float64, Int}, SparseVector{Float64, Int}),
        (Float32, Float32, SparseMatrixCSC{Float32, Int}, SparseVector{Float32, Int}),
    )
    for (mformat, vformat, MT, VT) in formats
        @test (@inferred representation(op, H, mformat)) isa MT
        @test representation(op, H, mformat) == representation(op, H, Matrix)
        @test representation(2, H, mformat) isa MT
        @test representation(2, H, mformat) == 2 * representation(1, H, Matrix)
        @test representation(k * k', H, mformat) == representation(k * k', H, Matrix)
        @test (@inferred representation(k, H, vformat)) isa VT
        @test representation("10", H, vformat) == ket
    end
    for format in ("dense", nothing, Any, Diagonal, Hermitian, Array{Float64, 3}, SparseMatrixCSC{Float64, Int32})
        @test_throws ArgumentError representation(op, H, format)
        @test_throws ArgumentError representation(2, H, format)
        @test_throws ArgumentError representation("10", H, format)
    end
    for format in (Vector, SparseVector{Float64})
        @test_throws ArgumentError representation(op, H, format)
        @test_throws ArgumentError representation(2, H, format)
        @test_throws ArgumentError representation(k * k', H, format)
    end
    for format in (Matrix, SparseMatrixCSC{Float64})
        @test_throws ArgumentError representation(k, H, format)
        @test_throws ArgumentError representation("10", H, format)
    end
    for format in (Vector{Float32}, SparseVector{Float32})
        @test representation(1.5 * k, H, format) isa format
        @test representation(1.5 * (k + Ket(basisstate(1, H), H)), H, format) isa format
        @test representation(1.5 * k - 1.5 * k, H, format) isa format
    end
    @test_throws InexactError representation(1im * k, H, Vector{Float64})
    Hbdg = hilbert_space(f, 1:2, FermionicHilbertSpaces.FreeFermions.BdG())
    @test representation(2, Hbdg, Matrix{ComplexF64}) isa Matrix{ComplexF64}
end

@testitem "Format without a method for the identity" begin
    import FermionicHilbertSpaces: _canonicalize_repr
    struct BareFormat end
    _canonicalize_repr(repr::BareFormat) = repr
    @fermions f
    @test_throws MethodError representation(2, hilbert_space(f, 1:2), BareFormat())
end

@testitem "Format defined by _terms_matrix" begin
    import FermionicHilbertSpaces: _canonicalize_repr, _terms_matrix, EagerSparseRepr
    struct TermsFormat end
    _canonicalize_repr(repr::TermsFormat) = repr
    _terms_matrix(::Type{T}, terms, coeff, space, ::TermsFormat, chunking; kwargs...) where {T} =
        _terms_matrix(T, terms, coeff, space, EagerSparseRepr(), chunking; kwargs...)
    @fermions f
    @boson b
    Hf = hilbert_space(f, 1:2)
    H = tensor_product(Hf, hilbert_space(b, 3))
    op = f[1]' * f[2] + hc + 0.5 * f[1]' * f[1] * (b + b') + 2
    @test representation(op, H, TermsFormat()) == representation(op, H)
    opf = f[1]' * f[2] + hc + 2
    @test representation(opf, Hf, TermsFormat()) == representation(opf, Hf)
    @test representation(f[1], Hf, TermsFormat()) == representation(f[1], Hf)
    @test representation(f[1], H, TermsFormat()) == representation(f[1], H)
end

@testitem "Scheduler extension correctness" begin
    using SparseArrays, LinearAlgebra
    using OhMyThreads
    import FermionicHilbertSpaces: TermChunking, StateChunking, EagerDenseRepr, EagerSparseRepr

    @fermions f
    H = hilbert_space(f, 1:4)
    op = f[1]' * f[2] + 1im * f[2]' * f[1] + f[3]' * f[4] + f[4]' * f[3] + 2

    M_serial = representation(op, H)
    scheduler = StaticScheduler(; nchunks=4)
    M_terms = representation(op, H; chunking=TermChunking(scheduler))
    M_states = representation(op, H; chunking=StateChunking(scheduler))
    @test M_terms == M_serial
    @test M_states == M_serial

    M_terms_dense = representation(op, H, EagerDenseRepr(); chunking=TermChunking(scheduler))
    M_states_dense = representation(op, H, EagerDenseRepr(); chunking=StateChunking(scheduler))
    @test M_terms_dense == M_serial
    @test M_states_dense == M_serial

    # Element type of an abstract representation type
    op_int = f[4]' * f[4] + f[4]' * f[3] * f[3]' * f[4]
    @test typeof(representation(op_int, H, EagerSparseRepr{Number}(); chunking=StateChunking(scheduler))) == typeof(representation(op_int, H, EagerSparseRepr{Number}()))

    # Space of dimension zero
    H0 = constrain_space(hilbert_space(f, 1:2), NumberConservation(5))
    @test representation(f[1]' * f[2] + 1, H0; chunking=StateChunking(scheduler)) == representation(f[1]' * f[2] + 1, H0)

    # Larger space
    Hl = hilbert_space(f, 1:13)
    opl = sum(f[k]' * f[k+1] + hc for k in 1:12) + sum(k * f[k]' * f[k] * f[k+1]' * f[k+1] for k in 1:12) + 1.5
    @test representation(opl, Hl; chunking=StateChunking(StaticScheduler(; nchunks=3))) == representation(opl, Hl)
end

@testitem "Chunking on product and constrained spaces" begin
    using SparseArrays, LinearAlgebra
    using OhMyThreads
    import FermionicHilbertSpaces: TermChunking, StateChunking, EagerDenseRepr

    scheduler = StaticScheduler(; nchunks=4)

    # Product space
    @fermions f
    @spin s 1 // 2
    Hf = hilbert_space(f, 1:3)
    Hs = hilbert_space(s)
    Hprod = tensor_product(Hf, Hs)
    op_prod = f[1]' * f[2] * s[:z] + 2 * f[2]' * f[3] * s[:x] + hc + 1im

    M_serial_prod = representation(op_prod, Hprod)
    M_terms_prod = representation(op_prod, Hprod; chunking=TermChunking(scheduler))
    M_states_prod = representation(op_prod, Hprod; chunking=StateChunking(scheduler))
    @test M_terms_prod == M_serial_prod
    @test M_states_prod == M_serial_prod

    M_terms_prod_dense = representation(op_prod, Hprod, EagerDenseRepr(); chunking=TermChunking(scheduler))
    M_states_prod_dense = representation(op_prod, Hprod, EagerDenseRepr(); chunking=StateChunking(scheduler))
    @test M_terms_prod_dense == M_serial_prod
    @test M_states_prod_dense == M_serial_prod

    # Terms on single groups, the middle one padded by identities on both sides
    @boson b
    H3 = tensor_product(Hf, Hs, hilbert_space(b, 3))
    op3 = f[1]' * f[2] + hc + 2 * s[:z] + b' * b + 1im
    @test representation(op3, H3; chunking = StateChunking(scheduler)) == representation(op3, H3)
    @test representation(op3, H3, EagerDenseRepr(); chunking = TermChunking(scheduler)) == representation(op3, H3)

    # Constrained single space
    Hc = constrain_space(Hf, NumberConservation(1:2))
    op_cons = f[1]' * f[2] + f[2]' * f[3] + hc + 2

    M_serial_cons = representation(op_cons, Hc)
    M_terms_cons = representation(op_cons, Hc; chunking=TermChunking(scheduler))
    M_states_cons = representation(op_cons, Hc; chunking=StateChunking(scheduler))
    @test M_terms_cons == M_serial_cons
    @test M_states_cons == M_serial_cons

    M_terms_cons_dense = representation(op_cons, Hc, EagerDenseRepr(); chunking=TermChunking(scheduler))
    M_states_cons_dense = representation(op_cons, Hc, EagerDenseRepr(); chunking=StateChunking(scheduler))
    @test M_terms_cons_dense == M_serial_cons
    @test M_states_cons_dense == M_serial_cons

    # Constrained product space
    @fermions g
    Hg = hilbert_space(g, 1:2)
    Hf1 = constrain_space(hilbert_space(f, 1:2), NumberConservation(1))
    Hg1 = constrain_space(Hg, NumberConservation(1))
    Hcons_prod = tensor_product(Hf1, Hg1)
    op_cons_prod = f[1]' * f[2] + g[1]' * g[2] + hc + 1

    M_serial_cons_prod = representation(op_cons_prod, Hcons_prod)
    M_terms_cons_prod = representation(op_cons_prod, Hcons_prod; chunking=TermChunking(scheduler))
    M_states_cons_prod = representation(op_cons_prod, Hcons_prod; chunking=StateChunking(scheduler))
    @test M_terms_cons_prod == M_serial_cons_prod
    @test M_states_cons_prod == M_serial_cons_prod

    M_terms_cons_prod_dense = representation(op_cons_prod, Hcons_prod, EagerDenseRepr(); chunking=TermChunking(scheduler))
    M_states_cons_prod_dense = representation(op_cons_prod, Hcons_prod, EagerDenseRepr(); chunking=StateChunking(scheduler))
    @test M_terms_cons_prod_dense == M_serial_cons_prod
    @test M_states_cons_prod_dense == M_serial_cons_prod
end

@testitem "Distributed sparse matrix representation" begin
    import FermionicHilbertSpaces: PartitionedSparseRepr
    using LinearAlgebra
    using PartitionedArrays
    @fermions f
    H = hilbert_space(f, 1:3)
    op = f[1]' * f[2] + (1 + 2im) * f[3]' * f[1] + 2.0

    M_ref = representation(op, H)
    rep = PartitionedSparseRepr(; backend=DebugArray)
    M_dist = representation(op, H, rep)

    v = pvector(M_dist.col_partition) do inds
        rand(length(inds))
    end
    @test collect(M_dist * v) ≈ M_ref * collect(v)
    @test_throws ArgumentError representation(op, H, PartitionedSparseRepr())

    @boson b
    Hp = tensor_product(H, hilbert_space(b, 2))
    for opp in (op * b' + hc + 1, f[1])
        Mp = representation(opp, Hp, rep)
        w = pvector(inds -> rand(ComplexF64, length(inds)), Mp.col_partition)
        @test collect(Mp * w) ≈ representation(opp, Hp) * collect(w)
    end
end

@testitem "Single-particle and BdG operator checks" begin
    using FermionicHilbertSpaces.FreeFermions
    @fermions f
    @majoranas γ
    @spin s 1 // 2
    Hsp = hilbert_space(f, 1:3, SingleParticle())
    Hbdg = hilbert_space(f, 1:3, BdG())
    op = 1.0 * f[1]' * f[2] + hc + f[3]' * f[3] + 2
    @test representation(op, Hsp) == representation(op - 2, Hsp)
    @test representation(op, Hbdg) == representation(op - 2, Hbdg)
    @test representation(f[1]' * f[2]' + hc, Hbdg) isa AbstractMatrix
    for H in (Hsp, Hbdg)
        @test_throws ArgumentError representation(f[1]' * f[2] * f[3]' * f[3], H)
        @test_throws ArgumentError representation(f[1]', H)
        @test_throws ArgumentError representation(f[1]' * f[2] + f[3]', H)
        @test_throws ArgumentError representation(1im * γ[1] * γ[2], H)
        @test_throws ArgumentError representation(f[1]' * s[:z], H)
    end
    @test_throws ArgumentError representation(f[1]' * f[2]' + hc, Hsp)
end

@testitem "Consistency between + and add!!" begin
    import FermionicHilbertSpaces.NonCommutativeProducts.add!!
    @fermions f
    a = 1.0 * f[2] * f[1] + 1 + f[1]
    for b in [1.0, 1, f[1], 1.0 * f[1], f[2] * f[1], a]
        a2 = copy(a)
        a3 = add!!(a2, b) # Should mutate
        @test a + b == a3
        @test a2 == a3
        anew = add!!(a, 1im * b) #Should not mutate
        @test a2 !== anew
    end
    @test a == 1.0 * f[2] * f[1] + 1 + f[1]
end

_sum_matrices(matrices, ::Union{EagerSparseRepr,EagerDenseRepr}; tree_split=10) = _sum_tree(matrices, tree_split)
function _sum_tree(matrices, k)
    n = length(matrices)
    n == 0 && throw(ArgumentError("Cannot sum an empty collection of matrices."))
    n == 1 && return only(matrices)
    n <= k && return map(+, matrices...)

    # Divide into k roughly equal parts
    chunk_size = cld(n, k)
    chunks = Iterators.partition(matrices, chunk_size)

    partials = [_sum_tree(collect(chunk), k) for chunk in chunks]
    return map(+, partials...)
end
