module GPUArraysExt

using Adapt: Adapt, adapt
using GPUArrays: GPUArrays, @allowscalar, AbstractGPUArray, AbstractGPUSparseArray, AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR, AnyGPUArray
using KernelAbstractions: @index, @kernel, allocate, get_backend, synchronize
using NonCommutativeProducts: NCAdd, NCMul, NCterms
using SparseArrays: SparseArrays, SparseMatrixCSC
import FermionicHilbertSpaces: _canonicalize_repr, _convert_repr_eltype, _gather_input, _product_terms, _repr_eltype, _skip_outside, _skip_outside_code, _terms_matrix,
    change_basis, default_indexing_alg, default_partial_trace_alg, embed, partial_trace, partial_trace!, partial_transpose, partial_transpose!,
    _key_position, push_inds_amps!, state_position
using FermionicHilbertSpaces: AbstractHilbertSpace, AbstractSubspace, Axes, CodeCoordinates, ConstrainedSpace, DeviceFermionicSpace,
    DeviceProductSpace, FermionicSpace, KronTerm, LocalOperator, NoScalarIndexingAlg, Op, ProductOperator, ProductSpace,
    RootKeyedIndex, _SpaceMapping,
    SpinSpace, TruncatedBosonicHilbertSpace, TupleConcretizer, __concretize, _computed_term, _input_space, _partitioned_terms,
    _exact_codes, chunked_operator_indices_and_amplitudes_generic!, code_coordinates, dim, groups, _encoded, mat_eltype, nbr_of_modes, precomputation_before_operator_application,
    state_key, subspace_index, subspace_states, tensor_product

const GPUSparseMatrix = Union{AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR}

# The format selected by the GPU array type `F`, with element type `T` (`Missing` to take it from the operator),
# assembled on the KernelAbstractions `backend`.
struct GPURepr{T, F, B}
    backend::B
end
GPURepr{T, F}(backend) where {T, F} = GPURepr{T, F, typeof(backend)}(backend)

_format_eltype(::Type{<:AbstractArray{T}}) where {T} = T
_format_eltype(::Type) = Missing
_index_type(::Type{<:SparseArrays.AbstractSparseArray{<:Any, Ti}}) where {Ti} = Ti
_index_type(::Type) = Int32
# `adapt` to a partially parameterized alias such as `CuMatrix` returns its input unchanged, so this adapts to the bare array type
_backend(A::Type{<:AbstractGPUArray}) = get_backend(adapt(Base.typename(A).wrapper, Matrix{Bool}(undef, 0, 0)))

_canonicalize_repr(F::Type{<:AbstractGPUArray}) = GPURepr{_format_eltype(F), F}(_backend(F))
_canonicalize_repr(F::Type{<:GPUSparseMatrix}) = GPURepr{_format_eltype(F), F}(_backend(GPUArrays.dense_array_type(F)))
_repr_eltype(default, ::GPURepr{T}) where {T} = T === Missing ? default : T

_csc_type(F::Type{<:AbstractGPUSparseMatrixCSC}) = GPUArrays.sparse_array_type(F)
_csc_type(F::Type{<:AbstractGPUSparseMatrixCSR}) = GPUArrays.csc_type(F)
_from_csc(::Type{<:AbstractGPUSparseMatrixCSC}, A) = A
_from_csc(::Type{<:AbstractGPUSparseMatrixCSR}, A) = GPUArrays.csr_type(A)(A)
_sparse_matrix(F, colptr, rowval, nzval, n) = _from_csc(F, _csc_type(F)(colptr, rowval, nzval, (n, n)))

# Multiples of the identity, which FHS builds without `_terms_matrix`
function _convert_repr_eltype(M, r::GPURepr{<:Any, F}) where {F}
    S = SparseMatrixCSC{_repr_eltype(eltype(M), r), _index_type(F)}(M)
    F <: AbstractGPUArray && return adapt(r.backend, Matrix(S))
    return _sparse_matrix(F, adapt(r.backend, S.colptr), adapt(r.backend, S.rowval), adapt(r.backend, S.nzval), size(S, 1))
end
# Takes precedence over the method for `AbstractSparseArray` types, which converts the result with `sparse`
_convert_repr_eltype(M, F::Type{<:GPUSparseMatrix}) = _convert_repr_eltype(M, _canonicalize_repr(F))

## Algorithm selection

default_indexing_alg(::AnyGPUArray) = NoScalarIndexingAlg()
default_partial_trace_alg(::AnyGPUArray, Hsub, H, Hcomp) = NoScalarIndexingAlg()
default_partial_trace_alg(::AnyGPUArray, Hsub, H, ::Nothing) = NoScalarIndexingAlg()

# Neither algorithm can index device sparse storage, so these reject any `alg`.
const GPUSparseInput = Union{AbstractGPUSparseArray, Adapt.WrappedArray{<:Any, <:Any, AbstractGPUSparseArray, AbstractGPUSparseArray}}
_throw_sparse(f) = throw(ArgumentError("`$f` does not support GPU sparse arrays. Convert the input to a dense GPU array."))
partial_trace(::GPUSparseInput, ::AbstractHilbertSpace, ::AbstractHilbertSpace; _...) = _throw_sparse(partial_trace)
partial_trace!(_, ::GPUSparseInput, ::AbstractHilbertSpace, ::AbstractHilbertSpace; _...) = _throw_sparse(partial_trace!)
embed(::GPUSparseInput, ::AbstractHilbertSpace, ::AbstractHilbertSpace; _...) = _throw_sparse(embed)
change_basis(::GPUSparseInput, ::Union{AbstractHilbertSpace, Axes}, ::Union{AbstractHilbertSpace, Axes}; _...) = _throw_sparse(change_basis)
Base.reshape(::GPUSparseInput, ::_SpaceMapping, ::_SpaceMapping...; _...) = _throw_sparse(reshape)
partial_transpose(::GPUSparseInput, ::AbstractHilbertSpace, _; _...) = _throw_sparse(partial_transpose)
partial_transpose(::GPUSparseInput, ::Pair{<:AbstractHilbertSpace, <:AbstractHilbertSpace}, _; _...) = _throw_sparse(partial_transpose)
partial_transpose!(_, ::GPUSparseInput, ::AbstractHilbertSpace, ::AbstractHilbertSpace; _...) = _throw_sparse(partial_transpose!)
partial_transpose!(_, ::GPUSparseInput, ::Pair{<:AbstractHilbertSpace, <:AbstractHilbertSpace}, ::AbstractHilbertSpace; _...) = _throw_sparse(partial_transpose!)
# `generalized_kron` and `tensor_product` take their arrays in a collection, so they reject them one at a time
default_indexing_alg(::GPUSparseInput) = NoScalarIndexingAlg()
_gather_input(::GPUSparseInput) = _throw_sparse(tensor_product)

## Device copies of spaces and operators

# The rules that map FHS types to their device copies apply only under this adaptor, so that a user's `adapt` of an
# object holding FHS spaces or operators is unaffected. It adapts the arrays inside to `arrays`, a backend.
struct DeviceAdaptor{A}
    arrays::A
end
Adapt.adapt_storage(to::DeviceAdaptor, a::AbstractArray) = adapt(to.arrays, a)

# Each keeps the fields that `basisstate`, `state_index` and the operator application read. Labels, bases, symbols and
# mode lists only identify modes, which the precomputation has already resolved.
Adapt.adapt_structure(::DeviceAdaptor, op::Op) = op.kind

Adapt.adapt_structure(::DeviceAdaptor, H::FermionicSpace{F}) where {F} = DeviceFermionicSpace{F}(nbr_of_modes(H))
Adapt.adapt_structure(::DeviceAdaptor, H::TruncatedBosonicHilbertSpace) = TruncatedBosonicHilbertSpace(nothing, H.dimension)
Adapt.adapt_structure(::DeviceAdaptor, H::SpinSpace{T}) where {T} = SpinSpace{T, Nothing}(H.spin, nothing)
function Adapt.adapt_structure(to::DeviceAdaptor, H::ProductSpace{B}) where {B}
    _exact_codes(H) || throw(ArgumentError("Product spaces with more than `typemax(Int)` states are not supported on GPUs."))
    factors = adapt(to, H.factors)
    return DeviceProductSpace{B, typeof(factors), typeof(H.radices)}(factors, H.radices)
end
# The states are stored as on the CPU, as codes for a product space.
Adapt.adapt_structure(to::DeviceAdaptor, H::AbstractSubspace) =
    ConstrainedSpace(adapt(to, parent(H)), adapt(to, _encoded(parent(H), subspace_states(H))), adapt(to, _sorted_index(subspace_index(H))))
# Limited to device copies, whose arrays the backend's own adaptor must reach
Adapt.adapt_structure(to, H::ConstrainedSpace{<:Any, <:Any, <:AbstractGPUArray}) =
    ConstrainedSpace(H.parent, adapt(to, H.states), adapt(to, H.index))
# The device copy of a table index drops its unused dictionary, which has no device version.
Adapt.adapt_structure(to, index::RootKeyedIndex) = isempty(index.table) ? index : RootKeyedIndex(adapt(to, index.table), nothing)
_key_position(index::RootKeyedIndex{<:Any, Nothing}, k) = checkbounds(Bool, index.table, k) ? Int(index.table[k]) : 0
# The device copy of the codes of a space, which the backend's own adaptor must reach too
Adapt.adapt_structure(to, c::CodeCoordinates) = CodeCoordinates(_adapt_codes(to, c.codes), adapt(to, c.index), c.radices)
Adapt.adapt_structure(to::DeviceAdaptor, c::CodeCoordinates) = CodeCoordinates(_adapt_codes(to, c.codes), adapt(to, _sorted_index(c.index)), c.radices)
_adapt_codes(to, codes) = adapt(to, codes)
_adapt_codes(to, codes::AbstractRange) = codes

# A subspace index that finds `key(state, parent)` by binary search in the sorted `keys`, for the `Dict` indices,
# which have no device version
struct SortedIndex{K, P, F}
    keys::K
    positions::P
    key::F
end
Adapt.@adapt_structure SortedIndex
function SortedIndex(d::AbstractDict, key)
    ks = collect(keys(d))
    perm = sortperm(ks)
    return SortedIndex(ks[perm], collect(values(d))[perm], key)
end
_state_as_key(state, parent) = state
_sorted_index(index) = index
_sorted_index(index::RootKeyedIndex) = isempty(index.table) ? SortedIndex(index.dict, state_key) : index
_sorted_index(index::AbstractDict) = SortedIndex(index, _state_as_key)
state_position(index::SortedIndex, state, parent) = _key_position(index, index.key(state, parent))
function _key_position(index::SortedIndex, k)
    i = searchsortedfirst(index.keys, k)
    return i <= length(index.keys) && isequal(index.keys[i], k) ? index.positions[i] : 0
end

## Terms

# On a space with codes every product is a term of computed factors, one entry per column
function _product_terms(op::NCAdd, bases, space, ::GPURepr; _...)
    terms = _partitioned_terms(NCterms(op), bases, groups(_input_space(space)))
    coords = code_coordinates(space)
    return isnothing(coords) ? terms : [_computed_term(p, coords) for p in terms]
end

# Terms reach the kernels as elements of a device array, so a term holding an array fails the isbits check.
Adapt.adapt_structure(to::DeviceAdaptor, x::NCMul) = NCMul(x.coeff, adapt(to, x.factors))
Adapt.adapt_structure(to::DeviceAdaptor, x::ProductOperator{C}) where {C} =
    ProductOperator{C}(adapt(to, x.ops), adapt(to, x.spaces), Tuple(x.inds))
Adapt.adapt_structure(to::DeviceAdaptor, x::KronTerm) = KronTerm(adapt(to, x.factors))
Adapt.adapt_structure(to::DeviceAdaptor, F::LocalOperator) = LocalOperator(adapt(to, F.op), adapt(to, F.space), adapt(to, F.precomp), F.radix)

# The codes of a space hold arrays, so they reach the kernels as an argument instead of as the precomputation of each term
struct KernelCoordinates end
_kernel_precomp(precomp, coords) = precomp
_kernel_precomp(::KernelCoordinates, coords) = coords

# The terms with tuple factors and their precomputation. Terms of equal type share one device vector.
function _device_terms(terms, H, backend)
    to = DeviceAdaptor(backend)
    prepared = map(collect(terms)) do term
        t = __concretize(term, TupleConcretizer())
        precomp = t isa KronTerm ? KernelCoordinates() : precomputation_before_operator_application(t, H)
        _check_isbits(adapt(to, (t, precomp)), term)
    end
    return Tuple(adapt(backend, collect(T, filter(x -> x isa T, prepared))) for T in unique(map(typeof, prepared)))
end

function _check_isbits(x, original)
    isbits(x) || throw(ArgumentError("`$original` is not supported on GPUs: its device copy of type `$(typeof(x))` is not isbits. Its type needs an `Adapt.adapt_structure` method that keeps only isbits data and arrays."))
    return x
end
# The states and index of a subspace are device arrays, which reach the kernels through the backend's own adaptor
_bits_part(space) = space
_bits_part(space::AbstractSubspace) = parent(space)

## Kernels

struct SlotSink{R, V}
    rows::R
    vals::V
    slot::Int
end
Adapt.@adapt_structure SlotSink
_at_slot(M::AbstractMatrix, slot) = M
_at_slot(s::SlotSink, slot) = SlotSink(s.rows, s.vals, slot)
# Slot `s` of column `j` is at `[j, s]`, so that neighbouring threads write neighbouring addresses
push_inds_amps!(s::SlotSink, outind, inind, amp) = (s.rows[inind, s.slot] = outind; s.vals[inind, s.slot] = amp; nothing)

# Passed as `projection`: the kernels drop the entries outside the space and set `flag[1]`. With `projection = false`,
# the host then throws the error of the CPU path.
struct OutsideFlag{F}
    flag::F
end
Adapt.@adapt_structure OutsideFlag
function _skip_outside(outind, p::OutsideFlag, newstate, state, space)
    iszero(outind) || return false
    p.flag[1] = true
    return true
end
_skip_outside_code(p::OutsideFlag, code, col_code, space) = _skip_outside(0, p, nothing, nothing, space)

@kernel function _column_kernel!(sink, space, coords, termgroups, coeff, projection)
    j = @index(Global)
    iszero(coeff) || push_inds_amps!(_at_slot(sink, 1), j, j, coeff)
    _apply_terms!(sink, space, coords, termgroups, j, Int(!iszero(coeff)), projection)
end
# Inlined like the loop it calls: a call that is not inlined passes the terms through slow local memory
@inline _apply_terms!(sink, space, coords, ::Tuple{}, j, slot, projection) = nothing
@inline function _apply_terms!(sink, space, coords, termgroups::Tuple, j, slot, projection)
    terms = first(termgroups)
    for t in eachindex(terms)
        op, precomp = terms[t]
        chunked_operator_indices_and_amplitudes_generic!(_at_slot(sink, slot + t), op, space, _kernel_precomp(precomp, coords), j:j, 0; projection)
    end
    return _apply_terms!(sink, space, coords, Base.tail(termgroups), j, slot + length(terms), projection)
end

# Sorts the entries of column `j` by row and sums duplicates, in place at the start of the column. A zero row marks
# an empty slot. The count goes to `counts[j + 1]`.
@kernel function _compact_kernel!(counts, rows, vals)
    j = @index(Global)
    c = 0
    for s in axes(rows, 2)
        r = rows[j, s]
        iszero(r) && continue
        v = vals[j, s]
        p = c
        while p > 0 && rows[j, p] > r
            p -= 1
        end
        if p > 0 && rows[j, p] == r
            vals[j, p] += v
        else
            for q in c:-1:(p + 1)
                rows[j, q + 1] = rows[j, q]
                vals[j, q + 1] = vals[j, q]
            end
            rows[j, p + 1] = r
            vals[j, p + 1] = v
            c += 1
        end
    end
    counts[j + 1] = c
end

# One thread per stored entry, so that the writes are coalesced
@kernel function _gather_kernel!(rowval, nzval, colptr, rows, vals)
    k = @index(Global)
    j = searchsortedlast(colptr, k)
    rowval[k] = rows[j, k - colptr[j] + 1]
    nzval[k] = vals[j, k - colptr[j] + 1]
end

## Assembly

# JLArrays runs kernels on launch and defines no `synchronize` for its backend
_synchronize(backend) = applicable(synchronize, backend) ? synchronize(backend) : nothing

# Measured slower on an NVIDIA T1000 than slots, compaction and gather: sorting while inserting, compaction by repeated
# selection of the smallest row, COO followed by cuSPARSE `sparse`, one launch per term group, and a prefix sum on the host.
function _terms_matrix(::Type{T}, terms, coeff, H::AbstractHilbertSpace, r::GPURepr, chunking; projection = false, _...) where {T}
    T <: Real && !(mapreduce(mat_eltype, promote_type, terms; init = Bool) <: Real) &&
        throw(ArgumentError("The element type $T cannot hold the complex matrix elements of the operator."))
    backend = r.backend
    to = DeviceAdaptor(backend)
    # Terms on codes read only the codes, not the space
    space = all(t -> t isa KronTerm, terms) ? nothing : adapt(to, H)
    _check_isbits(_bits_part(space), H)
    coords = adapt(to, code_coordinates(H))
    termgroups = _device_terms(terms, H, backend)
    flag = fill!(allocate(backend, Bool, 1), false)
    run! = sink -> _column_kernel!(backend)(sink, space, coords, termgroups, convert(T, coeff), OutsideFlag(flag); ndrange = dim(H))
    M = _assemble(r, T, run!, dim(H), length(terms) + !iszero(coeff))
    !projection && @allowscalar(flag[1]) && _skip_outside(0, false)
    return M
end

function _assemble(r::GPURepr{<:Any, <:AbstractGPUArray}, ::Type{T}, run!, n, nslots) where {T}
    M = fill!(allocate(r.backend, T, n, n), zero(T))
    run!(M)
    _synchronize(r.backend)
    return M
end
function _assemble(r::GPURepr{<:Any, F}, ::Type{T}, run!, n, nslots) where {T, F}
    backend, Ti = r.backend, _index_type(F)
    max(nslots, 1) * n < typemax(Ti) ||
        throw(ArgumentError("The $n × $n matrix may need up to $(nslots * n) stored entries, more than its index type $Ti can count. Use a sparse format with `Int64` indices."))
    rows = fill!(allocate(backend, Ti, n, nslots), zero(Ti))
    vals = allocate(backend, T, n, nslots)
    run!(SlotSink(rows, vals, 0))
    _synchronize(backend)
    counts = fill!(allocate(backend, Ti, n + 1), one(Ti))
    _compact_kernel!(backend)(counts, rows, vals; ndrange = n)
    _synchronize(backend)
    colptr = accumulate(+, counts)
    nnz = Int(@allowscalar colptr[end]) - 1
    rowval = allocate(backend, Ti, nnz)
    nzval = allocate(backend, T, nnz)
    nnz > 0 && _gather_kernel!(backend)(rowval, nzval, colptr, rows, vals; ndrange = nnz)
    _synchronize(backend)
    return _sparse_matrix(F, colptr, rowval, nzval, n)
end

end
