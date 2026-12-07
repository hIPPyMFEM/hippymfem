# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""Sparsity patterns and the scatter of element arrays into them.

:class:`ScatterPattern` is the value-independent part of a matrix assembly (the
CSR graph, the slot of every element entry, the masks and the device copies) and
:class:`VectorPattern` its counterpart for dual vectors; both are cached per
(space pair, element groups) in an :class:`~hippymfem.common.identitycache.IdentityCache`.
"""

import copy
import os
from ..config import env_flag
import time
import warnings

import numpy as np
from ..common.identitycache import IdentityCache
from ..common.keepalive import KeepAlive
from ..common.linalg import require_int32_count
from ..common.parvector import _HYPRE_BIGINT, _HYPRE_INT
from .elementbatch import group_tables
from .spaces import as_space
from .parmat import _TRANSPOSE
from .prolongation import _BOOLEAN_P, _ESS_LDOF, _IDENTITY_P


#: When true, the device-side scatter gathers into each CSR slot in a fixed order
#: instead of using atomics, so repeated GPU assemblies are bit-identical.  Costs
#: ``nnz * maxc`` doubles of working memory.  Set ``HIPPYMFEM_GPU_DETERMINISTIC=1``.
DETERMINISTIC = env_flag("HIPPYMFEM_GPU_DETERMINISTIC", False)


#: Keep the ``nnz``-sized accumulator of a fused assembly and reset it in place
#: instead of allocating one per assembly.  JAX's arena never returns memory, so the
#: kept buffer costs nothing that freeing it would give back, while asking for a fresh
#: one costs a *contiguous* ``nnz`` block: at two million P2 hexahedra on a rank that
#: is 7.7 GiB, more than half the arena at a quarter-card cap, and once the arena has
#: grown to its cap and small allocations have landed in the freed block, the next
#: assembly fails with RESOURCE_EXHAUSTED inside the scatter.
#: Buffers are kept per (device, ``nnz``) and borrowed, so what is held is the peak an
#: assembly needs at once, never more.  Set ``HIPPYMFEM_FUSED_KEEP=0`` to allocate per
#: assembly.
FUSED_KEEP = env_flag("HIPPYMFEM_FUSED_KEEP", True)

#: Share of JAX's arena above which an accumulator is kept.  Only the large ones are
#: worth it: a small buffer is one the allocator can fit in the holes it already has,
#: while a buffer of a third of the arena or more cannot be found again once the arena
#: is full and its old block has been split.  Keeping the small ones as well raises the
#: high-water mark for nothing, since A, C and the W blocks are each assembled in a
#: pass of their own: at 128^3 on two L40S, where the accumulator is a fifth of the
#: arena, keeping it takes JAX's peak from 7.6 to 11.7 GiB.  Set
#: ``HIPPYMFEM_FUSED_KEEP_SHARE``.
FUSED_KEEP_SHARE = float(os.environ.get("HIPPYMFEM_FUSED_KEEP_SHARE", "0.25") or 0.25)

#: Keep a pattern's index arrays on the device: the slot of every element-matrix entry
#: (4 bytes per entry, which the fused scatter otherwise uploads chunk by chunk at
#: every assembly) and the column indices of the two blocks of its true-dof matrix
#: (4 bytes per nonzero, which a matrix built on the device otherwise uploads once per
#: matrix).  For the Jacobian of 2.1 million quadratic-hexahedron dofs that is 0.76 GB
#: and 0.54 GB of JAX's arena, and it saves 0.11 s of a 0.55 s forward solve on an H100.
#: Off by default, since device memory is the scarcer resource.  Set
#: ``HIPPYMFEM_DEVICE_PATTERN=1``.
DEVICE_PATTERN = env_flag("HIPPYMFEM_DEVICE_PATTERN", False)


#: The scatter map of a fused assembly in a compact form: for every element and test dof
#: (a row of the element matrix) two base slots, and for every entry one byte that picks
#: one of them and adds an offset below 128 (two bytes and offsets below 32768 where
#: that does not reach).  A row of an element matrix lands in at most two runs of its
#: matrix row (the diagonal and the off-diagonal block of the true-dof layout, or the
#: send buffer), each shorter than the row, so the map takes 1 + 8 / nd_trial bytes an
#: entry instead of 4: for quadratic hexahedra 1.3.  The slot is rebuilt on the device,
#: in the scatter, from the two, and the sum is the same.  It is a third of the upload
#: of an assembly from the host, and a third of the device memory of
#: :data:`DEVICE_PATTERN`.  A map that does not have the form (a row in three runs)
#: stays as it is.  Set ``HIPPYMFEM_COMPACT_PATTERN=0`` for the full map always.
COMPACT_PATTERN = os.environ.get("HIPPYMFEM_COMPACT_PATTERN", "1").lower() not in (
    "0", "no", "false", "off")


#: Build a large pattern without arrays of the size of the element matrices beside what
#: it keeps, and keep no map twice: the graph of one group of elements comes from its two
#: dof tables (:func:`~hippymfem.fem.patternbuild.build_tables`), the true-dof graph is
#: laid out row by row (:func:`~hippymfem.fem.patternbuild.tdof_graph`), the compact map
#: of :data:`COMPACT_PATTERN` is made in slabs, and a map with one entry per
#: element-matrix entry (``slot``) is given up once what is made from it exists: the ldof
#: pattern's when its true-dof target has its own, the target's when the compact map has
#: been made.  A map given up is made again if something asks for it.  With a million
#: quadratic hexahedra on a rank the index tables of a Newton step then take 13 GiB of
#: host memory instead of 30, and their builds 3 GiB more instead of 12.  The arrays are
#: the same.  ``HIPPYMFEM_PATTERN_LEAN=0`` builds and keeps them as before.
LEAN = env_flag("HIPPYMFEM_PATTERN_LEAN", True)
#: A map is given up only where it is worth it: from this many entries.
LEAN_MIN_ENTRIES = 1 << 24


def _compact_slots(slot, shapes, sizes):
    """``(codes, bases, bits)`` for :data:`COMPACT_PATTERN`, or ``None``.

    ``codes`` has one entry per element-matrix entry: the offset from a base in its low
    ``bits`` bits, and in the bit above them which of its row's two bases.  ``bases``
    holds the two bases of every element row, ``(sum of ne * nd_test, 2)``, in the
    order of the entries.
    """
    if slot.size == 0:
        return None
    base_t = np.int32 if slot.dtype.itemsize <= 4 else slot.dtype
    nrows = sum(int(ne) * int(a) for ne, a, _b in shapes)
    for dtype, bits in ((np.uint8, 7), (np.uint16, 15)):
        limit = (1 << bits) - 1
        # written a slab of elements at a time: the differences below are as wide as the
        # slots, and for the whole map they would be several times the map itself
        codes = np.empty(slot.size, dtype=dtype)
        bases = np.empty((nrows, 2), dtype=base_t)
        n0, r0, ok = 0, 0, True
        for (ne, a, b), size in zip(shapes, sizes):
            if ne == 0:
                continue
            step = max(1, _COMPACT_SLAB // max(a * b, 1)) if LEAN else ne
            for e0 in range(0, ne, step):
                e1 = min(e0 + step, ne)
                S = slot[n0 + e0 * a * b:n0 + e1 * a * b].reshape(e1 - e0, a, b)
                lo = S.min(axis=2)
                off = S - lo[:, :, None]
                first = off <= limit
                big = np.iinfo(S.dtype).max
                hi = np.where(first, big, S).min(axis=2)
                hi = np.where(hi == big, lo, hi)
                off2 = S - hi[:, :, None]
                if not np.all(first | ((off2 >= 0) & (off2 <= limit))):
                    ok = False
                    break
                codes[n0 + e0 * a * b:n0 + e1 * a * b] = np.where(
                    first, off, off2 + (1 << bits)).astype(dtype).reshape(-1)
                # (bases as wide as the slots: int32 below two billion nonzeros)
                bases[r0 + e0 * a:r0 + e1 * a] = np.stack([lo, hi], axis=-1).reshape(-1, 2)
                del off, off2, first
            if not ok:
                break
            n0 += size
            r0 += ne * a
        if ok:
            return codes, bases, bits
        del codes, bases
    return None


#: Element-matrix entries in a slab of :func:`_compact_slots`.
_COMPACT_SLAB = 1 << 25


def _fused_add_coded(acc, flat, code, base, sign, ndt, bits):
    """:func:`_fused_add` with the slots of a compact map (:data:`COMPACT_PATTERN`):
    ``code`` one per entry, ``base`` two per element row of ``ndt`` entries."""
    import jax
    import jax.numpy as jnp

    key = ("coded", sign is not None, int(ndt), int(bits))
    fn = _FUSED_ADD.get(key)
    if fn is None:
        mask = (1 << bits) - 1

        def step(a, v, c, bs, sg):
            c = c.astype(jnp.int32).reshape(-1, ndt)
            which = c >> bits
            idx = jnp.where(which == 1, bs[:, 1:2], bs[:, 0:1]) + (c & mask)
            return a.at[idx.reshape(-1)].add((v if sg is None else v * sg).astype(a.dtype))

        fn = _FUSED_ADD[key] = jax.jit(step, donate_argnums=(0,))
    return fn(acc, flat, code, base, sign)


def set_device_pattern(flag):
    """Turn the device copies of the index arrays on or off; returns the old setting."""
    global DEVICE_PATTERN
    old, DEVICE_PATTERN = DEVICE_PATTERN, bool(flag)
    return old


#: Doubles of zeros written per in-place update when an accumulator is reset.
_ZERO_BLOCK = 1 << 22

_ACC_FREE = {}                     # (device, nnz, dtype) -> kept accumulators
_ACC_ZERO = {}                     # (device, block, dtype) -> a block of zeros
_ACC_PUT = {}                      # the jitted in-place block write


def set_deterministic(flag=True):
    """Turn the order-independent device scatter on or off; returns the old value."""
    global DETERMINISTIC
    old, DETERMINISTIC = DETERMINISTIC, bool(flag)
    return old


def _device_key():
    from .kernel import device

    return device()


def host_writable(acc):
    """A writeable host array from an accumulator that may still be a device array.

    ``np.asarray`` of a JAX array is the one device-to-host copy; JAX hands it back
    read-only but owning its buffer.  Every accumulator here is consumed by its
    caller, which zeroes the eliminated slots, adds the boundary entries and builds
    the matrix on top of it, so the flag is lifted rather than paying a second
    ``nnz``-sized copy.  Where it cannot be lifted (a view of a host JAX buffer),
    the copy is made.  ``np.add.at`` does not check the flag, so a read-only
    accumulator would fail only at its first indexed assignment.
    """
    out = np.asarray(acc)
    if not out.flags.writeable:
        try:
            out.flags.writeable = True
        except ValueError:
            out = out.copy()
    return out


def _fused_add(acc, flat, slot, sign):
    """``acc[slot] += flat`` on the device, writing into ``acc`` rather than a copy.

    ``donate_argnums`` is what makes this affordable: without it every chunk would
    allocate and copy a fresh ``nnz``-sized accumulator, gigabytes per chunk on a
    large mesh.
    """
    import jax

    key = (sign is not None,)
    fn = _FUSED_ADD.get(key)
    if fn is None:
        def step(a, v, idx, sg):
            # in the accumulator's precision: a chunk in double precision is rounded
            # into a single-precision accumulator, one in single precision widened
            return a.at[idx].add((v if sg is None else v * sg).astype(a.dtype))

        fn = _FUSED_ADD[key] = jax.jit(step, donate_argnums=(0,))
    return fn(acc, flat, slot, sign)


_FUSED_ADD = {}


def _device_set(acc, idx, value):
    """``acc[idx] = value`` on the device, in place (the accumulator is donated)."""
    import jax

    fn = _FUSED_ADD.get("set")
    if fn is None:
        fn = _FUSED_ADD["set"] = jax.jit(lambda a, i, v: a.at[i].set(v),
                                         donate_argnums=(0,))
    return fn(acc, idx, value)


def _acc_keepable(d, n, itemsize=8):
    """Whether an accumulator of ``n`` entries of ``itemsize`` bytes on ``d`` is worth
    keeping.

    Two conditions.  The allocator must have a fixed arena: under
    ``XLA_PYTHON_CLIENT_ALLOCATOR=platform`` every buffer is a driver allocation that
    a free really does return, so a kept one would take memory from hypre rather than
    from JAX's own high-water mark, and a host device (which reports no budget) may
    hand back a *view* of the buffer from ``np.asarray``, which must not be reused
    under the caller.  And the buffer must be a large share of that arena
    (:data:`FUSED_KEEP_SHARE`).
    """
    try:
        stats = d.memory_stats() or {}
    except Exception:                                        # noqa: BLE001
        return False
    limit = stats.get("bytes_limit")
    return bool(limit) and n * itemsize >= FUSED_KEEP_SHARE * limit


def _acc_reset(acc, n):
    """Zero ``acc`` in place, a block at a time.

    ``jnp.zeros_like``, ``a * 0`` and ``a.at[:].set(0)`` each allocate a second
    accumulator even with the first donated, because XLA copies rather than aliases
    when the output does not come from an in-place write: measured on JAX 0.11, a 4
    GiB accumulator under a 6.2 GiB cap fails on all three.  A donated
    ``dynamic_update_slice`` does write in place (peak 4.06 GiB for the same case),
    so the zeros go in through one.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax

    fn = _ACC_PUT.get("put")
    if fn is None:
        fn = _ACC_PUT["put"] = jax.jit(
            lambda a, z, i: lax.dynamic_update_slice(a, z, (i,)),
            donate_argnums=(0,))
    blk = min(max(1, _ZERO_BLOCK), n)
    key = (_device_key(), blk, acc.dtype.name)
    z = _ACC_ZERO.get(key)
    if z is None:
        z = _ACC_ZERO[key] = jnp.zeros(blk, dtype=acc.dtype)
    for start in range(0, n, blk):
        m = min(blk, n - start)
        acc = fn(acc, z if m == blk else z[:m], start)
    return acc


def _acc_take(d, n, dtype=np.float64):
    """A zeroed accumulator of ``n`` entries of ``dtype`` on ``d``, kept from an earlier
    assembly where there is one."""
    import jax.numpy as jnp

    free = _ACC_FREE.get((d, n, np.dtype(dtype).name))
    if free:
        return _acc_reset(free.pop(), n)
    return jnp.zeros(n, dtype=dtype)


def _acc_give(d, n, acc):
    """Keep ``acc`` for the next assembly of this size and precision."""
    _ACC_FREE.setdefault((d, n, acc.dtype.name), []).append(acc)


def _warn_if_growth_arena(d, n, itemsize=8):
    """Say so once when a large accumulator is about to be asked of a *growing* arena.

    JAX's arena grows by carving regions from the driver, and every region it has
    carved counts against the cap even while most of it is free, so a request for a
    large contiguous block fails with the arena reading nearly empty: at 128^3 on an
    L40S, a 4.0 GiB accumulator cannot be had from an 11.1 GiB arena grown in pieces,
    while the same arena preallocated as one region serves it with 5.6 GiB to spare.
    The message is what the failure otherwise never says.
    """
    limit = _arena_limit(d)
    if not limit or n * itemsize < _GROWTH_WARN_SHARE * limit or d in _WARNED:
        # (a device that reports no cap, as the host does, has no arena to outgrow)
        return
    _WARNED.add(d)
    if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "").lower() in (
            "1", "true", "yes", "on"):
        return
    warnings.warn(
        "this assembly needs %.1f GiB in one piece, %.0f%% of JAX's arena, and the "
        "arena is grown on demand: the regions it has already taken count against "
        "the cap even when they are free, so the allocation can fail with the arena "
        "reading almost empty. Set XLA_PYTHON_CLIENT_PREALLOCATE=true (with "
        "HIPPYMFEM_GPU_MEM_FRACTION sized for hypre's share) to take the arena as "
        "one region, or use more ranks."
        % (n * itemsize / 2 ** 30, 100.0 * n * itemsize / limit),
        RuntimeWarning, stacklevel=4)


def _arena_limit(d):
    """Bytes JAX's allocator may hold on ``d``, or None when it reports no cap."""
    try:
        return (d.memory_stats() or {}).get("bytes_limit")
    except Exception:                                        # noqa: BLE001
        return None


#: Share of the arena at which :func:`_warn_if_growth_arena` speaks up.
_GROWTH_WARN_SHARE = 0.15
_WARNED = set()


def clear_accumulators():
    """Drop every kept accumulator (for tests, and after a mesh is refined)."""
    _ACC_FREE.clear()
    _ACC_ZERO.clear()
    _WARNED.clear()


# --------------------------------------------------------------------- pattern
class ScatterPattern(KeepAlive):
    """CSR graph of the local ``ldof x ldof`` element-assembly map.

    Built once per (test space, trial space, element groups) triple.  Holds

    * ``indptr``, ``indices``: the CSR structure over **local** dof indices.  Within
      a row the columns ascend, except that on a square pattern the diagonal entry
      comes **first**, the order hypre keeps a square matrix in, so hypre has
      nothing to permute and the matrix can alias these arrays without a copy;
    * ``slot``: for every entry of every element array, the position of its
      target in the CSR ``data`` array.  Assembly is then one reduction over
      ``slot``, with no Python-level loop;
    * ``sign``: the product of the test and trial dof signs, or ``None`` when
      every sign is ``+1`` (always, for H1/L2; not for H(curl)/H(div)).

    Parameters
    ----------
    test_tables, trial_tables : sequence of SpaceTables
        One per element group, in the same order as the element arrays will be.
    """

    @property
    def slot(self):
        """The CSR slot of every element-matrix entry.  A map that was given up
        (:meth:`release_slot`) is made again here, by whatever made it."""
        got = self._slot
        if got is None and self._slot_again is not None:
            got = self._slot = self._slot_again()
        return got

    @slot.setter
    def slot(self, value):
        self._slot = value

    def release_slot(self):
        """Give the slot map up where it can be made again and is large
        (:data:`LEAN`): four bytes an element-matrix entry of host memory.  Returns
        whether it was given up."""
        if (LEAN and self._slot is not None and self._slot_again is not None
                and self.nent >= LEAN_MIN_ENTRIES):
            self._slot = None
            return True
        return False

    def _diag_first(self):
        """Whether rows lead with their diagonal: on a square local shape, as hypre wants."""
        return self.nrow == self.ncol

    def _encode(self, rows, cols):
        """Packed ``(row, col)`` keys in this pattern's order, diagonal first if square."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        if self._diag_first():
            cols = np.where(cols == rows, np.int64(0), cols + 1)
        return (rows << self._KEY_SHIFT) | cols

    #: Bits given to the column in a packed ``(row, col)`` key.  A rank's local dof
    #: count is bounded by its share of the mesh and never reaches 2**32; the guard in
    #: :meth:`_build` says so rather than packing a key that would silently wrap.
    _KEY_SHIFT = np.int64(32)
    _KEY_MASK = np.int64((1 << 32) - 1)

    def __init__(self, test_tables, trial_tables, test_space=None,
                 trial_space=None):
        if len(test_tables) != len(trial_tables):
            raise ValueError("test and trial tables must cover the same groups")
        # The matrix shape comes from the *spaces*, never from the tables.  A rank
        # may own no elements of a group (with a boundary term on one attribute,
        # most ranks own none), and a shape from the first table would give it a
        # zero-row matrix while the others build full ones: a hang in the
        # collective construction that follows, not an error.
        self.nrow = int((test_space if test_space is not None
                         else test_tables[0].space).fes.GetVSize())
        self.ncol = int((trial_space if trial_space is not None
                         else trial_tables[0].space).fes.GetVSize())
        self.shapes = [(int(tt.group.ne), int(tt.nd_total), int(tr.nd_total))
                       for tt, tr in zip(test_tables, trial_tables)]
        self.sizes = [ne * a * b for ne, a, b in self.shapes]
        #: the element-matrix entries of the pattern (the length of ``slot``)
        self.nent = int(sum(self.sizes))
        self.perm = None
        self._hypre = {}
        self._masked = IdentityCache()
        self._dev_zero = IdentityCache()
        self._fused = {}
        self._dev = {}
        self._dev_pad = {}
        self._pad = None
        self.maxc = None
        self._lookup = None
        self._slot = None
        self._slot_again = None

        # One group of elements, which is every mesh of one geometry: the graph and the
        # slots straight from the two dof tables.  The flat row and column of every
        # entry, which the route below forms, are 16 bytes an entry that only the build
        # reads (:data:`LEAN`).
        from . import patternbuild

        if (LEAN and len(test_tables) == 1 and self.nent
                and patternbuild.wanted(self.nent)
                and max(self.nrow, self.ncol) <= int(self._KEY_MASK)):
            tt, tr = test_tables[0], trial_tables[0]
            self.sign = None
            if tt.signs.min() < 0 or tr.signs.min() < 0:
                self.sign = np.ascontiguousarray(np.broadcast_to(
                    tt.signs[:, :, None] * tr.signs[:, None, :], self.shapes[0]).reshape(-1))
            tdofs, cdofs = tt.edofs, tr.edofs
            diag_first = self._diag_first()

            def again(nrow=self.nrow, ncol=self.ncol):
                return patternbuild.build_tables(tdofs, cdofs, nrow, ncol, diag_first,
                                                 _HYPRE_INT)[2]

            t0 = time.perf_counter() if PATTERN_TIMING else None
            self.indptr, self.indices, self.slot, self.nnz = patternbuild.build_tables(
                tdofs, cdofs, self.nrow, self.ncol, diag_first, _HYPRE_INT)
            self._slot_again = again
            if PATTERN_TIMING:
                _say_phase("from the tables (%d thr)" % patternbuild.threads(),
                           time.perf_counter() - t0, self.nent)
            return

        rows, cols, signs, elems = [], [], [], []
        any_sign = False
        several = len(test_tables) > 1
        for tt, tr in zip(test_tables, trial_tables):
            r = tt.edofs[:, :, None]                  # (ne, nd_test, 1)
            c = tr.edofs[:, None, :]                  # (ne, 1, nd_trial)
            shape = (tt.group.ne, tt.nd_total, tr.nd_total)
            rows.append(np.broadcast_to(r, shape).reshape(-1))
            cols.append(np.broadcast_to(c, shape).reshape(-1))
            if several:                               # (read only to order several groups)
                elems.append(np.repeat(tt.group.elems, tt.nd_total * tr.nd_total))
            if tt.signs.min() < 0 or tr.signs.min() < 0:
                any_sign = True
                s = tt.signs[:, :, None] * tr.signs[:, None, :]
                signs.append(np.broadcast_to(s, shape).reshape(-1))
            else:
                signs.append(None)

        if len(rows) == 1:                      # (the reshape above is a copy already)
            rows, cols = rows[0], cols[0]
        elif rows:
            rows = np.concatenate(rows)
            cols = np.concatenate(cols)
        else:                                   # this rank owns no such elements
            rows = np.zeros(0, np.int64)
            cols = np.zeros(0, np.int64)
        self.sign = (np.concatenate([
            s if s is not None else np.ones(n) for s, n in zip(signs, self.sizes)
        ]) if any_sign else None)

        # The element arrays arrive grouped by geometry, but MFEM's assembly loop
        # visits elements in mesh order.  Summing in a different order differs at
        # round-off, which is enough to move a long optimizer run, so on a
        # multi-geometry mesh the entries are permuted back into element order.  A
        # single-geometry mesh is already in that order and pays nothing.
        if len(self.shapes) > 1:
            eidx = np.concatenate(elems)
            perm = np.argsort(eidx, kind="stable")
            if not np.array_equal(perm, np.arange(perm.size)):
                # as for slot: one entry per element-matrix entry, so the width
                # matters on the device
                self.perm = perm.astype(np.int32, copy=False) \
                    if perm.size <= np.iinfo(np.int32).max else perm
                rows = rows[perm]
                cols = cols[perm]
                if self.sign is not None:
                    self.sign = self.sign[perm]

        self._build(rows, cols)

    def _build(self, rows, cols):
        """Unique (row, col) pairs, in CSR order, and the entry -> slot map."""
        n = rows.size
        if max(self.nrow, self.ncol) > int(self._KEY_MASK):
            raise ValueError(
                "a rank holds %d rows and %d columns, which does not fit the packed "
                "(row, column) key: that needs more than 2**32 local dofs on one rank"
                % (self.nrow, self.ncol))
        if n == 0:
            self.indptr = np.zeros(self.nrow + 1, dtype=np.int32)
            self.indices = np.zeros(0, dtype=_HYPRE_INT)
            self.slot = np.zeros(0, dtype=np.intp)
            self.nnz = 0
            return
        # A large pattern is built without a global sort (patternbuild: group the
        # entries by row, order each short row on its own), which gives the same arrays
        # several times faster and with no device memory.  The sort below remains the
        # route for small patterns, and wherever numba is not importable.
        from . import patternbuild

        if patternbuild.wanted(n):
            t0 = time.perf_counter() if PATTERN_TIMING else None
            self.indptr, self.indices, self.slot, self.nnz = patternbuild.build(
                rows, cols, self.nrow, self.ncol, self._diag_first(), _HYPRE_INT)
            if PATTERN_TIMING:
                _say_phase("sort-free (%d thr)" % patternbuild.threads(),
                           time.perf_counter() - t0, n)
            return
        # One integer key per entry orders by row then column, which is CSR order.
        t_key = time.perf_counter() if PATTERN_TIMING else None
        # The two fields are packed by a shift rather than a multiply by ``ncol``, so
        # that unpacking them below is a shift and a mask: an integer division over
        # every nonzero is one of the more expensive things this build does, and a
        # local dof index never approaches the 2**32 the shift allows.
        #
        # On a square pattern each row must lead with its diagonal, the order hypre
        # keeps a square matrix in.  Rather than sort by column and then rotate every
        # row, the column is encoded so that the sort produces that order directly:
        # the diagonal is code 0 and any other column its index plus one.  Built in
        # slices, which keeps the int64 temporaries of the conversion off the peak.
        diag_first = self._diag_first()
        key = np.empty(n, dtype=np.int64)
        step = 1 << 26
        for lo in range(0, n, step):
            hi = min(lo + step, n)
            r = rows[lo:hi].astype(np.int64)
            c = cols[lo:hi].astype(np.int64)
            if diag_first:
                on_diag = c == r
                c += 1
                c[on_diag] = 0
            r <<= self._KEY_SHIFT                      # in place: no temporaries
            r |= c
            key[lo:hi] = r
        del r, c
        if PATTERN_TIMING:
            _say_phase("key", time.perf_counter() - t_key, n)
        # Any valid argsort will do (equal keys get the same slot), so with the
        # kernels on a GPU it runs there.  On the host it is numpy's *stable* sort,
        # for speed rather than stability: its merge sort exploits the runs the
        # element order leaves in the keys, about twice as fast as an introsort.
        from .devsort import argsort_keys

        clock = time.perf_counter if PATTERN_TIMING else None
        t0 = clock() if clock else None
        order = argsort_keys(key)
        if clock:
            _say_phase("argsort", clock() - t0, n)
            t0 = clock()
        skey = key[order]
        del key                                  # peak memory: free as we go
        first = np.empty(n, dtype=bool)
        first[0] = True
        np.not_equal(skey[1:], skey[:-1], out=first[1:])
        # ``cumsum`` of a bool defaults to int64; the running index is bounded by the
        # nonzero count, so where that fits an int32 the array is half the bytes and
        # the scatter below moves half as much.  At a billion entries that is 4 GB of
        # traffic saved on a one-time cost that is mostly memory bandwidth.
        nnz_guess = int(np.count_nonzero(first))
        cum_t = np.int32 if nnz_guess <= np.iinfo(np.int32).max else np.int64
        slot_sorted = np.cumsum(first, dtype=cum_t)
        slot_sorted -= 1
        self.nnz = int(slot_sorted[-1]) + 1
        if clock:
            _say_phase("gather + unique", clock() - t0, n)
            t0 = clock()
        # int32 where it fits: with one entry per element-matrix entry this is the
        # largest array the pattern keeps and copies to the GPU, and unlike the
        # kernel's working set it cannot be chunked away.
        idx_t = np.int32 if self.nnz <= np.iinfo(np.int32).max else np.intp

        uk = skey[first]
        t_csr = time.perf_counter() if PATTERN_TIMING else None
        ucol = uk & self._KEY_MASK
        urow = uk >> self._KEY_SHIFT
        if diag_first:
            ucol = np.where(ucol == 0, urow, ucol - 1)
        counts = np.bincount(urow, minlength=self.nrow)
        indptr = np.zeros(self.nrow + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        self.indices = np.ascontiguousarray(ucol).astype(_HYPRE_INT, copy=False)
        require_int32_count(indptr[-1], "sparsity pattern")
        self.indptr = indptr.astype(np.int32)
        if PATTERN_TIMING:
            _say_phase("CSR + diagonal first", time.perf_counter() - t_csr, n)
            t0 = clock()

        # Last, so that the diagonal-first order is already folded into the values written:
        # this is the array with one entry per element-matrix entry, and it is written
        # once and never rewritten.
        slot = np.empty(n, dtype=idx_t)
        slot[order] = slot_sorted
        del order, slot_sorted
        self.slot = slot
        if clock:
            _say_phase("scatter into slot", clock() - t0, n)

    # -------------------------------------------------------------- lookup
    def slots_of(self, rows, cols):
        """CSR slots of the local ``(row, col)`` pairs, which must all be in the graph.

        For entries that are not element-array entries of this pattern's groups:
        a boundary residual's element matrices, whose dofs are those of the
        adjacent volume element, land in the domain block's own slots this way,
        so one matrix is built with the boundary terms already in it (instead of
        two matrices added and eliminated afterwards).  One sort of the graph's
        keys per pattern, then one ``searchsorted`` per call.
        """
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        cols = np.asarray(cols, dtype=np.int64).reshape(-1)
        if self._lookup is None:
            row_of = np.repeat(np.arange(self.nrow, dtype=np.int64),
                               np.diff(self.indptr.astype(np.int64)))
            keys = self._encode(row_of, np.asarray(self.indices, dtype=np.int64))
            order = np.argsort(keys, kind="stable")      # the diagonal-first rows
            self._lookup = (keys[order], order.astype(np.intp))
        skeys, order = self._lookup
        q = self._encode(rows, cols)
        pos = np.searchsorted(skeys, q)
        if pos.size and (pos.max() >= skeys.size or not np.array_equal(skeys[np.minimum(pos, skeys.size - 1)], q)):
            raise ValueError("%d of %d entries are not in the sparsity pattern"
                             % (int(np.count_nonzero(skeys[np.minimum(pos, skeys.size - 1)] != q)), q.size))
        return order[pos]

    # -------------------------------------------------------------- masking
    def masked_slots(self, row_mask, col_mask):
        """Indices of the CSR slots in the masked rows and columns.

        Zeroing these in the ``data`` array before the triple product is what
        essential-dof elimination does afterwards, and costs an indexed write of
        the eliminated entries rather than a second parallel matrix.  Cached on
        the identity of the two marker arrays, which are themselves cached per
        (space, dof set).
        """
        got = self._masked.get((row_mask, col_mask))
        if got is not None:
            return got
        if self.nnz == 0:
            kill = np.zeros(0, dtype=np.intp)
        else:
            hit = (np.repeat(row_mask, np.diff(self.indptr.astype(np.int64)))
                   if row_mask is not None else np.zeros(self.nnz, dtype=bool))
            if col_mask is not None:
                hit |= col_mask[self.indices]
            kill = np.flatnonzero(hit).astype(np.intp, copy=False)
        return self._masked.put((row_mask, col_mask), kill)

    # ------------------------------------------------------------------ hypre
    def hypre_indices(self, roff, coff, same):
        """``(indptr, shifted indices, row starts, col starts)`` for hypre.

        Cached on ``(roff, coff, same)``: the pattern and a rank's ldof offsets
        are both fixed for the life of the spaces, so these arrays serve every one
        of an inverse problem's hundreds of assemblies.  ``None`` is returned for
        the column starts of a square block, where hypre must be handed one
        pointer for both partitions.
        """
        key = (int(roff), int(coff), bool(same))
        got = self._hypre.get(key)
        if got is None:
            I = np.ascontiguousarray(self.indptr, dtype=np.int32)
            J = np.ascontiguousarray(self.indices.astype(np.int64) + coff,
                                     dtype=_HYPRE_BIGINT)
            rows = np.array([roff, roff + self.nrow], dtype=_HYPRE_BIGINT)
            cols = (None if same else
                    np.array([coff, coff + self.ncol], dtype=_HYPRE_BIGINT))
            got = self._hypre[key] = (I, J, rows, cols)
        return got

    # ------------------------------------------------------------------ values
    def _device_maps(self):
        """``slot``, ``perm`` and ``sign`` as device arrays, built once."""
        from .kernel import _put, device

        d = device()
        if d not in self._dev:
            self._dev[d] = (_put(self.slot),
                            None if self.perm is None else _put(self.perm),
                            None if self.sign is None else _put(self.sign))
        return self._dev[d]

    def data(self, element_matrices, zero_slots=None, host=True, dtype=None):
        """CSR ``data`` array for one set of element matrices.

        The reduction runs where the element matrices are: when the kernels ran on
        a GPU the scatter happens there and only the ``nnz`` assembled values come
        back, so the ``(ne, nd, nd)`` array never touches the host.  With
        ``host=False`` they do not come back either: the device array is returned as
        it is, for a consumer that builds the matrix on the device
        (:meth:`hippymfem.fem.tdofassemble.TrueDofPattern.finish`).

        On a device the sums are made in the precision of the element matrices unless
        ``dtype`` names another (on the host in double precision, whatever theirs is).
        """
        if len(element_matrices) != len(self.shapes):
            raise ValueError("expected %d element arrays, got %d"
                             % (len(self.shapes), len(element_matrices)))
        if self.nnz == 0 or not element_matrices:
            # No elements on this rank.  A true-dof target has slots all the same
            # where other ranks send it rows of the block (those of a boundary
            # element beside this rank's part, whose owner it is): the accumulator
            # is as long as they need.
            return np.zeros(self.nnz)
        on_device = not all(isinstance(E, np.ndarray) for E in element_matrices)
        if on_device:
            out = self._data_device(element_matrices, zero_slots, dtype)
            return host_writable(out) if host else out
        if len(element_matrices) == 1:
            flat = np.asarray(element_matrices[0], dtype=np.float64).reshape(-1)
        else:
            flat = np.concatenate([
                np.asarray(E, dtype=np.float64).reshape(-1)
                for E in element_matrices])
        if flat.size != self.nent:
            raise ValueError("element arrays hold %d entries, pattern expects %d"
                             % (flat.size, self.nent))
        if self.perm is not None:
            flat = flat[self.perm]
        if self.sign is not None:
            flat = flat * self.sign
        out = np.bincount(self.slot, weights=flat, minlength=self.nnz)
        if zero_slots is not None and zero_slots.size:
            out[zero_slots] = 0.0
        return out

    def fusable(self):
        """Whether chunks can be scattered through slices of ``slot`` as it is.

        A chunk of elements must map onto a slice of the map, which ``slot`` gives
        unless the entries were permuted into mesh-element order across several
        geometry groups, the only case ``perm`` is set for.  The fused scatter slices
        a copy in the order of the element arrays there (:meth:`_array_order`).
        """
        return self.nnz > 0

    def _array_order(self):
        """This pattern for the fused scatter of a mesh of several geometries: a
        shallow copy whose ``slot`` and ``sign`` are in the order of the element
        arrays, group after group, and that has no ``perm``.

        The pattern keeps the two in mesh-element order there (``__init__``): entry
        ``perm[k]`` of the glued arrays goes to ``slot[k]``, so a slice of them is the
        entries of other elements than a chunk's.  The copy costs an index array of
        the size of the slots, which a mesh of one geometry never pays.  It has its
        own device copies, since its maps differ, and is not kept: the fused maps
        hold what they need of it.
        """
        twin = copy.copy(self)
        slot = self.slot
        twin._slot, twin._slot_again = np.empty_like(slot), None
        twin._slot[self.perm] = slot
        if self.sign is not None:
            twin.sign = np.empty_like(self.sign)
            twin.sign[self.perm] = self.sign
        twin.perm = None
        twin._dev = {}
        return twin

    def data_fused(self, chunks, zero_slots=None, host=True, dtype=None):
        """Scatter each chunk of element matrices as it arrives.

        The chunks are never glued into one ``(ne, nd, nd)`` array, which only the
        scatter would read and which would be the largest resident allocation of
        the assembly.

        ``chunks`` yields ``(group, start, stop, array)``.  Written as
        :meth:`fused_begin` / :meth:`fused_add` / :meth:`fused_end` so that a loop
        over chunks that carry *several* blocks can feed several patterns at once.
        ``dtype`` is the accumulator's (:meth:`fused_begin`).
        """
        acc, maps = self.fused_begin(dtype)
        for g, a, bnd, arr in chunks:
            acc = self.fused_add(acc, maps, g, a, bnd, arr)
        return self.fused_end(acc, zero_slots, host=host)

    def fused_begin(self, dtype=None):
        """A zeroed accumulator on the current device, and the maps to feed it.

        The accumulator is the largest allocation an assembly makes, so it is
        borrowed from the buffers earlier assemblies kept and reset in place rather
        than allocated afresh (:data:`FUSED_KEEP`).  It is of double precision unless
        ``dtype`` says otherwise: a matrix that is to live in single precision is
        accumulated in single precision (``numpy.float32``), at half the memory.
        """
        import jax.numpy as jnp

        from .kernel import device

        d = device()
        maps = self._fused_maps(d)
        dtype = np.dtype(np.float64 if dtype is None else dtype)
        if FUSED_KEEP and _acc_keepable(d, self.nnz, dtype.itemsize):
            return _acc_take(d, self.nnz, dtype), maps
        _warn_if_growth_arena(d, self.nnz, dtype.itemsize)
        return jnp.zeros(self.nnz, dtype=dtype), maps

    def fused_add(self, acc, maps, g, a, bnd, arr):
        """Add one chunk's element matrices into the accumulator; returns it.

        The accumulator passed in is donated to the update (see :func:`_fused_add`),
        so only the returned one may be used afterwards.
        """
        import jax.numpy as jnp

        base, nent = maps["base"][g], maps["nent"][g]
        lo, hi = base + a * nent, base + bnd * nent
        flat = jnp.reshape(arr, (-1,))
        if flat.shape[0] != hi - lo:
            raise ValueError("chunk [%d, %d) of group %d holds %d entries, "
                             "pattern expects %d"
                             % (a, bnd, g, flat.shape[0], hi - lo))
        sign = None if maps["sign"] is None else maps["sign"][lo:hi]
        if "code" in maps:
            ndt = maps["ndt"][g]
            r0 = maps["rbase"][g]
            return _fused_add_coded(acc, flat, maps["code"][lo:hi],
                                    maps["rows"][r0 + a * ndt:r0 + bnd * ndt], sign,
                                    maps["ndj"][g], maps["bits"])
        return _fused_add(acc, flat, maps["slot"][lo:hi], sign)

    def fused_end(self, acc, zero_slots=None, host=True):
        """Bring the accumulator to the host and zero the eliminated slots there.

        The host copy comes back writeable (:func:`host_writable`), as :meth:`data`'s
        does.  With ``host=False`` nothing is copied: the eliminated slots are zeroed
        on the device, by a jitted update that is given the accumulator and writes
        into it, and the device array is returned.  Its consumer hands the buffer
        back with :meth:`give_back` once it has taken the values.
        """
        if not host and not isinstance(acc, np.ndarray):
            if zero_slots is not None and zero_slots.size:
                acc = _device_set(acc, self._device_zero(zero_slots), 0.0)
            return acc
        out = host_writable(acc)
        if out.dtype != np.float64:        # the host routes build double-precision matrices
            out = out.astype(np.float64)
        if zero_slots is not None and zero_slots.size:
            out[zero_slots] = 0.0
        if FUSED_KEEP:
            from .kernel import device

            d = device()
            if (not isinstance(acc, np.ndarray)
                    and _acc_keepable(d, self.nnz, acc.dtype.itemsize)):
                # The host copy is made; the device buffer goes back for the next
                # assembly of this pattern (or any other of the same nnz).
                _acc_give(d, self.nnz, acc)
        return out

    def give_back(self, acc):
        """Return a device accumulator whose values have been taken, so that the next
        assembly of this size reuses the buffer (:data:`FUSED_KEEP`)."""
        if FUSED_KEEP and not isinstance(acc, np.ndarray):
            from .kernel import device

            d = device()
            if (int(acc.shape[0]) == self.nnz
                    and _acc_keepable(d, self.nnz, acc.dtype.itemsize)):
                _acc_give(d, self.nnz, acc)

    def _fused_maps(self, d):
        """Entry offsets, and the slot and sign maps a chunk is sliced from.

        These stay on the **host** by default.  Like the geometry, they are indexed
        one chunk at a time, and ``slot`` is one int32 per element-matrix entry,
        gigabytes on a large mesh; a chunk's share is uploaded with the chunk.  On a
        fast GPU that upload is no longer small beside the chunk's kernel (48 MB
        against 5 ms of kernel for 16,000 quadratic hexahedra on an H100), so
        :data:`DEVICE_PATTERN` keeps the maps on the device for those who have the
        memory.
        """
        key = (d, DEVICE_PATTERN, COMPACT_PATTERN)
        got = self._fused.get(key)
        if got is None:
            base, n = [], 0
            for size in self.sizes:
                base.append(n)
                n += int(size)
            on_device = DEVICE_PATTERN and getattr(d, "platform", "cpu") != "cpu"
            got = {
                "base": base,
                "nent": [int(a) * int(b) for _, a, b in self.shapes],
            }
            # A chunk is added through a slice of the maps, so they are read in the order
            # of the element arrays: the pattern's own on a mesh of one geometry, and
            # not on a mesh of several, where a slice of ``slot`` would send every
            # chunk into the slots of other elements (see _array_order).
            src = self if self.perm is None else self._array_order()
            compact = _compact_slots(src.slot, self.shapes, self.sizes) if COMPACT_PATTERN else None
            if compact is not None:
                # (the full map is not kept on the device beside the compact one)
                code, rows, bits = compact
                rbase, r = [], 0
                for ne, a, _b in self.shapes:
                    rbase.append(r)
                    r += int(ne) * int(a)
                sign = src.sign
                if on_device:
                    from .kernel import _put

                    code, rows = _put(code), _put(rows)
                    sign = None if sign is None else _put(sign)
                got.update(code=code, rows=rows, bits=bits, rbase=rbase,
                           ndt=[int(a) for _, a, _b in self.shapes],
                           ndj=[int(b) for _, _a, b in self.shapes], sign=sign)
                # (the scatter reads the compact map from here on: see LEAN)
                self.release_slot()
            else:
                slot, sign = src.slot, src.sign
                if on_device:
                    slot, _perm, sign = src._device_maps()
                got.update(slot=slot, sign=sign)
            self._fused[key] = got
        return got

    def _data_device(self, element_matrices, zero_slots=None, dtype=None):
        """The same reduction, on the device the element matrices live on.

        ``zero_slots`` is applied here, on the device, rather than to the host copy.
        ``dtype`` is the precision of the sums where it is not to be the element
        matrices' own: the entries are widened (or rounded) before they are added.
        """
        import jax.numpy as jnp
        from jax.ops import segment_sum

        slot, perm, sign = self._device_maps()
        if len(element_matrices) == 1:
            flat = jnp.reshape(element_matrices[0], (-1,))
        else:
            flat = jnp.concatenate([jnp.reshape(E, (-1,))
                                    for E in element_matrices])
        if flat.size != self.nent:
            raise ValueError("element arrays hold %d entries, pattern expects %d"
                             % (flat.size, self.nent))
        if perm is not None:
            flat = flat[perm]
        if sign is not None:
            flat = flat * sign
        if dtype is not None and flat.dtype != dtype:
            flat = flat.astype(dtype)
        if DETERMINISTIC:
            out = self._gather_sum(flat)
        else:
            out = segment_sum(flat, slot, num_segments=self.nnz,
                              indices_are_sorted=False)
        if zero_slots is not None and zero_slots.size:
            out = out.at[self._device_zero(zero_slots)].set(0.0)
        return out

    def _device_zero(self, zero_slots):
        """``zero_slots`` on the current device, built once per (device, set)."""
        from .kernel import _put, device

        got = self._dev_zero.get((zero_slots,), device())
        if got is None:
            got = self._dev_zero.put((zero_slots,), _put(zero_slots), device())
        return got

    def _gather_sum(self, flat):
        """A reduction that does not depend on the order atomics happen to run in.

        ``segment_sum`` lowers to a scatter-add, which on a GPU is implemented with
        atomics: correct, but the summation order varies between runs, so two
        identical assemblies differ in the last bits.  Here each CSR slot instead
        *gathers* its own contributions from a fixed, padded index list and sums
        them in a fixed order, so repeated assemblies are bit-identical.

        The cost is ``nnz * maxc`` doubles of working memory, where ``maxc`` is the
        largest number of element entries landing in one slot (4 for P1
        quadrilaterals, 9 for P2, and bounded by the number of elements meeting at
        a dof).  Selected by ``HIPPYMFEM_GPU_DETERMINISTIC=1``.
        """
        import jax.numpy as jnp
        from .kernel import _put

        d = _device_key()
        if d not in self._dev_pad:
            self._dev_pad[d] = _put(self._pad_index())
        idx = self._dev_pad[d]
        ext = jnp.concatenate([flat, jnp.zeros((1,), dtype=flat.dtype)])
        return jnp.sum(ext[idx], axis=1)

    def _pad_index(self):
        """``(nnz, maxc)`` gather map; unused positions point at an appended zero."""
        if self._pad is None:
            order = np.argsort(self.slot, kind="stable")
            counts = np.bincount(self.slot, minlength=self.nnz)
            maxc = int(counts.max()) if counts.size else 0
            pad = np.full((self.nnz, maxc), self.slot.size, dtype=np.int64)
            starts = np.zeros(self.nnz + 1, dtype=np.int64)
            np.cumsum(counts, out=starts[1:])
            within = np.arange(self.slot.size) - np.repeat(starts[:-1], counts)
            pad[self.slot[order], within] = order
            self._pad = pad
            self.maxc = maxc
        return self._pad

    def __repr__(self):
        return "ScatterPattern(%dx%d, nnz=%d, entries=%d)" % (
            self.nrow, self.ncol, self.nnz, self.nent)


#: Print how long each phase of a pattern build took, on rank 0.  The build is the
#: one-time cost a large run pays before its first assembly (115 s of the 121 s a
#: 256^3 linearization point took on 8 H100), and which phase carries it depends on
#: where the sort runs, so it is worth being able to ask.  Set
#: ``HIPPYMFEM_PATTERN_TIMING=1``.
PATTERN_TIMING = env_flag("HIPPYMFEM_PATTERN_TIMING", False)


def _say_phase(what, seconds, n):
    """One line per phase of a pattern build, on rank 0 only."""
    try:
        from mpi4py import MPI

        if MPI.COMM_WORLD.rank:
            return
    except Exception:                                        # noqa: BLE001
        pass
    print("  pattern %-22s %8.3f s  (%6.1f ns/entry, %.2f G entries)"
          % (what, seconds, 1e9 * seconds / max(n, 1), n / 1e9), flush=True)


_PATTERN_CACHE = IdentityCache()


def get_pattern(test_space, trial_space, groups):
    """Cached :class:`ScatterPattern` for a space pair on a set of element groups.

    The cache is keyed on the identity of the two spaces and the groups, and
    building a pattern involves no communication, so a hit on one rank and a miss
    on another is harmless.  (A cache that wraps a collective cannot be keyed this
    way; see :class:`~hippymfem.common.parvector.Layout`.)

    One pattern must not serve two sets of groups, though: the true-dof pattern
    built on it is found or built per pattern, and building it is collective
    (:func:`~hippymfem.fem.tdofassemble.get_tdof_pattern`).  A rank that holds no
    element of the groups has none to key on, so there the list itself stands for
    them: pass the batches' own ``groups``, one object for one set on every rank.
    Keyed on the spaces alone, the second boundary term on a pair of spaces found
    the first one's pattern on such a rank, which then skipped the construction the
    other ranks were making.
    """
    test_space = as_space(test_space)
    trial_space = as_space(trial_space)
    objs = (test_space.fes, trial_space.fes) + tuple(groups)
    # (the address of the list is its identity while the pattern, which keeps it, lives)
    extra = () if len(groups) else (id(groups),)
    pat = _PATTERN_CACHE.get(objs, extra)
    if pat is None:
        pat = ScatterPattern(
            [group_tables(test_space, g) for g in groups],
            [group_tables(trial_space, g) for g in groups],
            test_space=test_space, trial_space=trial_space,
        )
        pat.keep(test_space, trial_space, *groups)
        if extra:
            pat.keep(groups)
        _PATTERN_CACHE.put(objs, pat, extra)
    return pat


def clear_pattern_cache():
    """Drop every cached pattern, table, batch and map keyed on a mesh or a space.

    For the tests, after a mesh is refined in place, and between problems built one
    after another on new meshes and spaces (a moving or remeshed domain).  Some of
    these module-level caches hold values that refer to their own keys (a vector
    pattern keeps its space and groups, the boundary batches their mesh), so their
    entries do not leave when the problem is released: an application that builds
    a new problem every time step should call this between problems, which frees
    them; the next problem fills the caches again.
    """
    _PATTERN_CACHE.clear()
    _VECTOR_CACHE.clear()
    # Everything keyed on a space goes too.
    _IDENTITY_P.clear()
    _BOOLEAN_P.clear()
    _ESS_LDOF.clear()
    _TRANSPOSE.clear()
    clear_accumulators()
    from .tdofassemble import clear_tdof_cache

    clear_tdof_cache()
    # The element batches, their basis tables and the boundary batches are cached on
    # the mesh and the spaces as well, objects a refinement in place keeps alive;
    # left behind, they would hand the next assembly the elements and geometry of the
    # mesh before it.
    from .boundary import clear_boundary_cache
    from .elementbatch import clear_batch_cache, clear_table_cache
    from .facets import clear_facet_cache

    clear_batch_cache()
    clear_table_cache()
    clear_boundary_cache()
    clear_facet_cache()
    # the device copies of the groups' tables and geometry, and of the essential
    # dofs, made on first use (module globals that exist only once used)
    from . import bcs as _bcs
    from . import kernel as _kernel

    for cache in (getattr(_kernel, "_SHARED_DEVICE", None), getattr(_bcs, "_HOLDERS", None)):
        if cache is not None:
            cache.clear()


class VectorPattern(KeepAlive):
    """Local dof indices of every element-vector entry, in mesh-element order."""

    def __init__(self, tables, space=None):
        # As in ScatterPattern: the length is the space's, not the first table's,
        # because a rank may own no elements of this group at all.
        self.n = int((space if space is not None else tables[0].space).fes.GetVSize())
        self.sizes = [int(t.group.ne) * int(t.nd_total) for t in tables]
        edofs = [t.edofs.reshape(-1) for t in tables]
        signs = [t.signs.reshape(-1) if t.signs.min() < 0 else None
                 for t in tables]
        self.edofs = (np.concatenate(edofs) if edofs
                      else np.zeros(0, np.int64))
        self.sign = (np.concatenate([
            s if s is not None else np.ones(k) for s, k in zip(signs, self.sizes)
        ]) if any(s is not None for s in signs) else None)
        self.perm = None
        self._dev = {}
        if len(tables) > 1:
            eidx = np.concatenate([np.repeat(t.group.elems, t.nd_total)
                                   for t in tables])
            perm = np.argsort(eidx, kind="stable")
            if not np.array_equal(perm, np.arange(perm.size)):
                # int32 where it fits, as in ScatterPattern
                self.perm = perm.astype(np.int32, copy=False) \
                    if perm.size <= np.iinfo(np.int32).max else perm
                self.edofs = self.edofs[perm]
                if self.sign is not None:
                    self.sign = self.sign[perm]

    def scatter(self, element_vectors, host=True):
        """Local dof array holding the summed element vectors.

        Reduced where the element vectors are, as in :meth:`ScatterPattern.data`;
        with ``host=False`` a device result is returned as the device array it is.
        """
        if not element_vectors:                 # this rank owns no such elements
            return np.zeros(self.n)
        if not all(isinstance(v, np.ndarray) for v in element_vectors):
            out = self._scatter_device(element_vectors)
            return out if not host else np.asarray(out)
        if len(element_vectors) == 1:
            flat = np.asarray(element_vectors[0], dtype=np.float64).reshape(-1)
        else:
            flat = np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1)
                                   for v in element_vectors])
        if flat.size != self.edofs.size:
            raise ValueError("element vectors hold %d entries, pattern expects %d"
                             % (flat.size, self.edofs.size))
        if self.perm is not None:
            flat = flat[self.perm]
        if self.sign is not None:
            flat = flat * self.sign
        return np.bincount(self.edofs, weights=flat, minlength=self.n)

    def _scatter_device(self, element_vectors):
        import jax.numpy as jnp
        from jax.ops import segment_sum

        from .kernel import _put, device

        d = device()
        if d not in self._dev:
            self._dev[d] = (_put(self.edofs),
                            None if self.perm is None else _put(self.perm),
                            None if self.sign is None else _put(self.sign))
        idx, perm, sign = self._dev[d]
        if len(element_vectors) == 1:
            flat = jnp.reshape(element_vectors[0], (-1,))
        else:
            flat = jnp.concatenate([jnp.reshape(v, (-1,))
                                    for v in element_vectors])
        if perm is not None:
            flat = flat[perm]
        if sign is not None:
            flat = flat * sign
        return segment_sum(flat, idx, num_segments=self.n,
                           indices_are_sorted=False)


_VECTOR_CACHE = IdentityCache()


def get_vector_pattern(space, groups):
    """Cached :class:`VectorPattern` for a space on a set of element groups."""
    space = as_space(space)
    objs = (space.fes,) + tuple(groups)
    pat = _VECTOR_CACHE.get(objs)
    if pat is None:
        pat = VectorPattern([group_tables(space, g) for g in groups], space=space)
        pat.keep(space, *groups)
        _VECTOR_CACHE.put(objs, pat)
    return pat
