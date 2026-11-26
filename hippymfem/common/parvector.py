# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""Distributed vectors.

hIPPyMFEM represents every distributed vector as a :class:`ParVector`: a
contiguous ``numpy`` array of the locally owned entries, wrapped by an
``mfem.HypreParVector`` that aliases the same memory.  That gives three things
at once:

* ``v.array`` is a plain numpy view, so kernels and MPI calls are direct;
* ``v.hypre`` is accepted by every hypre solver and ``HypreParMatrix``;
* because ``HypreParVector`` derives from ``mfem::Vector``, the same object is
  also accepted by MFEM's own ``CGSolver``/``GMRESSolver`` and by ``Operator``.

Vectors on a finite element space live on **true dofs**.  MFEM numbers true
dofs contiguously by rank, so the partition is the exclusive prefix sum of
``GetTrueVSize()``; this is computed by one ``allgather`` and matches the row
partition that ``ParBilinearForm.ParallelAssemble()`` produces.  That
compatibility is asserted in the test suite rather than assumed.
"""

import os
from ..config import env_tristate

import numpy as np
from mpi4py import MPI

import mfem.par as mfem

from .keepalive import KeepAlive

#: Where the arithmetic of a :class:`ParVector` runs when MFEM is configured on a GPU.
#: ``"auto"`` and ``"1"``: a vector that was last handed to MFEM or hypre (through
#: :attr:`ParVector.hypre`) is updated, copied and reduced on the device by MFEM, so
#: that a result hypre left there is not copied to the host for an update and back for
#: the next product; a vector last touched as a numpy array stays with numpy.  ``"0"``:
#: always numpy on the host.  The results agree to round-off (the device
#: reductions sum in a different order).  ``HIPPYMFEM_DEVICE_VECTORS``.
DEVICE_VECTORS = env_tristate("HIPPYMFEM_DEVICE_VECTORS")


def set_device_vectors(mode):
    """``"auto"``, ``"1"`` or ``"0"``; returns the previous setting."""
    global DEVICE_VECTORS
    mode = str(mode).lower()
    if mode in ("true", "yes", "on"):
        mode = "1"
    if mode in ("false", "no", "off"):
        mode = "0"
    if mode not in ("auto", "0", "1"):
        raise ValueError("HIPPYMFEM_DEVICE_VECTORS must be auto, 0 or 1, not %r" % (mode,))
    old, DEVICE_VECTORS = DEVICE_VECTORS, mode
    return old


def device_vectors():
    """Whether vector arithmetic follows a vector onto the device (see
    :data:`DEVICE_VECTORS`): MFEM configured on a GPU and the setting not ``"0"``."""
    return DEVICE_VECTORS != "0" and device_active()

#: hypre's two integer types as numpy's.  ``HYPRE_Int`` counts and indexes within a rank
#: (row pointers, the columns of a diagonal or an off-diagonal block); ``HYPRE_BigInt``
#: indexes a whole space (global columns, the partitions, a block's column map).  They
#: are one width except with a hypre built ``--enable-mixedint``, which a GPU build
#: needs for a space of more than 2 147 483 647 unknowns: 32 and 64 bits.
_HYPRE_INT = np.int32 if mfem.sizeof_HYPRE_Int() == 4 else np.int64
_HYPRE_BIGINT = np.int32 if mfem.sizeof_HYPRE_BigInt() == 4 else np.int64


def bigint_array(values):
    """An MFEM array of ``HYPRE_BigInt`` holding ``values`` (at least one entry), for the
    constructors that take ``HYPRE_BigInt *`` and have no numpy typemap: its
    ``GetData()`` is that pointer.  Filled by index: an array made from a list can hand
    back a pointer into storage that does not outlive the call."""
    values = [int(v) for v in values]
    arr = (mfem.intArray if _HYPRE_BIGINT is np.int32 else mfem.int64Array)(max(len(values), 1))
    for k, v in enumerate(values):
        arr[k] = v
    return arr


def bigint_view(pointer, n):
    """The ``n`` entries behind a ``HYPRE_BigInt *`` that MFEM returned, as numpy's."""
    # (PyMFEM's typemap for a pointer with its size, one argument, is for int alone)
    arr = (mfem.intArray((pointer, int(n))) if _HYPRE_BIGINT is np.int32
           else mfem.int64Array(pointer, int(n), False))
    return np.array(arr.GetDataArray(), dtype=np.int64)


def partition(comm, local_size):
    """Return ``(offsets, global_size)`` for a contiguous by-rank partition.

    ``offsets`` has ``comm.size + 1`` entries; ``offsets[r]`` is the global
    index of rank ``r``'s first entry.
    """
    # (MPI's own collective on a buffer: mpi4py's ``allgather`` pickles every rank's
    # number and unpickles them one by one, milliseconds on thousands of ranks)
    counts = np.empty(comm.size, dtype=np.int64)
    comm.Allgather(np.array([int(local_size)], dtype=np.int64), counts)
    offs = np.zeros(comm.size + 1, dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    return offs, int(offs[-1])


def allreduce(comm, value, op=MPI.SUM):
    """One number reduced over ``comm`` by MPI's own collective: a float, or an integer
    (a count, a flag) where ``value`` is one.

    ``comm.allreduce`` of mpi4py does the same through pickled point-to-point messages,
    up a tree of the ranks and down again: two dozen hops one after the other on 4096
    ranks, where the library's collective is a fraction of that.  Every inner product
    and norm of a Newton-CG iteration ends in one.

    Every rank's value goes as a double, whatever its type: the type of a buffer is
    each rank's own choice, and an integer on one rank reduced with doubles on the
    others reduced their bits (``0`` on rank 0 and ``1.5`` on rank 1 summed to
    4609434218613702656 on rank 0).  Integers up to 2^53 are exact; an integer comes
    back where ``value`` was one and the result is whole.
    """
    if op in (MPI.LAND, MPI.LOR, MPI.LXOR):
        # the standard defines the logical operations on integers only, and Open MPI 5
        # refuses them on doubles (MPI_ERR_OP): every rank's truth goes as an integer
        flag = np.array([int(bool(value))], dtype=np.int64)
        res = np.empty(1, dtype=np.int64)
        comm.Allreduce(flag, res, op=op)
        return int(res[0])
    buf = np.array([float(value)], dtype=np.float64)
    out = np.empty(1, dtype=np.float64)
    comm.Allreduce(buf, out, op=op)
    result = float(out[0])
    if isinstance(value, (bool, int, np.integer)) and result.is_integer():
        return int(result)
    return result


def allreduce_extreme(comm, loc, op):
    """``MPI.MAX`` or ``MPI.MIN`` of floats over ``comm``, NaN wherever a rank holds one.

    MPI's MAX and MIN compare, and a NaN compares false both ways: whether a rank's
    NaN survives the reduction depends on the order the ranks' values meet in, so
    ``norm("linf")`` of a vector with a NaN on rank 1 of 2 came out finite.  The
    values go through with NaN replaced by the op's identity, next to a flag that
    the same op carries to every rank, in one reduction.  ``loc`` is a float or a
    1-D array; the result has its shape.
    """
    arr = np.atleast_1d(np.asarray(loc, dtype=np.float64))
    nan = np.isnan(arr)
    sign = 1.0 if op == MPI.MAX else -1.0
    buf = np.concatenate([np.where(nan, -sign * np.inf, arr), sign * nan])
    out = np.empty_like(buf)
    comm.Allreduce(buf, out, op=op)
    n = arr.size
    res = np.where(sign * out[n:] > 0, np.nan, out[:n])
    return float(res[0]) if np.ndim(loc) == 0 else res


class Layout:
    """The global index layout of a distributed vector.

    Building one costs a single ``allgather``, so it is built **once** and shared: a
    vector derived from an existing one (``duplicate``, ``copy``, a ``MultiVector``
    column, anything from ``FunctionSpace.vector``) reuses its parent's layout and
    does not communicate, which keeps allocation cheap inside sampling and Krylov
    loops.

    It is deliberately **not** memoized on ``(comm, local_size)``: local sizes differ
    between ranks, so one rank could hit the cache and skip the ``allgather`` while
    another misses and performs it.  The ranks would then desynchronize, and a
    *later*, unrelated collective would receive the wrong message.  Constructing a
    layout from a local size always communicates; only reuse is free.

    :meth:`of_range` makes one from what a matrix or a space already knows of this rank's
    range, with one gather of the sizes by MPI's own collective on a buffer.
    """

    __slots__ = ("comm", "local_size", "_offsets", "global_size", "col_starts")

    def __init__(self, comm, local_size):
        self.comm = comm
        self.local_size = int(local_size)
        self._offsets, self.global_size = partition(comm, self.local_size)
        rank = comm.rank
        self.col_starts = np.array(
            [self._offsets[rank], self._offsets[rank + 1], self.global_size],
            dtype=_HYPRE_BIGINT,
        )

    @classmethod
    def of_range(cls, comm, first, last, global_size):
        """The layout of a vector whose entries on this rank are the global indices
        ``first`` to ``last - 1`` of ``global_size``, as the caller knows them on every
        rank (the rows of a matrix, the true dofs of a space).

        The offsets of every rank are gathered here, by MPI's own collective on a
        buffer (0.13 ms on 4096 ranks, once for a solver's operator, where every rank
        makes the layout).  Gathered at their first read instead, they hung a read made
        on one rank only, as a debugging print makes."""
        self = cls.__new__(cls)
        self.comm, self.local_size = comm, int(last) - int(first)
        self._offsets, _ = partition(comm, self.local_size)
        self.global_size = int(global_size)
        self.col_starts = np.array([int(first), int(last), int(global_size)], dtype=_HYPRE_BIGINT)
        return self

    @property
    def offsets(self):
        """The first global index of every rank, and the global size at the end."""
        return self._offsets


class ParVector(KeepAlive):
    """A distributed vector of real numbers.

    Parameters
    ----------
    comm : mpi4py communicator
    local_size : int
        Number of locally owned entries.  Ignored if ``array`` is given.
    array : numpy.ndarray, optional
        Existing contiguous float64 buffer to adopt (not copied).
    """

    def __init__(self, comm, local_size=None, array=None, layout=None):
        self.comm = comm
        if array is None:
            if local_size is None:
                raise ValueError("ParVector needs local_size or array")
            array = np.zeros(int(local_size), dtype=np.float64)
        else:
            array = np.ascontiguousarray(array, dtype=np.float64).reshape(-1)
        self._array = array
        if layout is None:
            layout = Layout(comm, array.shape[0])        # one allgather
        elif layout.local_size != array.shape[0]:
            raise ValueError("layout has local size %d, array has %d"
                             % (layout.local_size, array.shape[0]))
        self._layout = layout
        self._global_size = layout.global_size
        self._col_starts = layout.col_starts
        # hypre does not own this array; both it and the partitioning must be
        # retained for the lifetime of the HypreParVector.  With MFEM configured on
        # a device the buffer is registered with its memory manager and mirrored
        # on the card, and every access from Python goes through ``_host`` so the
        # two copies stay in step (see ``host_sync`` / ``host_readwrite`` below).
        self._hv = mfem.HypreParVector(
            comm, self._global_size, [self._array, self._col_starts]
        )
        #: Whether the vector was last handed to MFEM or hypre (:attr:`hypre`), so
        #: that its current values may be in device memory only.  The arithmetic
        #: below then runs on the device (:data:`DEVICE_VECTORS`); MFEM keeps track
        #: of which copy is current either way, so the flag decides where an
        #: operation runs and never whether its result is right.
        self._dev = False
        self.keep(self._array, layout, self._hv)

    def _host(self):
        """The locally owned entries as numpy, valid on the host for read *and* write.

        Every vector operation goes through this rather than touching ``_array``
        directly, so the synchronization happens once per operation.  On a host-only
        build it is a single flag test.
        """
        self._dev = False
        host_readwrite(self._hv)
        return self._array

    def _host_read(self):
        """The entries as numpy, current on the host, for a caller that only reads.

        The device copy stays valid, so a vector hypre goes on using is not
        uploaded again.  What is returned must not be written.
        """
        host_sync(self._hv)
        return self._array

    def _host_write(self):
        """The entries as numpy for a caller that overwrites every one of them:
        nothing is copied from the device first."""
        self._dev = False
        host_write(self._hv)
        return self._array

    # ------------------------------------------------------------------ ctors
    @classmethod
    def from_fes(cls, fes, comm=None, layout=None):
        """A true-dof vector on the parallel finite element space ``fes``."""
        if comm is None:
            comm = _fes_comm(fes)
        return cls(comm, fes.GetTrueVSize(), layout=layout)

    @classmethod
    def from_array(cls, comm, array, layout=None):
        """Adopt ``array`` (no copy) as the local part of a new vector."""
        return cls(comm, array=array, layout=layout)

    @property
    def layout(self):
        """The shared :class:`Layout` of this vector."""
        return self._layout

    def duplicate(self):
        """A new zero vector with the same layout; communicates nothing."""
        return ParVector(self.comm, self._layout.local_size, layout=self._layout)

    # hippylib / petsc4py aliases used by ported algorithms
    createVecLeft = duplicate
    createVecRight = duplicate

    def copy(self):
        """A new vector with the same layout and the same values."""
        out = self.duplicate()
        if self._dev:
            out.hypre.Assign(self._hv)            # on the device
        else:
            out._host_write()[:] = self._host_read()
        return out

    # ------------------------------------------------------------------ views
    @property
    def array(self):
        """numpy view of the locally owned entries.

        With MFEM configured on a GPU the current values may be only in device
        memory, so this makes the host copy current and valid for read *and* write
        (callers do both through this view) before handing it over.  Without that the
        symptom is not an error but stale values, such as a matvec that returns
        zeros.  With MFEM on the host the check is a single flag test.
        """
        return self._host()

    @property
    def hypre(self):
        """The ``mfem.HypreParVector`` aliasing this vector's memory.

        Asking for it marks the vector as handed to MFEM: with MFEM on a GPU its
        next update, copy or inner product runs there (:data:`DEVICE_VECTORS`).
        """
        if not self._dev and device_vectors():
            self._hv.UseDevice(True)
            self._dev = True
        return self._hv

    @property
    def offsets(self):
        """Global offsets array, ``comm.size + 1`` entries."""
        return self._layout.offsets

    @property
    def owner_range(self):
        """``(first, last)`` global indices owned by this rank."""
        return int(self._col_starts[0]), int(self._col_starts[1])

    @property
    def local_size(self):
        # from the layout, not the buffer: asking the buffer would synchronize it
        return int(self._layout.local_size)

    @property
    def global_size(self):
        return self._global_size

    def getSize(self):
        return self._global_size

    def getLocalSize(self):
        return self.local_size

    def getComm(self):
        return self.comm

    def __len__(self):
        return self.local_size

    # ------------------------------------------------------------------- math
    # Each of these takes the host view once, into a local: on a device build every
    # access costs a synchronization check, and ``self.array *= a`` would try to
    # assign to the read-only property.
    # Where ``_dev`` is set the operation is MFEM's, on the device; elsewhere it is
    # numpy's on the host, with read access for an operand that is only read (so its
    # device copy stays valid) and write access for a result that is overwritten.
    def zero(self):
        if self._dev:
            self._hv.Assign(0.0)
        else:
            self._host_write()[:] = 0.0
        return self

    def set(self, alpha):
        """Set every entry to the scalar ``alpha``."""
        if self._dev:
            self._hv.Assign(float(alpha))
        else:
            self._host_write()[:] = alpha
        return self

    def scale(self, alpha):
        if self._dev:
            self._hv.Set(float(alpha), self._hv)
        else:
            a = self._host()
            a *= alpha
        return self

    def axpy(self, alpha, y):
        """``self += alpha * y``."""
        self._check(y)
        if self._dev:
            self._hv.Add(float(alpha), y._hv)
            return self
        b = y._host_read()
        a = self._host()
        if alpha == 1.0:
            a += b
        elif alpha == -1.0:
            a -= b
        else:
            a += alpha * b
        return self

    def aypx(self, alpha, y):
        """``self = alpha * self + y``."""
        self._check(y)
        if self._dev:
            self._hv.Set(float(alpha), self._hv)
            self._hv.Add(1.0, y._hv)
            return self
        b = y._host_read()
        a = self._host()
        a *= alpha
        a += b
        return self

    def axpby(self, alpha, beta, y):
        """``self = alpha * y + beta * self``."""
        self._check(y)
        if self._dev:
            self._hv.Set(float(beta), self._hv)
            self._hv.Add(float(alpha), y._hv)
            return self
        b = y._host_read()
        a = self._host()
        a *= beta
        a += alpha * b
        return self

    def assign(self, other):
        """Copy values from ``other`` (a ParVector or a scalar)."""
        if isinstance(other, ParVector):
            self._check(other)
            if other is self:
                return self
            if other._dev:
                self.hypre.Assign(other._hv)      # the copy is where the source is
            else:
                src = other._host_read()
                self._host_write()[:] = src
        elif self._dev and np.isscalar(other):
            self._hv.Assign(float(other))
        else:
            self._host_write()[:] = other
        return self

    def pointwise_mult(self, y):
        self._check(y)
        b = y._host_read()
        a = self._host()
        a *= b
        return self

    def inner(self, y):
        """Global Euclidean inner product.

        Reads through ``_host_read`` like every other method: reading ``_array``
        directly after a hypre matvec on a device would return a stale value.  Two
        vectors that are both with MFEM on a device are reduced there.
        """
        self._check(y)
        if self._dev and y._dev:
            loc = float(self._hv * y._hv)
        else:
            loc = float(np.dot(self._host_read(), y._host_read()))
        return allreduce(self.comm, loc, MPI.SUM)

    dot = inner

    def norm(self, norm_type="l2"):
        """Global norm; ``norm_type`` in ``{'l2', 'linf', 'l1'}``."""
        if norm_type in ("l2", 2, "NORM_2"):
            return float(np.sqrt(max(self.inner(self), 0.0)))
        if norm_type in ("linf", "inf", np.inf, "NORM_INFINITY"):
            loc = float(np.abs(self._host_read()).max()) if self.local_size else 0.0
            return allreduce_extreme(self.comm, loc, MPI.MAX)
        if norm_type in ("l1", 1, "NORM_1"):
            loc = float(np.abs(self._host_read()).sum())
            return allreduce(self.comm, loc, MPI.SUM)
        raise ValueError("unknown norm type %r" % (norm_type,))

    def sum(self):
        return allreduce(self.comm, float(self._host_read().sum()), MPI.SUM)

    def max(self):
        loc = float(self._host_read().max()) if self.local_size else -np.inf
        return allreduce_extreme(self.comm, loc, MPI.MAX)

    def min(self):
        loc = float(self._host_read().min()) if self.local_size else np.inf
        return allreduce_extreme(self.comm, loc, MPI.MIN)

    # ------------------------------------------------------------- operators
    def __iadd__(self, other):
        if isinstance(other, ParVector):
            return self.axpy(1.0, other)
        a = self._host()
        a += other
        return self

    def __isub__(self, other):
        if isinstance(other, ParVector):
            return self.axpy(-1.0, other)
        a = self._host()
        a -= other
        return self

    def __imul__(self, alpha):
        return self.scale(alpha)

    def __add__(self, other):
        return self.copy().__iadd__(other)

    def __sub__(self, other):
        return self.copy().__isub__(other)

    def __mul__(self, alpha):
        return self.copy().scale(alpha)

    __rmul__ = __mul__

    def __neg__(self):
        return self.copy().scale(-1.0)

    def _check(self, y):
        if not isinstance(y, ParVector):
            raise TypeError("expected ParVector, got %s" % type(y).__name__)
        if y.local_size != self.local_size:
            raise ValueError(
                "incompatible local sizes %d vs %d" % (self.local_size, y.local_size)
            )

    def __repr__(self):
        return "ParVector(local=%d, global=%d)" % (self.local_size, self.global_size)

    # ------------------------------------------------------------------- misc
    def gather_to_zero(self):
        """Gather the whole vector onto rank 0 as a numpy array (``None`` elsewhere)."""
        parts = self.comm.gather(self._host_read(), root=0)
        if self.comm.rank == 0:
            return np.concatenate(parts)
        return None

    def allgather(self, out=None):
        """The whole vector as a numpy array on **every** rank.

        Uses ``Allgatherv`` with the layout's own counts, so it is one collective
        with no Python-level concatenation.  This sits inside the per-solve path
        of :class:`~hippymfem.algorithms.directSolvers.ReplicatedLUSolver`.
        """
        n = self.global_size
        if out is None:
            out = np.empty(n, dtype=np.float64)
        off = self.layout.offsets
        counts = np.diff(off).astype("i")
        self.comm.Allgatherv(
            [np.ascontiguousarray(self._host_read()), MPI.DOUBLE],
            [out, counts, off[:-1].astype("i"), MPI.DOUBLE])
        return out

    def scatter_from_zero(self, full):
        """Inverse of :meth:`gather_to_zero`; ``full`` is read on rank 0 only."""
        full = self.comm.bcast(full if self.comm.rank == 0 else None, root=0)
        lo, hi = self.owner_range
        self._host_write()[:] = np.asarray(full, dtype=np.float64)[lo:hi]
        return self


def device_active():
    """Whether MFEM is *currently* configured on a GPU, not merely built for one.

    A PyMFEM built for a GPU keeps everything on the host until a GPU
    ``mfem.Device`` is constructed, and until then none of the synchronization below
    is needed.  ``Device::IsEnabled()`` answers this cheaply enough for the vector
    access path.
    """
    try:
        return bool(mfem.Device.IsEnabled())
    except Exception:
        return False


def host_sync(obj):
    """Make an MFEM object's data valid on the host before it is read as numpy.

    When MFEM is configured on a device, an ``mfem::Vector`` may hold its current
    values only in device memory, and ``GetDataArray()`` silently hands back the
    *host* pointer regardless.  Reading it gives stale or zero data rather than an
    error, and the failure surfaces far from the cause (a singular matrix, say).

    ``HostRead`` performs the copy and marks the host copy valid; a ``SparseMatrix``
    keeps its three arrays separately and needs all three.  On a host-only build this
    returns immediately.
    """
    if obj is None or not device_active():
        return obj
    return _sync(obj, ("HostRead",),
                 ("HostReadI", "HostReadJ", "HostReadData"))


def host_readwrite(obj):
    """Make an MFEM object's data valid on the host **and** invalidate the device copy.

    Use this when the host side is about to *write*: marking the data
    host-read-only would let a later device operation read the pre-write values.
    :class:`ParVector` goes through this, because its numpy array and its
    ``HypreParVector`` alias the same memory and either side may write.
    """
    if obj is None or not device_active():
        return obj
    return _sync(obj, ("HostReadWrite",),
                 ("HostReadWriteI", "HostReadWriteJ", "HostReadWriteData"))


def host_write(obj):
    """Give the host write access to an MFEM object's data **without** copying it
    from the device: for a caller that overwrites every entry.  The device copy is
    invalidated, as with :func:`host_readwrite`."""
    if obj is None or not device_active():
        return obj
    return _sync(obj, ("HostWrite",),
                 ("HostWriteI", "HostWriteJ", "HostWriteData"))


def _sync(obj, single, triple):
    for name in single:
        fn = getattr(obj, name, None)
        if fn is not None:
            _call_sync(fn, obj, name)
            return obj
    for name in triple:
        fn = getattr(obj, name, None)
        if fn is not None:
            _call_sync(fn, obj, name)
    return obj


def _call_sync(fn, obj, name):
    """Run one synchronization call; if it fails, warn and re-raise.

    Swallowing the exception would turn a failed copy into silently stale data, the
    failure mode this module exists to prevent.
    """
    try:
        fn()
    except Exception as exc:
        import warnings

        warnings.warn("%s.%s() failed during host/device synchronization: %s"
                      % (type(obj).__name__, name, exc), RuntimeWarning, stacklevel=4)
        raise


def to_numpy(v, copy=True):
    """Local data of an MFEM ``Vector`` as a numpy array.

    ``mfem.Vector.GetDataArray()`` returns a view that does **not** hold a
    Python reference to the vector that owns the memory.  So

    .. code-block:: python

        form.ParallelAssemble().GetDataArray().sum()    # WRONG

    reads freed memory: nothing keeps the temporary ``HypreParVector`` alive
    past ``GetDataArray()``.  The symptom is a plausible but slightly wrong
    number that changes from run to run, not a crash.  Always go through this
    helper, which copies while the owner is still referenced by its argument.
    """
    host_sync(v)
    a = v.GetDataArray()
    return np.array(a, dtype=np.float64, copy=True) if copy else a


def _fes_comm(fes):
    """MPI communicator of a ``ParFiniteElementSpace`` (falls back to COMM_WORLD)."""
    mesh = fes.GetParMesh() if hasattr(fes, "GetParMesh") else None
    for obj in (fes, mesh):
        if obj is None:
            continue
        get = getattr(obj, "GetComm", None)
        if get is None:
            continue
        try:
            c = get()
        except Exception:
            continue
        if isinstance(c, MPI.Comm):
            return c
    return MPI.COMM_WORLD


def as_parvector(x, comm=None):
    """Coerce ``x`` (ParVector, numpy array, or mfem.Vector) to a ParVector."""
    if isinstance(x, ParVector):
        return x
    if comm is None:
        comm = MPI.COMM_WORLD
    if isinstance(x, np.ndarray):
        return ParVector.from_array(comm, x.copy())
    if isinstance(x, mfem.Vector):
        return ParVector.from_array(comm, np.array(x.GetDataArray()))
    raise TypeError("cannot interpret %s as a ParVector" % type(x).__name__)
