# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
r"""The Newton systems of the ice sheet solved without their matrices, for meshes of a
billion unknowns.

The Jacobian ``K = [[A, B^T], [B, 0]]`` is never assembled: a product with it is one pass of
the library's element kernels over the mesh (a forward tangent through the residual), on the
rank's GPU.  FGMRES is preconditioned by the block lower triangular
``[[\hat A, 0], [B, -\hat S]]^{-1}``, both parts made for ice that is thin:

* the nodes of a mesh of columns stand in vertical lines, and the strong coupling of thin
  ice is along them.  ``\hat A^{-1}`` is a two-level method: an exact solve on every
  *column of nodes* (the blocks ``D`` of ``A`` that couple the unknowns of one line: block
  tridiagonal, factorized for all the columns of a rank at once), then the problem
  *collapsed over the depth* (velocities that do not change along a column: a 2D problem
  with three unknowns a column, solved by preconditioned conjugate gradients), then the
  columns again;
* ``\hat S`` is the Schur complement of the columns, ``B D^{-1} B^T``, which is what goes
  with that ``\hat A``: the pressure mass over the viscosity, the usual choice, holds modes
  that live in a column near the bed and its neighbours up to a few hundred times too
  stiff, and the count of Krylov iterations then grows with the mesh.  ``B D^{-1} B^T``
  couples columns of pressure nodes up to two cells apart; its blocks are found by probing
  (products with vectors that are one on a level of every fifth column each way), and it is
  inverted on every patch of 3 x 3 columns, the centre column kept (restricted additive
  Schwarz).

Everything a rank holds is on its GPU in two layouts, ``(columns, levels, 3)`` for the
velocity and ``(columns, levels)`` for the pressure, the columns it owns first; the columns
of other ranks that its elements touch are exchanged through the host (they are the rims of
the rank's patch of the footprint, a megabyte).

Needs ``cupy`` beside the library.  The mesh has to be cut into whole columns
(``IceSheet(partition="columns")``).
"""
import os
import time

import numpy as np
import jax
import jax.numpy as jnp
import mfem.par as mfem
from mpi4py import MPI

import hippymfem as hm
from hippymfem.common.linalg import scipy_to_hypre, take_ownership
from hippymfem.common.parvector import ParVector, allreduce
from hippymfem.fem.kernel import _chunk_slices, device

U, P, M, B, V, Q = range(6)


def _private_kernel_cache(comm):
    """A folder of this rank's own for the kernels CuPy compiles, seeded from the shared one.

    CuPy compiles a kernel at its first use and keeps it in a folder, by default one in the
    home directory.  Sixty ranks that write the same new kernel there at once fail on a
    network file system (a stale file handle).  Returns the two folders, or None on one rank."""
    import shutil
    import tempfile

    if comm.size == 1:
        return None
    shared = os.environ.get("CUPY_CACHE_DIR", os.path.expanduser("~/.cupy/kernel_cache"))
    mine = os.path.join(tempfile.gettempdir(), "cupy_kernels_%s_%s_%04d"
                        % (os.environ.get("USER", "u"), os.environ.get("SLURM_JOB_ID", str(os.getppid())), comm.rank))
    if not os.path.isdir(mine):
        if os.path.isdir(shared):
            shutil.copytree(shared, mine, dirs_exist_ok=True)
        os.makedirs(mine, exist_ok=True)
    os.environ["CUPY_CACHE_DIR"] = mine
    return shared, mine


def _return_kernels(comm, folders):
    """What the first and the last rank compiled goes to the shared folder (one writer at a
    time), so that the next job starts with it: the first rank has no columns of other
    ranks, the last one has."""
    import shutil

    if folders is None:
        return
    shared, mine = folders
    for writer in (0, comm.size - 1):
        if comm.rank == writer:
            os.makedirs(shared, exist_ok=True)
            for f in os.listdir(mine):
                dst = os.path.join(shared, f)
                if not os.path.exists(dst) and os.path.isfile(os.path.join(mine, f)):
                    shutil.copyfile(os.path.join(mine, f), dst + ".part%d" % os.getpid())
                    os.replace(dst + ".part%d" % os.getpid(), dst)
        comm.Barrier()


def _jax(a):
    """A CuPy array as a JAX array on the same memory."""
    return jnp.from_dlpack(a)


_LINCOMB = {}


def _lincomb(c, M):
    """``c @ M`` for the rows of ``M`` (``(k, n)``): CuPy's product everywhere but on AMD cards, where it is one
    thread an entry.  hipBLAS's gemv (CuPy's ``c @ M`` under HIP) gave every entry wrong on an MI355X once the rows
    held more than 4 GiB with an odd length (36 900 001 x 20 doubles; Lux, 2026-11-20).  On CUDA the product is the
    one it always was, bit for bit.  NumPy arrays go to ``@``."""
    if isinstance(M, np.ndarray):
        return np.asarray(c) @ M
    import cupy as cp

    if not cp.cuda.runtime.is_hip:
        return cp.asarray(c) @ M
    M = cp.ascontiguousarray(M)
    k, n = M.shape
    c = cp.asarray(c, dtype=M.dtype).reshape(k)
    if M.dtype not in _LINCOMB:
        _LINCOMB[M.dtype] = cp.ElementwiseKernel(
            "raw T c, raw T M, int32 k, int64 n", "T y",
            "T s = 0; for (int j = 0; j < k; ++j) s += c[j] * M[(long long)j * n + i]; y = s;",
            "lincomb_rows")
    y = cp.empty(n, dtype=M.dtype)
    _LINCOMB[M.dtype](c, M, np.int32(k), np.int64(n), y)
    return y


def _rows(A, M):
    """``A @ M`` for a few rows ``A`` (``(p, k)``, or one ``(k,)``) and the rows of ``M`` (``(k, n)``): CuPy's product
    but on AMD cards, where it is one :func:`_lincomb` a row of ``A``.  hipBLAS's gemm is wrong there as its gemv is:
    (4 x 17) @ (17 x 36 900 001) gave entries off by 12 on an MI355X, while 17 x 36 900 000 and 31 x 27 000 001 were
    right (Lux, 2026-11-29, jobs/blastest); GCRO-DR's restarts take these products, and its residual then grew."""
    if isinstance(M, np.ndarray):
        return np.asarray(A) @ M
    import cupy as cp

    if not cp.cuda.runtime.is_hip:
        return cp.asarray(A) @ M
    A = cp.asnumpy(A) if isinstance(A, cp.ndarray) else np.asarray(A)
    if A.ndim == 1:
        return _lincomb(A, M)
    if A.shape[0] == 0:
        return cp.empty((0, M.shape[1]), dtype=M.dtype)
    return cp.stack([_lincomb(a, M) for a in A])


@jax.jit
def _scatter(y, idx, vals):
    return y.at[idx.reshape(-1)].add(vals.reshape(-1))


#: The solver on CPUs alone (``HM_CPU=1``): NumPy in CuPy's place (:mod:`hostcupy`), with JAX's kernels on the CPU
#: (``HIPPYMFEM_DEVICE=cpu``) and hypre on the host.
HOST = os.environ.get("HM_CPU", "0") not in ("", "0")


def _array_module():
    """CuPy, or on CPUs alone (:data:`HOST`) the module that gives NumPy CuPy's interface."""
    if HOST:
        import hostcupy

        return hostcupy
    import cupy

    return cupy


def _scatter_add(cp, a, idx, v):
    """``a[idx] += v`` with repeated indices added up, on the card or the host."""
    if getattr(cp, "IS_HOST", False):
        cp.scatter_add(a, idx, v)
    else:
        import cupyx

        cupyx.scatter_add(a, idx, v)


#: How the columns' rims travel between ranks (``HM_EXCHANGE``): "host", every neighbour's rim through host memory
#: on its own (a gather, a copy down and one up, a scatter each); "packed", all neighbours at once through pinned
#: host memory (one gather, one copy each way, one scatter); "mpi", MPI on the cards' own memory (a CUDA-aware MPI);
#: "nccl", NCCL's point-to-point calls.  The last two never leave the card where the libraries can avoid it.
EXCHANGE = os.environ.get("HM_EXCHANGE", "host").lower()
_NCCL = {}
#: The preconditioner's products with the Jacobian in single precision (``HM_PREC_F32=1``,
#: :meth:`ColumnStokes._low`); the outer Krylov method's stay in double precision.
PREC_F32 = os.environ.get("HM_PREC_F32", "0") not in ("", "0")
#: With :data:`PREC_F32`, the residuals handed to the coarse corrections in single precision too (the default); ``HM_PREC_F32_COARSE=0``
#: keeps them in double (:meth:`ColumnStokes._coarse_residual`).
F32_COARSE = os.environ.get("HM_PREC_F32_COARSE", "1") not in ("", "0")


def _to32(z):
    """A float64 array as float32; anything else as it is."""
    return z.astype(jnp.float32) if getattr(z, "dtype", None) == jnp.float64 else z


_LOW_FN = {}


#: Each element's velocity, of the state and of the direction, less its mean before it goes to single precision
#: (``HM_PREC_F32_CENTER``, on by default).  The volume's Jacobian sees the velocity only through its gradient, so the
#: result is the same; but a fast, slowly varying velocity (the shelves: km/a, and differences of m/a between nodes)
#: keeps in single precision too few digits of the differences that make its strain rate.  Uncentred, the velocity
#: probe at 1 km took 58 iterations instead of 40 (job 14692).
CENTER_F32 = os.environ.get("HM_PREC_F32_CENTER", "1") not in ("", "0")
#: the precision of the single-precision kernels' dots and einsums (jax.default_matmul_precision): ``highest`` is real
#: float32; ``default`` lets XLA use TF32 on NVIDIA cards (the setting of the first runs, before 2026-11-29)
F32_MATMUL = os.environ.get("HM_PREC_F32_MATMUL", "highest")


def _center(v):
    """Each element's ``(ne, 3 * nd)`` component-major velocity less its mean, component by component."""
    w = v.reshape(v.shape[0], 3, -1)
    return (w - w.mean(axis=2, keepdims=True)).reshape(v.shape)


def _low_fn(fn, nvel=0):
    """The element kernel ``fn`` on its chunk's arguments in single precision: one compiled call that converts them
    and computes, so that no single-precision copy of the geometry or the state is kept (copies made once ran JAX's
    budget out at the first compile, jobs 14649 and 14652).  With :data:`CENTER_F32` the state's velocity (the first
    slot of the element dofs, the call's first argument) and the first ``nvel`` directions after it are centred first
    (:func:`_center`), in double precision."""
    key = (fn, nvel, CENTER_F32, F32_MATMUL)
    f = _LOW_FN.get(key)
    if f is None:
        # the kernel's einsums in real single precision: XLA's default for a float32 dot on an NVIDIA card is TF32,
        # whose 10-bit mantissa put the products 3.5e-4 to 5.4e-4 from double precision and tripled the iterations
        # of the 1 km Newton solve (job 14708); on AMD cards, which compute float32 as such, single precision left
        # that solve's iterations unchanged (Lux, 2026-11-29).  HM_PREC_F32_MATMUL=default restores TF32.
        if CENTER_F32:
            def g(dofs, *rest):
                dofs = (_center(dofs[0]),) + tuple(dofs[1:])
                rest = tuple(_center(r) if k < nvel else r for k, r in enumerate(rest))
                with jax.default_matmul_precision(F32_MATMUL):
                    return fn(*jax.tree_util.tree_map(_to32, (dofs,) + rest))
        else:
            def g(*s):
                with jax.default_matmul_precision(F32_MATMUL):
                    return fn(*jax.tree_util.tree_map(_to32, s))
        f = _LOW_FN[key] = jax.jit(g)
    return f


#: The set-up's element matrices of the volume in single precision (``HM_SETUP_F32=1``): the blocks of the columns
#: and the collapsed problem are the preconditioner's alone.  The boundary kernels' (the bed's penalty) stay in double.
#: DOES NOT WORK (2026-11-29): the element matrices' step took half the time (11.7 s against 22.3 s a set-up at 2 km),
#: but the column preconditioner did not converge (300 iterations, 7.7e-4 at 1e-6; job 14709, velocity not centred):
#: the collapsed problem sums each column's matrices, and their depth-constant parts nearly cancel, so the rounding
#: of single precision is most of what is left.  Kept for the record; leave it off.
SETUP_F32 = os.environ.get("HM_SETUP_F32", "0") not in ("", "0")


class _LowBlockFn:
    """A library kernel's element-matrix function in single precision (:func:`_low_fn` of its raw form), with the
    attributes :meth:`hippymfem.fem.kernel.GroupKernel.in_chunks` reads."""

    def __init__(self, fn):
        self._raw = _low_fn(getattr(fn, "_raw", fn), 0)         # (the state's velocity centred: CENTER_F32)
        self._weight = getattr(fn, "_weight", 1)

    def __call__(self, *args):
        return self._raw(*args)


def _element_matrix_chunks(kernel, i, j, loc, params, low=False):
    """``kernel.element_matrix_chunks(i, j, loc, params)``; with ``low``, the kernel in single precision on every
    chunk (the same loop, hippymfem.fem.kernel.QuadratureKernel.element_matrix_chunks, with :class:`_LowBlockFn`)."""
    if not low:
        yield from kernel.element_matrix_chunks(i, j, loc, params=params)
        return
    from hippymfem.fem.kernel import _params, _result

    pr = _params(params)
    for g, gk in enumerate(kernel.group_kernels):
        dofs = gk.gather(loc)
        fn = _LowBlockFn(gk._block_fn(i, j, None))
        for a, bnd, out in gk.in_chunks(fn, dofs, gk.mapped(streaming=True), pr):
            yield g, a, bnd, gk.tables[i].transform_dual_matrix(_result(out), gk.tables[j], elements=(a, bnd))


#: The collapsed problem's vectors kept on the card when hypre runs there (``HM_COARSE_DEVICE=1``,
#: :meth:`ColumnStokes._coarse_on_card`); otherwise they go through host memory, as always.
_COARSE_DEVICE = os.environ.get("HM_COARSE_DEVICE", "0") not in ("", "0")


def _nccl_comm(comm):
    """One NCCL communicator over the ranks of ``comm``, made once (collective the first time)."""
    key = comm.py2f() if hasattr(comm, "py2f") else id(comm)
    if key not in _NCCL:
        from cupy.cuda import nccl

        uid = nccl.get_unique_id() if comm.rank == 0 else None
        uid = comm.bcast(uid, root=0)
        _NCCL[key] = nccl.NcclCommunicator(comm.size, uid, comm.rank)
    return _NCCL[key]


class NodeColumns:
    """The nodes of a scalar Lagrange space on a mesh of whole columns, column by column.

    A rank's columns are numbered with the ones it owns first; a node's place in the layout
    ``(columns, levels)`` is ``column * L + level``, the levels from the bed up.

    Attributes
    ----------
    nco, ncl, L : the columns owned, the columns held (with those of other ranks), the levels
    place : ``(nodes,)``, the place of every local node of the space
    p2t, t2p : the true dof at every owned place, and the place of every true dof
    ix, iy : ``(ncl,)``, the columns on the lattice of the footprint (in units of ``step``)
    gcol : ``(ncl,)``, the global number of every column held
    times, settle : the seconds of the exchanges, and a wait for the card before they are read:
        the solver that takes the columns puts its own in their place (its seconds, to which
        the exchanges add theirs, and :meth:`ColumnStokes.settle`)
    """

    def __init__(self, space, comm, origin, step, cp):
        self.comm, self.cp = comm, cp
        self.times, self.settle = {"exchange": 0.0}, lambda: None
        fes = space.fes
        X = space._node_coordinates()
        nl = X.shape[0]
        nt, off = int(fes.GetTrueVSize()), int(fes.GetMyTDofOffset())
        v = space.vector()
        v.array[:] = off + np.arange(nt, dtype=np.float64)
        gid = np.rint(space.local_values(v)).astype(np.int64)
        owned = (gid >= off) & (gid < off + nt)
        if int(owned.sum()) != nt:
            raise RuntimeError("the true dofs of the space are not one local node each")
        ix = np.rint((X[:, 0] - origin[0]) / step).astype(np.int64)
        iy = np.rint((X[:, 1] - origin[1]) / step).astype(np.int64)
        if nl and max(np.abs(X[:, 0] - origin[0] - ix * step).max(), np.abs(X[:, 1] - origin[1] - iy * step).max()) > 1e-6 * step:
            raise RuntimeError("the nodes are not on the lattice of the footprint")
        key = ix * (1 << 31) + iy
        uk, first, col = np.unique(key, return_index=True, return_inverse=True)
        col = col.ravel()
        ncl = uk.size
        L = nl // max(ncl, 1)
        if nl and (nl != ncl * L or np.any(np.bincount(col, minlength=ncl) != L)):
            raise RuntimeError("the nodes of this rank do not form whole columns (cut the mesh with partition='columns')")
        order = np.lexsort((X[:, 2], col))                      # by column, from the bed up
        lev = np.empty(nl, dtype=np.int64)
        lev[order] = np.tile(np.arange(L), ncl)
        own_c = owned[order].reshape(ncl, L)
        if np.any(own_c.any(axis=1) != own_c.all(axis=1)):
            raise RuntimeError("a column of nodes is owned by two ranks")
        own_c = own_c[:, 0] if L else np.zeros(0, bool)
        nco = int(own_c.sum())
        new = np.empty(ncl, dtype=np.int64)                     # the owned columns first
        new[np.nonzero(own_c)[0]] = np.arange(nco)
        new[np.nonzero(~own_c)[0]] = nco + np.arange(ncl - nco)
        col = new[col]
        self.nl, self.nt, self.nco, self.ncl, self.L = nl, nt, nco, ncl, L
        self.place = col * L + lev
        self.ix, self.iy = np.empty(ncl, np.int64), np.empty(ncl, np.int64)
        self.ix[new], self.iy[new] = ix[first], iy[first]
        self.t2p = np.empty(nt, dtype=np.int64)
        self.t2p[gid[owned] - off] = self.place[owned]
        self.p2t = np.argsort(self.t2p)
        # the global numbers of the columns, and who sends which to whom
        c0 = comm.scan(nco) - nco
        v.array[gid[owned] - off] = c0 + col[owned]
        gl = np.rint(space.local_values(v)).astype(np.int64)
        self.gcol = np.empty(ncl, dtype=np.int64)
        self.gcol[col] = gl
        self.c0 = c0
        self.starts = np.array(comm.allgather(c0) + [comm.allreduce(nco)], dtype=np.int64)
        ghost = self.gcol[nco:]
        owner = np.searchsorted(self.starts, ghost, side="right") - 1
        want, self.recv = [None] * comm.size, {}
        for o in np.unique(owner):
            idx = np.nonzero(owner == o)[0]
            self.recv[int(o)] = cp.asarray(nco + idx)
            want[int(o)] = ghost[idx]
        got = comm.alltoall(want)
        self.send = {r: cp.asarray(g - c0) for r, g in enumerate(got) if g is not None and len(g)}
        self.t2p_g, self.p2t_g = cp.asarray(self.t2p), cp.asarray(self.p2t)

    def element_places(self, edofs, vdim=1):
        """The places of the dofs of elements (MFEM's local numbering, ordered by component)
        in the layout ``(columns, levels, vdim)``."""
        if vdim == 1:
            return self.place[edofs]
        return self.place[edofs % self.nl] * vdim + edofs // self.nl

    # ------------------------------------------------------------- exchange
    def _swap(self, a, src, dst, tag, add):
        mode = getattr(self, "exchange", EXCHANGE)
        if mode != "host":
            return self._swap_packed(a, src, dst, tag, add, mode)
        cp, comm = self.cp, self.comm
        self.settle()                         # what the card still owes is not the exchange's
        t0 = time.time()
        tail = a.shape[1:]
        # through host memory also where MPI could take the cards' own: these rims are a
        # megabyte, and with Cray MPICH's GPU support an exchange from CuPy's arrays hung now
        # and then (on 8, 256 and 1024 ranks).  Why was not found out (a guess: device memory
        # that CuPy's pool had given back and taken again at the same address)
        bufs = {r: np.empty((int(idx.size),) + tail, dtype=a.dtype) for r, idx in dst.items()}
        reqs = [comm.Irecv(b, source=r, tag=tag) for r, b in bufs.items()]
        out = [(r, cp.asnumpy(a[idx])) for r, idx in src.items()]
        reqs += [comm.Isend(b, dest=r, tag=tag) for r, b in out]
        MPI.Request.Waitall(reqs)
        for r, b in bufs.items():
            if add:
                a[dst[r]] += cp.asarray(b)
            else:
                a[dst[r]] = cp.asarray(b)
        self.settle()
        self.times["exchange"] += time.time() - t0
        return a

    def _plan(self, src, dst, tag):
        """The rims of all neighbours in one index array each way, where each neighbour's part starts, and
        whether a column is received more than once (then the received values are added with atomics)."""
        plans = self.__dict__.setdefault("_plans", {})
        if tag not in plans:
            cp = self.cp
            sr, dr = sorted(src), sorted(dst)
            si = cp.concatenate([src[r] for r in sr]) if sr else cp.zeros(0, cp.int64)
            di = cp.concatenate([dst[r] for r in dr]) if dr else cp.zeros(0, cp.int64)
            so = np.cumsum([0] + [int(src[r].size) for r in sr])
            do = np.cumsum([0] + [int(dst[r].size) for r in dr])
            dup = bool(di.size) and int(cp.unique(di).size) != int(di.size)
            plans[tag] = (sr, si, so, dr, di, do, dup)
        return plans[tag]

    def _pinned(self, key, shape, dtype):
        """A host array in pinned memory, kept for the next exchange of the same shape."""
        bufs = self.__dict__.setdefault("_bufs", {})
        k = (key, tuple(shape), np.dtype(dtype).str)
        if k not in bufs:
            n = int(np.prod(shape)) * np.dtype(dtype).itemsize
            mem = self.cp.cuda.alloc_pinned_memory(max(n, 8))
            bufs[k] = (mem, np.frombuffer(mem, dtype, int(np.prod(shape))).reshape(shape))
        return bufs[k][1]

    def _swap_packed(self, a, src, dst, tag, add, mode):
        """:meth:`_swap` with all neighbours at once: through pinned host memory ("packed"), or on the cards'
        own memory by a CUDA-aware MPI ("mpi") or by NCCL ("nccl")."""
        cp, comm = self.cp, self.comm
        self.settle()
        t0 = time.time()
        sr, si, so, dr, di, do, dup = self._plan(src, dst, tag)
        tail = a.shape[1:]
        if mode == "nccl" and a.dtype not in (np.float64, np.float32):
            mode = "packed"
        if mode == "packed":
            sbuf = self._pinned(("s", tag), (int(so[-1]),) + tail, a.dtype)
            rbuf = self._pinned(("r", tag), (int(do[-1]),) + tail, a.dtype)
            reqs = [comm.Irecv(rbuf[do[k]:do[k + 1]], source=r, tag=tag) for k, r in enumerate(dr)]
            if si.size:
                a[si].get(out=sbuf)                       # one gather, one copy down (waits for it)
            reqs += [comm.Isend(sbuf[so[k]:so[k + 1]], dest=r, tag=tag) for k, r in enumerate(sr)]
            MPI.Request.Waitall(reqs)
            got = cp.asarray(rbuf) if di.size else None   # one copy up
        else:
            sbuf = a[si] if si.size else cp.empty((0,) + tail, a.dtype)
            rbuf = cp.empty((int(do[-1]),) + tail, a.dtype)
            if mode == "mpi":
                cp.cuda.get_current_stream().synchronize()     # the gather is done before MPI reads it
                reqs = [comm.Irecv(rbuf[do[k]:do[k + 1]], source=r, tag=tag) for k, r in enumerate(dr)]
                reqs += [comm.Isend(sbuf[so[k]:so[k + 1]], dest=r, tag=tag) for k, r in enumerate(sr)]
                MPI.Request.Waitall(reqs)
            else:
                from cupy.cuda import nccl

                nc = _nccl_comm(comm)
                kind = nccl.NCCL_FLOAT64 if a.dtype == np.float64 else nccl.NCCL_FLOAT32
                width = int(np.prod(tail)) if tail else 1
                st = cp.cuda.get_current_stream().ptr
                nccl.groupStart()
                for k, r in enumerate(sr):
                    nc.send(sbuf[so[k]:so[k + 1]].data.ptr, int(so[k + 1] - so[k]) * width, kind, r, st)
                for k, r in enumerate(dr):
                    nc.recv(rbuf[do[k]:do[k + 1]].data.ptr, int(do[k + 1] - do[k]) * width, kind, r, st)
                nccl.groupEnd()
            got = rbuf if di.size else None
        if got is not None:
            if not add:
                a[di] = got
            elif dup:

                _scatter_add(self.cp, a, di, got)
            else:
                a[di] += got
        self.settle()
        self.times["exchange"] += time.time() - t0
        return a

    def fill(self, a):
        """The columns of other ranks in ``a`` (first axis: the columns held) from their owners."""
        return self._swap(a, self.send, self.recv, 71, False)

    def reduce(self, a):
        """What this rank's elements gave to the columns of other ranks, added at their owners."""
        return self._swap(a, self.recv, self.send, 72, True)


class ColumnBlocks:
    """The blocks of a symmetric matrix on columns of nodes, block tridiagonal in pairs of
    levels (a level of second-order nodes couples with the two on either side), factorized
    and solved for all the columns at once.

    ``band[c, i, d]`` is the ``3 x 3`` block between levels ``i`` and ``i + d - 2`` of column ``c``.
    """

    def __init__(self, band, cp):
        self.cp = cp
        nc, L = band.shape[:2]
        nb = (L + 1) // 2
        self.nc, self.L, self.nb = nc, L, nb
        diag = cp.zeros((nc, nb, 6, 6))
        low = cp.zeros((nc, max(nb - 1, 0), 6, 6))
        if 2 * nb > L:
            diag[:, -1, 3:, 3:] = cp.eye(3)                     # the level that is not there
        for s in range(2):
            for t in range(2):
                blk = band[:, s::2, t - s + 2]
                diag[:, :blk.shape[1], 3 * s:3 * s + 3, 3 * t:3 * t + 3] = blk
                if t >= s:
                    blk = band[:, 2 + s::2, t - s]
                    low[:, :blk.shape[1], 3 * s:3 * s + 3, 3 * t:3 * t + 3] = blk
        self.low = low
        self.sinv = cp.empty_like(diag)
        self.g = cp.empty_like(low)
        self.sinv[:, 0] = cp.linalg.inv(diag[:, 0])
        for k in range(1, nb):
            self.g[:, k - 1] = low[:, k - 1] @ self.sinv[:, k - 1]
            self.sinv[:, k] = cp.linalg.inv(diag[:, k] - self.g[:, k - 1] @ low[:, k - 1].transpose(0, 2, 1))

    def solve(self, r):
        """``D^{-1} r`` for ``r`` of shape ``(columns, L, 3)``, or ``(columns, L, 3, k)`` for
        ``k`` right-hand sides at once."""
        cp, nb, L = self.cp, self.nb, self.L
        tail = r.shape[3:]
        y = cp.zeros((self.nc, 2 * nb, 3) + tail)
        y[:, :L] = r
        y = y.reshape((self.nc, nb, 6) + (tail or (1,)))
        for k in range(1, nb):
            y[:, k] -= self.g[:, k - 1] @ y[:, k - 1]
        y[:, nb - 1] = self.sinv[:, nb - 1] @ y[:, nb - 1]
        for k in range(nb - 2, -1, -1):
            y[:, k] = self.sinv[:, k] @ (y[:, k] - self.low[:, k].transpose(0, 2, 1) @ y[:, k + 1])
        return y.reshape((self.nc, 2 * nb, 3) + tail)[:, :L]


def _kernels(gk, volume):
    """The passes over one group of elements, compiled: the Jacobian's blocks applied to
    directions (forward tangents through the residual, which is the gradient of the density
    in the test functions)."""
    R = gk._functional()

    def grad_v(d, tabs, geo, params):
        return jax.grad(lambda v: R((d[U], d[P], d[M], d[B], v, d[Q]), tabs, geo, params))(d[V])

    def grad_q(d, tabs, geo, params):
        return jax.grad(lambda q: R((d[U], d[P], d[M], d[B], d[V], q), tabs, geo, params))(d[Q])

    def swap(d, u=None, p=None):
        return (d[U] if u is None else u, d[P] if p is None else p) + tuple(d[2:])

    def stokes(d, du, dp, tabs, geo, params):
        return jax.jvp(lambda u, p: (grad_v(swap(d, u, p), tabs, geo, params), grad_q(swap(d, u, p), tabs, geo, params)),
                       (d[U], d[P]), (du, dp))[1]

    def velocity(d, du, tabs, geo, params):
        return jax.jvp(lambda u: grad_v(swap(d, u), tabs, geo, params), (d[U],), (du,))[1]

    def div(d, du, tabs, geo, params):
        return jax.jvp(lambda u: grad_q(swap(d, u), tabs, geo, params), (d[U],), (du,))[1]

    def grad(d, dp, tabs, geo, params):
        return jax.jvp(lambda p: grad_v(swap(d, p=p), tabs, geo, params), (d[P],), (dp,))[1]

    def make(f, nlead):
        return jax.jit(jax.vmap(f, in_axes=gk._axes(nlead))), gk._axes(nlead)

    out = {"velocity": make(velocity, 2)}
    if volume:
        out.update(stokes=make(stokes, 3), div=make(div, 2), grad=make(grad, 2))
    return out


# matrices that HM_CHECK_DIAG_FIRST has printed in this run (ColumnStokes._diag_first)
_DIAG_CHECKS = [0]


def _amg_options(amg, comm, extra=""):
    """``HM_COLLAPSED_AMG="coarsen=10,relax=16"``: BoomerAMG settings of the collapsed problem over those of
    ``_collapsed`` (a test of hypre on the cards, where MFEM's defaults are PMIS and l1-Jacobi on every level against
    HMIS and l1-Gauss-Seidel on the host; 2026-11-27).  Keys: coarsen, relax, interp, theta, agg, sweeps.  ``extra``
    (the finest level's ``amg_extra``, from ``HM_COLLAPSED_AMG_FINE`` in scale.py) comes after, and wins."""
    spec = ",".join(t for t in (os.environ.get("HM_COLLAPSED_AMG", "").strip(), (extra or "").strip()) if t)
    if not spec:
        return
    for item in spec.split(","):
        k, v = (t.strip() for t in item.split("="))
        if k == "coarsen":
            amg.SetCoarsening(int(v))
        elif k == "relax":
            amg.SetRelaxType(int(v))
        elif k == "interp":
            amg.SetInterpolation(int(v))
        elif k == "theta":
            amg.SetStrengthThresh(float(v))
        elif k == "agg":
            amg.SetAggressiveCoarsening(int(v))
        elif k == "sweeps":
            amg.SetCycleNumSweeps(int(v), int(v))
        else:
            raise ValueError("HM_COLLAPSED_AMG: unknown key %r" % k)
    told = _amg_options.__dict__.setdefault("told", set())
    if comm.rank == 0 and spec not in told:
        told.add(spec)
        print("      collapsed problem's BoomerAMG: %s over the defaults" % spec, flush=True)


class ColumnStokes:
    """FGMRES on the Newton system of an :class:`stokes.IceSheet`, matrix-free (see the
    module).  The problem's ``solver``: ``factorize`` takes the state the system is
    linearized at, not a matrix.

    Parameters
    ----------
    rtol, maxit, restart : of FGMRES
    damping : of the solves on the columns in the velocity's two-level method (one sweep); less
        where their largest eigenvalue on the velocity block asks for it (``damping_now``)
    sweeps, smooth_range : Chebyshev steps of the solves on the columns before and after the
        collapsed problem, and the part of the spectrum they take down (see ``smooth``)
    patch_bytes : device memory for the patches of the Schur complement inverted at a time
    probe_bytes : device memory for the products that probe the Schur complement taken at a
        time (the levels of a colour go through the element matrices of ``B`` together)
    schur_every : the patches are made anew at every ``schur_every``-th linearization point
        (they change with the viscosity, slowly once Newton's method is converging)
    coarse_rtol, coarse_maxit : of the conjugate gradients on the collapsed problem
    coarse, coarse_fill : their preconditioner, "ilu" (every rank's part factorized
        incompletely, with this level of fill) or "amg"
    augment : the corrections of the last ``augment`` cycles are search directions of the next
        (LGMRES; 0: restarted FGMRES as it is)
    deflate : flexible GCRO with deflated restarting, keeping this many harmonic Ritz vectors of the smallest
        harmonic Ritz values between the cycles of a solve (``_fgcrodr``; 0: FGMRES; a solve that needs no restart
        is FGMRES's)
    deflate_recycle : and between solves, the space renewed at the end of each (GCRO-DR's recycling; at 10 km the
        vectors of the short, loose solves of a Newton iteration made the next solves slower: 463 FGMRES iterations
        in a forward solve against 344 without)
    coarse_frame : "bed": on the columns whose own block of the collapsed problem is the
        penalty on the normal velocity (the grounded ones), the collapsed problem on the two
        velocities along the bed alone (``_bed_frame``); "xyz": on u, v and w
    chunk : elements in one launch of a pass
    forcing, rtol_loose : in a Newton solve, the tolerance of the linear solves chosen step by
        step between ``rtol_loose`` and ``rtol`` (the adjoint and incremental solves use ``rtol``)
    wait : the timers of the parts (``times``) are read once the card has done what it was
        given (a measurement: a call returns before the card has finished, and its seconds
        would be counted with the part that waits for it next)
    """

    matrix_free = True

    def __init__(self, problem, rtol=1e-6, maxit=300, restart=40, damping=0.6, sweeps=1, smooth_range=30.0, patch_bytes=2e9, schur_every=1,
                 coarse_rtol=1e-2, coarse_maxit=20, coarse="ilu", coarse_fill=1, coarse_krylov="cg", chunk=65536, verbose=None,
                 forcing=False, rtol_loose=1e-2, probe_bytes=4e9, wait=False, coarse_frame="xyz", augment=0, deflate=0,
                 deflate_recycle=False, setup_every=1, reuse_rate=0.5, reuse_drift=0.02, collapsed=True):
        #: whether ``factorize`` makes the collapsed problem and its multigrid (False: a level of
        #: ``multilevel.TwoLevelStokes`` above the coarsest, whose preconditioner does not use it)
        self.use_collapsed = bool(collapsed)
        self._kernel_folders = _private_kernel_cache(problem.comm)
        cp = _array_module()

        # CuPy takes the first card it sees and the kernels the one of the rank's place on its
        # node: on a rank that sees several, the arrays the two hand each other are on two cards
        if not allreduce(problem.comm, bool(_jax(cp.zeros(1)).device == device()), MPI.LAND):
            raise RuntimeError("CuPy and the element kernels are not on one GPU on every rank (here CuPy on GPU %d, the "
                               "kernels on %s): a rank has to see one GPU only (srun --gpus-per-task=1 --gpu-bind=closest, "
                               "or mpirun through tools/mpirun_pinned.sh)" % (cp.cuda.Device().id, device()))
        t0 = time.time()
        self.cp = cp
        pb = self.pb = problem
        comm = self.comm = pb.comm
        self.rtol, self.maxit, self.restart = rtol, maxit, restart
        #: in a Newton solve: the tolerance of every linear solve between ``rtol_loose`` and
        #: ``rtol`` as the residual's fall allows (set by ``IceSheet._newton``)
        self.forcing, self.rtol_tight, self.rtol_loose = bool(forcing), rtol, max(rtol_loose, rtol)
        #: a ``time.time()`` value after which a solve returns what it has (a job's limit)
        self.deadline, self.timed_out = None, False
        self.damping, self.sweeps, self.smooth_range = damping, int(sweeps), float(smooth_range)
        self._power, self.lmax = None, None
        self.coarse_rtol, self.coarse_maxit = coarse_rtol, coarse_maxit
        self.coarse_solver, self.coarse_fill = coarse, int(coarse_fill)
        #: the Krylov method of the collapsed problem on several ranks ("none": ``coarse_maxit`` cycles
        #: of its preconditioner, a linear operator): conjugate gradients, or GMRES,
        #: which an incomplete factorization that is not positive definite does not break (with the
        #: shelves on a 5 km mesh the conjugate gradients stopped after one iteration, a correction
        #: of no use, and FGMRES made no headway in 300 iterations)
        self.coarse_krylov = coarse_krylov
        if coarse_frame not in ("xyz", "bed"):
            raise ValueError("coarse_frame is 'xyz' or 'bed'")
        self.coarse_frame, self._frame = coarse_frame, None
        #: the corrections of this many cycles before are among the directions of a cycle (its last
        #: ones), as in LGMRES: what a restart forgets of the few modes that the preconditioner
        #: leaves (at 2 km, eight eigenvalues below 0.3, the smallest 0.007) comes back with them
        self.augment = int(augment)
        #: flexible GCRO with deflated restarting (``_fgcrodr``): the vectors kept between cycles, and between the
        #: solves of a Newton iteration (``_defl_U`` where the solution lives, ``_defl_Ut`` the same combinations of
        #: the Arnoldi vectors, where the residual lives; their images taken again with the new operator)
        self.deflate, self.deflate_recycle = int(deflate), bool(deflate_recycle)
        self._defl_U = self._defl_Ut = None
        self.chunk = int(chunk)
        self.verbose = pb.verbose if verbose is None else (verbose and comm.rank == 0)
        self.iterations, self.coarse_its, self.probes = [], [], 0
        #: the residual each solve reached, relative to its right-hand side's (or, after a kept preconditioner
        #: was made anew within the solve, to the residual it continued from)
        self.reached = []
        self.block_dtype, self.patch_bytes, self.probe_bytes = cp.float32, float(patch_bytes), float(probe_bytes)
        self._rowdot = cp.ReductionKernel("T x, T y", "T z", "x * y", "a + b", "z = a", "0", "rowdot")
        self.Be, self.pmid, self.factorizations, self.schur_every = None, None, 0, max(1, int(schur_every))
        #: the preconditioner kept for up to ``setup_every`` linearization points of one stage (1: made anew at every
        #: one, as before 2026-11-24): only while the velocity has moved by at most ``reuse_drift`` (relative, l2)
        #: since the set-up and the last solve's fall per iteration, log(rel) / its, was at least ``reuse_rate`` of
        #: the first's after the set-up (``_may_reuse``).  A solve with a kept preconditioner stops
        #: at twice the first's iterations and 10 more; if it has not converged by then, the preconditioner is made
        #: anew at the same point and the solve goes on from where it stopped (``solve``).  The Jacobian itself is
        #: always the current point's: only the columns' blocks, the collapsed problem's multigrid and the Schur
        #: patches are kept.  (At 10 km from rest, keeping it after any converged solve sent two solves of the
        #: continuation's early steps, where the residual falls 3 to 150 times a step, to the cap of 300.)
        self.setup_every, self.reuse_rate, self.reuse_drift = max(1, int(setup_every)), float(reuse_rate), float(reuse_drift)
        self._u_build, self._drift = None, None
        self.rates, self.reused, self.reuse_fallbacks, self.columns = [], 0, 0, None
        self._since_build, self._ref, self._built_eps2, self._bnorms = None, None, None, []
        self._stash, self._reused_now, self._force_build = None, False, False
        #: a coarse space of the preconditioner (``set_coarse_modes``)
        self._modes = self._AZ = self._Einv = None
        self.times = {"setup": 0.0, "solve": 0.0, "blocks": 0.0, "collapsed": 0.0, "probe": 0.0,
                      "passes": 0.0, "coarse": 0.0, "schur": 0.0, "columns": 0.0, "exchange": 0.0,
                      "orthogonalization": 0.0}
        #: with ``wait``: the most that CuPy's pool held at the end of a set-up, bytes
        self.wait, self.pool_peak = bool(wait), 0
        if pb.Vv.fes.GetOrdering() != mfem.Ordering.byNODES:
            raise NotImplementedError("the velocity's dofs have to be ordered by component")
        g = pb.columns.grid
        step = g.h / 2 ** pb.refine
        origin = (float(g.xn[0]), float(g.yn[0]))
        self.Vq = hm.FunctionSpace.H1(pb.mesh, pb.order)
        self.cu = NodeColumns(self.Vq, comm, origin, step / pb.order, cp)
        self.cq = NodeColumns(pb.Vs, comm, origin, step, cp)
        cu, cq = self.cu, self.cq
        # their exchanges are timed with the solver's parts, and wait for the card as these do
        cu.times = cq.times = self.times
        cu.settle = cq.settle = self.settle
        self.nu, self.npr = cu.nco * cu.L * 3, cq.nco * cq.L
        if self.nu != pb.nv or self.npr != pb.np:
            raise RuntimeError("the columns do not hold the problem's unknowns")
        if len(pb.kernel.group_kernels) != 1:
            raise NotImplementedError("one kind of element")
        self.gk = pb.kernel.group_kernels[0]
        self.ne = int(self.gk.group.ne)
        self.k = _kernels(self.gk, True)
        tu, tp = self.gk.tables[U], self.gk.tables[P]
        self.nd = tu.nd
        self.eu = jnp.asarray(cu.element_places(tu.edofs, 3).astype(np.int32))
        self.ep = jnp.asarray(cq.element_places(tp.edofs).astype(np.int32))
        # the bed and the land margins, and the shelves' base: faces, with the dofs of the element
        # behind each, kernel after kernel (pb.state_boundaries)
        self.bkernels = [bk for _, bk in getattr(pb, "state_boundaries", [(None, pb.base_kernel)])]
        self.bgk, self.bslot = [], {}
        for ki, K in enumerate(self.bkernels):
            for g_, gk in enumerate(K.group_kernels):
                if int(gk.group.ne):
                    self.bslot[(ki, g_)] = len(self.bgk)
                    self.bgk.append(gk)
        self.bk = [_kernels(gk, False) for gk in self.bgk]
        self.beu = [jnp.asarray(cu.element_places(gk.tables[U].edofs, 3).astype(np.int32)) for gk in self.bgk]
        self._structure(tu.edofs, [gk.tables[U].edofs for gk in self.bgk])
        self._check_layout()
        # the columns that float: no friction holds their horizontal motion, and their blocks
        # would be singular in it (the motion that does not change along the column, which is
        # the collapsed problem's).  The blocks of the preconditioner get a shift on the
        # horizontal velocity of their lowest node instead, ``float_shift`` of its diagonal
        self.float_cols = None
        if getattr(pb, "has_shelves", False):
            xy = np.column_stack((origin[0] + step / pb.order * cu.ix[:cu.nco], origin[1] + step / pb.order * cu.iy[:cu.nco]))
            self.float_cols = cp.asarray(pb.floating_points(xy))
        self.float_shift = 0.5
        self.t_init = time.time() - t0
        self.times["setup"] += self.t_init

    def settle(self):
        """With ``wait``: until the card has done all it was given, so that the timer read next
        holds the seconds of its own part."""
        if self.wait:
            self.cp.cuda.Device().synchronize()

    # ------------------------------------------------------------ structure
    def _structure(self, edofs, bedofs):
        """Where the entries of an element's matrix go: into the blocks of the columns, and
        into the collapsed problem."""
        cp, cu, nd = self.cp, self.cu, self.nd
        L = cu.L
        node = edofs[:, :nd]                                    # the element's nodes (first component)
        pl = cu.place[node]
        ecol, elev = pl // L, pl % L
        if self.ne == 0:
            raise NotImplementedError("a rank without elements")
        same = ecol[0][:, None] == ecol[0][None, :]
        pa, pb_ = np.nonzero(same)
        # every element has the pattern of the first: the same nodes stand above each other
        ok = bool(np.all(ecol[:, pa] == ecol[:, pb_]))
        f_of = np.unique(ecol[0], return_inverse=True)[1].ravel()          # the node's line among the element's
        nf = int(f_of.max()) + 1
        rep = np.array([int(np.nonzero(f_of == f)[0][0]) for f in range(nf)])
        per = nd // nf
        lines = np.sort(ecol[:, rep], axis=1)
        ok = ok and nf * per == nd and int(same.sum()) == nf * per * per and bool(np.all(lines[:, 1:] != lines[:, :-1]))
        del lines
        if not self.comm.allreduce(ok, op=MPI.LAND):
            raise NotImplementedError("the elements are not all numbered alike along their columns")
        self.nf = nf
        c1, c2 = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
        # (node pair in one line) x (component pair): the entry of the element matrix, and its 3 x 3 place
        self.src_r = cp.asarray((c1.ravel()[None, :] * nd + pa[:, None]).ravel())
        self.src_c = cp.asarray((c2.ravel()[None, :] * nd + pb_[:, None]).ravel())
        self._pa, self._pb = cp.asarray(np.repeat(pa, 9)), cp.asarray(np.repeat(pb_, 9))
        self._cc = cp.asarray(np.tile(c1.ravel() * 3 + c2.ravel(), pa.size))
        # the lines of an element in a fixed order, and the nodes line by line
        self.by_line = cp.asarray(np.argsort(f_of, kind="stable"))
        self.per_line = per
        ccols = ecol[:, rep]                                    # (ne, nf): the element's lines
        centre = self._centre(ccols[0])
        cells, firsts, ecell = np.unique(ccols[:, centre], return_index=True, return_inverse=True)
        self.ncell = cells.size
        self.cell_cols = ccols[firsts]                          # (ncell, nf)
        self.cell_of_centre = np.full(cu.ncl, -1, dtype=np.int64)
        self.cell_of_centre[cells] = np.arange(self.ncell)
        self._centre_line, self._rep = centre, rep
        self.geom = [(cp.asarray(ecol.astype(np.int32)), cp.asarray(elev.astype(np.int32)), cp.asarray(ecell.ravel().astype(np.int32)))]
        for eb in bedofs:
            plb = cu.place[eb[:, :nd]]
            cb, lb = plb // L, plb % L
            if not bool(np.all(cb[:, pa] == cb[:, pb_])):
                raise NotImplementedError("the elements behind the faces are not numbered as the others")
            cellb = self.cell_of_centre[cb[:, rep][:, centre]]
            if np.any(cellb < 0):
                raise RuntimeError("a face of an element that is not this rank's")
            self.geom.append((cp.asarray(cb.astype(np.int32)), cp.asarray(lb.astype(np.int32)), cp.asarray(cellb.astype(np.int32))))

    def _centre(self, cols):
        """Which of an element's lines is the one in the middle of its footprint."""
        cu = self.cu
        x, y = cu.ix[cols].astype(float), cu.iy[cols].astype(float)
        d = (x - x.mean()) ** 2 + (y - y.mean()) ** 2
        return int(np.argmin(d))

    def _check_layout(self):
        """The layouts against the library's own gather: a random vector either way."""
        cp, pb = self.cp, self.pb
        rng = np.random.default_rng(1 + self.comm.rank)
        u, p = pb.Vv.vector(), pb.Vs.vector()
        u.array[:] = rng.standard_normal(u.array.size)
        p.array[:] = rng.standard_normal(p.array.size)
        ul = np.asarray(pb.Vv.local_values(u))
        pl = np.asarray(pb.Vs.local_values(p))
        mine_u = cp.asnumpy(self._local_u(self.to_layout_u(cp.asarray(np.asarray(u.array)))))
        mine_p = cp.asnumpy(self._local_p(self.to_layout_p(cp.asarray(np.asarray(p.array)))))
        nl = self.cu.nl
        idx = self.cu.place[:, None] * 3 + np.arange(3)[None, :]            # place of (node, component)
        got_u = mine_u[idx]                                     # (nodes, 3)
        ok = bool(np.allclose(got_u, ul.reshape(3, nl).T, rtol=0, atol=1e-12)) and \
            bool(np.allclose(mine_p[self.cq.place], pl, rtol=0, atol=1e-12))
        if not self.comm.allreduce(ok, op=MPI.LAND):
            raise RuntimeError("the column layout does not reproduce the space's local values")

    # -------------------------------------------------------------- layouts
    def to_layout_u(self, a):
        """True dofs of the velocity (cupy, ordered by component) in the layout, flat."""
        return self.cp.ascontiguousarray(a.reshape(3, -1)[:, self.cu.p2t_g].T).ravel()

    def from_layout_u(self, a):
        return self.cp.ascontiguousarray(a.reshape(-1, 3)[self.cu.t2p_g].T).ravel()

    def to_layout_p(self, a):
        return a[self.cq.p2t_g]

    def from_layout_p(self, a):
        return a[self.cq.t2p_g]

    def _local_u(self, xu):
        # (a second axis of ``xu``, here and in what the probing calls, is several vectors at once)
        cp, c = self.cp, self.cu
        a = cp.empty((c.ncl, c.L, 3) + xu.shape[1:])
        a[:c.nco] = xu.reshape((c.nco, c.L, 3) + xu.shape[1:])
        return c.fill(a).reshape((-1,) + xu.shape[1:])

    def _local_p(self, xp):
        cp, c = self.cp, self.cq
        a = cp.empty((c.ncl, c.L) + xp.shape[1:])
        a[:c.nco] = xp.reshape((c.nco, c.L) + xp.shape[1:])
        return c.fill(a).reshape((-1,) + xp.shape[1:])

    def _owned_u(self, y):
        c = self.cu
        a = self.cp.from_dlpack(y).copy().reshape(c.ncl, c.L, 3)
        return c.reduce(a)[:c.nco].ravel()

    def _owned_p(self, y):
        c = self.cq
        a = self.cp.from_dlpack(y).copy().reshape(c.ncl, c.L)
        return c.reduce(a)[:c.nco].ravel()

    # --------------------------------------------------------------- passes
    def _run(self, kern, gk, dofs, leads, params, sinks, low=None):
        """One pass over a group in chunks: ``kern`` on the directions ``leads`` (gathered to
        the elements), every output added into its accumulator at ``idx``; with ``low`` (the
        number of velocity directions among ``leads``, first), the kernel in single precision on
        every chunk (:func:`_low_fn`)."""
        fn, axes = kern
        if low is not None:
            if (fn, low, CENTER_F32) not in _LOW_FN:
                # its first call compiles and autotunes, after the set-up has left CuPy's pool holding blocks that
                # JAX cannot grow into (the autotuner ran out of memory below JAX's limit, jobs 14649 and 14652)
                self.cp.get_default_memory_pool().free_all_blocks()
            fn = _low_fn(fn, low)
        tabs, geo = gk.mapped()
        ne = int(gk.group.ne)
        args = (dofs,) + tuple(leads) + (tabs, geo, params)
        accs = [s[0] for s in sinks]
        for a in range(0, ne, self.chunk):
            b = min(a + self.chunk, ne)
            res = fn(*_chunk_slices(args, axes, a, b))
            res = res if isinstance(res, tuple) else (res,)
            for k, r in enumerate(res):
                accs[k] = _scatter(accs[k], sinks[k][1][a:b], r)
        return accs

    # The preconditioner's own products in single precision (HM_PREC_F32=1): on these cards the element kernels wait
    # for their double-precision arithmetic (a chunk of the volume kernel took 0.0228 s in float64 and 0.0011 s in
    # float32 at 10 km, job 14626).  The outer Krylov method's products stay in double precision, so the residual it
    # converges is the exact one; FGMRES takes a preconditioner that is not quite the same linear operator.  A product
    # is the preconditioner's when it is made inside ``precondition`` (``_inside``), or on a coarse level of the
    # coupled multigrid (``_low_always``), all of whose work serves the finer level's preconditioner.
    def _low(self):
        return PREC_F32 and not getattr(self, "_force_high", 0) and (
            getattr(self, "_low_always", False) or getattr(self, "_inside", 0) > 0)

    def _coarse_residual(self, fn):
        """``fn()``, a residual handed to a coarse correction (the collapsed problem's, or a coarser level's), in
        double precision unless :data:`F32_COARSE`: in the 1 km Newton solve, single precision there too made the
        column preconditioner's solves take up to three times the iterations and stall once (job 14708), where the
        slow modes of the converged state live in the coarse corrections."""
        if F32_COARSE or not PREC_F32:
            return fn()
        self._force_high = getattr(self, "_force_high", 0) + 1
        try:
            return fn()
        finally:
            self._force_high -= 1

    def _velocity_local(self, ju, yu, low=False):
        """``A`` times the local velocity ``ju``, added to the local ``yu`` (JAX arrays); with ``low``, the volume's
        part in single precision.  The boundary kernels stay in double: the bed's penalty is 1e6 times the rest, and
        in single precision its rounding is as large as the friction and the tangential stresses beside it (with every
        kernel in single precision the solve to 1e-6 at 2 km took 14 iterations instead of 7, job 14654)."""
        if low:
            v, = self._run(self.k["velocity"], self.gk, self.dofs, (ju[self.eu],), self.params,
                           [(jnp.zeros(ju.shape, jnp.float32), self.eu)], 1)
            yu = yu + v.astype(jnp.float64)
        else:
            yu, = self._run(self.k["velocity"], self.gk, self.dofs, (ju[self.eu],), self.params, [(yu, self.eu)])
        for kb, gk, d, e in zip(self.bk, self.bgk, self.bdofs, self.beu):
            yu, = self._run(kb["velocity"], gk, d, (ju[e],), (), [(yu, e)])
        return yu

    def apply(self, x):
        """``K x`` for the unknowns this rank owns (cupy, the velocity then the pressure)."""
        t0 = time.time()
        ju, jp = _jax(self._local_u(x[:self.nu])), _jax(self._local_p(x[self.nu:]))
        if self._low():
            # the volume in single precision; the bed's terms (the penalty, 1e6 times the rest) in double below
            yu, yp = self._run(self.k["stokes"], self.gk, self.dofs, (ju[self.eu], jp[self.ep]), self.params,
                               [(jnp.zeros(ju.shape, jnp.float32), self.eu), (jnp.zeros(jp.shape, jnp.float32), self.ep)], 1)
            yu, yp = yu.astype(jnp.float64), yp.astype(jnp.float64)
            if os.environ.get("HM_PREC_F32_CHECK") and not getattr(self, "_low_checked", False):
                # once: how far the single-precision volume product is from the double one (collective)
                self._low_checked = True
                zu, zp = self._run(self.k["stokes"], self.gk, self.dofs, (ju[self.eu], jp[self.ep]), self.params,
                                   [(jnp.zeros_like(ju), self.eu), (jnp.zeros_like(jp), self.ep)])
                num = float(jnp.sum((yu - zu) ** 2) + jnp.sum((yp - zp) ** 2))
                den = float(jnp.sum(zu ** 2) + jnp.sum(zp ** 2))
                num, den = self.comm.allreduce(num), self.comm.allreduce(den)
                if self.comm.rank == 0:
                    print("      single-precision volume product (%s): relative difference %.2e from double"
                          % ("centred" if CENTER_F32 else "not centred", np.sqrt(num / max(den, 1e-300))), flush=True)
        else:
            yu, yp = self._run(self.k["stokes"], self.gk, self.dofs, (ju[self.eu], jp[self.ep]), self.params,
                               [(jnp.zeros_like(ju), self.eu), (jnp.zeros_like(jp), self.ep)])
        for kb, gk, d, e in zip(self.bk, self.bgk, self.bdofs, self.beu):
            yu, = self._run(kb["velocity"], gk, d, (ju[e],), (), [(yu, e)])
        out = self.cp.concatenate([self._owned_u(yu), self._owned_p(yp)])
        self.settle()
        self.times["passes"] += time.time() - t0
        return out

    def apply_A(self, xu):
        t0 = time.time()
        ju = _jax(self._local_u(xu))
        out = self._owned_u(self._velocity_local(ju, jnp.zeros_like(ju), self._low()))
        self.settle()
        self.times["passes"] += time.time() - t0
        return out

    def apply_B(self, xu):
        t0 = time.time()
        ju = _jax(self._local_u(xu))
        yp, = self._run(self.k["div"], self.gk, self.dofs, (ju[self.eu],), self.params,
                        [(jnp.zeros(self.cq.ncl * self.cq.L), self.ep)])
        out = self._owned_p(yp)
        self.times["passes"] += time.time() - t0
        return out

    def apply_Bt(self, xp):
        t0 = time.time()
        jp = _jax(self._local_p(xp))
        yu, = self._run(self.k["grad"], self.gk, self.dofs, (jp[self.ep],), self.params,
                        [(jnp.zeros(self.cu.ncl * self.cu.L * 3), self.eu)])
        out = self._owned_u(yu)
        self.times["passes"] += time.time() - t0
        return out

    # -------------------------------------------------------------- profile
    def profile(self, x, say, reps=3):
        """Where a product with the Jacobian, an exchange and a collapsed solve spend their time
        (``HM_PROFILE`` in scale.py's measure), each part timed alone with the card settled and the ranks
        started together, the slowest rank's mean of ``reps`` after a first call; whether each element group's
        geometry stays on the card or is streamed from the host at every pass; and the other routes of the
        exchange and of the collapsed solve against the ones in use, each checked against it.  Collective.
        Returns a dict for the run's record."""
        from hippymfem.fem import kernel as K

        cp, comm = self.cp, self.comm
        T, out = {}, {}

        def sync():
            cp.cuda.Device().synchronize()

        def add(k, t):
            T[k] = T.get(k, 0.0) + t

        def report(title, keys, n):
            v = np.array([T.get(k, 0.0) / n for k in keys])
            hi = np.empty_like(v)
            comm.Allreduce(v, hi, op=MPI.MAX)
            out[title] = {k: float(h) for k, h in zip(keys, hi)}
            if comm.rank == 0:
                say("profile: %s (s, slowest rank): %s" % (title, ", ".join("%s %.4f" % (k, h) for k, h in zip(keys, hi))))

        def timed(key, fn):
            comm.Barrier()
            sync()
            t0 = time.time()
            r = fn()
            jax.block_until_ready(r)
            sync()
            add(key, time.time() - t0)
            return r

        # -- the geometry of every element group: on the card, or streamed at every pass
        d = K.device()
        try:
            lim = int((d.memory_stats() or {}).get("bytes_limit", 0))
        except Exception:                                        # noqa: BLE001
            lim = 0
        groups = [("volume", self.gk)] + [("boundary%d" % i, g) for i, g in enumerate(self.bgk)]
        # one allreduce a group, and ranks differ in their number of groups: every rank goes round the most
        for i in range(comm.allreduce(len(groups), op=MPI.MAX)):
            if i >= len(groups):
                comm.allreduce(0)
                continue
            name, gk = groups[i]
            g = gk.group
            nb = int(sum(getattr(g, n).nbytes for n in gk._geo_names))
            ent = gk._dev.get(d)
            if ent is None:
                st = "not mapped"
            elif ent[1] is None:
                st = "streamed"
            elif any(z is None for z in ent[1]):
                st = "streamed in part (%s)" % ",".join(n for n, z in zip(gk._geo_names, ent[1]) if z is None)
            else:
                st = "on the card"
            ns = comm.allreduce(int(st.startswith("streamed")))
            out["geometry_" + name] = dict(elements=int(g.ne), gib=nb / 2 ** 30, state=st, ranks_streaming=ns)
            if comm.rank == 0:
                say("profile: group %s: %d elements, geometry %.2f GiB (%s), %s on rank 0, streamed on %d of %d ranks; "
                    "chunks of %d; JAX's limit %.1f GiB, geometry streamed above %.1f GiB"
                    % (name, int(g.ne), nb / 2 ** 30, ",".join(gk._geo_names), st, ns, comm.size, self.chunk,
                       lim / 2 ** 30, K.GEOMETRY_STREAM_FRACTION * lim / 2 ** 30))

        # -- a product with the Jacobian, part by part
        def run_timed(kern, gk, dofs, leads, params, sinks, tag):
            fn, axes = kern
            tabs, geo = gk.mapped()
            ne = int(gk.group.ne)
            args = (dofs,) + tuple(leads) + (tabs, geo, params)
            accs = [s[0] for s in sinks]
            for a in range(0, ne, self.chunk):
                b = min(a + self.chunk, ne)
                t0 = time.time()
                sl = _chunk_slices(args, axes, a, b)
                jax.block_until_ready(sl)
                t1 = time.time()
                res = fn(*sl)
                jax.block_until_ready(res)
                t2 = time.time()
                res = res if isinstance(res, tuple) else (res,)
                for k, r in enumerate(res):
                    accs[k] = _scatter(accs[k], sinks[k][1][a:b], r)
                jax.block_until_ready(accs)
                t3 = time.time()
                add(tag + "_slice", t1 - t0)
                add(tag + "_kernel", t2 - t1)
                add(tag + "_scatter", t3 - t2)
            return accs

        nu = self.nu
        xu, xp = x[:nu], x[nu:]
        for rep in range(reps + 1):
            if rep == 1:
                T.clear()
            e0 = self.times["exchange"]
            ju, jp = timed("to_elements_local", lambda: (_jax(self._local_u(xu)), _jax(self._local_p(xp))))
            add("to_elements_local_exchange", self.times["exchange"] - e0)
            ue, pe = timed("gather", lambda: (ju[self.eu], jp[self.ep]))
            comm.Barrier()
            sync()
            yu, yp = run_timed(self.k["stokes"], self.gk, self.dofs, (ue, pe), self.params,
                               [(jnp.zeros_like(ju), self.eu), (jnp.zeros_like(jp), self.ep)], "volume")
            # ranks hold different numbers of boundary groups (a rank without a shelf front has none of its own),
            # and timed() starts with a barrier: every rank goes round the most groups any rank has, those without
            # the group timing nothing, or ranks with fewer groups leave the others in a barrier (Lux, 16 ranks on
            # 2 nodes, 2026-11-29)
            for i in range(comm.allreduce(len(self.bgk), op=MPI.MAX)):
                if i >= len(self.bgk):
                    timed("gather_boundary", lambda: None)
                    continue
                kb, gk, dd, e = self.bk[i], self.bgk[i], self.bdofs[i], self.beu[i]
                ub = timed("gather_boundary", lambda: ju[e])
                yu, = run_timed(kb["velocity"], gk, dd, (ub,), (), [(yu, e)], "boundary")
            e0 = self.times["exchange"]
            timed("to_owned", lambda: cp.concatenate([self._owned_u(yu), self._owned_p(yp)]))
            add("to_owned_exchange", self.times["exchange"] - e0)
            timed("apply_whole", lambda: self.apply(x))
        report("product", ["apply_whole", "to_elements_local", "to_elements_local_exchange", "gather", "volume_slice",
                           "volume_kernel", "volume_scatter", "gather_boundary", "boundary_slice", "boundary_kernel",
                           "boundary_scatter", "to_owned", "to_owned_exchange"], reps)
        if os.environ.get("HM_PROFILE_F32"):
            # the volume kernel on its first chunk with every float64 array as float32: whether its arithmetic
            # in double precision (a 64th of the single-precision rate on these cards) is what it waits for
            fn, axes = self.k["stokes"]
            tabs, geo = self.gk.mapped()
            sl = _chunk_slices((self.dofs, ue, pe, tabs, geo, self.params), axes, 0, min(self.chunk, int(self.gk.group.ne)))
            jax.block_until_ready(sl)
            f32 = lambda z: z.astype(jnp.float32) if getattr(z, "dtype", None) == jnp.float64 else z
            for name, s in (("float64", sl), ("float32", jax.tree_util.tree_map(f32, sl))):
                r = fn(*s)
                jax.block_until_ready(r)
                t0 = time.time()
                for _ in range(5):
                    r = fn(*s)
                    jax.block_until_ready(r)
                add("kernel_chunk_" + name, (time.time() - t0) / 5)
                if comm.rank == 0:
                    say("profile: kernel on a chunk with %s inputs gives %s" % (
                        name, ",".join(str(z.dtype) for z in (r if isinstance(r, tuple) else (r,)))))
            report("kernel_precision", ["kernel_chunk_float64", "kernel_chunk_float32"], 1)

        # -- the collapsed solve, through the host and on the card
        if self._coarse is not None and self.ncell:
            r = xu.copy()
            keep = getattr(self, "coarse_device", _COARSE_DEVICE)
            routes = [False, True] if hm.config.hypre_device else [False]
            z = {}
            for dev in routes:
                self.coarse_device = dev
                for rep in range(reps + 1):
                    z[dev] = timed("collapsed_" + ("card" if dev else "host"), lambda: self.coarse(r))
                    if rep == 0:
                        T.pop("collapsed_" + ("card" if dev else "host"))
            self.coarse_device = keep
            if True in z:
                dz = cp.asarray(z[True]) - cp.asarray(z[False])
                rel = float(np.sqrt(comm.allreduce(float(cp.vdot(dz, dz))) /
                                    max(comm.allreduce(float(cp.vdot(z[False], z[False]))), 1e-300)))
                out["collapsed_card_vs_host"] = rel
                if comm.rank == 0:
                    say("profile: collapsed solve on the card against through the host: relative difference %.2e" % rel)
            report("collapsed", ["collapsed_host"] + (["collapsed_card"] if True in z else []), reps)

        # -- the exchange of a velocity array (columns, levels, 3), every route against the one in use
        cu = self.cu
        a0 = cp.random.default_rng(comm.rank).standard_normal((cu.ncl, cu.L, 3))
        modes = [m for m in os.environ.get("HM_PROFILE_EXCHANGES", "host,packed,nccl").split(",") if m]
        keep = getattr(cu, "exchange", EXCHANGE)
        ref = None
        sizes = comm.allreduce(int(sum(int(v.size) for v in cu.send.values())) * cu.L * 3 * 8, op=MPI.MAX)
        nmax = comm.allreduce(len(cu.send), op=MPI.MAX)           # (collective: never inside the rank-0 print)
        if comm.rank == 0:
            say("profile: exchange: up to %d neighbours, %.2f MB sent by a rank at the most" % (nmax, sizes / 1e6))
        for m in modes:
            cu.exchange = m
            try:
                for rep in range(reps + 1):
                    f = timed("fill_" + m, lambda: cu.fill(a0.copy()))
                    g = timed("reduce_" + m, lambda: cu.reduce(a0.copy()))
                    if rep == 0:
                        T.pop("fill_" + m)
                        T.pop("reduce_" + m)
                if ref is None:
                    ref = (f, g)
                err = max(float(cp.abs(f - ref[0]).max()), float(cp.abs(g - ref[1]).max()))
                err = comm.allreduce(err, op=MPI.MAX)
                out["exchange_" + m + "_error"] = err
                if comm.rank == 0:
                    say("profile: exchange %s: largest difference from %s %.1e" % (m, modes[0], err))
                report("exchange_" + m, ["fill_" + m, "reduce_" + m], reps)     # each route as it is done
            except Exception as e:                               # noqa: BLE001
                say("profile: exchange %s failed on rank %d: %r" % (m, comm.rank, e))
        cu.exchange = keep
        return out

    # ---------------------------------------------------------------- setup
    def factorize(self, state):
        """The preconditioner at ``state = (u, p, m3, eps2)``, the point the Newton system is
        linearized at: the blocks of the columns, the collapsed problem and its multigrid,
        the blocks of the columns' Schur complement."""
        t_all = time.time()

        cp, pb, cu = self.cp, self.pb, self.cu
        # the solves since the last set-up leave CuPy's pool holding blocks it does not use: with deflation in
        # pieces that the set-up's temporaries (0.5 GB a process at 2 km) do not fit (eight processes on a card ran
        # out of memory, job 7882), and with hypre on the card 24 of its 47 GiB, which hypre cannot have (job 13729)
        cp.get_default_memory_pool().free_all_blocks()
        u, p, m3, eps2 = state
        loc = pb._loc(u, p, m3)
        self.params = (jnp.asarray(float(eps2)),)
        self.dofs = self.gk.gather(loc)
        self.bdofs = [gk.gather(loc) for gk in self.bgk]           # every kernel's groups, in self.bgk's order
        self._stash = state
        if self._may_reuse(eps2, u):
            # the Jacobian (dofs, params) is this point's; the preconditioner an earlier point's
            self.reused += 1
            self._reused_now = True
            self.times["setup"] += time.time() - t_all
            if self.verbose:
                print("      preconditioner: kept from the set-up %d solve(s) ago (fall per iteration %.3f, first after "
                      "it %.3f; the velocity moved by %.2e since)" % (self._since_build, self.rates[-1], self._ref[1],
                                                                     self._drift), flush=True)
            if self._modes is not None:
                self._modes_setup()
            return self
        L, nd, nf, per = cu.L, self.nd, self.nf, self.per_line
        # --- one pass over the element matrices of the velocity block
        t0 = time.time()
        band = cp.zeros(cu.ncl * L * 5 * 9)
        cells = cp.zeros((self.ncell, 3 * nf, 3 * nf)) if self.use_collapsed else None

        def take(Ae, geom, a, b):
            ecol, elev, ecell = (g_[a:b] for g_ in geom)
            vals = Ae[:, self.src_r, self.src_c].astype(band.dtype, copy=False)     # (single precision: HM_SETUP_F32)
            la, lb = elev[:, self._pa], elev[:, self._pb]
            tgt = ((ecol[:, self._pa].astype(cp.int64) * L + la) * 5 + (lb - la + 2)) * 9 + self._cc[None, :]
            _scatter_add(self.cp, band, tgt.ravel(), vals.ravel())
            if cells is None:
                return
            n = Ae.shape[0]
            C = Ae.reshape(n, 3, nd, 3, nd)[:, :, self.by_line][:, :, :, :, self.by_line]
            C = C.reshape(n, 3, nf, per, 3, nf, per).sum(axis=(3, 6))          # (n, 3, nf, 3, nf)
            _scatter_add(self.cp, cells, ecell,
                         C.transpose(0, 2, 1, 4, 3).reshape(n, 3 * nf, 3 * nf).astype(cells.dtype, copy=False))

        for g_, a, b, Ae in _element_matrix_chunks(pb.kernel, V, U, loc, (eps2,), SETUP_F32):
            take(cp.from_dlpack(Ae), self.geom[0], a, b)
        for ki, K in enumerate(self.bkernels):
            for g_, a, b, Ae in K.element_matrix_chunks(V, U, loc):
                if (ki, g_) in self.bslot:
                    take(cp.from_dlpack(Ae), self.geom[1 + self.bslot[(ki, g_)]], a, b)
        band = cu.reduce(band.reshape(cu.ncl, L * 45))[:cu.nco].reshape(cu.nco, L, 5, 3, 3)
        #: every owned column's 3 x 3 block of its lowest node: on a grounded column mostly the penalty on the
        #: normal velocity (its largest eigenvector the bed's normal; multilevel.TwoLevelStokes takes it from here)
        self.bed_block = band[:, 0, 2].copy()
        if self.float_cols is not None and bool(self.float_cols.any()):
            fc = self.float_cols
            for c in (0, 1):
                band[fc, 0, 2, c, c] *= 1.0 + self.float_shift
        self._diag = bool(os.environ.get("HM_KRYLOV_DIAG"))
        if self._diag:
            self._diag_u = cp.ascontiguousarray(band[:, :, 2][:, :, [0, 1, 2], [0, 1, 2]]).ravel()
        self.columns = ColumnBlocks(band, cp)
        band = None                                           # the factors hold what is needed of it
        # the largest eigenvalue of the columns' solves on the velocity block: the Chebyshev steps'
        # interval, and the most that one sweep may be damped by.  A sweep of damping w takes a
        # mode of eigenvalue mu by 1 - w mu: past mu = 2 / w it grows, and the two-level method
        # then has negative eigenvalues (at 2 km with the consistent penalty: mu to 4.9 against
        # 3.33, Ritz values of the preconditioned system to -0.16, FGMRES stalled at 0.5)
        self.lmax = self._largest()
        self.damping_now = min(self.damping, 1.8 / (1.05 * self.lmax))
        if self.verbose and (self._diag or self.damping_now < self.damping):
            print("      largest eigenvalue of the columns' solves on the velocity block: %.2f%s"
                  % (self.lmax, "" if self.damping_now == self.damping else
                     "; the sweep's damping %.2f, not %.2f" % (self.damping_now, self.damping)), flush=True)
        self.settle()
        t_blocks = time.time() - t0
        self.times["blocks"] += t_blocks
        # --- the collapsed problem
        t0 = time.time()
        if cells is not None:
            cells = cp.asnumpy(cells)
            cp.get_default_memory_pool().free_all_blocks()     # the blocks' temporaries, before hypre's matrix
            self._collapsed(cells)
        cells = None
        t_coll = time.time() - t0
        self.times["collapsed"] += t_coll
        # --- the columns' Schur complement on patches of columns of pressure nodes
        t0 = time.time()
        if self.Be is None:
            self._divergence(loc, eps2)
        if self.pmid is None or self.factorizations % self.schur_every == 0:
            self._probe()
        self.factorizations += 1
        self._since_build, self._ref, self._built_eps2, self._reused_now = 0, None, float(eps2), False
        if self.setup_every > 1:
            self._u_build = np.array(u.array, copy=True)
        self.settle()
        self.times["probe"] += time.time() - t0
        if self._diag:
            self._diag_weights()
        if self.wait:
            self.pool_peak = max(self.pool_peak, cp.get_default_memory_pool().total_bytes())
        cp.get_default_memory_pool().free_all_blocks()
        self.times["setup"] += time.time() - t_all
        if self.verbose:
            print("      preconditioner: %.1f s (columns and collapsed matrix %.1f s, its factorization %.1f s, "
                  "Schur patches %.1f s)" % (time.time() - t_all, t_blocks, t_coll, time.time() - t0), flush=True)
        if self._modes is not None:
            self._modes_setup()
        return self

    def _may_reuse(self, eps2, u):
        """Whether ``factorize`` may keep the preconditioner it made last: ``setup_every`` > 1, the same stage of
        the continuation (strain-rate floor), fewer than ``setup_every`` solves since the set-up, the last solve
        neither cut short nor slow (its fall of the residual per iteration, log, at least ``reuse_rate`` of the
        first solve's after the set-up), and the velocity ``u`` within ``reuse_drift`` (relative, l2) of the set-up's.
        The same answer on every rank (the counts, falls and norms are global).  At 10 km from rest, a test on the
        residual's fall instead kept the preconditioner where the velocity still moved by tens of percent."""
        if self.setup_every <= 1 or self.columns is None or self._since_build is None or self._ref is None:
            return False
        if self._force_build or self._built_eps2 != float(eps2) or self.timed_out:
            return False
        if self._since_build < 1 or self._since_build >= self.setup_every or self.iterations[-1] >= self.maxit:
            return False
        fresh, last = self._ref[1], self.rates[-1]
        if not (last <= 0.0 if fresh >= 0.0 else last <= self.reuse_rate * fresh):
            return False
        # the point has not moved far since the set-up: the velocity's relative change (l2, over the ranks)
        if self._u_build is None:
            return False
        du = np.asarray(u.array) - self._u_build
        d2 = self.comm.allreduce(float(du @ du))
        n2 = self.comm.allreduce(float(self._u_build @ self._u_build))
        self._drift = float(np.sqrt(d2 / n2)) if n2 > 0.0 else np.inf
        return self._drift <= self.reuse_drift

    def _collapsed(self, cells):
        """The velocity block on the velocities that do not change along a column, as a
        parallel matrix, and its multigrid."""
        import scipy.sparse as sp

        comm, cu, nf = self.comm, self.cu, self.nf
        # the last set-up's hierarchy goes first: with hypre on the card, the old and the new
        # together ran it out of memory (2 km on 8 cards, three levels: 9 GiB of hypre's own)
        self._coarse = self._frame = None
        tt = [time.time()]                                       # the steps' clocks (``_steps``)
        N = 3 * int(cu.starts[-1])
        rows = (cu.gcol[self.cell_cols][:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(self.ncell, 3 * nf)
        I = np.repeat(rows, 3 * nf, axis=1).ravel()
        J = np.tile(rows, (1, 3 * nf)).ravel()
        lo, hi = 3 * cu.c0, 3 * (cu.c0 + cu.nco)
        mine = (I >= lo) & (I < hi)
        A = sp.csr_matrix((cells.ravel()[mine], (I[mine] - lo, J[mine])), shape=(3 * cu.nco, N))
        tt.append(time.time())
        # rows of columns that other ranks own go to them
        out = [None] * comm.size
        if not mine.all():
            Io, Jo, Vo = I[~mine], J[~mine], cells.ravel()[~mine]
            owner = np.searchsorted(3 * cu.starts, Io, side="right") - 1
            for o in np.unique(owner):
                k = owner == o
                out[int(o)] = (Io[k], Jo[k], Vo[k])
        for got in comm.alltoall(out):
            if got is not None:
                A = A + sp.csr_matrix((got[2], (got[0] - lo, got[1])), shape=A.shape)
        A.sum_duplicates()
        tt.append(time.time())
        self._Ac_scipy_nnz = comm.allreduce(A.nnz)
        self._dump_collapsed(A)
        if self.coarse_solver == "direct":
            # one rank: the collapsed problem (three unknowns per column, a 2D matrix) factorized on the
            # card.  The incomplete factorization on the host takes most of an iteration's time once the
            # whole sheet is on one rank (2.3 s a solve at 10 km against 0.2 s for the element passes)
            if comm.size != 1:
                raise ValueError("the direct solve of the collapsed problem is for one rank")
            import gpu_direct

            if getattr(self, "_coarse_direct", None) is None:
                self._coarse_direct = gpu_direct.CuDSSDirect(comm, spd=True)
            A.sort_indices()
            self._coarse_direct.factorize_csr(A.shape[0], A.indptr, A.indices, A.data)
            self._coarse = None
            return
        nc = 3
        Ac = scipy_to_hypre(A)
        tt.append(time.time())
        self._frame = None
        self._bf_tt = None
        if self.coarse_frame == "bed":
            Ac, self._frame = self._bed_frame(A, Ac)
        tt.append(time.time())
        self._steps("collapsed problem", tt, ["local rows", "rows from other ranks", "to hypre", "frame of the bed"])
        if self._bf_tt is not None:
            self._steps("  frame of the bed", self._bf_tt,
                        ["blocks", "eigenvectors", "P", "P to hypre", "P^T A P", "diagonal", "sum"])
        if self.coarse_solver == "ilu":
            # the bed holds every column (friction, and the penalty on the normal velocity): the
            # problem is close to local, and an incomplete factorization of each rank's part
            # is a better preconditioner than multigrid, which finds nothing to coarsen
            amg = mfem.HypreILU()
            amg.SetLevelOfFill(self.coarse_fill)
        else:
            # the three unknowns as three functions, and one level of aggressive coarsening: at 2 km on
            # 64 ranks in the frame of the bed the same GMRES iterations as without it, 26 % less time
            amg = mfem.HypreBoomerAMG(Ac)
            amg.SetPrintLevel(0)
            amg.SetSystemsOptions(nc, False)
            amg.SetAggressiveCoarsening(1)
            if hm.config.hypre_device:
                # hypre on the cards: Chebyshev, two sweeps, for MFEM's l1-Jacobi on the device (HMIS
                # and l1-Gauss-Seidel are the host's).  At 1 km on 32 GPUs, three levels: 9/12/15 FGMRES
                # iterations to 1e-6/7/8 and 40 on the velocity probe (host AMG 11/14/17, 45; l1-Jacobi
                # 77 to 1e-6), 7.63 s an iteration (host 8.72); as the host at 10 and 2 km (jobs 14055,
                # 14165).  HM_COLLAPSED_AMG overrides it.
                amg.SetRelaxType(16)
                amg.SetCycleNumSweeps(2, 2)
            _amg_options(amg, comm, getattr(self, "amg_extra", ""))
        if self.coarse_krylov == "none":
            # ``coarse_maxit`` cycles of the preconditioner alone: the same linear operator at every
            # application, which a Krylov method inside FGMRES is not
            if self.coarse_solver == "ilu":
                amg.SetOperator(Ac)
            amg.SetMaxIter(self.coarse_maxit)
            amg.SetTol(0.0)
            amg.SetErrorMode(mfem.HypreSolver.IGNORE_HYPRE_ERRORS)
            self._coarse = (Ac, amg, amg)
            self._cb, self._cx = ParVector(comm, nc * cu.nco), ParVector(comm, nc * cu.nco)
            return
        if self.coarse_krylov == "gmres":
            pcg = mfem.HypreGMRES(Ac)
            pcg.SetKDim(min(50, max(self.coarse_maxit, 1)))
        else:
            pcg = mfem.HyprePCG(Ac)
        pcg.SetTol(self.coarse_rtol)
        pcg.SetMaxIter(self.coarse_maxit)
        pcg.SetPrintLevel(0)
        pcg.SetPreconditioner(amg)
        self._coarse = (Ac, amg, pcg)
        self._cb, self._cx = ParVector(comm, nc * cu.nco), ParVector(comm, nc * cu.nco)

    def _bed_frame(self, A, Ac, ratio=30.0):
        """The collapsed problem on the velocities along the bed, where the bed holds the column.

        On a grounded column the penalty on the normal velocity at the bed is most of the
        column's own 3 x 3 block, ``D``, and it ties w to the horizontal velocity: the rows
        of u and v couple to w more than to the u and v around them (98 % of their
        off-diagonal at 2 km), which multigrid on the three unknowns one by one does not see
        (a V-cycle took the residual down by 0.92 there).  Where the largest eigenvalue of
        ``D`` is ``ratio`` times the next and its direction ``n`` within 60 degrees of the
        vertical, the column's unknowns are taken in the frame (t1, t2, n), t1 along x in the
        plane normal to ``n``, and ``n`` is left to the solves on the columns, which take it
        up exactly: ``P^T A P`` (hypre's triple product, which brings the neighbours' frames)
        with ``D``'s largest eigenvalue on the diagonal in ``n``'s place.  Returns that matrix
        and every owned column's ``P`` (``coarse`` takes the residual and the correction
        through it)."""
        import scipy.sparse as sp

        tt = [time.time()]
        n = A.shape[0]
        ncol = n // 3
        lo = 3 * self.cu.c0
        L = A[:, lo:lo + n].tocoo()
        k = (L.row // 3) == (L.col // 3)
        D = np.zeros((ncol, 3, 3))
        np.add.at(D, (L.row[k] // 3, L.row[k] % 3, L.col[k] % 3), L.data[k])
        tt.append(time.time())
        w, V = np.linalg.eigh(D)
        nrm = V[:, :, 2] * np.where(V[:, 2, 2] < 0, -1.0, 1.0)[:, None]
        rot = (w[:, 2] > ratio * np.maximum(w[:, 1], 1e-300)) & (np.abs(nrm[:, 2]) > 0.5)
        t1 = np.array([1.0, 0.0, 0.0])[None, :] - nrm[:, :1] * nrm
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(nrm, t1)
        P = np.tile(np.eye(3), (ncol, 1, 1))
        P[rot] = np.stack([t1[rot], t2[rot], np.zeros((int(rot.sum()), 3))], axis=2)
        tt.append(time.time())
        c = np.arange(ncol)[:, None, None]
        rows = np.broadcast_to(3 * c + np.arange(3)[None, :, None], (ncol, 3, 3))
        cols = np.broadcast_to(lo + 3 * c + np.arange(3)[None, None, :], (ncol, 3, 3))
        Pm = sp.csr_matrix((P.ravel(), (rows.ravel(), cols.ravel())), shape=A.shape)
        Pm.eliminate_zeros()
        tt.append(time.time())
        Ph = scipy_to_hypre(Pm)
        tt.append(time.time())
        # PyMFEM leaves RAP's and ParAdd's results to nobody (thisown False): a collapsed matrix
        # leaked twice a linearization point, 0.7 GB a rank at 2 km, until a node's memory ran out
        At = take_ownership(mfem.RAP(Ac, Ph))
        tt.append(time.time())
        e = np.zeros(n)
        e[3 * np.nonzero(rot)[0] + 2] = w[rot, 2]
        Eh = scipy_to_hypre(sp.csr_matrix((e, (np.arange(n), lo + np.arange(n))), shape=A.shape))
        tt.append(time.time())
        out = take_ownership(mfem.ParAdd(At, Eh))
        if os.environ.get("HM_CHECK_DIAG_FIRST"):
            self._diag_first(At, "bed frame P^T A P (RAP)")
            self._diag_first(out, "bed frame P^T A P + E (ParAdd)")
        # hypre's ParCSR add on the device (2.32 and 3.2.0) leaves the rows of the diagonal block
        # sorted by column, where hypre keeps each row's diagonal entry first and its device kernels
        # rely on it (BoomerAMG's multipass interpolation on the aggressive levels reads a row's
        # first entry as its diagonal): 484,423 of 1,635,069 rows at 10 km (job 14457; found on
        # Lux).  A triple product with the identity, I^T (A + E) I, brings the diagonal first again,
        # as the device RAP does.  HM_DIAG_FIRST_FIX=0 leaves it out.
        if hm.config.hypre_device and os.environ.get("HM_DIAG_FIRST_FIX", "1") != "0":
            Ih = scipy_to_hypre(sp.csr_matrix((np.ones(n), (np.arange(n), lo + np.arange(n))), shape=A.shape))
            out = take_ownership(mfem.RAP(out, Ih))
            if os.environ.get("HM_CHECK_DIAG_FIRST"):
                self._diag_first(out, "bed frame I^T (P^T A P + E) I (the fix)")
        tt.append(time.time())
        self._bf_tt = tt
        self.frame_columns = self.comm.allreduce(int(rot.sum()))
        return out, P

    def _diag_first(self, M, what):
        """With ``HM_CHECK_DIAG_FIRST=<path prefix>``: how many of ``M``'s rows hold their diagonal
        entry first in hypre's diagonal block, which hypre's device kernels assume (BoomerAMG's
        multipass interpolation on aggressive levels reads a row's first entry as its diagonal).
        Lux found hypre 3.2.0's device ParCSR add (mfem.ParAdd) leaves the rows sorted by column
        instead.  ``M`` printed in hypre's IJ form (each row's diagonal-block entries first, in
        storage order), read back and removed; the first nine matrices of the run only (the first
        set-up's levels: printing them is slow)."""
        k = _DIAG_CHECKS[0]
        if k >= 9:
            return
        _DIAG_CHECKS[0] = k + 1
        prefix = "%s_%d" % (os.environ["HM_CHECK_DIAG_FIRST"], k)
        if self.comm.rank == 0:
            os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        self.comm.Barrier()
        M.Print(prefix)
        name = "%s.%05d" % (prefix, self.comm.rank)
        rows = first = present = 0
        with open(name) as f:
            f.readline()                      # the rows' and columns' ranges
            prev, seen = None, False
            for line in f:
                t = line.split(None, 2)
                r, c = int(t[0]), int(t[1])
                if r != prev:
                    present += seen
                    rows, first, prev, seen = rows + 1, first + (r == c), r, False
                seen = seen or r == c
            present += seen
        os.remove(name)
        tot = self.comm.allreduce(np.array([rows, first, present], dtype=np.int64))
        if self.comm.rank == 0:
            print("      %s: %d of %d rows have the diagonal first in hypre's storage (%d hold a diagonal entry)"
                  % (what, tot[1], tot[0], tot[2]), flush=True)

    def _steps(self, what, tt, names):
        """With ``verbose``: the seconds of every step between the clocks ``tt`` on the
        slowest and the fastest rank (a slow step on one rank is a wait on the others)."""
        d = np.diff(np.asarray(tt, dtype=np.float64))
        hi, lo_ = np.empty_like(d), np.empty_like(d)
        self.comm.Allreduce(d, hi, op=MPI.MAX)
        self.comm.Allreduce(d, lo_, op=MPI.MIN)
        if self.verbose:
            print("      %s: %s (seconds, slowest / fastest rank)"
                  % (what, ", ".join("%s %.1f / %.1f" % (n, a, b) for n, a, b in zip(names, hi, lo_))), flush=True)

    def _dump_collapsed(self, A):
        """With ``HM_DUMP_COLLAPSED=<folder>``: the collapsed matrix of the first linearization
        point, every rank's rows with their columns' places on the lattice and whether they
        float, and the right-hand sides of its first four solves (``coarse``), for trying
        preconditioners on the matrix away from the GPUs (``coarse_bench.py``)."""
        folder = os.environ.get("HM_DUMP_COLLAPSED")
        if not folder or getattr(self, "_dumped", False):
            return
        self._dumped, self._dump_rhs, self._dump_folder = True, 4, folder
        cu, comm = self.cu, self.comm
        if comm.rank == 0:
            os.makedirs(folder, exist_ok=True)
        comm.Barrier()
        fl = (np.zeros(cu.nco, bool) if self.float_cols is None else self.cp.asnumpy(self.float_cols).astype(bool))
        np.savez(os.path.join(folder, "A_%05d.npz" % comm.rank), indptr=A.indptr, indices=A.indices, data=A.data,
                 shape=np.array(A.shape), lo=3 * cu.c0, starts=3 * cu.starts, ix=cu.ix[:cu.nco], iy=cu.iy[:cu.nco],
                 floating=fl, size=comm.size)

    def coarse(self, r):
        """The collapsed problem solved for the residual ``r`` (owned velocity, flat), back
        on the columns."""
        t0 = time.time()
        cp, cu = self.cp, self.cu
        if self._coarse is None:
            b = cp.asfortranarray(r.reshape(cu.nco, cu.L, 3).sum(axis=1).reshape(-1, 1))
            z = self._coarse_direct.solve_many(b, refine=1).reshape(cu.nco, 1, 3)
            self.coarse_its.append(1)
            out = cp.broadcast_to(z, (cu.nco, cu.L, 3)).ravel()
            self.times["coarse"] += time.time() - t0
            return out
        if getattr(self, "coarse_device", _COARSE_DEVICE) and hm.config.hypre_device and not getattr(self, "_dump_rhs", 0):
            out = self._coarse_on_card(r)
            self.times["coarse"] += time.time() - t0
            return out
        b3 = cp.asnumpy(r.reshape(cu.nco, cu.L, 3).sum(axis=1))
        if getattr(self, "_dump_rhs", 0) > 0:
            self._dump_rhs -= 1
            np.save(os.path.join(self._dump_folder, "b%d_%05d.npy" % (3 - self._dump_rhs, self.comm.rank)), b3.ravel())
        if self._frame is not None:
            b3 = np.einsum("cij,ci->cj", self._frame, b3)
        self._cb.array[:] = b3.ravel()
        self._cx.array[:] = 0.0
        self._coarse[2].Mult(self._cb.hypre, self._cx.hypre)
        if self.coarse_krylov == "none":
            self.coarse_its.append(self.coarse_maxit)
        else:
            its = mfem.intp()
            self._coarse[2].GetNumIterations(its)
            self.coarse_its.append(int(its.value()))
        x3 = np.asarray(self._cx.array).reshape(cu.nco, 3)
        if self._frame is not None:
            x3 = np.einsum("cij,cj->ci", self._frame, x3)
        z = cp.asarray(x3.reshape(cu.nco, 1, 3))
        out = cp.broadcast_to(z, (cu.nco, cu.L, 3)).ravel()
        self.times["coarse"] += time.time() - t0
        return out

    def _card_view(self, pv, write):
        """The device copy of the hypre vector of the ParVector ``pv`` as a CuPy array (``write``: to be
        overwritten whole, so nothing is copied up first; else to be read).  MFEM on the card keeps both copies
        and knows which is current, so hypre's next use reads this one."""
        hv = pv.hypre
        n = int(hv.Size())
        ptr = hv.Write() if write else hv.Read()
        cp = self.cp
        mem = cp.cuda.UnownedMemory(int(ptr), n * 8, pv)
        return cp.ndarray((n,), dtype=cp.float64, memptr=cp.cuda.MemoryPointer(mem, 0))

    def _coarse_on_card(self, r):
        """:meth:`coarse` with hypre on the card (``HM_COARSE_DEVICE=1``): the right-hand side summed, turned
        into the frame of the bed and handed to hypre, and its solution back, all in device memory, where the
        route through the host copies them down and up and turns them with NumPy."""
        cp, cu = self.cp, self.cu
        b3 = r.reshape(cu.nco, cu.L, 3).sum(axis=1)
        F = None
        if self._frame is not None:
            if getattr(self, "_frame_src", None) is not self._frame:
                self._frame_card, self._frame_src = cp.asarray(self._frame), self._frame
            F = self._frame_card
            b3 = cp.einsum("cij,ci->cj", F, b3)
        bv, xv = self._card_view(self._cb, True), self._card_view(self._cx, True)
        bv[:] = b3.ravel()
        xv.fill(0.0)
        cp.cuda.Device().synchronize()            # hypre's stream may be another than CuPy's
        self._coarse[2].Mult(self._cb.hypre, self._cx.hypre)
        cp.cuda.Device().synchronize()
        if self.coarse_krylov == "none":
            self.coarse_its.append(self.coarse_maxit)
        else:
            its = mfem.intp()
            self._coarse[2].GetNumIterations(its)
            self.coarse_its.append(int(its.value()))
        x3 = self._card_view(self._cx, False).reshape(cu.nco, 3).copy()
        if F is not None:
            x3 = cp.einsum("cij,cj->ci", F, x3)
        return cp.broadcast_to(x3.reshape(cu.nco, 1, 3), (cu.nco, cu.L, 3)).ravel()

    def columns_solve(self, r):
        t0 = time.time()
        cu = self.cu
        out = self.columns.solve(r.reshape((cu.nco, cu.L, 3) + r.shape[1:])).reshape((-1,) + r.shape[1:])
        self.settle()
        self.times["columns"] += time.time() - t0
        return out

    def _largest(self, steps=10):
        """The largest eigenvalue of (columns)^{-1} A, by ``steps`` of the Lanczos method in the
        inner product of ``A`` (in which that operator is symmetric), started from the vector of
        its largest Ritz value at the linearization point before.

        The power method took it for less than it is where its modes are a few columns wide
        (steep beds): three steps a linearization point gave 1.7, 1.8, ... 3.2 over eleven
        points of one solve, still rising, with a Ritz value of the two-level method below
        zero.  A step is a product with ``A`` and a solve on the columns."""
        cp = self.cp
        if self._power is None:
            self._power = cp.random.default_rng(7 + self.comm.rank).standard_normal(self.nu)
        v = self._power
        Av = self.apply_A(v)
        nrm = np.sqrt(self.dot(v, Av))
        v, Av = v / nrm, Av / nrm
        V, alphas, betas = [v.astype(cp.float32)], [], []
        v_prev, beta = None, 0.0
        for _ in range(steps):
            w = self.columns_solve(Av)
            alpha = self.dot(w, Av)
            alphas.append(alpha)
            w = w - alpha * v
            if v_prev is not None:
                w -= beta * v_prev
            Aw = self.apply_A(w)
            b2 = self.dot(w, Aw)
            if b2 <= 1e-24 * max(alpha * alpha, 1e-300):
                break
            beta = np.sqrt(b2)
            betas.append(beta)
            v_prev, v, Av = v, w / beta, Aw / beta
            V.append(v.astype(cp.float32))
        k = len(alphas)
        T = np.diag(alphas) + np.diag(betas[:k - 1], 1) + np.diag(betas[:k - 1], -1)
        ev, Y = np.linalg.eigh(T)
        top = cp.zeros(self.nu)
        for i in range(k):
            top += float(Y[i, -1]) * V[i]
        self._power = top
        return float(ev[-1])

    def smooth(self, r, z=None):
        """The smoother: ``self.sweeps`` steps of the Chebyshev iteration on the velocity block
        with the solves on the columns in the place of a preconditioner, started from ``z``;
        one sweep is the damped solve on the columns.

        The columns leave a mode that varies along them and is smooth across them, which the
        collapsed problem does not hold either, damped by a factor near one where the cells
        are no wider than the ice is thick: a few Chebyshev steps on the upper part of the
        spectrum (down to ``1 / smooth_range`` of its top) take it down instead."""
        res = r if z is None else r - self.apply_A(z)
        if self.sweeps <= 1:
            d = getattr(self, "damping_now", self.damping) * self.columns_solve(res)
            return d if z is None else z + d
        lmax = 1.1 * self.lmax
        lmin = lmax / self.smooth_range
        theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
        sigma = theta / delta
        rho = 1.0 / sigma
        d = self.columns_solve(res) / theta
        x = d if z is None else z + d
        for _ in range(self.sweeps - 1):
            res = res - self.apply_A(d)
            rho1 = 1.0 / (2.0 * sigma - rho)
            d = rho1 * rho * d + (2.0 * rho1 / delta) * self.columns_solve(res)
            rho = rho1
            x = x + d
        return x

    def velocity(self, r):
        """The two-level method of the velocity block: columns, collapsed, columns."""
        z = self.smooth(r)
        z = z + self.coarse(self._coarse_residual(lambda: r - self.apply_A(z)))
        return self.smooth(r, z)

    def _divergence(self, loc, eps2):
        """The element matrices of ``B`` (it does not depend on the state), in single
        precision: what the preconditioner uses, where a product with them is ten times
        faster than a pass of the kernels and the probing asks for hundreds."""
        cp = self.cp
        self.Be = cp.empty((self.ne, self.gk.tables[P].nd_total, self.gk.tables[U].nd_total), dtype=cp.float32)
        for g_, a, b, Be in self.pb.kernel.element_matrix_chunks(Q, U, loc, params=(eps2,)):
            self.Be[a:b] = cp.from_dlpack(Be)
        self.eu_c, self.ep_c = cp.from_dlpack(self.eu), cp.from_dlpack(self.ep)

    def fast_B(self, xu):
        """``B x`` with the stored element matrices."""

        cp, cq = self.cp, self.cq
        tail = xu.shape[1:]
        xe = self._local_u(xu)[self.eu_c].astype(cp.float32)
        ye = cp.matmul(self.Be, xe.reshape(xe.shape[:2] + (-1,))).reshape(xe.shape[:1] + (-1,) + tail).astype(cp.float64)
        a = cp.zeros((cq.ncl * cq.L,) + tail)
        _scatter_add(self.cp, a, self.ep_c, ye)
        return cq.reduce(a.reshape((cq.ncl, cq.L) + tail))[:cq.nco].reshape((-1,) + tail)

    def fast_Bt(self, xp):
        """``B^T x`` with the stored element matrices."""

        cp, cu = self.cp, self.cu
        tail = xp.shape[1:]
        xe = self._local_p(xp)[self.ep_c].astype(cp.float32)
        # (x^T B_e)^T, not B_e^T x: matmul makes a transposed operand contiguous first, and that copy of B_e is
        # the size of B_e itself (4.4 GB a rank at 1 km on 32 GPUs; job 14055 ran out of device memory on it)
        ye = cp.matmul(xe.reshape(xe.shape[:2] + (-1,)).transpose(0, 2, 1), self.Be).transpose(0, 2, 1)
        ye = ye.reshape(xe.shape[:1] + (-1,) + tail).astype(cp.float64, order="C")
        a = cp.zeros((cu.ncl * cu.L * 3,) + tail)
        _scatter_add(self.cp, a, self.eu_c, ye)
        return cu.reduce(a.reshape((cu.ncl, cu.L, 3) + tail))[:cu.nco].reshape((-1,) + tail)

    def schur(self, q):
        """``B D^{-1} B^T q``: the Schur complement of the columns."""
        return self.fast_B(self.columns_solve(self.fast_Bt(q)))

    def _patches(self):
        """Where the columns of pressure nodes stand to each other: for every owned column
        the eight around it (the patch), and for every colour of a 5 x 5 colouring of the
        lattice which block of the Schur complement a product with that colour gives."""
        cp, cq = self.cp, self.cq
        K = 1 << 31
        key = cq.ix * K + cq.iy
        order = np.argsort(key)
        skey = key[order]
        ix, iy = cq.ix[:cq.nco], cq.iy[:cq.nco]
        nbr = np.empty((cq.nco, 9), dtype=np.int64)
        for k, (a, b) in enumerate((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
            want = (ix + a) * K + (iy + b)
            pos = np.minimum(np.searchsorted(skey, want), max(skey.size - 1, 0))
            nbr[:, k] = np.where(skey[pos] == want, order[pos], cq.ncl) if skey.size else cq.ncl
        self.nbr = cp.asarray(nbr)                           # ncl: no such column on this rank
        cx, cy = np.meshgrid(np.arange(5), np.arange(5), indexing="ij")
        dx = (cx.ravel()[:, None] - ix[None, :] + 2) % 5 - 2
        dy = (cy.ravel()[:, None] - iy[None, :] + 2) % 5 - 2
        self.slot = cp.asarray(((dx + 2) * 5 + dy + 2).astype(np.int32))       # (25 colours, nco)
        self.colour = cp.asarray((ix % 5) * 5 + iy % 5)
        self.has_colour = [bool(self.comm.allreduce(int(np.sum((ix % 5) * 5 + iy % 5 == c)))) for c in range(25)]

    def _probe(self):
        """The Schur complement of the columns, ``B D^{-1} B^T``, on patches of 3 x 3 columns
        of pressure nodes, inverted.

        Its blocks between columns (two that share a column of velocity nodes: up to two
        cells apart each way) come from products with vectors that are one on one level of
        every fifth column each way; a patch's matrix is put together from them, inverted,
        and the rows of its centre column kept (restricted additive Schwarz).  The modes the
        pressure mass misses live on a column near the bed and its neighbours, and a patch
        holds them."""
        cp, cq = self.cp, self.cq
        L = cq.L
        if not hasattr(self, "nbr"):
            self._patches()
        blocks = cp.zeros((cq.ncl + 1, 25, L, L), dtype=self.block_dtype)      # the last: no column
        rows = cp.arange(cq.nco)
        # several levels of a colour in one product: most of a product's time is the pass
        # over the element matrices of B and the launches of the solves on the columns, and
        # both serve every vector of a product (about 1.7 kB an element and vector meanwhile).
        # As many on every rank, by the rank with the most elements: the ranks exchange the
        # rims of their columns inside a product
        nk = max(1, min(L, int(self.probe_bytes // (1700 * max(allreduce(self.comm, self.ne, MPI.MAX), 1)))))
        # one product less where that takes a tenth more memory at the most: 25 levels at 12 a
        # product are products of 13 and 12, not of 12, 12 and 1
        products = -(-L // nk)
        if products > 1 and -(-L // (products - 1)) <= 1.1 * nk:
            nk = -(-L // (products - 1))
        for c in range(25):
            if not self.has_colour[c]:
                continue
            sel = self.colour == c
            for k in range(0, L, nk):
                ks = cp.arange(k, min(k + nk, L))
                q = cp.zeros((cq.nco, L, ks.size))
                q[:, ks, cp.arange(ks.size)] = sel[:, None]
                y = self.schur(q.reshape(-1, ks.size)).reshape(cq.nco, L, ks.size)
                blocks[rows, self.slot[c], :, k:k + ks.size] = y.astype(blocks.dtype)
                self.probes += int(ks.size)
        cq.fill(blocks[:cq.ncl])
        # the patches, a few thousand at a time
        P9 = 9 * L
        self.pmid = cp.empty((cq.nco, L, P9), dtype=self.block_dtype)
        offs = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        step = max(1, int(self.patch_bytes // (3 * 8 * P9 * P9)))
        eye = cp.eye(L)
        for s in range(0, cq.nco, step):
            e = min(s + step, cq.nco)
            nb = self.nbr[s:e]
            Pm = cp.zeros((e - s, 9, L, 9, L))                  # double: the inverse is taken in it
            for i, (a, b) in enumerate(offs):
                there = nb[:, i] < cq.ncl
                for j, (a2, b2) in enumerate(offs):
                    Pm[:, i, :, j, :] = blocks[nb[:, i], (a2 - a + 2) * 5 + (b2 - b + 2)]
                    # a column that is not there: nothing to or from it, one on its diagonal
                    Pm[:, i, :, j, :] *= (there & (nb[:, j] < cq.ncl))[:, None, None]
                Pm[:, i, :, i, :] += (~there)[:, None, None] * eye[None]
            inv = cp.linalg.inv(Pm.reshape(e - s, P9, P9))
            self.pmid[s:e] = inv[:, 4 * L:5 * L, :]
            del Pm, inv
        del blocks

    def schur_solve(self, r):
        """The Schur complement's part of the preconditioner: on every patch of 3 x 3 columns
        of pressure nodes the columns' Schur complement solved, the centre column kept."""
        t0 = time.time()
        cp, cq = self.cp, self.cq
        a = cp.zeros((cq.ncl + 1, cq.L))
        a[:cq.nco] = r.reshape(cq.nco, cq.L)
        cq.fill(a[:cq.ncl])
        z = (self.pmid @ a[self.nbr].reshape(cq.nco, 9 * cq.L, 1).astype(self.pmid.dtype)).reshape(-1)
        self.settle()
        self.times["schur"] += time.time() - t0
        return z.astype(cp.float64)

    def dots(self, V, w):
        """The dot products of the rows of ``V`` (a few, each as long as ``w``) with ``w``, this
        rank's part: sums over stretches of 1024 entries, then the sum of those.

        ``V @ w`` is one call of the card's BLAS, and AMD's takes one thread a row for it:
        170 ms for 4 to 40 rows of 4.7 million unknowns on an MI210 (0.37 s of an iteration's
        0.60 on an MI250X), which was more than the rest of a Krylov iteration.  In two stages every stretch has a thread: 0.3 to 2 ms
        (and a product of two vectors 0.2 ms where ``a @ b`` takes 8)."""
        B = 1024
        k, n = V.shape
        main = n - n % B
        h = self.cp.zeros(k)
        if main:
            h += self._rowdot(V[:, :main].reshape(k, -1, B), w[:main].reshape(1, -1, B), axis=2).sum(axis=1)
        if main < n:
            h += self._rowdot(V[:, main:], w[None, main:], axis=1)
        return h

    def dot(self, a, b):
        return allreduce(self.comm, float(self.dots(a[None, :], b)[0]))

    def precondition(self, r):
        self._inside = getattr(self, "_inside", 0) + 1         # its products may be in single precision (_low)
        try:
            return self._precondition_modes(r)
        finally:
            self._inside -= 1

    def _precondition_modes(self, r):
        if self._modes is not None and self._AZ is not None:
            # the coarse space of ``set_coarse_modes``, with the preconditioner as in A-DEF1:
            # z = M (r - A Z c) + Z c, c = E^-1 Z^T r
            cp = self.cp
            h = np.empty(self._modes.shape[0])
            self.comm.Allreduce(cp.asnumpy(self.dots(self._modes, r)), h)
            c = cp.asarray(self._Einv @ h)
            return self._precondition(r - _rows(c, self._AZ)) + _rows(c, self._modes)
        return self._precondition(r)

    def _precondition(self, r):
        zu = self.velocity(r[:self.nu])
        zp = -self.schur_solve(r[self.nu:] - self.fast_B(zu))
        return self.cp.concatenate([zu, zp])

    def set_coarse_modes(self, Z):
        """A coarse space for the preconditioner: the rows of ``Z`` (in the solver's layout, the pressure's part
        zero), e.g. the rigid in-plane motions of floating tongues held at one end, which the lines and the
        collapsed problem leave nearly unresolved (2026-11-24: at the converged 2 km state the slow mode of the
        preconditioned operator lay on a tongue in Lutzow-Holm Bay and on the Drygalski Ice Tongue).  Combined with
        the preconditioner M as in A-DEF1 (Tang, Nabben, Vuik and Erlangga, 2009: M^-1 P + Q, P = I - A Q), z = M (r - A Z c) + Z c with
        c = E^-1 Z^T r and E = Z^T A Z; A Z is made at every ``factorize`` (one product a row) and kept, so an
        application costs a few dot products more.  ``None`` removes it."""
        self._modes = None if Z is None else Z
        self._AZ = self._Einv = None

    def _modes_setup(self):
        """A Z and E^-1 at the current linearization point (``set_coarse_modes``)."""
        cp = self.cp
        Z = self._modes
        k = Z.shape[0]
        AZ = cp.stack([self.apply(z) for z in Z])
        E = np.empty((k, k))
        for i in range(k):
            h = np.empty(k)
            self.comm.Allreduce(cp.asnumpy(self.dots(Z, AZ[i])), h)
            E[:, i] = h
        self._AZ, self._Einv = AZ, np.linalg.inv(E)
        if self.verbose:
            ev = np.linalg.eigvals(0.5 * (E + E.T))
            print("      coarse modes: %d, Z^T A Z eigenvalues %.3g .. %.3g" % (k, ev.real.min(), ev.real.max()), flush=True)

    # ---------------------------------------------------------------- solve
    def fgmres(self, b, x0=None):
        """Flexible GMRES with restarts, the orthogonalization twice (classical
        Gram-Schmidt, one reduction a pass); returns the solution and the iterations."""
        if self.deflate > 0:
            return self._fgcrodr(b, x0)
        cp, comm, m = self.cp, self.comm, self.restart
        n = b.size
        x = cp.zeros(n) if x0 is None else x0.copy()
        bnorm = np.sqrt(self.dot(b, b))
        if bnorm == 0.0:
            return x, 0, 0.0
        Vb = cp.empty((m + 1, n))
        Zb = cp.empty((m, n))
        total = 0
        rel = 1.0
        late = False
        kept = []                             # the corrections of the cycles before, the newest last
        self._Zb = Zb
        while total < self.maxit:
            r = b - self.apply(x) if (x0 is not None or total) else b.copy()
            beta = np.sqrt(self.dot(r, r))
            rel = beta / bnorm
            if rel <= self.rtol:
                break
            Vb[0] = r / beta
            H = np.zeros((m + 1, m))
            gvec = np.zeros(m + 1)
            gvec[0] = beta
            k = 0
            for k in range(m):
                j = k - (m - len(kept))
                z = kept[j] if j >= 0 else self.precondition(Vb[k])
                Zb[k] = z
                w = self.apply(z)
                t0 = time.time()
                h = np.empty(k + 1)
                for _ in range(2):
                    # MPI's own reduction, on a buffer: mpi4py's allreduce pickles the array and
                    # sends it up and down a tree of the ranks, rank by rank
                    comm.Allreduce(cp.asnumpy(self.dots(Vb[:k + 1], w)), h)
                    w -= _lincomb(h, Vb[:k + 1])
                    H[:k + 1, k] += h
                H[k + 1, k] = np.sqrt(self.dot(w, w))
                Vb[k + 1] = w / H[k + 1, k]
                self.settle()
                self.times["orthogonalization"] += time.time() - t0
                total += 1
                y, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], gvec[:k + 2], rcond=None)
                rel = float(np.linalg.norm(H[:k + 2, :k + 1] @ y - gvec[:k + 2])) / bnorm
                if self.verbose and (total % 10 == 0):
                    print("      fgmres %3d: %.2e" % (total, rel), flush=True)
                # out of time (rank 0's clock): what there is goes back, an inexact Newton step
                late = self.deadline is not None and comm.bcast(time.time() > self.deadline if comm.rank == 0 else None)
                stop = rel <= self.rtol or total >= self.maxit or late
                if getattr(self, "_diag", False) and (total % 10 == 0 or stop or k == m - 1):
                    self._diag_print(total, Vb, H, gvec, y, k, b, stop or k == m - 1)
                if stop:
                    break
            dx = _lincomb(y, Zb[:k + 1])
            x += dx
            if rel <= self.rtol or late:
                break
            if self.augment:
                dn = np.sqrt(self.dot(dx, dx))
                if dn > 0.0:
                    kept = (kept + [dx / dn])[-self.augment:]
        self.timed_out = bool(late)
        return x, total, rel

    def _fgcrodr(self, b, x0=None):
        """Flexible GCRO with deflated restarting (GCRO-DR of Parks, de Sturler, Mackey, Johnson and Maiti, 2006, in the
        flexible form of Carvalho, Gratton, Lago and Vasseur, 2011).  Between cycles it keeps ``k = deflate`` vectors U
        and C = A U, C orthonormal, spanning the harmonic Ritz vectors of the preconditioned operator's smallest
        harmonic Ritz values on the space searched so far; at a restart it takes the residual's part along C out
        exactly, and the next cycle's Krylov space is built orthogonal to C.  A mode that the preconditioned operator
        nearly annihilates (a piece of floating ice that almost nothing holds: a Ritz value at 0.000 cycle after
        cycle, restarted FGMRES stalled at 0.99 of the first residual) is solved for once and stays solved.  The
        harmonic Ritz problem is the preconditioned operator's (A M [Ut, V] = [C, V] G, Ut the Arnoldi side of U:
        with the solution side, A [U, Z], it would pick the smallest eigenvalues of A itself, a different and here
        useless set).  The space is renewed at the end of every solve too, and kept for the next, its images taken
        again with that solve's operator (a Newton iteration's matrices change little)."""
        cp, comm, m, kd = self.cp, self.comm, self.restart, self.deflate
        n = b.size
        x = cp.zeros(n) if x0 is None else x0.copy()
        bnorm = np.sqrt(self.dot(b, b))
        if bnorm == 0.0:
            return x, 0, 0.0
        Vb = cp.empty((m + 1, n))
        Zb = cp.empty((m, n))
        self._Zb = Zb
        U = C = Ut = None
        if self.deflate_recycle and self._defl_U is not None and self._defl_U.shape[1] == n:
            # the vectors of the solve before, with this operator: C = A U made orthonormal
            U, Ut = self._defl_U, self._defl_Ut
            C = cp.stack([self.apply(u) for u in U])
            U, C, Ut = self._orthonormal_images(U, C, Ut)
        total, rel, late = 0, 1.0, False
        while total < self.maxit:
            r = b - self.apply(x) if (x0 is not None or total or U is not None) else b.copy()
            kc = 0 if C is None else C.shape[0]
            if kc:
                cr = np.empty(kc)
                comm.Allreduce(cp.asnumpy(self.dots(C, r)), cr)
                x += _lincomb(cr, U)
                r -= _lincomb(cr, C)
            beta = np.sqrt(self.dot(r, r))
            rel = beta / bnorm
            if rel <= self.rtol:
                break
            Vb[0] = r / beta
            H = np.zeros((m + 1, m))
            Bm = np.zeros((kc, m))
            gvec = np.zeros(m + 1)
            gvec[0] = beta
            k, y = 0, np.zeros(1)
            for k in range(m):
                z = self.precondition(Vb[k])
                Zb[k] = z
                w = self.apply(z)
                t0 = time.time()
                for _ in range(2):
                    # one reduction a pass for C and V together
                    loc = cp.concatenate([self.dots(C, w), self.dots(Vb[:k + 1], w)]) if kc else self.dots(Vb[:k + 1], w)
                    h = np.empty(kc + k + 1)
                    comm.Allreduce(cp.asnumpy(loc), h)
                    if kc:
                        w -= _lincomb(h[:kc], C)
                        Bm[:, k] += h[:kc]
                    w -= _lincomb(h[kc:], Vb[:k + 1])
                    H[:k + 1, k] += h[kc:]
                H[k + 1, k] = np.sqrt(self.dot(w, w))
                Vb[k + 1] = w / H[k + 1, k]
                self.settle()
                self.times["orthogonalization"] += time.time() - t0
                total += 1
                y, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], gvec[:k + 2], rcond=None)
                rel = float(np.linalg.norm(H[:k + 2, :k + 1] @ y - gvec[:k + 2])) / bnorm
                if self.verbose and (total % 10 == 0):
                    print("      fgmres %3d: %.2e" % (total, rel), flush=True)
                late = self.deadline is not None and comm.bcast(time.time() > self.deadline if comm.rank == 0 else None)
                stop = rel <= self.rtol or total >= self.maxit or late
                if getattr(self, "_diag", False) and (total % 10 == 0 or stop or k == m - 1):
                    self._diag_print(total, Vb, H, gvec, y, k, b, stop or k == m - 1)
                if stop:
                    break
            mk = k + 1
            # x + Z y - U B y: A (Z y - U B y) = (V H + C B) y - C B y = V H y
            dx = _lincomb(y, Zb[:mk])
            if kc:
                dx -= _lincomb(Bm[:, :mk] @ y, U)
            x += dx
            if rel <= self.rtol or late:
                # the space for the next solve, from this cycle too (a cycle not twice its size gives little)
                if self.deflate_recycle and not late and mk >= 2 * kd:
                    U, C, Ut = self._deflation_space(U, C, Ut, Zb[:mk], Vb[:mk + 1], H[:mk + 1, :mk], Bm[:, :mk], kd)
                break
            U, C, Ut = self._deflation_space(U, C, Ut, Zb[:mk], Vb[:mk + 1], H[:mk + 1, :mk], Bm[:, :mk], kd)
        if self.deflate_recycle:
            self._defl_U, self._defl_Ut = U, Ut
        self.timed_out = bool(late)
        return x, total, rel

    def _orthonormal_images(self, U, C, Ut):
        """U, C = A U and Ut with C's rows made orthonormal (C C^T = Q w Q^T, all three times w^-1/2 Q^T); rows that
        are dependent are dropped."""
        cp, comm = self.cp, self.comm
        k = C.shape[0]
        G = np.empty((k, k))
        comm.Allreduce(cp.asnumpy(cp.stack([self.dots(C, c) for c in C])), G)
        w, Q = np.linalg.eigh(0.5 * (G + G.T))
        keep = w > 1e-12 * max(w.max(), 1e-300)
        T = cp.asarray((Q[:, keep] / np.sqrt(w[keep])).T)  # rows T C orthonormal
        return _rows(T, U), _rows(T, C), _rows(T, Ut)

    def _deflation_space(self, U, C, Ut, Z, V, Hb, Bm, kd):
        """The next U, C, Ut.  With the cycle's A [U; Z]^T = [C; V]^T G, G = [[I, B], [0, H]], and the preconditioned
        operator's form of it, A M [Ut; V_m]^T = [C; V]^T G (exact for a fixed preconditioner, U = M Ut), the
        harmonic Ritz vectors p of G^T G p = theta G^T ([C; V] [Ut; V_m]^T) p of the ``kd`` smallest |theta| (real
        and imaginary parts of a complex pair both), then G P = Q R: C = Q^T [C; V] (orthonormal),
        U = (P R^-1)^T [U; Z], Ut = (P R^-1)^T [Ut; V_m].  The matrix on the right is [[C Ut^T, 0], [V Ut^T, I; 0]]
        (V is orthonormal and orthogonal to C): only its first kc columns need dots."""
        import scipy.linalg

        cp, comm = self.cp, self.comm
        kc = 0 if C is None else C.shape[0]
        mk = Z.shape[0]
        nw = kc + mk
        G = np.zeros((nw + 1, nw))
        if kc:
            G[:kc, :kc] = np.eye(kc)
            G[:kc, kc:] = Bm
        G[kc:, kc:] = Hb
        Mt = np.zeros((nw + 1, nw))
        Mt[kc + np.arange(mk), kc + np.arange(mk)] = 1.0
        if kc:
            # [C; V] Ut^T: the dots of every row of C and V with every row of Ut, one reduction
            Mloc = cp.asnumpy(cp.stack([cp.concatenate([self.dots(C, u), self.dots(V, u)]) for u in Ut], axis=1))
            Mu = np.empty_like(Mloc)
            comm.Allreduce(Mloc, Mu)
            Mt[:, :kc] = Mu
        theta, P = scipy.linalg.eig(G.T @ G, G.T @ Mt)
        ok = np.isfinite(theta)
        order = np.argsort(np.abs(theta[ok]))
        P = P[:, ok][:, order]
        th = theta[ok][order]
        cols = []
        i = 0
        while len(cols) < kd and i < P.shape[1]:
            cols.append(np.real(P[:, i]))
            if abs(np.imag(th[i])) > 1e-12 * max(abs(th[i]), 1e-300):
                cols.append(np.imag(P[:, i]))                    # its conjugate is the next: skip it
                i += 1
            i += 1
        Pr, _ = np.linalg.qr(np.stack(cols, axis=1))
        Q, R = np.linalg.qr(G @ Pr)
        d = np.abs(np.diag(R))
        keep = d > 1e-12 * max(d.max(), 1e-300)
        Q, R, Pr = Q[:, keep], R[np.ix_(keep, keep)], Pr[:, keep]
        Pinv = Pr @ np.linalg.inv(R)
        Cn = _rows(Q[kc:].T, V)
        Un = _rows(Pinv[kc:].T, Z)
        Utn = _rows(Pinv[kc:].T, V[:mk])
        if kc:
            Cn += _rows(Q[:kc].T, C)
            Un += _rows(Pinv[:kc].T, U)
            Utn += _rows(Pinv[:kc].T, Ut)
        if self.verbose:
            print("      deflation: %d vectors, harmonic Ritz values %s" % (Cn.shape[0], " ".join("%.3g" % abs(t) for t in th[:kd])), flush=True)
        return Un, Cn, Utn

    def _diag_weights(self):
        """For ``HM_KRYLOV_DIAG``: weights in which a residual is close to the energy of its error,
        ``1 / sqrt(a_ii)`` on the velocity (the diagonal of its block) and ``1 / sqrt(s_ii)`` on the
        pressure with ``s_ii = sum_j B_ij^2 / a_jj`` taken element by element.  The plain norm
        counts a row of the bed's penalty (1e6) a thousand times what its error is worth."""

        cp, cq = self.cp, self.cq
        du = cp.maximum(self._diag_u, 1e-300)
        xe = (1.0 / self._local_u(du))[self.eu_c].astype(cp.float32)
        ye = cp.matmul(self.Be ** 2, xe.reshape(xe.shape[0], -1, 1)).reshape(xe.shape[0], -1).astype(cp.float64)
        a = cp.zeros(cq.ncl * cq.L)
        _scatter_add(self.cp, a, self.ep_c, ye)
        sp = cq.reduce(a.reshape(cq.ncl, cq.L))[:cq.nco].ravel()
        self._W = cp.concatenate([1.0 / cp.sqrt(du), 1.0 / cp.sqrt(cp.maximum(sp, 1e-300))])

    def _diag_print(self, total, Vb, H, gvec, y, k, b, end):
        """For ``HM_KRYLOV_DIAG``: the residual of the iterate in the plain norm by its parts and in
        the weighted norm; at the end of a cycle the Ritz values of the preconditioned operator."""
        cp = self.cp
        c = gvec[:k + 2] - H[:k + 2, :k + 1] @ y
        res = _lincomb(c, Vb[:k + 2])
        W, nu = self._W, self.nu
        bn = np.sqrt(self.dot(b, b))
        wr, wb = W * res, W * b
        wbn = np.sqrt(self.dot(wb, wb))
        vals = (total, np.sqrt(self.dot(res, res)) / bn, np.sqrt(self.dot(res[:nu], res[:nu])) / bn,       # every rank: reductions
                np.sqrt(self.dot(res[nu:], res[nu:])) / bn, np.sqrt(self.dot(wr, wr)) / wbn,
                np.sqrt(self.dot(wr[:nu], wr[:nu])) / wbn, np.sqrt(self.dot(wr[nu:], wr[nu:])) / wbn)
        if self.comm.rank == 0:
            print("      diag %3d: plain %.2e (velocity %.2e, pressure %.2e); weighted %.2e (velocity %.2e, pressure %.2e)"
                  % vals, flush=True)
        folder = os.environ.get("HM_DUMP_RITZ")
        if end and folder and k + 1 >= 20 and getattr(self, "_ritz_dumps", 0) < 5:
            # the directions of the smallest Ritz values: v with A M v = lambda v nearly (what the
            # preconditioner corrects lambda of), and M v, column by column
            ev, Y = np.linalg.eig(H[:k + 1, :k + 1])
            o = np.argsort(np.abs(ev))
            c_ = getattr(self, "_ritz_dumps", 0)
            self._ritz_dumps = c_ + 1
            for i in range(min(3, k + 1)):
                yv = np.real(Y[:, o[i]])
                self._dump_vector(folder, "ritz%d_v%d" % (c_, i), _lincomb(yv, Vb[:k + 1]), float(np.real(ev[o[i]])))
                self._dump_vector(folder, "ritz%d_z%d" % (c_, i), _lincomb(yv, self._Zb[:k + 1]), float(np.real(ev[o[i]])))
        if end and self.comm.rank == 0:
            ev = np.linalg.eigvals(H[:k + 1, :k + 1])
            o = np.argsort(np.abs(ev))
            print("      ritz (%d): %d with a negative real part, %d below 0.1, %d below 0.3 in size; smallest %s; largest %s"
                  % (k + 1, int(np.sum(ev.real < 0)), int(np.sum(np.abs(ev) < 0.1)), int(np.sum(np.abs(ev) < 0.3)),
                     " ".join("%.3f%+.3fi" % (e.real, e.imag) for e in ev[o[:8]]),
                     " ".join("%.2f%+.2fi" % (e.real, e.imag) for e in ev[o[-4:]])), flush=True)

    def _dump_vector(self, folder, name, vec, value=0.0):
        """A vector of the system column by column, one file a rank: the norm of each velocity
        component and of the pressure on every owned column, the velocity's by level, the
        columns' places on the lattice and whether they float (``value``: a number kept with it)."""
        cp, cu, cq = self.cp, self.cu, self.cq
        if self.comm.rank == 0:
            os.makedirs(folder, exist_ok=True)
        self.comm.Barrier()
        vu, vp = vec[:self.nu].reshape(cu.nco, cu.L, 3), vec[self.nu:].reshape(cq.nco, cq.L)
        fl = (np.zeros(cu.nco, bool) if self.float_cols is None else cp.asnumpy(self.float_cols).astype(bool))
        ru, rp = cp.asnumpy(cp.sqrt((vu ** 2).sum(axis=1))), cp.asnumpy(cp.sqrt((vp ** 2).sum(axis=1)))
        ru, rp = ru.astype(np.float32), rp.astype(np.float32)
        np.savez(os.path.join(folder, "%s_%05d.npz" % (name, self.comm.rank)), ru=ru, bu=ru, rp=rp, bp=rp,
                 ru_level=cp.asnumpy(cp.sqrt((vu ** 2).sum(axis=(0, 2)))), rp_level=cp.asnumpy(cp.sqrt((vp ** 2).sum(axis=0))),
                 ix=cu.ix[:cu.nco], iy=cu.iy[:cu.nco], pix=cq.ix[:cq.nco], piy=cq.iy[:cq.nco], floating=fl, value=value)

    def _dump_residual(self, rhs, sol):
        """With ``HM_DUMP_RESIDUAL=<folder>``, after a solve that stopped short of its tolerance:
        where the residual is left, column by column (the norm of the velocity's and of the
        pressure's on each owned column, those of the right-hand side, the columns' places on the
        lattice and whether they float), one file a rank and solve."""
        cp, cu, cq = self.cp, self.cu, self.cq
        folder = os.environ["HM_DUMP_RESIDUAL"]
        k = getattr(self, "_dumped_res", 0)
        self._dumped_res = k + 1
        if self.comm.rank == 0:
            os.makedirs(folder, exist_ok=True)
        self.comm.Barrier()
        res = rhs - self.apply(sol)
        ru, bu = res[:self.nu].reshape(cu.nco, cu.L, 3), rhs[:self.nu].reshape(cu.nco, cu.L, 3)
        rp, bp = res[self.nu:].reshape(cq.nco, cq.L), rhs[self.nu:].reshape(cq.nco, cq.L)
        fl = (np.zeros(cu.nco, bool) if self.float_cols is None else cp.asnumpy(self.float_cols).astype(bool))
        np.savez(os.path.join(folder, "res%d_%05d.npz" % (k, self.comm.rank)),
                 ru=cp.asnumpy(cp.sqrt((ru ** 2).sum(axis=1))), bu=cp.asnumpy(cp.sqrt((bu ** 2).sum(axis=1))),
                 ru_level=cp.asnumpy(cp.sqrt((ru ** 2).sum(axis=(0, 2)))),
                 rp=cp.asnumpy(cp.sqrt((rp ** 2).sum(axis=1))), bp=cp.asnumpy(cp.sqrt((bp ** 2).sum(axis=1))),
                 ix=cu.ix[:cu.nco], iy=cu.iy[:cu.nco], pix=cq.ix[:cq.nco], piy=cq.iy[:cq.nco], floating=fl)

    def solve_incremental(self, x, b):
        self.rtol = self.rtol_tight
        return self.solve(x, b)

    def solve(self, x, b):
        """The system at the state of the last ``factorize``; ``x`` and ``b`` are the
        problem's vectors (true dofs)."""
        t0 = time.time()
        before, nc = dict(self.times), len(self.coarse_its)
        cp, nv = self.cp, self.pb.nv
        ba = cp.asarray(np.asarray(b.array))
        rhs = cp.concatenate([self.to_layout_u(ba[:nv]), self.to_layout_p(ba[nv:])])
        self._bnorms.append(float(np.sqrt(self.dot(rhs, rhs))))
        rebuild_s, fresh_part = 0.0, None
        if self._reused_now and self._ref is not None:
            saved = self.maxit
            self.maxit = min(saved, max(2 * self._ref[0] + 10, 20))
            try:
                sol, its, rel = self.fgmres(rhs)
            finally:
                self.maxit = saved
            if rel > self.rtol and not self.timed_out:
                # the kept preconditioner is not good enough here: made anew at this point, the solve goes on
                if self.verbose:
                    print("      fgmres: %d iterations with the kept preconditioner reached %.1e only; made anew"
                          % (its, rel), flush=True)
                tb = time.time()
                self._force_build = True
                try:
                    self.factorize(self._stash)
                finally:
                    self._force_build = False
                rebuild_s = time.time() - tb
                self.reuse_fallbacks += 1
                sol, its2, rel = self.fgmres(rhs, x0=sol)
                fresh_part = its2
                its += its2
        else:
            sol, its, rel = self.fgmres(rhs)
        if rel > self.rtol and os.environ.get("HM_DUMP_RESIDUAL"):
            self._dump_residual(rhs, sol)
        x.array[:nv] = cp.asnumpy(self.from_layout_u(sol[:self.nu]))
        x.array[nv:] = cp.asnumpy(self.from_layout_p(sol[self.nu:]))
        self.iterations.append(int(its))
        self.reached.append(float(rel))
        # the fall of the residual per iteration (log; 0 for a solve with nothing to do): ``_may_reuse``'s measure,
        # of the preconditioner that finished the solve
        n_last = fresh_part if fresh_part is not None else its
        self.rates.append(float(np.log(max(float(rel), 1e-300)) / n_last) if n_last > 0 else 0.0)
        if self._since_build is not None:
            if self._since_build == 0 and self._ref is None:
                self._ref = (int(n_last), self.rates[-1])
            self._since_build += 1
        if len(self.iterations) == 1:
            _return_kernels(self.comm, self._kernel_folders)
        if rel > self.rtol and self.comm.rank == 0:
            print("    FGMRES stopped at %d iterations, residual %.2e of the first%s"
                  % (its, rel, " (out of time)" if self.timed_out else ""), flush=True)
        self.times["solve"] += time.time() - t0 - rebuild_s
        if self.verbose:
            d = {k: self.times[k] - before[k] for k in ("passes", "coarse", "columns", "schur")}
            print("      fgmres: %d iterations to %.1e in %.1f s (passes %.1f s, collapsed solves %.1f s with %.1f iterations "
                  "each, columns %.1f s, patches %.1f s)"
                  % (its, self.rtol, time.time() - t0, d["passes"], d["coarse"],
                     float(np.mean(self.coarse_its[nc:])) if len(self.coarse_its) > nc else 0.0, d["columns"], d["schur"]), flush=True)
        return x

    def describe(self):
        it = np.array(self.iterations) if self.iterations else np.zeros(1)
        return {"solver": "fgmres, matrix-free, columns and collapsed", "rtol": self.rtol_tight,
                "rtol_loose": self.rtol_loose if self.forcing else None, "solves": len(self.iterations),
                "iterations_mean": float(it.mean()), "iterations_max": int(it.max()),
                "iterations": [int(i) for i in self.iterations],
                "coarse_iterations_mean": float(np.mean(self.coarse_its)) if self.coarse_its else 0.0,
                "probes": int(self.probes), "sweeps": self.sweeps, "largest_eigenvalue": self.lmax,
                "setup_every": self.setup_every, "setups": int(self.factorizations), "setups_reused": int(self.reused),
                "setups_reuse_failed": int(self.reuse_fallbacks),
                "columns": int(self.cu.starts[-1]), "levels": int(self.cu.L),
                "collapsed_unknowns": 3 * int(self.cu.starts[-1]), "times": dict(self.times)}
