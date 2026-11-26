# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""The monolithic Jacobian ``[[A, B^T], [B, 0]]`` as the direct solver's CSR, without hypre's
triple products and block gluing.

On an adapted mesh (``adaptive.AdaptedColumns``) the hanging nodes make the prolongation ``P``
of both spaces a weighted one, so the library assembles each block as ``P^T X P`` with two
hypre products on the host (``hippymfem.fem.parmat._triple``), and the Jacobian then glues the
three blocks into one matrix (``mfem.HypreParMatrixFromBlocks``): together 61 % of a Newton
step of the 5 km inversion (py-spy of job 7560), for values whose places never change.  Here
the places are found once.  Every entry of the three blocks' local-dof accumulators (the
element matrices summed, the bed's and the shelves' faces included) goes to the entries of
the monolithic matrix that ``P^T X P`` makes of it, with the product of the two prolongation
weights.  Each Newton step is then one gather over that map (numba, in threads).  The matrix
is the same, to the order of its sums; its rows are sorted.

One rank (the inversions' runs), and the direct solver (``gpu_direct.CuDSSDirect``), which
takes the CSR as it is (:meth:`HostCSR.host_csr`).
"""
import os
import time

import numba
import numpy as np
import scipy.sparse as sp

#: the contributions sorted at a time while the map is built (memory: about 60 bytes each)
CHUNK = 1 << 25


class HostCSR:
    """A square matrix as host CSR arrays; the pattern is shared by every matrix of one map."""

    __slots__ = ("n", "indptr", "indices", "data")

    def __init__(self, n, indptr, indices, data):
        self.n, self.indptr, self.indices, self.data = int(n), indptr, indices, data

    def host_csr(self):
        return self.n, self.indptr, self.indices, self.data

    def Height(self):
        return self.n

    def to_scipy(self):
        return sp.csr_matrix((self.data, self.indices, self.indptr), shape=(self.n, self.n))


def _int(a, limit):
    """``a`` as 32-bit integers where ``limit`` allows it."""
    return a.astype(np.int32 if limit < np.iinfo(np.int32).max else np.int64, copy=False)


def block_map(indptr, indices, Pt, Pr, chunk=CHUNK):
    """Where the entries of a block's local-dof accumulator go in ``Pt^T X Pr``.

    ``indptr, indices``: the CSR pattern of the block ``X`` over the local dofs (the order of
    its accumulator); ``Pt``, ``Pr``: the test and trial prolongations as scipy CSR (local
    dofs x true dofs).  Returns ``(kptr, kind, gptr, gsrc, gw)``: the pattern of ``Pt^T X Pr``
    (rows over ``Pt``'s true dofs, columns sorted), and for its entry ``e`` the accumulator
    entries ``gsrc[gptr[e]:gptr[e + 1]]`` that sum into it, with the weights ``gw`` (the
    product of the two prolongation weights), in the order of the accumulator."""
    indptr = np.asarray(indptr, dtype=np.int64)
    indices = np.asarray(indices)[:int(indptr[-1])]
    PtT = sp.csr_matrix(Pt.T)                          # true dofs x local dofs
    PtT.sort_indices()
    Pr = sp.csr_matrix(Pr)
    Pr.sort_indices()
    nt, ncol = PtT.shape[0], Pr.shape[1]
    rcount = np.diff(indptr)                           # accumulator entries a local-dof row
    pcount = np.diff(Pr.indptr).astype(np.int64)       # true dofs a trial local dof
    # the contributions a target row receives, to cut the rows into chunks
    c = np.zeros(indices.size + 1, dtype=np.int64)
    np.cumsum(pcount[indices], out=c[1:])
    per_row = c[indptr[1:]] - c[indptr[:-1]]
    del c
    ones = sp.csr_matrix((np.ones(PtT.nnz), PtT.indices, PtT.indptr), shape=PtT.shape)
    per_target = np.rint(ones @ per_row.astype(np.float64)).astype(np.int64)
    edges = np.searchsorted(np.cumsum(per_target), np.arange(chunk, per_target.sum() + chunk, chunk), side="right")
    edges = np.unique(np.concatenate([[0], np.minimum(edges, nt), [nt]]))
    out = dict(kcount=[], kind=[], gcount=[], gsrc=[], gw=[])
    for I0, I1 in zip(edges[:-1], edges[1:]):
        lo, hi = PtT.indptr[I0], PtT.indptr[I1]
        I = np.repeat(np.arange(I0, I1, dtype=np.int64), np.diff(PtT.indptr[I0:I1 + 1]))
        r = PtT.indices[lo:hi].astype(np.int64)
        wi = PtT.data[lo:hi]
        # each (target row, local-dof row) to the accumulator entries of the local-dof row
        cnt = rcount[r]
        k = np.repeat(indptr[r] - (np.cumsum(cnt) - cnt), cnt) + np.arange(int(cnt.sum()), dtype=np.int64)
        I, wi = np.repeat(I, cnt), np.repeat(wi, cnt)
        # each entry's trial local dof to its true dofs
        col = indices[k].astype(np.int64)
        cnt = pcount[col]
        pos = np.repeat(Pr.indptr[col].astype(np.int64) - (np.cumsum(cnt) - cnt), cnt) \
            + np.arange(int(cnt.sum()), dtype=np.int64)
        del col
        I, k = np.repeat(I, cnt), np.repeat(k, cnt)
        w = np.repeat(wi, cnt) * Pr.data[pos]
        J = Pr.indices[pos].astype(np.int64)
        del pos, wi, cnt
        key = (I - I0) * ncol + J
        del I, J
        o = np.argsort(key, kind="stable")             # stable: each entry's sum in the accumulator's order
        key, k, w = key[o], k[o], w[o]
        del o
        new = np.empty(key.size, dtype=bool)
        new[:1] = True
        np.not_equal(key[1:], key[:-1], out=new[1:])
        ukey = key[new]
        out["kcount"].append(np.bincount(ukey // ncol, minlength=int(I1 - I0)))
        out["kind"].append(_int(ukey % ncol, ncol))
        out["gcount"].append(np.diff(np.append(np.flatnonzero(new), new.size)).astype(np.int32))
        out["gsrc"].append(_int(k, int(indptr[-1])))
        # the weights are products of the hanging nodes' interpolation weights (3/8, 3/4, -1/8,
        # 1/2 ...): single precision holds them exactly, at half the memory
        out["gw"].append(w.astype(np.float32) if np.all(w.astype(np.float32) == w) else w)
        del key, new, ukey, k, w
    kcount = np.concatenate(out["kcount"])
    kptr = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum(kcount, out=kptr[1:])
    kind = _int(np.concatenate(out["kind"]), ncol)
    gcount = np.concatenate(out["gcount"])
    gptr = np.zeros(gcount.size + 1, dtype=np.int64)
    np.cumsum(gcount, out=gptr[1:])
    gsrc = _int(np.concatenate(out["gsrc"]), int(indptr[-1]))
    gw = np.concatenate(out["gw"])
    return kptr, kind, _int(gptr, int(gptr[-1])), gsrc, gw


@numba.njit(parallel=True, cache=True)
def _gather(gptr, gsrc, gw, pos, acc, out):
    for e in numba.prange(pos.size):
        s = 0.0
        for g in range(gptr[e], gptr[e + 1]):
            s += gw[g] * acc[gsrc[g]]
        out[pos[e]] = s


def threads():
    """numba's threads: the CPUs this process may run on (a job's, not the node's)."""
    try:
        numba.set_num_threads(max(1, min(numba.config.NUMBA_NUM_THREADS, len(os.sched_getaffinity(0)))))
    except (AttributeError, ValueError):
        pass
    return numba.get_num_threads()


def gather(m, acc, out):
    """``out[pos[e]] = sum_g gw[g] acc[gsrc[g]]`` over the entries ``e`` of a block's map ``m``."""
    _gather(m["gptr"], m["gsrc"], m["gw"], m["pos"], acc, out)


class GalerkinJacobian:
    """The ice sheet's Jacobian as host CSR, assembled through cached maps (the module's doc).

    ``pb``: the ``stokes.IceSheet``; its spaces, element groups and kernel.  The maps are made
    here (``setup_s``), the values by :meth:`assemble` at every linearization point."""

    def __init__(self, pb):
        from hippymfem.common.linalg import hypre_to_scipy
        from hippymfem.fem.csrassemble import plan_block

        if pb.comm.size != 1:
            raise NotImplementedError("GalerkinJacobian: one rank")
        t0 = time.time()
        Vv, Vs, groups = pb.Vv, pb.Vs, pb.batches.groups
        self.plans = dict(A=plan_block(Vv, Vv, groups), Bt=plan_block(Vv, Vs, groups), Bd=plan_block(Vs, Vv, groups))
        for name, p in self.plans.items():
            if p.test_ess is not None or p.trial_ess is not None:
                raise NotImplementedError("GalerkinJacobian: block %s has essential dofs" % name)
        Pv = sp.csr_matrix(hypre_to_scipy(self.plans["A"].Pt))
        Ps = sp.csr_matrix(hypre_to_scipy(self.plans["Bd"].Pt))
        self.nv, self.ns = Pv.shape[1], Ps.shape[1]
        self.n = self.nv + self.ns
        maps = {}
        for name, (Pt, Pr) in dict(A=(Pv, Pv), Bt=(Pv, Ps), Bd=(Ps, Pv)).items():
            pat = self.plans[name].pattern
            maps[name] = block_map(pat.indptr, pat.indices, Pt, Pr)
        kA, kB, kD = maps["A"][0], maps["Bt"][0], maps["Bd"][0]
        # the monolithic rows: a velocity row is A's row and then B^T's (columns past the
        # velocity's), a pressure row B's
        count = np.concatenate([np.diff(kA) + np.diff(kB), np.diff(kD)])
        self.indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(count, out=self.indptr[1:])
        self.nnz = int(self.indptr[-1])
        self.indices = np.empty(self.nnz, dtype=np.int32 if self.n < np.iinfo(np.int32).max else np.int64)
        starts = dict(A=self.indptr[:self.nv], Bt=self.indptr[:self.nv] + np.diff(kA), Bd=self.indptr[self.nv:-1])
        shift = dict(A=0, Bt=self.nv, Bd=0)
        self.maps = {}
        for name, (kptr, kind, gptr, gsrc, gw) in maps.items():
            row = np.repeat(np.arange(kptr.size - 1, dtype=np.int64), np.diff(kptr))
            pos = starts[name][row] + (np.arange(kind.size, dtype=np.int64) - kptr[row])
            del row
            self.indices[pos] = kind + shift[name]
            self.maps[name] = dict(gptr=gptr, gsrc=gsrc, gw=gw, pos=_int(pos, self.nnz))
            del pos
        self.threads = threads()
        self.times = dict(accumulate=0.0, gather=0.0)
        self.setup_s = time.time() - t0
        self.counts = {k: dict(entries=int(m["pos"].size), contributions=int(m["gsrc"].size),
                               weights=str(m["gw"].dtype)) for k, m in self.maps.items()}

    def describe(self):
        return dict(n=self.n, nnz=self.nnz, setup_s=self.setup_s, threads=self.threads, blocks=self.counts,
                    times=dict(self.times))

    @staticmethod
    def accumulate(p, element_matrices, boundary=None):
        """A block's local-dof accumulator on the host: what ``assemble_matrix_csr`` hands to
        ``finish_block``."""
        from hippymfem.fem.csrassemble import _accumulator_dtype, add_boundary_entries
        from hippymfem.fem.pattern import host_writable

        if callable(element_matrices):
            acc = p.target.data_fused(element_matrices(), zero_slots=p.zero, host=True,
                                      dtype=_accumulator_dtype(p, True))
        else:
            acc = p.target.data(element_matrices, zero_slots=p.zero, host=True)
        if boundary is not None:
            acc = add_boundary_entries(p, acc, boundary)
        return np.ascontiguousarray(host_writable(acc), dtype=np.float64)

    def assemble(self, make):
        """The Jacobian, ``make(name)`` giving a block's ``(element matrices, boundary)`` as
        ``assemble_matrix_csr`` takes them ("A", "Bt" and "Bd"): one block's element matrices at
        a time, as the blocks are assembled one after the other."""
        out = np.empty(self.nnz)
        for name in ("A", "Bt", "Bd"):
            t0 = time.perf_counter()
            mats, bdr = make(name)
            acc = self.accumulate(self.plans[name], mats, bdr)
            del mats, bdr
            t1 = time.perf_counter()
            gather(self.maps[name], acc, out)
            del acc
            self.times["accumulate"] += t1 - t0
            self.times["gather"] += time.perf_counter() - t1
        return HostCSR(self.n, self.indptr, self.indices, out)
