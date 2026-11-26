"""Preconditioners of the collapsed problem tried on a matrix that a run wrote.

``matrixfree.ColumnStokes`` solves, in every application of its preconditioner, the velocity
block restricted to the velocities that do not change along a column: a 2D problem with
three unknowns a column (``ColumnStokes._collapsed``).  A run with ``HM_DUMP_COLLAPSED=<folder>``
writes that matrix as its ranks hold it, at the first linearization point, and the
right-hand sides of its first four solves.  This script reads them on as many ranks as
wrote them (the same rows on every rank) and times the preconditioners that hypre offers
for it, on the host, as the solver runs them::

    srun -n 64 python coarse_bench.py <folder> [--configs ilu,amg-sys,...] [--rtol 1e-2]

For every configuration: the set-up, the Krylov iterations and seconds of a solve to
``--rtol`` (GMRES, or CG where the name ends in ``-cg``) for each right-hand side, and the
factor by which one application of the preconditioner alone (x <- x + M (b - A x)) takes
the residual down, over ``--cycles`` applications.
"""

import argparse
import glob
import os
import time

import numpy as np
import scipy.sparse as sp
import mfem.par as mfem
from mpi4py import MPI

from hippymfem.common.linalg import scipy_to_hypre
from hippymfem.common.parvector import ParVector


def ilu(fill, typ=0):
    def make(A):
        M = mfem.HypreILU()
        M.SetLevelOfFill(fill)
        if typ:
            M.SetType(typ)
        M.SetPrintLevel(0)
        M.SetOperator(A)                  # for its use alone (inside a Krylov method hypre sets it up)
        return M
    return make


def amg(systems=True, nodal=False, theta=None, relax=None, coarsen=None, interp=None, sweeps=None, cycle=None, agg=None,
        pmax=None):
    def make(A):
        M = mfem.HypreBoomerAMG(A)
        M.SetPrintLevel(0)
        if nodal:
            M.SetNodal(3)
        elif systems:
            M.SetSystemsOptions(3, False)
        if theta is not None:
            M.SetStrengthThresh(theta)
        if relax is not None:
            M.SetRelaxType(relax)
        if coarsen is not None:
            M.SetCoarsening(coarsen)
        if interp is not None:
            M.SetInterpolation(interp)
        if sweeps is not None:
            M.SetCycleNumSweeps(sweeps, sweeps)
        if cycle is not None:
            M.SetCycleType(cycle)
        if agg is not None:
            M.SetAggressiveCoarsening(agg)
        return M
    return make


CONFIGS = {
    # what --coarse ilu does: every rank's rows factorized with one level of fill (block Jacobi)
    "ilu": ilu(1),
    "ilu0": ilu(0),
    "ilu2": ilu(2),
    # restricted additive Schwarz, the factorization over the rows and one layer of the neighbours'
    "ilu-ras": ilu(1, 30),
    # what --coarse amg does: BoomerAMG on the three unknowns as three functions
    "amg-sys": amg(),
    "amg-sys-cg": amg(),
    "amg-scalar": amg(systems=False),
    "amg-nodal": amg(nodal=True, theta=0.5),
    "amg-sys-t25": amg(theta=0.25),
    "amg-sys-t70": amg(theta=0.7),
    "amg-sys-l1j": amg(relax=18),
    "amg-sys-sgs": amg(relax=6),
    "amg-sys-cheb": amg(relax=16),
    "amg-sys-2sw": amg(sweeps=2),
    "amg-sys-w": amg(cycle=2),
    "amg-sys-pmis": amg(coarsen=8),
    "amg-sys-falgout": amg(coarsen=6, interp=0),
    "amg-sys-agg1": amg(agg=1),
}


def tangential(A, lo, Ac, comm, say, ratio):
    """The collapsed problem on the velocities along the bed where a column's own block is the
    penalty on the normal velocity: every column's 3 x 3 diagonal block ``D``, and where its largest
    eigenvalue is ``ratio`` times the next and its direction ``n`` within 60 degrees of the vertical,
    the column's unknowns in the frame (t1, t2, n) with t1 the x direction along the plane normal to
    ``n``, and ``n`` left out (its coupling to the neighbours gone, ``D``'s eigenvalue on its
    diagonal): ``P^T A P + E``.  The normal velocity is what the solves on the columns take up exactly;
    the penalty's coupling of it to u and v is what unknown-based multigrid does not see."""
    n = A.shape[0]
    nc = n // 3
    L = A[:, lo:lo + n].tocoo()
    k = (L.row // 3) == (L.col // 3)
    D = np.zeros((nc, 3, 3))
    np.add.at(D, (L.row[k] // 3, L.row[k] % 3, L.col[k] % 3), L.data[k])
    w, V = np.linalg.eigh(D)
    nrm = V[:, :, 2] * np.where(V[:, 2, 2] < 0, -1.0, 1.0)[:, None]
    rot = (w[:, 2] > ratio * np.maximum(w[:, 1], 1e-300)) & (np.abs(nrm[:, 2]) > 0.5)
    t1 = np.array([1.0, 0.0, 0.0])[None, :] - nrm[:, :1] * nrm
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(nrm, t1)
    P = np.tile(np.eye(3), (nc, 1, 1))
    P[rot] = np.stack([t1[rot], t2[rot], np.zeros((int(rot.sum()), 3))], axis=2)
    c = np.arange(nc)[:, None, None]
    rows = np.broadcast_to(3 * c + np.arange(3)[None, :, None], (nc, 3, 3))
    cols = np.broadcast_to(lo + 3 * c + np.arange(3)[None, None, :], (nc, 3, 3))
    Pm = sp.csr_matrix((P.ravel(), (rows.ravel(), cols.ravel())), shape=A.shape)
    Pm.eliminate_zeros()
    Ph = scipy_to_hypre(Pm)
    t0 = time.time()
    At = mfem.RAP(Ac, Ph)
    e = np.zeros(n)
    e[3 * np.nonzero(rot)[0] + 2] = w[rot, 2]
    Eh = scipy_to_hypre(sp.csr_matrix((e, (np.arange(n), lo + np.arange(n))), shape=A.shape))
    At2 = mfem.ParAdd(At, Eh)
    say("  tangential: %d of %d columns in the frame of their bed (ratio %g), P^T A P in %.1f s"
        % (comm.allreduce(int(rot.sum())), comm.allreduce(nc), ratio, time.time() - t0))
    return At2, P, (Ph, At, Eh)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--configs", default="ilu,ilu-ras,amg-sys,amg-sys-cg,amg-nodal,amg-sys-t25,amg-sys-l1j,amg-sys-2sw,amg-sys-agg1")
    p.add_argument("--rtol", type=float, default=1e-2)
    p.add_argument("--maxit", type=int, default=100)
    p.add_argument("--kdim", type=int, default=50)
    p.add_argument("--cycles", type=int, default=8)
    p.add_argument("--rhs", type=int, default=2, help="right-hand sides solved for (of the four written)")
    p.add_argument("--ratio", type=float, default=30.0, help="tan:<config>: the columns in the frame of the bed (tangential)")
    a = p.parse_args()
    comm = MPI.COMM_WORLD
    r = comm.rank
    say = (lambda *s: print(*s, flush=True)) if r == 0 else (lambda *s: None)

    f = np.load(os.path.join(a.folder, "A_%05d.npz" % r))
    if int(f["size"]) != comm.size:
        raise SystemExit("the matrix was written by %d ranks: run on as many" % int(f["size"]))
    A = sp.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
    n, N = A.shape[0], int(f["shape"][1])
    Ac = scipy_to_hypre(A)
    fl = f["floating"]
    nnz = comm.allreduce(A.nnz)
    nfl = comm.allreduce(int(fl.sum()))
    ncol = comm.allreduce(fl.size)
    say("collapsed matrix: %d unknowns (%d columns, %d floating), %d nonzeros, %d ranks (%d to %d rows a rank)"
        % (N, ncol, nfl, nnz, comm.size, comm.allreduce(n, MPI.MIN), comm.allreduce(n, MPI.MAX)))

    # its diagonal, by unknown and by whether the column floats
    lo = int(f["lo"])
    d = A[:, lo:lo + n].diagonal() if n else np.zeros(0)
    d3 = d.reshape(-1, 3)
    for c, name in enumerate("uvw"):
        for k, where in ((~fl, "grounded"), (fl, "floating")):
            v = d3[k, c]
            mn = comm.allreduce(float(v.min()) if v.size else np.inf, MPI.MIN)
            mx = comm.allreduce(float(v.max()) if v.size else -np.inf, MPI.MAX)
            bad = comm.allreduce(int(np.sum(v <= 0)))
            say("  diagonal %s, %s columns: %.3e to %.3e, %d not positive" % (name, where, mn, mx, bad))

    def vec():
        return ParVector(comm, n)

    def dot(x, y):
        return comm.allreduce(float(np.dot(x, y)))

    def matvec(x, y):
        Ac.Mult(x.hypre, y.hypre)

    # symmetry and positivity on random vectors
    rng = np.random.default_rng(1 + r)
    x1, x2, y1, y2 = vec(), vec(), vec(), vec()
    x1.array[:] = rng.standard_normal(n)
    x2.array[:] = rng.standard_normal(n)
    matvec(x1, y1)
    matvec(x2, y2)
    asym = abs(dot(x2.array, y1.array) - dot(x1.array, y2.array)) / np.sqrt(dot(y1.array, y1.array) * dot(x2.array, x2.array))
    say("  symmetry: |x2.A x1 - x1.A x2| / (|A x1| |x2|) = %.2e;  x1.A x1 / |x1|^2 = %.3e"
        % (asym, dot(x1.array, y1.array) / dot(x1.array, x1.array)))

    rhs = []
    for k in range(a.rhs):
        fn = os.path.join(a.folder, "b%d_%05d.npy" % (k, r))
        if os.path.exists(fn):
            b = vec()
            b.array[:] = np.load(fn)
            rhs.append(b)
    if not rhs:
        b = vec()
        b.array[:] = rng.standard_normal(n)
        rhs.append(b)
        say("  no right-hand side written: a random one")
    say("")
    say("%-16s %8s %24s %20s %10s" % ("preconditioner", "set-up", "iterations to %.0e" % a.rtol, "seconds a solve",
                                      "factor"))
    rows = []
    tan = None
    for name in a.configs.split(","):
        if name.startswith("tan:"):
            if tan is None:
                tan = tangential(A, lo, Ac, comm, say, a.ratio)
            Aop, make = tan[0], CONFIGS[name[4:]]
            bs = []
            for b in rhs:
                bt = vec()
                bt.array[:] = np.einsum("cij,ci->cj", tan[1], b.array.reshape(-1, 3)).ravel()
                bs.append(bt)
        else:
            Aop, make, bs = Ac, CONFIGS[name], rhs
        comm.Barrier()
        t0 = time.time()
        M = make(Aop)
        # a Krylov solve that stops at its cap leaves hypre's error flag set (HYPRE_ERROR_CONV), and the
        # next set-up that MFEM checks would take it for its own
        M.SetErrorMode(mfem.HypreSolver.IGNORE_HYPRE_ERRORS)
        if name.endswith("-cg"):
            K = mfem.HyprePCG(Aop)
        else:
            K = mfem.HypreGMRES(Aop)
            K.SetKDim(a.kdim)
        K.SetTol(a.rtol)
        K.SetMaxIter(a.maxit)
        K.SetPrintLevel(0)
        K.SetPreconditioner(M)
        K.SetErrorMode(mfem.HypreSolver.IGNORE_HYPRE_ERRORS)
        its_all, t_all, res_all = [], [], []
        x, rr = vec(), vec()
        t_setup = None
        for k, b in enumerate(bs):
            x.array[:] = 0.0
            comm.Barrier()
            t1 = time.time()
            try:
                K.Mult(b.hypre, x.hypre)
            except Exception as e:  # noqa: BLE001 (a hypre error: the next one)
                say("%-16s failed: %s" % (name, e))
                break
            comm.Barrier()
            t2 = time.time()
            its = mfem.intp()
            K.GetNumIterations(its)
            Aop.Mult(x.hypre, rr.hypre)
            rel = np.sqrt(dot(b.array - rr.array, b.array - rr.array) / dot(b.array, b.array))
            its_all.append(int(its.value()))
            res_all.append(rel)
            if k == 0:
                t_setup = t2 - t0
            t_all.append(t2 - t1)
        if not its_all:
            continue
        # the solve of the first right-hand side holds the set-up: what it took more than the next
        if len(t_all) > 1:
            per = t_all[1] / max(its_all[1], 1)
            setup = max(t_setup - per * its_all[0], 0.0)
            sec = t_all[1:]
        else:
            per, setup, sec = None, t_setup, t_all
        # the preconditioner alone, applied over and over (x <- x + M (b - A x))
        b = bs[0]
        x.array[:] = 0.0
        res = b.array.copy()
        norms = [np.sqrt(dot(res, res))]
        z, rv = vec(), vec()
        Mop = M
        for _ in range(a.cycles):
            rv.array[:] = res
            z.array[:] = 0.0
            Mop.Mult(rv.hypre, z.hypre)
            x.array[:] += z.array
            Aop.Mult(x.hypre, rr.hypre)
            res = b.array - rr.array
            norms.append(np.sqrt(dot(res, res)))
        q = [norms[i + 1] / norms[i] for i in range(len(norms) - 1)]
        factor = float(np.exp(np.mean(np.log(np.maximum(q[len(q) // 2:], 1e-300)))))
        say("%-16s %7.1fs %24s %20s %10.3f" % (name, setup, " ".join("%d (%.0e)" % (i, e) for i, e in zip(its_all, res_all)),
                                              " ".join("%.2f" % s for s in sec), factor))
        rows.append(dict(name=name, setup=setup, iterations=its_all, residual=res_all, seconds=sec, factor=factor,
                         cycle_norms=[float(v / norms[0]) for v in norms]))
        del K, M
    if r == 0:
        import json
        out = os.path.join(a.folder, "bench_%d.json" % comm.size)
        old = json.load(open(out)) if os.path.exists(out) else []
        json.dump(old + rows, open(out, "w"), indent=1)
        say("\nwritten to %s" % out)


if __name__ == "__main__":
    main()
