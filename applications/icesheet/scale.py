#!/usr/bin/env python
# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""The nonlinear Stokes solve of the Antarctic ice sheet at any size, on any number of
ranks: the forward problem from rest (a continuation in the strain-rate floor, then
Newton), then one adjoint solve and one Gauss-Newton Hessian action, with timings.

    mpirun -n 16 tools/mpirun_pinned.sh python scale.py --res 2 --nz 4 --out x.json
    # a solve longer than a job: the same command again continues it
    mpirun -n 64 tools/mpirun_pinned.sh python scale.py --res 1 --nz 4 --checkpoint ck --time-limit 540 --out x.json
    # more levels: from the solution with fewer, interpolated along the columns (a few Newton steps)
    mpirun -n 64 tools/mpirun_pinned.sh python scale.py --res 1 --nz 4 --no-derivatives --save-state s4
    mpirun -n 64 tools/mpirun_pinned.sh python scale.py --res 1 --nz 8 --start-from s4 --out y.json
    # a size whose solve fits no job: the same work at every size, timed on every rank, without a solve
    mpirun -n 64 tools/mpirun_pinned.sh python scale.py --res 1 --nz 4 --refine 1 --solver columns --measure --out z.json

The friction is the one built from the driving stress and the observed speed (the truth
of ``run.py``'s synthetic problem).  ``--solver dd``, on any number of ranks, one GPU each:
FGMRES with every rank's velocity block factorized by cuDSS (the mesh is cut into whole
columns); ``--solver columns``: FGMRES without any matrix (``matrixfree.py``), for meshes
past the memory of those factorizations; ``--solver cudss``: one direct solve, on one rank.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def column_interpolate(Xc, Vc, Xf, order):
    """Fields ``Vc`` (``(k, n)``) at the nodes ``Xc`` of a mesh of columns, at the nodes
    ``Xf`` of a mesh with the same columns and other levels: along each column, the
    piecewise polynomial of degree ``order`` through the nodes.  Both sets are those of
    one rank, which holds the same columns on either mesh."""
    def columns(X):
        ix = np.rint(X[:, 0] * 1e4).astype(np.int64)
        iy = np.rint(X[:, 1] * 1e4).astype(np.int64)
        key = (ix - ix.min()) * (int(iy.max() - iy.min()) + 1) + (iy - iy.min())
        o = np.lexsort((X[:, 2], iy, ix))
        ncol = np.unique(key).size
        if X.shape[0] % max(ncol, 1):
            raise RuntimeError("the nodes do not form whole columns")
        return o, ncol, X.shape[0] // max(ncol, 1), np.stack([ix[o], iy[o]], axis=1)

    if Xf.shape[0] == 0:
        return np.zeros((Vc.shape[0], 0))
    oc, nc, Lc, kc = columns(Xc)
    of, nf, Lf, kf = columns(Xf)
    if nc != nf or not np.array_equal(kc[::Lc], kf[::Lf]):
        raise RuntimeError("the two meshes do not have the same columns on this rank (%d and %d)" % (nc, nf))
    zc, zf = Xc[oc, 2].reshape(nc, Lc), Xf[of, 2].reshape(nf, Lf)
    # heights as fractions of the column, which are the same in every column
    span = np.maximum(zc[:, -1:] - zc[:, :1], 1e-300)
    tc, tf = ((zc - zc[:, :1]) / span).mean(axis=0), ((zf - zf[:, :1]) / span).mean(axis=0)
    W = np.zeros((Lf, Lc))
    ends = tc[::order]                                            # the levels between the elements
    for l, t in enumerate(tf):
        e = int(np.clip(np.searchsorted(ends, t, side="right") - 1, 0, ends.size - 2))
        nodes = np.arange(order * e, order * e + order + 1)
        for a_ in nodes:                                          # Lagrange's polynomials on the element's nodes
            w = 1.0
            for b_ in nodes:
                if b_ != a_:
                    w *= (t - tc[b_]) / (tc[a_] - tc[b_])
            W[l, a_] = w
    out = np.empty((Vc.shape[0], Xf.shape[0]))
    for k in range(Vc.shape[0]):
        out[k, of] = (Vc[k, oc].reshape(nc, Lc) @ W.T).ravel()
    return out


def measure(pb, u, p_, m3, a, rec, write, say):
    """What a job of a few minutes can time of the solver without a matrix, the same work at
    every size, at the state ``(u, p_)``: a residual, the preconditioner's set-up, a product
    with the Jacobian and an application of the preconditioner, each once (the kernels are
    compiled then) and ``a.repeats`` times more, and ``a.krylov_its`` Krylov iterations
    whatever the residual does; the set-up is repeated after them, the longest part last.
    Every rank's own seconds, sizes and memory go into ``rec`` as the minimum, the mean and
    the maximum over the ranks, and ``rec`` is written after every part: a job that ends
    early leaves what it had."""
    import resource

    from mpi4py import MPI
    from hippymfem.fem.kernel import device
    import matrixfree

    S, comm, R, N = pb.solver, pb.comm, a.repeats, a.krylov_its
    cp = S.cp
    mine = {}                                 # this rank's numbers by (group, name), the same names on every rank

    def clock(name, fn, parts=(), n=1, per=1):
        """This rank's seconds of a call of ``fn`` (the mean of ``n``) and of the solver's
        ``parts`` in it; with ``per``, of one of so many iterations of a call."""
        before, t = dict(S.times), 0.0
        for _ in range(n):
            comm.Barrier()                    # the ranks start together: a rank's seconds are its own work
            t0 = time.time()
            out = fn()
            S.settle()
            t += time.time() - t0
        mine["seconds", name] = t / (n * per)
        for k in parts:
            mine["seconds", name + "_" + k] = (S.times[k] - before[k]) / (n * per)
        return out

    def save():
        ms, pool = device().memory_stats() or {}, cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()     # the card as a whole: JAX, CuPy, hypre and the contexts
        for k, v in (("jax", ms.get("bytes_in_use", 0)), ("jax_peak", ms.get("peak_bytes_in_use", 0)),
                     ("jax_limit", ms.get("bytes_limit", 0)), ("cupy", pool.used_bytes()), ("cupy_pool", pool.total_bytes()),
                     ("device_used", total - free), ("device_total", total),
                     ("cupy_setup", S.pool_peak), ("host_peak", 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)):
            mine["memory_gib", k] = v / 2.0 ** 30
        # MPI's own reductions, on buffers
        v = np.array(list(mine.values()), dtype=np.float64)
        lo, hi, tot = np.empty_like(v), np.empty_like(v), np.empty_like(v)
        comm.Allreduce(v, lo, op=MPI.MIN)
        comm.Allreduce(v, hi, op=MPI.MAX)
        comm.Allreduce(v, tot, op=MPI.SUM)
        for i, (group, name) in enumerate(mine):
            rec.setdefault(group, {})[name] = dict(min=float(lo[i]), mean=float(tot[i]) / comm.size, max=float(hi[i]))
        write(rec)

    def told(name, parts=()):
        d = rec["seconds"]
        return "%s %.3g s (%.3g to %.3g over the ranks)%s" % (
            name.replace("_", " "), d[name]["mean"], d[name]["min"], d[name]["max"],
            ": " + ", ".join("%s %.3g" % (k, d[name + "_" + k]["mean"]) for k in parts) if parts else "")

    for k, v in (("elements", pb.ne), ("unknowns", pb.nv + pb.np), ("columns", S.ncell),
                 ("neighbours", len(set(S.cu.send) | set(S.cu.recv)))):
        mine["rank", k] = v
    rec.update(layers=(S.cu.L - 1) // pb.order, pressure_levels=S.cq.L)
    clock("residual_first", lambda: pb.residual(u, p_, m3))
    ru, rp = clock("residual", lambda: pb.residual(u, p_, m3), n=R)
    rec["residual_norm"] = float(np.sqrt(ru.inner(ru) + rp.inner(rp)))
    if os.environ.get("HM_DUMP_R0"):
        # this rank's part of the residual, to compare two runs entry by entry (the same ranks give the same partition)
        os.makedirs(os.environ["HM_DUMP_R0"], exist_ok=True)
        host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        np.savez(os.path.join(os.environ["HM_DUMP_R0"], "r0_%05d.npz" % comm.rank),
                 ru=host(ru.array), rp=host(rp.array))
    save()
    say("measure at %s (residual %.6e): %s; %s" % (rec["state"], rec["residual_norm"], told("residual_first"), told("residual")))
    # the right-hand side of the linear solves: a misfit-like source (the velocity against 0.9 of
    # itself, as for the gradient of a whole run), in the solver's layouts
    rhs = pb.generate_state()
    rhs.array[:pb.nv] = 0.1 * u.array
    ba = cp.asarray(np.asarray(rhs.array))
    b = cp.concatenate([S.to_layout_u(ba[:pb.nv]), S.to_layout_p(ba[pb.nv:])])
    box = os.environ.get("HM_PROBE_MASK")
    if box:
        # the source zeroed on the columns in a box "x0,x1,y0,y1" (km): a test of whether one place's slow mode
        # holds a solve up (2026-11-24: a thin floating piece in Lutzow-Holm Bay at 2 km)
        x0, x1, y0, y1 = (float(v) for v in box.split(","))
        g = pb.columns.grid
        st = g.h / 2 ** pb.refine / pb.order
        cx = float(g.xn[0]) + S.cu.ix[:S.cu.nco] * st
        cy = float(g.yn[0]) + S.cu.iy[:S.cu.nco] * st
        inbox = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
        b[:S.nu].reshape(S.cu.nco, S.cu.L, 3)[cp.asarray(inbox)] = 0.0
        say("measure: the source zeroed on %d columns in the box %s km" % (comm.allreduce(int(inbox.sum())), box))

    def setup():
        S.factorizations = 0                  # the patches anew in every set-up that is timed, whatever --schur-every
        pb._factorize(pb.linearization(u, p_, m3))
        S.coarse(b[:S.nu])                    # hypre factorizes the collapsed matrix in its first solve

    mbox = os.environ.get("HM_PROBE_MODES")
    if mbox:
        # coarse modes made of the source's own field (0.1 u) on the floating columns of each box "x0,x1,y0,y1;...":
        # its x and its y component, each a row (a test of whether the slow mode is the floating piece's own flow)
        g = pb.columns.grid
        st = g.h / 2 ** pb.refine / pb.order
        cx = float(g.xn[0]) + S.cu.ix[:S.cu.nco] * st
        cy = float(g.yn[0]) + S.cu.iy[:S.cu.nco] * st
        fl = np.zeros(S.cu.nco, bool) if S.float_cols is None else cp.asnumpy(S.float_cols).astype(bool)
        rows = []
        sel = []
        if mbox.startswith("auto:"):
            # the floating columns whose surface moves faster than the threshold (m/a): one region
            top = b[:S.nu].reshape(S.cu.nco, S.cu.L, 3)[:, -1, :2]
            speed = cp.asnumpy(cp.sqrt((top ** 2).sum(axis=1))) * 10.0 * 1e3     # b = 0.1 u, u in km/a
            m = fl & (speed > float(mbox.split(":")[1]))
            say("measure: %d floating columns faster than %s m/a" % (comm.allreduce(int(m.sum())), mbox.split(":")[1]))
            sel.append(cp.asarray(m))
        else:
            for bx in mbox.split(";"):
                x0, x1, y0, y1 = (float(v) for v in bx.split(","))
                sel.append(cp.asarray(fl & (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)))
        for m in sel:
            for comp in (0, 1):
                v = cp.zeros_like(b)
                v[:S.nu].reshape(S.cu.nco, S.cu.L, 3)[m, :, comp] = b[:S.nu].reshape(S.cu.nco, S.cu.L, 3)[m, :, comp]
                nrm = float(np.sqrt(S.dot(v, v)))
                if nrm > 0.0:
                    rows.append(v / nrm)
        if rows:
            S.set_coarse_modes(cp.stack(rows))
            say("measure: %d coarse modes from the source's field in %s" % (len(rows), mbox))
    parts = ("blocks", "collapsed", "probe", "coarse", "exchange")
    clock("setup_first", setup, parts)
    save()
    say("measure: " + told("setup_first", parts))
    if os.environ.get("HM_PROFILE"):
        # where a product, an exchange and a collapsed solve spend their time, and the other routes of the last two
        # (matrixfree.ColumnStokes.profile); HM_PROFILE_NSYS: under nsys, the profile alone is captured
        if os.environ.get("HM_PROFILE_NSYS"):
            cp.cuda.profiler.start()
        rec["profile"] = S.profile(b, say)
        if os.environ.get("HM_PROFILE_NSYS"):
            cp.cuda.profiler.stop()
        write(rec)
        if os.environ.get("HM_PROFILE_EXIT"):
            return
    xstar = None
    if a.probe == "range":
        # a right-hand side in the operator's range with a known solution: b = J x*, x* the velocity source above
        # (0.1 u, no pressure); the solve's error against x* is reported with its residual
        xstar = b
        b = S.apply(xstar)
        say("measure: right-hand side J x* (x* = 0.1 u): |b| %.4e, |x*| %.4e" % (np.sqrt(S.dot(b, b)), np.sqrt(S.dot(xstar, xstar))))
    clock("apply_first", lambda: S.apply(b))
    clock("apply", lambda: S.apply(b), ("exchange",), R)
    save()
    say("measure: %s; %s" % (told("apply_first"), told("apply", ("exchange",))))
    parts = ("passes", "columns", "coarse", "schur", "exchange")
    clock("precondition_first", lambda: S.precondition(b))
    nc = len(S.coarse_its)
    clock("precondition", lambda: S.precondition(b), parts, R)
    rec["precondition"] = dict(coarse_iterations=float(np.mean(S.coarse_its[nc:])))
    save()
    say("measure: %s; %s" % (told("precondition_first"), told("precondition", parts)))
    S.rtol, S.maxit, maxit = 0.0, 1, S.maxit
    clock("krylov_first", lambda: S.fgmres(b))            # one iteration: what the Krylov method alone compiles
    matrixfree._return_kernels(comm, S._kernel_folders)   # as after the first solve of a run: the next job has them
    S.maxit, nc = N, len(S.coarse_its)
    parts = ("passes", "columns", "coarse", "schur", "orthogonalization", "exchange")
    x, its, rel = clock("iteration", lambda: S.fgmres(b), parts, per=N)
    save()
    d = rec["seconds"]
    # the exchanges are counted in the parts they serve as well; the rest: the product with B, the least squares
    shares = {k: d["iteration_" + k]["mean"] / d["iteration"]["mean"] for k in parts}
    shares["rest"] = 1.0 - sum(v for k, v in shares.items() if k != "exchange")
    rec["krylov"] = dict(iterations=int(its), residual=float(rel), coarse_iterations=float(np.mean(S.coarse_its[nc:])),
                         shares=shares)
    write(rec)
    say("measure: %d Krylov iterations, %s (%.1f iterations a collapsed solve)"
        % (its, told("iteration", parts), rec["krylov"]["coarse_iterations"]))
    # the set-up again only now: with many layers it is minutes (750 probing products of 2225 vectors and 7500
    # inverses of 801 x 801 a rank at 88), and a job that ends in it has left the products and the iterations in its record
    parts = ("blocks", "collapsed", "probe", "coarse", "exchange")
    clock("setup", setup, parts, R)
    save()
    say("measure: " + told("setup", parts))
    S.rtol, S.maxit = a.rtol, maxit
    if os.environ.get("HM_MEASURE_MAXIT"):
        S.maxit = int(os.environ["HM_MEASURE_MAXIT"])  # a cap on the measured solves (diagnosis runs)
    if a.krylov_count:
        x, its, rel = S.fgmres(b)
        rec["solve"] = dict(rtol=a.rtol, iterations=int(its), residual=float(rel), probe=a.probe)
        if rel > a.rtol and os.environ.get("HM_DUMP_RESIDUAL"):
            S._dump_residual(b, x)              # where a solve that stopped short left its residual
        err = ""
        if xstar is not None:
            e = x - xstar
            rec["solve"]["error"] = float(np.sqrt(S.dot(e, e) / S.dot(xstar, xstar)))
            nu = S.nu
            rec["solve"]["error_velocity"] = float(np.sqrt(S.dot(e[:nu], e[:nu]) / S.dot(xstar[:nu], xstar[:nu])))
            err = "; error against x* %.2e (velocity %.2e)" % (rec["solve"]["error"], rec["solve"]["error_velocity"])
            folder = os.environ.get("HM_DUMP_ERROR")
            if folder:
                # where the error is left, column by column: the slow modes that the right-hand side hardly excites
                cu, cq = S.cu, S.cq
                if comm.rank == 0:
                    os.makedirs(folder, exist_ok=True)
                comm.Barrier()
                eu = e[:nu].reshape(cu.nco, cu.L, 3)
                xu = xstar[:nu].reshape(cu.nco, cu.L, 3)
                fl = (np.zeros(cu.nco, bool) if S.float_cols is None else cp.asnumpy(S.float_cols).astype(bool))
                np.savez(os.path.join(folder, "err_%05d.npz" % comm.rank),
                         eu=cp.asnumpy(cp.sqrt((eu ** 2).sum(axis=(1, 2)))), xu=cp.asnumpy(cp.sqrt((xu ** 2).sum(axis=(1, 2)))),
                         eu_h=cp.asnumpy(cp.sqrt((eu[:, :, :2] ** 2).sum(axis=(1, 2)))),
                         eu_mean=cp.asnumpy(eu[:, :, :2].mean(axis=1)), ix=cu.ix[:cu.nco], iy=cu.iy[:cu.nco], floating=fl,
                         ep=cp.asnumpy(cp.sqrt((e[nu:].reshape(cq.nco, cq.L) ** 2).sum(axis=1))),
                         pix=cq.ix[:cq.nco], piy=cq.iy[:cq.nco])
        say("measure: a solve to %.1e from the same state takes %d Krylov iterations (%.2e of the first residual)%s"
            % (a.rtol, its, rel, err))
        tols = os.environ.get("HM_MEASURE_RTOLS")
        if tols and xstar is not None:
            # the error against x* as the tolerance tightens (each a solve from zero): with the range probe a residual
            # of 1e-6 can leave tens of percent of x* along the slow modes, which J shrinks (2026-11-24, multigrid tests)
            rec["solves"] = []
            for t in (float(v) for v in tols.split(",")):
                S.rtol = t
                x, its2, rel2 = S.fgmres(b)
                e = x - xstar
                row = dict(rtol=t, iterations=int(its2), residual=float(rel2),
                           error=float(np.sqrt(S.dot(e, e) / S.dot(xstar, xstar))),
                           error_velocity=float(np.sqrt(S.dot(e[:S.nu], e[:S.nu]) / S.dot(xstar[:S.nu], xstar[:S.nu]))))
                rec["solves"].append(row)
                write(rec)
                say("measure: to %.0e: %d iterations (%.2e), error against x* %.2e (velocity %.2e)"
                    % (t, its2, rel2, row["error"], row["error_velocity"]))
            S.rtol = a.rtol
        if os.environ.get("HM_MEASURE_VELOCITY") and xstar is not None:
            # the velocity probe's case (b = x* = 0.1 u, what --probe velocity solves) from the same set-up: both
            # cases of the multigrid tests without a second set-up (minutes at 1 km)
            x, its2, rel2 = S.fgmres(xstar)
            rec["solve_velocity"] = dict(rtol=a.rtol, iterations=int(its2), residual=float(rel2))
            write(rec)
            say("measure: the velocity probe (b = 0.1 u) to %.1e takes %d Krylov iterations (%.2e of the first residual)"
                % (a.rtol, its2, rel2))
    rec["solver"] = S.describe()
    save()
    d = rec["memory_gib"]
    say("measure: memory of a rank at the most, GiB: JAX %.2f of %.2f it may take, CuPy %.2f in a set-up and %.2f in its "
        "pool now, the card %.2f used of %.2f, host %.2f"
        % (d["jax_peak"]["max"], d["jax_limit"]["max"], d["cupy_setup"]["max"], d["cupy_pool"]["max"],
           d["device_used"]["max"], d["device_total"]["max"], d["host_peak"]["max"]))


def tongue_modes(S, pb, comm, boxes):
    """The rigid in-plane motions of the floating columns in every box of ``boxes`` ("x0,x1,y0,y1;..." km): a
    translation along x, one along y and a rotation about the floating part's centroid, the same at every level,
    each a row in the solver's layout (the pressure's part zero), of unit norm: ``set_coarse_modes``'s space."""
    cp, cu = S.cp, S.cu
    g = pb.columns.grid
    st = g.h / 2 ** pb.refine / pb.order
    cx = float(g.xn[0]) + cu.ix[:cu.nco] * st
    cy = float(g.yn[0]) + cu.iy[:cu.nco] * st
    fl = np.zeros(cu.nco, bool) if S.float_cols is None else cp.asnumpy(S.float_cols).astype(bool)
    rows = []
    for box in boxes.split(";"):
        x0, x1, y0, y1 = (float(v) for v in box.split(","))
        m = fl & (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
        n = comm.allreduce(int(m.sum()))
        if n == 0:
            continue
        xc, yc = comm.allreduce(float(cx[m].sum())) / n, comm.allreduce(float(cy[m].sum())) / n
        for kind in range(3):
            v = np.zeros((cu.nco, cu.L, 3))
            if kind == 0:
                v[m, :, 0] = 1.0
            elif kind == 1:
                v[m, :, 1] = 1.0
            else:
                v[m, :, 0] = -(cy[m] - yc)[:, None]
                v[m, :, 1] = (cx[m] - xc)[:, None]
            full = np.concatenate([v.ravel(), np.zeros(S.npr)])
            rows.append(full / np.sqrt(comm.allreduce(float(full @ full))))
        if comm.rank == 0:
            print("  coarse modes: %d floating columns in %s km, centroid (%.0f, %.0f)" % (n, box, xc, yc), flush=True)
    return cp.asarray(np.array(rows)) if rows else None


def main(argv=None):
    p = argparse.ArgumentParser(description=" ".join(__doc__.split("\n\n")[0].split()))
    p.add_argument("--res", type=int, default=4, help="grid cell = 5 km x res")
    p.add_argument("--grid", choices=("albmap", "bedmap3"), default="albmap",
                   help="ALBMAP's grounded ice, or Bedmap3's grounded ice and floating shelves (antarctica.Bedmap3Grid)")
    p.add_argument("--cell", type=float, default=None, help="bedmap3: the grid's cell, km (a multiple of 0.5)")
    p.add_argument("--fine-cell", type=float, default=None,
                   help="bedmap3 with --refine: put the refined mesh's vertices on the base and surface of the Bedmap3 "
                        "grid of this cell (km; the refined cells' size), so that the refinement resolves the data's "
                        "geometry and not the columns' bilinear one")
    p.add_argument("--friction-from", default=None,
                   help="the friction of the MAP point of the run in this folder (its map.npy; linear between its nodes, "
                        "the nearest outside them) instead of the one of the driving stress; of a joint inversion "
                        "(--shelf-rheology invert) the shelves' stiffness too, each from its own kind of node")
    p.add_argument("--nz", type=int, default=4, help="hexahedra per column")
    p.add_argument("--solver", choices=("dd", "columns", "cudss"), default="dd",
                   help="dd: every rank's velocity block factorized; columns: no matrix at all (matrixfree.py), "
                        "for meshes past the memory of the factorizations; cudss: one direct solve, one rank")
    p.add_argument("--factors", choices=("double", "single"), default="double",
                   help="cudss: the precision of the factors (single halves their memory; the solutions are refined "
                        "against the double-precision matrix either way)")
    p.add_argument("--forcing", action="store_true",
                   help="columns: the tolerance of each Newton step's linear solve between 1e-2 and --rtol, as the "
                        "residual's fall allows")
    p.add_argument("--rtol-loose", type=float, default=1e-2,
                   help="columns with --forcing: the loosest tolerance of a Newton step's linear solve (2026-11-29: the "
                        "coupled multigrid reaches 1e-2 in a step or two but its Newton steps then take more)")
    p.add_argument("--restart", type=int, default=40, help="columns: Krylov vectors before a restart")
    p.add_argument("--sweeps", type=int, default=1,
                   help="columns: Chebyshev steps of the solves on the columns before and after the collapsed problem "
                        "(more where the cells are no wider than the ice is thick)")
    p.add_argument("--smooth-range", type=float, default=30.0,
                   help="columns: the Chebyshev steps take down the spectrum from its top to 1 / this of it")
    p.add_argument("--coarse-maxit", type=int, default=20, help="columns: iterations of a solve of the collapsed problem at most")
    p.add_argument("--coarse-rtol", type=float, default=1e-2, help="columns: tolerance of a solve of the collapsed problem")
    p.add_argument("--coarse-krylov", choices=("cg", "gmres", "none"), default="cg",
                   help="columns, several ranks: the Krylov method of the collapsed problem (gmres takes an incomplete "
                        "factorization that is not positive definite, as with shelves on fine meshes; none: --coarse-maxit "
                        "cycles of the preconditioner alone, the same linear operator at every application)")
    p.add_argument("--coarse", choices=("ilu", "amg", "direct"), default="ilu",
                   help="columns: the collapsed problem by conjugate gradients with an incomplete factorization of "
                        "every rank's part or with algebraic multigrid, on the host, or (one rank) by a factorization "
                        "on the card")
    p.add_argument("--penalty", choices=("consistent", "lumped"), default="consistent",
                   help="the rule of the penalties on the bed and the land margins: the faces' Gauss rule, or (lumped) "
                        "the rule at their nodes, with which the penalty stays within a column (what the matrix-free "
                        "solver's solves on the columns and its Schur complement take exactly)")
    p.add_argument("--gamma", type=float, default=1e6,
                   help="the impermeability penalty of the bed (stokes.IceSheet gamma; a test of how the "
                        "locking by face normals depends on it, 2026-11-29)")
    p.add_argument("--penalty-normals", choices=("face", "node"), default="face",
                   help="the normal of u . n = 0 on the bed: each face's own (the faces of different slopes at a "
                        "cell's corner lock the ice there) or one a node, the mean of its faces' (stokes.IceSheet."
                        "_node_normals; with the consistent penalty that field interpolated at the Gauss points, "
                        "_gauss_node_normals)")
    p.add_argument("--eps-strain", type=float, default=1e-3,
                   help="the strain-rate floor of Glen's law (1/a): 1e-3 by default (1e-5 before 2026-11-22: at 2 km the "
                        "converged solves then took twice the Newton steps and stalled near 1e-8 of the loads); 3e-3 is "
                        "the usual 1e-10 /s (Isaac et al. 2015)")
    p.add_argument("--deflate", type=int, default=4,
                   help="columns: flexible GCRO with deflated restarting, this many harmonic Ritz vectors kept between "
                        "the cycles of a solve (matrixfree.ColumnStokes._fgcrodr; 0: restarted FGMRES, the default before "
                        "2026-11-22): a piece of floating ice that almost nothing holds leaves the operator a near-null "
                        "mode that stalls restarted FGMRES")
    p.add_argument("--deflate-recycle", action="store_true",
                   help="with --deflate: the space kept between the solves of a Newton iteration too (GCRO-DR's recycling)")
    p.add_argument("--augment", type=int, default=0,
                   help="columns: the corrections of the last this many cycles are among the search directions of a "
                        "cycle (LGMRES): a restart keeps what it found of the few modes the preconditioner leaves")
    p.add_argument("--coarse-frame", choices=("xyz", "bed"), default="xyz",
                   help="columns: the collapsed problem on u, v and w, or (bed) on the two velocities along the bed "
                        "where the penalty on the normal velocity holds a column (multigrid sees the grounded columns' "
                        "sliding then)")
    p.add_argument("--schur-every", type=int, default=1,
                   help="columns: the patches of the Schur complement made anew at every this many Newton steps "
                        "(--measure makes them in every set-up it times)")
    p.add_argument("--setup-every", type=int, default=1,
                   help="columns: the preconditioner (the columns' blocks, the collapsed problem's multigrid, the Schur "
                        "patches) kept for up to this many Newton steps of a stage, and made anew sooner when the last "
                        "solve's fall per iteration is less than half the first's after the set-up (the Jacobian is "
                        "always the current one; 1: a set-up at every step, as before 2026-11-24)")
    p.add_argument("--tongue-boxes", default=None,
                   help="columns: boxes \"x0,x1,y0,y1;...\" (km) around floating tongues: the rigid in-plane motions of the "
                        "floating columns in each (two translations and a rotation) as a coarse space of the preconditioner "
                        "(matrixfree.ColumnStokes.set_coarse_modes, A-DEF1; 2026-11-24)")
    p.add_argument("--multigrid", type=int, default=0, choices=(0, 2),
                   help="columns: 2 = a coupled two-grid V-cycle as the preconditioner (multilevel.TwoLevelStokes), its "
                        "coarse level the mesh before the last refinement (needs --refine 1 or more); 0: the columns and "
                        "the collapsed problem as before (2026-11-24, a prototype)")
    p.add_argument("--mg-levels", type=int, default=2, choices=(2, 3),
                   help="multigrid: 3 = a third level, the mesh two refinements back: the V-cycle on the middle level too, "
                        "the current preconditioner on the coarsest alone (needs --refine 2 or more)")
    p.add_argument("--mg-coarsest-its", type=int, default=None,
                   help="multigrid, --mg-levels 3: FGMRES iterations on the coarsest level (0: its preconditioner once; "
                        "default: --mg-coarse-its)")
    p.add_argument("--mg-sweeps", type=int, default=2, help="multigrid: smoothing steps before and after the coarse level")
    p.add_argument("--mg-inner", type=int, default=0,
                   help="multigrid: GMRES steps on the lines' Schur complement in a smoothing step (0: its patches once)")
    p.add_argument("--mg-coarse-its", type=int, default=0,
                   help="multigrid: FGMRES iterations on the coarse level at the most (0: its preconditioner once)")
    p.add_argument("--mg-coarse-rtol", type=float, default=0.1, help="multigrid: tolerance of the coarse level's FGMRES")
    p.add_argument("--mg-scale", type=float, default=1.1,
                   help="multigrid: the smoother's lambda, times the largest eigenvalue of D^-1 A found by Lanczos")
    p.add_argument("--mg-geometry", choices=("fine", "own"), default="fine",
                   help="multigrid: the coarse level's vertices on the fine level's base and surface (--fine-cell's grid; "
                        "fine) or on its own grid's (own)")
    p.add_argument("--mg-held", default="",
                   help="multigrid: \"ratio,nz\" of the test for the bed-held columns whose normal velocity the "
                        "transfers drop (default 30,0.5; sets HM_MG_HELD)")
    p.add_argument("--mg-mask-gz", type=float, default=0.0,
                   help="multigrid: leave the 3D coarse level out of the floating columns and of the grounded ones "
                        "with floating ice within this many km (a test)")
    p.add_argument("--mg-line-fix", type=int, default=0,
                   help="multigrid: 1 adds an undamped column solve on the velocity after the coarse correction (a test)")
    p.add_argument("--mg-coarse-pressure", type=int, default=1,
                   help="multigrid: 0 drops the pressure of the coarse correction (a test)")
    p.add_argument("--mg-mask-floating", type=int, default=0,
                   help="multigrid: 1 leaves the 3D coarse level out of the floating columns (a test)")
    p.add_argument("--mg-collapsed", type=int, default=0, choices=(0, 1),
                   help="multigrid: 1 = also the fine level's collapsed problem (its multigrid on the host) as a second "
                        "coarse space between the smoothing and the coarse level")
    p.add_argument("--mg-galerkin", type=int, default=0, choices=(0, 1),
                   help="multigrid: 1 = the coarse level's products with its Jacobian through the fine level (R K P, a "
                        "fine product each), its preconditioner its own (a test of the coarse operator's consistency)")
    p.add_argument("--mg-project", type=int, default=1, choices=(0, 1),
                   help="multigrid: 1 = the transfers drop the normal velocity at the bed where the penalty holds a column "
                        "(the coarse level's normals are not the fine mesh's)")
    p.add_argument("--good-step", type=float, default=1.0,
                   help="a whole Newton step is taken without trying shorter ones if it leaves this much of the residual "
                        "or less (1: backtracking as usual)")
    p.add_argument("--refine", type=int, default=0,
                   help="uniform refinements of the mesh of columns (each halves the cells and the layers)")
    p.add_argument("--rtol", type=float, default=1e-6, help="Krylov tolerance of every linear solve (dd)")
    p.add_argument("--newton-rtol", type=float, default=None,
                   help="the fall of the residual that ends the forward solve (default the model's, 1e-8): a "
                        "calibration's solve (tools/calibrate.py, which wants the surface speed to a percent) ends "
                        "at 5e-4, before the last Newton steps, whose linear solves stop at 300 Krylov iterations "
                        "at 2 km (5 of 26 steps, 3.4 of the 7.6 solving hours)")
    p.add_argument("--no-derivatives", action="store_true", help="the forward solve only")
    p.add_argument("--gradient-only", action="store_true", help="after the forward solve the gradient, not the Hessian action")
    p.add_argument("--steps", type=int, default=0,
                   help="time only this many Newton steps from rest (sizes where the whole solve does not fit a "
                        "job): the Jacobian, the factorizations, the solve")
    p.add_argument("--measure", action="store_true",
                   help="columns: time the same work at any size and stop: a residual, the preconditioner's set-up, a "
                        "product with the Jacobian, an application of the preconditioner and --krylov-its Krylov "
                        "iterations, on every rank's clock; at the solution of --start-from, or without it at the "
                        "shallow-ice velocity of the grid, which takes no solve")
    p.add_argument("--krylov-its", type=int, default=10,
                   help="measure: the Krylov iterations that are timed (after one that compiles), whatever the "
                        "residual does")
    p.add_argument("--repeats", type=int, default=3,
                   help="measure: the residual, the set-up, the product and the preconditioner are each timed once "
                        "(the kernels are compiled then) and this many times more, the set-up after the Krylov "
                        "iterations (the longest part last)")
    p.add_argument("--probe", choices=("velocity", "range"), default="velocity",
                   help="measure: the right-hand side of the timed and counted solves: 0.1 u on the velocity (a misfit-"
                        "like source, as an adjoint solve's), or (range) J x* for x* that vector, a right-hand side in "
                        "the operator's range whose solution is known (the error is reported)")
    p.add_argument("--krylov-count", action="store_true",
                   help="measure: one solve to --rtol from the same state as well, for its count of Krylov iterations")
    p.add_argument("--checkpoint", default=None,
                   help="a folder: the forward solve saves its iterate there when it stops at --time-limit or "
                        "--time-budget (after them: the job needs the time of that write, one file a rank, beyond "
                        "them) and when it ends, and continues from the one that is there (a solve longer than a job)")
    p.add_argument("--checkpoint-every", type=int, default=0,
                   help="with --checkpoint: the iterate is saved after every this many Newton steps as well (1: after "
                        "each, for a job that may end without notice; one file a rank each time)")
    p.add_argument("--save-state", default=None,
                   help="a folder: the solution, with the positions of its nodes, one file per rank")
    p.add_argument("--start-from", default=None,
                   help="the --save-state folder of a run on the same grid and number of ranks with other levels: "
                        "the forward solve starts from that solution, interpolated along every column")
    p.add_argument("--time-limit", type=float, default=0.0,
                   help="with --checkpoint: stop after the first Newton step that ends this many seconds into the run; "
                        "the derivatives are not started after it either")
    p.add_argument("--time-budget", type=float, default=0.0,
                   help="with --checkpoint: a Newton step is not started if, judged by the last one, it would end "
                        "later than this many seconds into the run")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from mpi4py import MPI                  # before hippymfem: then it does not pin one GPU per process
    import hippymfem as hm
    import antarctica as an
    import stokes as st
    from hippymfem.modeling.variables import ADJOINT, PARAMETER, STATE

    comm = MPI.COMM_WORLD
    rank0 = comm.rank == 0
    T0 = time.time()
    # what the command line cannot have: one line from one rank, not a traceback from each
    if a.solver in ("dd", "cudss") and not st.have_cudss():
        raise SystemExit("--solver %s factorizes with NVIDIA's cuDSS, which is not installed here (nvmath-python): "
                         "--solver columns runs without it" % a.solver if rank0 else 1)
    if a.solver == "columns" and a.coarse == "direct" and (comm.size > 1 or not st.have_cudss()):
        raise SystemExit("--coarse direct factorizes the collapsed problem with NVIDIA's cuDSS on one rank (%s): "
                         "--coarse ilu runs anywhere" % ("%d ranks here" % comm.size if comm.size > 1 else
                                                         "nvmath-python is not installed here") if rank0 else 1)
    if a.measure and (a.solver != "columns" or a.steps or a.checkpoint or a.save_state or min(a.repeats, a.krylov_its) < 1):
        raise SystemExit("--measure goes with --solver columns, without --steps, --checkpoint or --save-state (it solves "
                         "nothing), and with --repeats and --krylov-its of 1 at least" if rank0 else 1)
    if a.multigrid and (a.solver != "columns" or a.refine < a.mg_levels - 1 or a.tongue_boxes or a.setup_every > 1):
        raise SystemExit("--multigrid goes with --solver columns and --refine 1 or more (its coarse level is the mesh "
                         "before the last refinement), without --tongue-boxes or --setup-every" if rank0 else 1)

    def say(*x):
        if rank0:
            print("[%7.1f s] " % (time.time() - T0) + " ".join(str(v) for v in x), flush=True)

    def rank_file(folder):
        return os.path.join(folder, "state_r%04d_of%04d.npz" % (comm.rank, comm.size))

    def saved_files(folder):
        # the files of the run that saved the solution in folder, whatever its ranks
        import glob
        return sorted(glob.glob(os.path.join(folder, "state_r*_of*.npz")))

    def read_state(folder, X2, X1):
        """The solution saved in ``folder`` for this rank, whose nodes are ``X2`` (velocity) and
        ``X1`` (pressure): the rank's own file when the run that saved it had as many ranks;
        else, from every file of that run, the nodes of this rank's columns (each rank of
        either run owns whole columns, and the files hold every node once; 2026-11-29)."""
        if os.path.exists(rank_file(folder)):
            return np.load(rank_file(folder))
        files = saved_files(folder)
        if not files:
            raise SystemExit("no solution saved in %s" % folder)

        def keys(X):
            # a column by its horizontal position (km, to 0.1 m as column_interpolate)
            ix = np.rint(X[:, 0] * 1e4).astype(np.int64) + (1 << 26)
            iy = np.rint(X[:, 1] * 1e4).astype(np.int64) + (1 << 26)
            return (ix << 27) + iy

        mine2, mine1 = np.unique(keys(X2)), np.unique(keys(X1))
        got = {"X2": [], "u": [], "X1": [], "p": []}
        for f in files:
            with np.load(f) as z:
                m2, m1 = np.isin(keys(z["X2"]), mine2), np.isin(keys(z["X1"]), mine1)
                got["X2"].append(z["X2"][m2])
                got["u"].append(z["u"][:, m2])
                got["X1"].append(z["X1"][m1])
                got["p"].append(z["p"][m1])
                meta = {k: z[k] for k in ("nz", "res", "refine", "unknowns") if k in z.files}
        out = {k: np.concatenate(v, axis=1 if k == "u" else 0) for k, v in got.items()}
        # every column of this rank must be there; its nodes need not match ours in number, since a solution
        # saved with other layers is interpolated along the columns (Lux, 2026-11-29: the node counts differed
        # by 5/9 when a 2-layer solution started a 4-layer run on other ranks, and the old check failed)
        got2, got1 = np.unique(keys(out["X2"])), np.unique(keys(out["X1"]))
        if not (np.array_equal(got2, mine2) and np.array_equal(got1, mine1)):
            raise RuntimeError("the solution in %s does not hold this rank's columns (%d of %d, %d of %d)"
                               % (folder, got2.size, mine2.size, got1.size, mine1.size))
        out.update(meta)
        say("read the solution of %d ranks in %s onto %d" % (len(files), folder, comm.size))
        return out

    carry = {}

    def through_refinement(mesh, step):
        """The solution to start from, put on the mesh of the columns before it is refined
        (interpolated along the columns there) and carried through every refinement by
        MFEM; the positions of the nodes go along, to check the numbering afterwards."""
        import mfem.par as mfem

        if step == 0:
            fec2, fec1 = mfem.H1_FECollection(2, 3), mfem.H1_FECollection(1, 3)
            fu = mfem.ParFiniteElementSpace(mesh, fec2, 3, mfem.Ordering.byNODES)
            fp = mfem.ParFiniteElementSpace(mesh, fec1)
            X2, X1 = hm.FunctionSpace.H1(mesh, 2).coordinates(), hm.FunctionSpace.H1(mesh, 1).coordinates()
            z = read_state(a.start_from, X2, X1)
            carry["nz"] = int(z["nz"])
            fields = {"u": (fu, column_interpolate(z["X2"], z["u"], X2, 2).ravel()), "x2": (fu, X2.T.ravel()),
                      "p": (fp, column_interpolate(z["X1"], z["p"][None], X1, 1)[0]), "x1": (fp, X1[:, 2].copy())}
            for k, (fes, vals) in fields.items():
                gf = mfem.ParGridFunction(fes)
                gf.SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(vals)))
                carry[k] = gf
            carry["keep"] = (fec2, fec1, fu, fp)
        else:
            carry["keep"][2].Update()
            carry["keep"][3].Update()
            for k in ("u", "x2", "p", "x1"):
                carry[k].Update()

    # a solution saved on the mesh of the columns goes through the refinements; one saved
    # on a mesh refined as this one is only interpolated along the columns
    saved_refine = None
    # a later job of a checkpointed solve continues from its checkpoint: the solution to
    # start from is not read again
    resumed = comm.bcast(bool(a.start_from and a.checkpoint and os.path.exists(os.path.join(a.checkpoint, "forward.json")))
                         if rank0 else None)
    if a.start_from and not resumed:
        with np.load(rank_file(a.start_from) if os.path.exists(rank_file(a.start_from))
                     else (saved_files(a.start_from) or [rank_file(a.start_from)])[0]) as z:
            saved_refine = comm.bcast(int(z["refine"]) if "refine" in z.files else 0 if rank0 else None)
        if saved_refine not in (0, a.refine):
            raise SystemExit("the solution in %s is on a mesh refined %d times, this one %d" % (a.start_from, saved_refine, a.refine))
    carried = bool(a.start_from) and not resumed and a.refine > 0 and saved_refine == 0
    t0 = time.time()
    if a.grid == "bedmap3":
        if a.cell is None:
            raise SystemExit("--grid bedmap3 needs --cell" if rank0 else 1)
        grid = an.load_grid("bedmap3", int(round(2 * a.cell)), comm=comm)
    else:
        grid = an.ModelGrid.load(a.res, comm=comm)
    fine = None
    if a.fine_cell:
        if a.grid != "bedmap3" or not a.refine or abs(a.fine_cell - grid.h / 2 ** a.refine) > 1e-9:
            raise SystemExit("--fine-cell goes with --grid bedmap3 and --refine, and is the refined cells' size (%g km)"
                             % (grid.h / 2 ** a.refine) if rank0 else 1)
        fine = an.load_grid("bedmap3", int(round(2 * a.fine_cell)), comm=comm)
    cols = an.Columns(grid, a.nz)
    # an inversion that took the shelves' stiffness with the friction gives both (its map.npy holds theta on the shelves)
    joint = False
    cap = None
    if a.friction_from and a.grid == "bedmap3":
        was = comm.bcast(json.load(open(os.path.join(a.friction_from, "args.json"))) if rank0 else None)
        joint = was.get("shelf_rheology", "fixed") == "invert"
        # and its friction law: the cap on the coefficient that its inversion had (run.py's 1e6 MPa a/km
        # for observed data), without which its parameter is not the same friction
        cap = was.get("friction_cap") or None
    pb = st.IceSheet(cols, comm, refine=a.refine, solver=None, verbose=rank0, fine_grid=fine, shelf_rheology=joint,
                     partition="columns" if a.solver in ("dd", "columns") else "metis",
                     on_mesh=through_refinement if carried else None, penalty=a.penalty, gamma=a.gamma, friction_cap=cap,
                     penalty_normals=a.penalty_normals, eps_strain=a.eps_strain)
    if a.newton_rtol:
        pb.forward_rtol = a.newton_rtol
    # --multigrid: the same ice sheet on the mesh before the last refinement, the coarse level of the V-cycle (cut into the
    # same columns: its cells are the parents of the fine ones on every rank)
    pbc = None
    if a.multigrid:
        # its vertices on the fine level's geometry (--fine-cell's grid) where they lie on that grid's nodes, which the
        # fine mesh's own vertices there are on (--mg-geometry fine); "own": the coarse grid's (or a grid of its cells'
        # size), whose layers' thicknesses differ from the fine mesh's at the margins (B 47 % off at 8 -> 4 km)
        if a.mg_geometry == "fine":
            fine_c = fine
        else:
            fine_c = an.load_grid("bedmap3", int(round(2 * grid.h / 2 ** (a.refine - 1))), comm=comm) \
                if a.fine_cell and a.refine > 1 else None
        pbc = st.IceSheet(cols, comm, refine=a.refine - 1, solver=None, verbose=False, fine_grid=fine_c,
                          shelf_rheology=joint, partition="columns", penalty=a.penalty, gamma=a.gamma, friction_cap=cap,
                          penalty_normals=a.penalty_normals, eps_strain=a.eps_strain,
                          fine_geometry_always=a.mg_geometry == "fine" and fine_c is not None)
        szc = pbc.summary()
        say("multigrid: the coarse level, %g km cells and %d layers: %d unknowns"
            % (grid.h / 2 ** (a.refine - 1), a.nz * 2 ** (a.refine - 1), szc["velocity_dofs"] + szc["pressure_dofs"]))
    # --mg-levels 3: the mesh two refinements back as well, the coarsest level (the middle one then a V-cycle itself)
    pbcc = None
    if a.multigrid and a.mg_levels == 3:
        pbcc = st.IceSheet(cols, comm, refine=a.refine - 2, solver=None, verbose=False, fine_grid=fine_c,
                           shelf_rheology=joint, partition="columns", penalty=a.penalty, gamma=a.gamma, friction_cap=cap,
                           penalty_normals=a.penalty_normals, eps_strain=a.eps_strain,
                           fine_geometry_always=a.mg_geometry == "fine" and fine_c is not None)
        szcc = pbcc.summary()
        say("multigrid: the coarsest level, %g km cells and %d layers: %d unknowns"
            % (grid.h / 2 ** (a.refine - 2), a.nz * 2 ** (a.refine - 2), szcc["velocity_dofs"] + szcc["pressure_dofs"]))
    if a.friction_from:
        # a calibrated parameter's stiffness of the grounded ice (tools/calibrate.py): x, y, theta at its
        # friction's nodes, the rate factor there times exp(theta)
        gt = os.path.join(a.friction_from, "grounded_theta.npy")
        if comm.bcast(os.path.exists(gt) if rank0 else None):
            pts = comm.bcast(np.load(gt) if rank0 else None)
            lo, hi = pb.soften_grounded(pts)
            say("rheology: the grounded ice's rate factor times exp(theta) of %s (%d nodes; theta %.3f to %.3f here)"
                % (gt, pts.shape[0], lo, hi))
            if pbc is not None:
                pbc.soften_grounded(pts)
            if pbcc is not None:
                pbcc.soften_grounded(pts)
    if a.solver == "cudss":
        import gpu_direct
        pb.solver = gpu_direct.CuDSSDirect(comm, precision=a.factors)
    elif a.solver == "columns":
        import matrixfree
        kw = dict(rtol=a.rtol, forcing=a.forcing, rtol_loose=a.rtol_loose, restart=a.restart, coarse_maxit=a.coarse_maxit,
                  coarse_rtol=a.coarse_rtol, schur_every=a.schur_every, sweeps=a.sweeps,
                  smooth_range=a.smooth_range, coarse=a.coarse, wait=a.measure,
                  coarse_krylov=a.coarse_krylov, coarse_frame=a.coarse_frame, augment=a.augment,
                  deflate=a.deflate, deflate_recycle=a.deflate_recycle, setup_every=a.setup_every)
        if a.multigrid:
            import multilevel
            if a.mg_held:
                os.environ["HM_MG_HELD"] = a.mg_held
            middle = None
            if pbcc is not None:
                # the middle level: the same V-cycle over the coarsest (its preconditioner applied once a cycle above)
                mkw = dict(kw)
                mkw.update(deflate=0, deflate_recycle=False, setup_every=1, forcing=False, restart=2, verbose=False)
                middle = multilevel.TwoLevelStokes(pbc, pbcc, nu=a.mg_sweeps, inner=a.mg_inner,
                                                   level_its=a.mg_coarse_its if a.mg_coarsest_its is None else a.mg_coarsest_its,
                                                   level_rtol=a.mg_coarse_rtol, scale=a.mg_scale,
                                                   project_bed=bool(a.mg_project), fine_collapsed=bool(a.mg_collapsed),
                                                   **mkw)
            pb.solver = multilevel.TwoLevelStokes(pb, pbc, nu=a.mg_sweeps, inner=a.mg_inner, level_its=a.mg_coarse_its,
                                                  level_rtol=a.mg_coarse_rtol, scale=a.mg_scale,
                                                  project_bed=bool(a.mg_project), fine_collapsed=bool(a.mg_collapsed),
                                                  mask_floating=bool(a.mg_mask_floating), mask_gz=a.mg_mask_gz,
                                                  line_fix=bool(a.mg_line_fix), coarse_pressure=bool(a.mg_coarse_pressure),
                                                  coarse_solver=middle, **kw)
            if a.mg_galerkin:
                pb.solver.use_galerkin()
        else:
            pb.solver = matrixfree.ColumnStokes(pb, **kw)
        if a.tongue_boxes:
            pb.solver.set_coarse_modes(tongue_modes(pb.solver, pb, comm, a.tongue_boxes))
        # HM_COLLAPSED_AMG_FINE: BoomerAMG settings of the finest level's collapsed problem only, over
        # HM_COLLAPSED_AMG (matrixfree._amg_options)
        pb.solver.amg_extra = os.environ.get("HM_COLLAPSED_AMG_FINE", "")
    else:
        pb.solver = st.BlockFGMRES(pb, rtol=a.rtol)
    pb.good_step = a.good_step
    t_setup = time.time() - t0
    sz = pb.summary()
    unknowns = sz["velocity_dofs"] + sz["pressure_dofs"]
    say("icesheet scale: %g km grid, %d levels: %d elements, %d unknowns (%d velocity, %d pressure), "
        "%d parameters, %d ranks; setup %.1f s"
        % (grid.h / 2 ** a.refine, a.nz * 2 ** a.refine, sz["elements"], unknowns, sz["velocity_dofs"],
           sz["pressure_dofs"], sz["parameters"], comm.size, t_setup))
    m = pb.Vm.vector()
    xy = pb.Vm.coordinates()
    if a.friction_from:
        # an inversion's MAP point: its friction, and a joint inversion's stiffness of the shelves, at this mesh's nodes
        m.array[:] = st.parameter_from_run(a.friction_from, pb, xy[:, :2], comm)
        if a.measure and not a.start_from:
            # the shallow-ice state of --measure wants a friction at every node of the grid, the shelves' too:
            # the run's friction alone, carried under the shelves (where its parameter is their stiffness)
            import types
            J, I = np.nonzero(grid.node_used)
            logf = np.zeros(grid.node_used.shape)          # 0 where no ice: weighted 0, and NaN * 0 is NaN
            logf[J, I] = st.parameter_from_run(a.friction_from, types.SimpleNamespace(shelf_rheology=False),
                                               np.column_stack((grid.xn[I], grid.yn[J])), comm)
    else:
        # the friction of the driving stress at the nodes of the grid, between them (a refined mesh) interpolated in its log
        logf = np.log(grid.driving_stress_friction())
        fx, fy = (xy[:, 0] - grid.xn[0]) / grid.h, (xy[:, 1] - grid.yn[0]) / grid.h
        I, J = np.floor(fx + 1e-9).astype(int), np.floor(fy + 1e-9).astype(int)
        tx, ty = np.clip(fx - I, 0.0, 1.0), np.clip(fy - J, 0.0, 1.0)
        I1, J1 = I + (tx > 1e-9), J + (ty > 1e-9)
        tx, ty = np.where(tx > 1e-9, tx, 0.0), np.where(ty > 1e-9, ty, 0.0)
        m.array[:] = ((1 - tx) * (1 - ty) * logf[J, I] + tx * (1 - ty) * logf[J, I1]
                      + (1 - tx) * ty * logf[J1, I] + tx * ty * logf[J1, I1])
    if not np.all(np.isfinite(m.array)):
        raise RuntimeError("the friction is not defined at a node of the footprint")
    def coarse_parameter(pbx):
        # a coarse level's parameter, made as the fine one's at its own nodes
        mc, xyc = pbx.Vm.vector(), pbx.Vm.coordinates()
        if a.friction_from:
            mc.array[:] = st.parameter_from_run(a.friction_from, pbx, xyc[:, :2], comm)
        else:
            lf = np.log(grid.driving_stress_friction())
            fx, fy = (xyc[:, 0] - grid.xn[0]) / grid.h, (xyc[:, 1] - grid.yn[0]) / grid.h
            I, J = np.floor(fx + 1e-9).astype(int), np.floor(fy + 1e-9).astype(int)
            tx, ty = np.clip(fx - I, 0.0, 1.0), np.clip(fy - J, 0.0, 1.0)
            I1, J1 = I + (tx > 1e-9), J + (ty > 1e-9)
            tx, ty = np.where(tx > 1e-9, tx, 0.0), np.where(ty > 1e-9, ty, 0.0)
            mc.array[:] = ((1 - tx) * (1 - ty) * lf[J, I] + tx * (1 - ty) * lf[J, I1]
                           + (1 - tx) * ty * lf[J1, I] + tx * ty * lf[J1, I1])
        if not np.all(np.isfinite(mc.array)):
            raise RuntimeError("the coarse level's friction is not defined at a node of its footprint")
        return pbx.to_bed(mc)

    if pbc is not None:
        pb.solver.set_coarse_parameter(coarse_parameter(pbc))
        if pbcc is not None:
            pb.solver.Sc.set_coarse_parameter(coarse_parameter(pbcc))
    x = [pb.generate_state(), m, pb.generate_state()]
    if a.steps:
        m3 = pb.to_bed(m)
        u, p_ = pb.Vv.vector(), pb.Vs.vector()
        rows = []
        for k in range(a.steps):
            t0 = time.time()
            ru, rp = pb.residual(u, p_, m3, 1e-2)
            t1 = time.time()
            J = pb.linearization(u, p_, m3, 1e-2)             # the state itself for a solver without a matrix
            t2 = time.time()
            pb._factorize(J)
            t3 = time.time()
            rhs = pb.generate_state(); pb.join(ru, rp, rhs); rhs.scale(-1.0)
            d = pb.generate_state()
            pb._solve(d, rhs)
            t4 = time.time()
            du, dp = pb.split(d)
            u.axpy(1.0, du); p_.axpy(1.0, dp)
            rn = np.sqrt(ru.inner(ru) + rp.inner(rp))
            rows.append(dict(residual_s=t1 - t0, assemble_s=t2 - t1, setup_s=t3 - t2, solve_s=t4 - t3, residual=float(rn)))
            say("step %d: |r| %.3e; residual %.1f s, Jacobian %.1f s, %s %.1f s, solve %.1f s"
                % (k, rn, t1 - t0, t2 - t1, "factorization" if a.solver == "cudss" else "block factorizations", t3 - t2, t4 - t3))
        rec = dict(args=vars(a), sizes=sz, unknowns=unknowns, grid_km=grid.h, setup_s=t_setup, steps=rows,
                   solver=pb.solver.describe() if hasattr(pb.solver, "describe") else None)
        if a.out and rank0:
            with open(a.out, "w") as fh:
                json.dump(rec, fh, indent=1)
        say("done in %.1f s" % (time.time() - T0))
        return 0
    def write(rec):
        if a.out and rank0:
            with open(a.out + ".tmp", "w") as fh:
                json.dump(rec, fh, indent=1)
            os.replace(a.out + ".tmp", a.out)

    def nodes():
        # the nodes of the scalar Q2 space, which number each velocity component, and of Q1
        return hm.FunctionSpace.H1(pb.mesh, pb.order).coordinates(), pb.Vs.coordinates()

    if resumed:
        pb.start_from([pb.generate_state(), m, None])       # a warm solve: its iterate is in the checkpoint
        say("forward: continuing the solve started from %s" % a.start_from)
    elif a.start_from:
        import mfem.par as mfem

        X2, X1 = nodes()
        s0 = pb.generate_state()
        u0, p0 = pb.Vv.vector(), pb.Vs.vector()
        if carried:
            got = {}
            for k, n in (("u", pb.nv), ("x2", pb.nv), ("p", pb.np), ("x1", pb.np)):
                tv = mfem.Vector(n)
                carry[k].GetTrueDofs(tv)
                # with MFEM on the GPUs (HIPPYMFEM_HYPRE_DEVICE=1) the refinement's transfer and GetTrueDofs run
                # there and leave the host copy stale: make it valid before NumPy reads it (2026-11-29: without
                # this the 1 km runs from a 2 km solution stopped at the check below, 1e3 km apart)
                getattr(tv, "HostRead", lambda: None)()
                got[k] = np.array(tv.GetDataArray())
            # (the vertices put on a finer grid's base and surface, --fine-cell, moved in height after the
            # refinement carried the positions: the nodes are matched by their columns then)
            moved = pb.fine_grid is not None
            k2 = 2 if moved else 3
            off = max(float(np.abs(got["x2"].reshape(3, -1).T[:, :k2] - X2[:, :k2]).max()) if X2.size else 0.0,
                      0.0 if moved else float(np.abs(got["x1"] - X1[:, 2]).max()) if X1.size else 0.0)
            if comm.allreduce(off, op=MPI.MAX) > 1e-8:
                raise RuntimeError("the refined spaces are not numbered as the problem's (%.1e km apart)" % off)
            u0.array[:], p0.array[:] = got["u"], got["p"]
            nz0 = carry["nz"]
            carry.clear()
        else:
            z = read_state(a.start_from, X2, X1)
            u0.array.reshape(3, -1)[:] = column_interpolate(z["X2"], z["u"], X2, pb.order)
            p0.array[:] = column_interpolate(z["X1"], z["p"][None], X1, 1)[0]
            nz0 = int(z["nz"]) * 2 ** saved_refine
            del z
        pb.join(u0, p0, s0)
        pb.start_from([s0, m, None])
        say("forward: starting from the solution in %s (%d levels there), interpolated along the columns%s"
            % (a.start_from, comm.bcast(nz0 if rank0 else None), " and through the refinement" if carried else ""))
        del X2, X1, u0, p0, s0
    if a.measure:
        if a.start_from:
            u, p_ = pb.split(pb._state0)
        else:
            # on the columns of the solver's layouts and their levels, which a mesh of columns spaces
            # equally: no node is asked for its place (a loop over the elements in the library)
            S, h = pb.solver, grid.h / 2 ** a.refine
            u, p_ = pb.Vv.vector(), pb.Vs.vector()

            def state(c, step):
                xy = np.column_stack((grid.xn[0] + step * c.ix[:c.nco], grid.yn[0] + step * c.iy[:c.nco]))
                return pb.shallow_ice(xy, np.linspace(0.0, 1.0, c.L), logf)

            U = np.ascontiguousarray(state(S.cu, h / pb.order)[0].transpose(1, 2, 0))        # (columns, levels, 3)
            u.array[:] = S.cp.asnumpy(S.from_layout_u(S.cp.asarray(U.ravel())))
            p_.array[:] = S.cp.asnumpy(S.from_layout_p(S.cp.asarray(state(S.cq, h)[1].ravel())))
        rec = dict(args=vars(a), sizes=sz, unknowns=unknowns, grid_km=grid.h, setup_s=t_setup,
                   state="the solution in %s" % a.start_from if a.start_from else "shallow ice")
        measure(pb, u, p_, pb.to_bed(m), a, rec, write, say)
        say("done in %.1f s" % (time.time() - T0))
        return 0
    deadline = T0 + a.time_limit if a.time_limit else None
    if a.checkpoint:
        pb.set_checkpoint(a.checkpoint, deadline, warm=bool(a.start_from),
                          budget_end=T0 + a.time_budget if a.time_budget else None, every=a.checkpoint_every)
    t0 = time.time()
    try:
        pb.solveFwd(x[STATE], x)
    except st.ForwardStopped as e:
        say("forward: %s (%d linear solves so far, %.1f s assembling, %.1f s in solver setup, %.1f s solving); "
            "run again to continue" % (e, pb.counters["solves"], pb.counters["assemble_s"], pb.counters["factor_s"],
                                       pb.counters["solve_s"]))
        return 0
    t_fwd = pb.last_forward["seconds"] if a.checkpoint else time.time() - t0
    flux = pb.mass_flux(x[STATE])
    qoi = {r: pb.qoi(x[STATE], r) for r in pb.qoi_names()}
    rec = dict(args=vars(a), sizes=sz, unknowns=unknowns, grid_km=grid.h, setup_s=t_setup, forward_s=t_fwd,
               forward=pb.last_forward, counters=dict(pb.counters), mass_flux_gt_a=flux, qoi_gt_a=qoi,
               fine_geometry=getattr(pb, "fine_geometry", None))
    # what an earlier job of the same run already measured (the derivatives, one at a time)
    prev = comm.bcast(json.load(open(a.out)) if rank0 and a.out and a.checkpoint and os.path.exists(a.out) else {})
    for k in ("linearization_s", "gradient_s", "gradient_norm", "gradient_krylov", "hessian_action_s",
              "hessian_krylov", "hessian_inner"):
        if k in prev:
            rec[k] = prev[k]
    if hasattr(pb.solver, "describe"):
        rec["forward_solver"] = pb.solver.describe()
    if a.save_state:
        if rank0:
            os.makedirs(a.save_state, exist_ok=True)
        comm.Barrier()
        us, ps = pb.split(x[STATE])
        X2, X1 = nodes()
        np.savez(rank_file(a.save_state), X2=X2, X1=X1, u=np.asarray(us.array).reshape(3, -1), p=np.asarray(ps.array),
                 nz=a.nz, res=a.res, refine=a.refine, unknowns=unknowns)
        comm.Barrier()
        say("forward: the solution and its nodes saved in %s" % a.save_state)
        del us, ps, X2, X1
    u = pb.velocity(x[STATE])
    sp = comm.allreduce(float(np.max(np.sqrt((u.array.reshape(3, -1) ** 2).sum(axis=0))) if u.local_size else 0.0), op=MPI.MAX)
    # where the fastest ice is (the velocity's true dofs are ordered by component, each
    # block in the numbering of the scalar Q2 space)
    import mfem.par as mfem
    if pb.Vv.fes.GetOrdering() == mfem.Ordering.byNODES:
        X = hm.FunctionSpace.H1(pb.mesh, pb.order).coordinates()
        speed = np.sqrt((u.array.reshape(3, -1) ** 2).sum(axis=0))
        top = np.argsort(speed)[::-1][:5]
        mine = [dict(speed_m_a=1e3 * float(speed[i]), x=float(X[i, 0]), y=float(X[i, 1]), z=float(X[i, 2]),
                     u=[1e3 * float(c) for c in u.array.reshape(3, -1)[:, i]]) for i in top]
        allv = sorted(sum(comm.allgather(mine), []), key=lambda d: -d["speed_m_a"])[:8]
        for d in allv:
            Jn = int(np.rint((d["y"] - grid.yn[0]) / grid.h)); In = int(np.rint((d["x"] - grid.xn[0]) / grid.h))
            d.update(surface_km=float(grid.s[Jn, In]), bed_km=float(grid.b[Jn, In]))
        say("fastest ice: " + "; ".join("%.0f m/a at (%.0f, %.0f, %.3f) km, s %.3f b %.3f, u %s"
                                       % (d["speed_m_a"], d["x"], d["y"], d["z"], d["surface_km"], d["bed_km"],
                                          ", ".join("%.0f" % c for c in d["u"])) for d in allv[:4]))
        rec["fastest"] = allv
    say("forward: %.1f s, %d Newton steps in %d stages (%d linear solves, %.1f s assembling, %.1f s in solver setup, "
        "%.1f s solving); fastest ice %.0f m/a; mass flux %.0f Gt/a; residual %.1e of the loads"
        % (t_fwd, pb.last_forward["newton"], pb.last_forward["stages"], pb.counters["solves"], pb.counters["assemble_s"],
           pb.counters["factor_s"], pb.counters["solve_s"], 1e3 * sp, flux,
           pb.last_forward["residual_norm"] / pb.last_forward["loads_norm"]))
    if pb.has_shelves:
        say("forward: discharge of the grounded ice %.0f Gt/a (East Antarctica %.0f, Totten Glacier %.1f), %.0f of it across "
            "the grounding line into the shelves; calving through the shelves' fronts %.0f Gt/a; into the ocean in all %.0f Gt/a"
            % (qoi["discharge_all"], qoi["discharge_east"], qoi["discharge_totten"], qoi["gl_all"], qoi["calving_all"], flux))
    write(rec)

    def late():
        # rank 0's clock: every rank takes the same branch
        return comm.bcast(deadline is not None and time.time() > deadline if comm.rank == 0 else None, root=0)

    def krylov(n):
        return [int(i) for i in getattr(pb.solver, "iterations", [])[-n:]]

    def time_left():
        # seconds before the solver's deadline (--time-budget), on rank 0's clock: every rank takes the same branch
        end = getattr(pb.solver, "deadline", None) if a.time_budget else None
        return float("inf") if end is None else comm.bcast(end - time.time() if comm.rank == 0 else None, root=0)

    def finished():
        # whether the last linear solve got to its tolerance (a solve past the deadline returns what it has)
        return not getattr(pb.solver, "timed_out", False)

    if not a.no_derivatives and not ("gradient_s" in rec and ("hessian_action_s" in rec or a.gradient_only)) and not late():
        # the Jacobian at the solution and its factorization (or the preconditioner's)
        if a.time_budget and hasattr(pb.solver, "deadline"):
            pb.solver.deadline = T0 + a.time_budget - 30.0          # a solve returns what it has by then
        t0 = time.time()
        pb._at(x)
        rec["linearization_s"] = time.time() - t0
        say("derivatives: the Jacobian at the solution and its %s, %.1f s"
            % ("factorization" if a.solver == "cudss" else "preconditioner", rec["linearization_s"]))
        # a part counts as done (and is not done again by a later job) only if its solves got to their tolerance:
        # one cut short by the deadline is recorded as partial, and a part is not begun without the time for it
        if "gradient_s" not in rec and time_left() > 60.0:
            # a gradient: one adjoint solve with a misfit-like source (the surface velocity
            # against 0.9 of itself), then C^T lambda
            rhs = pb.generate_state()
            rhs.array[:pb.nv] = 0.1 * u.array
            t0 = time.time()
            pb.solveAdj(x[ADJOINT], x, rhs)
            done = finished()
            g = pb.generate_parameter()
            pb.evalGradientParameter(x, g)
            part = dict(s=time.time() - t0, norm=float(g.norm()), krylov=krylov(1))
            rec.update({("gradient_%s" if done else "gradient_partial_%s") % k: v for k, v in part.items()})
            say("derivatives: gradient (adjoint solve%s) %.1f s%s"
                % (", %d iterations" % part["krylov"][0] if part["krylov"] else "", part["s"],
                   "" if done else ": cut short by the deadline, not counted"))
            write(rec)
        # two incremental solves, each about as long as the adjoint one
        need = 2.2 * rec.get("gradient_s", rec.get("gradient_partial_s", 0.0)) + 60.0
        if "hessian_action_s" not in rec and not a.gradient_only and time_left() > need:
            # one Gauss-Newton Hessian action: C dm, two incremental solves, C^T
            t0 = time.time()
            pb.setLinearizationPoint(x, True)
            dm = pb.generate_parameter()
            dm.array[:] = np.sin(xy[:, 0] / 300.0) * np.cos(xy[:, 1] / 300.0)
            cu = pb.generate_state()
            pb.apply_ij(ADJOINT, PARAMETER, dm, cu)
            cu.scale(-1.0)
            uh = pb.generate_state()
            pb.solveIncremental(uh, cu, False)
            done = finished()
            lam = pb.generate_state()
            uh.scale(-1.0)
            pb.solveIncremental(lam, uh, True)
            done = done and finished()
            hdm = pb.generate_parameter()
            pb.apply_ij(PARAMETER, ADJOINT, lam, hdm)
            part = dict(s=time.time() - t0, krylov=krylov(2), inner=float(hdm.inner(dm)))
            rec.update({("hessian_action_%s" if done else "hessian_partial_%s") % k: v for k, v in part.items()})
            say("derivatives: Gauss-Newton Hessian action (two incremental solves%s) %.1f s%s"
                % (", %s iterations" % " and ".join(str(i) for i in part["krylov"]) if part["krylov"] else "",
                   part["s"], "" if done else ": cut short by the deadline, not counted"))
        elif "hessian_action_s" not in rec and not a.gradient_only:
            say("derivatives: no Hessian action in this job (%.0f s left, about %.0f s needed)" % (time_left(), need))
        if hasattr(pb.solver, "describe"):
            rec["solver"] = pb.solver.describe()
    rec["seconds"] = time.time() - T0
    write(rec)
    say("done in %.1f s" % rec["seconds"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        # one rank's error must end the run: the others would wait for it until the job's limit
        import traceback

        from mpi4py import MPI

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        if MPI.COMM_WORLD.size > 1:
            # the rank leaves with an error, and the launcher ends the others (srun
            # --kill-on-bad-exit, mpirun by default).  MPI_Abort did not end a run under
            # Slurm's PMIx on PACE Nexus: with every rank gone, srun (and once Slurm's step
            # daemon) waited until the job's limit
            if os.environ.get("ICESHEET_ABORT", "exit") == "abort":
                MPI.COMM_WORLD.Abort(1)
            os._exit(1)
        raise
