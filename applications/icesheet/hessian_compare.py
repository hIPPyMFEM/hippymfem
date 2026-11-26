# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""Point spread functions against the low rank: approximations of the Gauss-Newton misfit
Hessian ``H`` of a ``run.py`` inversion at its MAP point, by their errors on test vectors and as
preconditioners of the posterior's precision ``H + R``.

    python hessian_compare.py <run folder> <record folder> <low rank folder> [the run's options]

``<low rank folder>``: the ``lowrank`` folder of ``run.py --stages eig`` on the same problem at the
same point, read and never written (its job may be running): its first ``r`` columns give the
low rank of ``2 r`` products.  Settings by environment: ``HC_REACH`` (km, 120), ``HC_STRIDES``
(``2,4,8``), ``HC_RANKS`` (columns of the low rank, ``570,1070,2070,4070,8070``), ``HC_HYBRID``
(ranks for low rank + local, ``570,1070``), ``HC_PCG`` (which preconditioners to run, all by
default), ``HC_PCG_MAXIT`` (600).

What it computes, each costly step saved in the record folder so that a stopped job resumes:

1. ``H`` times the combs of unit vectors whose teeth are ``2 reach`` apart on the parameter's
   lattice (``localhessian.comb_products``): ``(2 reach / step)^2`` products give every node's
   column within the reach, and every coarser lattice of sample points is a subset of them.
2. ``H`` times test vectors: white ones and samples of the prior, and ``H 1``.
3. The approximations, each with the number of products it would cost alone:
   ``local`` (every node's column within the reach, ``localhessian.sparse_from_combs``);
   ``psf<t>`` and ``psf<t>v`` (``localhessian.psf_from_combs``: the columns of every ``t``-th node
   in x and y, interpolated; ``v`` with the volumes of ``H 1``); ``lowrank<r>`` (the
   Rayleigh-Ritz projection on the run's first ``r`` columns, ``R Q T Q^T R``); and
   ``lowrank<r>+local``, ``lowrank<r>+psf<t>``: the low rank, and the local or PSF matrix of what
   it leaves, ``H - H_r``, whose combs' products are those of ``H`` less ``H_r`` times the combs
   (no products more).  A floating shelf is a membrane: its stiffness at one node moves all of
   it, which no reach holds, and the low rank is to take that part.
4. Errors of their products on the test vectors (on the grounded and the floating nodes apart),
   and preconditioned conjugate gradients on ``(H + R) w = b`` with the TRUE ``H`` and prior
   samples ``w``: iterations to 1e-8 and the extreme eigenvalues of the preconditioned matrix
   from the iteration's Lanczos coefficients.  A sparse matrix plus the prior that is not
   positive definite gives no preconditioner and no posterior; that is recorded.
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as rn                                                             # noqa: E402
import localhessian as lh                                                    # noqa: E402

T0 = time.time()


def say(msg):
    print("[%8.1f s] compare: %s" % (time.time() - T0, msg), flush=True)


def env_list(name, default, cast=int):
    v = os.environ.get(name, default)
    return [cast(x) for x in v.split(",") if x.strip()] if v else []


class Record:
    def __init__(self, folder):
        self.f = os.path.join(folder, "compare.json")
        self.d = json.load(open(self.f)) if os.path.exists(self.f) else {}

    def put(self, key, value):
        self.d[key] = value
        json.dump(self.d, open(self.f + ".tmp", "w"), indent=1, default=float)
        os.replace(self.f + ".tmp", self.f)


class PriorOps:
    """``R = A M^-1 A`` and ``R^-1 = A^-1 M A^-1`` on blocks of host arrays, the solves by cuDSS."""

    def __init__(self, As, Ms, comm):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        import gpu_direct

        self.cp = cp
        n = As.shape[0]
        self.A, self.M = csp.csr_matrix(As), csp.csr_matrix(Ms)
        self.Asol = gpu_direct.CuDSSDirect(comm, spd=True)
        self.Asol.factorize_csr(n, As.indptr, As.indices, As.data)
        self.Msol = gpu_direct.CuDSSDirect(comm, spd=True)
        self.Msol.factorize_csr(n, Ms.indptr, Ms.indices, Ms.data)

    def R(self, X):
        cp = self.cp
        Y = self.A @ self.Msol.solve_many(cp.asfortranarray(self.A @ cp.asarray(X)), refine=1)
        return cp.asnumpy(Y)

    def R_dev(self, X):
        """R on a device array, kept there."""
        cp = self.cp
        return self.A @ self.Msol.solve_many(cp.asfortranarray(self.A @ X), refine=1)

    def Rinv_dev(self, X):
        cp = self.cp
        return self.Asol.solve_many(cp.asfortranarray(self.M @ self.Asol.solve_many(cp.asfortranarray(X), refine=1)), refine=1)

    def Rinv(self, X):
        cp = self.cp
        Y = self.Asol.solve_many(cp.asfortranarray(self.M @ self.Asol.solve_many(cp.asfortranarray(cp.asarray(X)), refine=1)),
                                 refine=1)
        return cp.asnumpy(Y)


def lanczos_range(alphas, betas):
    """The extreme eigenvalues of the preconditioned matrix from a PCG's coefficients (one column)."""
    k = len(alphas)
    if k == 0:
        return None, None
    d = np.zeros(k)
    e = np.zeros(max(k - 1, 0))
    for i in range(k):
        d[i] = 1.0 / alphas[i] + (betas[i - 1] / alphas[i - 1] if i > 0 else 0.0)
        if i < k - 1:
            e[i] = np.sqrt(max(betas[i], 0.0)) / alphas[i]
    w = np.linalg.eigvalsh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1))
    return float(w[0]), float(w[-1])


def pcg(Aop, P, B, Xtrue, maxit, tol=1e-8, label="", every=25):
    """Conjugate gradients on the columns of ``B`` at once, each its own iteration; a column
    that has converged stays where it is (its coefficients end there)."""
    k = B.shape[1]
    X = np.zeros_like(B)
    Rr = B.copy()
    Z = P(Rr)
    Pd = Z.copy()
    rz = (Rr * Z).sum(axis=0)
    bn = np.linalg.norm(B, axis=0)
    al, be, hist = [[] for _ in range(k)], [[] for _ in range(k)], []
    its = np.full(k, maxit)
    live = np.ones(k, bool)
    t0 = time.time()
    for it in range(maxit):
        AP = Aop(Pd)
        den = (Pd * AP).sum(axis=0)
        if (den[live] <= 0).any():
            return dict(failed="p^T A p <= 0 at iteration %d" % it)
        alpha = np.where(live, rz / np.where(live, den, 1.0), 0.0)
        X += Pd * alpha
        Rr = Rr - AP * alpha
        res = np.linalg.norm(Rr, axis=0) / bn
        hist.append(res.tolist())
        for c in np.nonzero(live)[0]:
            al[c].append(alpha[c])
        done = live & (res < tol)
        its[done] = it + 1
        live &= ~done
        if not live.any():
            break
        Z = P(Rr)
        rzn = (Rr * Z).sum(axis=0)
        if (rzn[live] <= 0).any():
            return dict(failed="r^T M r <= 0 at iteration %d: the preconditioner is not positive" % it)
        beta = np.where(live, rzn / np.where(live, rz, 1.0), 0.0)
        for c in np.nonzero(live)[0]:
            be[c].append(beta[c])
        rz = np.where(live, rzn, rz)
        Pd = np.where(live, Z + Pd * beta, Pd)
        if every and (it + 1) % every == 0:
            say("pcg %s: %d iterations, residual %.2e (worst), %.1f s" % (label, it + 1, res.max(), time.time() - t0))
    ranges = [lanczos_range(al[c], be[c]) for c in range(k)]
    err = np.linalg.norm(X - Xtrue, axis=0) / np.linalg.norm(Xtrue, axis=0)
    return dict(iterations=[int(i) for i in its], iterations_mean=float(its.mean()), residual=hist[-1],
                error=err.tolist(), eig_min=float(min(r[0] for r in ranges)), eig_max=float(max(r[1] for r in ranges)),
                seconds=time.time() - t0, history=[float(max(h)) for h in hist])


def main():
    out, dest, lrdir = sys.argv[1], sys.argv[2], sys.argv[3]
    a = rn.parse(sys.argv[4:] + ["--out", out, "--stages", "map"])
    was = json.load(open(os.path.join(out, "args.json")))
    diff = ["%s %r, now %r" % (k, was[k], v) for k, v in sorted(vars(a).items())
            if k not in rn.RUN_ONLY and k in was and was[k] != v]
    if diff:
        raise SystemExit("compare: the options are not the run's: %s" % ", ".join(diff))
    os.makedirs(dest, exist_ok=True)
    rec = Record(dest)
    R = rn.Run(a)
    z = rn.stage_data(R)
    model, prior = rn.make_model(R, z)
    x, hist = rn.stage_map(R, model, prior, z)
    if x is None or not hist.get("done"):
        raise SystemExit("compare: the run has no MAP point")
    import hippymfem as hm
    from hippymfem.common.linalg import hypre_to_scipy
    from hippymfem.modeling.variables import PARAMETER

    model.setPointForHessianEvaluations(x, gauss_newton_approx=True)
    pb, g = R.pb, R.grid
    nprod = [0]

    def apply(M):
        nprod[0] += M.shape[1]
        return pb.misfit_hessian_block(model.misfit, np.ascontiguousarray(M, dtype=np.float64))

    step = g.h / a.friction_order
    xy = np.asarray(pb.Vm.coordinates())[:, :2]
    IJ = lh.lattice(xy, [g.xn[0], g.yn[0]], step)
    n = IJ.shape[0]
    if np.unique(IJ, axis=0).shape[0] != n:
        raise SystemExit("compare: two parameter nodes on one lattice point")
    floating = pb.floating_points(xy) if pb.shelf_rheology else np.zeros(n, bool)
    As = hypre_to_scipy(prior.A).tocsr()
    Ms = hypre_to_scipy(prior.M).tocsr()
    As.sort_indices()
    Ms.sort_indices()
    mass = np.asarray(Ms.sum(axis=1)).ravel()
    reach = float(os.environ.get("HC_REACH", "120"))
    s = lh.spacing(reach, step)
    color = np.ravel_multi_index(tuple((IJ % s).T), (s, s))
    ncomb = s * s
    rec.put("problem", dict(parameters=int(n), floating=int(floating.sum()), step_km=float(step), reach_km=reach,
                            spacing=int(s), combs=int(ncomb)))
    say("%d parameters (%d floating), lattice step %g km, combs %d nodes apart: %d" % (n, floating.sum(), step, s, ncomb))

    # 1. the combs' products, saved as they grow
    fc = os.path.join(dest, "combs_s%d.npy" % s)
    if os.path.exists(fc):
        HM = np.load(fc)
        say("read the products with the %d combs" % ncomb)
    else:
        part = os.path.join(dest, "combs_s%d.part.npy" % s)
        HM = np.load(part) if os.path.exists(part) else np.zeros((n, 0), dtype=np.float32)
        t0 = time.time()
        for c0 in range(HM.shape[1], ncomb, 256):
            blk, _, _ = lh.comb_products(apply, IJ, s, chunk=256, only=np.arange(c0, min(c0 + 256, ncomb)))
            HM = np.hstack([HM, blk])
            np.save(part + ".tmp.npy", HM)
            os.replace(part + ".tmp.npy", part)
            say("combs: %d of %d products, %.1f s" % (HM.shape[1], ncomb, time.time() - t0))
        np.save(fc, HM)
        os.remove(part)
        rec.put("combs_seconds", time.time() - t0)

    # 2. test vectors: white, prior samples; H 1
    ft = os.path.join(dest, "tests.npz")
    if os.path.exists(ft):
        t = np.load(ft)
        V, HV, H1 = t["V"], t["HV"], t["H1"]
    else:
        hm.parRandom.set_seed(53)
        V = np.random.default_rng(53).standard_normal((n, 8))
        v = pb.Vm.vector()
        for k in range(4, 8):
            prior.sample(prior.sample_noise(1.0), v, add_mean=False)
            V[:, k] = v.array
        HV = apply(V)
        H1 = apply(np.ones((n, 1)))[:, 0]
        np.savez(ft, V=V, HV=HV, H1=H1)
    sums = HM.astype(np.float64).sum(axis=1)
    rec.put("combs_sum_vs_H1", float(np.linalg.norm(sums - H1) / np.linalg.norm(H1)))
    # how much of a comb's response lies beyond the reach of every tooth (the part no local matrix holds)
    lo = IJ.min(axis=0)
    span = IJ.max(axis=0) - lo + 1
    from scipy.spatial import cKDTree
    near = np.zeros(3)
    for c in range(0, ncomb, max(1, ncomb // 64)):           # 64 of the combs
        teeth = np.nonzero(color == c)[0]
        if teeth.size == 0:
            continue
        d, _ = cKDTree(xy[teeth]).query(xy, k=1)
        r = HM[:, c].astype(np.float64)
        far = d >= reach
        near[0] += np.abs(r[far]).sum()
        near[1] += np.abs(r).sum()
        near[2] += np.abs(r[far & floating]).sum()
    rec.put("comb_response_beyond_reach", dict(all=float(near[0] / near[1]), on_floating=float(near[2] / near[1])))
    say("%.1f %% of the combs' response lies beyond %g km of every tooth (%.1f %% on floating nodes)"
        % (100 * near[0] / near[1], reach, 100 * near[2] / near[1]))

    prior_ops = PriorOps(As, Ms, R.comm)
    vv = pb.Vm.vector()
    ww = pb.Vm.vector()
    vv.array[:] = V[:, 4]
    prior.R.mult(vv, ww)
    rec.put("prior_R_check", float(np.linalg.norm(prior_ops.R(V[:, 4:5])[:, 0] - ww.array) / np.linalg.norm(ww.array)))
    RV = prior_ops.R(V)

    def errors(HaV):
        e = HaV - HV
        out = {}
        for name, cols in (("white", slice(0, 4)), ("prior", slice(4, 8))):
            rel = np.linalg.norm(e[:, cols], axis=0) / np.linalg.norm(HV[:, cols], axis=0)
            out[name] = float(rel.mean())
            for part, mask in (("grounded", ~floating), ("floating", floating)):
                if mask.any():
                    out[name + "_" + part] = float((np.linalg.norm(e[mask][:, cols], axis=0)
                                                    / np.maximum(np.linalg.norm(HV[mask][:, cols], axis=0), 1e-300)).mean())
        en = np.abs((V[:, 4:8] * e[:, 4:8]).sum(axis=0)) / (V[:, 4:8] * HV[:, 4:8]).sum(axis=0)
        out["energy_prior"] = float(en.mean())
        return out

    approx = rec.d.get("approx", {})

    def put(name, **kw):
        approx[name] = {**approx.get(name, {}), **kw}
        rec.put("approx", approx)

    # 3a. the low rank of the run's basis
    st = json.load(open(os.path.join(lrdir, "state.json")))
    cols = [h["columns"] for h in st["history"]]
    ranks = [r for r in env_list("HC_RANKS", "570,1070,2070,4070,8070") if r in cols]
    hyb_ranks = [r for r in env_list("HC_HYBRID", "570,1070") if r in cols]
    rmax = max(ranks + hyb_ranks) if ranks + hyb_ranks else 0
    lr = {}
    if rmax:
        nb = cols.index(rmax) + 1
        Q = np.vstack([np.load(os.path.join(lrdir, "Q_r000_b%03d.npy" % b)) for b in range(nb)])
        BQ = np.vstack([np.load(os.path.join(lrdir, "BQ_r000_b%03d.npy" % b)) for b in range(nb)])
        T = np.load(os.path.join(lrdir, "T.npy"))[:rmax, :rmax]
        say("the low rank's basis: %d columns" % rmax)
        for r in sorted(set(ranks + hyb_ranks)):
            lam, Vt = np.linalg.eigh(T[:r, :r])
            keep = lam > 1e-10 * lam.max()
            lr[r] = (lam[keep], Vt[:, keep])
            if r in ranks:
                HrV = BQ[:r].T @ (T[:r, :r] @ (BQ[:r] @ V))
                put("lowrank%d" % r, kind="lowrank", products=2 * r, errors=errors(HrV),
                    eig_max=float(lam.max()), eig_min_kept=float(lam[keep].min()), above_one=int((lam > 1).sum()))
                say("lowrank %d: %s" % (r, approx["lowrank%d" % r]["errors"]))

    # 3b. local and point spread functions
    sparse = {}
    t0 = time.time()
    Hloc = lh.sparse_from_combs(IJ, HM, color, s, step, reach)
    sparse["local"] = Hloc
    put("local", kind="local", products=int(ncomb), nnz=int(Hloc.nnz), entries_per_row=float(Hloc.nnz / n),
        seconds=time.time() - t0, errors=errors(Hloc @ V))
    say("local: %s" % approx["local"]["errors"])
    vol = H1 / mass
    for tstr in env_list("HC_STRIDES", "2,4,8"):
        for use_vol in (False, True):
            name = "psf%d%s" % (tstr, "v" if use_vol else "")
            t0 = time.time()
            Hp, info = lh.psf_from_combs(IJ, HM, color, s, step, reach, tstr, mass, volume=vol if use_vol else None,
                                         xy=xy, fill_edge=60.0)
            sparse[name] = Hp
            put(name, kind="psf", products=int(info["products"]) + (1 if use_vol else 0), nnz=int(Hp.nnz),
                seconds=time.time() - t0, info=info, errors=errors(Hp @ V))
            say("%s (%d products): %s" % (name, approx[name]["products"], approx[name]["errors"]))

    # 3b'. the same on the grounded nodes alone (their rows and columns; the shelves' are zero), at the reach and at 60 km:
    # a floating shelf is a membrane whose response no reach holds, and the low rank is to take it
    Dg = sp.diags((~floating).astype(np.float64))
    import re
    for name in env_list("HC_GROUNDED", "psf4g60,psf2g60,psf8g60,localg60,psf4g,localg", cast=str):
        # <local|psfT><g: grounded alone | f: the whole footprint><t: tapered>[reach km], e.g. localgt60, psf4ft120
        mt = re.match(r"^(local|psf\d+)([gf])(t?)(\d*)$", name)
        if mt is None:
            raise SystemExit("compare: no such approximation: %s" % name)
        base, where, tap, rr = mt.groups()
        rch = float(rr) if rr else reach
        t0 = time.time()
        if base == "local":
            Hb, info, prods = lh.sparse_from_combs(IJ, HM, color, s, step, rch, taper=bool(tap)), {}, int(ncomb)
        else:
            Hb, info = lh.psf_from_combs(IJ, HM, color, s, step, rch, int(base[3:]), mass, xy=xy, fill_edge=60.0,
                                         taper=bool(tap))
            prods = int(info["products"])
        Hg = Hb.tocsr() if where == "f" else (Dg @ Hb @ Dg).tocsr()
        Hg.eliminate_zeros()
        del Hb
        sparse[name] = Hg
        put(name, kind="grounded", reach_km=rch, products=prods, nnz=int(Hg.nnz), seconds=time.time() - t0, info=info,
            errors=errors(Hg @ V))
        say("%s (%d products, %.0f entries a row): %s" % (name, prods, Hg.nnz / n, approx[name]["errors"]))

    # 3c. low rank + local / PSF of what it leaves
    if hyb_ranks:
        import cupy as cp
        C = sp.csr_matrix((np.ones(n), (np.arange(n), color)), shape=(n, ncomb))
        for r in hyb_ranks:
            t0 = time.time()
            G = (C.T @ BQ[:r].T).T                                  # (r, combs): BQ_r times the combs
            Bg = cp.asarray(BQ[:r])
            HrC = cp.asnumpy(Bg.T @ (cp.asarray(T[:r, :r]) @ cp.asarray(G)))
            del Bg
            cp.get_default_memory_pool().free_all_blocks()
            HMr = (HM.astype(np.float64) - HrC).astype(np.float32)
            del HrC
            HrV = BQ[:r].T @ (T[:r, :r] @ (BQ[:r] @ V))
            res_frac = None
            for tap in ((False, True) if os.environ.get("HC_HYBRID_TAPER") == "1" else (False,)):
                Hres = lh.sparse_from_combs(IJ, HMr, color, s, step, reach, taper=tap)
                name = "lowrank%d+local%s" % (r, "t" if tap else "")
                sparse[name] = Hres
                put(name, kind="hybrid", products=2 * r + int(ncomb), nnz=int(Hres.nnz), seconds=time.time() - t0,
                    errors=errors(HrV + Hres @ V), rank=r)
                say("%s: %s" % (name, approx[name]["errors"]))
            for tstr in env_list("HC_STRIDES", "2,4,8")[:2]:
                Hp, info = lh.psf_from_combs(IJ, HMr, color, s, step, reach, tstr, mass, xy=xy, fill_edge=60.0)
                name = "lowrank%d+psf%d" % (r, tstr)
                sparse[name] = Hp
                put(name, kind="hybrid", products=2 * r + int(info["products"]), nnz=int(Hp.nnz), info=info,
                    errors=errors(HrV + Hp @ V), rank=r)
                say("%s: %s" % (name, approx[name]["errors"]))
            del HMr

    # 4. preconditioned conjugate gradients on (H + R) w = b with the true H
    W0 = V[:, 4:8]
    B = HV[:, 4:8] + RV[:, 4:8]
    Aop = lambda X: apply(X) + prior_ops.R(X)
    maxit = int(os.environ.get("HC_PCG_MAXIT", "600"))
    which = os.environ.get("HC_PCG")
    which = which.split(",") if which else None

    def want(name):
        return which is None or name in which

    pcgs = rec.d.get("pcg", {})

    def run_pcg(name, P, mi=maxit):
        if name in pcgs and "failed" not in pcgs[name]:
            say("pcg %s: done before" % name)
            return
        p0 = nprod[0]
        res = pcg(Aop, P, B, W0, mi, label=name)
        res["products"] = nprod[0] - p0
        pcgs[name] = res
        rec.put("pcg", pcgs)
        say("pcg %s: %s" % (name, {k: res[k] for k in ("iterations_mean", "eig_min", "eig_max", "failed") if k in res}))

    if want("prior"):
        run_pcg("prior", prior_ops.Rinv)
    for r in ranks:
        name = "lowrank%d" % r
        if not want(name):
            continue
        lam, Vt = lr[r]
        U = Q[:r].T @ Vt                                            # R-orthonormal eigenvectors
        dd = lam / (1.0 + lam)
        run_pcg(name, lambda X, U=U, dd=dd: prior_ops.Rinv(X) - U @ (dd[:, None] * (U.T @ X)))
        del U
    mean = x[PARAMETER]
    retry = os.environ.get("HC_RETRY") == "1"

    def gen_eig_range(Hs, k=80, seed=11):
        """The extreme eigenvalues of Hs v = mu R v by k Lanczos steps in the R inner product (no PDE solves)."""
        rng = np.random.default_rng(seed)
        v = rng.standard_normal((n, 1))
        Rv = prior_ops.R(v)
        nv = np.sqrt(float(v[:, 0] @ Rv[:, 0]))
        Vs, RVs = [v / nv], [Rv / nv]
        al, be = [], []
        w = prior_ops.Rinv(Hs @ Vs[0])
        for j in range(k):
            a = float(w[:, 0] @ RVs[j][:, 0])
            al.append(a)
            for q, rq in zip(Vs, RVs):                    # full reorthogonalization in the R inner product
                w = w - q * float(w[:, 0] @ rq[:, 0])
            Rw = prior_ops.R(w)
            b = np.sqrt(max(float(w[:, 0] @ Rw[:, 0]), 0.0))
            if b < 1e-12 or j == k - 1:
                break
            be.append(b)
            Vs.append(w / b)
            RVs.append(Rw / b)
            w = prior_ops.Rinv(Hs @ Vs[-1])
        m = len(al)
        Tm = np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1)
        ev = np.linalg.eigvalsh(Tm)
        return float(ev[0]), float(ev[-1])

    def residual_lowrank(Hs, r, seed=7):
        """The low rank of E = H - Hs by the double pass (2 r products of H): E ~ W diag(lam) W^T."""
        rng = np.random.default_rng(seed)
        Om = rng.standard_normal((n, r))
        Qm = prior_ops.Rinv(apply(Om) - Hs @ Om)
        for _ in range(2):                                  # R-orthonormal, twice
            RQ = prior_ops.R(Qm)
            G = Qm.T @ RQ
            w, Pm = np.linalg.eigh(0.5 * (G + G.T))
            keep = w > 1e-12 * w.max()
            Qm = Qm @ (Pm[:, keep] / np.sqrt(w[keep]))
        RQ = prior_ops.R(Qm)
        Tm = Qm.T @ (apply(Qm) - Hs @ Qm)
        lam, Vt = np.linalg.eigh(0.5 * (Tm + Tm.T))
        return lam, RQ @ Vt

    specs = [(name, name, ("chain", int(name[len("lowrank"):].split("+")[0])) if name.startswith("lowrank") else None)
             for name in sparse]
    for spec in env_list("HC_COMBOS", "psf4g60+lowrank570,psf4g60+lrE570,psf4g60+lowrank2070,psf2g60+lrE570,"
                         "localg60+lowrank570,psf8g60+lrE570", cast=str):
        if spec.endswith("@shift"):                                  # X@shift: (X + c R)^-1
            if spec[:-6] in sparse:
                specs.append((spec, spec[:-6], ("shift", None)))
            continue
        if "@shift+lrE" in spec:                                     # X@shift+lrE<r>: (X + c R + E_r)^-1
            b, r_ = spec.split("@shift+lrE")
            if b in sparse:
                specs.append((spec, b, ("shiftres", int(r_))))
            continue
        b, c = spec.split("+")
        if b in sparse:
            specs.append((spec, b, ("chain", int(c[7:])) if c.startswith("lowrank") else ("residual", int(c[3:]))))
    # the grounded ones and their combinations first: the others were not positive in the first run
    specs.sort(key=lambda t: (0 if ("g60" in t[0] or t[0].endswith("g") or "g+" in t[0]) else 1))
    for name, base, corr in specs:
        if not want(name):
            continue
        if name in pcgs and ("failed" not in pcgs[name] or not retry):
            say("pcg %s: %s before" % (name, "failed" if "failed" in pcgs[name] else "done"))
            continue
        Hs = sparse[base]
        post = None
        try:
            if "gen_eig_min" not in approx.get(base, {}):
                lo_, hi_ = gen_eig_range(Hs)
                put(base, gen_eig_min=lo_, gen_eig_max=hi_)
                say("%s: eigenvalues against the prior %.4g .. %.4g (H + R needs them above -1)" % (base, lo_, hi_))
            t0 = time.time()
            cshift = 1.0
            if corr is not None and corr[0] in ("shift", "shiftres"):
                mu0 = approx[base]["gen_eig_min"]
                cshift = 1.0 + 1.5 * max(-mu0, 0.0)
                if corr[0] == "shift":
                    corr = ("shift", cshift)
                put(name, kind="shifted", products=int(approx.get(base, {}).get("products", 0)), shift=cshift)
                say("%s: shift c = %.3g (the least eigenvalue against the prior %.4g)" % (name, cshift, mu0))
                Hs = Hs / cshift
            post = lh.LocalPosterior(Hs, As, Ms, pb, model.misfit, prior, mean, R.comm, method="auto", rtol=1e-9,
                                     maxit=1000)
            if corr is None:
                P = post.solve
            elif corr[0] == "shift":
                # (H~ + c R)^-1 = (H~/c + R)^-1 / c, with c past the most negative eigenvalue of H~ against R
                P = (lambda X, post=post, c=corr[1]: post.solve(X) / c)
            elif corr[0] == "shiftres":
                # K = H~ + c R, then the low rank of E = H - H~ (2 r products) by a Woodbury update of K^-1
                r = corr[1]
                p0 = nprod[0]
                lam, Wr = residual_lowrank(sparse[base], r)
                keep = np.abs(lam) > 1e-8 * np.abs(lam).max()
                lam, Wr = lam[keep], Wr[:, keep]
                put(name, products=int(approx.get(base, {}).get("products", 0)) + 2 * r, residual_products=nprod[0] - p0,
                    residual_eig_max=float(lam.max()), residual_eig_min=float(lam.min()),
                    errors=errors(sparse[base] @ V + Wr @ (lam[:, None] * (Wr.T @ V))))
                Y = np.zeros_like(Wr)
                for c0 in range(0, Wr.shape[1], 64):
                    Y[:, c0:c0 + 64] = post.solve(Wr[:, c0:c0 + 64]) / cshift
                import scipy.linalg as sla
                Sf = sla.lu_factor(np.diag(1.0 / lam) + Wr.T @ Y)

                def P(X, post=post, Y=Y, Sf=Sf, c=cshift):
                    return post.solve(X) / c - Y @ sla.lu_solve(Sf, Y.T @ X)
            else:
                r = corr[1]
                if corr[0] == "chain":
                    lam, Vt = lr[r]
                    Wr = BQ[:r].T @ Vt                              # H_r = Wr diag(lam) Wr^T
                else:
                    p0 = nprod[0]
                    lam, Wr = residual_lowrank(Hs, r)
                    put(name, kind="hybrid", products=int(approx.get(base, {}).get("products", 0)) + 2 * r,
                        residual_products=nprod[0] - p0, residual_eig_max=float(lam.max()), residual_eig_min=float(lam.min()),
                        residual_above_one=int((np.abs(lam) > 1).sum()),
                        errors=errors(Hs @ V + Wr @ (lam[:, None] * (Wr.T @ V))))
                    say("%s: residual eigenvalues %.4g .. %.4g, %d of |lam| > 1; %s" % (name, lam.min(), lam.max(),
                        int((np.abs(lam) > 1).sum()), approx[name]["errors"]))
                keep = np.abs(lam) > 1e-8 * np.abs(lam).max()
                lam, Wr = lam[keep], Wr[:, keep]
                if corr[0] == "chain" and name != base:      # a lowrank<r>+... of section 3c has its products already
                    put(name, kind="hybrid", products=int(approx.get(base, {}).get("products", 0)) + 2 * r,
                        errors=errors(Hs @ V + Wr @ (lam[:, None] * (Wr.T @ V))))
                Y = np.zeros_like(Wr)
                for c0 in range(0, Wr.shape[1], 64):
                    Y[:, c0:c0 + 64] = post.solve(Wr[:, c0:c0 + 64])
                import scipy.linalg as sla
                Sf = sla.lu_factor(np.diag(1.0 / lam) + Wr.T @ Y)

                def P(X, post=post, Y=Y, Sf=Sf):
                    return post.solve(X) - Y @ sla.lu_solve(Sf, Y.T @ X)
            put(name, solver=post.method, solver_seconds=time.time() - t0)
            run_pcg(name, P, min(maxit, 300))
            put(name, inner=post.describe())
        except Exception as e:                                       # noqa: BLE001
            pcgs[name] = dict(failed=str(e))
            rec.put("pcg", pcgs)
            say("pcg %s: %s" % (name, e))
        del post
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    # 5. the sparse matrices made positive: their eigenpairs below -tau against the prior (Lanczos in the R inner
    # product on the card: sparse products and prior solves, no PDE) taken out, H~+ = H~ - W diag(mu) W^T with W = R V;
    # then optionally the low rank of what is left, E = H - H~+ (2 r products); solves with H~+ (+ E_r) + R by one
    # factorization of the sparse system [H~ A; A -M] (indefinite) and a Woodbury update of the clipped and low rank parts
    import cupy as cp
    import cupyx.scipy.sparse as csp
    import scipy.linalg as sla
    import gpu_direct

    def lanczos_negative(Hs, tau, m):
        Hd = csp.csr_matrix(Hs)
        rng = np.random.default_rng(5)
        q = cp.asarray(rng.standard_normal((n, 1)))
        Rq = prior_ops.R_dev(q)
        nq = cp.sqrt((q * Rq).sum())
        Q = cp.zeros((m + 1, n))
        RQ = cp.zeros((m + 1, n))
        Q[0], RQ[0] = (q / nq)[:, 0], (Rq / nq)[:, 0]
        al, be = [], []
        k = m
        for j in range(m):
            w = prior_ops.Rinv_dev((Hd @ Q[j])[:, None])[:, 0]
            al.append(float(w @ RQ[j]))
            for _ in range(2):
                w -= Q[:j + 1].T @ (RQ[:j + 1] @ w)
            Rw = prior_ops.R_dev(w[:, None])[:, 0]
            b = float(cp.sqrt(cp.maximum(w @ Rw, 0.0)))
            if b < 1e-10:
                k = j + 1
                break
            be.append(b)
            Q[j + 1], RQ[j + 1] = w / b, Rw / b
        else:
            k = m
        Tm = np.diag(al[:k]) + np.diag(be[:k - 1], 1) + np.diag(be[:k - 1], -1)
        th, Y = np.linalg.eigh(Tm)
        resid = np.abs(be[k - 1] * Y[-1]) if len(be) >= k else np.zeros(k)
        sel = th < -tau
        conv = sel & (resid < 1e-3 * np.maximum(1.0, np.abs(th)))
        Vc = cp.asnumpy(Q[:k].T @ cp.asarray(Y[:, sel]))           # R-orthonormal Ritz vectors
        RVc = cp.asnumpy(RQ[:k].T @ cp.asarray(Y[:, sel]))
        del Q, RQ, Hd
        cp.get_default_memory_pool().free_all_blocks()
        return th[sel], Vc, RVc, dict(steps=int(k), below=int(sel.sum()), converged=int(conv.sum()), theta_min=float(th[0]),
                                      theta_max=float(th[-1]), residual_max=float(resid[sel].max()) if sel.any() else 0.0)

    class SparseSystem:
        """(H~ + R)^-1 by one factorization of [H~ A; A -M] (indefinite where H~ + R is)."""
        def __init__(self, Hs):
            K = sp.bmat([[Hs, As], [As, -Ms]], format="csr")
            K.sort_indices()
            self.solver = gpu_direct.CuDSSDirect(R.comm, precision="double")
            self.solver.factorize_csr(2 * n, K.indptr, K.indices, K.data)
            self.negative = self.solver.inertia()[1] - n
            del K

        def solve(self, B):
            rhs = cp.zeros((2 * n, B.shape[1]), order="F")
            rhs[:n] = cp.asarray(B)
            Y = cp.asnumpy(self.solver.solve_many(rhs, refine=1)[:n])
            return Y

    tau = float(os.environ.get("HC_TAU", "0.5"))
    for spec in env_list("HC_CLIP", "psf4g60c,psf4g60c+lrE500,localg60c,localg60c+lrE500,psf4f60c,psf4f60c+lrE500,"
                         "psf4f60c+lrE1000", cast=str):
        if not want(spec):
            continue
        if spec in pcgs and ("failed" not in pcgs[spec] or not retry):
            say("pcg %s: %s before" % (spec, "failed" if "failed" in pcgs[spec] else "done"))
            continue
        base = spec.split("+")[0][:-1]
        if base not in sparse:
            continue
        Hs = sparse[base]
        try:
            t0 = time.time()
            key = "clip_" + base
            if key not in rec.d.get("clips_cache", {}):
                mu, Vc, RVc, info = lanczos_negative(Hs, tau, int(os.environ.get("HC_LANCZOS", "3000")))
                np.savez(os.path.join(dest, key + ".npz"), mu=mu, Vc=Vc, RVc=RVc)
                cc = rec.d.get("clips_cache", {})
                cc[key] = info
                rec.put("clips_cache", cc)
                say("%s: Lanczos %s, %.1f s" % (base, info, time.time() - t0))
            else:
                z_ = np.load(os.path.join(dest, key + ".npz"))
                mu, Vc, RVc = z_["mu"], z_["Vc"], z_["RVc"]
            Hplus = lambda X, Hs=Hs, mu=mu, RVc=RVc: Hs @ X - RVc @ (mu[:, None] * (RVc.T @ X))
            Wl, dl = [RVc], [-mu]                                   # K + W diag(d) W^T, K = H~ + R
            name_err = errors(Hplus(V))
            if "+lrE" in spec:
                r = int(spec.split("+lrE")[1])
                rng = np.random.default_rng(7)
                Om = rng.standard_normal((n, r))
                Qm = prior_ops.Rinv(apply(Om) - Hplus(Om))
                for _ in range(2):
                    RQm = prior_ops.R(Qm)
                    G = Qm.T @ RQm
                    w_, Pm = np.linalg.eigh(0.5 * (G + G.T))
                    keep = w_ > 1e-12 * w_.max()
                    Qm = Qm @ (Pm[:, keep] / np.sqrt(w_[keep]))
                RQm = prior_ops.R(Qm)
                Tm = Qm.T @ (apply(Qm) - Hplus(Qm))
                lam, Vt = np.linalg.eigh(0.5 * (Tm + Tm.T))
                WE = RQm @ Vt
                keep = np.abs(lam) > 1e-8 * np.abs(lam).max()
                Wl.append(WE[:, keep])
                dl.append(lam[keep])
                name_err = errors(Hplus(V) + WE @ (lam[:, None] * (WE.T @ V)))
                put(spec, residual_eig_max=float(lam.max()), residual_eig_min=float(lam.min()),
                    residual_above_one=int((np.abs(lam) > 1).sum()))
            W_ = np.hstack(Wl)
            d_ = np.concatenate(dl)
            ss = SparseSystem(Hs)
            Y = np.zeros_like(W_)
            for c0 in range(0, W_.shape[1], 256):
                Y[:, c0:c0 + 256] = ss.solve(W_[:, c0:c0 + 256])
            Sf = sla.lu_factor(np.diag(1.0 / d_) + W_.T @ Y)

            def P(X, ss=ss, Y=Y, Sf=Sf):
                return ss.solve(X) - Y @ sla.lu_solve(Sf, Y.T @ X)
            base_products = int(approx.get(base, {}).get("products", 0))
            put(spec, kind="clipped", products=base_products + (2 * int(spec.split("+lrE")[1]) if "+lrE" in spec else 0),
                clipped=int(mu.size), negative_before=int(ss.negative), errors=name_err, setup_seconds=time.time() - t0)
            say("%s: %d eigenpairs below -%g clipped (H~ + R had %d below -1); %s" % (spec, mu.size, tau, ss.negative,
                                                                                    approx[spec]["errors"]))
            run_pcg(spec, P, min(maxit, 300))
            del ss
        except Exception as e:                                       # noqa: BLE001
            pcgs[spec] = dict(failed=str(e))
            rec.put("pcg", pcgs)
            say("pcg %s: %s" % (spec, e))
        cp.get_default_memory_pool().free_all_blocks()
    rec.put("seconds", time.time() - T0)
    rec.put("products", nprod[0])
    say("done: %d products of the Hessian in all" % nprod[0])


if __name__ == "__main__":
    main()
