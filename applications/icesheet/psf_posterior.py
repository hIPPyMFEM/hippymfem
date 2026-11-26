# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""Positive point spread functions against the low rank for the misfit Hessian of the 5 km inversion: as Hessians,
as posteriors and as preconditioners.

``hessian_compare.py`` found (2026-11-23) that the point spread functions of ``localhessian.psf_from_combs`` hold the
Hessian better per product than the low rank, but are not positive: ``H~ + R`` had eigenvalues far below zero, so
no posterior.  Here the operator is the Marmousi application's (``applications/marmousi/psf.py``), positive by
construction: the impulse responses' symbols, their real positive part, its square root, ``H~ = W a S S^T a W``
with ``W`` the indicator of the parameter's nodes on its lattice and ``a`` the square root of the Hessian's diagonal
estimated from products with two white vectors.  It is built from the combs that ``hessian_compare.py`` saved
(teeth 48 nodes apart: every coarser comb of a sample lattice is one of them), so it costs no product here.

Approximations (each with the products it would cost alone):

* ``psf<t>``: the sample points every ``t``-th node, ``(48 / t)^2`` combs and 2 white vectors.
* ``lowrank<r>``: the Rayleigh-Ritz low rank on the inversion's first ``r`` columns (``2 r``).
* ``lowrank<r>+psf<t>``: the low rank, and the positive point spread functions of what it leaves, ``H - H_r``,
  whose combs are those of ``H`` less ``H_r`` times the combs (no products more).  Both parts positive.

What is measured:

1. (``--offline``, no PDE) errors of the products on the saved test vectors: the energy error on prior samples
   ``|v^T (H~ - H) v| / v^T H v`` and the relative error of ``H~ v``.
2. (the full run, one GPU) the posteriors: the linearized prediction variances ``g^T (H~ + R)^-1 g`` of the
   inversion's predictions against those of the TRUE Hessian (conjugate gradients with the true ``H``), and the
   approximations as preconditioners of ``(H + R) w = b`` with the true ``H``: iterations to 1e-8 and the range of
   the preconditioned spectrum, which is how far the approximate posterior precision is from the true one.

    python psf_posterior.py --offline <record folder> <combs folder> <qoi folder> [<low rank folder>]
    python psf_posterior.py <run folder> <record folder> <combs folder> <low rank folder> <qoi folder> [run options]

Settings by environment: ``PP_STRIDES`` (``8,4,2``), ``PP_RHO`` (the mask's radius, nodes, 24), ``PP_RHO_G`` (the
kernels' radius, 16), ``PP_RANKS`` (``570,1070,2070,4070,8070``), ``PP_HYBRID`` (``570,2070``), ``PP_HYBRID_T`` (4),
``PP_ORIGIN`` (the lattice origin in km, -3333.5, offline only), ``PP_PCG`` (which preconditioners, default the best
point spread function and hybrid), ``PP_PCG_MAXIT`` (300), ``PP_INNER_RTOL`` (1e-6).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T0 = time.time()


def say(msg):
    print("[%8.1f s] psf-post: %s" % (time.time() - T0, msg), flush=True)


def env_list(name, default, cast=int):
    v = os.environ.get(name, default)
    return [cast(x) for x in v.split(",") if x.strip()] if v else []


class Record:
    def __init__(self, folder):
        os.makedirs(folder, exist_ok=True)
        self.f = os.path.join(folder, "psf_posterior.json")
        self.d = json.load(open(self.f)) if os.path.exists(self.f) else {}

    def put(self, key, value):
        self.d[key] = value
        json.dump(self.d, open(self.f + ".tmp", "w"), indent=1, default=float)
        os.replace(self.f + ".tmp", self.f)


class Lattice:
    """The parameter's nodes on their lattice: arrays ``[j, i]`` (y, x) over the nodes' bounding box."""

    def __init__(self, IJ):
        self.IJ = IJ
        self.I0, self.J0 = int(IJ[:, 0].min()), int(IJ[:, 1].min())
        self.shape = (int(IJ[:, 1].max()) - self.J0 + 1, int(IJ[:, 0].max()) - self.I0 + 1)
        self.jj, self.ii = IJ[:, 1] - self.J0, IJ[:, 0] - self.I0

    def to(self, v, dtype=np.float64):
        a = np.zeros(self.shape, dtype=dtype)
        a[self.jj, self.ii] = v
        return a

    def back(self, a):
        return np.asarray(a)[self.jj, self.ii]


def node_mass_and_fill(lat, xy, mass=None):
    """The nodes' masses (``mass``, or a third of the areas of the Delaunay triangles at a node) and the linear
    interpolation from the nodes to every lattice point within their hull, as a sparse matrix ``(lattice, n)``.
    The parameter's mesh is adapted (5 to 40 km cells), so its nodes are every 1st to 8th lattice point: an impulse
    response read on the nodes alone is a sparse pattern whose Fourier symbol means nothing.  Divided by the masses at
    both ends it is the Hessian's kernel density, which is filled in between."""
    import scipy.sparse as sp
    from scipy.spatial import Delaunay
    from scipy.spatial import cKDTree
    tri = Delaunay(xy)
    n = xy.shape[0]
    # the triangles of the mesh's own cells: a triangle that bridges a bay or a gap between two pieces of ice (an
    # edge longer than a cell's diagonal at its corners) is left out, of the masses and of the filling alike
    spacing = cKDTree(xy).query(xy, k=2)[0][:, 1]
    P = xy[tri.simplices]
    edge = np.stack([np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], axis=1)
    ok = edge.max(axis=1) <= 1.5 * np.sqrt(2.0) * spacing[tri.simplices].max(axis=1)
    if mass is None:
        area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                            - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        mass = np.bincount(tri.simplices[ok].ravel(), weights=np.repeat(area[ok] / 3.0, 3), minlength=n)
        mass = np.where(mass > 0, mass, spacing ** 2)
    ny, nx = lat.shape
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    step = float(np.median(np.diff(np.unique(xy[:, 0]))))
    x0 = xy[:, 0].min() - lat.ii.min() * step
    y0 = xy[:, 1].min() - lat.jj.min() * step
    pts = np.stack([x0 + ii.ravel() * step, y0 + jj.ravel() * step], axis=1)
    simp = tri.find_simplex(pts)
    inside = np.nonzero((simp >= 0) & ok[np.maximum(simp, 0)])[0]
    T = tri.transform[simp[inside]]
    b = np.einsum("nij,nj->ni", T[:, :2], pts[inside] - T[:, 2])
    bary = np.concatenate([b, 1.0 - b.sum(axis=1, keepdims=True)], axis=1)
    rows = np.repeat(inside, 3)
    F = sp.csr_matrix((bary.ravel(), (rows, tri.simplices[simp[inside]].ravel())), shape=(ny * nx, n))
    return np.asarray(mass, dtype=np.float64), F


def positive_psf(lat, combs_of, s, t, rho, rho_g, white, white_products, label="", amp="white", diag=None,
                 mass=None, fill=None):
    """``H~ = W a S S^T a W`` from the products with the combs whose teeth are ``s`` nodes apart (``combs_of(c)``:
    the response to our comb ``c`` on the nodes), on the sample points every ``t``-th node.  ``white`` and
    ``white_products``: ``(n, k)`` white vectors and their products, for the amplitude ``a``.  Returns a function
    ``(n, k) -> (n, k)`` and what the construction says."""
    import psf
    if s % t:
        raise ValueError("the sample step %d does not divide the combs' %d" % (t, s))
    teeth = s // t
    shape = lat.shape
    # sample points at lattice nodes whose global indices are multiples of t: the coarse cells' nodes
    sample = psf.combs(shape, t, ((-lat.J0) % t, (-lat.I0) % t), teeth)
    t0 = time.time()
    if amp == "mass":
        a_lat = (fill @ mass).reshape(shape)                       # the masses on the lattice, filled in between
        a_lat[lat.jj, lat.ii] = mass
        from scipy import ndimage as ndi
        _, (nj, ni) = ndi.distance_transform_edt(a_lat <= 0, return_indices=True)
        a_lat = a_lat[nj, ni]
    responses = np.zeros((teeth * teeth,) + shape, dtype=np.float32)
    for c in range(teeth * teeth):
        cj, ci = np.unravel_index(c, (teeth, teeth))
        J = sample.first[0] + t * cj + lat.J0
        I = sample.first[1] + t * ci + lat.I0
        ours = int(np.ravel_multi_index((I % s, J % s), (s, s)))
        if amp == "mass":
            # the kernel density (over the mass where it is read), filled in between, times the lattice's mass: build()
            # divides by the amplitude there and at the sample point
            dens = (fill @ (combs_of(ours) / mass)).reshape(shape)
            dens[lat.jj, lat.ii] = combs_of(ours) / mass
            responses[c] = (dens * a_lat).astype(np.float32)
        else:
            responses[c] = lat.to(combs_of(ours), np.float32)
    own = [(0, shape[0]), (0, shape[1])]
    width = np.maximum(np.asarray(psf.build_width(sample, [own], rho)), max(rho, rho_g) + t)
    halo = psf.OneRankHalo(shape, tuple(int(w) for w in width))
    W = lat.to(np.ones(lat.IJ.shape[0]))
    vecs = [psf._put(lat.to(white[:, k])) for k in range(white.shape[1])]
    prods = [psf._put(lat.to(white_products[:, k])) for k in range(white.shape[1])]
    if amp == "white":
        a = psf.amplitude(halo, vecs, prods, window=W, sigma=2.0, depth=2.0)
    elif amp == "diag":
        # the exact diagonal (from every node's comb: an oracle, 2304 products), floored, the nearest node's off the ice
        from scipy import ndimage as ndi
        d = np.maximum(diag, 1e-6 * diag.max())
        A = lat.to(np.sqrt(d))
        _, (nj, ni) = ndi.distance_transform_edt(W == 0, return_indices=True)
        a = A[nj, ni]
    elif amp == "none":
        a = np.ones(shape)
    elif amp == "mass":
        a = a_lat
    else:
        raise ValueError("no amplitude %r" % (amp,))
    kern = psf.build(responses, sample, halo, rho, rho_g=rho_g, window=W, amplitude=a, dtype=np.float64)
    del responses
    # a sample point off the ice has no response: the kernel of the nearest one on it
    from scipy import ndimage
    g = kern.g
    cnt = g.shape[:2]
    sj = sample.first[0] + t * (kern.first[0] + np.arange(cnt[0]))
    si = sample.first[1] + t * (kern.first[1] + np.arange(cnt[1]))
    inside = (sj[:, None] < shape[0]) & (si[None, :] < shape[1])
    on = np.zeros(cnt, bool)
    on[inside] = W[np.minimum(sj, shape[0] - 1)[:, None], np.minimum(si, shape[1] - 1)[None, :]][inside] > 0
    flat = g.reshape(cnt[0], cnt[1], -1)
    on &= np.abs(flat).max(axis=2) > 0
    if not on.any():
        raise ValueError("no sample point on the ice")
    _, (nj, ni) = ndimage.distance_transform_edt(~on, return_indices=True)
    kern.g = flat[nj, ni].reshape(g.shape)
    op = psf.PSFOperator(halo, kern, window=W * np.asarray(a), eta=0.0, dtype=np.float64)
    info = dict(stride=t, teeth=teeth, combs=teeth * teeth, rho=rho, rho_g=rho_g, sample_points=int(np.prod(cnt)),
                on_ice=int(on.sum()), seconds=time.time() - t0, memory=op.memory())
    say("%s: %d sample points (%d on the ice), %d combs, %.1f s" % (label, info["sample_points"], info["on_ice"],
                                                                    info["combs"], info["seconds"]))

    def apply(X):
        X = np.asarray(X)
        one = X.ndim == 1
        X2 = X[:, None] if one else X
        out = np.empty_like(X2, dtype=np.float64)
        for k in range(X2.shape[1]):
            out[:, k] = lat.back(op.H(psf._put(lat.to(X2[:, k]))))
        return out[:, 0] if one else out

    return apply, info


def errors(HaV, V, HV, floating=None):
    """Relative errors of the products on the test vectors (0-3 white, 4-7 prior samples) and the energy error on
    the prior samples."""
    e = HaV - HV
    out = {}
    for name, cols in (("white", slice(0, 4)), ("prior", slice(4, 8))):
        out[name] = float((np.linalg.norm(e[:, cols], axis=0) / np.linalg.norm(HV[:, cols], axis=0)).mean())
        if floating is not None:
            for part, mask in (("grounded", ~floating), ("floating", floating)):
                out[name + "_" + part] = float((np.linalg.norm(e[mask][:, cols], axis=0)
                                                / np.maximum(np.linalg.norm(HV[mask][:, cols], axis=0), 1e-300)).mean())
    en = np.abs((V[:, 4:8] * e[:, 4:8]).sum(axis=0)) / (V[:, 4:8] * HV[:, 4:8]).sum(axis=0)
    out["energy_prior"] = float(en.mean())
    out["energy_prior_signed"] = [float(x) for x in ((V[:, 4:8] * e[:, 4:8]).sum(axis=0) / (V[:, 4:8] * HV[:, 4:8]).sum(axis=0))]
    return out


def load_lowrank(lrdir, rmax):
    st = json.load(open(os.path.join(lrdir, "state.json")))
    cols = [h["columns"] for h in st["history"]]
    Q, BQ, got = [], [], 0
    b = 0
    while got < rmax and os.path.exists(os.path.join(lrdir, "Q_r000_b%03d.npy" % b)):
        Q.append(np.load(os.path.join(lrdir, "Q_r000_b%03d.npy" % b)))
        BQ.append(np.load(os.path.join(lrdir, "BQ_r000_b%03d.npy" % b)))
        got += Q[-1].shape[0]
        b += 1
    Q, BQ = np.vstack(Q)[:rmax], np.vstack(BQ)[:rmax]
    T = np.load(os.path.join(lrdir, "T.npy"))[:rmax, :rmax]
    return Q, BQ, 0.5 * (T + T.T), cols


def lowrank_parts(Q, BQ, T, r):
    """``H_r = Wr diag(lam) Wr^T`` and the R-orthonormal eigenvectors ``U`` of the posterior's update."""
    lam, Vt = np.linalg.eigh(T[:r, :r])
    keep = lam > 1e-10 * lam.max()
    lam, Vt = lam[keep], Vt[:, keep]
    return lam, BQ[:r].T @ Vt, Q[:r].T @ Vt


def main():
    offline = sys.argv[1] == "--offline"
    if offline:
        dest, cdir, qdir = sys.argv[2], sys.argv[3], sys.argv[4]
        lrdir = sys.argv[5] if len(sys.argv) > 5 else None
    else:
        out, dest, cdir, lrdir, qdir = sys.argv[1:6]
    sys.path.append(os.path.join(os.path.dirname(HERE), "marmousi"))       # psf.py, after this folder's run.py
    rec = Record(dest)
    s = 48
    rho, rho_g = int(os.environ.get("PP_RHO", "24")), int(os.environ.get("PP_RHO_G", "16"))
    HM = np.load(os.path.join(cdir, "combs_s%d.npy" % s), mmap_mode="r")
    tv = np.load(os.path.join(cdir, "tests.npz"))
    V, HV = tv["V"], tv["HV"]
    qnames = sorted(f[len("qoi_gradient_"):-4] for f in os.listdir(qdir) if f.startswith("qoi_gradient_"))
    xyq = np.load(os.path.join(qdir, "qoi_gradient_%s.npy" % qnames[0]))[:, :2]
    floating = None
    if offline:
        xy = xyq
        X0 = float(os.environ.get("PP_ORIGIN", "-3333.5"))
        IJ = np.rint((xy - X0) / 5.0).astype(np.int64)
    else:
        import run as rn
        import localhessian as lh
        import hessian_compare as hc
        a = rn.parse(sys.argv[6:] + ["--out", out, "--stages", "map"])
        R = rn.Run(a)
        z = rn.stage_data(R)
        model, prior = rn.make_model(R, z)
        x, hist = rn.stage_map(R, model, prior, z)
        if x is None or not hist.get("done"):
            raise SystemExit("psf-post: the run has no MAP point")
        from hippymfem.common.linalg import hypre_to_scipy
        model.setPointForHessianEvaluations(x, gauss_newton_approx=True)
        pb, g = R.pb, R.grid
        xy = np.asarray(pb.Vm.coordinates())[:, :2]
        if xy.shape != xyq.shape or np.abs(xy - xyq).max() > 1e-6:
            raise SystemExit("psf-post: the predictions' gradients are not on this run's nodes")
        IJ = lh.lattice(xy, [g.xn[0], g.yn[0]], g.h / a.friction_order)
        floating = pb.floating_points(xy) if pb.shelf_rheology else np.zeros(xy.shape[0], bool)
        As = hypre_to_scipy(prior.A).tocsr()
        Ms = hypre_to_scipy(prior.M).tocsr()
        As.sort_indices()
        Ms.sort_indices()
        prior_ops = hc.PriorOps(As, Ms, R.comm)
        nprod = [0]

        def Htrue(M):
            nprod[0] += M.shape[1]
            return pb.misfit_hessian_block(model.misfit, np.ascontiguousarray(M, dtype=np.float64))
    n = IJ.shape[0]
    color = np.ravel_multi_index(tuple((IJ % s).T), (s, s))
    lat = Lattice(IJ)
    mass, fill = node_mass_and_fill(lat, xy, None if offline else np.asarray(Ms.sum(axis=1)).ravel())
    rec.put("problem", dict(parameters=int(n), floating=None if floating is None else int(floating.sum()),
                            lattice=list(lat.shape), rho=rho, rho_g=rho_g))
    say("%d parameters on a lattice of %s" % (n, lat.shape))
    # the amplitude: none (the kernels as read), or from the four white test vectors (two gave estimates off by 10x
    # where the diagonal changes by orders of magnitude between neighbours; their products are counted)
    white, white_HV = V[:, :4], HV[:, :4]
    amps = env_list("PP_AMPS", "mass,none,white", cast=str)
    approx = rec.d.get("approx", {})
    ops = {}

    def put(name, **kw):
        approx[name] = {**approx.get(name, {}), **kw}
        rec.put("approx", approx)

    # 1. the positive point spread functions of H
    for t in env_list("PP_STRIDES", "8,4,2"):
      for amp in amps:
        name = "psf%d%s" % (t, {"white": "a", "none": "", "mass": "m"}[amp])
        try:
            Happ, info = positive_psf(lat, lambda c: np.asarray(HM[:, c], dtype=np.float64), s, t, rho, rho_g,
                                      white, white_HV, label=name, amp=amp, mass=mass, fill=fill)
        except Exception as exc:                                   # a card or a host too small for a stride
            say("%s: not built (%s)" % (name, exc))
            put(name, failed=str(exc))
            continue
        ops[name] = Happ
        HaV = Happ(V)
        put(name, kind="psf", amplitude=amp, products=info["combs"] + (4 if amp == "white" else 0), info=info,
            errors=errors(HaV, V, HV, floating))
        say("%s (%d products): energy error on prior samples %.4f, white %.3f, prior %.3f"
            % (name, approx[name]["products"], approx[name]["errors"]["energy_prior"], approx[name]["errors"]["white"],
               approx[name]["errors"]["prior"]))

    # 2. the low rank, and the low rank + the positive point spread functions of what it leaves
    ranks = env_list("PP_RANKS", "570,1070,2070,4070,8070")
    hyb = env_list("PP_HYBRID", "570,2070")
    lr = {}
    if lrdir:
        rmax = max(ranks + hyb)
        Q, BQ, T, cols = load_lowrank(lrdir, rmax)
        say("the low rank's basis: %d columns" % Q.shape[0])
        for r in sorted(set(ranks + hyb)):
            if r > Q.shape[0]:
                continue
            lam, Wr, U = lowrank_parts(Q, BQ, T, r)
            lr[r] = (lam, Wr, U)
            HrV = Wr @ (lam[:, None] * (Wr.T @ V))
            put("lowrank%d" % r, kind="lowrank", products=2 * r, errors=errors(HrV, V, HV, floating))
            say("lowrank%d: energy error %.4f" % (r, approx["lowrank%d" % r]["errors"]["energy_prior"]))
        th = int(os.environ.get("PP_HYBRID_T", "4"))
        C = None
        for r in hyb:
            if r not in lr:
                continue
            lam, Wr, U = lr[r]
            hamp = os.environ.get("PP_HYBRID_AMP", "none")
            name = "lowrank%d+psf%d%s" % (r, th, {"white": "a", "none": "", "mass": "m"}[hamp])
            if C is None:
                import scipy.sparse as sp
                C = sp.csr_matrix((np.ones(n), (np.arange(n), color)), shape=(n, s * s))
            WC = (C.T @ Wr).T                                     # (k, combs): Wr^T times the combs
            HrV = Wr @ (lam[:, None] * (Wr.T @ V))

            def resid(c, Wr=Wr, lam=lam, WC=WC):
                return np.asarray(HM[:, c], dtype=np.float64) - Wr @ (lam * WC[:, c])

            try:
                Pp, info = positive_psf(lat, resid, s, th, rho, rho_g, white, white_HV - HrV[:, :4], label=name,
                                        amp=hamp, mass=mass, fill=fill)
            except Exception as exc:
                say("%s: not built (%s)" % (name, exc))
                put(name, failed=str(exc))
                continue

            def Hh(X, Pp=Pp, Wr=Wr, lam=lam):
                return Wr @ (lam[:, None] * (Wr.T @ X)) + Pp(X)

            ops[name] = Hh
            put(name, kind="hybrid", products=2 * r + info["combs"], rank=r, info=info,
                errors=errors(Hh(V), V, HV, floating))
            say("%s (%d products): energy error %.4f" % (name, approx[name]["products"],
                                                          approx[name]["errors"]["energy_prior"]))
    if offline:
        say("done (offline)")
        return

    # 3. the posteriors: linearized prediction variances g^T (Ha + R)^-1 g against the true H's
    import cupy as cp
    G = np.stack([np.load(os.path.join(qdir, "qoi_gradient_%s.npy" % q))[:, 2] for q in qnames], axis=1)
    RinvG = prior_ops.Rinv(G)
    var_prior = (G * RinvG).sum(axis=0)
    post = rec.d.get("posterior", {})

    def keep(name, var, **kw):
        post[name] = dict(std={q: float(np.sqrt(max(v, 0.0))) for q, v in zip(qnames, var)}, **kw)
        rec.put("posterior", post)

    keep("prior", var_prior)
    rlr = max(lr) if lr else None

    wood = {}

    def woodbury(r):
        """(H_r + R)^-1 X = R^-1 X - U diag(lam / (1 + lam)) U^T X, the update on the device (one copy a rank)."""
        if r in wood:
            return wood[r]
        lam, Wr, U = lr[r]
        dd = cp.asarray(lam / (1.0 + lam))
        Ud = cp.asarray(U)

        def P(X):
            Xd = cp.asarray(np.ascontiguousarray(X))
            return prior_ops.Rinv(X) - cp.asnumpy(Ud @ (dd[:, None] * (Ud.T @ Xd)))
        wood[r] = P
        return P

    for r in sorted(lr):
        P = woodbury(r)
        keep("lowrank%d" % r, (G * P(G)).sum(axis=0), products=2 * r)
        if r != rlr:
            del wood[r], P
            cp.get_default_memory_pool().free_all_blocks()

    def fcg(Aop, P, B, maxit, tol, label="", every=25):
        """Flexible conjugate gradients on the columns of B at once (Polak-Ribiere), with the Lanczos-like range
        of the preconditioned operator from the coefficients."""
        k = B.shape[1]
        X = np.zeros_like(B)
        Rr = B.copy()
        bn = np.linalg.norm(B, axis=0)
        Z = P(Rr)
        Pd = Z.copy()
        rz = (Rr * Z).sum(axis=0)
        its = np.full(k, maxit)
        live = np.ones(k, bool)
        al, be = [[] for _ in range(k)], [[] for _ in range(k)]
        t0 = time.time()
        for it in range(maxit):
            AP = Aop(Pd)
            den = (Pd * AP).sum(axis=0)
            if (den[live] <= 0).any():
                return X, dict(failed="p^T A p <= 0 at iteration %d" % it)
            alpha = np.where(live, rz / np.where(live, den, 1.0), 0.0)
            X += Pd * alpha
            Rold = Rr
            Rr = Rr - AP * alpha
            res = np.linalg.norm(Rr, axis=0) / bn
            for c in np.nonzero(live)[0]:
                al[c].append(alpha[c])
            done = live & (res < tol)
            its[done] = it + 1
            live &= ~done
            if not live.any():
                break
            Zn = P(Rr)
            beta = np.where(live, (Rr * (Zn - Z)).sum(axis=0) / np.where(live, rz, 1.0), 0.0)
            beta = np.maximum(beta, 0.0)
            rz = np.where(live, (Rr * Zn).sum(axis=0), rz)
            for c in np.nonzero(live)[0]:
                be[c].append(beta[c])
            Z = Zn
            Pd = np.where(live, Z + Pd * beta, Pd)
            if every and (it + 1) % every == 0:
                say("fcg %s: %d iterations, residual %.2e (worst), %.1f s" % (label, it + 1, res.max(), time.time() - t0))
        import hessian_compare as hc
        rng = [hc.lanczos_range(al[c], be[c]) for c in range(k)]
        return X, dict(iterations=[int(i) for i in its], iterations_mean=float(its.mean()), residual_max=float(res.max()),
                       eig_min=float(min(r_[0] for r_ in rng)), eig_max=float(max(r_[1] for r_ in rng)),
                       seconds=time.time() - t0)

    inner_rtol = float(os.environ.get("PP_INNER_RTOL", "1e-3"))
    inner_P = woodbury(rlr) if lr else prior_ops.Rinv

    def approx_solve(Ha, tol, maxit=1500):
        """(Ha + R)^-1 by flexible CG, the largest low rank's posterior as its preconditioner."""
        def solve(B):
            X, info = fcg(lambda Y: Ha(Y) + prior_ops.R(Y), inner_P, B, maxit, tol, every=0)
            solve.its.append(info.get("iterations_mean"))
            solve.res.append(info.get("residual_max"))
            return X
        solve.its, solve.res = [], []
        return solve

    # the true H's first: conjugate gradients with the true Hessian, the largest low rank's posterior as preconditioner
    if "true" not in post:
        Pbest = woodbury(rlr) if lr else prior_ops.Rinv
        p0 = nprod[0]
        Y, info = fcg(lambda Y: Htrue(Y) + prior_ops.R(Y), Pbest, G, int(os.environ.get("PP_QOI_MAXIT", "400")), 1e-8,
                      label="true")
        keep("true", (G * Y).sum(axis=0), products=nprod[0] - p0, cg=info)
    say("posterior true: prediction std %s" % ({q: round(v, 2) for q, v in post["true"]["std"].items()},))
    for name, Ha in ops.items():
        if name in post:
            continue
        sol = approx_solve(Ha, float(os.environ.get("PP_QOI_RTOL", "1e-6")))
        Y = sol(G)
        keep(name, (G * Y).sum(axis=0), products=approx[name]["products"], inner_iterations=sol.its[-1],
             inner_residual=sol.res[-1])
        say("posterior %s (inner %s its, residual %.1e): prediction std %s"
            % (name, sol.its[-1], sol.res[-1], {q: round(v, 2) for q, v in post[name]["std"].items()}))
    tr = post["true"]["std"]
    summ = {}
    for name, p in post.items():
        summ[name] = dict(products=p.get("products"),
                          std_error={q: (p["std"][q] - tr[q]) / tr[q] for q in qnames if tr[q] > 0},
                          std_error_max=max(abs(p["std"][q] - tr[q]) / tr[q] for q in qnames if tr[q] > 0))
    rec.put("posterior_vs_true", summ)
    for name, v in sorted(summ.items(), key=lambda kv: kv[1]["std_error_max"]):
        say("prediction std against the true posterior's: %-22s worst %6.1f %%  (%s products)"
            % (name, 100 * v["std_error_max"], v["products"]))

    # 4. preconditioners of (H + R) w = b with the true H: iterations and the preconditioned spectrum
    RV = prior_ops.R(V)
    B = HV[:, 4:8] + RV[:, 4:8]
    pcgs = rec.d.get("pcg", {})
    which = os.environ.get("PP_PCG")
    if which:
        names = which.split(",")
    else:
        names = []
        for kind in ("psf", "hybrid"):
            c = [k for k, v in approx.items() if v.get("kind") == kind and k in ops]
            if c:
                names.append(min(c, key=lambda k: approx[k]["errors"]["energy_prior"]))
    for name in names:
        if name in pcgs or name not in ops:
            continue
        sol = approx_solve(ops[name], inner_rtol)
        p0 = nprod[0]
        X, info = fcg(lambda Y: Htrue(Y) + prior_ops.R(Y), sol, B, int(os.environ.get("PP_PCG_MAXIT", "300")), 1e-8,
                      label=name)
        info["products"] = nprod[0] - p0
        info["error"] = (np.linalg.norm(X - V[:, 4:8], axis=0) / np.linalg.norm(V[:, 4:8], axis=0)).tolist()
        info["inner_iterations_mean"] = float(np.mean([i for i in sol.its if i is not None])) if sol.its else None
        pcgs[name] = info
        rec.put("pcg", pcgs)
        say("pcg %s: %s" % (name, {k: info.get(k) for k in ("iterations_mean", "eig_min", "eig_max", "failed",
                                                              "inner_iterations_mean")}))
    say("done: %d products of the true Hessian" % nprod[0])


if __name__ == "__main__":
    main()
