# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
r"""A coupled two-grid preconditioner for the Newton systems of :mod:`matrixfree`, for meshes whose
cells are not wider than the ice is thick.

The preconditioner of :class:`matrixfree.ColumnStokes` is made for thin ice: exact solves along the
vertical lines of nodes, a depth-collapsed problem for the motion that does not change along them,
and the lines' Schur complement ``B D^{-1} B^T`` for the pressure.  Where the spacing of the nodes is
below the thickness of the ice (1 km cells over 2 to 4 km of ice), errors that vary along the lines
but slowly across them are left by both parts, and the lines' Schur complement misses the true one
by a factor that grows as (thickness / spacing)^2: the Krylov iterations grow with the resolution
(paper, sec:openproblem; a 2D slab model in ~/hippymfem_nexus/mgtoy).

Here the problem on the mesh before its last refinement is a coarse level that keeps the vertical
structure (half the layers), and the preconditioner is a V-cycle on the coupled system:

* smoothing, ``nu`` steps before and after, of the Braess-Sarazin type with the lines in the place
  of the velocity block, ``C = lambda D`` (``lambda`` a bound of the largest eigenvalue of
  ``D^{-1} A``): ``dp = S_C^{-1} (B C^{-1} r_u - r_p)``, ``du = C^{-1} (r_u - B^T dp)``, with
  ``S_C = B C^{-1} B^T = S_D / lambda`` solved by the patches of :class:`ColumnStokes` (or by
  ``inner`` steps of GMRES on ``S_D`` preconditioned by them);
* the coarse correction: the residual restricted (the transpose of the prolongation), the coarse
  level's own preconditioner (lines, its collapsed problem's multigrid, its patches) applied once or
  in ``coarse_its`` iterations of its FGMRES, and the result prolonged by interpolation in the
  reference coordinates (second order for the velocity, first for the pressure).

The coarse level is linearized at the fine state injected at its nodes (every node of the coarse
mesh is one of the fine mesh's), with its own geometry and parameter.  Both meshes are cut into the
same columns (the fine one is the coarse one refined), so the transfers need only the exchanges of
the rims that the layouts already make.
"""
import os
import time

import numpy as np

import matrixfree


def _weights_1d(j, order):
    """For fine lattice indices ``j`` (a fine level halves the coarse spacing): the coarse lattice
    indices and the weights of the coarse Lagrange functions of ``order`` at them (in the reference
    coordinates of the coarse cell)."""
    j = np.asarray(j, dtype=np.int64)
    if order == 2:
        e = np.floor_divide(j, 4)
        s = (j - 4 * e) / 4.0
        idx = np.stack([2 * e, 2 * e + 1, 2 * e + 2], axis=1)
        w = np.stack([2 * (s - 0.5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - 0.5)], axis=1)
    else:
        e = np.floor_divide(j, 2)
        s = (j - 2 * e) / 2.0
        idx = np.stack([e, e + 1], axis=1)
        w = np.stack([1 - s, s], axis=1)
    return idx, w


def _vertical(Lc, Lf, order):
    """The interpolation from ``Lc`` coarse levels to ``Lf`` fine ones along a column, ``(Lf, Lc)``."""
    nzc = (Lc - 1) // order
    if Lf != 2 * (Lc - 1) + 1 or nzc * order + 1 != Lc:
        raise ValueError("the levels of the columns are not nested (%d coarse, %d fine, order %d)" % (Lc, Lf, order))
    P = np.zeros((Lf, Lc))
    for j in range(Lf):
        e = min(j // (2 * order), nzc - 1)
        s = (j - 2 * order * e) / (2.0 * order)
        if order == 2:
            ws = [2 * (s - 0.5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - 0.5)]
        else:
            ws = [1 - s, s]
        for a, v in enumerate(ws):
            if abs(v) > 1e-14:
                P[j, order * e + a] = v
    return P


def _horizontal(fine, coarse, order):
    """The interpolation from the columns that a rank holds on the coarse level (owned and others') to
    the columns it owns on the fine level: ``(fine.nco, coarse.ncl)``, host CSR."""
    import scipy.sparse as sp

    K = np.int64(1) << 31
    ckey = coarse.ix * K + coarse.iy
    order_c = np.argsort(ckey)
    skey = ckey[order_c]
    jx, jy = fine.ix[:fine.nco], fine.iy[:fine.nco]
    ix, wx = _weights_1d(jx, order)
    iy, wy = _weights_1d(jy, order)
    n = order + 1
    rows = np.repeat(np.arange(fine.nco), n * n)
    cx = np.repeat(ix, n, axis=1).ravel()
    cy = np.tile(iy, (1, n)).ravel()
    w = (np.repeat(wx, n, axis=1) * np.tile(wy, (1, n))).ravel()
    keep = np.abs(w) > 1e-14
    rows, cx, cy, w = rows[keep], cx[keep], cy[keep], w[keep]
    want = cx * K + cy
    pos = np.minimum(np.searchsorted(skey, want), max(skey.size - 1, 0))
    found = skey[pos] == want if skey.size else np.zeros(want.size, bool)
    if not found.all():
        raise RuntimeError("a fine column interpolates from a coarse column this rank does not hold (%d of %d)"
                           % (int((~found).sum()), found.size))
    return sp.csr_matrix((w, (rows, order_c[pos])), shape=(fine.nco, coarse.ncl))


def _coincident(fine, coarse):
    """For every column the coarse level owns, the fine level's column at the same place (among those the
    rank holds)."""
    K = np.int64(1) << 31
    fkey = fine.ix * K + fine.iy
    order_f = np.argsort(fkey)
    skey = fkey[order_f]
    want = (2 * coarse.ix[:coarse.nco]) * K + 2 * coarse.iy[:coarse.nco]
    pos = np.minimum(np.searchsorted(skey, want), max(skey.size - 1, 0))
    if not (skey[pos] == want).all():
        raise RuntimeError("a coarse column has no fine column at its place on this rank")
    return order_f[pos]


class TwoLevelStokes(matrixfree.ColumnStokes):
    """FGMRES of :class:`matrixfree.ColumnStokes` on the fine problem, preconditioned by a V-cycle over
    it and ``coarse_problem``, the same ice sheet on the mesh before the fine one's last refinement (see
    the module).

    Parameters
    ----------
    coarse_problem : a :class:`stokes.IceSheet` cut into the same columns, ``refine`` one less
    nu : smoothing steps before and after the coarse correction
    inner : GMRES steps on the lines' Schur complement in a smoothing step (0: the patches once)
    level_its, level_rtol : FGMRES on the coarse level, iterations at the most and tolerance (0: its
        preconditioner applied once, a linear operator; -1: no coarse correction, the smoother alone, a test)
    project_bed : the transfers without the normal velocity at the bed of the columns the penalty holds
    scale : ``lambda`` of the smoother, times the largest eigenvalue of ``D^{-1} A`` found by Lanczos
    coarse_kwargs : options of the coarse level's :class:`ColumnStokes` (the fine level's by default)
    the rest : of the fine level's :class:`ColumnStokes`, which makes no collapsed problem
    """

    def __init__(self, problem, coarse_problem, nu=2, inner=0, level_its=0, level_rtol=0.1, scale=1.1,
                 coarse_kwargs=None, project_bed=True, fine_collapsed=False, mask_floating=False, mask_gz=0.0,
                 line_fix=False, coarse_pressure=True, coarse_solver=None, **kw):
        kw = dict(kw)
        ckw = dict(kw)
        ckw.update(coarse_kwargs or {})
        ckw.update(collapsed=True, deflate=0, deflate_recycle=False, setup_every=1, forcing=False,
                   restart=max(int(level_its), 1) + 1, verbose=False)
        #: also the fine level's own collapsed problem (its multigrid, as ColumnStokes's) as a second coarse space,
        #: between the smoothing and the coarse level: the depth-constant motion at every horizontal scale, which a
        #: coarse mesh does not resolve on thin floating tongues a cell or two wide
        self.fine_collapsed = bool(fine_collapsed)
        #: the 3D coarse level left out of the floating columns (their velocity zero in what is restricted and in what
        #: is prolonged), which the fine collapsed problem and the smoothing serve (a test, 2026-11-25)
        self.mask_floating = bool(mask_floating)
        #: ... and out of the grounding zones too: the grounded columns with floating ice within ``mask_gz`` km;
        #: ``line_fix``: an undamped column solve on the velocity after the coarse correction (tests, 2026-11-25)
        self.mask_gz, self.line_fix = float(mask_gz), bool(line_fix)
        #: ``coarse_pressure`` False: the coarse correction's pressure dropped, the velocity's kept (a test)
        self.coarse_pressure = bool(coarse_pressure)
        kw["collapsed"] = self.fine_collapsed
        super().__init__(problem, **kw)
        #: ``coarse_solver``: the coarse level's solver made outside, e.g. a TwoLevelStokes of ``coarse_problem`` over a
        #: coarser one (three levels, 2026-11-25: the 2D rough-bed toy found the coarse level's current preconditioner
        #: applied once grows the coarse residual on slippery beds once its own cells are narrower than the ice is thick)
        self.Sc = coarse_solver if coarse_solver is not None else matrixfree.ColumnStokes(coarse_problem, **ckw)
        self.Sc.verbose = False
        # all of a coarse level's work serves this level's preconditioner: its products may be in single precision
        # (matrixfree.PREC_F32), its own Krylov method's as well
        self.Sc._low_always = True
        self.levels = 1 + getattr(self.Sc, "levels", 1)
        g = problem.columns.grid
        self.label = "%g km" % (g.h / 2 ** problem.refine)
        #: HM_MG_DIAG: |r_c - K_c z_c| / |r_c| of every coarse solve (does the coarse solve shrink the coarse residual?)
        self.coarse_ratios = []
        self.pbc = coarse_problem
        self.m3c = None
        self.nu_mg, self.inner, self.coarse_its_mg = int(nu), int(inner), int(level_its)
        self.coarse_rtol_mg, self.scale_mg = float(level_rtol), float(scale)
        self.coarse_level_its = []
        #: the transfers drop the normal velocity at the bed where the penalty holds a fine column (``_bed_normals``)
        self.project_bed, self._held, self.held_columns = bool(project_bed), None, 0
        for k in ("mg_smooth", "mg_coarse", "mg_transfer"):
            self.times[k] = 0.0
        t0 = time.time()
        self._transfers()
        self._check_transfers()
        self._mask_cols = self._masked_columns(problem)
        self.times["setup"] += time.time() - t0
        # (on every rank: a reduction inside the verbose print, which rank 0 alone makes, hung the ranks)
        nf_all, nc_all = int(self.comm.allreduce(self.nu + self.npr)), int(self.comm.allreduce(self.Sc.nu + self.Sc.npr))
        if self.verbose:
            print("      two-level preconditioner: fine %d unknowns, coarse %d (%d and %d levels a column); "
                  "V(%d,%d), %s smoothing, coarse level %s"
                  % (nf_all, nc_all, self.cu.L, self.Sc.cu.L, self.nu_mg, self.nu_mg,
                     "patches once" if self.inner <= 0 else "%d GMRES steps on S_D" % self.inner,
                     "preconditioner once" if self.coarse_its_mg <= 0 else
                     "FGMRES(%d) to %g" % (self.coarse_its_mg, self.coarse_rtol_mg)), flush=True)

    def use_galerkin(self):
        """The coarse level's products with its Jacobian (and its velocity block) taken as ``R K P`` through the fine
        level, a fine product each, instead of its own (rediscretized) Jacobian; its preconditioner (lines, collapsed
        problem, patches) stays its own.  A test of whether the coarse operator's inconsistency with the fine one (its
        viscosity from the injected velocity, its geometry) is what slows the V-cycle."""
        Sc, cp = self.Sc, self.cp

        def apply(x):
            return self.restrict(self.apply(self.prolong(x)))

        def apply_A(xu):
            z = cp.zeros(Sc.nu + Sc.npr)
            z[:Sc.nu] = xu
            return apply(z)[:Sc.nu]

        Sc.apply, Sc.apply_A = apply, apply_A
        self.galerkin = True

    def set_coarse_parameter(self, m3c):
        """The coarse problem's parameter on its bed (``coarse_problem.to_bed(m)``)."""
        self.m3c = m3c

    # ------------------------------------------------------------ transfers
    def _transfers(self):
        if getattr(self.cp, "IS_HOST", False):
            import scipy.sparse as csp
        else:
            import cupyx.scipy.sparse as csp

        cp, Sc = self.cp, self.Sc
        cf, cc, qf, qc = self.cu, Sc.cu, self.cq, Sc.cq
        self.Pz_u = cp.asarray(_vertical(cc.L, cf.L, 2))
        self.Pz_p = cp.asarray(_vertical(qc.L, qf.L, 1))
        Pu, Pp = _horizontal(cf, cc, 2), _horizontal(qf, qc, 1)
        self.Ph_u, self.PhT_u = csp.csr_matrix(Pu), csp.csr_matrix(Pu.T.tocsr())
        self.Ph_p, self.PhT_p = csp.csr_matrix(Pp), csp.csr_matrix(Pp.T.tocsr())
        self.inj_u = cp.asarray(_coincident(cf, cc))
        self.inj_p = cp.asarray(_coincident(qf, qc))

    def _bed_normals(self, ratio=30.0):
        """Where the bed holds a fine column (the penalty is most of its lowest node's block, as
        :meth:`ColumnStokes._bed_frame` tests), the normal it penalizes: the coarse level penalizes its own
        normals, which differ from the fine mesh's, and a coarse correction moved through the fine bed (by a
        degree, say) costs the fine penalty more than the correction gains.  The transfers drop that part."""
        cp = self.cp
        w, V = cp.linalg.eigh(0.5 * (self.bed_block + self.bed_block.transpose(0, 2, 1)))
        n = V[:, :, 2]
        # HM_MG_HELD="ratio,nz" relaxes the test (2026-11-25: at 1 km ~80k grounded columns fail it, on steep and
        # stiff beds, and there a coarse correction pushes the ice into the bed)
        ratio, nz = (float(v) for v in os.environ.get("HM_MG_HELD", "%g,0.5" % ratio).split(","))
        big = w[:, 2] > ratio * cp.maximum(w[:, 1], 1e-300)
        upright = cp.abs(n[:, 2]) > nz
        held = big & upright
        self._held = cp.nonzero(held)[0]
        self._normal = n[self._held]
        self.held_columns = int(self.comm.allreduce(int(self._held.size)))
        if os.environ.get("HM_MG_DIAG"):
            fl = (cp.zeros(held.size, bool) if self.float_cols is None else self.float_cols.astype(bool))
            counts = [int(self.comm.allreduce(int(v))) for v in
                      ((~fl).sum(), (~fl & ~big).sum(), (~fl & big & ~upright).sum())]
            if self.comm.rank == 0:
                print("      bed test (ratio %g, |n_z| > %g): %d grounded columns, %d of them not penalty-dominated, %d "
                      "steeper than the |n_z| limit" % (ratio, nz, counts[0], counts[1], counts[2]), flush=True)

    def _drop_normal(self, u):
        """``u`` (fine owned velocity, flat) without its normal part at the lowest node of the held columns (a copy)."""
        if getattr(self, "_held", None) is None or not self.project_bed:
            return u
        v = u.reshape(self.cu.nco, self.cu.L, 3).copy()
        b = v[self._held, 0, :]
        v[self._held, 0, :] = b - self._normal * (b * self._normal).sum(axis=1, keepdims=True)
        return v.ravel()

    def prolong(self, xc):
        """Coarse owned unknowns (layout) to fine owned ones."""
        t0 = time.time()
        cp, Sc = self.cp, self.Sc
        cc, qc = Sc.cu, Sc.cq
        xu = Sc._local_u(xc[:Sc.nu]).reshape(cc.ncl, cc.L, 3)
        yu = cp.einsum("fl,clk->cfk", self.Pz_u, xu).reshape(cc.ncl, -1)
        zu = self._drop_normal((self.Ph_u @ yu).ravel())
        xp = Sc._local_p(xc[Sc.nu:]).reshape(qc.ncl, qc.L)
        zp = (self.Ph_p @ (xp @ self.Pz_p.T)).ravel()
        out = cp.concatenate([zu, zp])
        self.settle()
        self.times["mg_transfer"] += time.time() - t0
        return out

    def restrict(self, r):
        """Fine owned residual to coarse owned: the transpose of ``prolong``."""
        t0 = time.time()
        cp, Sc = self.cp, self.Sc
        cc, qc = Sc.cu, Sc.cq
        yu = (self.PhT_u @ self._drop_normal(r[:self.nu]).reshape(self.cu.nco, -1)).reshape(cc.ncl, self.cu.L, 3)
        au = cp.ascontiguousarray(cp.einsum("fl,cfk->clk", self.Pz_u, yu))
        ru = cc.reduce(au)[:cc.nco].ravel()
        yp = self.PhT_p @ r[self.nu:].reshape(self.cq.nco, -1)
        rp = qc.reduce(cp.ascontiguousarray(yp @ self.Pz_p))[:qc.nco].ravel()
        out = cp.concatenate([ru, rp])
        self.settle()
        self.times["mg_transfer"] += time.time() - t0
        return out

    def _check_transfers(self):
        """The prolongation reproduces the coordinates (linear in x, y and the level), and the restriction
        is its transpose (random vectors)."""
        cp, Sc, comm = self.cp, self.Sc, self.comm
        cc, qc, cf, qf = Sc.cu, Sc.cq, self.cu, self.cq

        def field(c, L, comps, nco):
            # x-lattice, y-lattice and level, in the fine lattice's units, the columns owned
            x = np.repeat(c.ix[:nco, None], L, axis=1)
            y = np.repeat(c.iy[:nco, None], L, axis=1)
            z = np.repeat(np.arange(L)[None, :], nco, axis=0)
            return np.stack([x, y, z], axis=2)[..., :comps].astype(np.float64)

        uc = 2.0 * field(cc, cc.L, 3, cc.nco)          # coarse lattice and levels in fine units
        pc = 2.0 * field(qc, qc.L, 1, qc.nco)[..., 0]  # the x-lattice only, for the pressure
        out = self.prolong(cp.concatenate([cp.asarray(uc.ravel()), cp.asarray(pc.ravel())]))
        uf = field(cf, cf.L, 3, cf.nco)
        pf = field(qf, qf.L, 1, qf.nco)[..., 0]
        err = max(float(np.abs(cp.asnumpy(out[:self.nu]) - uf.ravel()).max(initial=0.0)),
                  float(np.abs(cp.asnumpy(out[self.nu:]) - pf.ravel()).max(initial=0.0)))
        rng = np.random.default_rng(3 + comm.rank)
        a = cp.asarray(rng.standard_normal(Sc.nu + Sc.npr))
        b = cp.asarray(rng.standard_normal(self.nu + self.npr))
        lhs, rhs = self.dot(self.prolong(a), b), Sc.dot(a, self.restrict(b))
        err = comm.allreduce(err, op=matrixfree.MPI.MAX)
        if err > 1e-9 or abs(lhs - rhs) > 1e-10 * max(abs(lhs), 1.0):
            raise RuntimeError("the transfers are wrong: interpolation error %.2e, (P a, b) %.12e against (a, R b) %.12e"
                               % (err, lhs, rhs))
        if self.verbose:
            print("      transfers checked: interpolation error %.1e, (P a, b) - (a, R b) %.1e" % (err, lhs - rhs), flush=True)

    # ---------------------------------------------------------------- setup
    def _coarse_state(self, state):
        """The fine linearization point at the coarse nodes."""
        cp, Sc = self.cp, self.Sc
        u, p, m3, eps2 = state
        uf = self._local_u(self.to_layout_u(cp.asarray(np.asarray(u.array)))).reshape(self.cu.ncl, self.cu.L, 3)
        pf = self._local_p(self.to_layout_p(cp.asarray(np.asarray(p.array)))).reshape(self.cq.ncl, self.cq.L)
        uc = cp.ascontiguousarray(uf[self.inj_u][:, ::2]).ravel()
        pc = cp.ascontiguousarray(pf[self.inj_p][:, ::2]).ravel()
        U, Pr = self.pbc.Vv.vector(), self.pbc.Vs.vector()
        U.array[:] = cp.asnumpy(Sc.from_layout_u(uc))
        Pr.array[:] = cp.asnumpy(Sc.from_layout_p(pc))
        return (U, Pr, self.m3c, eps2)

    def factorize(self, state):
        if self.m3c is None:
            raise RuntimeError("TwoLevelStokes: set_coarse_parameter first")
        t0 = time.time()
        super().factorize(state)
        t1 = time.time()
        self._bed_normals()
        self.Sc.factorize(self._coarse_state(state))
        self.Sc.coarse(self.cp.zeros(self.Sc.nu))           # hypre sets its multigrid up in the first solve
        self.lam = self.scale_mg * float(self.lmax)
        self.times["setup"] += time.time() - t1
        if self.verbose or (os.environ.get("HM_MG_DIAG") and self.comm.rank == 0):
            print("      two-level set-up (%s level): fine %.1f s, coarse %.1f s (lambda %.2f; %d columns held by the bed, "
                  "their normal velocity out of the transfers: %s)" % (self.label, t1 - t0, time.time() - t1, self.lam,
                                                                       self.held_columns, self.project_bed), flush=True)
        if os.environ.get("HM_MG_DIAG"):
            self._consistency()
        return self

    def _consistency(self, k=2):
        """How far the coarse level's own operator is from the fine one seen through the transfers: for random
        coarse vectors x, |K_c x - R K P x| / |K_c x| on the velocity rows and the pressure rows, with x a velocity
        alone or a pressure alone (a test, ``HM_MG_DIAG``)."""
        cp, Sc = self.cp, self.Sc
        rng = cp.random.default_rng(11 + self.comm.rank)
        out = []
        for what in ("velocity", "pressure"):
            for _ in range(k):
                x = cp.zeros(Sc.nu + Sc.npr)
                if what == "velocity":
                    # zero at the bed's nodes: the penalty there, on each level's own normals, would be all of it
                    v = rng.standard_normal(Sc.nu).reshape(Sc.cu.nco, Sc.cu.L, 3)
                    v[:, 0, :] = 0.0
                    x[:Sc.nu] = v.ravel()
                else:
                    x[Sc.nu:] = rng.standard_normal(Sc.npr)
                y1 = Sc.apply(x)
                y2 = self.restrict(self.apply(self.prolong(x)))
                d = y1 - y2
                nu = Sc.nu
                ru = np.sqrt(Sc.dot(d[:nu], d[:nu]) / max(Sc.dot(y1[:nu], y1[:nu]), 1e-300))
                rp = np.sqrt(Sc.dot(d[nu:], d[nu:]) / max(Sc.dot(y1[nu:], y1[nu:]), 1e-300))
                out.append((what, ru, rp))
        if self.verbose:
            for what, ru, rp in out:
                print("      coarse operator against R K P, a random coarse %s: velocity rows %.3f, pressure rows %.3f"
                      % (what + (" (zero at the bed)" if what == "velocity" else ""), ru, rp), flush=True)

    def coarse(self, r):
        """The fine level's collapsed problem if it has one (``fine_collapsed``), else nothing (the coarse level's
        multigrid was set up in ``factorize``)."""
        if self.fine_collapsed:
            return matrixfree.ColumnStokes.coarse(self, r)
        return self.cp.zeros_like(r)

    # ---------------------------------------------------------- the V-cycle
    def _schur_inverse(self, q):
        """``S_D^{-1} q`` approximately: the patches, or ``inner`` GMRES steps preconditioned by them."""
        if self.inner <= 0:
            return self.schur_solve(q)
        cp = self.cp
        beta = np.sqrt(self.dot(q, q))
        if beta == 0.0:
            return cp.zeros_like(q)
        k = self.inner
        V, Z = [q / beta], []
        H = np.zeros((k + 1, k))
        for j in range(k):
            z = self.schur_solve(V[j])
            Z.append(z)
            w = self.schur(z)
            for i in range(j + 1):
                H[i, j] = self.dot(V[i], w)
                w = w - H[i, j] * V[i]
            H[j + 1, j] = np.sqrt(self.dot(w, w))
            if H[j + 1, j] <= 1e-14 * beta:
                k = j + 1
                break
            V.append(w / H[j + 1, j])
        g = np.zeros(k + 1)
        g[0] = beta
        y = np.linalg.lstsq(H[:k + 1, :k], g, rcond=None)[0]
        out = cp.zeros_like(q)
        for j in range(k):
            out += float(y[j]) * Z[j]
        return out

    def _smooth_step(self, r, z):
        """One Braess-Sarazin-type step on ``K z = r`` from ``z`` (None: zero)."""
        t0 = time.time()
        cp, lam = self.cp, self.lam
        res = r if z is None else r - self.apply(z)
        ru, rp = res[:self.nu], res[self.nu:]
        cr = self.columns_solve(ru) / lam
        dp = lam * self._schur_inverse(self.fast_B(cr) - rp)
        du = self.columns_solve(ru - self.fast_Bt(dp)) / lam
        d = cp.concatenate([du, dp])
        self.times["mg_smooth"] += time.time() - t0
        return d if z is None else z + d

    def _coarse_solve(self, rc):
        t0 = time.time()
        Sc = self.Sc
        if self.coarse_its_mg < 0:
            out = self.cp.zeros_like(rc)
        elif self.coarse_its_mg == 0:
            out = Sc.precondition(rc)
            self.coarse_level_its.append(1)
        else:
            Sc.rtol, Sc.maxit = self.coarse_rtol_mg, self.coarse_its_mg
            out, its, rel = Sc.fgmres(rc)
            self.coarse_level_its.append(int(its))
        self.times["mg_coarse"] += time.time() - t0
        if os.environ.get("HM_MG_DIAG") and self.coarse_its_mg >= 0:
            # collective (every rank): the dots reduce over the ranks
            d = rc - Sc.apply(out)
            ratio = float(np.sqrt(Sc.dot(d, d) / max(Sc.dot(rc, rc), 1e-300)))
            nu = Sc.nu
            ru = float(np.sqrt(Sc.dot(d[:nu], d[:nu]) / max(Sc.dot(rc[:nu], rc[:nu]), 1e-300)))
            rp = float(np.sqrt(Sc.dot(d[nu:], d[nu:]) / max(Sc.dot(rc[nu:], rc[nu:]), 1e-300)))
            self.coarse_ratios.append((ratio, ru, rp))
            k = len(self.coarse_ratios)
            if self.comm.rank == 0 and (k <= 5 or k % 10 == 0):
                print("      %s level, coarse solve %d: coarse residual after / before %.3f (velocity rows %.3f, pressure "
                      "rows %.3f)" % (self.label, k, ratio, ru, rp), flush=True)
        return out

    def _masked_columns(self, pb):
        """The fine columns the 3D coarse level is left out of (None: none): the floating ones with
        ``mask_floating``, and with ``mask_gz`` also the grounded ones that have floating ice within ``mask_gz`` km
        (looked for at offsets of d/2 and d along the axes and the diagonals)."""
        if self.float_cols is None or not (self.mask_floating or self.mask_gz > 0):
            return None
        fl = self.cp.asnumpy(self.float_cols).astype(bool)
        if self.mask_gz > 0:
            g, cu = pb.columns.grid, self.cu
            st = g.h / 2 ** pb.refine / pb.order
            xy = np.column_stack((float(g.xn[0]) + st * cu.ix[:cu.nco], float(g.yn[0]) + st * cu.iy[:cu.nco]))
            d = self.mask_gz
            near = fl.copy()
            for ox in (-d, -d / 2, 0.0, d / 2, d):
                for oy in (-d, -d / 2, 0.0, d / 2, d):
                    if ox or oy:
                        near |= np.asarray(pb.floating_points(xy + np.array([ox, oy])), bool)
            n = [int(self.comm.allreduce(int(v))) for v in (fl.sum(), (near & ~fl).sum())]
            if self.comm.rank == 0:
                print("      coarse level left out of %d floating columns and %d grounded ones within %g km of them"
                      % (n[0], n[1], d), flush=True)
            fl = near
        return self.cp.asarray(fl)

    def _mask_floating(self, v):
        """``v`` with its velocity zero on the floating fine columns, if ``mask_floating``."""
        if getattr(self, "_mask_cols", None) is None:
            return v
        v = v.copy()
        v[:self.nu].reshape(self.cu.nco, self.cu.L, 3)[self._mask_cols] = 0.0
        return v

    def _precondition(self, r):
        z = None
        for _ in range(self.nu_mg):
            z = self._smooth_step(r, z)
        if self.fine_collapsed:
            res = self._coarse_residual(lambda: r - self.apply(z))
            z = z.copy()
            z[:self.nu] += self.coarse(res[:self.nu])
        res = self._coarse_residual(lambda: r - self.apply(z))
        cz = self._mask_floating(self.prolong(self._coarse_solve(self.restrict(self._mask_floating(res)))))
        if not self.coarse_pressure:
            cz[self.nu:] = 0.0
        z = z + cz
        if self.line_fix:
            res = r - self.apply(z)
            z = z.copy()
            z[:self.nu] += self.columns_solve(res[:self.nu])
        for _ in range(self.nu_mg):
            z = self._smooth_step(r, z)
        return z

    def describe(self):
        d = super().describe()
        d["solver"] = "fgmres, matrix-free, two-level V-cycle (Braess-Sarazin smoothing on the lines)"
        d["multigrid"] = dict(levels=self.levels, nu=self.nu_mg, inner=self.inner, coarse_its=self.coarse_its_mg,
                              galerkin=bool(getattr(self, "galerkin", False)), project_bed=self.project_bed,
                              fine_collapsed=self.fine_collapsed,
                              coarse_rtol=self.coarse_rtol_mg, scale=self.scale_mg,
                              coarse_level_iterations_mean=float(np.mean(self.coarse_level_its)) if self.coarse_level_its else 0.0,
                              coarse_unknowns=int(self.comm.allreduce(self.Sc.nu + self.Sc.npr)),
                              coarse_levels=int(self.Sc.cu.L), coarse_times=dict(self.Sc.times))
        if self.coarse_ratios:
            r = np.array(self.coarse_ratios)
            d["multigrid"]["coarse_ratio"] = dict(first=r[0].tolist(), median=np.median(r, axis=0).tolist(),
                                                  max=r.max(axis=0).tolist(), n=int(r.shape[0]))
        if hasattr(self.Sc, "coarse_ratios") and self.Sc.coarse_ratios:
            r = np.array(self.Sc.coarse_ratios)
            d["multigrid"]["middle_coarse_ratio"] = dict(first=r[0].tolist(), median=np.median(r, axis=0).tolist(),
                                                         max=r.max(axis=0).tolist(), n=int(r.shape[0]))
        return d
