"""2D (x-z) toy of the icesheet two-level preconditioner over a ROUGH bed (2026-11-25): is the 1 km stall the
coarse space's fault where the fine bed is rougher than the coarse one?

Like the production code (scale.py --penalty lumped --penalty-normals node, multilevel.TwoLevelStokes):
  - Q2-Q1 on straight-sided cells whose vertices sit on a sampled bed b(x) and a flat surface, x periodic;
  - a = int 2 eta eps(u):eps(v); friction beta on the tangential velocity (Gauss rule, face normals);
    gamma (u.n)(v.n) at the bed's Q2 nodes (lumped, Gauss-Lobatto weights) with ONE normal a node (the weighted
    mean of the faces' normals); free top;
  - coarse level: half the columns and half the layers, its vertices the fine ones (the fine geometry), its own
    rediscretized operator; tensor transfers in reference coordinates; the prolonged velocity's normal part dropped
    at the fine bed nodes (project_bed), the restriction the transpose;
  - V-cycle: 2 Braess-Sarazin steps (C = lam D, lam = scale lmax(D^-1 A); S_D = B D^-1 B^T by inner GMRES(3) on
    3-column patches), the fine collapsed space (depth-constant velocity along the bed, exact), the coarse level,
    2 steps; FGMRES outside.
usage: python rough.py   (see the bottom for the cases)"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

GQ = np.polynomial.legendre.leggauss(4)
GS, GW = (GQ[0] + 1) / 2, GQ[1] / 2


def b1(s, d=0):
    return np.array([1 - s, s]) if d == 0 else np.array([-np.ones_like(s), np.ones_like(s)])


def b2(s, d=0):
    if d == 0:
        return np.array([2 * (s - .5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - .5)])
    return np.array([4 * s - 3, -8 * s + 4, 4 * s - 1])


def interp_1d(nc, deg, periodic):
    """Lagrange degree-deg prolongation from nc elements to 2 nc (nodes deg*e+a)."""
    nfn, ncn = deg * 2 * nc + (0 if periodic else 1), deg * nc + (0 if periodic else 1)
    rows, cols, vals = [], [], []
    for j in range(nfn):
        xf = j / deg / 2.0
        e = min(int(np.floor(xf + 1e-12)), nc - 1) if not periodic else int(np.floor(xf + 1e-12)) % nc
        s = xf - e if not periodic else xf - np.floor(xf + 1e-12)
        w = (b2 if deg == 2 else b1)(np.array([s]))[:, 0]
        for a in range(deg + 1):
            if abs(w[a]) > 1e-14:
                rows.append(j); cols.append((deg * e + a) % ncn if periodic else deg * e + a); vals.append(w[a])
    return sp.csr_matrix((vals, (rows, cols)), shape=(nfn, ncn))


class Level:
    """The Stokes problem on nx x NZ cells, vertex bed ``bed`` (nx values, periodic), surface ``surf``."""

    def __init__(self, nx, NZ, Lx, bed, surf, eta=1.0, beta=1.0, gamma=1e6, force=(0.1, -1.0)):
        self.nx, self.NZ, self.Lx = nx, NZ, Lx
        hx = Lx / nx
        nZ, nxq = 2 * NZ + 1, 2 * nx
        self.nZ, self.nxq, self.nzp = nZ, nxq, NZ + 1
        nu = nxq * nZ
        self.nu, self.nv, self.np_ = nu, 2 * nu, nx * (NZ + 1)
        self.bed, self.surf = np.asarray(bed, float), np.asarray(surf, float)
        bw, sw = np.r_[self.bed, self.bed[0]], np.r_[self.surf, self.surf[0]]
        Z = bw[:, None] + (np.arange(NZ + 1) / NZ)[None, :] * (sw - bw)[:, None]      # (nx+1, NZ+1)
        ex, ez = np.meshgrid(np.arange(nx), np.arange(NZ), indexing="ij")
        ex, ez = ex.ravel(), ez.ravel()
        E = ex.size
        # quadrature points (xi, zeta) on the 4x4 rule
        qx, qz = np.meshgrid(GS, GS, indexing="ij"); qx, qz = qx.ravel(), qz.ravel()
        wq = np.outer(GW, GW).ravel()
        N1x, N1z, d1x, d1z = b1(qx), b1(qz), b1(qx, 1), b1(qz, 1)
        Zc = np.stack([Z[ex + a, ez + c] for a in (0, 1) for c in (0, 1)], axis=1)   # (E, 4): (a,c) = (0,0),(0,1),(1,0),(1,1)
        N1 = np.stack([N1x[a] * N1z[c] for a in (0, 1) for c in (0, 1)])            # (4, Q)
        zxi = Zc @ np.stack([d1x[a] * N1z[c] for a in (0, 1) for c in (0, 1)])       # (E, Q)
        zze = Zc @ np.stack([N1x[a] * d1z[c] for a in (0, 1) for c in (0, 1)])
        if np.any(zze <= 0):
            raise ValueError("inverted cells")
        det = hx * zze
        N2x, N2z, d2x, d2z = b2(qx), b2(qz), b2(qx, 1), b2(qz, 1)
        N = np.stack([N2x[a] * N2z[c] for a in range(3) for c in range(3)])           # (9, Q)
        Nxi = np.stack([d2x[a] * N2z[c] for a in range(3) for c in range(3)])
        Nze = np.stack([N2x[a] * d2z[c] for a in range(3) for c in range(3)])
        Dx = Nxi[None] / hx - Nze[None] * (zxi / (hx * zze))[:, None, :]             # (E, 9, Q)
        Dz = Nze[None] / zze[:, None, :]
        W = det * wq[None, :]                                                         # (E, Q)
        Auu = np.einsum("eaq,ebq,eq->eab", 2 * eta * Dx, Dx, W) + np.einsum("eaq,ebq,eq->eab", eta * Dz, Dz, W)
        Aww = np.einsum("eaq,ebq,eq->eab", eta * Dx, Dx, W) + np.einsum("eaq,ebq,eq->eab", 2 * eta * Dz, Dz, W)
        Auw = np.einsum("eaq,ebq,eq->eab", eta * Dz, Dx, W)                           # test u, trial w
        Bu = -np.einsum("aq,ebq,eq->eab", N1, Dx, W)                                  # (E, 4, 9)
        Bw = -np.einsum("aq,ebq,eq->eab", N1, Dz, W)
        loc = [(a, c) for a in range(3) for c in range(3)]
        vn = np.stack([((2 * ex + a) % nxq) * nZ + 2 * ez + c for a, c in loc], axis=1)  # (E, 9) node index
        pn = np.stack([((ex + a) % nx) * (NZ + 1) + ez + c for a in (0, 1) for c in (0, 1)], axis=1)
        rr, cc, vv = [], [], []

        def add(R, C, V):
            rr.append(np.broadcast_to(R[:, :, None], V.shape).ravel())
            cc.append(np.broadcast_to(C[:, None, :], V.shape).ravel())
            vv.append(V.ravel())
        add(vn, vn, Auu); add(vn + nu, vn + nu, Aww); add(vn, vn + nu, Auw); add(vn + nu, vn, Auw.transpose(0, 2, 1))
        # bed: friction (Gauss, face normal) and the lumped penalty (Gauss-Lobatto at the 3 nodes, node normals)
        tx, tz = np.full(nx, hx), bw[1:] - bw[:-1]
        ln = np.hypot(tx, tz)
        t = np.stack([tx, tz], 1) / ln[:, None]
        nf = np.stack([t[:, 1], -t[:, 0]], 1)                                          # outward (down)
        bn = np.stack([(2 * np.arange(nx) + a) % nxq for a in range(3)], 1) * nZ    # bed node index (iz = 0)
        Mb = np.einsum("aq,bq,q->ab", b2(GS), b2(GS), GW)                            # (3,3) on the unit edge
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            V = beta * ln[:, None, None] * Mb[None] * (t[:, i] * t[:, j])[:, None, None]
            add(bn + i * nu, bn + j * nu, V)
        acc = np.zeros((nxq, 2))
        wl = np.array([1 / 6, 4 / 6, 1 / 6])
        wnode = np.zeros(nxq)
        for a in range(3):
            np.add.at(acc, bn[:, a] // nZ, (wl[a] * ln)[:, None] * nf)
            np.add.at(wnode, bn[:, a] // nZ, wl[a] * ln)
        nb = acc / np.linalg.norm(acc, axis=1, keepdims=True)                         # one normal a bed node
        self.normal, self.face_normal = nb, nf
        ib = np.arange(nxq) * nZ
        for i in (0, 1):
            for j in (0, 1):
                rr.append(ib + i * nu); cc.append(ib + j * nu); vv.append(gamma * wnode * nb[:, i] * nb[:, j])
        self.A = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(2 * nu, 2 * nu))
        rb, cb, vb = [], [], []
        for Bk, off in ((Bu, 0), (Bw, nu)):
            rb.append(np.broadcast_to(pn[:, :, None], Bk.shape).ravel())
            cb.append(np.broadcast_to(vn[:, None, :] + off, Bk.shape).ravel()); vb.append(Bk.ravel())
        self.B = sp.csr_matrix((np.concatenate(vb), (np.concatenate(rb), np.concatenate(cb))), shape=(self.np_, 2 * nu))
        self.K = sp.bmat([[self.A, self.B.T], [self.B, None]]).tocsr()
        self.n = 2 * nu + self.np_
        F = np.zeros(2 * nu)
        NW = np.einsum("aq,eq->ea", N, W)
        np.add.at(F, vn.ravel(), force[0] * NW.ravel()); np.add.at(F, (vn + nu).ravel(), force[1] * NW.ravel())
        self.F = np.r_[F, np.zeros(self.np_)]
        self.lines = [np.r_[jx * nZ + np.arange(nZ), nu + jx * nZ + np.arange(nZ)] for jx in range(nxq)]
        self.pcols = [ix * (NZ + 1) + np.arange(NZ + 1) for ix in range(nx)]
        # kink: the largest angle between a bed node's normal and a face's normal there
        self.max_slope = float(np.max(np.abs(tz / tx)))


class Smoother:
    """The columns (D), lmax(D^-1 A), S_D = B D^-1 B^T on 3-column patches (center rows), the bed frame."""

    def __init__(self, pb, patch=3):
        self.pb = pb
        A = pb.A
        Dinv = sp.lil_matrix(A.shape)
        for l in pb.lines:
            Dinv[np.ix_(l, l)] = np.linalg.inv(A[l][:, l].toarray())
        self.Dinv = Dinv.tocsr()
        self.lmax = spla.eigs(spla.aslinearoperator(self.Dinv) @ spla.aslinearoperator(A), k=1, which="LR",
                              return_eigenvectors=False, tol=1e-6)[0].real
        self.SD = (pb.B @ self.Dinv @ pb.B.T).tocsr()
        nc, h = len(pb.pcols), patch // 2
        self.patches = []
        for c in range(nc):
            idx = np.r_[tuple(pb.pcols[(c + d) % nc] for d in range(-h, h + 1))]
            inv = np.linalg.inv(self.SD[idx][:, idx].toarray())
            self.patches.append((idx, pb.pcols[c], inv[h * pb.nzp:(h + 1) * pb.nzp]))
        # bed frame (as ColumnStokes._bed_frame): the lowest node's 2x2 block; its top eigenvector the normal
        nu, nZ = pb.nu, pb.nZ
        ib = np.arange(pb.nxq) * nZ
        blk = np.array([[[A[i + a * nu, i + b * nu] for b in (0, 1)] for a in (0, 1)] for i in ib])
        w, V = np.linalg.eigh(blk)
        n = V[:, :, 1] * np.where(V[:, 1, 1] < 0, -1.0, 1.0)[:, None]
        self.held = (w[:, 1] > 30 * np.maximum(w[:, 0], 1e-300)) & (np.abs(n[:, 1]) > 0.5)
        self.bed_n = n
        tt = np.stack([n[:, 1], -n[:, 0]], 1)
        tt *= np.sign(tt[:, :1])
        # collapsed space: a depth-constant velocity along the bed's tangent, a column (the normal left to the lines)
        rows, cols, vals = [], [], []
        for jx in range(pb.nxq):
            for c in (0, 1):
                rows += list(c * nu + jx * nZ + np.arange(nZ)); cols += [jx] * nZ; vals += [tt[jx, c]] * nZ
        self.Pc = sp.csr_matrix((vals, (rows, cols)), shape=(pb.nv, pb.nxq))
        self.Acl = spla.splu((self.Pc.T @ A @ self.Pc).tocsc())

    def lines(self, r):
        return self.Dinv @ r

    def patches_once(self, q):
        z = np.zeros_like(q)
        for idx, cen, rows in self.patches:
            z[cen] = rows @ q[idx]
        return z

    def schur_inverse(self, q, inner):
        if inner <= 0:
            return self.patches_once(q)
        beta = np.linalg.norm(q)
        if beta == 0:
            return np.zeros_like(q)
        V, Z, H = [q / beta], [], np.zeros((inner + 1, inner))
        k = inner
        for j in range(inner):
            z = self.patches_once(V[j]); Z.append(z)
            w = self.SD @ z
            for i in range(j + 1):
                H[i, j] = V[i] @ w; w = w - H[i, j] * V[i]
            H[j + 1, j] = np.linalg.norm(w)
            if H[j + 1, j] <= 1e-14 * beta:
                k = j + 1; break
            V.append(w / H[j + 1, j])
        g = np.zeros(k + 1); g[0] = beta
        y = np.linalg.lstsq(H[:k + 1, :k], g, rcond=None)[0]
        return sum(y[j] * Z[j] for j in range(k))

    def collapsed(self, ru):
        return self.Pc @ self.Acl.solve(self.Pc.T @ ru)


def transfers(fine, coarse, sm, mode="drop", taper=1):
    """Prolongation (fine x coarse, the full unknowns) and the restriction (its transpose).
    mode: 'none' (tensor transfers alone), 'drop' (the normal part dropped at the fine bed nodes, production),
          'taper' (the bed node's normal part removed from the lowest ``taper`` levels of the column, linearly
          decreasing), 'smooth' (drop, then the velocity prolongation smoothed once: (I - w D^-1 A) P)."""
    same = coarse.NZ == fine.NZ                              # (the layers kept: x coarsened alone)
    Iz2 = sp.identity(fine.nZ) if same else interp_1d(coarse.NZ, 2, False)
    Iz1 = sp.identity(fine.nzp) if same else interp_1d(coarse.NZ, 1, False)
    Pq = sp.kron(interp_1d(coarse.nx, 2, True), Iz2).tocsr()
    Pu = sp.block_diag([Pq, Pq]).tocsr()
    Pp = sp.kron(interp_1d(coarse.nx, 1, True), Iz1).tocsr()
    nu, nZ = fine.nu, fine.nZ
    if mode != "none":
        T = sp.lil_matrix((fine.nv, fine.nv))
        T.setdiag(1.0)
        k = 1 if mode in ("drop", "smooth") else taper
        for jx in np.flatnonzero(sm.held):
            n = sm.bed_n[jx]
            b = jx * nZ
            for jz in range(min(k, nZ)):
                phi = 1.0 - jz / k
                for i in (0, 1):
                    for j in (0, 1):
                        T[b + jz + i * nu, b + j * nu] = T[b + jz + i * nu, b + j * nu] - phi * n[i] * n[j]
        Pu = (T.tocsr() @ Pu).tocsr()
        if mode == "smooth":
            Pu = (Pu - (1.0 / sm.lmax) * (sm.Dinv @ (fine.A @ Pu))).tocsr()
    P = sp.block_diag([Pu, Pp]).tocsr()
    return P, P.T.tocsr()


class TwoLevel:
    def __init__(self, fine, coarse, coarse_kind="exact", scale=0.7, inner=3, nu_s=2, mode="drop", taper=1,
                 collapsed=True, line_fix=False):
        self.f, self.c = fine, coarse
        self.sm = Smoother(fine)
        self.lam = scale * self.sm.lmax
        self.nu_s, self.inner, self.collapsed, self.line_fix = nu_s, inner, collapsed, line_fix
        self.kind = "given" if callable(coarse_kind) else coarse_kind
        if self.kind != "none":
            self.P, self.R = transfers(fine, coarse, self.sm, mode, taper)
            if coarse_kind == "exact":
                self.cs = spla.splu(coarse.K.tocsc()).solve
            elif coarse_kind == "galerkin":
                self.cs = spla.splu((self.R @ fine.K @ self.P).tocsc()).solve
            elif coarse_kind == "prec":                         # production: the current preconditioner once
                self.cs = Current(coarse)
            elif callable(coarse_kind):                         # a given coarse solver (FGMRES steps, a V-cycle)
                self.cs = coarse_kind
            else:
                raise ValueError(coarse_kind)

    def step(self, r, z):
        f, sm, lam = self.f, self.sm, self.lam
        res = r if z is None else r - f.K @ z
        ru, rp = res[:f.nv], res[f.nv:]
        dp = lam * sm.schur_inverse(f.B @ (sm.lines(ru) / lam) - rp, self.inner)
        du = sm.lines(ru - f.B.T @ dp) / lam
        d = np.r_[du, dp]
        return d if z is None else z + d

    def __call__(self, r):
        f = self.f
        z = None
        for _ in range(self.nu_s):
            z = self.step(r, z)
        if self.collapsed:
            res = r - f.K @ z
            z = z.copy(); z[:f.nv] += self.sm.collapsed(res[:f.nv])
        if self.kind != "none":
            z = z + self.P @ self.cs(self.R @ (r - f.K @ z))
        if self.line_fix:
            res = r - f.K @ z
            z = z.copy(); z[:f.nv] += self.sm.lines(res[:f.nv])
        for _ in range(self.nu_s):
            z = self.step(r, z)
        return z


class Current:
    """The current preconditioner (ColumnStokes): block lower triangular; velocity = damped lines, the collapsed
    space, damped lines; pressure = -S_D on the patches."""

    def __init__(self, pb, sm=None):
        self.pb, self.sm = pb, sm or Smoother(pb)
        self.w = min(0.6, 1.8 / (1.05 * self.sm.lmax))

    def vel(self, r):
        A, sm = self.pb.A, self.sm
        z = self.w * sm.lines(r)
        z = z + sm.collapsed(r - A @ z)
        return z + self.w * sm.lines(r - A @ z)

    def __call__(self, r):
        pb = self.pb
        zu = self.vel(r[:pb.nv])
        zp = -self.sm.patches_once(r[pb.nv:] - pb.B @ zu)
        return np.r_[zu, zp]


def fgmres(K, M, b, rtol=1e-8, maxit=200):
    """Full FGMRES from zero; returns (x, residual history relative to |b|)."""
    n = b.size
    V = np.zeros((maxit + 1, n)); Z = np.zeros((maxit, n)); Hh = np.zeros((maxit + 1, maxit))
    beta = np.linalg.norm(b); V[0] = b / beta
    hist = [1.0]
    y = np.zeros(0)
    for j in range(maxit):
        Z[j] = M(V[j]); w = K @ Z[j]
        for _ in range(2):
            for i in range(j + 1):
                c = w @ V[i]; Hh[i, j] += c; w -= c * V[i]
        Hh[j + 1, j] = np.linalg.norm(w)
        if Hh[j + 1, j] > 0:
            V[j + 1] = w / Hh[j + 1, j]
        e1 = np.zeros(j + 2); e1[0] = beta
        y = np.linalg.lstsq(Hh[:j + 2, :j + 1], e1, rcond=None)[0]
        hist.append(np.linalg.norm(e1 - Hh[:j + 2, :j + 1] @ y) / beta)
        if hist[-1] <= rtol:
            break
    return Z[:len(y)].T @ y, np.array(hist)


# ------------------------------------------------------------------ beds
def bed_zigzag(nx, Lx, amp):
    """Roughness the coarse grid cannot see: +amp at the even (coarse) vertices, -amp at the odd ones."""
    return amp * np.where(np.arange(nx) % 2 == 0, 1.0, -1.0)


def bed_random(Lx, kmax, slope, lam_max=4.0, seed=3, alpha=1.0):
    """A periodic random bed (a function of x) with waves from ``lam_max`` (in H) down to Lx/kmax, amplitudes
    ~ k^-alpha, scaled to an RMS slope ``slope`` sampled on the grid of 2 kmax cells (the finest)."""
    rng = np.random.default_rng(seed)
    k = np.arange(max(int(np.ceil(Lx / lam_max)), 1), kmax + 1)
    a = k ** (-alpha) * rng.standard_normal(k.size); ph = rng.uniform(0, 2 * np.pi, k.size)
    f = lambda x: (a[None, :] * np.cos(2 * np.pi * k[None, :] * np.asarray(x)[:, None] / Lx + ph[None, :])).sum(1)
    xf = np.arange(2 * kmax) * Lx / (2 * kmax)
    s = np.diff(np.r_[f(xf), f(xf[:1])]) / (Lx / (2 * kmax))
    c = slope / np.sqrt(np.mean(s ** 2))
    return lambda x: c * f(x)


def hierarchy(nx, NZ, Lx, bed, H=1.0, **kw):
    surf = np.full(nx, H + bed.mean())
    fine = Level(nx, NZ, Lx, bed, surf, **kw)
    coarse = Level(nx // 2, NZ // 2, Lx, bed[::2], surf[::2], **kw)       # its vertices the fine ones
    return fine, coarse


def report(name, hist):
    def at(t):
        i = np.flatnonzero(hist <= t)
        return "%4d" % i[0] if i.size else "   -"
    k = min(60, hist.size - 1)
    print("    %-26s its to 1e-6/1e-8 %s %s | residual at %d: %.2e, at end (%d) %.2e"
          % (name, at(1e-6), at(1e-8), k, hist[k], hist.size - 1, hist[-1]), flush=True)


class Steps:
    """k FGMRES steps on ``K`` preconditioned by ``M`` (a nonlinear coarse solve, as --mg-coarse-its k)."""

    def __init__(self, K, M, k):
        self.K, self.M, self.k = K, M, k

    def __call__(self, r):
        return fgmres(self.K, self.M, r, rtol=0.0, maxit=self.k)[0]


def levels(nx, NZ, Lx, bed, nlev, H=1.0, **kw):
    """nlev levels, x and z halved each (the coarsest NZ / 2^(nlev-1) layers), vertices the finest's."""
    surf = np.full(nx, H + bed.mean())
    out = []
    for k in range(nlev):
        s = 2 ** k
        out.append(Level(nx // s, max(NZ // s, 1), Lx, bed[::s], surf[::s], **kw))
    return out


def multilevel(levs, bottom="exact", **kw):
    """A V-cycle over ``levs`` (finest first): TwoLevel on each pair, the coarsest solved by ``bottom``
    ('exact' or 'prec', the current preconditioner once)."""
    cs = bottom
    for k in range(len(levs) - 2, -1, -1):
        cs = TwoLevel(levs[k], levs[k + 1], coarse_kind=cs, **kw)
    return cs
