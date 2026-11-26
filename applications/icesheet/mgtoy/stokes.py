"""2D (x-z) Stokes toy of the ice-sheet preconditioner: Taylor-Hood Q2-Q1 on a slab of thickness H,
periodic in x, friction beta and w = 0 at the bed, free top, a = int 2 eta eps(u):eps(v).

Preconditioners (right, FGMRES-free: full GMRES to 1e-8 from a random right-hand side):
  current : block lower triangular; velocity = lines + depth-constant collapse + lines; pressure =
            S_D = B D^-1 B^T on patches of 3 pressure columns (restricted additive Schwarz)
  exactA  : same pressure part, exact velocity solve            (is the Schur part h-independent?)
  hierA   : velocity by the horizontal-coarsening V-cycle, pressure as current
  mono    : coupled V-cycle (velocity and pressure coarsened horizontally, Galerkin), smoother =
            the current block preconditioner without its collapse, coarsest level solved exactly
and the eigenvalue range of S_D^-1 S (exact S = B A^-1 B^T).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla

H, ETA, NZ, L = 1.0, 1.0, 4, 64.0
G = np.polynomial.legendre.leggauss(4)
GS, GW = (G[0] + 1) / 2, G[1] / 2


def basis(deg, s, d):
    if deg == 1:
        return np.array([1 - s, s]) if d == 0 else np.array([-np.ones_like(s), np.ones_like(s)])
    if d == 0:
        return np.array([2 * (s - .5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - .5)])
    return np.array([4 * s - 3, -8 * s + 4, 4 * s - 1])


def mat1d(ne, h, di_deg, dj_deg, di, dj, periodic):
    ni = di_deg * ne + (0 if periodic else 1)
    nj = dj_deg * ne + (0 if periodic else 1)
    bi = basis(di_deg, GS, di) / h ** di
    bj = basis(dj_deg, GS, dj) / h ** dj
    loc = np.einsum("aq,bq,q->ab", bi, bj, GW * h)
    rows, cols, vals = [], [], []
    for e in range(ne):
        I = [(di_deg * e + a) % ni if periodic else di_deg * e + a for a in range(di_deg + 1)]
        J = [(dj_deg * e + b) % nj if periodic else dj_deg * e + b for b in range(dj_deg + 1)]
        for a in range(di_deg + 1):
            for b in range(dj_deg + 1):
                rows.append(I[a]); cols.append(J[b]); vals.append(loc[a, b])
    return sp.csr_matrix((vals, (rows, cols)), shape=(ni, nj))


def interp_x(nxc, deg):
    """periodic prolongation of degree-deg Lagrange functions from nxc elements of width 2h to 2 nxc of width h"""
    nf, nc = deg * 2 * nxc, deg * nxc
    rows, cols, vals = [], [], []
    for j in range(nf):
        xf = j / deg / 2.0                         # in coarse element widths
        e = int(np.floor(xf + 1e-12)) % nxc
        s = xf - np.floor(xf + 1e-12)
        w = basis(deg, np.array([s]), 0)[:, 0]
        for a in range(deg + 1):
            if abs(w[a]) > 1e-14:
                rows.append(j); cols.append((deg * e + a) % nc); vals.append(w[a])
    return sp.csr_matrix((vals, (rows, cols)), shape=(nf, nc))


class Problem:
    def __init__(self, nx, beta):
        hx, hz = L / nx, H / NZ
        self.nx, self.nZ, self.nzp = nx, 2 * NZ + 1, NZ + 1
        Kx, Mx = mat1d(nx, hx, 2, 2, 1, 1, True), mat1d(nx, hx, 2, 2, 0, 0, True)
        Kz, Mz = mat1d(NZ, hz, 2, 2, 1, 1, False), mat1d(NZ, hz, 2, 2, 0, 0, False)
        Gx01, Gz10 = mat1d(nx, hx, 2, 2, 0, 1, True), mat1d(NZ, hz, 2, 2, 1, 0, False)
        E = sp.csr_matrix(([1.0], ([0], [0])), shape=(self.nZ, self.nZ))
        Auu = 2 * ETA * sp.kron(Kx, Mz) + ETA * sp.kron(Mx, Kz) + beta * sp.kron(Mx, E)
        Aww = ETA * sp.kron(Kx, Mz) + 2 * ETA * sp.kron(Mx, Kz)
        Auw = ETA * sp.kron(Gx01, Gz10)
        Bu = -sp.kron(mat1d(nx, hx, 1, 2, 0, 1, True), mat1d(NZ, hz, 1, 2, 0, 0, False))
        Bw = -sp.kron(mat1d(nx, hx, 1, 2, 0, 0, True), mat1d(NZ, hz, 1, 2, 0, 1, False))
        # w = 0 at the bed: drop the w dofs at iz = 0
        nxq = 2 * nx
        Auu, Aww, Auw, Bu, Bw = (m.tocsr() for m in (Auu, Aww, Auw, Bu, Bw))
        keep = np.array([ix * self.nZ + iz for ix in range(nxq) for iz in range(1, self.nZ)])
        Aww, Auw, Bw = Aww[keep][:, keep], Auw[:, keep], Bw[:, keep]
        self.nu, self.nw = nxq * self.nZ, len(keep)
        self.A = sp.bmat([[Auu, Auw], [Auw.T, Aww]]).tocsr()
        self.B = sp.bmat([[Bu, Bw]]).tocsr()
        self.n, self.m = self.A.shape[0], self.B.shape[0]
        # lines: u (all levels) and w (levels above the bed) of each Q2 x-node
        self.lines = [np.r_[ix * self.nZ + np.arange(self.nZ), self.nu + ix * (self.nZ - 1) + np.arange(self.nZ - 1)]
                      for ix in range(nxq)]
        self.pcols = [ix * self.nzp + np.arange(self.nzp) for ix in range(nx)]
        # horizontal prolongations from nx/2 elements (if even)
        self.K = sp.bmat([[self.A, self.B.T], [self.B, None]]).tocsc()


def coarse_of(pb):
    """the Galerkin coarse problem (horizontal coarsening by 2) and its prolongations; an object like Problem"""
    nxc = pb.nx // 2
    Pq = interp_x(nxc, 2)
    Pu = sp.block_diag([sp.kron(Pq, sp.identity(pb.nZ)), sp.kron(Pq, sp.identity(pb.nZ - 1))]).tocsr()
    Pp = sp.kron(interp_x(nxc, 1), sp.identity(pb.nzp)).tocsr()
    c = Problem.__new__(Problem)
    c.nx, c.nZ, c.nzp = nxc, pb.nZ, pb.nzp
    c.A = (Pu.T @ pb.A @ Pu).tocsr(); c.B = (Pp.T @ pb.B @ Pu).tocsr()
    c.nu, c.nw = 2 * nxc * pb.nZ, 2 * nxc * (pb.nZ - 1)
    c.n, c.m = c.A.shape[0], c.B.shape[0]
    c.lines = [np.r_[ix * c.nZ + np.arange(c.nZ), c.nu + ix * (c.nZ - 1) + np.arange(c.nZ - 1)] for ix in range(2 * nxc)]
    c.pcols = [ix * c.nzp + np.arange(c.nzp) for ix in range(nxc)]
    c.K = sp.bmat([[c.A, c.B.T], [c.B, None]]).tocsc()
    return c, Pu, Pp


class Smoother:
    """the current preconditioner's local parts: damped line solves, S_D = B D^-1 B^T on 3-column patches"""
    def __init__(self, pb):
        self.pb = pb
        A = pb.A
        self.blocks = [np.linalg.inv(A[l][:, l].toarray()) for l in pb.lines]
        Dinv = sp.lil_matrix((pb.n, pb.n))
        for l, Bi in zip(pb.lines, self.blocks):
            Dinv[np.ix_(l, l)] = Bi
        self.Dinv = Dinv.tocsr()
        lmax = spla.eigs(spla.aslinearoperator(self.Dinv) @ spla.aslinearoperator(A), k=1, which="LR",
                         return_eigenvectors=False)[0].real
        self.w = min(0.6, 1.8 / (1.05 * lmax))
        self.SD = (pb.B @ self.Dinv @ pb.B.T).tocsr()
        nc = len(pb.pcols)
        self.patches = []
        for c in range(nc):
            idx = np.r_[pb.pcols[(c - 1) % nc], pb.pcols[c], pb.pcols[(c + 1) % nc]]
            inv = np.linalg.inv(self.SD[idx][:, idx].toarray())
            mid = slice(pb.nzp, 2 * pb.nzp)
            self.patches.append((idx, pb.pcols[c], inv[mid]))

    def lines(self, r):
        return self.w * (self.Dinv @ r)

    def schur(self, r):
        z = np.zeros_like(r)
        for idx, cen, rows in self.patches:
            z[cen] = rows @ r[idx]
        return z


class TwoLevelA:
    def __init__(self, pb, sm):
        self.pb, self.sm = pb, sm
        P = sp.lil_matrix((pb.n, 2 * len(pb.lines)))
        for i, l in enumerate(pb.lines):
            nz = pb.nZ
            P[l[:nz], 2 * i] = 1.0; P[l[nz:], 2 * i + 1] = 1.0
        self.P = P.tocsr()
        self.Ac = spla.splu((self.P.T @ pb.A @ self.P).tocsc())

    def __call__(self, r):
        A, S = self.pb.A, self.sm
        z = S.lines(r)
        z = z + self.P @ self.Ac.solve(self.P.T @ (r - A @ z))
        return z + S.lines(r - A @ z)


class HierA:
    def __init__(self, pb, sm, stop=4.0):
        self.levels = []
        while L / (2 * pb.nx) < stop * H and pb.nx >= 8:
            c, Pu, Pp = coarse_of(pb)
            self.levels.append((pb, sm, Pu))
            pb, sm = c, Smoother(c)
        self.coarse = TwoLevelA(pb, sm)

    def cycle(self, r, k=0):
        if k == len(self.levels):
            return self.coarse(r)
        pb, sm, Pu = self.levels[k]
        z = sm.lines(r)
        z = z + Pu @ self.cycle(Pu.T @ (r - pb.A @ z), k + 1)
        return z + sm.lines(r - pb.A @ z)

    def __call__(self, r):
        return self.cycle(r)


def block_prec(pb, sm, Ainv):
    def apply(r):
        zu = Ainv(r[:pb.n])
        zp = -sm.schur(r[pb.n:] - pb.B @ zu)
        return np.r_[zu, zp]
    return apply


class Mono:
    """coupled V(1,1): smoother x <- x + Q^-1 (b - K x), Q^-1 = lines + S_D patches (no collapse)"""
    def __init__(self, pb, sm, stop=4.0):
        self.levels = []
        while L / (2 * pb.nx) < stop * H and pb.nx >= 8:
            c, Pu, Pp = coarse_of(pb)
            self.levels.append((pb, sm, sp.block_diag([Pu, Pp]).tocsr()))
            pb, sm = c, Smoother(c)
        self.coarse = spla.splu(pb.K)

    def smooth(self, pb, sm, r):
        zu = sm.lines(r[:pb.n])
        zp = -sm.schur(r[pb.n:] - pb.B @ zu)
        return np.r_[zu, zp]

    def cycle(self, r, k=0):
        if k == len(self.levels):
            return self.coarse.solve(r)
        pb, sm, P = self.levels[k]
        z = self.smooth(pb, sm, r)
        z = z + P @ self.cycle(P.T @ (r - pb.K @ z), k + 1)
        return z + self.smooth(pb, sm, r - pb.K @ z)

    def __call__(self, r):
        return self.cycle(r)


def gmres_its(K, M, b, rtol=1e-8, maxit=400):
    """full GMRES, right preconditioned; iterations to rtol"""
    n = b.size
    V = np.zeros((maxit + 1, n)); Hh = np.zeros((maxit + 1, maxit))
    beta = np.linalg.norm(b); V[0] = b / beta
    for j in range(maxit):
        w = K @ M(V[j])
        for i in range(j + 1):
            Hh[i, j] = w @ V[i]; w -= Hh[i, j] * V[i]
        for i in range(j + 1):                     # reorthogonalize
            c = w @ V[i]; Hh[i, j] += c; w -= c * V[i]
        Hh[j + 1, j] = np.linalg.norm(w)
        if Hh[j + 1, j] > 0:
            V[j + 1] = w / Hh[j + 1, j]
        e1 = np.zeros(j + 2); e1[0] = beta
        y = np.linalg.lstsq(Hh[:j + 2, :j + 1], e1, rcond=None)[0]
        res = np.linalg.norm(e1 - Hh[:j + 2, :j + 1] @ y)
        if res <= rtol * beta:
            return j + 1
    return maxit


if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(1)
    beta = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print("2D Stokes slab, Q2-Q1, %d elements through the depth, period %g H, beta %g; GMRES its to 1e-8" % (NZ, L, beta))
    print("%6s %6s | %7s %7s %7s %7s | %s" % ("h/H", "unkn", "current", "exactA", "hierA", "mono", "eig(S_D^-1 S): min max"))
    for hH in (4, 2, 1, 0.5, 0.25, 0.125):
        nx = int(round(L / (2 * hH)))                # node spacing h = element width / 2
        pb = Problem(nx, beta)
        sm = Smoother(pb)
        b = rng.standard_normal(pb.n + pb.m)
        lu = spla.splu(pb.A.tocsc())
        cur = gmres_its(pb.K, block_prec(pb, sm, TwoLevelA(pb, sm)), b)
        exa = gmres_its(pb.K, block_prec(pb, sm, lu.solve), b)
        hie = gmres_its(pb.K, block_prec(pb, sm, HierA(pb, sm)), b)
        mon = gmres_its(pb.K, Mono(pb, sm), b)
        ev = ""
        if pb.m <= 2600:
            S = pb.B @ lu.solve(pb.B.T.toarray())
            lam = sla.eigh(0.5 * (S + S.T), sm.SD.toarray(), eigvals_only=True)
            ev = "%.3g %.3g" % (lam.min(), lam.max())
        print("%6g %6d | %7d %7d %7d %7d | %s" % (hH, pb.n + pb.m, cur, exa, hie, mon, ev), flush=True)
