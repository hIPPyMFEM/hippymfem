"""Coupled V(2,2) with FULL coarsening (x and z halved per level, as MFEM's refinement hierarchy:
1 km nz 8 <- 2 km nz 4 <- 4 km nz 2 <- 8 km nz 1), horizontal only once one layer is left.
Smoother: Braess-Sarazin type (stokes2.MonoBS), pressure patches of `width` columns.
python stokes5.py NZ beta width hH ..."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import stokes as T
import stokes2 as T2

T.NZ = int(sys.argv[1])
beta = float(sys.argv[2])
width = int(sys.argv[3])
rng = np.random.default_rng(1)


def interp_z(nzc, deg):
    """prolongation of degree-deg Lagrange functions on [0, H] from nzc to 2 nzc elements"""
    nf, nc = deg * 2 * nzc + 1, deg * nzc + 1
    rows, cols, vals = [], [], []
    for j in range(nf):
        zf = j / deg / 2.0
        e = min(int(np.floor(zf + 1e-12)), nzc - 1)
        s = zf - e
        w = T.basis(deg, np.array([s]), 0)[:, 0]
        for a in range(deg + 1):
            if abs(w[a]) > 1e-14:
                rows.append(j); cols.append(deg * e + a); vals.append(w[a])
    return sp.csr_matrix((vals, (rows, cols)), shape=(nf, nc))


def coarse_full(pb):
    nxc = pb.nx // 2
    nz = (pb.nZ - 1) // 2
    zc = nz >= 2
    nzc = nz // 2 if zc else nz
    Pq = T.interp_x(nxc, 2)
    Pz2 = interp_z(nzc, 2) if zc else sp.identity(2 * nz + 1, format="csr")
    Pz1 = interp_z(nzc, 1) if zc else sp.identity(nz + 1, format="csr")
    Pu = sp.block_diag([sp.kron(Pq, Pz2), sp.kron(Pq, Pz2[1:, 1:])]).tocsr()
    Pp = sp.kron(T.interp_x(nxc, 1), Pz1).tocsr()
    c = T.Problem.__new__(T.Problem)
    c.nx, c.nZ, c.nzp = nxc, 2 * nzc + 1, nzc + 1
    c.A = (Pu.T @ pb.A @ Pu).tocsr(); c.B = (Pp.T @ pb.B @ Pu).tocsr()
    c.nu, c.nw = 2 * nxc * c.nZ, 2 * nxc * (c.nZ - 1)
    c.n, c.m = c.A.shape[0], c.B.shape[0]
    c.lines = [np.r_[ix * c.nZ + np.arange(c.nZ), c.nu + ix * (c.nZ - 1) + np.arange(c.nZ - 1)] for ix in range(2 * nxc)]
    c.pcols = [ix * c.nzp + np.arange(c.nzp) for ix in range(nxc)]
    c.K = sp.bmat([[c.A, c.B.T], [c.B, None]]).tocsc()
    return c, Pu, Pp


orig_init = T.Smoother.__init__


def init(self, pb):
    orig_init(self, pb)
    if width == 0:                                   # S_C solved exactly
        lu = spla.splu(self.SD.tocsc())
        self.schur = lambda r: lu.solve(r)
        return
    nc, k = len(pb.pcols), width // 2
    self.patches = []
    for c in range(nc):
        idx = np.r_[tuple(pb.pcols[(c + d) % nc] for d in range(-k, k + 1))]
        inv = np.linalg.inv(self.SD[idx][:, idx].toarray())
        mid = slice(k * pb.nzp, (k + 1) * pb.nzp)
        self.patches.append((idx, pb.pcols[c], inv[mid]))


T.Smoother.__init__ = init


class MonoFull(T2.MonoBS):
    def __init__(self, pb, sm, stop=4.0, nu=2):
        self.levels, self.nu, self.kind, self.w = [], nu, "bs", {}
        self.shape = [(T.L / (2 * pb.nx), (pb.nZ - 1) // 2)]
        while T.L / (2 * pb.nx) < stop * T.H and pb.nx >= 8:
            c, Pu, Pp = coarse_full(pb)
            self.levels.append((pb, sm, sp.block_diag([Pu, Pp]).tocsr()))
            pb, sm = c, T.Smoother(c)
            self.shape.append((T.L / (2 * pb.nx), (pb.nZ - 1) // 2))
        self.coarse = spla.splu(pb.K)


print("NZ %d beta %g, %d-column pressure patches, full coarsening" % (T.NZ, beta, width))
for hH in map(float, sys.argv[4:]):
    nx = int(round(T.L / (2 * hH)))
    pb = T.Problem(nx, beta)
    sm = T.Smoother(pb)
    b = rng.standard_normal(pb.n + pb.m)
    mg = MonoFull(pb, sm)
    its = T.gmres_its(pb.K, mg, b)
    print("%6g | V(2,2) full coarsening %4d | levels (h/H, layers) %s" % (
        hH, its, " ".join("(%g,%d)" % s for s in mg.shape)), flush=True)
