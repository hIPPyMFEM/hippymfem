"""Toy model of the velocity block on a slab: does the line + depth-collapse two-level method lose
its efficiency once the horizontal node spacing h falls below the ice thickness H, and does a
horizontal-coarsening hierarchy (lines smoothed on every level, collapse only on the coarsest) fix it?

  a(u,v) = int 4 eta u_x v_x + eta u_z v_z  +  beta int_bed u v        (x periodic, top free)

Q1 elements, lines of nodes contiguous.  PCG to 1e-8 from a random right-hand side.
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla

H, ETA, CX, NZ, L = 1.0, 1.0, 4.0, 8, 128.0


def periodic(n, h):
    e = np.ones(n)
    K = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1], format="lil") / h
    M = sp.diags([e[:-1], 4 * e, e[:-1]], [-1, 0, 1], format="lil") * h / 6
    K[0, n - 1] = K[n - 1, 0] = -1 / h
    M[0, n - 1] = M[n - 1, 0] = h / 6
    return K.tocsr(), M.tocsr()


def interval(n, h):
    e = np.ones(n + 1)
    d = 2 * e; d[0] = d[-1] = 1
    K = sp.diags([-e[:-1], d, -e[:-1]], [-1, 0, 1]) / h
    d = 4 * e; d[0] = d[-1] = 2
    M = sp.diags([e[:-1], d, e[:-1]], [-1, 0, 1]) * h / 6
    return K.tocsr(), M.tocsr()


def operator(nx, beta):
    Kx, Mx = periodic(nx, L / nx)
    Kz, Mz = interval(NZ, H / NZ)
    E = sp.csr_matrix(([1.0], ([0], [0])), shape=(NZ + 1, NZ + 1))
    return (CX * ETA * sp.kron(Kx, Mz) + ETA * sp.kron(Mx, Kz) + beta * sp.kron(Mx, E)).tocsr()


class Lines:
    """Block Jacobi over the vertical lines (each line's principal submatrix, solved exactly)."""
    def __init__(self, A, nl):
        self.nl, self.n = nl, A.shape[0] // nl
        A = A.tocsr()
        blocks = np.empty((self.n, nl, nl))
        for i in range(self.n):
            s = slice(i * nl, (i + 1) * nl)
            blocks[i] = A[s, s].toarray()
        self.inv = np.linalg.inv(blocks)
        # damping as matrixfree.ColumnStokes: min(0.6, 1.8 / (1.05 lmax(D^-1 A)))
        Dh = sp.block_diag([sla.sqrtm(np.linalg.inv(b)).real for b in blocks[:1]] * self.n)
        lmax = spla.eigsh(Dh @ A @ Dh, k=1, which="LA", return_eigenvectors=False)[0]
        self.w = min(0.6, 1.8 / (1.05 * lmax))

    def __call__(self, r):
        return self.w * np.einsum("lij,lj->li", self.inv, r.reshape(self.n, self.nl)).ravel()


def interp(nc):
    """periodic linear interpolation from nc to 2 nc nodes"""
    rows, cols, vals = [], [], []
    for i in range(nc):
        rows += [2 * i, 2 * i + 1, 2 * i + 1]; cols += [i, i, (i + 1) % nc]; vals += [1, 0.5, 0.5]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * nc, nc))


class TwoLevel:
    """lines, depth-constant coarse correction (exact), lines: the current preconditioner's velocity block"""
    def __init__(self, A, nl):
        self.A, self.S = A, Lines(A, nl)
        n = A.shape[0] // nl
        self.P = sp.kron(sp.identity(n), np.ones((nl, 1))).tocsr()
        self.Ac = spla.splu((self.P.T @ A @ self.P).tocsc())

    def __call__(self, r):
        z = self.S(r)
        z = z + self.P @ self.Ac.solve(self.P.T @ (r - self.A @ z))
        return z + self.S(r - self.A @ z)


class Hierarchy:
    """V(1,1) with line smoothing on every level, horizontal coarsening by 2 while the node spacing is
    below `stop` x H, then the two-level method (lines + collapse) on the coarsest level"""
    def __init__(self, A, nl, nx, stop):
        self.levels = []
        h = L / nx
        while h < stop * H and nx >= 16:
            P = sp.kron(interp(nx // 2), sp.identity(nl)).tocsr()
            self.levels.append((A, Lines(A, nl), P))
            A = (P.T @ A @ P).tocsr(); nx //= 2; h *= 2
        self.coarse = TwoLevel(A, nl)
        self.nlev = len(self.levels) + 1

    def cycle(self, r, k=0):
        if k == len(self.levels):
            return self.coarse(r)
        A, S, P = self.levels[k]
        z = S(r)
        z = z + P @ self.cycle(P.T @ (r - A @ z), k + 1)
        return z + S(r - A @ z)

    def __call__(self, r):
        return self.cycle(r)


def pcg(A, M, b, rtol=1e-8, maxit=2000):
    x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = r @ z; b0 = np.linalg.norm(b)
    for it in range(1, maxit + 1):
        q = A @ p; a = rz / (p @ q); x += a * p; r -= a * q
        if np.linalg.norm(r) <= rtol * b0:
            return it
        z = M(r); rz1 = r @ z; p = z + (rz1 / rz) * p; rz = rz1
    return maxit


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    nl = NZ + 1
    print("PCG iterations to 1e-8; slab of thickness H = 1, %d elements through the depth, period %g H" % (NZ, L))
    print("%8s %6s | %s" % ("beta", "h/H", "two-level (lines + collapse) | hierarchy (levels)"))
    for beta in (1e-3, 1.0, 1e3):
        for hH in (8, 4, 2, 1, 0.5, 0.25, 0.125):
            nx = int(round(L / hH))
            A = operator(nx, beta)
            b = rng.standard_normal(A.shape[0])
            it0 = pcg(A, TwoLevel(A, nl), b)
            Hm = Hierarchy(A, nl, nx, stop=4.0)
            it1 = pcg(A, Hm, b)
            print("%8g %6g | %5d | %5d (%d)" % (beta, hH, it0, it1, Hm.nlev), flush=True)
