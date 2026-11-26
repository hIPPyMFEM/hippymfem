"""Variants of the coupled V-cycle of stokes.py: which smoother makes it h-independent?
  monoL   : as stokes.Mono (block lower triangular: damped lines, then S_D patches), V(1,1)
  monoBS  : Braess-Sarazin type: C = D / w with w = 1/lmax(D^-1 A), S_C = B C^-1 B^T on patches,
            dp = S_C^-1 (B C^-1 r_u - r_p), du = C^-1 (r_u - B^T dp)
  monoBS2 : the same, V(2,2)
  hierBS  : block lower triangular preconditioner, velocity by HierA, pressure by S_D patches  (= hierA)
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import stokes as T


class MonoBS(T.Mono):
    def __init__(self, pb, sm, stop=4.0, nu=1, kind="bs"):
        super().__init__(pb, sm, stop)
        self.nu, self.kind = nu, kind
        self.w = {}

    def smooth(self, pb, sm, r):
        if self.kind == "lower":
            return super().smooth(pb, sm, r)
        if id(sm) not in self.w:
            lmax = spla.eigs(spla.aslinearoperator(sm.Dinv) @ spla.aslinearoperator(pb.A), k=1, which="LR",
                             return_eigenvectors=False)[0].real
            self.w[id(sm)] = 1.0 / lmax
        w = self.w[id(sm)]
        ru, rp = r[:pb.n], r[pb.n:]
        Cr = w * (sm.Dinv @ ru)
        dp = sm.schur(pb.B @ Cr - rp) / w              # S_C = w S_D
        du = w * (sm.Dinv @ (ru - pb.B.T @ dp))
        return np.r_[du, dp]

    def cycle(self, r, k=0):
        if k == len(self.levels):
            return self.coarse.solve(r)
        pb, sm, P = self.levels[k]
        z = np.zeros_like(r)
        for _ in range(self.nu):
            z = z + self.smooth(pb, sm, r - pb.K @ z)
        z = z + P @ self.cycle(P.T @ (r - pb.K @ z), k + 1)
        for _ in range(self.nu):
            z = z + self.smooth(pb, sm, r - pb.K @ z)
        return z


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    beta = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print("beta %g; GMRES its to 1e-8 (random rhs)" % beta)
    print("%6s | %6s %6s %7s %7s" % ("h/H", "monoL", "monoBS", "monoBS2", "levels"))
    for hH in (4, 2, 1, 0.5, 0.25, 0.125, 0.0625):
        nx = int(round(T.L / (2 * hH)))
        pb = T.Problem(nx, beta)
        sm = T.Smoother(pb)
        b = rng.standard_normal(pb.n + pb.m)
        ml = MonoBS(pb, sm, kind="lower")
        out = [T.gmres_its(pb.K, ml, b)]
        for nu in (1, 2):
            out.append(T.gmres_its(pb.K, MonoBS(pb, sm, nu=nu), b))
        print("%6g | %6d %6d %7d %7d" % (hH, *out, len(ml.levels) + 1), flush=True)
