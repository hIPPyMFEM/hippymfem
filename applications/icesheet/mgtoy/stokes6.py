"""Coupled V(2,2), full coarsening (stokes5), with the smoother's Schur complement S_C solved by k
steps of CG preconditioned by additive Schwarz on 5-column patches (instead of one RAS sweep).
python stokes6.py NZ beta k hH ..."""
import sys
import numpy as np
import scipy.sparse.linalg as spla
import stokes as T

ARGS = list(sys.argv)
T.NZ = int(ARGS[1])
sys.argv = [ARGS[0], ARGS[1], ARGS[2], "5"]        # stokes5 reads NZ, beta, width from argv (no hH: runs nothing)
import stokes5 as T5

beta, k = float(ARGS[2]), int(ARGS[3])
orig = T.Smoother.__init__


def init(self, pb, k=None):
    orig(self, pb)                                # stokes5's: RAS patches of 5 columns
    nc = len(pb.pcols)
    asm = []
    for c in range(nc):
        idx = np.r_[tuple(pb.pcols[(c + d) % nc] for d in range(-2, 3))]
        asm.append((idx, np.linalg.inv(self.SD[idx][:, idx].toarray())))
    SD = self.SD

    def prec(r):
        z = np.zeros_like(r)
        for idx, inv in asm:
            z[idx] += inv @ r[idx]
        return z / 5.0

    def schur(r):
        x = np.zeros_like(r); res = r.copy(); z = prec(res); p = z.copy(); rz = res @ z
        for _ in range(KSTEPS):
            q = SD @ p; a = rz / (p @ q); x += a * p; res -= a * q
            z = prec(res); rz1 = res @ z; p = z + (rz1 / rz) * p; rz = rz1
        return x
    self.schur = schur


T.Smoother.__init__ = init
KSTEPS = k
rng = np.random.default_rng(1)
print("NZ %d beta %g, S_C by %d CG steps (additive Schwarz on 5-column patches), full coarsening" % (T.NZ, beta, KSTEPS))
for hH in map(float, ARGS[4:]):
    nx = int(round(T.L / (2 * hH)))
    pb = T.Problem(nx, beta)
    sm = T.Smoother(pb)
    b = rng.standard_normal(pb.n + pb.m)
    mg = T5.MonoFull(pb, sm)
    print("%6g | V(2,2) %4d (FGMRES)" % (hH, T.gmres_its(pb.K, mg, b)), flush=True)
