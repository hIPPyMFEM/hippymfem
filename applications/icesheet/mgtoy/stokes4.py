"""Is the jump of the coupled V(2,2) at square elements (NZ 4, h/H 0.125) the pressure patches?
Smoother's S_C solved exactly (sparse LU of S_D) instead of on 3-column patches; and 5-column patches.
python stokes4.py NZ beta hH ..."""
import sys
import numpy as np
import scipy.sparse.linalg as spla
import stokes as T
import stokes2 as T2

T.NZ = int(sys.argv[1])
beta = float(sys.argv[2])
mode = sys.argv[3]                    # exact | wide
rng = np.random.default_rng(1)

orig_init = T.Smoother.__init__


def init(self, pb):
    orig_init(self, pb)
    if mode == "exact":
        lu = spla.splu(self.SD.tocsc())
        self.schur = lambda r: lu.solve(r)
    elif mode == "wide":
        nc = len(pb.pcols)
        self.patches = []
        for c in range(nc):
            idx = np.r_[tuple(pb.pcols[(c + d) % nc] for d in (-2, -1, 0, 1, 2))]
            inv = np.linalg.inv(self.SD[idx][:, idx].toarray())
            mid = slice(2 * pb.nzp, 3 * pb.nzp)
            self.patches.append((idx, pb.pcols[c], inv[mid]))


T.Smoother.__init__ = init
print("NZ %d beta %g pressure %s" % (T.NZ, beta, mode))
for hH in map(float, sys.argv[4:]):
    nx = int(round(T.L / (2 * hH)))
    pb = T.Problem(nx, beta)
    sm = T.Smoother(pb)
    b = rng.standard_normal(pb.n + pb.m)
    mg = T2.MonoBS(pb, sm, nu=2)
    print("%6g | monoBS2 %4d  (exactA with this pressure part: %4d)" % (
        hH, T.gmres_its(pb.K, mg, b), T.gmres_its(pb.K, T.block_prec(pb, sm, spla.splu(pb.A.tocsc()).solve), b)), flush=True)
