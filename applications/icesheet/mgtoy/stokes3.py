"""Does the coupled V(2,2) (Braess-Sarazin-type smoother) stay flat when the elements are kept flat?
python stokes3.py NZ beta hH [hH ...]"""
import sys
import numpy as np
import stokes as T
import stokes2 as T2

T.NZ = int(sys.argv[1])
beta = float(sys.argv[2])
rng = np.random.default_rng(1)
print("NZ %d beta %g" % (T.NZ, beta))
print("%6s %7s | %7s %7s %7s | %s" % ("h/H", "aspect", "current", "monoBS2", "levels", "element width / height"))
for hH in map(float, sys.argv[3:]):
    nx = int(round(T.L / (2 * hH)))
    pb = T.Problem(nx, beta)
    sm = T.Smoother(pb)
    b = rng.standard_normal(pb.n + pb.m)
    cur = T.gmres_its(pb.K, T.block_prec(pb, sm, T.TwoLevelA(pb, sm)), b)
    mg = T2.MonoBS(pb, sm, nu=2)
    its = T.gmres_its(pb.K, mg, b)
    w, h = T.L / nx, T.H / T.NZ
    print("%6g %7.2f | %7d %7d %7d" % (hH, w / h, cur, its, len(mg.levels) + 1), flush=True)
