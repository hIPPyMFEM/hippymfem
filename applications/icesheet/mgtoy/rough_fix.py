"""Fixes for the harmful coarse correction (rough.py, random rhs): fg1/fg2 (FGMRES steps on the coarse level with
its current preconditioner: fg1 = the correction scaled to minimize the coarse residual), mg3p/mg4p (more levels,
the current preconditioner on the coarsest only, fg1 on it: mg4p1).  python rough_fix.py BED BETA NX..."""
import sys
import numpy as np
import rough as R

bed_s, beta = sys.argv[1], float(sys.argv[2])
LX, NZ = 32.0, 4
bf = R.bed_random(LX, 64, float(bed_s[4:])) if bed_s.startswith("rand") else None
print("bed %s, beta %g; random rhs; FGMRES its to 1e-6/1e-8" % (bed_s, beta))
for nx in map(int, sys.argv[3:]):
    bed = np.zeros(nx) if bf is None else bf(np.arange(nx) * LX / nx)
    L4 = R.levels(nx, NZ, LX, bed, 4, beta=beta)
    b = np.random.default_rng(1).standard_normal(L4[0].n)
    print("  nx %d (h/H %.3g)" % (nx, LX / nx / 2), flush=True)
    St = lambda k, lev: R.Steps(L4[lev].K, R.Current(L4[lev]), k)
    cases = [("prec", lambda: R.TwoLevel(L4[0], L4[1], "prec")),
             ("fg1", lambda: R.TwoLevel(L4[0], L4[1], St(1, 1))),
             ("fg2", lambda: R.TwoLevel(L4[0], L4[1], St(2, 1))),
             ("mg3p", lambda: R.multilevel(L4[:3], R.Current(L4[2]))),
             ("mg3p1", lambda: R.multilevel(L4[:3], St(1, 2))),
             ("mg4p", lambda: R.multilevel(L4, R.Current(L4[3]))),
             ("mg4p1", lambda: R.multilevel(L4, St(1, 3)))]
    for name, mk in cases:
        x, hist = R.fgmres(L4[0].K, mk(), b, maxit=200)
        R.report(name, hist)
