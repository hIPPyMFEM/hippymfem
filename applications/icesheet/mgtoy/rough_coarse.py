"""How good must the coarse solve be?  python rough_coarse.py BED BETA NX...  (rough.py; random rhs)
coarse solves: exact; prec (the current preconditioner once, production); fg4/fg10 (FGMRES steps with it);
mg3 (a third level, the coarsest exact); mg3p (a third level, the coarsest by prec once); mg4p (four levels)."""
import sys
import numpy as np
import rough as R

bed_s, beta = sys.argv[1], float(sys.argv[2])
LX, NZ = 32.0, 4
bf = R.bed_random(LX, 64, float(bed_s[4:])) if bed_s.startswith("rand") else None
print("bed %s, beta %g, %d fine layers; random rhs; FGMRES its to 1e-6/1e-8" % (bed_s, beta, NZ))
for nx in map(int, sys.argv[3:]):
    bed = np.zeros(nx) if bf is None else bf(np.arange(nx) * LX / nx)
    L4 = R.levels(nx, NZ, LX, bed, 4 if nx >= 64 else 3, beta=beta)
    b = np.random.default_rng(1).standard_normal(L4[0].n)
    print("  nx %d (h/H %.3g)" % (nx, LX / nx / 2), flush=True)
    cases = [("exact", lambda: R.TwoLevel(L4[0], L4[1], "exact")),
             ("prec", lambda: R.TwoLevel(L4[0], L4[1], "prec")),
             ("fg4", lambda: R.TwoLevel(L4[0], L4[1], R.Steps(L4[1].K, R.Current(L4[1]), 4))),
             ("fg10", lambda: R.TwoLevel(L4[0], L4[1], R.Steps(L4[1].K, R.Current(L4[1]), 10))),
             ("mg3", lambda: R.multilevel(L4[:3], "exact")),
             ("mg3p", lambda: R.multilevel(L4[:3], R.Current(L4[2])))]
    if len(L4) == 4:
        cases.append(("mg4p", lambda: R.multilevel(L4, R.Current(L4[3]))))
    for name, mk in cases:
        x, hist = R.fgmres(L4[0].K, mk(), b, maxit=200)
        R.report(name, hist)
