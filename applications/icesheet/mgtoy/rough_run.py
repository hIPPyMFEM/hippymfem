"""Cases for rough.py.  python rough_run.py BED BETA NX... [--methods m1,m2] [--rhs range|random]
BED: flat | rand<slope> (band-limited random, RMS slope on the 128-cell grid) | zig<amp> (coarse-invisible zigzag)
methods: current, smooth (no 3D coarse level), exact (rediscretized coarse, exact solve), galerkin, prec (the
coarse level's current preconditioner once, as production), and with a suffix the transfer: _none, _taper<k>,
_smooth, _lf (line fix)."""
import sys
import numpy as np
import scipy.sparse.linalg as spla
import rough as R

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
bed_s, beta = args[0], float(args[1])
nxs = [int(v) for v in args[2:]]
methods = opts.get("methods", "current,smooth,exact,galerkin,prec").split(",")
rhs = opts.get("rhs", "range")
NZ, LX = int(opts.get("nz", 4)), float(opts.get("lx", 32.0))
scale, inner = float(opts.get("scale", 0.7)), int(opts.get("inner", 3))
maxit = int(opts.get("maxit", 150))
if bed_s.startswith("rand"):
    bf = R.bed_random(LX, 64, float(bed_s[4:]))
elif bed_s.startswith("zig"):
    bf = None
print("bed %s, beta %g, %d fine layers, Lx %g H, rhs %s, scale %g, inner %d" % (bed_s, beta, NZ, LX, rhs, scale, inner))
for nx in nxs:
    if bed_s == "flat":
        bed = np.zeros(nx)
    elif bed_s.startswith("rand"):
        bed = bf(np.arange(nx) * LX / nx)
    else:
        bed = R.bed_zigzag(nx, LX, float(bed_s[3:]))
    f, c = R.hierarchy(nx, NZ, LX, bed, beta=beta)
    xs = spla.splu(f.K.tocsc()).solve(f.F)
    b = f.K @ xs if rhs == "range" else np.random.default_rng(1).standard_normal(f.n)
    print("  nx %d (h/H %.3g), %d unknowns, max bed slope %.2f (coarse %.2f)" % (nx, LX / nx / 2, f.n, f.max_slope, c.max_slope), flush=True)
    sm = None
    for m in methods:
        base, _, suf = m.partition("_")
        kw = dict(scale=scale, inner=inner)
        if suf == "none":
            kw["mode"] = "none"
        elif suf.startswith("taper"):
            kw.update(mode="taper", taper=int(suf[5:]))
        elif suf == "smooth":
            kw["mode"] = "smooth"
        elif suf == "lf":
            kw["line_fix"] = True
        if base == "current":
            M = R.Current(f)
        else:
            M = R.TwoLevel(f, c, coarse_kind={"smooth": "none"}.get(base, base), **kw)
        x, hist = R.fgmres(f.K, M, b, maxit=maxit)
        e = ""
        if rhs == "range":
            e = " | error/|x*| %.1e" % (np.linalg.norm(x - xs) / np.linalg.norm(xs))
        R.report(m, hist)
        if e:
            print("      " + e.strip(" |"), flush=True)
