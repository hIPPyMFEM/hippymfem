# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""NVIDIA's cuDSS on the monolithic Stokes Jacobian, through nvmath-python's low-level
bindings: an LDL^T factorization of the symmetric indefinite saddle-point matrix on one
GPU, the analysis done once and the values replaced in place for every new Jacobian.

The matrix is scaled symmetrically by its rows' largest entries before it is factorized:
without that the friction and the penalty rows beside the viscous and the pressure rows
leave solutions wrong by several percent.  Solutions are refined against the
double-precision matrix: by a few stationary sweeps with double factors, and with single
ones by flexible GMRES in double precision preconditioned by the single-precision solve
(GMRES-based iterative refinement), which converges where the sweeps stall.  One rank holds
the whole matrix.

Needs ``cupy``, ``nvmath-python`` and ``nvidia-cudss-cu12``.
"""
import time

import numpy as np

from hippymfem.common.linalg import _diag_block
from hippymfem.common.parvector import host_sync

_CUDA_TYPE = {"float64": 1, "float32": 0, "int32": 10, "int64": 24}

_ROW_SOURCE = r'''
extern "C" __global__ void absmax(const IDX* ip, const double* v, double* out, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double m = 0.0;
    for (IDX k = ip[i]; k < ip[i + 1]; ++k) { double a = fabs(v[k]); m = a > m ? a : m; }
    out[i] = m;
}
extern "C" __global__ void scale(const IDX* ip, const int* col, const double* s, double* v, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double si = s[i];
    for (IDX k = ip[i]; k < ip[i + 1]; ++k) v[k] *= si * s[col[k]];
}
'''
_ROW_KERNELS = {}


def _row_kernel(name, index_dtype):
    """A CSR matrix's row maxima of ``|a_ij|`` (``absmax``) and ``a_ij *= s_i s_j`` in place
    (``scale``), a thread a row, for row pointers of ``index_dtype``."""
    import cupy as cp

    key = np.dtype(index_dtype).name
    if key not in _ROW_KERNELS:
        mod = cp.RawModule(code=_ROW_SOURCE.replace("IDX", "int" if key == "int32" else "long long"))
        _ROW_KERNELS[key] = {k: mod.get_function(k) for k in ("absmax", "scale")}
    return _ROW_KERNELS[key][name]


class CuDSSDirect:
    """``factorize(J)`` and ``solve(x, b)`` for the problem's Newton, adjoint and
    incremental systems (``J`` symmetric)."""

    def __init__(self, comm, precision="double", ir_tol=1e-12, ir_max=6, spd=False, refinement="auto",
                 gmres_restart=20, gmres_max=80, config=None, refactor=False, view="full"):
        """``precision``: of the factors ("single" halves their memory; with refinement the
        answers are still double precision).  ``spd``: Cholesky, for a symmetric positive
        definite matrix such as the velocity block.  ``refinement``: "stationary" (at most
        ``ir_max`` sweeps, stopped where the residual stops falling), "gmres" (at most
        ``gmres_max`` iterations of flexible GMRES restarted every ``gmres_restart``), or
        "auto": gmres with single factors, stationary with double ones.  The single factors
        of the adapted 10 km mesh with its shelves left the sweeps stalled and Newton's
        method with them (2026-11-12).  ``config``: cuDSS settings by name, ``{"FACTORIZATION_ALG":
        1}`` (``cudssConfigParam_t`` without its prefix; integers).  ``refactor``: a matrix of the
        pattern already factorized is factorized again by cuDSS's refactorization phase.
        ``view``: the triangle cuDSS reads ("full", "upper" or "lower"; both are given)."""
        import cupy as cp
        from nvmath.bindings import cudss

        if comm.size != 1:
            raise ValueError("cuDSS runs on one rank here")
        self.cp, self.cudss = cp, cudss
        self.precision = precision
        self.low = np.float32 if precision == "single" else np.float64
        self.ir_tol, self.ir_max = float(ir_tol), int(ir_max)
        if refinement == "auto":
            refinement = "gmres" if precision == "single" else "stationary"
        if refinement not in ("stationary", "gmres"):
            raise ValueError("refinement is auto, stationary or gmres")
        self.refinement = refinement
        self.gmres_restart, self.gmres_max = max(int(gmres_restart), 1), int(gmres_max)
        self.spd = bool(spd)
        self.config_extra = dict(config or {})
        self.refactor = bool(refactor)
        if view not in ("full", "upper", "lower"):
            raise ValueError("view is full, upper or lower")
        self.view = view
        self._fresh = True                              # no factorization of this pattern yet
        self.handle = None
        self.sig = None
        self.times = {"analysis": 0.0, "factorize": 0.0, "solve": 0.0, "transfer": 0.0}
        self.counts = {"analysis": 0, "factorize": 0, "solve": 0, "refine": 0, "gmres": 0, "gmres_short": 0}
        self.max_residual = 0.0
        self.memory_estimates = None

    def _csr(self, J):
        blk = _diag_block(J)
        host_sync(blk)
        n = blk.Height()
        indptr = np.asarray(blk.GetIArray())[:n + 1]
        nnz = int(indptr[-1])
        return n, indptr, np.asarray(blk.GetJArray())[:nnz], np.asarray(blk.GetDataArray())[:nnz]

    def _setup(self, n, indptr, indices):
        cp, c = self.cp, self.cudss
        self.free()
        self.n = n
        otype = np.int64 if indptr[-1] >= 2 ** 31 else np.int32
        self.indptr = cp.asarray(indptr.astype(otype))
        self.indices = cp.asarray(indices.astype(np.int32))
        # no array of every entry's row: the scaling is two kernels over the rows (_row_kernel)
        self.vals64 = cp.zeros(int(indptr[-1]), dtype=np.float64)
        self.vals = self.vals64 if self.low is np.float64 else cp.zeros(int(indptr[-1]), dtype=np.float32)
        self.Acsr = None
        self.device = cp.cuda.runtime.getDevice()
        self.handle = c.create()
        self.config = c.config_create()
        # no cudaHostRegister of cuDSS's host buffers: with several ranks on a node the
        # page-locked memory runs out in the analysis
        self._set(c.ConfigParam.USE_CUDA_REGISTER_MEMORY, np.array([0], np.int32))
        for name, value in self.config_extra.items():
            self._set(getattr(c.ConfigParam, name), np.array([int(value)], np.int32))
        self._fresh = True
        self.data = c.data_create(self.handle)
        vt = _CUDA_TYPE[np.dtype(self.low).name]
        self.matrix = c.matrix_create_csr(n, n, int(indptr[-1]), self.indptr.data.ptr, 0, self.indices.data.ptr,
                                          self.vals.data.ptr, _CUDA_TYPE[np.dtype(otype).name], _CUDA_TYPE["int32"],
                                          vt, c.MatrixType.SPD if self.spd else c.MatrixType.SYMMETRIC,
                                          getattr(c.MatrixViewType, self.view.upper()), c.IndexBase.ZERO)
        self.x = cp.zeros(n, dtype=self.low)
        self.b = cp.zeros(n, dtype=self.low)
        self.xmat = c.matrix_create_dn(n, 1, n, self.x.data.ptr, vt, c.Layout.COL_MAJOR)
        self.bmat = c.matrix_create_dn(n, 1, n, self.b.data.ptr, vt, c.Layout.COL_MAJOR)
        self._run(c.Phase.ANALYSIS)
        est = np.zeros(16, dtype=np.int64)
        written = np.zeros(1, dtype=np.uint64)
        try:
            c.data_get(self.handle, self.data, c.DataParam.MEMORY_ESTIMATES, est.ctypes.data, est.nbytes,
                       written.ctypes.data)
            self.memory_estimates = [int(v) for v in est[:5]]
        except Exception:
            pass

    def _set(self, param, array):
        self.cudss.config_set(self.config, param, array.ctypes.data, array.nbytes)

    def _run(self, phase):
        rt = self.cp.cuda.runtime
        try:
            self.cudss.execute(self.handle, phase, self.config, self.data, self.matrix, self.xmat, self.bmat)
        finally:
            rt.setDevice(self.device)
        rt.deviceSynchronize()

    def factorize(self, J):
        if hasattr(J, "host_csr"):                     # fastjac.HostCSR: the arrays as they are
            return self.factorize_csr(*J.host_csr())
        return self.factorize_csr(*self._csr(J))

    def factorize_csr(self, n, indptr, indices, data):
        """The same for a matrix given as host CSR arrays (both triangles of a symmetric one)."""
        cp = self.cp
        sig = (n, int(indptr[-1]), int(indices[::9973].sum()))
        if sig != self.sig:
            t0 = time.perf_counter()
            self._setup(n, indptr, indices)
            self.sig = sig
            self.times["analysis"] += time.perf_counter() - t0
            self.counts["analysis"] += 1
        t0 = time.perf_counter()
        self.vals64.set(np.ascontiguousarray(data, dtype=np.float64))
        import cupyx.scipy.sparse as csp

        # S J S with S = diag(1 / sqrt(max_j |J_ij|)): rows of very different size (the
        # friction and the penalty against the viscous terms, the pressure rows) are what
        # makes the pivots small.  In place, a thread a row: the expressions with an array of
        # the entries' rows made three temporaries of the entries' size (19 GB at 5 km)
        rowmax = cp.zeros(n, dtype=np.float64)
        grid, block = ((n + 255) // 256,), (256,)
        _row_kernel("absmax", self.indptr.dtype)(grid, block, (self.indptr, self.vals64, rowmax, np.int64(n)))
        self.s = 1.0 / cp.sqrt(cp.maximum(rowmax, 1e-300))
        _row_kernel("scale", self.indptr.dtype)(grid, block, (self.indptr, self.indices, self.s, self.vals64,
                                                               np.int64(n)))
        if self.vals is not self.vals64:
            self.vals[...] = self.vals64
        self.Ascaled = csp.csr_matrix((self.vals64, self.indices, self.indptr), shape=(n, n))
        # hypre's rows hold their diagonal first: not sorted, but free of duplicates, and
        # cuSPARSE's products do not need sorted rows (tools/spmv_unsorted_check.py).
        # Declared canonical, the matrix is not sorted into a copy at its first product
        # (at 5 km 0.86 billion entries: 20 GB of temporaries, and a copy kept)
        self.Ascaled.has_canonical_format = True
        cp.get_default_memory_pool().free_all_blocks()
        self.times["transfer"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        again = self.refactor and not self._fresh
        self._run(self.cudss.Phase.REFACTORIZATION if again else self.cudss.Phase.FACTORIZATION)
        self._fresh = False
        self.times["factorize"] += time.perf_counter() - t0
        self.counts["factorize"] += 1
        return self

    def _lowsolve(self, r):
        s = float(self.cp.linalg.norm(r)) or 1.0
        self.b[...] = (r / s).astype(self.low)
        self._run(self.cudss.Phase.SOLVE)
        return self.x.astype(np.float64) * s

    def _gmres_refine(self, rs, nrs, tol):
        """``A^{-1} rs`` for the scaled matrix ``A``: restarted flexible GMRES in double
        precision whose (right) preconditioner is the solve with the low-precision factors,
        GMRES-based iterative refinement (Carson and Higham, SIAM J. Sci. Comput. 40, 2018).
        It starts from one low-precision solve, as the sweeps do, and ends at the relative
        residual ``tol`` (``nrs`` is the norm of ``rs``), at ``gmres_max`` iterations, or
        where a restart's cycle no longer lowers the residual.  Returns the solution and the
        norm of its true residual."""
        from scipy.linalg import solve_triangular

        cp, A = self.cp, self.Ascaled
        ys = self._lowsolve(rs)
        r = rs - A @ ys
        beta = float(cp.linalg.norm(r))
        its = 0
        while beta > tol * nrs and its < self.gmres_max:
            m = min(self.gmres_restart, self.gmres_max - its)
            V = cp.empty((m + 1, rs.size), dtype=np.float64)
            Z = cp.empty((m, rs.size), dtype=np.float64)
            H = np.zeros((m + 1, m))
            cs, sn, g = np.zeros(m), np.zeros(m), np.zeros(m + 1)
            V[0] = r / beta
            g[0] = beta
            k = 0
            while k < m:
                Z[k] = self._lowsolve(V[k])
                w = A @ Z[k]
                for _ in range(2):                                # classical Gram-Schmidt, twice
                    h = V[:k + 1] @ w
                    w -= h @ V[:k + 1]
                    H[:k + 1, k] += cp.asnumpy(h)
                hn = float(cp.linalg.norm(w))
                H[k + 1, k] = hn
                if hn > 0.0:
                    V[k + 1] = w / hn
                for i in range(k):                                # the earlier rotations, on the new column
                    H[i, k], H[i + 1, k] = (cs[i] * H[i, k] + sn[i] * H[i + 1, k],
                                            -sn[i] * H[i, k] + cs[i] * H[i + 1, k])
                d = float(np.hypot(H[k, k], H[k + 1, k]))
                cs[k], sn[k] = (H[k, k] / d, H[k + 1, k] / d) if d > 0.0 else (1.0, 0.0)
                H[k, k], H[k + 1, k] = d, 0.0
                g[k + 1], g[k] = -sn[k] * g[k], cs[k] * g[k]
                k += 1
                its += 1
                self.counts["gmres"] += 1
                if abs(g[k]) <= tol * nrs or hn == 0.0:
                    break
            c = solve_triangular(H[:k, :k], g[:k], lower=False, check_finite=False)
            y2 = ys + cp.asarray(c) @ Z[:k]
            r2 = rs - A @ y2
            b2 = float(cp.linalg.norm(r2))
            if not b2 < beta:                                     # rounding's floor: keep the better one
                break
            ys, r, beta = y2, r2, b2
        if beta > tol * nrs:
            self.counts["gmres_short"] += 1
        return ys, beta

    #: the refinement's tolerance for the solves of a Hessian action (``solve_incremental``):
    #: the default 1e-12 is at the floor of what refinement reaches, and getting there
    #: costs 3.5 more triangular solves a solve on average; one is enough for 1e-9
    ir_tol_incremental = 1e-9

    def solve_incremental(self, x, b):
        return self.solve(x, b, ir_tol=self.ir_tol_incremental)

    def solve(self, x, b, ir_tol=None):
        cp = self.cp
        ir_tol = self.ir_tol if ir_tol is None else ir_tol
        t0 = time.perf_counter()
        rs = cp.asarray(np.asarray(b.array, dtype=np.float64)) * self.s
        nrs = float(cp.linalg.norm(rs)) or 1.0
        if self.refinement == "gmres":
            ys, nr = self._gmres_refine(rs, nrs, ir_tol)
        else:
            ys = self._lowsolve(rs)
            rr = rs - self.Ascaled @ ys
            for _ in range(self.ir_max):
                if float(cp.linalg.norm(rr)) <= ir_tol * nrs:
                    break
                ys2 = ys + self._lowsolve(rr)
                rr2 = rs - self.Ascaled @ ys2
                self.counts["refine"] += 1
                if float(cp.linalg.norm(rr2)) >= float(cp.linalg.norm(rr)):
                    break
                ys, rr = ys2, rr2
            nr = float(cp.linalg.norm(rr))
        # the residual of the system factorized (the scaled one): no unscaled copy is kept
        self.last_residual = nr / nrs
        self.max_residual = max(self.max_residual, self.last_residual)
        x.array[:] = cp.asnumpy(ys * self.s)
        self.times["solve"] += time.perf_counter() - t0
        self.counts["solve"] += 1
        return x

    def solve_many(self, B, refine=1):
        """``A^{-1} B`` for a block of right-hand sides (a CuPy array ``(n, k)``), in one
        solve phase per sweep of refinement: much faster than ``k`` single solves."""
        cp, c = self.cp, self.cudss
        k = B.shape[1]
        if getattr(self, "_k", None) != k:
            for name in ("_xm", "_bm"):
                if getattr(self, name, None) is not None:
                    c.matrix_destroy(getattr(self, name))
            vt = _CUDA_TYPE[np.dtype(self.low).name]
            self._X = cp.zeros((self.n, k), dtype=self.low, order="F")
            self._B = cp.zeros((self.n, k), dtype=self.low, order="F")
            self._xm = c.matrix_create_dn(self.n, k, self.n, self._X.data.ptr, vt, c.Layout.COL_MAJOR)
            self._bm = c.matrix_create_dn(self.n, k, self.n, self._B.data.ptr, vt, c.Layout.COL_MAJOR)
            self._k = k

        def low(R):
            sc = cp.maximum(cp.linalg.norm(R, axis=0), 1e-300)
            self._B[...] = (R / sc).astype(self.low)
            try:
                c.execute(self.handle, c.Phase.SOLVE, self.config, self.data, self.matrix, self._xm, self._bm)
            finally:
                cp.cuda.runtime.setDevice(self.device)
            cp.cuda.runtime.deviceSynchronize()
            return self._X.astype(np.float64) * sc
        t0 = time.perf_counter()
        Bs = B * self.s[:, None]
        Ys = low(Bs)
        for _ in range(refine):
            Ys = Ys + low(Bs - self.Ascaled @ Ys)
        Y = Ys * self.s[:, None]
        self.times["solve"] += time.perf_counter() - t0
        self.counts["solve"] += k
        return Y

    def inertia(self):
        """The numbers of positive and of negative pivots of the factorization of a
        symmetric matrix (the signs of its eigenvalues), or ``None`` where cuDSS does not
        say."""
        if self.spd or self.handle is None:
            return None
        buf = np.zeros(2, dtype=np.int32)                        # the size cuDSS asks for
        written = np.zeros(1, dtype=np.uint64)
        try:
            self.cudss.data_get(self.handle, self.data, self.cudss.DataParam.INERTIA, buf.ctypes.data, buf.nbytes,
                                written.ctypes.data)
        except Exception:                                        # noqa: BLE001
            return None
        return int(buf[0]), int(buf[1])

    def free(self):
        if self.handle is None:
            return
        c = self.cudss
        for m in (self.matrix, self.xmat, self.bmat):
            c.matrix_destroy(m)
        c.data_destroy(self.handle, self.data)
        c.config_destroy(self.config)
        c.destroy(self.handle)
        self.handle = None
        self.sig = None

    def __del__(self):
        try:
            self.free()
        except Exception:                                        # noqa: BLE001
            pass

    def describe(self):
        return {"precision": self.precision, "refinement": self.refinement, "times": dict(self.times),
                "counts": dict(self.counts), "max_refined_residual": self.max_residual,
                "memory_estimates": self.memory_estimates}
