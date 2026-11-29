"""matrixfree.fast_Bt's product on one card: (x^T B_e)^T, as now, against B_e^T x, as before (whose matmul copied
B_e^T whole), at a 1 km rank's size (1,692,160 elements, B_e float32 8 x 81 an element).  Prints the largest
difference, the time of a product and CuPy's pool after one."""
import time

import cupy as cp

ne = 1_692_160
rng = cp.random.default_rng(0)
Be = rng.standard_normal((ne, 8, 81), dtype=cp.float32)
pool = cp.get_default_memory_pool()
print("B_e %.2f GB" % (Be.nbytes / 1e9), flush=True)
for tail in [(), (4,)]:
    xe = rng.standard_normal((ne, 8) + tail, dtype=cp.float32)

    def old():
        return cp.matmul(Be.transpose(0, 2, 1), xe.reshape(xe.shape[:2] + (-1,))).reshape(
            xe.shape[:1] + (-1,) + tail).astype(cp.float64)

    def new():
        return cp.matmul(xe.reshape(xe.shape[:2] + (-1,)).transpose(0, 2, 1), Be).transpose(0, 2, 1).reshape(
            xe.shape[:1] + (-1,) + tail).astype(cp.float64, order="C")

    a, b = old(), new()
    rel = float(cp.abs(a - b).max() / cp.abs(a).max())
    shape = b.shape
    del a, b
    out = {}
    for name, f in (("old", old), ("new", new)):
        pool.free_all_blocks()
        base = pool.total_bytes()
        y = f()
        cp.cuda.Device().synchronize()
        grew = (pool.total_bytes() - base) / 1e9
        del y
        t = time.time()
        for _ in range(10):
            f()
        cp.cuda.Device().synchronize()
        out[name] = ((time.time() - t) / 10, grew)
    print("tail %s -> %s: largest difference %.1e of the largest entry; old %.4f s, pool +%.2f GB; new %.4f s, pool +%.2f GB"
          % (tail, shape, rel, out["old"][0], out["old"][1], out["new"][0], out["new"][1]), flush=True)
