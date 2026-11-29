"""NumPy in CuPy's place, for runs of the matrix-free solver on CPUs alone (``HM_CPU=1``).

The solver (:class:`matrixfree.ColumnStokes`, :class:`multilevel.TwoLevelStokes`) writes its array code against
CuPy's interface, which NumPy shares for nearly all that the solver uses.  What is CuPy's own is given a meaning on
the host here: the device, its streams and synchronizations, the memory pools and the profiler do nothing; the one
custom kernel the solver runs everywhere, a row-wise dot product, is NumPy's; ``scatter_add`` is ``numpy.add.at``
and the sparse matrices are SciPy's.  Everything else is NumPy's own (``hostcupy.zeros`` is ``numpy.zeros``).

The element kernels are JAX's and run wherever JAX runs (``HIPPYMFEM_DEVICE=cpu``), and hypre runs on the host.
"""
import numpy as np
import scipy.sparse

#: what the solver tests to tell this module from CuPy
IS_HOST = True
sparse = scipy.sparse


class _Device:
    id = 0

    def __init__(self, *args, **kwargs):
        pass

    def synchronize(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Stream:
    ptr = 0

    def synchronize(self):
        pass


class _Pool:
    def free_all_blocks(self):
        pass

    def used_bytes(self):
        return 0

    def total_bytes(self):
        return 0

    def set_limit(self, *args, **kwargs):
        pass


class _Runtime:
    is_hip = False

    @staticmethod
    def memGetInfo():
        return 0, 0


class _Profiler:
    @staticmethod
    def start():
        pass

    @staticmethod
    def stop():
        pass


class _Cuda:
    Device = _Device
    runtime = _Runtime()
    profiler = _Profiler()

    @staticmethod
    def get_current_stream():
        return _Stream()


cuda = _Cuda()
_POOL = _Pool()


def __getattr__(name):
    # everything not defined here is NumPy's (PEP 562)
    return getattr(np, name)


def asnumpy(a, stream=None, out=None, **kwargs):
    if out is not None:
        out[...] = a
        return out
    return np.asarray(a)


def from_dlpack(x):
    return np.from_dlpack(x)


def get_default_memory_pool():
    return _POOL


def get_default_pinned_memory_pool():
    return _POOL


def ReductionKernel(in_params, out_params, map_expr, reduce_expr, post_map_expr, identity, name, **kwargs):
    """The solver's one reduction kernel, the row-wise dot product ``sum(x * y)`` along ``axis``."""
    if (map_expr.replace(" ", ""), reduce_expr.replace(" ", "")) != ("x*y", "a+b"):
        raise NotImplementedError("hostcupy: kernel %s has no host version" % name)

    def rowdot(x, y, axis=None):
        return (x * y).sum(axis=axis)

    return rowdot


def ElementwiseKernel(*args, **kwargs):
    raise NotImplementedError("hostcupy: no custom kernels on the host")


def scatter_add(a, idx, v):
    """``a[idx] += v`` with repeated indices added up (cupyx.scatter_add)."""
    np.add.at(a, idx, v)
