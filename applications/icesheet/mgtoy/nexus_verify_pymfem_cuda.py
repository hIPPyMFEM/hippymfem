"""Checks of the CUDA + mixed-int PyMFEM build (build_pymfem_cuda_mixedint.sh), on one GPU:
64-bit HYPRE_BigInt, MFEM on the CUDA device, a Poisson solve with hypre's BoomerAMG and PCG on the
device, and the same in a process that also runs JAX and CuPy (their CUDA 12 runtime next to the
build's CUDA 13 one)."""
import os
import time
import numpy as np


def jax_cupy(tag):
    import jax
    import jax.numpy as jnp
    import cupy as cp
    a = float(jnp.arange(1000.0).sum())
    b = float(cp.arange(1000.0).sum())
    print("%s: JAX %s on %s -> %.0f; CuPy %s -> %.0f" % (tag, jax.__version__, jax.devices()[0], a, cp.__version__, b),
          flush=True)


jax_cupy("before MFEM")
import mfem
import mfem.par as m
from mpi4py import MPI

print("PyMFEM", mfem.__version__, "from", os.path.dirname(mfem.__file__))
print("sizeof HYPRE_Int", m.sizeof_HYPRE_Int(), "HYPRE_BigInt", m.sizeof_HYPRE_BigInt(), flush=True)
dev = m.Device("cuda")
dev.Print()
if hasattr(m, "Hypre"):
    m.Hypre.Init()


def poisson(n, label):
    mesh = m.Mesh.MakeCartesian2D(n, n, m.Element.QUADRILATERAL, True, 1.0, 1.0)
    pmesh = m.ParMesh(MPI.COMM_WORLD, mesh)
    fec = m.H1_FECollection(2, 2)
    fes = m.ParFiniteElementSpace(pmesh, fec)
    ess = m.intArray()
    bdr = m.intArray([1] * pmesh.bdr_attributes.Max())
    fes.GetEssentialTrueDofs(bdr, ess)
    one = m.ConstantCoefficient(1.0)
    b = m.ParLinearForm(fes)
    b.AddDomainIntegrator(m.DomainLFIntegrator(one))
    b.Assemble()
    x = m.ParGridFunction(fes)
    x.Assign(0.0)
    a = m.ParBilinearForm(fes)
    a.AddDomainIntegrator(m.DiffusionIntegrator(one))
    a.Assemble()
    A = m.HypreParMatrix()
    B, X = m.Vector(), m.Vector()
    a.FormLinearSystem(ess, x, b, A, X, B)
    t0 = time.time()
    amg = m.HypreBoomerAMG(A)
    amg.SetPrintLevel(0)
    pcg = m.HyprePCG(A)
    pcg.SetTol(1e-10)
    pcg.SetMaxIter(300)
    pcg.SetPrintLevel(2)                       # hypre prints the iterations and the final relative residual
    pcg.SetPreconditioner(amg)
    pcg.Mult(B, X)
    dt = time.time() - t0
    R = m.Vector(B.Size())
    A.Mult(X, R)
    R -= B
    rel = R.Norml2() / B.Norml2()
    print("%s: %d unknowns, PCG + BoomerAMG on the device: relative residual %.2e, %.2f s (set-up and solve)"
          % (label, A.GetGlobalNumRows(), rel, dt), flush=True)
    assert rel < 1e-6, "the solve did not converge"  # hypre stops on the preconditioned norm


poisson(512, "first solve")
jax_cupy("after MFEM")
poisson(1024, "second solve")
print("OK", flush=True)
