# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
r"""Nonlinear Stokes flow of an ice sheet, and the inverse problem for its basal friction.

The forward problem of Isaac, Petra, Stadler and Ghattas (J. Comput. Phys. 296, 2015):

.. math::

    -\nabla\cdot[\eta(u)(\nabla u + \nabla u^T) - I p] = \rho g,\qquad \nabla\cdot u = 0,
    \qquad \eta(u) = \tfrac12 A^{-1/n}\,\dot\varepsilon_{II}^{(1-n)/(2n)},

traction free on the surface, :math:`u\cdot n = 0` and :math:`T\sigma n + e^{\beta} T u = 0`
on the bed, sea-water pressure below sea level on margins facing the ocean, no slip on
margins on land.  The unknown of the inverse problem is :math:`\beta`, the log of the
basal friction coefficient, a field on the bed.

Written for hIPPyMFEM as one residual density over the slots
``(u, p, m, B, v, q)`` (velocity, pressure, log friction on the 3D mesh, the rate factor
``B = A^{-1/n}``, and the two test functions) plus boundary densities.  The library's
kernels differentiate them into every block: the Newton Jacobian of Glen's law with its
anisotropic fourth-order viscosity tensor, the divergence blocks, the friction's
derivative in the parameter, and the second derivatives of the Hessian.  What
``PDEVariationalProblem`` cannot do, a velocity-pressure pair of two spaces (Taylor-Hood
Q2-Q1), is done here: the blocks are assembled one by one and glued into one parallel
matrix, and this class implements the library's ``PDEProblem`` interface, so
``hm.Model``, ``ReducedSpaceNewtonCG``, the randomized eigensolvers and
``GaussianLRPosterior`` run on it unchanged.

Two departures from the paper, both stated in the README: the velocity-pressure pair is
Taylor-Hood Q2-Q1 on a conforming mesh of columns (the paper: Q_k x P_{k-2}^disc on
adapted octree meshes), and ``u . n = 0`` on the bed is imposed by a penalty (no slip on
land margins likewise), which keeps the Jacobian symmetric: the adjoint and incremental
solves reuse the forward factorization.

The parameter lives on the 2D footprint mesh: bilinear on its cells, or with
``friction_order=2`` biquadratic, which is the trace of the velocity's space on the bed and
the paper's choice (four times the parameters on the same mesh).  A parallel matrix ``P``
copies it onto the bed nodes of the 3D mesh, and its transpose takes gradients back.
"""
import json
import os
import time

import numpy as np
import jax.numpy as jnp
import mfem.par as mfem
from mpi4py import MPI

import hippymfem as hm
from hippymfem.common.linalg import hypre_to_scipy, scipy_to_hypre, take_ownership
from hippymfem.common.parvector import ParVector
from hippymfem.fem.assemble import assemble_matrix, assemble_vector
from hippymfem.fem.csrassemble import assemble_matrix_csr
from hippymfem.fem.boundary import BoundaryKernel, assemble_boundary_vector, get_boundary_batches, nodal_rule
from hippymfem.fem.elementbatch import get_batches
from hippymfem.fem.kernel import QuadratureKernel
from hippymfem.modeling.PDEProblem import PDEProblem
from hippymfem.modeling.variables import ADJOINT, PARAMETER, STATE

import antarctica as an

U, P, M, B, V, Q = range(6)
GLEN = an.GLEN_N
RHO_ICE = 0.91                        # Gt per km^3: a flux in km^3/a times this is in Gt/a
#: a (years): the time step of the buoyancy spring of a shelf's base, rho_w g dt (u . n)(v . n),
#: the water's pressure at the base displaced by dt u . n (Durand et al., J. Geophys. Res. 114,
#: 2009, in a diagnostic solve): it holds the vertical motion of a column that floats, which
#: nothing else holds in the Newton systems' blocks of the columns
SHELF_DT = 1.0


# ------------------------------------------------------------------ densities
def sym(G):
    return 0.5 * (G + G.T)


def volume_density(u, p, m, b, v, q, x, eps2):
    """Momentum and mass, Glen's law; ``eps2`` regularizes the strain-rate invariant."""
    e = sym(u.grad)
    eII = 0.5 * jnp.sum(e * e) + eps2
    eta = 0.5 * b.val * eII ** ((1.0 - GLEN) / (2.0 * GLEN))
    return (2.0 * eta * jnp.sum(e * sym(v.grad)) - p.val * jnp.trace(v.grad)
            - q.val * jnp.trace(u.grad) + an.RHO_G * v.val[2])


def friction(beta, cap=None):
    """The friction coefficient of the sliding law: the paper's ``exp(beta)``, or with a
    ``cap`` the smooth ``1 / (exp(-beta) + 1 / cap)``, which is ``exp(beta)`` far below the
    cap and the cap far above it.  Above the penalty that holds the ice on the bed a
    friction has no meaning (the bed is frozen either way), but an inversion with a weak
    prior walks ``beta`` there (to 43 in 13 Gauss-Newton iterations against the observed
    velocities at 80 km), and coefficients of e^43 beside the others of the Jacobian leave
    the forward solve stalled at a relative residual of 1e-6."""
    if cap is None:
        return jnp.exp(beta)
    return 1.0 / (jnp.exp(-beta) + 1.0 / cap)


def make_base_density(gamma, cap=None):
    """The bed (friction and the penalty on ``u . n``; its normal points down) and the
    land margins (the no-slip penalty; vertical faces) as one density, so that both go
    into the velocity block in one pass."""
    def base(u, p, m, b, v, q, x, n):
        un, vn = jnp.dot(u.val, n), jnp.dot(v.val, n)
        bed = friction(m.val, cap) * jnp.dot(u.val - un * n, v.val - vn * n) + gamma * un * vn
        land = gamma * jnp.dot(u.val, v.val)
        return jnp.where(n[2] < -0.5, bed, land)
    return base


def make_penalty_density(gamma):
    """The penalties of :func:`make_base_density` alone (``u . n`` on the bed, ``u`` on the land
    margins), for a kernel of their own on the rule at the faces' nodes (``penalty="lumped"``)."""
    def penalty(u, p, m, b, v, q, x, n):
        return gamma * jnp.where(n[2] < -0.5, jnp.dot(u.val, n) * jnp.dot(v.val, n), jnp.dot(u.val, v.val))
    return penalty


def make_shelf_density(k_spring=None):
    """The base of a floating shelf: no friction, and the buoyancy spring
    ``rho_w g SHELF_DT (u . n)(v . n)`` (the water's pressure itself is the marine density's,
    a load).  The grounding line is where the bed's faces meet the shelves', on the edges of
    the grid's cells."""
    k_spring = an.RHO_W_G * SHELF_DT if k_spring is None else float(k_spring)

    def shelf(u, p, m, b, v, q, x, n):
        return k_spring * jnp.dot(u.val, n) * jnp.dot(v.val, n)
    return shelf


def make_gl_flux_density(region):
    """``-v . grad(chi)`` in ``region``, with ``chi`` in the slot of the rate factor: for the
    indicator ``chi`` (1 at the nodes of the grounded ice, the grounding line's included; 0 at
    the other nodes of the shelves), ``-int u . grad(chi) dx`` over the shelves' first row of
    cells is the flux of ice across the grounding line, less what crosses the surface and the
    base of that row (an accumulation of a few dm/a against a flux through the ice's thickness)."""
    def dens(u, p, m, b, v, q, x):
        return -jnp.dot(v.val, b.grad) * region_weight(region, x)
    return dens


def marine_density(u, p, m, b, v, q, x, n):
    """Sea water pressure below sea level (x[2] is the elevation, km)."""
    return an.RHO_W_G * jnp.maximum(-x[2], 0.0) * jnp.dot(n, v.val)


#: the margins of the paper's three predictions (its Figure 10): all of them, East
#: Antarctica (here the margins from 30 W to 165 E of longitude, a cut by longitude and not
#: by drainage basin) and the Totten Glacier (the margins within 120 km of its grounding
#: line at 116 E, 67.3 S, which is 2245, -1095 km on the polar stereographic grid)
REGIONS = ("all", "east", "totten")


def region_weight(region, x):
    """1 on the margins of ``region`` and 0 elsewhere, at a point ``x`` (km)."""
    if region == "all":
        return 1.0
    if region == "east":
        lon = jnp.degrees(jnp.arctan2(x[0], x[1]))
        return jnp.where((lon > -30.0) & (lon < 165.0), 1.0, 0.0)
    if region == "totten":
        return jnp.where(jnp.hypot(x[0] - 2245.1, x[1] + 1095.0) < 120.0, 1.0, 0.0)
    raise ValueError("unknown region %r (one of %s)" % (region, ", ".join(REGIONS)))


def pressure_mass_density(u, p, m, b, v, q, x, eps2):
    """``p q / eta(u)``: the viscosity-weighted pressure mass of the Schur complement."""
    e = sym(u.grad)
    eII = 0.5 * jnp.sum(e * e) + eps2
    eta = 0.5 * b.val * eII ** ((1.0 - GLEN) / (2.0 * GLEN))
    return p.val * q.val / eta


def column_partition(columns, nparts):
    """A partition of the footprint's cells into ``nparts`` blocks of nearly equal size, by
    recursive coordinate bisection of the cell centres (the longer extent at the median)."""
    xy = columns.xy[columns.quads].mean(axis=1)
    part = np.zeros(len(xy), dtype=np.int64)

    def split(idx, n, base):
        if n == 1:
            part[idx] = base
            return
        n1 = n // 2
        c = xy[idx]
        ax = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        order = idx[np.argsort(c[:, ax], kind="stable")]
        cut = int(round(len(order) * n1 / n))
        split(order[:cut], n1, base)
        split(order[cut:], n - n1, base + n1)
    split(np.arange(len(xy)), nparts, 0)
    return part


def touches_grounded(g, xy):
    """Whether each point ``(n, 2)`` (km) touches a cell of grounded ice of the grid ``g``:
    inside it, or on its edges (the grounding line's nodes are grounded).  A joint inversion's
    parameter is the friction at these points and the shelves' log stiffness at the others."""
    gr = g.ice & ~getattr(g, "floating", np.zeros_like(g.ice))
    fx, fy = (xy[:, 0] - g.xn[0]) / g.h, (xy[:, 1] - g.yn[0]) / g.h
    out = np.zeros(xy.shape[0], bool)
    for dx in (-1e-6, 1e-6):
        for dy in (-1e-6, 1e-6):
            I, J = np.floor(fx + dx).astype(np.int64), np.floor(fy + dy).astype(np.int64)
            ok = (I >= 0) & (I < g.nx) & (J >= 0) & (J < g.ny)
            out[ok] |= gr[J[ok], I[ok]]
    return out


def parameter_from_run(folder, pb, xy, comm):
    """The parameter of the MAP point of the run in ``folder`` (its ``map.npy``: x, y, value)
    at the points ``xy`` (``(n, 2)``, km) of the parameter of ``pb``: linear between the run's
    nodes, the nearest of them outside.  A joint inversion's ``map.npy`` holds the log friction
    at the nodes that touch a grounded cell of its grid and the shelves' log stiffness at the
    others (``touches_grounded``).  Each is taken from its own nodes onto the nodes of the same
    kind here, so that neither is blended into the other across the grounding line, whose
    place differs from grid to grid; the shelves of a run that did not invert their stiffness
    keep the temperature's (theta 0).  The shelves' stiffness is kept within the 1 and 99 % of
    the run's own: its tails compensate for its grid's grounding line."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    if comm.rank == 0:
        was = json.load(open(os.path.join(folder, "args.json")))
        src = np.load(os.path.join(folder, "map.npy"))
        kind = np.ones(src.shape[0], bool)                   # the friction's nodes
        if was.get("shelf_rheology", "fixed") == "invert":
            kind = touches_grounded(an.load_grid(was["grid"], int(round(2 * was["cell"]))), src[:, :2])
    src, kind = comm.bcast((src, kind) if comm.rank == 0 else None)
    mine = pb.grounded_points(xy) if pb.shelf_rheology else np.ones(xy.shape[0], bool)
    out = np.zeros(xy.shape[0])
    for want in (True, False):
        at, of = np.nonzero(mine == want)[0], kind == want
        if not at.size or not (want or of.any()):
            continue
        if of.sum() < 3:
            raise RuntimeError("the run in %s has too few %s nodes to take this problem's from"
                               % (folder, "friction" if want else "shelf stiffness"))
        v = LinearNDInterpolator(src[of, :2], src[of, 2])(xy[at])
        far = ~np.isfinite(v)
        if far.any():
            v[far] = NearestNDInterpolator(src[of, :2], src[of, 2])(xy[at][far])
        if not want:
            # the shelves' log stiffness within the 1 and 99 % of the run's own: its tails are where its
            # grid's grounding line made it compensate (real_a10f: -5 at a pocket of floating ice by the
            # Siple Coast that its 10 km cells hemmed in; on 2 km cells the pocket opened and that ice,
            # 1e6 times softer, ran at 33 km/a beside a shelf at 1)
            v = np.clip(v, *np.percentile(src[of, 2], [1.0, 99.0]))
        out[at] = v
    return out


# ------------------------------------------------------------- the problem
#: the Jacobian's bed, land and shelf-base terms on the dofs of each face's own nodes
#: (``FaceTable``): their densities (make_base_density, make_penalty_density,
#: make_shelf_density) take values and no gradients, so the other dofs of the adjacent
#: hexahedron, whose shape functions vanish on the face, hold exact zeros: 8/9 of the 81 x 81
#: entries of a Q2 face (960 million a Newton step at 5 km), computed, copied to the host and
#: summed with ``np.add.at`` for nothing.  Checked on each group's first matrices.  On with
#: ``ICESHEET_FACE_DOFS=1``.
FACE_DOFS = os.environ.get("ICESHEET_FACE_DOFS", "0") == "1"



def _host_copy(v, write=False):
    """Make MFEM's host copy of ``v`` the valid one before NumPy reads it (``GetDataArray`` is a view of that copy, of
    which MFEM's memory manager knows nothing), and before NumPy writes it (``write``: MFEM then takes it as the
    copy that changed).  With MFEM on a device (``HIPPYMFEM_HYPRE_DEVICE=1``) ``Assign``, ``ParallelAssemble`` and
    ``Distribute`` run on the card and leave the host copy stale: the bed's node normals were then summed from stale
    values, wrong at a tenth of the velocity's rows on four ranks (2026-11-26).  Without a device both calls do
    nothing."""
    f = getattr(v, "HostReadWrite" if write else "HostRead", None)
    if f is not None:
        f()

class FaceTable:
    """A boundary group's dof table (``BoundarySpaceTables``) restricted to the dofs whose
    shape functions do not vanish at its quadrature points (the face's own nodes), as
    ``add_boundary_entries`` reads it (``group``, ``nd_total``, ``edofs``, ``signs``), and
    :meth:`restrict` to take the element matrices of the whole table to these dofs."""

    def __init__(self, table, keep):
        self.table, self.keep = table, keep
        self.group = table.group
        self.nd_total = int(keep.shape[1])
        self.edofs = np.ascontiguousarray(np.take_along_axis(table.edofs, keep, axis=1))
        self.signs = np.ascontiguousarray(np.take_along_axis(table.signs, keep, axis=1))
        self.checked = False
        self._dev = None

    @classmethod
    def of(cls, table, tol=1e-12):
        """The table on its faces' own dofs, or None where that is all of them or the faces
        do not all have as many."""
        N = np.abs(np.asarray(table.N))                              # (faces, points, nodes)
        if N.size == 0:
            return None
        on = N.max(axis=1) > tol * max(float(N.max()), 1e-300)
        nf = on.sum(axis=1)
        if not np.all(nf == nf[0]) or int(nf[0]) >= table.nd:
            return None
        node = np.nonzero(on)[1].reshape(on.shape[0], int(nf[0]))
        keep = np.concatenate([c * table.nd + node for c in range(table.vdim)], axis=1)
        return cls(table, keep)

    def restrict(self, m, elements=None):
        """``m[e][keep[e]][:, keep[e]]`` for every face ``e`` (of the stretch ``elements = (start,
        stop)`` of the group, for a chunk of it); the first time, with the check that what is
        left out is zero (a RuntimeError if it is not)."""
        a, b = (0, None) if elements is None else elements
        if isinstance(m, np.ndarray):
            k = self.keep[a:b]
            r = np.take_along_axis(np.take_along_axis(m, k[:, :, None], axis=1), k[:, None, :], axis=2)
            xp = np
        else:
            import jax.numpy as jnp

            if self._dev is None:
                self._dev = jnp.asarray(self.keep)
            k = self._dev[a:b]
            r = jnp.take_along_axis(jnp.take_along_axis(m, k[:, :, None], axis=1), k[:, None, :], axis=2)
            xp = jnp
        if not self.checked:
            whole, kept = float(xp.sum(xp.abs(m))), float(xp.sum(xp.abs(r)))
            if abs(whole - kept) > 1e-12 * max(whole, 1e-300):
                raise RuntimeError("FaceTable: the entries outside the faces' dofs are not zero (%.3e of %.3e); "
                                   "set ICESHEET_FACE_DOFS=0" % (whole - kept, whole))
            self.checked = True
        return r


class ForwardStopped(Exception):
    """The forward solve stopped at its deadline with its iterate saved (see
    ``IceSheet.set_checkpoint``); the same call in a later job continues it."""


class IceSheet(PDEProblem):
    """The forward Stokes problem on a :class:`antarctica.Columns` mesh, with the
    library's ``PDEProblem`` interface for the inverse problem in ``m = beta``.

    Parameters
    ----------
    columns : antarctica.Columns
    comm : MPI communicator
    refine : int
        Uniform refinements of both meshes (the geometry is that of the columns).
    order : int
        Velocity order (pressure ``order - 1``).
    friction_order : int
        Order of the friction field on the footprint (1 or 2).
    gamma : float
        Penalty (MPa a / km) for ``u . n = 0`` on the bed and ``u = 0`` on land margins.
    penalty : "consistent" or "lumped"
        The rule that integrates the penalty: the faces' Gauss rule with the friction, or
        ("lumped") the Gauss-Lobatto rule at the faces' nodes, with which the penalty couples
        no two nodes.  The consistent one ties the normal velocities of neighbouring columns
        with the penalty's 1e6, which neither the matrix-free solver's solves on the columns
        nor its Schur complement of the columns hold: on steep beds at 2 km that left
        eigenvalues of the preconditioned system at 0.005 and below zero.
    eps_strain : float
        Strain-rate floor (1/a) of Glen's law.
    solver : object with ``factorize(J)`` and ``solve(x, b)``
        The linear solver of the Newton, adjoint and incremental systems.
    on_mesh : callable
        Called with the mesh of the columns and 0 before it is refined, then with the mesh
        and ``k`` after the ``k``-th refinement (a grid function put on it at 0 and updated
        at every ``k`` is carried through the refinements by MFEM).
    """

    def __init__(self, columns, comm, refine=0, order=2, gamma=1e6, eps_strain=1e-5,
                 solver=None, verbose=True, partition="metis", friction_cap=None, on_mesh=None, friction_order=1,
                 fine_grid=None, shelf_rheology=False, penalty="consistent", penalty_normals="face",
                 fine_geometry_always=False):
        t0 = time.time()
        self.comm = comm
        if penalty not in ("consistent", "lumped"):
            raise ValueError("penalty is 'consistent' or 'lumped'")
        if penalty_normals not in ("face", "node"):
            raise ValueError("penalty_normals is 'face' or 'node'")
        # penalty_normals="node" with the faces' Gauss rule: the node normals interpolated at the Gauss points
        # (``_gauss_node_normals``, 2026-11-24); with the rule at the nodes, each node's own (``_node_normals``)
        self.penalty = penalty
        self.penalty_normals = penalty_normals
        self.columns = columns
        self.verbose = verbose and comm.rank == 0
        #: floating shelves in the mesh (a grid with them, antarctica.Bedmap3Grid)
        self.has_shelves = bool(getattr(columns, "has_shelves", False))
        #: the parameter holds the log of the shelves' stiffness on them too (``B exp(theta)``): the
        #: footprint is all the ice's, the friction on its grounded part and theta on its shelves
        self.shelf_rheology = bool(shelf_rheology) and self.has_shelves
        footprint = "all" if self.shelf_rheology else "grounded"
        grounded = getattr(columns, "grounded", None)
        if partition == "columns" and comm.size > 1:
            # whole columns on a rank: the strong vertical coupling of a thin ice sheet
            # then stays inside a subdomain (see BlockJacobiCuDSS)
            cut = column_partition(columns, comm.size)
            part = mfem.intArray(np.tile(cut, columns.nz).tolist())
            self.mesh = mfem.ParMesh(comm, columns.mesh3d(), part.GetData())    # PyMFEM wants the pointer
            # the footprint cut as the columns are: a rank then holds the footprint node under
            # each of its bed nodes, and the map between them (_footprint_map) asks nothing of
            # the ranks that are not its neighbours.  The footprint is the grounded cells';
            # where some rank holds only shelves it is cut by MFEM, and the map asks every rank
            cut2 = cut if not self.has_shelves or self.shelf_rheology else cut[grounded]
            if np.unique(cut2).size == comm.size:
                part = mfem.intArray(cut2.tolist())
                self.mesh2 = mfem.ParMesh(comm, self._mesh2d(footprint), part.GetData())
            else:
                self.mesh2 = mfem.ParMesh(comm, self._mesh2d(footprint))
        else:
            self.mesh = mfem.ParMesh(comm, columns.mesh3d())
            self.mesh2 = mfem.ParMesh(comm, self._mesh2d(footprint))
        if on_mesh is not None:
            on_mesh(self.mesh, 0)             # the mesh of the columns, before it is refined
        for k in range(refine):
            self.mesh.UniformRefinement()
            self.mesh2.UniformRefinement()
            if on_mesh is not None:
                on_mesh(self.mesh, k + 1)
        self.refine = refine
        #: the grid whose base and surface the refined mesh's vertices are put on (None: the
        #: columns' own, interpolated by the refinement)
        #: (``fine_geometry_always``: also without a refinement, the vertices on ``fine_grid``'s base and surface where
        #: they lie on its nodes: the coarse level of ``multilevel.TwoLevelStokes`` takes the fine level's geometry so)
        self.fine_grid = fine_grid if (refine or fine_geometry_always) else None
        if self.fine_grid is not None:
            self._fine_geometry(fine_grid)
        self.order = order
        self.Vv = hm.FunctionSpace.H1(self.mesh, order, vdim=3)
        # one P1 space for the pressure, the friction on the 3D mesh and the rate
        # factor: equivalent spaces built twice collide on a GPU (see the library)
        self.Vs = hm.FunctionSpace.H1(self.mesh, 1)
        # the friction: on the footprint, and on the 3D mesh the space whose trace on the bed
        # it is (the pressure's where it is bilinear, a scalar one of its order otherwise)
        self.friction_order = int(friction_order)
        self.Vm = hm.FunctionSpace.H1(self.mesh2, self.friction_order)
        self.Vf = self.Vs if self.friction_order == 1 else hm.FunctionSpace.H1(self.mesh, self.friction_order)
        self.nv = self.Vv.fes.GetTrueVSize()
        self.np = self.Vs.fes.GetTrueVSize()
        self.ne = self.mesh.GetNE()
        spaces = self.spaces = [self.Vv, self.Vs, self.Vf, self.Vs, self.Vv, self.Vs]
        self.qdeg = 2 * order + 1
        self.batches = get_batches(self.mesh, self.qdeg)
        self.kernel = QuadratureKernel(volume_density, spaces, self.batches, nparams=1)
        self.mass_kernel = QuadratureKernel(pressure_mass_density, spaces, self.batches, nparams=1)
        self.gamma = float(gamma)
        self.eps2 = float(eps_strain) ** 2
        attrs = set(int(a) for a in self.mesh.bdr_attributes.ToList())
        attrs = set().union(*comm.allgather(attrs))
        base = [a for a in (an.Columns.BED, an.Columns.LAND) if a in attrs]
        # the bed, the shelves' base and the land margins depend on the state; the ocean's
        # pressure does not
        self.base_batches = get_boundary_batches(self.mesh, self.qdeg, base, comm, space=self.Vv)
        #: the largest friction coefficient (MPa a/km), approached smoothly; None: exp(beta)
        self.friction_cap = None if friction_cap is None else float(friction_cap)
        lumped = self.penalty == "lumped"
        if not lumped and self.penalty_normals == "node":
            # the Gauss rule's penalty (and the friction's tangential part) on one continuous normal field
            self.node_normal_turn = self._gauss_node_normals(self.base_batches, base)
        self.base_kernel = BoundaryKernel(make_base_density(0.0 if lumped else self.gamma, self.friction_cap), spaces,
                                          self.base_batches)
        self.bdr = [(None, self.base_batches, self.base_kernel)]
        self.penalty_batches = self.penalty_kernel = None
        if lumped:
            # the penalties at the nodes of the faces: a kernel of their own beside the friction's
            self.penalty_batches = get_boundary_batches(self.mesh, nodal_rule(order), base, comm, space=self.Vv)
            if self.penalty_normals == "node":
                self.node_normal_turn = self._node_normals(self.penalty_batches)
            self.penalty_kernel = BoundaryKernel(make_penalty_density(self.gamma), spaces, self.penalty_batches)
            self.bdr.append((None, self.penalty_batches, self.penalty_kernel))
        #: the shelves' base: a kernel of its own (no friction, the buoyancy spring) that goes into
        #: the velocity block with the bed's (``state_boundaries``)
        self.shelf_batches = self.shelf_kernel = None
        if an.Columns.SHELF in attrs:
            self.shelf_batches = get_boundary_batches(self.mesh, self.qdeg, [an.Columns.SHELF], comm, space=self.Vv)
            self.shelf_kernel = BoundaryKernel(make_shelf_density(), spaces, self.shelf_batches)
            self.bdr.append((an.Columns.SHELF, self.shelf_batches, self.shelf_kernel))
        self.state_boundaries = [(self.base_batches, self.base_kernel)] + (
            [(self.penalty_batches, self.penalty_kernel)] if lumped else []) + (
            [(self.shelf_batches, self.shelf_kernel)] if self.shelf_kernel is not None else [])
        self.attrs = attrs
        wet = [a for a in (an.Columns.MARINE, an.Columns.FRONT, an.Columns.SHELF) if a in attrs]
        if wet:
            # the sea's pressure on the margins facing the ocean and on the shelves' base
            bb = get_boundary_batches(self.mesh, self.qdeg, wet, comm, space=self.Vv)
            self.bdr.append((an.Columns.MARINE, bb, BoundaryKernel(marine_density, spaces, bb)))
        self.bed_batches, self.bed_kernel = self.base_batches, self.base_kernel
        # the rate factor B = A^{-1/n} at the P1 nodes, from the column temperature
        self.Bfield = self.Vs.vector()
        self.Bfield.array[:] = self.rate_coefficient(self.Vs.coordinates())
        self.B0 = self.Bfield.copy()                          # the rate factor of the temperature alone
        self.P2to3 = self._footprint_map()
        self.Pshelf = self._shelf_map() if self.shelf_rheology else None
        self.solver = solver
        self._state0 = None                   # last converged state (warm start)
        self._ck = None                       # checkpoints of the forward solve (set_checkpoint)
        self._lin = None                      # linearization point and its blocks
        #: with a GCRO-DR solver (matrixfree.ColumnStokes): keep this many harmonic Ritz vectors between the solves
        #: with one linearization point's Jacobian, the gradient's adjoint solve and the Hessian's incremental solves
        #: (Newton-CG, a posterior), and start afresh at each new point; the forward solves keep the solver's own
        #: settings (0: off).  At 2 km, 8 vectors made two Newton-CG steps 26 % faster (2026-12-02)
        self.hessian_recycle = 0
        self._recycled = None                 # (U, Ut) of the last such solve at this point
        self._face_tables = {}                # FaceTable of each boundary table, by its id (with the table)
        self.counters = dict(forward=0, newton=0, factorizations=0, solves=0, assemble_s=0.0,
                             factor_s=0.0, solve_s=0.0, adjoint=0, incremental=0)
        self.t_setup = time.time() - t0

    # -------------------------------------------------------------- geometry
    def column_fields(self, xy, more=None, grid=None):
        """Bilinear interpolation of the grid's node fields at points ``(n, 2)`` (km), and of the
        node fields of the dictionary ``more`` with them (``grid``: another grid's, with the
        same names)."""
        g = self.columns.grid if grid is None else grid
        fx = (xy[:, 0] - g.xn[0]) / g.h
        fy = (xy[:, 1] - g.yn[0]) / g.h
        i0 = np.clip(np.floor(fx).astype(int), 0, g.nx - 1)
        j0 = np.clip(np.floor(fy).astype(int), 0, g.ny - 1)
        tx, ty = fx - i0, fy - j0
        used = g.node_used.astype(float)

        def interp(a):
            w = [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty]
            c = [(j0, i0), (j0, i0 + 1), (j0 + 1, i0), (j0 + 1, i0 + 1)]
            num = sum(wi * a[ji] * used[ji] for wi, ji in zip(w, c))
            den = sum(wi * used[ji] for wi, ji in zip(w, c))
            return num / np.maximum(den, 1e-12)
        names = ("s", "b", "Ts", "acc", "ghf") + (("node_float",) if hasattr(g, "node_float") else ())
        fields = dict({k: getattr(g, k) for k in names}, **(more or {}))
        out = {k: interp(a) for k, a in fields.items()}
        out["flt"] = out.pop("node_float", np.zeros(xy.shape[0]))
        return out

    def rate_coefficient(self, xyz):
        """``B = A(T)^{-1/n}`` (MPa a^{1/n}) at points, ``T`` from the column model: Robin's
        solution in grounded ice; in a shelf linear from the surface's temperature to sea water
        at its freezing point at the base (a shelf's base melts or freezes, and its temperature
        is the sea's), mixed by the floating fraction of the cells around a point."""
        f = self.column_fields(xyz[:, :2])
        b, s, _ = self._geometry_at(xyz[:, :2], f)
        H = np.maximum(s - b, an.H_MIN / 1e3)
        zeta = np.clip((xyz[:, 2] - b) / H, 0.0, 1.0)
        from scipy.special import erf

        Hm = 1e3 * H
        a = np.maximum(f["acc"], 1e-3)
        ell = np.sqrt(2.0 * an.KAPPA_ICE * Hm / a)
        T = f["Ts"] + np.sqrt(np.pi) * ell * f["ghf"] * 1e-3 / (2.0 * an.K_ICE) * (erf(Hm / ell) - erf(zeta * Hm / ell))
        T = np.minimum(T, -an.BETA_CC * Hm * (1.0 - zeta))
        if self.has_shelves:
            T_shelf = an.T_SEA + (np.minimum(f["Ts"], an.T_SEA) - an.T_SEA) * zeta
            T = (1.0 - f["flt"]) * T + f["flt"] * T_shelf
        return an.rate_factor(T) ** (-1.0 / GLEN)

    def _fine_geometry(self, fine):
        """The refined mesh's vertices put on the base and the surface of the grid ``fine``
        (a grid of the refined cells' size, from the same data): the refinement places them by
        the columns' own geometry, bilinear across a column's cell, and here every vertex keeps
        its height in its column, ``zeta``, on the fine grid's thickness.  The footprint and its
        kinds of ice stay the columns': where the fine grid has no ice at a node, or ice of the
        other kind (a node among grounded cells alone where one of the columns' cells around it
        floats, or the reverse), the vertex keeps its place."""
        mesh = self.mesh
        v = mfem.Vector()
        mesh.GetVertices(v)
        X = np.array(v.GetDataArray()).reshape(3, -1)
        xy = X[:2].T
        c = self.column_fields(xy)
        Hc = np.maximum(c["s"] - c["b"], 1e-6)
        zeta = np.clip((X[2] - c["b"]) / Hc, 0.0, 1.0)
        b, s, ok = self._geometry_at(xy, c, fine)
        X[2] = np.where(ok, b + zeta * (s - b), X[2])
        mesh.SetVertices(mfem.Vector(np.ascontiguousarray(X.ravel())))
        n_ok, n_all = self.comm.allreduce(int(ok.sum())), self.comm.allreduce(int(ok.size))
        if self.verbose:
            print("    fine geometry: %d of %d vertices on the %g km grid's base and surface" % (n_ok, n_all, fine.h), flush=True)
        self.fine_geometry = dict(grid_km=float(fine.h), vertices=n_all, moved=n_ok)

    def _geometry_at(self, xy, c=None, fine=None):
        """The base and the surface of the ice at points ``(n, 2)`` (km): the columns' grid,
        bilinear, or where the mesh was put on a finer grid (``_fine_geometry``) that grid's at
        the points that lie on its nodes with ice of the columns' kind; and where the latter."""
        c = self.column_fields(xy) if c is None else c
        fine = self.fine_grid if fine is None else fine
        if fine is None:
            return c["b"], c["s"], np.zeros(xy.shape[0], bool)
        f = self.column_fields(xy, grid=fine)
        fx, fy = (xy[:, 0] - fine.xn[0]) / fine.h, (xy[:, 1] - fine.yn[0]) / fine.h
        I = np.clip(np.rint(fx).astype(int), 0, fine.nx)
        J = np.clip(np.rint(fy).astype(int), 0, fine.ny)
        on = (np.abs(fx - np.rint(fx)) < 1e-6) & (np.abs(fy - np.rint(fy)) < 1e-6) & fine.node_used[J, I]
        # a point of a floating cell of the columns (wet: flt > 0) keeps the shelf's geometry, at flotation, unless the
        # fine grid has it wet too: a fine node among grounded cells alone would lift a shelf's corner onto the grounded
        # ice beside it (Ross Island's cap, 1.3 km above the sea, under a cell with no friction at its base)
        ok = on & ((f["flt"] > 0) == (c["flt"] > 0)) & (f["s"] - f["b"] > an.H_MIN / 1e3)
        return np.where(ok, f["b"], c["b"]), np.where(ok, f["s"], c["s"]), ok

    def shallow_ice(self, xy, zeta, logf):
        """The velocity ``(3, columns, levels)`` (km/a) and the pressure ``(columns, levels)``
        (MPa) of the shallow-ice approximation on the columns at ``xy`` (``(columns, 2)``, km),
        at the heights ``zeta`` of the thickness above the bed: the ice slides at its driving
        stress over the friction ``exp(logf)`` (at the grid's nodes) and shears under it by
        Glen's law with the rate factor of the bed; the pressure is the weight of the ice above.
        Not a solution: a state with the strain rates of one, which takes no solve and is the
        same function on every mesh (``scale.py --measure`` linearizes there)."""
        g = self.columns.grid
        # the slope of the surface at the grid's nodes from the ice alone: across a margin the
        # surface would fall to zero within a cell, so a node there takes its neighbour's slope
        s = np.where(g.node_used, g.s, np.nan)
        f = self.column_fields(xy, {"sx": an._fill_nan(np.gradient(s, g.h, axis=1)),
                                    "sy": an._fill_nan(np.gradient(s, g.h, axis=0)), "logf": logf})
        H = np.maximum(f["s"] - f["b"], an.H_MIN / 1e3)
        tau = -an.RHO_G * H * np.stack((f["sx"], f["sy"]))                 # the driving stress
        A = self.rate_coefficient(np.column_stack((xy, f["b"]))) ** -GLEN
        shear = 2.0 * A / (GLEN + 1.0) * np.hypot(*tau) ** (GLEN - 1.0) * H
        u = np.zeros((3, xy.shape[0], zeta.size))
        u[:2] = tau[:, :, None] * (np.exp(-f["logf"])[:, None] + shear[:, None] * (1.0 - (1.0 - zeta) ** (GLEN + 1.0)))
        return u, an.RHO_G * H[:, None] * (1.0 - zeta)

    def _footprint_map(self):
        """The parallel matrix copying a footprint field onto the bed nodes of its 3D space."""
        comm = self.comm
        g = self.columns.grid
        step = g.h / 2 ** self.refine / self.friction_order

        def keys(xy):
            k = np.rint((xy - np.array([g.xn[0], g.yn[0]])) / step).astype(np.int64)
            return k[:, 0] * 10 ** 7 + k[:, 1]
        Vm = self.Vm
        off2, n2 = Vm.fes.GetMyTDofOffset(), Vm.fes.GetTrueVSize()
        # the footprint nodes this rank holds, its own and on its rim its neighbours', with
        # their global numbers, which the prolongation brings as it brings values (as
        # matrixfree.NodeColumns numbers its lines): where the footprint is cut as the
        # columns are, the node under every bed node of the rank is one of them
        v = Vm.vector()
        v.array[:] = off2 + np.arange(n2, dtype=np.float64)
        allg = np.rint(Vm.local_values(v)).astype(np.int64)
        allk = keys(Vm._node_coordinates())
        order = np.argsort(allk)
        allk, allg = allk[order], allg[order]
        marker = mfem.intArray([1 if a == an.Columns.BED else 0
                                for a in range(1, int(self.mesh.bdr_attributes.Max()) + 1)])
        ess = mfem.intArray()
        self.Vf.fes.GetEssentialTrueDofs(marker, ess)
        bed = np.asarray(ess.ToList(), dtype=np.int64)
        x3 = self.Vf.coordinates()
        kb = keys(x3[bed, :2])

        def under(allk):
            """Where the bed nodes' keys are in ``allk``, and whether every one of them is there."""
            pos = np.minimum(np.searchsorted(allk, kb), max(allk.size - 1, 0))
            return pos, bool(not bed.size or (allk.size and np.all(allk[pos] == kb)))
        pos, found = under(allk)
        if not comm.allreduce(found, op=MPI.LAND):
            # the footprint is cut apart from the columns (partition="metis" on several ranks):
            # every footprint node of every rank on every rank, 16 bytes each
            k2 = keys(Vm.coordinates())
            allk = np.concatenate(comm.allgather(k2))
            allg = np.concatenate(comm.allgather(off2 + np.arange(n2, dtype=np.int64)))
            order = np.argsort(allk)
            allk, allg = allk[order], allg[order]
            pos, found = under(allk)
        if not found:
            raise RuntimeError("a bed node has no footprint node under it")
        import scipy.sparse as sp

        n3 = self.Vf.fes.GetTrueVSize()
        csr = sp.csr_matrix((np.ones(bed.size), (bed, allg[pos])), shape=(n3, int(self.Vm.fes.GlobalTrueVSize())))
        self.bed_tdofs = bed
        return scipy_to_hypre(csr, col_starts=np.array([off2, off2 + n2]))

    def _mesh2d(self, footprint):
        try:
            return self.columns.mesh2d(footprint=footprint)
        except TypeError:                                        # a mesh of columns of another kind
            return self.columns.mesh2d()

    def _shelf_map(self):
        """The parallel matrix copying a footprint field onto the P1 nodes of the 3D mesh that lie
        on the shelves alone (every node of their columns; not those of the grounding line, whose
        footprint node is the friction's): the log of the shelves' stiffness, ``theta``."""
        comm, g, Vm = self.comm, self.columns.grid, self.Vm
        step = g.h / 2 ** self.refine / self.friction_order

        def keys(xy):
            k = np.rint((xy - np.array([g.xn[0], g.yn[0]])) / step).astype(np.int64)
            return k[:, 0] * 10 ** 7 + k[:, 1]
        off2, n2 = Vm.fes.GetMyTDofOffset(), Vm.fes.GetTrueVSize()
        v = Vm.vector()
        v.array[:] = off2 + np.arange(n2, dtype=np.float64)
        allg = np.rint(Vm.local_values(v)).astype(np.int64)
        allk = keys(Vm._node_coordinates())
        order = np.argsort(allk)
        allk, allg = allk[order], allg[order]
        X = self.Vs.coordinates()
        rows = np.nonzero(self.floating_points(X[:, :2]))[0]
        kr = keys(X[rows, :2])

        def under(allk):
            pos = np.minimum(np.searchsorted(allk, kr), max(allk.size - 1, 0))
            return pos, bool(not rows.size or (allk.size and np.all(allk[pos] == kr)))
        pos, found = under(allk)
        if not comm.allreduce(found, op=MPI.LAND):
            allk = np.concatenate(comm.allgather(keys(Vm.coordinates())))
            allg = np.concatenate(comm.allgather(off2 + np.arange(n2, dtype=np.int64)))
            order = np.argsort(allk)
            allk, allg = allk[order], allg[order]
            pos, found = under(allk)
        if not found:
            raise RuntimeError("a node of a shelf has no footprint node under it")
        import scipy.sparse as sp

        csr = sp.csr_matrix((np.ones(rows.size), (rows, allg[pos])), shape=(self.np, int(Vm.fes.GlobalTrueVSize())))
        self.shelf_tdofs = rows
        self._Pshelf_csr, self._Pshelf_cols = csr, np.array([off2, off2 + n2])
        return scipy_to_hypre(csr, col_starts=self._Pshelf_cols)

    def _set_rheology(self, m2):
        """With ``shelf_rheology``: the rate factor of the parameter ``m2``, ``B = B0 exp(theta)``
        on the shelves (theta = ``Pshelf m2``), the temperature's elsewhere."""
        if not self.shelf_rheology:
            return
        th = self.Vs.vector()
        self.Pshelf.Mult(m2.hypre, th.hypre)
        self.Bfield.array[:] = self.B0.array * np.exp(th.array)
        self._B_of = m2

    def to_bed(self, m2, out=None):
        """The footprint field ``m2`` on its 3D space (the bed's nodes; zero elsewhere).  With
        ``shelf_rheology`` the rate factor is set to the one of ``m2`` too (``_set_rheology``)."""
        out = out if out is not None else self.Vf.vector()
        self.P2to3.Mult(m2.hypre, out.hypre)
        self._set_rheology(m2)
        return out

    def from_bed(self, g3, out=None):
        out = out if out is not None else self.Vm.vector()
        self.P2to3.MultTranspose(g3.hypre, out.hypre)
        return out

    # --------------------------------------------------------------- vectors
    def generate_state(self):
        return ParVector(self.comm, self.nv + self.np)

    generate_adjoint = generate_state

    def generate_parameter(self):
        return self.Vm.vector()

    def init_parameter(self, m):
        return m

    def split(self, s):
        u, p = self.Vv.vector(), self.Vs.vector()
        a = s.array
        u.array[:] = a[:self.nv]
        p.array[:] = a[self.nv:]
        return u, p

    def join(self, u, p, out):
        out.array[:self.nv] = u.array
        out.array[self.nv:] = p.array
        return out

    def velocity(self, s):
        u = self.Vv.vector()
        u.array[:] = s.array[:self.nv]
        return u

    # -------------------------------------------------------------- assembly
    def _loc(self, u, p, m3, lam_u=None, lam_p=None):
        Vv, Vs = self.Vv, self.Vs
        return [Vv.local_values(u, device=True), Vs.local_values(p, device=True),
                self.Vf.local_values(m3, device=True), Vs.local_values(self.Bfield, device=True),
                Vv.local_values(lam_u if lam_u is not None else Vv.vector(), device=True),
                Vs.local_values(lam_p if lam_p is not None else Vs.vector(), device=True)]

    def residual(self, u, p, m3, eps2=None):
        """``(r_u, r_p)``, the residual's velocity and pressure parts."""
        eps2 = self.eps2 if eps2 is None else eps2
        loc = self._loc(u, p, m3)
        groups = self.batches.groups
        ru = assemble_vector(self.Vv, groups, self.kernel.element_vectors(V, loc, params=(eps2,)), self.ne)
        rp = assemble_vector(self.Vs, groups, self.kernel.element_vectors(Q, loc, params=(eps2,)), self.ne)
        for attr, bb, k in self.bdr:
            ru.axpy(1.0, assemble_boundary_vector(self.Vv, bb.groups, k.element_vectors(V, loc)))
        return ru, rp

    #: how :meth:`jacobian` makes the matrix: "hypre" (each block's triple product, the blocks
    #: glued by hypre: a ``HypreParMatrix``), "galerkin" (``fastjac``: the same matrix through
    #: maps made once, as host CSR, for a solver that takes it, ``factorize_csr``; one rank), or
    #: "auto" (galerkin where it can be, hypre elsewhere)
    jacobian_route = "hypre"

    def _galerkin_route(self):
        if self.jacobian_route == "hypre":
            return False
        ok = self.comm.size == 1 and hasattr(self.solver, "factorize_csr")
        if self.jacobian_route == "galerkin" and not ok:
            raise RuntimeError("the galerkin Jacobian needs one rank and a solver that takes host CSR (cudss)")
        return ok

    def jacobian(self, u, p, m3, eps2=None):
        """The monolithic Jacobian ``[[A, B^T], [B, 0]]`` at ``(u, p)``."""
        t0 = time.time()
        eps2 = self.eps2 if eps2 is None else eps2
        loc = self._loc(u, p, m3)
        groups = self.batches.groups
        k = self.kernel
        if self._galerkin_route():
            if getattr(self, "_galerkin", None) is None:
                import fastjac

                self._galerkin = fastjac.GalerkinJacobian(self)
                self.counters["galerkin_setup_s"] = self._galerkin.setup_s

            def make(name):
                if name == "A":
                    return k.element_matrices_or_chunks(V, U, loc, params=(eps2,)), self._state_boundary_blocks(loc)
                return k.element_matrices_or_chunks(*((V, P) if name == "Bt" else (Q, U)), loc, params=(eps2,)), None
            J = self._galerkin.assemble(make)
            self._keep_blocks = None                      # (no blocks: the solver takes the monolithic CSR)
            self._block_state = (u, p, m3, eps2)
            self.counters["assemble_s"] += time.time() - t0
            return J
        # a thunk of chunks when the element batch does not fit the device whole; the bed
        # and land entries go into the same matrix (a rank may own no such face, which
        # assembling them as a matrix of their own does not allow)
        A = assemble_matrix_csr(self.Vv, self.Vv, groups, k.element_matrices_or_chunks(V, U, loc, params=(eps2,)),
                                self.ne, boundary=self._state_boundary_blocks(loc))
        Bt = assemble_matrix(self.Vv, self.Vs, groups, k.element_matrices_or_chunks(V, P, loc, params=(eps2,)), self.ne)
        Bd = assemble_matrix(self.Vs, self.Vv, groups, k.element_matrices_or_chunks(Q, U, loc, params=(eps2,)), self.ne)
        blocks = mfem.HypreParMatrixArray2D(2, 2)
        blocks[0, 0], blocks[0, 1] = A, Bt
        blocks[1, 0], blocks[1, 1] = Bd, None
        # a new C++ matrix that PyMFEM hands over without ownership: without this every
        # Newton step leaked a Jacobian (400 GB of host memory at 20 km)
        J = take_ownership(mfem.HypreParMatrixFromBlocks(blocks))
        self._keep_blocks = (A, Bt, Bd)
        self._block_state = (u, p, m3, eps2)          # for the preconditioner's Schur part
        self.counters["assemble_s"] += time.time() - t0
        return J

    def _state_boundary_blocks(self, loc):
        """``(test_tables, trial_tables, element_matrices)`` of the boundary terms of the velocity
        block, the bed's and land's and the shelves' base's together, group after group."""
        tt, tr, mats = [], [], []
        for bb, bk in self.state_boundaries:
            t = list(bb.tables(self.Vv))
            faces = [self._face_table(table) for table in t] if FACE_DOFS else [None] * len(t)
            if any(f is not None for f in faces):
                m = bk.element_matrices_or_chunks(V, U, loc)
                if callable(m):
                    # a batch split to fit the device: each chunk is taken to its faces' dofs
                    # before the chunks are joined, so that the whole matrices (81 x 81 a face,
                    # and the join's copy of them) are never held at once (they did not fit
                    # beside the factorization at 5 km with two hexahedra a column)
                    m = self._restricted_chunks(m(), t, faces)
                else:
                    m = [mi if f is None else f.restrict(mi) for f, mi in zip(faces, m)]
                t = [ti if f is None else f for f, ti in zip(faces, t)]
            else:
                m = list(bk.element_matrices(V, U, loc))
            tt += t
            tr += t
            mats += m
        return tt, tr, mats

    def _face_table(self, table):
        """The :class:`FaceTable` of a boundary group's table (made once), or None."""
        got = self._face_tables.get(id(table))
        if got is None or got[0] is not table:
            got = self._face_tables[id(table)] = (table, FaceTable.of(table))
        return got[1]

    @staticmethod
    def _restricted_chunks(chunks, tables, faces):
        """The groups' element matrices from ``element_matrix_chunks``' ``(group, start, stop,
        array)``, each chunk restricted to its faces' dofs (``faces[group]``, a FaceTable or
        None) and brought to the host, where ``add_boundary_entries`` takes them."""
        parts = [[] for _ in tables]
        for g, a, b, c in chunks:
            done = sum(x.shape[0] for x in parts[g])
            if a != done:
                raise RuntimeError("boundary chunks out of order: group %d from %d after %d" % (g, a, done))
            f = faces[g]
            parts[g].append(np.asarray(c if f is None else f.restrict(c, elements=(a, b)), dtype=np.float64))
            del c
        out = []
        for g, p in enumerate(parts):
            ne = int(tables[g].group.ne)
            if sum(x.shape[0] for x in p) != ne:
                raise RuntimeError("boundary chunks cover %d of %d faces in group %d"
                                   % (sum(x.shape[0] for x in p), ne, g))
            nd = int((faces[g] or tables[g]).nd_total)
            out.append(np.concatenate(p, axis=0) if p else np.zeros((0, nd, nd)))
        return out

    def linearization(self, u, p, m3, eps2=None):
        """What the solver factorizes at ``(u, p)``: the Jacobian, or for a solver that works
        without the matrix (``solver.matrix_free``) the state itself."""
        if getattr(self.solver, "matrix_free", False):
            return (u, p, m3, self.eps2 if eps2 is None else eps2)
        return self.jacobian(u, p, m3, eps2)

    def pressure_mass(self, u, p, m3, eps2=None):
        eps2 = self.eps2 if eps2 is None else eps2
        loc = self._loc(u, p, m3)
        return assemble_matrix(self.Vs, self.Vs, self.batches.groups,
                               self.mass_kernel.element_matrices(Q, P, loc, params=(eps2,)), self.ne)

    def _factorize(self, J):
        t0 = time.time()
        self.solver.factorize(J)
        self._factored = J                    # what the solver holds now
        self.counters["factorizations"] += 1
        self.counters["factor_s"] += time.time() - t0

    def _solve(self, x, b, incremental=False):
        t0 = time.time()
        if incremental and hasattr(self.solver, "solve_incremental"):
            self.solver.solve_incremental(x, b)            # a looser refinement (the direct solver)
        else:
            self.solver.solve(x, b)
        self.counters["solves"] += 1
        self.counters["solve_s"] += time.time() - t0

    # ------------------------------------------------------------- forward
    def set_checkpoint(self, folder, deadline=None, warm=False, budget_end=None, every=0):
        """Save the iterate of a forward solve from rest in ``folder`` when the solve stops
        (at its deadline, at its budget, or because Newton's method gives up) and when it
        ends, and continue from the one that is there, for a solve longer than a job;
        ``deadline`` (a ``time.time()`` value): raise ``ForwardStopped`` after the first
        step that ends later.  The checkpoint is one array per rank, so the next job has
        to run on as many ranks (the partition by columns is the same then).  ``warm``:
        for a solve started from a given state (:meth:`start_from`) as well, which every
        job of the run has to be given again.  ``budget_end`` (a ``time.time()`` value):
        a Newton step is not started if, judged by the last one, it would end after it.
        The iterate is written once the solve has stopped, after the deadline or the
        budget: the job needs the time of that write beyond them (no step before it has
        measured it).  ``every``: save the iterate after every so many Newton steps as
        well (1: after each, for a job that may end without notice; the array of a rank
        with 660 thousand elements is 133 MB, and 4096 of them are 547 GB a step)."""
        self._ck = dict(folder=folder, deadline=deadline, slot=1, warm=warm, budget_end=budget_end, every=int(every))
        if self.comm.rank == 0:
            os.makedirs(folder, exist_ok=True)
        self.comm.Barrier()

    def _ck_file(self, slot):
        return os.path.join(self._ck["folder"], "state%d_r%04d_of%04d.npy" % (slot, self.comm.rank, self.comm.size))

    def _ck_write(self, u, p, **info):
        # two slots in turn, the record last: a job killed while writing leaves the
        # checkpoint before it whole
        slot = 1 - self._ck["slot"]
        s = self.generate_state()
        self.join(u, p, s)
        np.save(self._ck_file(slot), np.asarray(s.array))
        self.comm.Barrier()
        if self.comm.rank == 0:
            f = os.path.join(self._ck["folder"], "forward.json")
            krylov = self._ck.get("krylov", []) + [int(i) for i in getattr(self.solver, "iterations", [])]
            with open(f + ".tmp", "w") as fh:
                json.dump(dict(info, slot=slot, ranks=self.comm.size, counters=self.counters, krylov=krylov), fh, indent=1)
            os.replace(f + ".tmp", f)
        self._ck["slot"] = slot

    def _ck_read(self):
        f = os.path.join(self._ck["folder"], "forward.json")
        info = json.load(open(f)) if self.comm.rank == 0 and os.path.exists(f) else None
        info = self.comm.bcast(info)
        if info is None:
            return None, None
        if info["ranks"] != self.comm.size:
            raise RuntimeError("the checkpoint in %s was written on %d ranks" % (self._ck["folder"], info["ranks"]))
        s = self.generate_state()
        s.array[:] = np.load(self._ck_file(info["slot"]))
        self._ck["slot"] = info["slot"]
        return info, s

    def start_from(self, x):
        """Start the next forward solve from the state of ``x``, a solution at its parameter."""
        self._state0, self._m0 = x[STATE].copy(), x[PARAMETER].copy()

    def forget(self):
        """Start the next forward solve from rest."""
        self._state0 = None

    def is_solution(self, x, tol=1e-6):
        """Whether the state of ``x`` solves the forward problem at its parameter (the
        residual below ``tol`` of the one at rest); if so the next solve starts from it."""
        m3 = self.to_bed(x[PARAMETER])
        ru, rp = self.residual(*self.split(x[STATE]), m3)
        ok = bool(np.sqrt(ru.inner(ru) + rp.inner(rp)) <= tol * self.rest_residual(m3))
        if ok:
            self.start_from(x)
        return ok

    #: the residual's fall that ends a forward solve (``solveFwd``), where the caller gives none
    forward_rtol = 1e-8

    def solveFwd(self, state, x, rtol=None, max_iter=40, continuation=True):
        rtol = self.forward_rtol if rtol is None else rtol
        self._recycled = None                    # the recycled vectors' memory back to the forward solve
        if self._state0 is None:
            return self._newton(state, x, rtol, max_iter, continuation)
        # from the last converged state; if Newton makes no headway from there (a long step
        # of a line search), walk the parameter from the one of that state to this one in
        # pieces, each started from the last, and only then solve from rest
        try:
            return self._newton(state, x, rtol, max_iter, continuation, patience=self.warm_steps)
        except RuntimeError:
            self.counters["walks"] = self.counters.get("walks", 0) + 1
        m_end, m_start = x[PARAMETER], getattr(self, "_m0", None)
        t, dt = 0.0, 0.5
        while m_start is not None and t < 1.0 and dt > 1.0 / 64:
            t1 = min(1.0, t + dt)
            m = m_start.copy()
            m.scale(1.0 - t1)
            m.axpy(t1, m_end)
            try:
                self._newton(state, [x[STATE], m, None], rtol if t1 == 1.0 else 1e-4, max_iter, continuation,
                             remember=False, patience=self.warm_steps)
                t, dt = t1, 1.5 * dt
            except RuntimeError:
                dt *= 0.5
        if t == 1.0:
            self._m0 = m_end.copy()
            return state
        self.counters["from_rest"] = self.counters.get("from_rest", 0) + 1
        self._state0 = None
        return self._newton(state, x, rtol, max_iter, continuation)

    #: a solve started from the last converged state gives up if this many Newton steps
    #: have not taken a tenth off its residual
    warm_steps = 12
    #: a whole Newton step is taken without trying shorter ones if it leaves this much of the
    #: residual or less (1: the first step that lowers the residual at all is taken)
    good_step = 1.0
    #: the residual below which a state counts as converged whatever it started from, as a
    #: fraction of the residual at rest (the weight of the ice).  A solve started from a
    #: state that is already a solution to working accuracy (a short step of a line
    #: search) cannot take another eight orders off its own first residual, and must not
    #: be asked to: it would fail, be solved again from rest, and return a cost whose last
    #: digits differ from its neighbours' by more than the step changes it.
    floor_rtol = 1e-12

    def rest_residual(self, m3):
        """The norm of the residual at rest: the loads (gravity and the sea), the same for
        every friction."""
        if not hasattr(self, "_r_rest"):
            ru, rp = self.residual(self.Vv.vector(), self.Vs.vector(), m3, self.eps2)
            self._r_rest = float(np.sqrt(ru.inner(ru) + rp.inner(rp)))
        return self._r_rest

    def _newton(self, state, x, rtol, max_iter, continuation, remember=True, patience=None):
        """Newton's method with a backtracking line search on the residual norm.

        Started from the last converged state when there is one (the parameter moved
        little); from rest otherwise, through a continuation in the strain-rate floor
        (1e-1/a, 1e-2/a, ... down to the model's), each stage's Newton solve started
        from the last.
        """
        t0 = time.time()
        self.counters["forward"] += 1
        m3 = self.to_bed(x[PARAMETER])
        if self._state0 is not None:
            u, p = self.split(self._state0)
            stages = [self.eps2]
        else:
            u, p = self.Vv.vector(), self.Vs.vector()
            floors = [1e-1, 1e-2, 1e-3, 1e-4]
            stages = ([f * f for f in floors if f * f > self.eps2] if continuation else []) + [self.eps2]
        its, first, r0_first, t_before, rn_resume, last_step = 0, 0, None, 0.0, None, None
        unsaved = None                        # the record of an iterate that is not in the checkpoint yet
        floor = self.floor_rtol * self.rest_residual(m3)
        ck = self._ck if self._state0 is None or (self._ck or {}).get("warm") else None
        if ck is not None:
            info, saved = self._ck_read()
            if info is not None:
                if info["stages"] != stages:
                    raise RuntimeError("the checkpoint in %s is of another continuation" % ck["folder"])
                self.counters.update(info["counters"])           # totals over the jobs
                ck["krylov"] = info.get("krylov", [])
                if info["done"]:
                    state.array[:] = saved.array
                    self._state0 = state.copy()
                    self.last_forward = dict(seconds=info["seconds"], newton=info["newton"], stages=len(stages),
                                             residual=info["residual"], jobs=info["jobs"], krylov=ck["krylov"],
                                             residual_norm=info["residual"] * info["r0"], loads_norm=float(self.rest_residual(m3)))
                    return state
                u, p = self.split(saved)
                first, r0_first, its, t_before = info["stage"], info["r0"], info["newton"], info["seconds"]
                rn_resume = info.get("rn_last")
            jobs = (info["jobs"] if info is not None else 0) + 1
        for si in range(first, len(stages)):
            eps2 = stages[si]
            final = si == len(stages) - 1
            r0 = r0_first if si == first else None
            rn_last = rn_resume if si == first else None
            eta_last = None
            for k in range(max_iter):
                t_step = time.time()
                ru, rp = self.residual(u, p, m3, eps2)
                rn = np.sqrt(ru.inner(ru) + rp.inner(rp))
                if r0 is None:
                    r0 = max(rn, 1e-300)
                if getattr(self.solver, "forcing", False):
                    # the linear solve no more accurate than Newton's method can use (Eisenstat
                    # and Walker): loose while the residual falls slowly, tight once it falls fast,
                    # and no tighter than half of what is left to this stage's tolerance (their
                    # safeguard against oversolving, up to 0.1).  A first step that takes the
                    # residual of a nearly linear stage down by 100 asked 9e-5 of the second
                    # otherwise, where 0.05 ended the stage: 300 Krylov iterations at 2 km
                    eta = (self.solver.rtol_loose if rn_last is None else
                           float(np.clip(0.9 * (rn / rn_last) ** 2, self.solver.rtol_tight, self.solver.rtol_loose)))
                    left = max((rtol if final else 1e-3) * r0, floor) / max(rn, 1e-300)
                    eta = max(eta, min(0.5 * left, 0.1))
                    # and no more than ten times tighter than the step before: a first step that
                    # only takes out what the start violates (a state interpolated to a refined
                    # mesh against the penalties: one Krylov iteration, the residual down by 3000)
                    # says nothing of the next (1.1e-5 was asked of it: 300 iterations for a
                    # step that took the residual down by 4 %)
                    if eta_last is not None:
                        eta = max(eta, 0.1 * eta_last)
                    self.solver.rtol = eta_last = eta
                    rn_last = rn
                if self.verbose and final:
                    print("    newton %2d: |r| %.3e (%.1e)" % (k, rn, rn / r0), flush=True)
                if rn <= max((rtol if final else 1e-3) * r0, floor):
                    break
                if patience is not None and k >= patience and rn > 0.1 * r0:
                    if unsaved is not None:
                        self._ck_write(u, p, **unsaved)
                    raise RuntimeError("Newton made no headway in %d iterations" % k)
                if ck is not None and ck.get("budget_end") is not None and last_step is not None:
                    # the step ahead judged by the last one, its solve longer by the digits a
                    # tighter tolerance asks for; rank 0's clock, every rank the same answer
                    more = 1.0
                    if getattr(self.solver, "forcing", False):
                        more = max(1.0, np.log(self.solver.rtol) / np.log(last_step["rtol"]))
                    need = last_step["setup"] + 1.25 * more * last_step["solve"] + last_step["rest"]
                    if self.comm.bcast(time.time() + need > ck["budget_end"] if self.comm.rank == 0 else None, root=0):
                        if unsaved is not None:
                            self._ck_write(u, p, **unsaved)
                        raise ForwardStopped("stopped after %d Newton steps, in stage %d of %d (the next would not end "
                                             "within the job)" % (its, si + 1, len(stages)))
                f0, s0 = self.counters["factor_s"], self.counters["solve_s"]
                if ck is not None and ck.get("budget_end") is not None and hasattr(self.solver, "deadline"):
                    # the linear solve gives up what it has when the job is nearly over: the
                    # step is then an inexact one, and it is kept
                    self.solver.deadline = ck["budget_end"] - (60.0 if last_step is None else 1.5 * last_step["rest"] + 20.0)
                J = self.linearization(u, p, m3, eps2)
                self._factorize(J)
                rhs = self.generate_state()
                self.join(ru, rp, rhs)
                rhs.scale(-1.0)
                d = self.generate_state()
                self._solve(d, rhs)
                du, dp = self.split(d)
                # the step: Newton's whole one if it takes the residual down by ``self.good_step``;
                # if not, shorter ones are tried as long as they do better, and the best is kept
                # (far from the solution a whole step often lowers the residual by a few percent
                # where half of it lowers it by half)
                alpha, best, tried = 1.0, None, {}
                for _ in range(12):
                    ut, pt = u.copy().axpy(alpha, du), p.copy().axpy(alpha, dp)
                    rut, rpt = self.residual(ut, pt, m3, eps2)
                    rt = np.sqrt(rut.inner(rut) + rpt.inner(rpt))
                    tried[alpha] = rt
                    if best is not None and rt >= best[0] and best[0] < (1.0 - 1e-4 * best[1]) * rn:
                        break                                    # shorter is worse: the best so far
                    if best is None or rt < best[0]:
                        best = (rt, alpha, ut, pt)
                    if rt < min(self.good_step, 1.0 - 1e-4 * alpha) * rn:
                        break
                    alpha *= 0.5
                # where the whole step was refused and half of it taken: one more trial at the least of
                # the parabola through the squared residual at 0, 1/2 and 1, when it lies between them
                # (at 2 km in the last stage of the continuation every step was halved, 25 % a step)
                if best[1] == 0.5 and 1.0 in tried:
                    c0, ch, c1 = rn * rn, tried[0.5] ** 2, tried[1.0] ** 2
                    qa = 2.0 * (c1 - 2.0 * ch + c0)
                    qb = (c1 - c0) - qa
                    if qa > 0.0:
                        a_ = -qb / (2.0 * qa)
                        if 0.55 <= a_ <= 0.95:
                            ut, pt = u.copy().axpy(a_, du), p.copy().axpy(a_, dp)
                            rut, rpt = self.residual(ut, pt, m3, eps2)
                            rt = np.sqrt(rut.inner(rut) + rpt.inner(rpt))
                            tried[a_] = rt
                            if rt < best[0]:
                                best = (rt, a_, ut, pt)
                alpha, ut, pt = best[1:]
                if self.verbose and final and alpha < 1.0:
                    print("      step shortened to %.3g of Newton's (residual %s)"
                          % (alpha, ", ".join("%.3g at %.3g" % (v / rn, k) for k, v in sorted(tried.items(), reverse=True))),
                          flush=True)
                u, p = ut, pt
                its += 1
                self.counters["newton"] += 1
                if ck is not None:
                    # the iterate is written where the solve stops (here, or before its next step)
                    # and after every ``every`` steps where that was asked for: a file a rank
                    # after each step was 547 GB a step on 4096 ranks
                    unsaved = dict(done=False, stages=stages, stage=si, r0=float(r0), newton=its,
                                   seconds=t_before + time.time() - t0, jobs=jobs, rn_last=float(rn))
                    if ck.get("every") and its % ck["every"] == 0:
                        self._ck_write(u, p, **unsaved)
                        unsaved = None
                    # rank 0's clock: every rank stops at the same step
                    if getattr(self.solver, "timed_out", False) or self.comm.bcast(
                            ck["deadline"] is not None and time.time() > ck["deadline"] if self.comm.rank == 0 else None, root=0):
                        if unsaved is not None:
                            self._ck_write(u, p, **unsaved)
                        raise ForwardStopped("stopped after %d Newton steps, in stage %d of %d"
                                             % (its, si + 1, len(stages)))
                last_step = dict(setup=self.counters["factor_s"] - f0, solve=self.counters["solve_s"] - s0,
                                 rtol=float(getattr(self.solver, "rtol", 1e-6)))
                last_step["rest"] = time.time() - t_step - last_step["setup"] - last_step["solve"]
            else:
                if final:
                    if unsaved is not None:
                        self._ck_write(u, p, **unsaved)
                    raise RuntimeError("Newton did not converge in %d iterations" % max_iter)
        self.join(u, p, state)
        self._state0 = state.copy()
        if remember:
            self._m0 = x[PARAMETER].copy()               # the parameter of that state
        self.last_forward = dict(seconds=t_before + time.time() - t0, newton=its, stages=len(stages),
                                 residual=float(rn / r0), residual_norm=float(rn), loads_norm=float(self.rest_residual(m3)))
        if ck is not None:
            self.last_forward.update(jobs=jobs, krylov=ck.get("krylov", [])
                                     + [int(i) for i in getattr(self.solver, "iterations", [])])
            self._ck_write(u, p, done=True, stages=stages, stage=len(stages) - 1, r0=float(r0), newton=its,
                           seconds=self.last_forward["seconds"], residual=self.last_forward["residual"], jobs=jobs)
        return state

    # ------------------------------------------------- the inverse problem
    def _at(self, x):
        """Make the Jacobian at ``x``'s state and parameter current (factorized)."""
        key = (float(x[STATE].inner(x[STATE])), float(x[PARAMETER].inner(x[PARAMETER])))
        if self._lin is None or self._lin["key"] != key:
            u, p = self.split(x[STATE])
            m3 = self.to_bed(x[PARAMETER])
            J = self.linearization(u, p, m3)
            self._factorize(J)
            if getattr(self.solver, "forcing", False):
                self.solver.rtol = self.solver.rtol_tight       # the adjoint and incremental solves
            # (the rate factor is the parameter's with shelf_rheology: it is kept with the point)
            self._lin = {"key": key, "J": J, "u": u, "p": p, "m3": m3, "B": self.Bfield.copy()}
            self._recycled = None                               # a new Jacobian: nothing to recycle
        elif getattr(self, "_factored", None) is not self._lin["J"]:
            # a forward solve in between (a line search) factorized another matrix
            self._restore_B()
            self._factorize(self._lin["J"])
        return self._lin

    def _restore_B(self):
        """The rate factor of the linearization point (with ``shelf_rheology`` a forward solve at
        another parameter, a line search's, set its own)."""
        if self.shelf_rheology and self._lin is not None:
            self.Bfield.array[:] = self._lin["B"].array

    def _recycling(self):
        """Whether the adjoint and incremental solves recycle (``hessian_recycle``)."""
        sv = self.solver
        return int(self.hessian_recycle or 0) > 0 and hasattr(sv, "deflate_recycle") and hasattr(sv, "_defl_U")

    def _solve_at_point(self, x, b, rtol=None):
        """``J x = b`` with this point's Jacobian, from the solver's own settings, or (``hessian_recycle``) as
        GCRO-DR keeping that many vectors from the last solve at this point and for the next; ``rtol``: a looser
        tolerance than the solver's tight one."""
        sv = self.solver
        if not self._recycling():
            if rtol is None:
                self._solve(x, b, incremental=True)
                return
            t0, tight = time.time(), sv.rtol_tight
            sv.rtol = float(rtol)
            try:
                sv.solve(x, b)
            finally:
                sv.rtol = tight
            self.counters["solves"] += 1
            self.counters["solve_s"] += time.time() - t0
            return
        own = (sv.deflate, sv.deflate_recycle, sv._defl_U, sv._defl_Ut, sv.rtol)
        t0 = time.time()
        sv.deflate, sv.deflate_recycle = int(self.hessian_recycle), True
        sv._defl_U, sv._defl_Ut = self._recycled if self._recycled is not None else (None, None)
        if rtol is not None:
            sv.rtol = float(rtol)
        try:
            sv.solve(x, b)
            self._recycled = (sv._defl_U, sv._defl_Ut)
        finally:
            sv.deflate, sv.deflate_recycle, sv._defl_U, sv._defl_Ut, sv.rtol = own
        self.counters["solves"] += 1
        self.counters["solve_s"] += time.time() - t0

    def solveAdj(self, adj, x, adj_rhs):
        self._at(x)
        self.counters["adjoint"] += 1
        if self._recycling():
            self._solve_at_point(adj, adj_rhs)   # J is symmetric
        else:
            self._solve(adj, adj_rhs)
        return adj

    def evalGradientParameter(self, x, out):
        """``C^T lambda``: the friction's derivative in the parameter, tested with the
        adjoint velocity, on the bed; then onto the footprint."""
        u, p = self.split(x[STATE])
        lu, lp = self.split(x[ADJOINT])
        m3 = self.to_bed(x[PARAMETER])
        loc = self._loc(u, p, m3, lu, lp)
        g3 = assemble_boundary_vector(self.Vf, self.bed_batches.groups,
                                      self.bed_kernel.element_vectors(M, loc))
        self.from_bed(g3, out)
        if self.shelf_rheology:
            # the rate factor's derivative, B = B0 exp(Pshelf m): Pshelf^T (B * dR/dB^T lambda)
            gB = assemble_vector(self.Vs, self.batches.groups,
                                 self.kernel.element_vectors(B, loc, params=(self.eps2,)), self.ne)
            gB.array[:] *= self.Bfield.array
            gt = self.Vm.vector()
            self.Pshelf.MultTranspose(gB.hypre, gt.hypre)
            out.axpy(1.0, gt)
        return out

    def setLinearizationPoint(self, x, gauss_newton_approx=False):
        lin = self._at(x)
        if "C" not in lin:
            self._restore_B()
            loc = self._loc(lin["u"], lin["p"], lin["m3"])
            # the domain part is zero (only the bed sees the friction); the boundary entries
            # are folded in as in the Jacobian, which also serves ranks without a bed face
            bb, bk = self.base_batches, self.base_kernel
            C3 = assemble_matrix_csr(self.Vv, self.Vf, self.batches.groups,
                                     self.kernel.element_matrices_or_chunks(V, M, loc, params=(self.eps2,)), self.ne,
                                     boundary=(bb.tables(self.Vv), bb.tables(self.Vf), bk.element_matrices(V, M, loc)))
            lin["C"] = mfem.ParMult(C3, self.P2to3)
            lin["C3"] = C3
            if self.shelf_rheology:
                # the shelves' stiffness: dR/dB diag(B) Pshelf
                CB = assemble_matrix_csr(self.Vv, self.Vs, self.batches.groups,
                                         self.kernel.element_matrices_or_chunks(V, B, loc, params=(self.eps2,)), self.ne)
                import scipy.sparse as sp

                DP = scipy_to_hypre((sp.diags(np.asarray(lin["B"].array)) @ self._Pshelf_csr).tocsr(),
                                    col_starts=self._Pshelf_cols)
                CBP = mfem.ParMult(CB, DP)
                lin["C"] = take_ownership(mfem.Add(1.0, lin["C"], 1.0, CBP))
                lin["CB"] = (CB, DP, CBP)
        self.gauss_newton_approx = bool(gauss_newton_approx)
        if not self.gauss_newton_approx:
            raise NotImplementedError("the full Hessian blocks: use gauss_newton_approx=True")

    def solveIncremental(self, out, rhs, is_adj, rel_tolerance=None):
        """``J out = rhs`` (``J = J^T``).  ``rel_tolerance``: where looser than an iterative
        solver's own (``rtol_tight``), the solve stops there (the library's Newton-CG asks
        for it through ``ReducedHessian.set_accuracy``, ``cg_incremental_tolerance``)."""
        self._at_check()                           # the solver holds this point's Jacobian
        self.counters["incremental"] += 1
        tight = getattr(self.solver, "rtol_tight", None)
        loose = rel_tolerance and tight is not None and float(rel_tolerance) > tight
        self._solve_at_point(out, rhs, rtol=float(rel_tolerance) if loose else None)
        return out

    def apply_ij(self, i, j, dir, out):
        C = self._lin["C"]
        if (i, j) == (ADJOINT, PARAMETER):
            cu = self.Vv.vector()
            C.Mult(dir.hypre, cu.hypre)
            out.zero()
            out.array[:self.nv] = cu.array
            return out
        if (i, j) == (PARAMETER, ADJOINT):
            C.MultTranspose(self.velocity(dir).hypre, out.hypre)
            return out
        raise NotImplementedError("block (%d, %d) under Gauss-Newton is zero" % (i, j))

    def block_is_zero(self, i, j):
        return self.gauss_newton_approx and (i, j) not in ((ADJOINT, PARAMETER), (PARAMETER, ADJOINT))

    def misfit_hessian_block(self, misfit, M, batch=None):
        """The Gauss-Newton misfit Hessian applied to the columns of ``M`` (``(n_param, k)``,
        numpy): ``C^T J^{-1} B^T W B J^{-1} C M`` with every solve a block solve of the
        factorization at the linearization point.  One rank, the direct solver.  ``batch``
        columns are solved at a time: 64, or fewer where the state is large (a block solve
        holds about six arrays of ``batch`` states on the card beside the factors)."""
        import cupy as cp

        if batch is None:
            batch = max(4, min(64, int(2.4e8 // (self.nv + self.np))))

        lin = self._lin
        if "Cs" not in lin:
            lin["Cs"] = hypre_to_scipy(lin["C"]).tocsr()
            lin["Bs"], lin["w"] = misfit.scipy_BW()
        Cs, Bs, w = lin["Cs"], lin["Bs"], lin["w"]
        self._at_check()
        out = np.zeros_like(M)
        n = self.nv + self.np
        for a in range(0, M.shape[1], batch):
            cols = slice(a, min(a + batch, M.shape[1]))
            Cm = Cs @ M[:, cols]
            R = np.zeros((n, Cm.shape[1]))
            R[:self.nv] = -Cm
            X = self.solver.solve_many(cp.asarray(R, order="F"))           # u_hat = -J^{-1} C m
            Xu = cp.asnumpy(X[:self.nv])
            W = Bs.T @ (w[:, None] * (Bs @ Xu))
            R[:] = 0.0
            R[:self.nv] = -W
            L = self.solver.solve_many(cp.asarray(R, order="F"))           # p_hat = -J^{-T} W u_hat
            out[:, cols] = Cs.T @ cp.asnumpy(L[:self.nv])
            self.counters["incremental"] += 2 * Cm.shape[1]
        return out

    def misfit_hessian_sqrt_block(self, misfit, Z, batch=None):
        """``C^T J^{-1} B^T W^{1/2} Z`` for white columns ``Z`` (``(n_data, k)``, numpy): vectors whose
        covariance is the Gauss-Newton misfit Hessian, by one block solve each (the right-hand
        sides of posterior samples that do not need a factor of the Hessian)."""
        if batch is None:
            batch = max(4, min(64, int(2.4e8 // (self.nv + self.np))))
        lin = self._lin
        if "Cs" not in lin:
            lin["Cs"] = hypre_to_scipy(lin["C"]).tocsr()
            lin["Bs"], lin["w"] = misfit.scipy_BW()
        Cs, Bs, w = lin["Cs"], lin["Bs"], lin["w"]
        self._at_check()
        out = np.zeros((Cs.shape[1], Z.shape[1]))
        n = self.nv + self.np
        if not hasattr(self.solver, "solve_many"):
            # a solver without block solves (the matrix-free one): a solve a column
            rhs, sol = self.generate_state(), self.generate_state()
            for k in range(Z.shape[1]):
                rhs.array[:] = 0.0
                rhs.array[:self.nv] = Bs.T @ (np.sqrt(w) * Z[:, k])
                self._solve(sol, rhs, incremental=True)
                out[:, k] = Cs.T @ np.asarray(sol.array[:self.nv])
                self.counters["incremental"] += 1
            return out
        import cupy as cp                     # the block solves alone: the branch above needs none

        for a in range(0, Z.shape[1], batch):
            cols = slice(a, min(a + batch, Z.shape[1]))
            R = np.zeros((n, Z[:, cols].shape[1]))
            R[:self.nv] = Bs.T @ (np.sqrt(w)[:, None] * Z[:, cols])
            L = self.solver.solve_many(cp.asarray(R, order="F"))
            out[:, cols] = Cs.T @ cp.asnumpy(L[:self.nv])
            self.counters["incremental"] += Z[:, cols].shape[1]
        return out

    def _at_check(self):
        if getattr(self, "_factored", None) is not self._lin["J"]:
            self._restore_B()
            self._factorize(self._lin["J"])

    # ----------------------------------------------------------- quantities
    def surface_nodes(self):
        """The nodes of the Q2 velocity on the upper surface that this rank owns: ``idx``
        (their indices in a velocity component's block of true dofs), ``xyz`` and ``area``,
        the row sums ``int phi_i ds`` of the surface mass matrix (km^2; for Q2 these are
        Simpson's weights, all positive)."""
        if not hasattr(self, "_surface"):
            bb = get_boundary_batches(self.mesh, self.qdeg, [an.Columns.SURFACE], self.comm, space=self.Vv)
            k = BoundaryKernel(lambda u, p, m, b, v, q, x, n: v.val[0], self.spaces, bb)
            loc = self._loc(self.Vv.vector(), self.Vs.vector(), self.Vf.vector())
            a = assemble_boundary_vector(self.Vv, bb.groups, k.element_vectors(V, loc))
            ns = self.nv // 3
            area = np.array(a.array[:ns])
            idx = np.nonzero(area != 0.0)[0]
            if np.any(area[idx] <= 0.0):
                raise RuntimeError("a surface node with a negative area: a surface face too distorted for the row-sum rule")
            X = hm.FunctionSpace.H1(self.mesh, self.order).coordinates()
            self._surface = dict(idx=idx, xyz=X[idx], area=area[idx])
        return self._surface

    def flux_vector(self, region="all", faces=None):
        """``f`` with ``RHO_ICE f . u`` the ice mass flux (Gt/a) out through the margins facing
        the ocean in ``region`` (one of ``REGIONS``): rho int u . n ds.  ``faces``: the
        boundary attributes of the margins (all that face the ocean: the grounded ice's and
        the shelves' calving fronts)."""
        faces = tuple(a for a in (faces or (an.Columns.MARINE, an.Columns.FRONT)) if a in getattr(self, "attrs", {an.Columns.MARINE}))
        if not hasattr(self, "_flux_vecs"):
            self._flux_vecs = {}
        if (region, faces) not in self._flux_vecs:
            if not faces:
                self._flux_vecs[(region, faces)] = self.Vv.vector()
                return self._flux_vecs[(region, faces)]
            bb = get_boundary_batches(self.mesh, self.qdeg, list(faces), self.comm, space=self.Vv)
            k = BoundaryKernel(lambda u, p, m, b, v, q, x, n: jnp.dot(v.val, n) * region_weight(region, x),
                               self.spaces, bb)
            loc = self._loc(self.Vv.vector(), self.Vs.vector(), self.Vf.vector())
            self._flux_vecs[(region, faces)] = assemble_boundary_vector(self.Vv, bb.groups, k.element_vectors(V, loc))
        return self._flux_vecs[(region, faces)]

    def mass_flux(self, s, region="all"):
        """Ice mass flux (Gt/a) out through the margins facing the ocean in ``region``."""
        return RHO_ICE * self.flux_vector(region).inner(self.velocity(s))

    def _node_normals(self, batches):
        """One normal a node for the lumped penalty on ``u . n`` at the bed: each bed face's normal at
        its nodes replaced, in ``batches`` (the Gauss-Lobatto rule at the faces' nodes), by the mean of
        the normals of all the bed faces at the node, weighted as the rule weighs them and summed over
        the ranks that share the node.

        With the faces' own normals a node where faces of different slopes meet takes one penalty a
        face: at a corner of four, ``u`` normal to four planes, which only ``u = 0`` is, so the
        piecewise bilinear bed locks the ice at the cells' corners (and along their edges to one
        direction) with the penalty's 1e6.  At 2 km the bed under the Siple Coast's ice streams slid
        at 24 m/a at the corners and 63 m/a at the cells' centres (Totten Glacier: 9 and 121), a drag
        that no friction offsets.  One normal a node (the mass-consistent normal of Engelman, Sani
        and Gresho, 1982) leaves the ice free to slide along the bed, and the penalty a rank-one
        block a node, as the matrix-free solver's frame of the bed has it.  Land margins (faces
        within 60 degrees of the vertical) keep their no-slip penalty and do not enter the means.
        Returns the largest angle (degrees) between a face's normal and its node's."""
        fes = self.Vv.fes
        gf = mfem.ParGridFunction(fes)
        gf.Assign(0.0)
        _host_copy(gf, write=True)
        acc = gf.GetDataArray()
        picks = []
        for g, t in zip(batches.groups, batches.tables(self.Vv)):
            if g.ne == 0:
                picks.append(None)
                continue
            loc = np.argmax(t.N, axis=2)                          # the element's node at each point
            if not np.allclose(np.take_along_axis(t.N, loc[..., None], axis=2), 1.0, atol=1e-10):
                raise RuntimeError("the penalty's rule is not at the elements' nodes")
            rows = np.arange(g.ne)[:, None]
            vd = np.stack([t.edofs[rows, k * t.nd + loc] for k in range(3)], axis=-1)   # (ne, nq, 3)
            bed = g.nor[..., 2] < -0.5
            wn = g.wdet[..., None] * g.nor
            for k in range(3):
                np.add.at(acc, vd[..., k][bed], wn[..., k][bed])
            picks.append((bed, vd))
        tv = gf.ParallelAssemble()                                # the sums over the ranks (P^T)
        gf.Distribute(tv)
        _host_copy(gf)
        acc = gf.GetDataArray()
        turn = 0.0
        for g, p in zip(batches.groups, picks):
            if p is None:
                continue
            bed, vd = p
            nb = acc[vd[bed]]
            nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-300)
            if nb.size:
                turn = max(turn, float(np.degrees(np.arccos(np.clip(np.min(np.sum(nb * g.nor[bed], axis=-1)), -1.0, 1.0)))))
            g.nor[bed] = nb
        turn = self.comm.allreduce(turn, op=MPI.MAX)
        if self.verbose:
            print("  penalty: one normal a node at the bed (faces' normals turned by up to %.2f degrees)" % turn, flush=True)
        return turn

    def _gauss_node_normals(self, batches, attrs):
        """One normal field for the penalty on the faces' Gauss rule (``penalty="consistent"``,
        ``penalty_normals="node"``): the bed nodes' mean normals, as ``_node_normals`` makes them for the
        rule at the nodes (the faces' normals weighted as that rule weighs them, summed over the faces and
        the ranks at a node), made unit vectors, interpolated at every Gauss point of a bed face by the
        velocity's basis and made unit vectors again; written into ``batches`` (the Gauss rule's) before
        their kernel is built.

        With the faces' own normals the Gauss points of the faces that meet at a corner ask ``u . n = 0``
        of four different normals near it, and the corners lock as with the rule at the nodes (20 km:
        under the Siple Coast's streams the bed slid at 169 m/a at the corners and 325 at the centres).
        The interpolated field is continuous across the faces.  The friction's tangential part takes the
        same normal.  Returns the largest angle (degrees) between a face's normal and the field."""
        nodal = get_boundary_batches(self.mesh, nodal_rule(self.order), attrs, self.comm, space=self.Vv)
        gf = mfem.ParGridFunction(self.Vv.fes)
        gf.Assign(0.0)
        _host_copy(gf, write=True)
        acc = gf.GetDataArray()
        for g, t in zip(nodal.groups, nodal.tables(self.Vv)):
            if g.ne == 0:
                continue
            loc = np.argmax(t.N, axis=2)                          # the element's node at each point
            if not np.allclose(np.take_along_axis(t.N, loc[..., None], axis=2), 1.0, atol=1e-10):
                raise RuntimeError("the nodal rule is not at the elements' nodes")
            rows = np.arange(g.ne)[:, None]
            vd = np.stack([t.edofs[rows, k * t.nd + loc] for k in range(3)], axis=-1)   # (ne, nq, 3)
            bed = g.nor[..., 2] < -0.5
            wn = g.wdet[..., None] * g.nor
            for k in range(3):
                np.add.at(acc, vd[..., k][bed], wn[..., k][bed])
        tv = gf.ParallelAssemble()                                # the sums over the ranks (P^T)
        gf.Distribute(tv)
        _host_copy(gf)
        unit = np.array(gf.GetDataArray(), copy=True).reshape(3, -1)   # ordered by nodes: the x, y, z blocks
        nrm = np.sqrt((unit * unit).sum(axis=0))
        unit = (unit / np.where(nrm > 0.0, nrm, 1.0)).ravel()
        turn = 0.0
        for g, t in zip(batches.groups, batches.tables(self.Vv)):
            if g.ne == 0:
                continue
            bed = g.nor[..., 2] < -0.5
            if not bed.any():
                continue
            nq = np.einsum("eqj,ecj->eqc", t.N, unit[t.edofs.reshape(g.ne, 3, t.nd)])
            nq /= np.maximum(np.linalg.norm(nq, axis=-1, keepdims=True), 1e-300)
            turn = max(turn, float(np.degrees(np.arccos(np.clip(np.min(np.sum(nq[bed] * g.nor[bed], axis=-1)), -1.0, 1.0)))))
            g.nor[bed] = nq[bed]
        turn = self.comm.allreduce(turn, op=MPI.MAX)
        if self.verbose:
            print("  penalty: the Gauss rule on the node normals' field (faces' normals turned by up to %.2f degrees)" % turn,
                  flush=True)
        return turn

    def soften_grounded(self, pts):
        """The rate factor of the grounded ice times ``exp(theta)``, ``theta`` linear between the
        points ``pts`` (``(k, 3)``: x, y in km, theta), the nearest of them outside; on the
        shelves it is left to the temperature's and their own parameter (``_set_rheology``).
        Robin's temperature of the columns has no strain heating: the margins of the fast
        streams stay as stiff as the cold ice beside them, and where the bed carries almost
        none of the driving stress (the Siple Coast, Pine Island, Thwaites, Recovery: 1 % of it
        at 2 km) the margins hold the streams to a tenth of the observed speed whatever the
        friction (tools/calibrate.py, which calibrates ``theta`` there).  Returns theta's least
        and largest at this mesh's nodes."""
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        X = self.Vs.coordinates()[:, :2]
        th = LinearNDInterpolator(pts[:, :2], pts[:, 2])(X)
        far = ~np.isfinite(th)
        if far.any():
            th[far] = NearestNDInterpolator(pts[:, :2], pts[:, 2])(X[far])
        th[self.floating_points(X)] = 0.0
        self.B0.array[:] *= np.exp(th)
        self.Bfield.array[:] *= np.exp(th)
        lo = self.comm.allreduce(float(th.min()) if th.size else np.inf, op=MPI.MIN)
        hi = self.comm.allreduce(float(th.max()) if th.size else -np.inf, op=MPI.MAX)
        return lo, hi

    def grounded_points(self, xy):
        """Whether each point ``(n, 2)`` (km) touches a cell of grounded ice: inside it, or on
        its edges (the grounding line's nodes are grounded)."""
        return touches_grounded(self.columns.grid, xy)

    def floating_points(self, xy):
        """Whether each point ``(n, 2)`` (km) lies on the shelves alone (no grounded cell touches it)."""
        return ~self.grounded_points(xy)

    def gl_flux_vector(self, region="all"):
        """``f`` with ``RHO_ICE f . u`` the ice mass flux (Gt/a) across the grounding line in
        ``region``, from the grounded ice into the shelves (``make_gl_flux_density``)."""
        if not hasattr(self, "_gl_vecs"):
            self._gl_vecs = {}
        if region not in self._gl_vecs:
            chi = self.Vs.vector()
            chi.array[:] = self.grounded_points(self.Vs.coordinates()[:, :2]).astype(float)
            loc = self._loc(self.Vv.vector(), self.Vs.vector(), self.Vf.vector())
            loc[B] = self.Vs.local_values(chi, device=True)
            k = QuadratureKernel(make_gl_flux_density(region), self.spaces, self.batches)
            self._gl_vecs[region] = assemble_vector(self.Vv, self.batches.groups, k.element_vectors(V, loc), self.ne)
        return self._gl_vecs[region]

    def qoi_names(self):
        """The predictions, in each of ``REGIONS``: the flux through the margins facing the ocean
        (``<region>``; with shelves their calving fronts and the grounded margins that meet the
        sea), and with shelves the flux across the grounding line into them (``gl_<region>``),
        the discharge of the grounded ice (``discharge_<region>``: across the grounding line and
        through the grounded margins that meet the sea, the quantity of Rignot et al. 2019 and
        Davison et al. 2023) and the calving flux (``calving_<region>``, through the shelves'
        fronts)."""
        out = list(REGIONS)
        if self.has_shelves:
            out += ["gl_" + r for r in REGIONS] + ["discharge_" + r for r in REGIONS] + ["calving_" + r for r in REGIONS]
        return out

    def qoi_vector(self, name):
        if name.startswith("gl_"):
            return self.gl_flux_vector(name[3:])
        if name.startswith("calving_"):
            return self.flux_vector(name[8:], faces=(an.Columns.FRONT,))
        if name.startswith("discharge_"):
            r = name[10:]
            if not hasattr(self, "_discharge_vecs"):
                self._discharge_vecs = {}
            if r not in self._discharge_vecs:
                f = self.gl_flux_vector(r).copy()
                f.axpy(1.0, self.flux_vector(r, faces=(an.Columns.MARINE,)))
                self._discharge_vecs[r] = f
            return self._discharge_vecs[r]
        return self.flux_vector(name)

    def qoi(self, s, name):
        """The prediction ``name`` (one of ``qoi_names``), Gt/a."""
        return RHO_ICE * self.qoi_vector(name).inner(self.velocity(s))

    def summary(self):
        return dict(elements=int(self.mesh.GetGlobalNE()), velocity_dofs=int(self.Vv.fes.GlobalTrueVSize()),
                    pressure_dofs=int(self.Vs.fes.GlobalTrueVSize()), parameters=int(self.Vm.fes.GlobalTrueVSize()),
                    refine=self.refine, order=self.order, friction_order=self.friction_order, ranks=self.comm.size,
                    setup_s=self.t_setup, shelves=self.has_shelves,
                    floating_columns=int(self.columns.floating.sum()) * 4 ** self.refine if self.has_shelves else 0)


# --------------------------------------------------------- linear solvers
def have_cudss():
    """Whether NVIDIA's cuDSS can be had here, through nvmath-python (``gpu_direct.py``).  On
    the cards of another vendor it cannot: the solver there is ``matrixfree.py``, with its
    collapsed problem on the host."""
    import importlib.util

    return importlib.util.find_spec("nvmath") is not None


class BlockFGMRES:
    """FGMRES on the monolithic Jacobian, right-preconditioned by the block lower
    triangular ``[[A, 0], [B, -S]]^{-1}``: for the velocity block, every rank's diagonal
    block factorized by cuDSS on its GPU (``BlockJacobiCuDSS``), and for the Schur
    complement an AMG V-cycle on the viscosity-weighted pressure mass ``M_{1/eta}``, the
    standard choice for variable-viscosity Stokes.  For meshes too large for one
    factorization; use it with ``IceSheet(partition="columns")``."""

    def __init__(self, problem, rtol=1e-6, maxit=1000, kdim=200, block_precision="single"):
        self.pb = problem
        self.block_precision = block_precision
        self.comm = problem.comm
        self.rtol, self.maxit, self.kdim = rtol, maxit, kdim
        self.iterations = []
        self.times = {"setup": 0.0, "solve": 0.0}
        self._block = None

    def factorize(self, J):
        t0 = time.time()
        pb = self.pb
        A, Bt, Bd = pb._keep_blocks
        u, p, m3, eps2 = pb._block_state
        S = pb.pressure_mass(u, p, m3, eps2)
        # one block solver for the run: the pattern does not change, so a new Jacobian is
        # a refactorization in place
        if self._block is None:
            self._block = BlockJacobiCuDSS(A, self.block_precision)
        else:
            self._block.update(A)
        amgS = mfem.HypreBoomerAMG(S)
        amgS.SetPrintLevel(0)
        negS = mfem.ScaledOperator(amgS, -1.0)
        self.offsets = mfem.intArray([0, pb.nv, pb.nv + pb.np])
        P = mfem.BlockLowerTriangularPreconditioner(self.offsets)
        P.SetDiagonalBlock(0, self._block)
        P.SetBlock(1, 0, Bd)
        P.SetDiagonalBlock(1, negS)
        solver = mfem.FGMRESSolver(self.comm)
        solver.SetOperator(J)
        solver.SetPreconditioner(P)
        solver.SetRelTol(self.rtol)
        solver.SetAbsTol(0.0)
        solver.SetMaxIter(self.maxit)
        solver.SetKDim(self.kdim)
        solver.SetPrintLevel(0)
        self._keep = (J, A, Bt, Bd, S, amgS, negS, P)       # MFEM holds raw pointers to these
        self.solver = solver
        self.times["setup"] += time.time() - t0
        return self

    def solve(self, x, b):
        t0 = time.time()
        x.zero()
        self.solver.Mult(b.hypre, x.hypre)
        self.iterations.append(int(self.solver.GetNumIterations()))
        if not self.solver.GetConverged() and self.comm.rank == 0:
            print("    FGMRES did not converge: %d iterations, final norm %.2e"
                  % (self.solver.GetNumIterations(), self.solver.GetFinalNorm()), flush=True)
        self.times["solve"] += time.time() - t0
        return x

    def describe(self):
        it = np.array(self.iterations) if self.iterations else np.zeros(1)
        return {"solver": "fgmres, subdomain factorizations", "rtol": self.rtol, "solves": len(self.iterations),
                "iterations_mean": float(it.mean()), "iterations_max": int(it.max()),
                "iterations": [int(i) for i in self.iterations], "times": dict(self.times)}


class BlockJacobiCuDSS(mfem.PyOperator):
    """Block Jacobi for the velocity block: the rank's diagonal block, factorized by cuDSS
    on the rank's GPU, applied to the rank's part of a vector.  With a partition by whole
    columns (``IceSheet(partition="columns")``) the strong vertical coupling of the thin
    ice is inside the blocks and FGMRES only has the horizontal coupling between
    subdomains to resolve."""

    def __init__(self, A, precision="single"):
        import gpu_direct

        n = A.Height()
        mfem.PyOperator.__init__(self, n)
        # a preconditioner: single-precision factors (half the memory) are as good here;
        # the velocity block is symmetric positive definite, so Cholesky
        self.solver = gpu_direct.CuDSSDirect(MPI.COMM_SELF, precision=precision, ir_max=0 if precision == "single" else 6,
                                             spd=True)
        self.solver.factorize(A)
        self.x, self.y = _Host(n), _Host(n)
        self._A = A

    def update(self, A):
        """Refactorize for a new matrix of the same pattern."""
        self.solver.factorize(A)
        self._A = A

    def Mult(self, xin, yout):
        self.x.array = np.asarray(xin.GetDataArray()).copy()
        self.solver.solve(self.y, self.x)
        yout.Assign(self.y.array)


class _Host:
    def __init__(self, n):
        self.array = np.zeros(n)


class ScipyDirect:
    """The monolithic system gathered to rank 0 and factorized by SuperLU: a host solve
    for small meshes, without a GPU."""

    def __init__(self, comm):
        self.comm = comm

    def factorize(self, J):
        import scipy.sparse as sp
        from scipy.sparse.linalg import splu

        loc = hypre_to_scipy(J)
        parts = self.comm.gather(loc, root=0)
        self.sizes = self.comm.allgather(loc.shape[0])
        if self.comm.rank == 0:
            self.lu = splu(sp.vstack(parts).tocsc())
        return self

    def solve(self, x, b):
        parts = self.comm.gather(np.asarray(b.array), root=0)
        sol = None
        if self.comm.rank == 0:
            sol = self.lu.solve(np.concatenate(parts))
            sol = np.split(sol, np.cumsum(self.sizes)[:-1])
        x.array[:] = self.comm.scatter(sol, root=0)
        return x


class SurfaceVelocityMisfit:
    """Horizontal surface velocity at points, independent Gaussian noise per datum:
    ``1/2 sum ((B u - d) / sigma)^2``."""

    def __init__(self, problem, targets, data_xy, sigma, missing="warn"):
        self.problem = problem
        T = np.repeat(np.asarray(targets, float), 2, axis=0)
        comps = np.zeros((T.shape[0], 3))
        comps[0::2, 0] = 1.0
        comps[1::2, 1] = 1.0
        self.B = hm.assemblePointwiseObservation(problem.Vv, T, components=comps, missing=missing)
        self.d = self.B.scatter(np.asarray(data_xy, float).reshape(-1))
        w = np.repeat(1.0 / np.asarray(sigma, float) ** 2, 2)
        self.w = self.B.scatter(w)

    def located(self):
        """Which of the targets the mesh's point location found (it misses some in thin,
        steep elements; their rows of ``B`` are empty)."""
        return (np.asarray(self.B.owner) != np.iinfo(np.int32).max)[0::2]

    def _Bu(self, s):
        out = self.B.createVecLeft()
        self.B.mult(self.problem.velocity(s), out)
        return out

    def prediction(self, s):
        """The model's horizontal velocity at the data points, ``(n, 2)`` on rank 0."""
        v = self.B.gather(self._Bu(s))
        return None if v is None else np.asarray(v).reshape(-1, 2)

    def scipy_BW(self):
        """The observation matrix (scipy, velocity dofs to data) and the weights (one rank)."""
        import scipy.sparse as sp
        B = self.B
        Bs = sp.coo_matrix((B._vals, (B._rows, B._cols)), shape=(B.n_owned, self.problem.nv)).tocsr()
        return Bs, np.asarray(self.w.array)

    def cost(self, x):
        r = self._Bu(x[STATE]).axpy(-1.0, self.d)
        return 0.5 * self.problem.comm.allreduce(float(np.sum(self.w.array * r.array ** 2)), op=MPI.SUM)

    def grad(self, i, x, out):
        out.zero()
        if i == STATE:
            r = self._Bu(x[STATE]).axpy(-1.0, self.d)
            r.array[:] *= self.w.array
            gu = self.problem.Vv.vector()
            self.B.multTranspose(r, gu)
            out.array[:self.problem.nv] = gu.array
        return out

    def setLinearizationPoint(self, x, gauss_newton_approx=False):
        pass

    def apply_ij(self, i, j, dir, out):
        out.zero()
        if (i, j) == (STATE, STATE):
            r = self._Bu(dir)
            r.array[:] *= self.w.array
            gu = self.problem.Vv.vector()
            self.B.multTranspose(r, gu)
            out.array[:self.problem.nv] = gu.array
        return out

    def block_is_zero(self, i, j):
        return (i, j) != (STATE, STATE)


class SurfaceIntegralMisfit:
    """The paper's misfit: the integral over the upper surface of the squared mismatch of
    the horizontal velocity over its noise variance, ``1/2 int |B u - d|^2 / sigma^2 ds``,
    by the row-sum (Simpson) rule on the surface nodes of the Q2 velocity.  In matrix
    terms a diagonal noise covariance with entries ``sigma_i^2 / a_i``, ``a_i = int phi_i
    ds`` in km^2: the observations are a field, refined with the mesh, and what they say
    does not grow with the number of nodes (that of a plain sum over the nodes does).

    ``d`` (n, 2) and ``sigma`` (n,) at this rank's surface nodes
    (``problem.surface_nodes()``), ``have`` the nodes that have a datum, ``rows`` their
    places in the run's global data arrays."""

    def __init__(self, problem, d, sigma, have=None, rows=None, n_global=None):
        self.problem = problem
        sn = problem.surface_nodes()
        ns = problem.nv // 3
        have = np.ones(len(sn["idx"]), bool) if have is None else np.asarray(have, bool)
        self.idx = sn["idx"][have]
        self.n = len(self.idx)
        self.cols = np.concatenate([self.idx, ns + self.idx])          # the x block, then the y block
        d = np.asarray(d, float)[have]
        self.dvals = np.concatenate([d[:, 0], d[:, 1]])
        w = sn["area"][have] / np.asarray(sigma, float)[have] ** 2
        self.wvals = np.concatenate([w, w])
        self.rows = np.arange(self.n) if rows is None else np.asarray(rows)[have]
        self.n_global = problem.comm.allreduce(self.n, op=MPI.SUM) if n_global is None else int(n_global)

    def _Bu(self, s):
        return np.asarray(s.array)[self.cols]

    def prediction(self, s):
        """The model's horizontal surface velocity at the data, ``(n_global, 2)`` on rank 0."""
        comm = self.problem.comm
        v = self._Bu(s)
        parts = comm.gather((self.rows, v[:self.n], v[self.n:]), root=0)
        if comm.rank != 0:
            return None
        out = np.full((self.n_global, 2), np.nan)
        for rows, vx, vy in parts:
            out[rows, 0], out[rows, 1] = vx, vy
        return out

    def cost(self, x):
        r = self._Bu(x[STATE]) - self.dvals
        return 0.5 * self.problem.comm.allreduce(float(np.sum(self.wvals * r * r)), op=MPI.SUM)

    def grad(self, i, x, out):
        out.zero()
        if i == STATE:
            out.array[self.cols] = self.wvals * (self._Bu(x[STATE]) - self.dvals)
        return out

    def setLinearizationPoint(self, x, gauss_newton_approx=False):
        pass

    def apply_ij(self, i, j, dir, out):
        out.zero()
        if (i, j) == (STATE, STATE):
            out.array[self.cols] = self.wvals * self._Bu(dir)
        return out

    def block_is_zero(self, i, j):
        return (i, j) != (STATE, STATE)

    def scipy_BW(self):
        import scipy.sparse as sp
        n = len(self.cols)
        Bs = sp.coo_matrix((np.ones(n), (np.arange(n), self.cols)), shape=(n, self.problem.nv)).tocsr()
        return Bs, self.wvals
