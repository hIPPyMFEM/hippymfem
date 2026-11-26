# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""An adapted mesh of columns: a balanced quadtree of cells over a fine Bedmap3 grid,
extruded into columns of hexahedra, as the paper's forest of octrees over ALBMAP is.

The fine grid (``antarctica.Bedmap3Grid`` of the finest cell) says what every fine cell is:
grounded ice, a floating shelf, or neither.  Its cells are grouped into square leaves of
``2^l`` fine cells (``l`` from 0 to ``levels``), each leaf as large as these allow:

* a leaf holds ice of one kind only, and every fine cell whose kind differs from one of its
  four neighbours' (the margins, and the grounding line) is a leaf of its own: margins and
  grounding lines are resolved at the fine grid's cell, and a leaf larger than a fine cell
  has neighbours of its own kind on all its sides;
* where the ice moves fast the leaves are small: a leaf holds no fine cell whose observed
  speed is above ``speeds[l]`` (m/a), so ice faster than ``speeds[0]`` is at the fine cell;
* leaves that share a side differ by one level at the most (2:1 balance), so a side of a
  leaf meets one leaf or two, and the vertex between two is hanging at the side's middle.

Such a mesh is not conforming: it is written in MFEM's mesh format v1.1, whose
``vertex_parents`` declare the hanging vertices, and MFEM's NCMesh (and the library's
prolongation) constrains the fields at them.  A hanging vertex sits where its parents' edge
puts it (the middle, in all three coordinates), so the mesh is watertight.

:class:`AdaptedColumns` is :class:`antarctica.Columns` for such a mesh: the same boundary
attributes, the same footprint of the grounded ice for the parameter, and the fine grid as
``grid`` (the fields, the classification and the lattice of the nodes are its).  The
matrix-free solver needs whole columns of conforming nodes and does not take it; the direct
solver does.
"""
import os
import tempfile
import uuid

import numpy as np

import antarctica as an

_UNIQ = uuid.uuid4().hex[:12]

#: the four sides of a cell: (name, offset of the neighbour in (row, column))
SIDES = (("S", (-1, 0)), ("E", (0, 1)), ("N", (1, 0)), ("W", (0, -1)))


def leaf_levels(kind, req, levels):
    """The level of the leaf that holds each fine cell (-1 where there is no ice).

    ``kind`` (ny, nx): 0 no ice, 1 grounded, 2 floating; ``req`` (ny, nx): the largest level
    each cell may have.  Leaves are aligned blocks of ``2^l`` cells of one kind whose cells
    all allow ``l``; then the leaves are split until neighbours differ by one level at the
    most."""
    ny, nx = kind.shape
    S = 2 ** levels
    NY, NX = -(-ny // S) * S, -(-nx // S) * S
    K = np.zeros((NY, NX), np.int8)
    K[:ny, :nx] = kind
    R = np.zeros((NY, NX), np.int16)
    R[:ny, :nx] = req
    lev = np.full((NY, NX), -1, np.int16)
    for l in range(levels, -1, -1):
        s = 2 ** l
        kb = K.reshape(NY // s, s, NX // s, s)
        kmin, kmax = kb.min(axis=(1, 3)), kb.max(axis=(1, 3))
        rmin = R.reshape(NY // s, s, NX // s, s).min(axis=(1, 3))
        open_ = (lev.reshape(NY // s, s, NX // s, s).max(axis=(1, 3)) < 0)      # no leaf there yet
        leaf = open_ & (kmin == kmax) & (kmin > 0) & (rmin >= l)
        if l == 0:
            leaf = open_ & (kmin > 0)
        lev = np.where(np.repeat(np.repeat(leaf, s, axis=0), s, axis=1), l, lev)
    # 2:1 balance across the sides of the cells: a leaf more than one level above a neighbour
    # is split into its four children, until none is
    while True:
        pad = np.pad(lev, 1, constant_values=-1)
        nbmin = np.full_like(lev, 32767)
        for _, (dj, di) in SIDES:
            nb = pad[1 + dj:1 + dj + NY, 1 + di:1 + di + NX]
            nbmin = np.where(nb >= 0, np.minimum(nbmin, nb), nbmin)
        bad = (lev > 0) & (lev > nbmin + 1)
        if not bad.any():
            break
        # the leaves that hold a bad cell lose a level, all their cells with them
        J, I = np.nonzero(bad)
        for l in np.unique(lev[J, I]):
            s = 2 ** int(l)
            sel = lev[J, I] == l
            oj, oi = (J[sel] // s) * s, (I[sel] // s) * s
            for a, b in set(zip(oj.tolist(), oi.tolist())):
                lev[a:a + s, b:b + s] = l - 1
    return lev[:ny, :nx]


def required_levels(fine, levels, speeds):
    """The largest level each fine cell may have: 0 at the cells whose kind differs from a
    neighbour's (margins, grounding line) and where the ice is faster than ``speeds[0]``;
    ``l`` where it is faster than ``speeds[l]``; ``levels`` elsewhere."""
    kind = np.where(fine.ice, np.where(fine.floating, 2, 1), 0).astype(np.int8)
    ny, nx = kind.shape
    pad = np.pad(kind, 1, constant_values=0)
    edge = np.zeros(kind.shape, bool)
    for _, (dj, di) in SIDES:
        edge |= pad[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] != kind
    req = np.full(kind.shape, levels, np.int16)
    req[edge] = 0
    spn = 1e3 * np.hypot(fine.uobs[..., 0], fine.uobs[..., 1])               # at the nodes, m/a
    with np.errstate(invalid="ignore"):
        spc = np.nanmax(np.stack([spn[:-1, :-1], spn[1:, :-1], spn[:-1, 1:], spn[1:, 1:]]), axis=0)
    spc = np.nan_to_num(spc, nan=0.0)
    for l, v in enumerate(speeds):
        if l >= levels:
            break
        req = np.where(spc > v, np.minimum(req, l), req)
    return kind, req


class AdaptedColumns:
    """:class:`antarctica.Columns` on the leaves of :func:`leaf_levels` (see the module).

    ``fine``: the grid of the finest cell (a ``Bedmap3Grid``); ``levels``: the leaves are up to
    ``2^levels`` fine cells wide; ``speeds``: the observed speeds (m/a) above which a leaf is at
    most at level 0, 1, ...  ``folder``: where the meshes' files are written."""

    BED, SURFACE, MARINE, LAND, SHELF, FRONT = (an.Columns.BED, an.Columns.SURFACE, an.Columns.MARINE, an.Columns.LAND,
                                                an.Columns.SHELF, an.Columns.FRONT)

    def __init__(self, fine, nz, levels=3, speeds=(100.0, 30.0, 10.0), zeta=None, folder=None):
        self.grid = fine
        self.nz = int(nz)
        self.zeta = np.linspace(0.0, 1.0, self.nz + 1) if zeta is None else np.asarray(zeta, float)
        self.levels, self.speeds = int(levels), tuple(float(s) for s in speeds)
        self.folder = folder
        kind, req = required_levels(fine, self.levels, self.speeds)
        lev = leaf_levels(kind, req, self.levels)
        self.kind, self.lev = kind, lev
        # the leaves: one per (level, origin)
        J, I = np.nonzero(lev >= 0)
        L = lev[J, I].astype(np.int64)
        oj, oi = (J >> L) << L, (I >> L) << L
        key = (L * (fine.ny + 1) + oj) * (fine.nx + 1) + oi
        _, first = np.unique(key, return_index=True)
        self.leaf_level = L[first]
        self.leaf_j, self.leaf_i = oj[first], oi[first]
        size = 2 ** self.leaf_level
        self.leaf_kind = kind[self.leaf_j, self.leaf_i]
        self.floating = self.leaf_kind == 2
        self.grounded = ~self.floating
        self.has_shelves = bool(self.floating.any())
        n = self.leaf_level.size
        # the corners (fine nodes J, I) of every leaf: SW, SE, NE, NW
        cj = np.stack([self.leaf_j, self.leaf_j, self.leaf_j + size, self.leaf_j + size], axis=1)
        ci = np.stack([self.leaf_i, self.leaf_i + size, self.leaf_i + size, self.leaf_i], axis=1)
        nkey = cj * (fine.nx + 1) + ci
        uk, inv = np.unique(nkey, return_inverse=True)
        self.quads = inv.reshape(n, 4)
        self.n2 = uk.size
        self.node_JI = np.column_stack((uk // (fine.nx + 1), uk % (fine.nx + 1)))
        self.xy = np.column_stack((fine.xn[self.node_JI[:, 1]], fine.yn[self.node_JI[:, 0]]))
        self._node_of = dict(zip(uk.tolist(), range(uk.size)))
        self.hanging = self._hanging(range(n))                         # child -> (parent, parent)
        self.hanging2 = self._hanging(np.nonzero(self.grounded)[0], grounded_only=True)
        # the base and the surface at the nodes, a hanging node at its parents' mean
        H = np.maximum(fine.s - fine.b, an.H_MIN / 1e3)
        self.bed = fine.b[self.node_JI[:, 0], self.node_JI[:, 1]].astype(float)
        self.H = H[self.node_JI[:, 0], self.node_JI[:, 1]].astype(float)
        for c, (a, b) in sorted(self.hanging.items()):
            self.bed[c] = 0.5 * (self.bed[a] + self.bed[b])
            self.H[c] = 0.5 * (self.H[a] + self.H[b])
        self.cell_JI = np.column_stack((self.leaf_j, self.leaf_i))

    def _hanging(self, leaves, grounded_only=False):
        """The hanging nodes of the leaves ``leaves``: the middle of a side of a leaf of level
        ``l >= 1`` whose neighbours across it are of level ``l - 1`` (and, ``grounded_only``,
        grounded), with the side's ends as its parents."""
        out = {}
        g, lev, kind = self.grid, self.lev, self.kind
        ny, nx = lev.shape
        for t in leaves:
            l = int(self.leaf_level[t])
            if l == 0:
                continue
            s = 2 ** l
            j0, i0 = int(self.leaf_j[t]), int(self.leaf_i[t])
            ends = {"S": ((j0, i0), (j0, i0 + s), (j0 - 1, i0)), "N": ((j0 + s, i0), (j0 + s, i0 + s), (j0 + s, i0)),
                    "W": ((j0, i0), (j0 + s, i0), (j0, i0 - 1)), "E": ((j0, i0 + s), (j0 + s, i0 + s), (j0, i0 + s))}
            for side, (a, b, nb) in ends.items():
                if not (0 <= nb[0] < ny and 0 <= nb[1] < nx) or lev[nb] != l - 1:
                    continue
                if grounded_only and kind[nb] != 1:
                    continue
                mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                key = lambda p: p[0] * (g.nx + 1) + p[1]
                out[self._node_of[key(mid)]] = (self._node_of[key(a)], self._node_of[key(b)])
        return out

    # ------------------------------------------------------------------ the meshes
    def vertices(self):
        z = self.bed[None, :] + self.zeta[:, None] * self.H[None, :]
        return np.column_stack((np.tile(self.xy, (self.nz + 1, 1)), z.ravel()))

    def hexes(self):
        q, n2 = self.quads, self.n2
        return np.vstack([np.column_stack((q + k * n2, q + (k + 1) * n2)) for k in range(self.nz)])

    def boundary(self):
        """``(faces, attributes)`` as :meth:`antarctica.Columns.boundary`: the margins are the
        sides of fine leaves (level 0) whose neighbour across is not ice."""
        q, n2, nz, g = self.quads, self.n2, self.nz, self.grid
        faces = [q[:, ::-1], q + nz * n2]
        attrs = [np.where(self.floating, self.SHELF, self.BED), np.full(len(q), self.SURFACE)]
        pairs = {"S": (0, 1), "E": (1, 2), "N": (2, 3), "W": (3, 0)}
        fine0 = self.leaf_level == 0
        for side, (a, b) in pairs.items():
            edge = fine0 & getattr(g, "edge_" + side)[self.leaf_j, self.leaf_i]
            mar = g.marine[side][self.leaf_j, self.leaf_i]
            wet = np.where(self.floating[edge], self.FRONT, self.MARINE)
            for k in range(nz):
                lo, hi = k * n2, (k + 1) * n2
                faces.append(np.column_stack((q[edge, a] + lo, q[edge, b] + lo, q[edge, b] + hi, q[edge, a] + hi)))
                attrs.append(np.where(mar[edge], wet, self.LAND))
        return np.vstack(faces), np.concatenate(attrs)

    def _write(self, path, dim, V, E, F, A, parents):
        geom = {3: (5, 3), 2: (3, 1)}[dim]                  # MFEM's CUBE, SQUARE / SQUARE, SEGMENT
        with open(path, "w") as f:
            f.write("MFEM mesh v1.1\n\ndimension\n%d\n\nelements\n%d\n" % (dim, len(E)))
            np.savetxt(f, np.column_stack((np.ones(len(E), int), np.full(len(E), geom[0]), E)), fmt="%d")
            f.write("\nboundary\n%d\n" % len(F))
            np.savetxt(f, np.column_stack((A, np.full(len(F), geom[1]), F)), fmt="%d")
            f.write("\nvertex_parents\n%d\n" % len(parents))
            if len(parents):
                np.savetxt(f, np.asarray(parents, dtype=np.int64), fmt="%d")
            f.write("\nvertices\n%d\n%d\n" % (len(V), V.shape[1]))
            np.savetxt(f, V, fmt="%.12g")
            f.write("\nmfem_mesh_end\n")

    def _path(self, name):
        d = self.folder or tempfile.gettempdir()
        os.makedirs(d, exist_ok=True)
        # a name of this process's own: jobs that share a run's folder, on one node, can have the same process id
        return os.path.join(d, "%s.%d.%s.mesh" % (name, os.getpid(), _UNIQ))

    def mesh3d(self):
        """The serial MFEM mesh (hexahedra, nonconforming where leaves of two levels meet)."""
        import mfem.par as mfem

        F, A = self.boundary()
        par = [(c + k * self.n2, a + k * self.n2, b + k * self.n2)
               for k in range(self.nz + 1) for c, (a, b) in sorted(self.hanging.items())]
        p = self._path("adapted3d")
        self._write(p, 3, self.vertices(), self.hexes(), F, A, par)
        m = mfem.Mesh(p, 1, 1)
        os.remove(p)
        return m

    def mesh2d(self, footprint="grounded"):
        """The serial MFEM mesh of the footprint of the grounded ice (the parameter's), or with
        ``footprint="all"`` of all the ice."""
        import mfem.par as mfem

        sel = self.grounded if footprint != "all" else np.ones(len(self.quads), bool)
        hanging = self.hanging2 if footprint != "all" else self.hanging
        q = self.quads[sel]
        used = np.unique(q)
        new = np.full(self.n2, -1, np.int64)
        new[used] = np.arange(used.size)
        q2 = new[q]
        # the boundary: the sides of grounded leaves met by no other grounded leaf (fine leaves
        # alone have such sides: a larger leaf has grounded neighbours all round)
        e = np.concatenate([q2[:, [0, 1]], q2[:, [1, 2]], q2[:, [2, 3]], q2[:, [3, 0]]])
        key = np.sort(e, axis=1)
        key = key[:, 0] * (used.size + 1) + key[:, 1]
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        # a side of a large leaf that two small leaves share with it is met once too, but it is
        # not the boundary: it has a hanging node in the middle
        hang = {(min(new[a], new[b]), max(new[a], new[b])) for c, (a, b) in hanging.items()}
        cand = e[first[count == 1]]
        keep = [i for i, (a, b) in enumerate(cand) if (min(a, b), max(a, b)) not in hang]
        bnd = cand[keep]
        # and the halves of such a side, each met once from a small leaf
        halves = {(min(new[a], new[c]), max(new[a], new[c])) for c, (a, b) in hanging.items()} | \
                 {(min(new[b], new[c]), max(new[b], new[c])) for c, (a, b) in hanging.items()}
        bnd = np.array([ab for ab in bnd if (min(ab), max(ab)) not in halves], dtype=np.int64).reshape(-1, 2)
        par = [(new[c], new[a], new[b]) for c, (a, b) in sorted(hanging.items())]
        V = np.column_stack((self.xy[used], np.zeros(used.size)))
        p = self._path("adapted2d")
        self._write(p, 2, V[:, :2], q2, bnd, np.ones(len(bnd), int), par)
        m = mfem.Mesh(p, 1, 1)
        os.remove(p)
        return m

    def summary(self):
        lv = self.leaf_level
        return dict(leaves=int(lv.size), by_level={int(l): int((lv == l).sum()) for l in np.unique(lv)},
                    fine_cell_km=float(self.grid.h), coarsest_km=float(self.grid.h * 2 ** self.levels),
                    floating_leaves=int(self.floating.sum()), hanging_nodes=len(self.hanging),
                    nodes=int(self.n2), area_km2=float(((2.0 ** lv * self.grid.h) ** 2).sum()))
