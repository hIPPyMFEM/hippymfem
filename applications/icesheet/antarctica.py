# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""The Antarctic ice sheet: geometry, climate and surface velocity on a model grid.

Sources (fetched by ``python antarctica.py fetch`` into ``data/``, not distributed here):

* ALBMAP v1 (Le Brocq, Payne and Vieli, Earth Syst. Sci. Data 2, 2010; PANGAEA,
  CC-BY 3.0): bed and surface elevations, the grounded / floating mask, surface
  temperature, accumulation and geothermal heat flux on a 5 km polar stereographic grid
  (EPSG:3031).  It is the dataset of the paper (Isaac, Petra, Stadler and Ghattas, J.
  Comput. Phys. 296, 2015).
* ITS_LIVE v1 (Gardner et al., NASA MEaSUREs; public on AWS): the surface velocity
  mosaic of Antarctica, its 1.2 km overview (the 10 % overview of the 120 m product).
  It is made from Landsat images, which do not reach south of 82.7 S: it has no
  velocity within about 700 km of the pole.
* MEaSUREs InSAR-Based Antarctica Ice Velocity Map, version 2 (Rignot, Mouginot and
  Scheuchl, 2017; the paper's velocities are its first version), as the Quantarctica
  package of the Norwegian Polar Institute redistributes it: the speed at 450 m and
  the velocity vectors every 20 km.  It covers the pole, and fills what ITS_LIVE lacks
  (:meth:`ModelGrid.attach_velocity`); where both exist they agree to about a tenth of
  the speed for ice faster than 5 m/a.

Units of the model: kilometres, years, megapascals.  Velocities are in km/a, the basal
friction coefficient exp(beta) in MPa a / km (the paper's MPa / (km/a)), the rate
factor A in MPa^-3 / a.

A model grid coarsens the 5 km cells by an integer factor ``r``: a coarse cell is ice
when most of its 5 km cells are grounded ice at least ``H_MIN`` thick.  The ice sheet is
the set of those cells, one column of hexahedra each (:class:`Columns`).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
#: the folder of the datasets and of the grids made from them: ``data`` beside this file, or
#: the one ``ICESHEET_DATA`` names (a scratch file system, a copy on every node of a job)
DATA = os.environ.get("ICESHEET_DATA") or os.path.join(HERE, "data")
ALBMAP_URL = "https://store.pangaea.de/Publications/LeBrocq_et_al_2010/ALBMAPv1.nc.zip"
ITSLIVE_URL = ("https://its-live-data.s3.amazonaws.com/velocity_mosaic/landsat/v00.0/static/cog/"
               "ANT_G0120_0000_%s_10_percent_overview.tif")
MEASURES_URL = ("https://media.npolar.no/download/quantarctica/Quantarctica3/Glaciology/"
                "MEaSUREs%20Ice%20Flow%20Velocity/")
MEASURES_FILES = ("MEaSUREs_IceFlowSpeed_450m.tif", "MEaSUREs_FlowVectors.shp", "MEaSUREs_FlowVectors.shx",
                  "MEaSUREs_FlowVectors.dbf")

RHO_I = 910.0                       # kg/m^3, the paper's
RHO_W = 1028.0                      # sea water
G = 9.81
RHO_G = RHO_I * G * 1e-3            # MPa / km: 8.927
RHO_W_G = RHO_W * G * 1e-3          # MPa / km
SECONDS_PER_YEAR = 3.15576e7
H_MIN = 50.0                        # m: thinner grounded ice is left out
GLEN_N = 3.0
K_ICE = 2.1                         # W/(m K)
KAPPA_ICE = 1.09e-6 * SECONDS_PER_YEAR   # m^2 / a
BETA_CC = 8.7e-4                    # K / m, pressure melting
T_RANGE = (-50.0, -10.0)            # deg C: the paper's range for the rate factor
T_SEA = -1.9                        # deg C: sea water at its freezing point, under an ice shelf
#: version of the rules that make a model grid (cached grids record it): 2 classifies the
#: margins without the empty-mean bed of version 1
GRID_VERSION = 2
#: of a Bedmap3 grid: 4 leaves out the ice that rock holds (``_clear_pockets``): cells with rock
#: on three sides or on two opposite ones, and cells that touch the rest at a corner only (3 left
#: the strips between rock on opposite sides in)
BEDMAP3_GRID_VERSION = 4


# ------------------------------------------------------------------ the data
def fetch(folder=DATA):
    """Download ALBMAP, the ITS_LIVE overviews and the MEaSUREs speed and vectors (about
    570 MB)."""
    import urllib.request
    import zipfile

    os.makedirs(folder, exist_ok=True)
    nc = os.path.join(folder, "ALBMAPv1.nc")
    if not os.path.exists(nc):
        z = nc + ".zip"
        urllib.request.urlretrieve(ALBMAP_URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(folder)
    for v in ("vx", "vy", "vx_err", "vy_err"):
        out = os.path.join(folder, "ANT_G0120_0000_%s_10_percent_overview.tif" % v)
        if not os.path.exists(out):
            urllib.request.urlretrieve(ITSLIVE_URL % v, out)
    for name in MEASURES_FILES:
        out = os.path.join(folder, name)
        if not os.path.exists(out):
            urllib.request.urlretrieve(MEASURES_URL + name, out)


def load_albmap(folder=DATA):
    """ALBMAP's fields as ``(ny, nx)`` arrays (row 0 the southernmost), and the cell
    centres ``x, y`` in metres."""
    import netCDF4

    f = netCDF4.Dataset(os.path.join(folder, "ALBMAPv1.nc"))
    out = {"x": np.asarray(f.variables["x1"][:], float), "y": np.asarray(f.variables["y1"][:], float)}
    for k in ("topg", "lsrf", "usrf", "mask", "mask_plus", "temp", "acca", "accr", "ghfsr"):
        a = np.ma.filled(f.variables[k][:], np.nan).astype(float)
        a[a <= -9998] = np.nan
        out[k] = a
    f.close()
    return out


def load_velocity(folder=DATA):
    """ITS_LIVE vx, vy and their errors (m/a, NaN where missing) and the pixel centres."""
    import rasterio

    out = {}
    for v in ("vx", "vy", "vx_err", "vy_err"):
        with rasterio.open(os.path.join(folder, "ANT_G0120_0000_%s_10_percent_overview.tif" % v)) as r:
            a = r.read(1).astype(float)
            a[a == r.nodata] = np.nan
            if v.endswith("_err"):
                a[a <= 0] = np.nan
            out[v] = a
            T = r.transform
    ny, nx = out["vx"].shape
    out["x"] = T.c + T.a * (np.arange(nx) + 0.5)
    out["y"] = T.f + T.e * (np.arange(ny) + 0.5)          # descending
    return out


def load_measures(folder=DATA):
    """The MEaSUREs speed (m/a, NaN where missing) with its pixel centres, and the
    velocity vectors given every 20 km: ``points`` (m) and ``vectors`` (m/a)."""
    import rasterio
    import shapefile

    with rasterio.open(os.path.join(folder, "MEaSUREs_IceFlowSpeed_450m.tif")) as r:
        speed = r.read(1)
        speed[speed == r.nodata] = np.nan
        T = r.transform
    sf = shapefile.Reader(os.path.join(folder, "MEaSUREs_FlowVectors"))
    return {"speed": speed, "x": T.c + T.a * (np.arange(speed.shape[1]) + 0.5),
            "y": T.f + T.e * (np.arange(speed.shape[0]) + 0.5),            # descending
            "points": np.array([sh.points[0] for sh in sf.shapes()], float),
            "vectors": np.array([[rec[0], rec[1]] for rec in sf.records()], float)}


# ------------------------------------------------------- the thermal model
def column_temperature(Ts, acc, ghf, H, zeta):
    """Steady temperature (deg C) of a column of thickness ``H`` (m) at the heights
    ``zeta * H`` above the bed: Robin's (1955) solution of vertical advection and
    diffusion, with the accumulation ``acc`` (m ice / a) as the surface's downward
    velocity falling linearly to zero at the bed, the surface temperature ``Ts`` on top
    and the geothermal flux ``ghf`` (mW/m^2) at the base, capped at the pressure melting
    point.  ``Ts, acc, ghf, H`` are arrays over the columns, ``zeta`` over the levels."""
    from scipy.special import erf

    Ts, acc, ghf, H = (np.asarray(a, float)[:, None] for a in (Ts, acc, ghf, H))
    z = np.asarray(zeta, float)[None, :] * H
    G = ghf * 1e-3
    a = np.maximum(acc, 1e-3)
    ell = np.sqrt(2.0 * KAPPA_ICE * H / a)
    T = Ts + np.sqrt(np.pi) * ell * G / (2.0 * K_ICE) * (erf(H / ell) - erf(z / ell))
    Tpm = -BETA_CC * (H - z)
    return np.minimum(T, Tpm)


def rate_factor(T):
    """Paterson and Budd (1982): A(T) in MPa^-3 / a, ``T`` in deg C, clamped to the
    paper's -50 .. -10 deg C (the range of their colder branch)."""
    Tk = np.clip(np.asarray(T, float), *T_RANGE) + 273.15
    return 3.985e-13 * np.exp(-60e3 / (8.314 * Tk)) * 1e18 * SECONDS_PER_YEAR


# ------------------------------------------------------------- model grids
class ModelGrid:
    """ALBMAP coarsened by ``r`` (cells of 5 r km), the grounded ice on it, and the
    fields the model needs at its nodes.

    Cells ``(J, I)`` (row J northward, column I eastward); nodes ``(J, I)`` at their
    south-west corners, ``(ny + 1, nx + 1)``.  Attributes, in model units (km, km/a):

    ``ice``      cells of the ice sheet
    ``s, b``     surface and bed elevation at the nodes, averaged over the ice cells
                 around each node
    ``uobs``     observed surface velocity ``(ny+1, nx+1, 2)`` (NaN where missing),
                 the mean of the 1.2 km pixels within half a cell of the node
    ``Ts, acc, ghf``  surface temperature (deg C), accumulation (m ice / a) and
                 geothermal flux (mW / m^2) at the nodes
    ``marine``   per ice cell and side (S, E, N, W): the neighbour across that side is
                 not ice and the margin there faces the ocean (floating ice, ocean, or a
                 bed below sea level); otherwise it ends on land
    """

    def __init__(self, r, albmap=None, vel=None, min_component=4, fill=None):
        A = albmap if albmap is not None else load_albmap()
        self.r = int(r)
        r = self.r
        ny5, nx5 = A["usrf"].shape
        ny, nx = ny5 // r, nx5 // r
        self.ny, self.nx = ny, nx
        self.h = 5.0 * r                                       # km
        thk = A["usrf"] - A["lsrf"]
        grounded = (A["mask"] == 1) & (thk >= H_MIN) & (A["mask_plus"] != 3)

        def blocks(a):
            return a[:ny * r, :nx * r].reshape(ny, r, nx, r).transpose(0, 2, 1, 3).reshape(ny, nx, r * r)

        g = blocks(grounded.astype(float))
        ice = g.mean(axis=2) > 0.5
        # the main ice sheet and the larger ice rises; specks of a few cells go
        ice = _keep_components(ice, min_component)
        self.ice = ice
        w = np.where(blocks(grounded), 1.0, 0.0)
        cnt = np.maximum(w.sum(axis=2), 1.0)
        Hc = (blocks(np.nan_to_num(thk)) * w).sum(axis=2) / cnt
        sc = (blocks(np.nan_to_num(A["usrf"])) * w).sum(axis=2) / cnt
        bc = sc - Hc
        floating = blocks((A["mask"] != 1).astype(float)).mean(axis=2) > 0.5
        self.cell_H, self.cell_s, self.cell_b = Hc / 1e3, sc / 1e3, bc / 1e3
        # node values: the mean over the ice cells around each node
        self.s = _node_mean(np.where(ice, sc, 0.0), ice) / 1e3
        self.b = _node_mean(np.where(ice, bc, 0.0), ice) / 1e3
        self.node_used = _node_mean(ice.astype(float), np.ones_like(ice)) > 0
        # coordinates (km): ALBMAP cell centres are 5 km apart; node (J, I) is the
        # south-west corner of coarse cell (J, I)
        x0 = A["x"][0] - 2500.0
        y0 = A["y"][0] - 2500.0
        self.xn = (x0 + 5000.0 * r * np.arange(nx + 1)) / 1e3
        self.yn = (y0 + 5000.0 * r * np.arange(ny + 1)) / 1e3
        # climate at the nodes: averaged as the geometry is
        for name, key in (("Ts", "temp"), ("acc", "acca"), ("ghf", "ghfsr")):
            v = A[key]
            vfill = np.where(np.isfinite(v), v, np.nan)
            m = blocks(np.isfinite(vfill) & grounded)
            c = np.where(m.sum(axis=2) > 0, np.nansum(np.where(m, blocks(np.nan_to_num(vfill)), 0.0), axis=2)
                         / np.maximum(m.sum(axis=2), 1), np.nan)
            c = _fill_nan(c)
            setattr(self, name, _node_mean(np.where(ice, c, 0.0), ice))
        self.acc = np.maximum(self.acc, 0.01)
        # margins: what lies across each side of an ice cell.  A side faces the ocean where
        # the cell across it is mostly floating ice or open water, or where some water
        # reaches it and the bed between the two cells is below sea level.  The bed of the
        # cell across is ALBMAP's own there: a cell that is not ice has no ice-weighted
        # mean, and taking that empty mean as 0 m (as the first version of this rule did)
        # put sea water against the rock of every nunatak beside a bed below sea level (150
        # sides at 5 km, 18 % of the flux "into the ocean" at the synthetic friction).
        sea = blocks((A["mask"] != 1).astype(float)).mean(axis=2)
        topg = blocks(np.where(np.isfinite(A["topg"]), A["topg"], np.nan))
        with np.errstate(invalid="ignore"):
            bed_all = np.nanmean(topg, axis=2)
        bed_all = np.where(np.isfinite(bed_all), bed_all, -1e3)
        pad = np.pad(ice, 1, constant_values=False)
        fpad = np.pad(floating, 1, constant_values=True)
        spad = np.pad(sea, 1, constant_values=1.0)
        bpad = np.pad(bed_all, 1, constant_values=-1e3)
        nb = {"S": (0, 1), "E": (1, 2), "N": (2, 1), "W": (1, 0)}
        self.marine = {}
        for side, (dj, di) in nb.items():
            out_ice = ~pad[dj:dj + ny, di:di + nx]
            fl = fpad[dj:dj + ny, di:di + nx]
            wet = spad[dj:dj + ny, di:di + nx] > 0.0
            below = 0.5 * (bc + bpad[dj:dj + ny, di:di + nx]) < 0.0
            self.marine[side] = ice & out_ice & (fl | (wet & below))
            setattr(self, "edge_" + side, ice & out_ice)
        self.version = self.VERSION
        self.uobs = None
        if vel is not None:
            self.attach_velocity(vel, fill)

    def attach_velocity(self, V, M=None):
        """Mean of the 1.2 km pixels of ITS_LIVE within half a cell of each node (km/a),
        where at least half of them are present.  With ``M`` (:func:`load_measures`), a
        node left empty takes the MEaSUREs velocity: the mean of its speed over the same
        square, along the mean of its vectors within 30 km (or half a cell, if that is
        more); ``ufill`` marks those nodes."""
        from scipy.spatial import cKDTree

        hx = 1e3 * self.h / 2.0
        X, Y = V["x"], V["y"]
        out = np.full(self.s.shape + (2,), np.nan)
        err = np.full(self.s.shape + (2,), np.nan)
        filled = np.zeros(self.s.shape, dtype=bool)
        if M is not None:
            MX, MY, tree = M["x"], M["y"], cKDTree(M["points"])
            mdx, mdy = MX[1] - MX[0], MY[1] - MY[0]
        dx = X[1] - X[0]
        dy = Y[1] - Y[0]                                     # negative
        for J in range(self.ny + 1):
            yc = 1e3 * self.yn[J]
            r0 = int(np.floor((Y[0] - (yc + hx)) / -dy))
            r1 = int(np.ceil((Y[0] - (yc - hx)) / -dy))
            r0, r1 = max(r0, 0), min(r1, Y.size)
            if r1 <= r0:
                continue
            for I in np.nonzero(self.node_used[J])[0]:
                xc = 1e3 * self.xn[I]
                c0 = int(np.floor((xc - hx - X[0]) / dx))
                c1 = int(np.ceil((xc + hx - X[0]) / dx))
                c0, c1 = max(c0, 0), min(c1, X.size)
                if c1 <= c0:
                    continue
                for k, key in enumerate(("vx", "vy")):
                    blk = V[key][r0:r1, c0:c1]
                    ok = np.isfinite(blk)
                    if ok.mean() >= 0.5:
                        out[J, I, k] = blk[ok].mean() / 1e3
                        e = V[key + "_err"][r0:r1, c0:c1]
                        e = e[np.isfinite(e)]
                        err[J, I, k] = (np.sqrt(np.mean(e ** 2) / max(e.size, 1)) / 1e3 if e.size else np.nan)
                if M is None or np.isfinite(out[J, I]).all():
                    continue
                out[J, I] = np.nan                           # both components or neither
                a0, a1 = int(np.floor((xc - hx - MX[0]) / mdx)), int(np.ceil((xc + hx - MX[0]) / mdx))
                b0, b1 = int(np.floor((MY[0] - (yc + hx)) / -mdy)), int(np.ceil((MY[0] - (yc - hx)) / -mdy))
                blk = M["speed"][max(b0, 0):min(b1, MY.size), max(a0, 0):min(a1, MX.size)]
                ok = np.isfinite(blk)
                near = tree.query_ball_point([xc, yc], 1.01 * max(hx, 30e3))
                if not blk.size or ok.mean() < 0.5 or not near:
                    continue
                d = M["vectors"][near].mean(axis=0)
                if np.hypot(*d) > 0.0:
                    out[J, I] = blk[ok].mean() / 1e3 * d / np.hypot(*d)
                    filled[J, I] = True
        self.uobs, self.uobs_err, self.ufill = out, err, filled
        return self

    # ------------------------------------------------------------------ cache
    _FIELDS = ("ice", "cell_H", "cell_s", "cell_b", "s", "b", "node_used", "xn", "yn", "Ts", "acc", "ghf",
               "edge_S", "edge_E", "edge_N", "edge_W", "uobs", "uobs_err", "ufill")
    VERSION = GRID_VERSION
    VERSION_NOTE = "which puts sea water against rock outcrops beside a bed below sea level"

    @classmethod
    def cache_name(cls, r):
        return "grid_r%d.npz" % int(r)

    @classmethod
    def make(cls, r, folder=DATA):
        return cls(r, vel=load_velocity(folder), fill=load_measures(folder))

    @classmethod
    def load(cls, r, folder=DATA, comm=None):
        """The grid of factor ``r`` from its file in ``folder`` (``grid_r<r>.npz``, made from the
        raw data the first time, where netCDF4 and rasterio are installed).  With the communicator
        ``comm`` of a run on several ranks the first rank reads the file and sends the grid to
        the others, and the file has to be there: 4096 ranks do not read 139 MB each from one
        file system, nor try each to make the grid."""
        path = os.path.join(folder, cls.cache_name(r))
        if comm is not None and comm.size > 1:
            z = _bcast_npz(path, comm)
            if z is None or "ufill" not in z:
                raise FileNotFoundError("no %s in %s (the folder that ICESHEET_DATA names, or data beside "
                                        "antarctica.py): python antarctica.py cache makes the grids" % (cls.cache_name(r), folder))
        elif not os.path.exists(path) or "ufill" not in np.load(path).files:
            g = cls.make(r, folder)
            np.savez(path, r=r, ny=g.ny, nx=g.nx, h=g.h, version=cls.VERSION, source=getattr(g, "source", "albmap"),
                     **{k: getattr(g, k) for k in cls._FIELDS},
                     **{"marine_" + k: v for k, v in g.marine.items()})
            return g
        else:
            z = np.load(path)
        g = cls.__new__(cls)
        g.r, g.ny, g.nx, g.h = int(z["r"]), int(z["ny"]), int(z["nx"]), float(z["h"])
        g.k, g.source = g.r, str(z["source"]) if "source" in z else "albmap"
        g.version = int(z["version"]) if "version" in z else 1
        if g.version < cls.VERSION and (comm is None or comm.rank == 0):
            import warnings

            warnings.warn("%s was made by version %d of the grid's rules, not %d (%s); remove it (python antarctica.py "
                          "cache makes it again)" % (path, g.version, cls.VERSION, cls.VERSION_NOTE), RuntimeWarning, stacklevel=2)
        for k in cls._FIELDS:
            setattr(g, k, z[k])
        g.marine = {k: z["marine_" + k] for k in "SENW"}
        return g

    # ------------------------------------------------------------------ fields
    def temperature(self, zeta):
        """Column temperature (deg C) at the nodes, ``(ny+1, nx+1, len(zeta))``."""
        H = np.maximum(1e3 * (self.s - self.b), H_MIN)
        T = column_temperature(self.Ts.ravel(), self.acc.ravel(), self.ghf.ravel(), H.ravel(), zeta)
        return T.reshape(self.s.shape + (len(zeta),))

    def driving_stress_friction(self, smooth=2):
        """A basal friction coefficient exp(beta) (MPa a / km) from the driving stress
        and the observed speed, ``tau_d / |u|`` (the paper's Figure 1 builds its
        synthetic field the same way), capped to 1 .. 1e4 and smoothed over ``smooth``
        cells.  At the nodes."""
        from scipy.ndimage import uniform_filter

        sx = np.gradient(self.s, self.h, axis=1)
        sy = np.gradient(self.s, self.h, axis=0)
        tau = RHO_G * np.maximum(self.s - self.b, H_MIN / 1e3) * np.hypot(sx, sy)
        speed = np.hypot(self.uobs[..., 0], self.uobs[..., 1]) if self.uobs is not None else np.full_like(tau, np.nan)
        speed = _fill_nan(np.where(np.isfinite(speed), speed, np.nan))
        fr = np.clip(tau / np.maximum(speed, 1e-4), 1.0, 1e4)
        lf = uniform_filter(np.log(fr), size=2 * smooth + 1, mode="nearest")
        return np.exp(lf)

    def summary(self):
        n_obs = int(np.isfinite(self.uobs[..., 0])[self.node_used].sum()) if self.uobs is not None else 0
        return {"r": self.r, "h_km": self.h, "cells": int(self.ice.sum()), "nodes": int(self.node_used.sum()),
                "area_km2": float(self.ice.sum() * self.h ** 2),
                "marine_sides": int(sum(m.sum() for m in self.marine.values())),
                "land_sides": int(sum((getattr(self, "edge_" + s) & ~self.marine[s]).sum() for s in "SENW")),
                "thickness_km": [float((self.s - self.b)[self.node_used].min()),
                                 float((self.s - self.b)[self.node_used].max())],
                "velocity_nodes": n_obs,
                "velocity_nodes_filled": int(self.ufill[self.node_used].sum()) if self.uobs is not None else 0}


#: Bedmap3 (Pritchard et al., Sci. Data 12, 2025; the UK Polar Data Centre, CC BY 4.0):
#: 500 m grids on EPSG:3031 of the surface, the ice thickness, the bed and a mask (1 grounded
#: ice, 2 transiently grounded shelf, 3 floating shelf, 4 rock; no value: open water)
BEDMAP3_FILES = ("bm3_masks.tif", "bm3_surface.tif", "bm3_thickness.tif", "bm3_bed.tif")
BEDMAP3_ENTRY = "2d0e4791-8e20-46a3-80e4-f5f6716025d2"


def fetch_bedmap3(folder=DATA):
    """Download the four Bedmap3 grids the model uses (1.4 GB) into ``folder/bedmap3``."""
    import base64
    import urllib.parse
    import urllib.request

    d = os.path.join(folder, "bedmap3")
    os.makedirs(d, exist_ok=True)
    for name in BEDMAP3_FILES:
        out = os.path.join(d, name)
        if os.path.exists(out):
            continue
        sid = "synth:%s:%s" % (BEDMAP3_ENTRY, base64.b64encode(("/" + name).encode()).decode())
        url = "https://ramadda.data.bas.ac.uk/repository/entry/get/%s?entryid=%s" % (name, urllib.parse.quote(sid, safe=""))
        urllib.request.urlretrieve(url, out + ".part")
        os.replace(out + ".part", out)


def load_bedmap3(folder=DATA):
    """Bedmap3's mask, surface, thickness and bed as ``(n, n)`` int16 arrays, row 0 the
    southernmost (as ALBMAP's), -9999 where there is no value; and the left and lower edges
    of the grid in metres."""
    import rasterio

    out = {}
    for key, name in zip(("mask", "srf", "thk", "bed"), BEDMAP3_FILES):
        with rasterio.open(os.path.join(folder, "bedmap3", name)) as r:
            out[key] = r.read(1)[::-1].copy()                    # north-up file, south-first here
            T, shape = r.transform, r.shape
    out["x0"], out["y0"], out["pixel"] = T.c, T.f + T.e * shape[0], T.a
    return out


def _average_onto_nodes(src, transform, xn, yn):
    """The mean of the pixels of ``src`` (a north-up raster on EPSG:3031, NaN where it has
    no value) within half a node spacing of each node of the grid ``xn, yn`` (km), and the
    fraction of those pixels that have a value; both ``(len(yn), len(xn))``, row 0 the
    southernmost.  rasterio's average resampling onto a raster whose pixel centres are the
    nodes."""
    from affine import Affine
    from rasterio.warp import Resampling, reproject

    h = (xn[1] - xn[0]) * 1e3
    T = Affine(h, 0.0, xn[0] * 1e3 - h / 2, 0.0, -h, yn[-1] * 1e3 + h / 2)
    src = np.asarray(src, np.float32)
    kw = dict(src_transform=transform, src_crs="EPSG:3031", dst_transform=T, dst_crs="EPSG:3031",
              resampling=Resampling.average)
    mean = np.full((yn.size, xn.size), np.nan, np.float32)
    reproject(source=src, destination=mean, src_nodata=np.nan, dst_nodata=np.nan, **kw)
    cov = np.zeros((yn.size, xn.size), np.float32)
    reproject(source=np.isfinite(src).astype(np.float32), destination=cov, **kw)
    return mean[::-1].astype(float), cov[::-1].astype(float)


def _clear_pockets(ice, rock, thickness, rounds=100):
    """``ice`` without the cells that rock holds: an ice cell with rock across three or four of
    its sides (a tongue one cell wide up a valley, the last cell of a strip between nunataks)
    or across two opposite ones (a strip one cell wide), and of two ice cells that touch at a
    corner only, with rock in the two cells beside both, the one with fewer ice cells across
    its sides (the thinner of two such), until there are none.  ``rock(ice)`` is, for every cell, whether a side across which it lies is rock when
    the cell is not ice.  Returns the mask and the cells taken out.

    The no-slip penalty on the rock's sides and the one on the normal velocity at the bed fix
    almost all of such a cell's velocity, and the pressure in it (and at a corner that two
    cells share alone) is held by next to nothing: at 2 km the linear solves of the
    matrix-free solver left 87 % of the pressure's residual on six such nodes in the Antarctic
    Peninsula, ice 62 to 73 m thick, and FGMRES stalled (1532 such cells, 1103 such corners).
    A strip one cell wide is the same: at 2 km, on the 791 cells of such strips (ice 133 m
    thick at the median), the preconditioned system had an eigenvalue of -0.06 whose vector was
    the vertical velocity and the pressure of a few columns of one, in the Dry Valleys.  The
    ice there is not resolved by the cells anyway."""
    ice = ice.copy()
    ny, nx = ice.shape
    out = np.zeros_like(ice)
    sides = ((0, 1), (2, 1), (1, 0), (1, 2))                 # the cell across: S, N, W, E
    for _ in range(rounds):
        land = rock(ice) & ~ice
        pad, lpad = np.pad(ice, 1), np.pad(land, 1)
        across = [lpad[dj:dj + ny, di:di + nx] for dj, di in sides]          # S, N, W, E
        nrock = sum(a_.astype(int) for a_ in across)
        nice = sum(pad[dj:dj + ny, di:di + nx].astype(int) for dj, di in sides)
        drop = ice & ((nrock >= 3) | (across[0] & across[1]) | (across[2] & across[3]))
        # corners: cells (j, i) and (j+1, i+1) ice, (j, i+1) and (j+1, i) rock; and the other diagonal
        a, b, c, d = ice[:-1, :-1], ice[:-1, 1:], ice[1:, :-1], ice[1:, 1:]
        la, lb, lc, ld = land[:-1, :-1], land[:-1, 1:], land[1:, :-1], land[1:, 1:]
        key = nice * 1e6 + np.where(np.isfinite(thickness), thickness, 0.0)    # fewer ice sides, then thinner: out
        for p, (s1, s2) in (((a & d & lb & lc), ((0, 0), (1, 1))), ((b & c & la & ld), ((0, 1), (1, 0)))):
            J, I = np.nonzero(p)
            for (dj1, di1), (dj2, di2) in ((s1, s2),):
                k1 = key[J + dj1, I + di1]
                k2 = key[J + dj2, I + di2]
                first = k1 <= k2
                drop[J[first] + dj1, I[first] + di1] = True
                drop[J[~first] + dj2, I[~first] + di2] = True
        if not drop.any():
            break
        ice &= ~drop
        out |= drop
    return ice, out


class Bedmap3Grid(ModelGrid):
    """Bedmap3 coarsened by ``k`` (cells of 0.5 k km): the grounded ice *and* the floating ice
    shelves, with the fields of :class:`ModelGrid` and three more:

    ``floating``    the cells of floating ice (a shelf), the others of ``ice`` grounded
    ``node_float``  at the nodes, the fraction of the ice cells around the node that float
    ``b``           the base of the ice: the bed under grounded ice, and under a shelf the
                    depth at which ice of the shelf's thickness floats, ``-RHO_I / RHO_W H``
                    (so that the model's shelves are in hydrostatic equilibrium with its
                    densities, whatever firn the data's surface holds)

    A cell is ice where more than half of its 500 m cells are grounded or floating ice at
    least ``H_MIN`` thick; it floats where more of them float than are grounded.  Pieces of
    ice that hold no grounded cell (icebergs, and shelves cut off at the grid's resolution)
    are left out: nothing would hold them.  A side of an ice cell faces the ocean where more
    of the cell across it is water (open, or a shelf too thin to be ice here) than land
    (rock, or ice too thin): that is what lies there, and no bed elevation is needed for it.
    The climate (surface temperature, accumulation, geothermal flux) is ALBMAP's, bilinear
    at the nodes; the surface velocity is ITS_LIVE's and MEaSUREs', averaged as for
    :class:`ModelGrid`.
    """

    _FIELDS = ModelGrid._FIELDS + ("floating", "node_float")
    VERSION = BEDMAP3_GRID_VERSION
    VERSION_NOTE = "ice that rock holds on three sides or on two opposite ones, and cells that touch the rest at a corner only, are in"

    def __init__(self, k, bedmap=None, albmap=None, min_component=4, velocity=True, h_min_float=H_MIN, folder=DATA):
        B = bedmap if bedmap is not None else load_bedmap3(folder)
        A = albmap if albmap is not None else load_albmap(folder)
        self.k = self.r = int(k)
        k = self.k
        self.h = 0.5 * k * (B["pixel"] / 500.0)                    # km
        self.source = "bedmap3"
        n_y, n_x = B["mask"].shape
        ny, nx = n_y // k, n_x // k
        self.ny, self.nx = ny, nx
        mask, thk = B["mask"][:ny * k, :nx * k], B["thk"][:ny * k, :nx * k]
        srf = B["srf"][:ny * k, :nx * k]

        def mean(a):
            return a.reshape(ny, k, nx, k).mean(axis=(1, 3), dtype=np.float64)

        def wmean(a, w):
            num = (a.astype(np.float32) * w).reshape(ny, k, nx, k).sum(axis=(1, 3), dtype=np.float64)
            den = w.reshape(ny, k, nx, k).sum(axis=(1, 3), dtype=np.float64)
            return num / np.maximum(den, 1.0)

        g5 = ((mask == 1) | (mask == 2)) & (thk >= H_MIN)
        f5 = (mask == 3) & (thk >= h_min_float)
        land5 = (mask == 4) | (((mask == 1) | (mask == 2)) & (thk < H_MIN))
        water5 = (mask == -9999) | ((mask == 3) & (thk < h_min_float))
        fg, ff, fland, fwater = mean(g5), mean(f5), mean(land5), mean(water5)
        ice = fg + ff > 0.5
        grounded = ice & (fg >= ff)
        # the pieces that hold grounded ice and are not specks
        from scipy.ndimage import label
        lab, n = label(ice)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        has_g = np.bincount(lab[grounded], minlength=n + 1) > 0
        keep = (sizes >= min_component) & has_g
        keep[0] = False
        ice = keep[lab]
        # the ice that rock holds (version 4), and the pieces cut off by taking it out
        Hg_ = wmean(thk, g5)
        ice, self.pockets = _clear_pockets(ice, lambda ice_: fland + np.where(ice_, 0.0, fg) >= fwater + np.where(ice_, 0.0, ff),
                                           Hg_)
        lab, n = label(ice)
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        has_g = np.bincount(lab[grounded & ice], minlength=n + 1) > 0
        keep = (sizes >= min_component) & has_g
        keep[0] = False
        ice = keep[lab]
        grounded &= ice
        floating = ice & ~grounded
        # what an ice cell that is left out stands for across a side: its ice, floating or grounded
        fwater = fwater + np.where(ice, 0.0, ff)
        fland = fland + np.where(ice, 0.0, fg)
        Hg, sg = wmean(thk, g5), wmean(srf, g5)
        Hf = wmean(thk, f5)
        bf = -RHO_I / RHO_W * Hf
        Hc = np.where(grounded, Hg, np.where(floating, Hf, 0.0))
        sc = np.where(grounded, sg, np.where(floating, Hf + bf, 0.0))
        bc = sc - Hc
        self.ice, self.floating = ice, floating
        self.cell_H, self.cell_s, self.cell_b = Hc / 1e3, sc / 1e3, bc / 1e3
        self.node_used = _node_mean(ice.astype(float), np.ones_like(ice)) > 0
        self.node_float = _node_mean(floating.astype(float), ice)
        # the nodes: the mean over the ice cells around each, and where a shelf is among them the
        # mean over the shelf's cells alone.  The ice floats at the grounding line, and the
        # flotation of the shelves' cells is linear in their thickness, so every node of a
        # floating column, and every point between them, is in hydrostatic equilibrium; a mean
        # over grounded and floating cells put the first row of a shelf hundreds of metres too
        # thick for its draft at its grounded side (1 MPa of weight that nothing holds there,
        # and a hinge of the ice at 1700 km/a at 40 km)
        s_all = _node_mean(np.where(ice, sc, 0.0), ice)
        b_all = _node_mean(np.where(ice, bc, 0.0), ice)
        s_fl = _node_mean(np.where(floating, sc, 0.0), floating)
        b_fl = _node_mean(np.where(floating, bc, 0.0), floating)
        wet = self.node_float > 0
        self.s = np.where(wet, s_fl, s_all) / 1e3
        self.b = np.where(wet, b_fl, b_all) / 1e3
        self.xn = (B["x0"] + B["pixel"] * k * np.arange(nx + 1)) / 1e3
        self.yn = (B["y0"] + B["pixel"] * k * np.arange(ny + 1)) / 1e3
        # climate: ALBMAP's 5 km cells, bilinear at the nodes (its gaps take the nearest value)
        from scipy.interpolate import RegularGridInterpolator
        X, Y = np.meshgrid(self.xn * 1e3, self.yn * 1e3)
        for name, key in (("Ts", "temp"), ("acc", "acca"), ("ghf", "ghfsr")):
            f = RegularGridInterpolator((A["y"], A["x"]), _fill_nan(A[key]), bounds_error=False, fill_value=None)
            setattr(self, name, np.where(self.node_used, f(np.stack((Y, X), axis=-1)), 0.0))
        self.acc = np.maximum(self.acc, 0.01)
        # margins
        pad = np.pad(ice, 1, constant_values=False)
        wpad = np.pad(fwater, 1, constant_values=1.0)
        lpad = np.pad(fland, 1, constant_values=0.0)
        nb = {"S": (0, 1), "E": (1, 2), "N": (2, 1), "W": (1, 0)}
        self.marine = {}
        for side, (dj, di) in nb.items():
            out_ice = ~pad[dj:dj + ny, di:di + nx]
            self.marine[side] = ice & out_ice & (wpad[dj:dj + ny, di:di + nx] > lpad[dj:dj + ny, di:di + nx])
            setattr(self, "edge_" + side, ice & out_ice)
        self.version = self.VERSION
        self.uobs = None
        if velocity:
            self.attach_velocity_raster(folder)

    def attach_velocity_raster(self, folder=DATA):
        """:meth:`ModelGrid.attach_velocity` by whole rasters: ITS_LIVE's pixels within half a
        cell of each node where at least half of them have a value, the error of their mean
        from theirs, and where ITS_LIVE has none MEaSUREs' speed over the same square along
        the mean of its vectors within 30 km (or half a cell)."""
        import rasterio
        from scipy.spatial import cKDTree

        out = np.full(self.s.shape + (2,), np.nan)
        err = np.full(self.s.shape + (2,), np.nan)
        for c, key in enumerate(("vx", "vy")):
            arrs = {}
            for k_ in (key, key + "_err"):
                with rasterio.open(os.path.join(folder, "ANT_G0120_0000_%s_10_percent_overview.tif" % k_)) as r:
                    a = r.read(1).astype(np.float32)
                    a[a == r.nodata] = np.nan
                    if k_.endswith("_err"):
                        a[a <= 0] = np.nan
                    arrs[k_], T, pix = a, r.transform, r.transform.a
            m, cov = _average_onto_nodes(arrs[key], T, self.xn, self.yn)
            e2, cov_e = _average_onto_nodes(arrs[key + "_err"] ** 2, T, self.xn, self.yn)
            out[..., c] = np.where(cov >= 0.5, m / 1e3, np.nan)
            npix = np.maximum(cov_e * (1e3 * self.h / pix) ** 2, 1.0)
            err[..., c] = np.sqrt(e2 / npix) / 1e3
        both = np.isfinite(out).all(axis=-1)
        out[~both] = np.nan
        filled = np.zeros(self.s.shape, dtype=bool)
        M = load_measures(folder)
        with rasterio.open(os.path.join(folder, "MEaSUREs_IceFlowSpeed_450m.tif")) as r:
            TM = r.transform
        sp, covm = _average_onto_nodes(M["speed"], TM, self.xn, self.yn)
        J, I = np.nonzero(self.node_used & ~both & (covm >= 0.5))
        if J.size:
            tree = cKDTree(M["points"])
            pts = np.column_stack((1e3 * self.xn[I], 1e3 * self.yn[J]))
            near = tree.query_ball_point(pts, 1.01 * max(500.0 * self.h, 30e3))
            for j, i, nb_ in zip(J, I, near):
                if not nb_:
                    continue
                d = M["vectors"][nb_].mean(axis=0)
                if np.hypot(*d) > 0.0:
                    out[j, i] = sp[j, i] / 1e3 * d / np.hypot(*d)
                    filled[j, i] = True
        out[~self.node_used] = np.nan
        self.uobs, self.uobs_err, self.ufill = out, err, filled
        return self

    @classmethod
    def cache_name(cls, k):
        return "grid_bm3_k%d.npz" % int(k)

    @classmethod
    def make(cls, k, folder=DATA):
        return cls(k, folder=folder)

    def summary(self):
        out = super().summary()
        out.update(source="bedmap3", floating_cells=int(self.floating.sum()), grounded_cells=int((self.ice & ~self.floating).sum()),
                   area_floating_km2=float(self.floating.sum() * self.h ** 2))
        if getattr(self, "pockets", None) is not None:                 # made here, not read from a file
            out.update(pocket_cells_left_out=int(self.pockets.sum()))
        return out


def load_grid(source, n, folder=DATA, comm=None):
    """The model grid of ``source``: ALBMAP with cells of 5 ``n`` km (``n`` the ``--res`` of
    the README), or Bedmap3 with cells of 0.5 ``n`` km."""
    if source == "albmap":
        return ModelGrid.load(int(n), folder=folder, comm=comm)
    if source == "bedmap3":
        return Bedmap3Grid.load(int(n), folder=folder, comm=comm)
    raise ValueError("unknown grid source %r (albmap or bedmap3)" % (source,))


def _bcast_npz(path, comm):
    """The arrays of the ``.npz`` file ``path``, read on the first rank and sent to the others
    one array at a time (``None`` on every rank if there is no such file).  A pickled
    dictionary of them all is one message, which MPI refuses past 2^31 bytes (the grid of
    1 km cells is 5.2 GB); each array is far below that."""
    meta = None
    if comm.rank == 0 and os.path.exists(path):
        z = dict(np.load(path))
        meta = [(k, v.shape, v.dtype.str) for k, v in z.items()]
    meta = comm.bcast(meta)
    if meta is None:
        return None
    out = {}
    for k, shape, dt in meta:
        a = z[k] if comm.rank == 0 else np.empty(shape, dtype=np.dtype(dt))
        if a.dtype.kind in "US" or a.dtype == object:
            out[k] = comm.bcast(a if comm.rank == 0 else None)       # a string (the source's name)
            continue
        buf = np.array(a, dtype=np.dtype(dt), order="C").reshape(-1)   # its own memory, flat, received into
        flat = buf.view(np.uint8)
        step = 1 << 30                                                 # a gigabyte a message
        for s in range(0, flat.size, step):
            comm.Bcast(flat[s:s + step], root=0)
        out[k] = buf.reshape(shape)
    return out


def _keep_components(ice, min_cells):
    from scipy.ndimage import label

    lab, n = label(ice)
    if n == 0:
        return ice
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_cells
    keep[0] = False
    return keep[lab]


def _node_mean(cellvals, weight):
    """Mean over the (up to four) cells around each node, weighted by ``weight``."""
    w = np.pad(weight.astype(float), 1)
    v = np.pad(cellvals * weight, 1)
    S = v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:]
    W = w[:-1, :-1] + w[1:, :-1] + w[:-1, 1:] + w[1:, 1:]
    return np.where(W > 0, S / np.maximum(W, 1e-300), 0.0)


def _fill_nan(a):
    """NaNs replaced by the nearest finite value."""
    from scipy.ndimage import distance_transform_edt

    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


# ------------------------------------------------------------------- meshes
class Columns:
    """The hexahedral mesh of a model grid: one column of ``nz`` elements per ice cell,
    following the bed and the surface (the levels at ``zeta``, 0 at the bed).

    Numbering: the 2D nodes in use get ids ``0 .. n2 - 1`` (row by row); the 3D vertex of
    node ``i`` at level ``k`` is ``k * n2 + i``.  Boundary attributes: 1 the bed, 2 the
    surface, 3 a margin facing the ocean, 4 a margin on land, 5 the base of a floating
    shelf and 6 a shelf's calving front (a floating cell's margin facing the ocean; on a grid
    with shelves, :class:`Bedmap3Grid`).  A column spans the base of the ice (the bed, or a
    shelf's base) to the surface.
    """

    BED, SURFACE, MARINE, LAND, SHELF, FRONT = 1, 2, 3, 4, 5, 6

    def __init__(self, grid, nz, zeta=None, min_thickness=H_MIN / 1e3):
        self.grid = grid
        self.nz = int(nz)
        self.zeta = np.linspace(0.0, 1.0, self.nz + 1) if zeta is None else np.asarray(zeta, float)
        used = grid.node_used
        self.node_id = -np.ones(used.shape, np.int64)
        self.node_id[used] = np.arange(int(used.sum()))
        self.n2 = int(used.sum())
        J, I = np.nonzero(used)
        self.node_JI = np.column_stack((J, I))
        self.xy = np.column_stack((grid.xn[I], grid.yn[J]))
        H = np.maximum(grid.s[used] - grid.b[used], min_thickness)
        self.bed = grid.b[used]
        self.H = H
        cJ, cI = np.nonzero(grid.ice)
        self.cell_JI = np.column_stack((cJ, cI))
        nid = self.node_id
        self.quads = np.column_stack((nid[cJ, cI], nid[cJ, cI + 1], nid[cJ + 1, cI + 1], nid[cJ + 1, cI]))
        if (self.quads < 0).any():
            raise RuntimeError("an ice cell has a corner node that is not in use")
        #: the cells (in the order of ``quads``) that float, and whether there are any
        fl = getattr(grid, "floating", None)
        self.floating = np.zeros(len(cJ), bool) if fl is None else np.asarray(fl, bool)[cJ, cI]
        self.has_shelves = bool(self.floating.any())
        self.grounded = ~self.floating

    def vertices(self):
        """``(n2 * (nz + 1), 3)`` vertex coordinates (km)."""
        z = self.bed[None, :] + self.zeta[:, None] * self.H[None, :]
        xy = np.tile(self.xy, (self.nz + 1, 1))
        return np.column_stack((xy, z.ravel()))

    def hexes(self):
        q, n2 = self.quads, self.n2
        out = [np.column_stack((q + k * n2, q + (k + 1) * n2)) for k in range(self.nz)]
        return np.vstack(out)

    def boundary(self):
        """``(faces (nf, 4), attributes (nf,))``, each face ordered with its normal out."""
        q, n2, nz = self.quads, self.n2, self.nz
        faces = [q[:, ::-1], q + nz * n2]                     # base (normal down), surface (up)
        attrs = [np.where(self.floating, self.SHELF, self.BED), np.full(len(q), self.SURFACE)]
        g = self.grid
        cJ, cI = self.cell_JI[:, 0], self.cell_JI[:, 1]
        # side faces: the cell's corners SW, SE, NE, NW are q[:, 0..3]
        pairs = {"S": (0, 1), "E": (1, 2), "N": (2, 3), "W": (3, 0)}
        for side, (a, bb) in pairs.items():
            edge = getattr(g, "edge_" + side)[cJ, cI]
            mar = g.marine[side][cJ, cI]
            wet = np.where(self.floating[edge], self.FRONT, self.MARINE)
            for k in range(nz):
                lo, hi = k * n2, (k + 1) * n2
                f = np.column_stack((q[edge, a] + lo, q[edge, bb] + lo, q[edge, bb] + hi, q[edge, a] + hi))
                faces.append(f)
                attrs.append(np.where(mar[edge], wet, self.LAND))
        return np.vstack(faces), np.concatenate(attrs)

    def mesh3d(self):
        """The serial MFEM mesh (hexahedra)."""
        F, A = self.boundary()
        return _mesh(3, self.vertices(), self.hexes(), F, A)

    def mesh2d(self, footprint="grounded"):
        """The serial MFEM mesh of the footprint of the grounded ice (quadrilaterals, the
        parameter's mesh: the friction acts on the bed alone), with its edges that only one
        grounded cell has as its boundary (attribute 1): the margins, and the grounding line
        where there are shelves.  ``footprint="all"``: of all the ice, shelves included (the
        parameter is then the friction on the grounded ice and the log of the shelves'
        stiffness on theirs)."""
        if not self.has_shelves or footprint == "all":
            q, g = self.quads, self.grid
            cJ, cI = self.cell_JI[:, 0], self.cell_JI[:, 1]
            # the margin edges are the sides the grid marks, taken as boundary() takes the margin
            # faces: they are the sides that only one cell has, in the order in which counting
            # the cells of every side met them (a dictionary, four Python steps a cell)
            bnd = []
            for a, b, side in ((0, 1, "S"), (1, 2, "E"), (2, 3, "N"), (3, 0, "W")):
                edge = getattr(g, "edge_" + side)[cJ, cI]
                bnd.append(np.column_stack((q[edge, a], q[edge, b])))
            bnd = np.vstack(bnd)
            return _mesh(2, np.column_stack((self.xy, np.zeros(self.n2))), q, bnd, np.ones(len(bnd), dtype=int))
        q = self.quads[self.grounded]
        used = np.unique(q)
        new = np.full(self.n2, -1, np.int64)
        new[used] = np.arange(used.size)
        q = new[q]
        # the edges of the grounded cells, each once with its cell's orientation; those met once
        # are the boundary
        e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
        key = np.sort(e, axis=1)
        key = key[:, 0] * (used.size + 1) + key[:, 1]
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        bnd = e[first[count == 1]]
        return _mesh(2, np.column_stack((self.xy[used], np.zeros(used.size))), q, bnd, np.ones(len(bnd), dtype=int))


def _mesh(dim, V, E, F, A):
    """The serial MFEM mesh of hexahedra (``dim`` 3) or quadrilaterals (2) from whole arrays:
    the vertices ``V`` (three coordinates each), the elements ``E`` (attribute 1) and the
    boundary elements ``F`` with their attributes ``A``.  A call a vertex, an element and a
    face from Python took 5 microseconds a hexahedron: 27 s for the 5 km grid with 11 layers,
    on every rank."""
    import mfem.par as mfem

    def ints(a):
        out = mfem.intArray(int(a.size))
        out.GetDataArray()[:] = a.ravel()
        return out

    geom = (mfem.Geometry.CUBE, mfem.Geometry.SQUARE) if dim == 3 else (mfem.Geometry.SQUARE, mfem.Geometry.SEGMENT)
    xyz = mfem.Vector(np.ascontiguousarray(V, dtype=float).ravel())
    e, ea, f, fa = ints(E), ints(np.ones(len(E), dtype=int)), ints(F), ints(A)
    m = mfem.Mesh(xyz.GetData(), len(V), e.GetData(), geom[0], ea.GetData(), len(E),
                  f.GetData(), geom[1], fa.GetData(), len(F), dim, dim)
    m.Finalize(False, True)             # the checks of orientation of FinalizeHexMesh and FinalizeQuadMesh
    m._keep_vertices = xyz              # MFEM copies the elements and reads the vertices where they are
    return m


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch()
        if "--bedmap3" in sys.argv:
            fetch_bedmap3()
    elif len(sys.argv) > 1 and sys.argv[1] == "cache":
        if "--bedmap3" in sys.argv:
            # cells of 40, 20, 10, 5, 2 and 1 km
            for k in (80, 40, 20, 10, 4, 2):
                print(Bedmap3Grid.load(k).summary(), flush=True)
        else:
            for r in (32, 16, 8, 4, 2, 1):
                print(ModelGrid.load(r).summary(), flush=True)
    else:
        A, V = load_albmap(), load_velocity()
        for r in (8, 4, 2, 1):
            g = ModelGrid(r, A, V)
            print(g.summary())
