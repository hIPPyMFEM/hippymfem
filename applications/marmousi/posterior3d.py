# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""The MAP point of a run of ``run.py`` and draws of its Laplace approximation, in three dimensions.

    python posterior3d.py OUT FOLDER [--tag TAG] [--post NAME] [--map-depth M] [--animate [--frames N] [--gif]]

``FOLDER`` is a run folder of ``run.py`` after the stages map and post (``truth.npy``,
``initial.npy``, ``window.npy``, ``map_TAG.npy``, ``NAME_samples.npz``; ``NAME`` is ``post_TAG``
by default, ``post_TAG_flF`` for an operator with a floor).  The pictures are of the part of the
box where the window is one, on three planes as in ``movies.py``: the section along the line at
``y = 0``, the section across it in the middle, and a map ``--map-depth`` metres down.

``OUT/posterior3d.png``: the true speed, the MAP point's and a draw's of the Laplace
approximation; the MAP point's error and two draws less the MAP point, on one scale (where the
approximation is right, the error looks like one more draw); the posterior's standard deviation
and the error's size, on one scale, and both by depth.  The speed of a draw differs from the MAP
point's by tens of metres a second out of 1500 to 4000 and looks the same on the speed's scale.

``--animate``: ``OUT/posterior_draws.webp``, draws that pass from one draw on file to the next
along ``cos(t) x_i + sin(t) x_j``, ``t`` from 0 to pi / 2, each of which is a draw of the same
Gaussian, while the view turns.  NumPy, Matplotlib and Pillow only.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from movies import _canvas_image, _fence, _save_animation  # noqa: E402


class Planes:
    """The three planes of the part of the lattice where the window is one."""

    def __init__(self, W, h, origin, map_depth):
        inside = W >= 1.0 - 1e-6
        self.cut = tuple(slice(int(np.flatnonzero(inside.any(axis=tuple(k for k in range(3) if k != ax)))[0]),
                               int(np.flatnonzero(inside.any(axis=tuple(k for k in range(3) if k != ax)))[-1]) + 1)
                         for ax in range(3))
        nz, ny, nx = W.shape
        z, y, x = (origin[k] + h * np.arange(n) for k, n in ((2, nz), (1, ny), (0, nx)))
        self.z, self.y, self.x = z[self.cut[0]], y[self.cut[1]], x[self.cut[2]]
        self.iy = int(np.argmin(np.abs(self.y)))
        self.ix = len(self.x) // 2
        self.iz = int(np.argmin(np.abs(self.z - map_depth)))
        self.d = dict(x=self.x, y=self.y, z=self.z, source=np.array([self.x[self.ix], self.y[self.iy]]),
                      map_depth=self.z[self.iz])

    def view(self, ax, turn=0.0):
        """The view of the pictures: depth stretched 3 times (``_fence``'s 1.5 leaves a long box flat)."""
        ax.set_box_aspect((self.x[-1] - self.x[0], self.y[-1] - self.y[0], 3.0 * (self.z[-1] - self.z[0])), zoom=1.05)
        ax.view_init(elev=22, azim=-60 + turn)

    def __call__(self, F):
        """``{plane: values}`` of a field on the lattice ``(z, y, x)``, as ``_fence`` takes them."""
        F = F[self.cut]
        return {"along": F[:, self.iy, :].T, "across": F[:, :, self.ix].T, "map": F[self.iz, :, :].T}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("folder")
    ap.add_argument("--tag", default="psf")
    ap.add_argument("--post", default=None, help="the stage post's record (default post_TAG)")
    ap.add_argument("--h", type=float, default=50.0, help="the lattice's spacing, m")
    ap.add_argument("--origin", default="0,-1200,0", help="the box's corner, x,y,z in m")
    ap.add_argument("--map-depth", type=float, default=1200.0)
    ap.add_argument("--scale", type=float, default=60.0, help="m/s at the ends of the error's and the draws' scale")
    ap.add_argument("--frames", type=int, default=16, help="frames from one draw on file to the next")
    ap.add_argument("--animate", action="store_true", help="also the animation of draws")
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors

    def load(name):
        return np.load(os.path.join(a.folder, name))

    true, c0, W, q = load("truth.npy"), load("initial.npy"), load("window.npy"), load("map_%s.npy" % a.tag)
    post = load((a.post or "post_" + a.tag) + "_samples.npz")
    draws = W * post["samples"][1]                     # the Laplace approximation's draws less its mean
    std = W * post["std"][1]
    est = c0 + W * q
    P = Planes(W, a.h, [float(v) for v in a.origin.split(",")], a.map_depth)
    inside = W[P.cut] >= 1.0 - 1e-6

    os.makedirs(a.out, exist_ok=True)
    speed = (plt.get_cmap("viridis"), colors.Normalize(1500.0, 4000.0))
    signed = (plt.get_cmap("RdBu_r"), colors.Normalize(-a.scale, a.scale))
    spread = (plt.get_cmap("Oranges"), colors.Normalize(0.0, a.scale))
    error = est - true
    rows = [("wave speed (m/s)", speed, "neither",
             [("true speed", true), ("MAP point", est), ("a draw of the Laplace approximation", est + draws[0])]),
            ("difference (m/s)", signed, "both",
             [("MAP point less the truth", error)]
             + [("draw %d less the MAP point" % (i + 1), x) for i, x in enumerate(draws[:2])]),
            ("m/s", spread, "max",
             [("posterior standard deviation", std), ("|MAP point less the truth|", np.abs(error))])]
    fig = plt.figure(figsize=(21.0, 15.0))
    for r, (label, (cmap, norm), ext, panels) in enumerate(rows):
        for c, (title, F) in enumerate(panels):
            ax = fig.add_subplot(3, 3, 3 * r + c + 1, projection="3d")
            _fence(ax, P.d, P(F), cmap, norm)
            P.view(ax)
            ax.set_title(title, fontsize=12)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, cax=fig.add_axes([0.945, 0.69 - 0.315 * r, 0.008, 0.2]), label=label, extend=ext)
    # by depth, where the window is one: the error and the standard deviation (root mean squares)
    ax = fig.add_axes([0.715, 0.075, 0.18, 0.21])
    z = P.z / 1e3
    count = inside.sum(axis=(1, 2))
    keep = count > 0

    def by(F):
        return np.sqrt(np.sum((F[P.cut] ** 2) * inside, axis=(1, 2)) / np.maximum(count, 1))

    for F, colour, name in ((error, "#d1495b", "MAP point's error"), (std, "#2f6db3", "posterior standard deviation")):
        ax.plot(by(F)[keep], z[keep], color=colour, lw=2, label=name)
    ax.axvline(float(np.sqrt(np.mean(post["std"][0][W >= 1.0 - 1e-6] ** 2))), color="#999999", lw=1, ls="--",
               label="prior standard deviation")
    ax.set_ylim(z[keep][-1] + 0.05, 0.0)
    ax.set_xlim(0.0, None)
    ax.set(xlabel="root mean square over the depth's plane, m/s", ylabel="depth (km)")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.subplots_adjust(left=0.0, right=0.94, top=0.91, bottom=0.02, wspace=0.0, hspace=0.06)
    fig.suptitle("Marmousi in three dimensions, the realistic setting: the MAP point and the Laplace approximation "
                 "at it, where the window is one (%.1f x %.1f x %.1f km);\nthe section y = %.1f km, the section "
                 "x = %.1f km and the map %.1f km down" % ((P.x[-1] - P.x[0]) / 1e3, (P.y[-1] - P.y[0]) / 1e3,
                                                          (P.z[-1] - P.z[0]) / 1e3, P.y[P.iy] / 1e3,
                                                          P.x[P.ix] / 1e3, P.z[P.iz] / 1e3), fontsize=13, y=0.985)
    fig.savefig(os.path.join(a.out, "posterior3d.png"), dpi=100)
    plt.close(fig)
    print("posterior3d: wrote posterior3d.png", flush=True)
    if not a.animate:
        return

    # ---- draws along great circles through the draws on file, the view turning
    k = len(draws)
    fig = plt.figure(figsize=(9.0, 5.6))
    ax = fig.add_subplot(projection="3d")
    imgs = []
    n = a.frames * k
    for f in range(n):
        i, t = divmod(f, a.frames)
        th = 0.5 * np.pi * t / a.frames
        x = np.cos(th) * draws[i] + np.sin(th) * draws[(i + 1) % k]
        ax.clear()
        _fence(ax, P.d, P(x), *signed)
        P.view(ax, turn=40.0 * np.sin(2.0 * np.pi * f / n))
        ax.set_title("draws of the Laplace approximation less the MAP point (-%g to %g m/s)" % (a.scale, a.scale),
                     fontsize=10)
        imgs.append(_canvas_image(fig))
    plt.close(fig)
    _save_animation(imgs, os.path.join(a.out, "posterior_draws.webp"), 90, a.gif)
    print("posterior3d: wrote posterior_draws.webp (%d frames)" % len(imgs), flush=True)


if __name__ == "__main__":
    main()
