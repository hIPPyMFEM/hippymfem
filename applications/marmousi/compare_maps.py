# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""Saved MAP points of the paper's box side by side: the speed's error by depth in the core of the
box and the speed on the middle section.

    python compare_maps.py OUT.png LABEL=FOLDER/map_TAG.npy[@MARGINS] ...

``MARGINS`` (``x,y,z`` in metres, default ``600,600,400``) are the run's ``--margins``: the
speed is ``c0 + W m`` with that run's window.  The core is where the paper's window (600, 600,
400 m) is one, the region every run's error is measured on (``run.py --error-margins``).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import marmousi  # noqa: E402


class Box:
    """The paper's box as ``model.Problem`` places it: centred on the section along ``x``, across
    the plane ``y = 0``, from the surface down."""
    size = np.array([9200.0, 2400.0, 2400.0])
    origin = np.array([0.5 * (marmousi.LX - 9200.0), -1200.0, 0.0])


def fields(margins):
    return marmousi.on_lattice(Box, np.array([50.0, 50.0, 50.0]), margins=margins)


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    F0 = fields((600.0, 600.0, 400.0))
    core = F0.window >= 1.0 - 1e-12
    z = F0.z
    speeds = []
    print("depth bands of the core: root mean square of c - c_true, m/s")
    bands = [(400, 800), (800, 1200), (1200, 1600), (1600, 2000)]
    head = "%-34s %8s" % ("", "core") + "".join("%12s" % ("%d-%d m" % b) for b in bands)
    print(head)

    def row(label, c):
        d = (c - F0.c_true) * core
        e = np.linalg.norm(d) / np.linalg.norm(F0.q_true * core)
        rms = []
        for lo, hi in bands:
            k = (z >= lo) & (z < hi)
            sel = core[k]
            rms.append(np.sqrt(np.sum(d[k] ** 2) / max(sel.sum(), 1)))
        print("%-34s %8.4f" % (label, e) + "".join("%12.1f" % r for r in rms))

    row("initial model", F0.c0)
    for spec in runs:
        label, rest = spec.split("=", 1)
        path, _, m = rest.partition("@")
        margins = tuple(float(v) for v in m.split(",")) if m else (600.0, 600.0, 400.0)
        F = fields(margins)
        q = np.load(path)
        c = F.c0 + F.window * q
        row(label, c)
        speeds.append((label, c))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j = F0.c_true.shape[1] // 2
    panels = [("true speed", F0.c_true), ("initial model", F0.c0)] + speeds
    fig, axs = plt.subplots(len(panels), 1, figsize=(10, 2.1 * len(panels)), sharex=True, constrained_layout=True)
    ext = [F0.x[0] / 1e3, F0.x[-1] / 1e3, F0.z[-1] / 1e3, F0.z[0] / 1e3]
    for ax, (label, c) in zip(np.atleast_1d(axs), panels):
        im = ax.imshow(c[:, j, :], extent=ext, aspect="auto", cmap="viridis", vmin=1500, vmax=4000,
                       interpolation="nearest")
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_ylabel("depth, km")
        # the core's outline
        x0 = Box.origin[0] / 1e3
        ax.plot([x0 + 0.6, x0 + 8.6, x0 + 8.6, x0 + 0.6, x0 + 0.6], [0.4, 0.4, 2.0, 2.0, 0.4], color="white", lw=0.6, ls="--")
    np.atleast_1d(axs)[-1].set_xlabel("x, km (the section y = 0, the paper's)")
    fig.colorbar(im, ax=axs, shrink=0.6, label="wave speed, m/s")
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
