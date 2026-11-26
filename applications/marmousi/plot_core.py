# Copyright (c) 2026, Peng Chen, Georgia Institute of Technology.
# This file is part of hIPPyMFEM, free software under the GNU General Public
# License version 2.0 dated June 1991 (GPL-2.0-only); see the files LICENSE and
# COPYRIGHT.
"""The core error and the misfit of MAP solves against iterations and against wall time.

    python plot_core.py OUT.png MISFIT_AT_TRUTH LABEL=FOLDER/map_TAG.json[+SECONDS] ...

``+SECONDS``: time spent before the solve that its record does not count (the stage psf).
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# a fixed categorical order (colour follows the run, not its rank)
COLOURS = ["#5b6770", "#2f6db3", "#d1495b", "#e8a33d", "#3f9d6b", "#8c5bb5"]


def main():
    out, truth, runs = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for k, spec in enumerate(runs):
        label, rest = spec.split("=", 1)
        path, _, extra = rest.partition("+")
        h = json.load(open(path))
        rows = h["iterations"]
        it = [r["it"] for r in rows]
        t = [r["seconds"] + float(extra or 0.0) for r in rows]
        e = [r["core_error"] for r in rows]
        m = [r["misfit"] / truth for r in rows]
        c = COLOURS[k % len(COLOURS)]
        axs[0].plot(it, e, color=c, lw=2, label=label)
        axs[1].plot(t, e, color=c, lw=2, label=label)
        axs[2].semilogy(it, m, color=c, lw=2, label=label)
        b = min(range(len(e)), key=e.__getitem__)
        axs[0].plot(it[b], e[b], "o", color=c, ms=8, mec="white", mew=2)
        axs[1].plot(t[b], e[b], "o", color=c, ms=8, mec="white", mew=2)
    axs[0].set(xlabel="L-BFGS iteration", ylabel="speed error in the core / initial model's", ylim=(0.15, 1.05))
    axs[1].set(xlabel="seconds on 48 GPUs of Lux (PSF: with its build)", ylim=(0.15, 1.05))
    axs[2].axhline(1.0, color="#999999", lw=1, ls="--")
    axs[2].set(xlabel="L-BFGS iteration", ylabel="misfit / misfit of the truth (noise level)")
    for ax in axs:
        ax.grid(color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(frameon=False, fontsize=9)
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
