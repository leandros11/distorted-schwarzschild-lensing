"""Exact finite-domain equatorial threshold test, with archived ray integrator."""
import csv
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "lp"))
import recalculate as lp
import numpy as np
import matplotlib.pyplot as plt


def run():
    rows = []
    figure, axes = plt.subplots(1, 3, figsize=(8.6, 3.1), sharex=True, sharey=True)
    for axis, amplitude in zip(axes, [-1e-4, 0, 1e-4]):
        _, critical = lp.ring(amplitude)
        tests = [(critical * (1 + sign * 10.0**-n), False)
                 for n in range(2, 8) for sign in (-1, 1)]
        tests.append((2.598, True))
        for impact, show in tests:
            zeta = np.arcsin(impact * np.exp(lp.logw(10, amplitude)/2))
            ray = lp.trace(amplitude, np.pi/2, zeta, np.pi/2, ro=10, rb=10,
                           rtol=2e-12, maxstep=.25, hoff=1e-5, tmax=500, keep=show)
            expected = "capture" if impact < critical else "boundary"
            assert ray["fate"] == expected, (amplitude, impact, ray["fate"])
            rows.append((amplitude, critical, impact, impact/critical-1, expected,
                         ray["residual"], int(show)))
            if show:
                q = np.asarray(ray["trajectory"])
                axis.plot(q[:, 0]*np.cos(q[:, 4]), q[:, 0]*np.sin(q[:, 4]),
                          color="#215477", linewidth=1.25)
                axis.plot(10, 0, "o", color="#823912", markersize=3)
                axis.add_patch(plt.Circle((0, 0), 1, color="#5a5a5a"))
                axis.add_patch(plt.Circle((0, 0), 10, fill=False, color=".65",
                                          linewidth=.7, linestyle=":"))
                axis.set(aspect="equal", xlim=(-10.7,10.7), ylim=(-10.7,10.7),
                         xlabel=r"$r\cos\phi/r_{\rm s}$",
                         title=rf"$\alpha={amplitude:+.4f}$" if amplitude else r"$\alpha=0$")
                print(amplitude, f"{critical:.10f}", expected)
    axes[0].set_ylabel(r"$r\sin\phi/r_{\rm s}$")
    figure.tight_layout()
    figure.savefig(root/"figures"/"weak_threshold.pdf", bbox_inches="tight")
    plt.close(figure)
    with (root/"reproduce"/"weak_threshold.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("alpha", "critical_b_rs", "b_rs", "relative_offset",
                         "fate", "max_constraint_residual", "plotted"))
        writer.writerows(rows)


if __name__ == "__main__":
    run()
