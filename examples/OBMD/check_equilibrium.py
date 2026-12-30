#!/usr/bin/env python3
"""Compare the density field of in.equilibrium with a stored reference simulation.

Run in the directory that contains settings.dat and density.dat. All bins are
compared, including the buffers. The exit status is 0 if the root mean square
error is within the tolerance and 1 if not. Needs NumPy. A plot is saved if
Matplotlib is available.
"""

import argparse
import os
import sys

import numpy as np

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_equilibrium.dat")


def read_profile(filename):
    """Return bin centers and density as [block, bin]."""
    blocks = []
    with open(filename) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            nbins = int(line.split()[1])
            blocks.append([[float(v) for v in next(f).split()] for _ in range(nbins)])
    if not blocks:
        return np.empty(0), np.empty((0, 0))
    data = np.array(blocks)
    return data[0, :, 1], data[:, :, 3]


def plot(x, mean, error, reference, buffer, length, tolerance, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(0, buffer, color="#f0efec", lw=0)
    ax.axvspan(length - buffer, length, color="#f0efec", lw=0)
    ax.errorbar(x, mean, yerr=error, color="#2a78d6", lw=2, label="this run")
    ax.plot(x, reference, "o", mfc="none", color="#52514e", ms=6, label="reference")
    ax.set(xlim=(0, length), ylim=(0, 1.2 * reference.max()), xlabel="x (LJ length)   gray: buffers",
           ylabel="number density")
    ax.set_title("Equilibrium density, RMSE tolerance {:g}".format(tolerance), loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.015,
                        help="largest accepted RMSE of the number density")
    parser.add_argument("--save-reference", action="store_true",
                        help="store this run as the new reference instead of checking it")
    args = parser.parse_args()

    _, buffer, length, nblocks = np.loadtxt("settings.dat")
    x, density = read_profile("density.dat")
    if len(density) != nblocks:
        print("FAILED: found {} of {:.0f} density profiles".format(len(density), nblocks))
        return 1

    mean = density.mean(axis=0)
    if args.save_reference:
        np.savetxt(REFERENCE, np.column_stack([x, mean]), fmt=["%.1f", "%.6f"],
                   header="time-averaged number density of in.equilibrium\nx density")
        print("Saved {}".format(REFERENCE))
        return 0

    x_ref, reference = np.loadtxt(REFERENCE, unpack=True)
    if len(x) != len(x_ref) or not np.allclose(x, x_ref):
        print("FAILED: the bins differ from those of the reference")
        return 1
    difference = mean - reference
    rmse = np.sqrt(np.mean(difference**2))
    # a comparison with NaN is false, so invalid data fail the test
    passed = bool(rmse <= args.tolerance)

    worst = np.argmax(np.abs(difference))
    print("Density field compared with the reference simulation, {} bins".format(len(x)))
    print("  MAE            {:.4f}".format(np.abs(difference).mean()))
    print("  largest error  {:.4f} at x = {:.1f}".format(abs(difference[worst]), x[worst]))
    print("  RMSE           {:.4f}   tolerance {:.4f}".format(rmse, args.tolerance))

    error = np.zeros_like(mean)
    if len(density) > 1:
        error = density.std(axis=0, ddof=1) / np.sqrt(len(density))
    try:
        plot(x, mean, error, reference, buffer, length, args.tolerance, "density.png")
    except ImportError as err:
        print("No plot, Matplotlib is not usable: {}".format(err))

    print("PASSED" if passed else "FAILED: the density error exceeds the tolerance")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
