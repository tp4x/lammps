#!/usr/bin/env python3
"""Compare the density field of in.equilibrium with a stored reference simulation.

Run in the output directory of in.equilibrium. The field consists of the LBM
density outside and the DPD density inside of 48 < x < 112, averaged over 4
cells to reduce particle noise. The exit status is 0 if the root mean square
error is within the tolerance and 1 if not. Needs NumPy. A plot is saved if Matplotlib is available.
"""

import argparse
import os
import sys

import numpy as np

from profiles import CELLS, LEFT, RIGHT, core, read_lattice, read_particles

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_equilibrium.dat")


def plot(x, density, reference, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axvspan(LEFT, RIGHT, color="#f0efec", lw=0)
    ax.plot(x, density, color="#2a78d6", lw=2, label="this run")
    ax.plot(x, reference, "o", mfc="none", color="#52514e", ms=4, label="reference")
    for center, name in ((24, "LBM"), (80, "DPD"), (136, "LBM")):
        ax.text(center, 0.95, name, transform=ax.get_xaxis_transform(), ha="center")
    ax.set(xlim=(0, 160), ylim=(3.5, 4.5), xlabel="x (LJ length)", ylabel="density (LJ units)")
    ax.set_title("Equilibrium density", loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.035,
                        help="largest accepted RMSE of the density")
    parser.add_argument("--save-reference", action="store_true",
                        help="store this run as the new reference instead of checking it")
    args = parser.parse_args()

    equil, blocks, block = np.loadtxt("settings.dat")
    last = equil + blocks * block
    steps, x, lattice, _ = read_lattice()
    samples, x_dpd, particles, _ = read_particles()
    used = samples > equil
    if steps[-1] != last or samples[-1] != last or used.sum() != blocks:
        print("FAILED: the run did not reach step {:.0f}".format(last))
        return 1
    np.testing.assert_allclose(x, x_dpd)

    inside = core(x)
    density = lattice[steps > equil].mean(axis=0)
    density[inside] = particles[used].mean(axis=0)[inside]
    x, density = [a.reshape(-1, CELLS).mean(axis=1) for a in (x, density)]
    inside = core(x)
    if args.save_reference:
        np.savetxt(REFERENCE, np.column_stack([x, density]), fmt=["%.1f", "%.6f"],
                   header="time-averaged density of in.equilibrium\nx density")
        print("Saved {}".format(REFERENCE))
        return 0

    x_ref, reference = np.loadtxt(REFERENCE, unpack=True)
    np.testing.assert_allclose(x, x_ref)
    rmse = np.sqrt(np.mean((density - reference)**2))
    # a comparison with NaN is false, so invalid data fail the test
    passed = bool(rmse <= args.tolerance)
    print("Density field compared with the reference simulation, {} bins".format(len(x)))
    print("  mean density  LBM {:.4f}  DPD {:.4f}".format(density[~inside].mean(),
                                                         density[inside].mean()))
    print("  RMSE          {:.4f}   tolerance {:.4f}".format(rmse, args.tolerance))

    try:
        plot(x, density, reference, "density.png")
    except ImportError as err:
        print("No plot, Matplotlib is not usable: {}".format(err))

    print("PASSED" if passed else "FAILED: the density error exceeds the tolerance")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
