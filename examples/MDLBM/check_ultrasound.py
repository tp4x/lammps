#!/usr/bin/env python3
"""Compare the wave of in.ultrasound with a stored reference simulation.

Run in the output directory of in.ultrasound. The first cycles are discarded
and equal phases of the others are averaged, in bins of 4 cells and 1/16 of the
period. The exit status is 0 if the root mean square errors of the velocity and
density waves are within the tolerances and 1 if not. Needs NumPy. The axial
velocity along x at three phases is plotted if Matplotlib is available.
"""

import argparse
import os
import sys

import numpy as np

from profiles import CELLS, LEFT, RIGHT, core, read_lattice, read_particles

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_ultrasound.dat")
SKIP = 2      # cycles until the wave has passed the whole box
PHASES = 16
PLOTTED = (0, 2, 4)    # phase bins in the plot: 0, 45 and 90 degrees


def cycle_average(field, per_cycle):
    """Average [sample, cell] over cycles, phase bins and cell bins."""
    field = field.reshape(-1, per_cycle, field.shape[1])[SKIP:].mean(axis=0)
    # center the first bin on phase zero
    field = np.roll(field, per_cycle // PHASES // 2, axis=0)
    return field.reshape(PHASES, per_cycle // PHASES, -1, CELLS).mean(axis=(1, 3))


def plot(x, velocity, reference, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(LEFT, RIGHT, color="#f0efec", lw=0)
    ax.axhline(0, color="#c3c2b7", lw=1)
    for i, color in zip(PLOTTED, ("#257de0", "#f47230", "#00b894")):
        ax.plot(x, velocity[i], color=color, lw=2, label="{:.0f} degrees".format(360 * i / PHASES))
        ax.plot(x, reference[i], "o", mfc="none", color=color, ms=5)
    ax.plot([], [], "o", mfc="none", color="#52514e", ms=5, label="reference")
    for center, name in ((24, "LBM"), (80, "DPD"), (136, "LBM")):
        ax.text(center, 0.95, name, transform=ax.get_xaxis_transform(), ha="center")
    top = 1.35 * np.abs(velocity).max()
    ax.set(xlim=(0, 160), ylim=(-top, top), xlabel="x (LJ length)",
           ylabel="axial velocity (LJ units)")
    ax.set_title("Cycle-averaged axial velocity at three piston phases", loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-tolerance", type=float, default=0.03,
                        help="largest accepted RMSE of the axial velocity")
    parser.add_argument("--density-tolerance", type=float, default=0.04,
                        help="largest accepted RMSE of the density")
    parser.add_argument("--save-reference", action="store_true",
                        help="store this run as the new reference instead of checking it")
    args = parser.parse_args()

    start, dt, period, _, cycles = np.loadtxt("drive.dat")
    last = start + cycles * period
    steps, x, density, velocity = read_lattice()
    samples, x_dpd, density_dpd, velocity_dpd = read_particles()
    if steps[-1] != last or samples[-1] != last:
        print("FAILED: the run did not reach step {:.0f}".format(last))
        return 1
    np.testing.assert_allclose(x, x_dpd)
    interval = steps[1] - steps[0]
    per_cycle = int(period / interval)
    if per_cycle % PHASES or cycles <= SKIP:
        print("FAILED: needs a period divisible by {:.0f} steps and more than {} cycles".format(
            PHASES * interval, SKIP))
        return 1

    velocity = velocity[steps > start] / (interval * dt)
    density = density[steps > start]
    inside = core(x)
    velocity[:, inside] = velocity_dpd[samples > start][:, inside]
    density[:, inside] = density_dpd[samples > start][:, inside]

    fields = [cycle_average(velocity, per_cycle), cycle_average(density, per_cycle)]
    phase, position = np.meshgrid(np.arange(PHASES) / PHASES,
                                  x.reshape(-1, CELLS).mean(axis=1), indexing="ij")
    if args.save_reference:
        np.savetxt(REFERENCE, np.column_stack([a.ravel() for a in (phase, position, *fields)]),
                   fmt=["%.5f", "%.1f", "%.6f", "%.6f"],
                   header="cycle-averaged wave of in.ultrasound\nphase x velocity density")
        print("Saved {}".format(REFERENCE))
        return 0

    reference = np.loadtxt(REFERENCE)
    np.testing.assert_allclose(reference[:, :2],
                               np.column_stack([phase.ravel(), position.ravel()]), atol=1e-4)
    print("Wave averaged over {:.0f} cycles, compared with the reference simulation".format(
        cycles - SKIP))
    passed = True
    for name, field, ref, tolerance in (
            ("velocity", fields[0], reference[:, 2], args.velocity_tolerance),
            ("density ", fields[1], reference[:, 3], args.density_tolerance)):
        rmse = np.sqrt(np.mean((field.ravel() - ref)**2))
        # a comparison with NaN is false, so invalid data fail the test
        passed = passed and bool(rmse <= tolerance)
        print("  {}  RMSE {:.4f}   tolerance {:.4f}".format(name, rmse, tolerance))

    try:
        plot(position[0], fields[0], reference[:, 2].reshape(PHASES, -1), "velocity.png")
    except ImportError as err:
        print("No plot, Matplotlib is not usable: {}".format(err))

    print("PASSED" if passed else "FAILED: the wave error exceeds the tolerance")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
