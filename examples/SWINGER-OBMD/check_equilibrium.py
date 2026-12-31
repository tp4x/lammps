#!/usr/bin/env python3
"""Compare the density and temperature of in.equilibrium with a stored reference.

The seeds are fixed, so a correct run repeats the reference run almost exactly on
any number of cores. The plot also shows the average of a long simulation with
bootstrap errors. It is not used for the check, because a run of 1 ps differs from
it by more than most errors in the input would change.

Run in the directory that contains profile.dat. The exit status is 0 if the root
mean square errors are within the tolerances and 1 if not. Needs NumPy. The plot
needs Matplotlib and is left out without it.
"""

import argparse
import os
import sys

import numpy as np

import profiles

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "reference_equilibrium.dat")
QUANTITIES = (("density/mass", profiles.DENSITY, "density (g/cm^3)"),
              ("temp", profiles.TEMPERATURE, "temperature (K)"))
OUTER = 24.0             # beyond this |x| the buffers are almost empty


def plot(x, means, reference, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    nm = x * profiles.LENGTH
    for i, (ax, (_, _, label)) in enumerate(zip(axes, QUANTITIES)):
        for low, high, color in ((-26.47, -15.2, "#e6e6e2"), (15.2, 26.47, "#e6e6e2"),
                                 (-7.9, -5.05, "#f3f3f0"), (5.05, 7.9, "#f3f3f0")):
            ax.axvspan(low * profiles.LENGTH, high * profiles.LENGTH, color=color, lw=0)
        run, average, error = reference[1 + 3 * i:4 + 3 * i]
        ax.plot(nm, means[i], color="#2a78d6", lw=1.2, label="this run")
        ax.plot(nm, run, "o", mfc="none", color="#2a78d6", ms=3.5, mew=0.7, label="reference run")
        ax.fill_between(nm, average - error, average + error, color="#eb6834", alpha=0.4, lw=0)
        ax.plot(nm, average, color="#eb6834", lw=1.4, label="long average, bootstrap error")
        ax.set_ylabel(label)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylim(0, 1.4)
    axes[1].set_ylim(250, 350)
    axes[0].legend(loc="lower center", frameon=False)
    axes[1].set_xlim(nm[0], nm[-1])
    axes[1].set_xlabel("x (nm)   dark gray: buffers, light gray: hybrid regions")
    axes[0].set_title("SWINGER-OBMD water at rest", loc="left")
    fig.tight_layout()
    fig.savefig(filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance-density", type=float, default=0.01, help="g/cm^3")
    parser.add_argument("--tolerance-temperature", type=float, default=1.0, help="K")
    parser.add_argument("--times", type=int, default=10,
                        help="number of profiles that must be in profile.dat")
    parser.add_argument("--save-reference", metavar="FILE",
                        help="store this run as the new reference, together with the average "
                             "of the long simulation in FILE")
    parser.add_argument("--block", type=int, default=200,
                        help="profiles in one bootstrap block of the long simulation")
    args = parser.parse_args()

    _, x, fields = profiles.read("profile.dat")
    if len(fields["Ncount"]) != args.times:
        print("FAILED: found {} of {} profiles".format(len(fields["Ncount"]), args.times))
        return 1
    means = [profiles.average(fields, name) * unit for name, unit, _ in QUANTITIES]

    if args.save_reference:
        _, _, long_run = profiles.read(args.save_reference)
        columns = [x]
        for mean, (name, unit, _) in zip(means, QUANTITIES):
            columns += [mean, profiles.average(long_run, name) * unit,
                        profiles.bootstrap(long_run, name, args.block) * unit]
        np.savetxt(REFERENCE, np.column_stack(columns), fmt="%.6g",
                   header="reference run of in.equilibrium, long average and its bootstrap error\n"
                          "x density(g/cm^3) average error temperature(K) average error")
        print("Saved {}".format(REFERENCE))
        return 0

    reference = np.loadtxt(REFERENCE, unpack=True)
    if len(x) != len(reference[0]) or not np.allclose(x, reference[0], atol=1e-3):
        print("FAILED: the bins differ from those of the reference")
        return 1
    inside = np.abs(x) < OUTER
    print("Profiles compared with the reference run, {} bins".format(inside.sum()))
    passed = True
    tolerances = (args.tolerance_density, args.tolerance_temperature)
    for i, (mean, tolerance) in enumerate(zip(means, tolerances)):
        rmse = np.sqrt(np.mean((mean - reference[1 + 3 * i])[inside]**2))
        # a comparison with NaN is false, so invalid data fail the test
        ok = bool(rmse <= tolerance)
        passed = passed and ok
        print("  {:18s} RMSE {:8.5f}   tolerance {:g}   {}".format(
            QUANTITIES[i][2], rmse, tolerance, "ok" if ok else "TOO LARGE"))
    try:
        plot(x, means, reference, "equilibrium.png")
    except ImportError as err:
        print("No plot, Matplotlib is not usable: {}".format(err))
    print("PASSED" if passed else "FAILED: an error exceeds its tolerance")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
