#!/usr/bin/env python3
"""Compare the thermodynamic force found by a short in.td_update with a reference.

The force starts at zero and is corrected twice, after 0.5 and 1 ps. It is still
far from the final force. The test only checks that the corrections are computed
as before. The seeds are fixed, so a correct run repeats the reference.

Run in the directory that contains td_force_final.dat. The exit status is 0 if the
root mean square error is within the tolerance and 1 if not. Needs NumPy.
"""
import argparse
import os
import sys

import numpy as np

import profiles

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_td_update.dat")


def plot(r, force, reference, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(r * profiles.LENGTH, force, color="#2a78d6", lw=2, label="this run")
    ax.plot(r[::15] * profiles.LENGTH, reference[::15], "o", mfc="none", color="#52514e", ms=4,
            label="reference")
    ax.set(xlabel="distance from the center (nm)", ylabel="thermodynamic force (LJ units)")
    ax.set_title("Force after two corrections, starting from zero", loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(filename, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.05, help="LJ units")
    parser.add_argument("--save-reference", action="store_true",
                        help="store this run as the new reference")
    args = parser.parse_args()

    r, force = np.loadtxt("td_force_final.dat", unpack=True)
    if args.save_reference:
        np.savetxt(REFERENCE, np.column_stack([r, force]), fmt="%.6f",
                   header="force of run.sh td-update: distance from the center, force")
        print("Saved {}".format(REFERENCE))
        return 0
    r_ref, reference = np.loadtxt(REFERENCE, unpack=True)
    if len(r) != len(r_ref) or not np.allclose(r, r_ref, atol=1e-5):
        print("FAILED: the distances differ from those of the reference")
        return 1
    rmse = np.sqrt(np.mean((force - reference)**2))
    # a comparison with NaN is false, so invalid data fail the test
    passed = bool(rmse <= args.tolerance)
    print("Thermodynamic force after two corrections (LJ units)")
    print("  largest {:.3f}   RMSE {:.5f}   tolerance {:g}".format(
        np.abs(force).max(), rmse, args.tolerance))
    try:
        plot(r, force, reference, "td_force.png")
    except ImportError as err:
        print("No plot, Matplotlib is not usable: {}".format(err))
    print("PASSED" if passed else "FAILED: the error exceeds the tolerance")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
