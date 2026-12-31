#!/usr/bin/env python3
"""Compare a validation run of the triple-scale example with its stored reference.

    check.py equilibrium|td-update [--save-reference]

Run in the output directory of the case. The seeds are fixed, so a correct run
repeats the reference almost exactly on any number of cores. The exit status is 0
if all root mean square errors are within the tolerances and 1 if not.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "SWINGER-OBMD"))
import profiles

# lattice units, temperature relative to the target, force in LJ units
TOLERANCES = {"particle density": 0.01, "particle temperature": 0.005,
              "lattice density": 0.0005, "thermodynamic force": 0.05}


def results(case):
    """Return {name: (position, value)}, averaged over the whole run."""
    face, rho = np.loadtxt("scales.dat")[:2]
    steps, x, md = profiles.read("profile.dat")
    lattice = np.loadtxt("LBM_X_Profile.out", usecols=(0, 2, 4))
    if len(steps) != 10 or len(np.unique(lattice[:, 0])) != 50:
        sys.exit("FAILED: the run did not finish 50 LBM steps")
    inside = np.abs(x) < face
    count = md["Ncount"][:, inside]
    temperature = (count * md["temp"][:, inside]).sum(axis=0) / count.sum(axis=0)
    lattice = lattice.reshape(50, -1, 3)
    out = {"particle density": (x[inside], md["density/mass"][:, inside].mean(axis=0) / rho),
           "particle temperature": (x[inside], temperature / 3.8132),
           "lattice density": (lattice[0, :, 1], lattice[:, :, 2].mean(axis=0))}
    if case == "td-update":
        out["thermodynamic force"] = np.loadtxt("td_force_final.dat", unpack=True)
    return out


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", choices=["equilibrium", "td-update"])
parser.add_argument("--save-reference", action="store_true")
args = parser.parse_args()
path = HERE / "reference_{}.dat".format(args.case.replace("-", "_"))
run = results(args.case)

if args.save_reference:
    rows = [(list(TOLERANCES).index(name), a, b) for name in run for a, b in zip(*run[name])]
    np.savetxt(str(path), rows, fmt=["%d", "%.6g", "%.7g"],
               header="quantity (" + ", ".join("{} {}".format(*q) for q in enumerate(TOLERANCES)) +
               "), position, value")
    print("Saved", path)
    sys.exit(0)

reference = np.loadtxt(str(path))
passed = True
for i, (name, tolerance) in enumerate(TOLERANCES.items()):
    if name not in run:
        continue
    position, expected = reference[reference[:, 0] == i, 1:].T
    if len(position) != len(run[name][0]) or not np.allclose(position, run[name][0], atol=1e-3):
        sys.exit("FAILED: the positions differ from the reference")
    rmse = np.sqrt(np.mean((run[name][1] - expected)**2))
    ok = bool(rmse <= tolerance)     # false for NaN
    passed = passed and ok
    print("{:21s} RMSE {:9.6f}   tolerance {:<7g} {}".format(
        name, rmse, tolerance, "ok" if ok else "TOO LARGE"))
print("PASSED" if passed else "FAILED: an error exceeds its tolerance")
sys.exit(0 if passed else 1)
