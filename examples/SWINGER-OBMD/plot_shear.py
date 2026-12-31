#!/usr/bin/env python3
"""Plot density, velocity and temperature of in.swinger_dpd_obmd along x.

Run in the directory that contains profile.dat. The bands are bootstrap standard
errors. Needs NumPy and Matplotlib.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import profiles

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--skip", type=float, default=10.0,
                    help="time in ps after the start of the shear that is left out")
parser.add_argument("--block", type=float, default=5.0, help="length of a bootstrap block in ps")
args = parser.parse_args()

steps, x, fields = profiles.read("profile.dat")
interval = (steps[1] - steps[0]) * profiles.DT
keep = (steps - steps[0]) * profiles.DT >= args.skip
fields = {name: values[keep] for name, values in fields.items()}
block = max(1, int(round(args.block / interval)))
nm = x * profiles.LENGTH

fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
table = [nm]
for ax, name, unit, label in (
        (axes[0], "density/mass", profiles.DENSITY, "density (g/cm$^3$)"),
        (axes[1], "v_vflow", profiles.VELOCITY, "velocity $v_y$ (m/s)"),
        (axes[2], "temp", profiles.TEMPERATURE, "temperature (K)")):
    mean = profiles.average(fields, name) * unit
    error = profiles.bootstrap(fields, name, block) * unit
    table += [mean, error]
    # leave out the outermost bins, they hold hardly any atoms
    show = fields["Ncount"].mean(axis=0) > 0.1 * fields["Ncount"].mean()
    for low, high, color in ((-26.47, -15.2, "#e6e6e2"), (15.2, 26.47, "#e6e6e2"),
                             (-7.9, -5.05, "#f3f3f0"), (5.05, 7.9, "#f3f3f0")):
        ax.axvspan(low * profiles.LENGTH, high * profiles.LENGTH, color=color, lw=0)
    ax.fill_between(nm[show], (mean - error)[show], (mean + error)[show], color="#2a78d6",
                    alpha=0.35, lw=0)
    ax.plot(nm[show], mean[show], color="#2a78d6", lw=1.3)
    ax.set_ylabel(label)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].set_ylim(0, 1.3)
axes[0].axhline(1.0, color="#777777", lw=1, ls="--")
axes[2].axhline(298.0, color="#777777", lw=1, ls="--")
for position, text in ((-20.9, "buffer"), (-11.5, "DPD"), (-6.5, "hybrid"), (0, "atomistic SPC"),
                       (6.5, "hybrid"), (11.5, "DPD"), (20.9, "buffer")):
    axes[0].text(position * profiles.LENGTH, 1.31, text, ha="center", va="bottom", fontsize=9)
axes[2].set_xlim(-26.47 * profiles.LENGTH, 26.47 * profiles.LENGTH)
axes[2].set_xlabel("x (nm)")
fig.suptitle("Shear flow, average over {:.0f} ps, bands: bootstrap error".format(
    keep.sum() * interval))
fig.tight_layout()
fig.savefig("shear.png", dpi=150)
np.savetxt("shear.dat", np.column_stack(table), fmt="%.6g",
           header="x(nm) density(g/cm^3) error velocity(m/s) error temperature(K) error")
print("Saved shear.png and shear.dat")
