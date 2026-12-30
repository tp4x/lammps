#!/usr/bin/env python3
"""Plot velocity and density in the physical regions of the ultrasound case."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

start, dt, period, amplitude, _ = np.loadtxt("drive.dat")
lb = np.loadtxt("LBM_X_Profile.out", usecols=(0, 2, 4, 5))
steps = np.unique(lb[:, 0])
stride = steps[1] - steps[0]
steps = steps[steps > start]
lb = lb[lb[:, 0] > start].reshape(len(steps), -1, 4)
x = lb[0, :, 1]
np.testing.assert_equal(lb[:, 0, 0], steps)

# One cell is one LJ length. The reference densities are 1 in lattice
# units and 4 in LJ units for these unit-mass DPD particles.
velocity = lb[:, :, 3] / (stride * dt)
density = lb[:, :, 2] * 4.0
phase = (steps - start - stride) / period
np.testing.assert_allclose(velocity[:, 0], amplitude * np.sin(2 * np.pi * phase),
                           atol=1e-6, rtol=1e-5)

# The particle buffers overlap the lattice. Use only the central DPD bins.
left, right = 48, 112
core = (x >= left) & (x < right)
velocity[:, core] = np.nan
density[:, core] = np.nan
with open("dpd.out") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        step, bins, _ = line.split()
        sample = np.loadtxt(f, max_rows=int(bins), usecols=(1, 3, 4))
        if int(step) <= start:
            continue
        i = np.searchsorted(steps, int(step))
        np.testing.assert_equal(steps[i], int(step))
        np.testing.assert_allclose(sample[:, 0], x)
        velocity[i, core] = sample[core, 1]
        density[i, core] = sample[core, 2]

if not np.isfinite(velocity).all() or not np.isfinite(density).all():
    raise ValueError("Missing or non-finite velocity or density samples")


def mark_regions(ax):
    for edge in (left, right):
        ax.axvline(edge, color="#243349", lw=1, ls="--")
    for center, name in [(24, "LBM"), (80, "DPD"), (136, "LBM")]:
        ax.text(center, 1.02, name, transform=ax.get_xaxis_transform(), ha="center")


def space_time(positions, values, title, label, low, high, filename):
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    field = ax.pcolormesh(positions, phase, values, cmap="RdBu_r", shading="nearest",
                          vmin=low, vmax=high)
    mark_regions(ax)
    ax.set(xlabel="Position along x (LJ length)", ylabel="Cycles since piston start")
    ax.set_title(title, loc="left", pad=29, weight="bold")
    fig.colorbar(field, ax=ax, label=label, extend="both")
    fig.savefig(filename, dpi=160)
    plt.close(fig)


space_time(x, velocity, "Ultrasound from the left inlet", "Axial velocity (LJ units)",
           -amplitude, amplitude, "ultrasound.png")
# Neither interface cuts through a four-cell bin.
bin_centers = x.reshape(-1, 4).mean(axis=1)
bin_density = density.reshape(len(steps), -1, 4).mean(axis=2)
space_time(bin_centers, bin_density, "Mass density averaged over four cells",
           "Mass density (LJ units)", 3.8, 4.2, "density.png")

# Average over four neighboring cells at each probe to reduce particle noise.
fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
for ax, center, name, color in zip(axes, (12, 80, 148), ("Left LBM", "DPD", "Right LBM"),
                                   ("#185994", "#a74016", "#087467")):
    probe = (x >= center - 2) & (x < center + 2)
    ax.axhline(0, color="#8796a6", lw=0.8)
    ax.plot(phase, velocity[:, probe].mean(axis=1), color=color, lw=1.5)
    ax.set_title(f"{name}   |   x = {center}", loc="left", color=color, weight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0)
axes[-1].set_xlabel("Cycles since piston start")
fig.supylabel("Axial velocity (LJ units)")
fig.savefig("velocity.png", dpi=160)
plt.close(fig)

# Compare the nearest saved snapshots at four phases of the final cycle.
fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
for ax, fraction in zip(axes.flat, (0, 0.25, 0.5, 0.75)):
    i = np.argmin(np.abs(phase - (np.floor(phase[-1]) + fraction)))
    ax.axhline(0, color="#8796a6", lw=0.8)
    ax.axvspan(left, right, color="#e0f2ed")
    ax.plot(x, velocity[i], color="#164870", lw=1.5)
    ax.set_title(f"Piston phase {360 * (phase[i] % 1):.0f} degrees", loc="left")
    ax.set_xlim(0, 160)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Axial velocity in the final cycle   |   DPD region shaded", weight="bold")
fig.supxlabel("Position along x (LJ length)")
fig.supylabel("Axial velocity (LJ units)")
fig.savefig("phases.png", dpi=160)
