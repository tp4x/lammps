#!/usr/bin/env python3
"""Plot physical regions only, excluding OBMD buffers and the virtual LB core."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "SWINGER-OBMD"))
import profiles

scales = np.loadtxt("scales.dat")
face, rho, speed, stride = scales[:4]
# Older equilibrium runs use the original pressure reference.
pref = scales[4] if scales.size >= 5 else 7.6
fixed = scales.size >= 6 and scales[5] == 1
# in.triple-scale places each interface ten cells from the center.
dx = face / 10
stress_scale = rho * speed**2
impulse_scale = rho * dx**3 * speed
target_temp = 3.8132
steps, x, md = profiles.read("profile.dat")
lb = np.loadtxt("LBM_X_Profile.out", usecols=(0, 2, 4, 5))
pressure = np.loadtxt("MDLBM_TractionPublished.out", usecols=(0, 1, 2), ndmin=2)
expected = np.arange(stride, steps[-1] + 1, stride)
if not (np.array_equal(pressure[:, 0], expected) and
        np.array_equal(np.unique(lb[:, 0]), expected)):
    raise ValueError("Missing or repeated coupling steps")
lb = lb.reshape(len(expected), 34, 4)
if not all(np.isfinite(a).all() for a in [lb, pressure, *md.values()]):
    raise ValueError("Non-finite profile or pressure")

# SWINGER runs before wlblmp, so each publication applies in the next interval.
# Compare the buffer pressure terms using a common datum across runs.
buffer = np.full_like(pressure[:, 1:], pref)
if not fixed:
    buffer[1:] = pressure[:-1, 1:]
buffer_lb = 1 / 3 + (buffer - 7.6) / stress_scale
np.savetxt("buffer-pressure.dat", np.column_stack((expected / stride, buffer_lb)),
           header="interval_end_LB left_LB right_LB (common reference 7.6)")
# Undo pressure_offset_md so the reference pressure is rho_LB / 3.
pressure[:, 1:] = 1 / 3 + (pressure[:, 1:] - pref) / stress_scale
inside = np.abs(x) < face
x = x[inside]
counts = md["Ncount"][:, inside]
density = md["density/mass"][:, inside].mean(axis=0) / rho
temperature = np.average(md["temp"][:, inside], weights=counts, axis=0) / target_temp
mass = counts * md["v_m"][:, inside]
momentum = counts * md["v_mx"][:, inside] / speed
velocity = momentum.sum(axis=0) / mass.sum(axis=0)
xl = lb[0, :, 1]
dl = lb[:, :, 2].mean(axis=0)
ul = lb[:, :, 3].mean(axis=0)

print(f"{len(expected)} LBM steps (lattice units, temperature relative to target)")
for name, mask in [("SPC", abs(x) < 5.0537), ("DPD", abs(x) > 7.8964)]:
    print(f"{name} mean density {density[mask].mean():.3f}, "
          f"T/T0 {temperature[mask].mean():.5f}, ux {velocity[mask].mean():.5e}")
print(f"LB mean density {dl[abs(xl) > face].mean():.3f}, "
      f"ux {ul[abs(xl) > face].mean():.5e}")
print("Mean published pressure (LB, run reference)", pressure[:, 1:].mean(axis=0))
print("Buffer source", "fixed" if fixed else "waLBerla")
print("Mean buffer pressure (LB, common reference)", buffer_lb.mean(axis=0))
print("Mean buffer pressure (MD input units)", buffer.mean(axis=0))

# The velocity correction matches extrapolated face velocities, not bin centers.
# Both MD sample bins receive the same velocity shift. md_mass includes any
# tapered extension, so applied_md_impulse / md_mass gives that shift.
relax = np.loadtxt("MD_LB_NormalRelaxation.out", ndmin=2)
if not (np.array_equal(relax[:, 0], np.repeat(expected, 2)) and
        np.array_equal(relax[:, 1], np.tile([0, 1], len(expected))) and
        np.isfinite(relax).all()):
    raise ValueError("Missing or invalid velocity corrections")
before = relax[:, 4] - relax[:, 5]
after = before + relax[:, 8] / relax[:, 2] - relax[:, 10]
print(f"Particle profile RMS relative to rest {np.sqrt(np.mean(velocity**2)):.5e}")
print(f"RMS published pressure difference {np.sqrt(np.mean((pressure[:, 1]-pressure[:, 2])**2)):.5e}")
print(f"Max unmatched impulse {np.max(abs(relax[:, 7]+relax[:, 8])) / impulse_scale:.3g}")
for side, name in enumerate(("Left", "Right")):
    rms = [np.sqrt(np.mean(a[side::2]**2)) / speed for a in (before, after)]
    print(f"{name} face RMS velocity gap before {rms[0]:.5e}, after {rms[1]:.3g}")

fig, axes = plt.subplots(4, 1, figsize=(10, 9), layout="constrained")
fig.suptitle(f"SPC water and waLBerla   /   {steps[-1] / stride:g} LBM steps", fontsize=16)
for i, (ax, values, label, ref) in enumerate(zip(
        axes, [density, velocity, temperature],
        ["Density (LB)", "Axial velocity (LB)", "Temperature $T/T_0$"], [1, 0, 1])):
    ax.set_xlim(-17, 17)
    ax.axhline(ref, ls="--", color="0.5", lw=1)
    ax.plot(x / dx, values, ".-", color="#154769")
    for sign in (-1, 1):
        for lo, hi, color in [(5.0537, 7.8964, "#ffe8b5"), (face, 17 * dx, "#def4ec")]:
            ax.axvspan(sign * lo / dx, sign * hi / dx, color=color, zorder=-1)
        if i < 2:
            side = sign * xl > face
            ax.plot(xl[side] / dx, (dl if i == 0 else ul)[side], "o-", color="#087e69", ms=4)
    ax.set_ylabel(label)
    ax.margins(y=0.25)
    if i < 2:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("Position (lattice cells)")
for pos, label in zip([-21, -11.7, -6.5, 0, 6.5, 11.7, 21],
                      ["LBM", "DPD", "Hybrid", "SPC", "Hybrid", "DPD", "LBM"]):
    axes[0].text(pos / dx, 0.96, label, transform=axes[0].get_xaxis_transform(),
                 ha="center", va="top", fontsize=9)
ax = axes[-1]
ax.axhline(1 / 3, ls="--", color="0.5", lw=1, label="Fixed buffer" if fixed else "Reference")
for col, label, color in [(1, "Left", "#154769"), (2, "Right", "#c85821")]:
    ax.plot(pressure[:, 0] / stride, pressure[:, col], ".-", color=color, label=label)
ax.set(xlabel="Time (LBM steps)", ylabel="Published pressure (LB)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.21), frameon=False)
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.savefig("equilibrium.png", dpi=160)

# Compare non-overlapping 50 LBM step windows with the cumulative mean profile.
window_steps = int(50 * stride)
if steps[-1] >= 2 * window_steps and steps[-1] % window_steps == 0:
    if not np.array_equal(steps, np.arange(100, steps[-1] + 1, 100)):
        raise ValueError("Expected one particle profile every 100 MD steps")
    rows = []
    for end in range(window_steps, steps[-1] + 1, window_steps):
        window = (steps > end - window_steps) & (steps <= end)
        lattice = (expected > end - window_steps) & (expected <= end)
        cumulative = steps <= end
        profile = momentum[cumulative].sum(axis=0) / mass[cumulative].sum(axis=0)
        ux = momentum[window].sum() / mass[window].sum()
        dens = md["density/mass"][window][:, inside].mean(axis=0) / rho
        temp = np.average(md["temp"][window][:, inside], weights=counts[window]) / target_temp
        rows.append([end / stride, ux, np.sqrt(np.mean(profile**2)),
                     dens[abs(x) < 5.0537].mean(), dens[abs(x) > 7.8964].mean(),
                     lb[lattice][:, abs(xl) > face, 2].mean(), temp])
    np.savetxt("windows.dat", rows, fmt="%.9g",
               header="end_LB mean_ux cumulative_profile_RMS rho_SPC rho_DPD rho_LB T_over_T0")
    time, ux, rms, spc, dpd, fluid, temp = np.array(rows).T
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, layout="constrained")
    fig.suptitle(f"Equilibrium check   /   {time[0]:g} LBM steps per window")
    axes[0].plot(time, ux, "o-", label="Particle mean", color="#154769")
    axes[0].plot(time, rms, "o-", label="Cumulative profile RMS", color="#c85821")
    for series, name, color in [(spc, "SPC", "#154769"), (dpd, "DPD", "#c85821"),
                                (fluid, "LBM", "#087e69")]:
        axes[1].plot(time, series, "o-", label=name, color=color)
    axes[2].plot(time, temp, "o-", color="#154769")
    for i, (ax, label) in enumerate(zip(axes, ["Axial velocity (LB)", "Density (LB)", "Particle $T/T_0$"])):
        ax.set_ylabel(label)
        ax.axhline(0 if i == 0 else 1, color="0.5", ls="--", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        if i < 2:
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3)
    axes[-1].set_xlabel("Window end (LBM steps)")
    axes[-1].set_xticks(time[::max(1, len(time) // 10)])
    fig.savefig("convergence.png", dpi=160)
