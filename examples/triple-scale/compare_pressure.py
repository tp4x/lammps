#!/usr/bin/env python3
"""Compare 50-step windows from the 500-step pressure runs."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--no-td", action="store_true", help="include the control without TD force")
args = parser.parse_args()
out = Path(__file__).resolve().parent / "output"
fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, layout="constrained")
cases = [("long", "Original", "#667382"), ("lb-pressure", "LB reference 13.69", "#11649c"),
         ("fixed-pressure", "Fixed buffer 13.69", "#bf501d")]
if args.no_td:
    cases.append(("no-td", "Fixed, no TD force", "#138466"))
for folder, label, color in cases:
    path = out / folder
    windows = np.loadtxt(path / "windows.dat")
    pressure = np.loadtxt(path / "buffer-pressure.dat")
    if not (np.array_equal(windows[:, 0], np.arange(50, 501, 50)) and
            np.array_equal(pressure[:, 0], np.arange(1, 501))):
        raise ValueError(f"Expected 500 LBM steps in {path}")
    # Subtract the same original reference in every run.
    delta = pressure[:, 1:].reshape(10, 50, 2).mean(axis=(1, 2)) - 1 / 3
    # EQ uses the arithmetic mean of the incoming LB and particle normal fluxes.
    flux = np.loadtxt(path / "LBM_StreamedNormalFlux.out")
    published = np.loadtxt(path / "MDLBM_TractionPublished.out")
    if not np.allclose(flux[:, 5:7], published[:, 1:3]):
        raise ValueError(f"Inconsistent pressure records in {path}")
    _, rho, speed, stride = np.loadtxt(path / "scales.dat")[:4]
    if not np.array_equal(flux[:, 0], stride * pressure[:, 0]):
        raise ValueError(f"Unexpected sampling interval in {path}")
    md = 2 * flux[:, 5:7] - flux[:, 1:3]
    md_delta = (md.reshape(10, 50, 2).mean(axis=(1, 2)) - 7.6) / (rho * speed**2)
    for ax, values in zip(axes, (windows[:, 4], delta, md_delta, windows[:, 2])):
        ax.plot(windows[:, 0], values, ".-", color=color, label=label)
    print(f"{label}: DPD {windows[:, 4].mean():.5f}, last 250 {windows[5:, 4].mean():.5f}, "
          f"SPC {windows[:, 3].mean():.5f}, buffer pressure {pressure[:, 1:].mean():.8f}, "
          f"MD slab Pxx {md.mean():.4f} input units, velocity RMS {windows[-1, 2]:.5e}")
axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(cases), frameon=False)
axes[0].set_ylabel("DPD density (LB)")
axes[1].set_ylabel("Buffer pressure above\noriginal reference (LB)")
axes[1].axhline(0, color="0.5", ls="--", lw=1)
axes[2].set_ylabel("DPD slab flux above\noriginal reference (LB)")
axes[3].set_ylabel("Cumulative velocity\nprofile RMS (LB)")
axes[3].set_xlabel("End of 50-step window (LBM steps)")
axes[3].set_xticks(windows[:, 0])
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
fig.savefig(out / "pressure-comparison.png", dpi=160)
