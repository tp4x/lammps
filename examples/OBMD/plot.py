#!/usr/bin/env python3
"""Cycle-average the ultrasound profiles and plot the wave at different times.

Run in the directory that contains drive.dat and profile.dat.
"""

import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, GRID, SHADE = "#2a78d6", "#52514e", "#c3c2b7", "#f0efec"


def read_profile(filename):
    """Return steps, bin centers, and density and velocity as [time, bin]."""
    steps, blocks = [], []
    with open(filename) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            step, nbins, _ = line.split()
            steps.append(int(step))
            blocks.append([[float(v) for v in next(f).split()] for _ in range(int(nbins))])
    data = np.array(blocks)
    return np.array(steps), data[0, :, 1], data[:, :, 3], data[:, :, 4]


def cycle_average(values, nphase):
    """Average equal phases of all cycles. Return the mean and its standard error."""
    cycles = values.reshape(-1, nphase, values.shape[1])
    return cycles.mean(axis=0), cycles.std(axis=0, ddof=1) / np.sqrt(len(cycles))


def fit_waves(x, wave, phase, period):
    """Fit a right- and a left-moving sine wave. Return sound speed and amplitudes."""
    first = 2 * np.mean(wave * np.exp(-2j * np.pi * phase)[:, None], axis=0)
    best = None
    for c in np.linspace(2.0, 8.0, 1201):
        k = 2 * np.pi / (period * c)
        basis = np.column_stack([np.exp(-1j * k * x), np.exp(1j * k * x)])
        coeff = np.linalg.lstsq(basis, first, rcond=None)[0]
        error = np.linalg.norm(basis @ coeff - first)
        if best is None or error < best[0]:
            best = (error, c, abs(coeff[0]), abs(coeff[1]))
    return best[1:]


def mark_buffers(ax, buffer, length):
    ax.axvspan(0, buffer, color=SHADE, lw=0)
    ax.axvspan(length - buffer, length, color=SHADE, lw=0)


def snapshots(x, mean, error, phase, buffer, length, label, title, filename):
    """Plot ten cycle-averaged snapshots, evenly spaced over one period."""
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.4), sharex=True, sharey=True,
                             layout="constrained")
    roi = (x > buffer) & (x < length - buffer)
    limit = 1.25 * np.abs(mean[:, roi]).max()
    for n, ax in enumerate(axes.flat):
        i = int(round(n * len(phase) / 10)) % len(phase)
        mark_buffers(ax, buffer, length)
        ax.axhline(0, color=GRID, lw=0.8)
        ax.fill_between(x, mean[i] - error[i], mean[i] + error[i], color=BLUE, alpha=0.25, lw=0)
        ax.plot(x, mean[i], color=BLUE, lw=2)
        ax.set_title(f"t = {phase[i]:.3f} T", loc="left", color=INK, fontsize=11)
        ax.set(xlim=(0, length), ylim=(-limit, limit))
        ax.tick_params(colors=INK)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", weight="bold")
    fig.supxlabel("x (LJ length)     gray: OBMD buffers     band: standard error", color=INK)
    fig.supylabel(label, color=INK)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def space_time(x, mean, buffer, length, speed, filename):
    """Plot the averaged period (shown twice) against position."""
    nphase = len(mean)
    roi = (x > buffer) & (x < length - buffer)
    limit = np.abs(mean[:, roi]).max()
    colors = matplotlib.colors.LinearSegmentedColormap.from_list(
        "diverging", ["#2a78d6", "#f0efec", "#e34948"])
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    image = ax.imshow(np.vstack([mean, mean])[:, roi], origin="lower", aspect="auto",
                      extent=(buffer, length - buffer, 0, 2), cmap=colors,
                      vmin=-limit, vmax=limit)
    ax.set(xlabel="x (LJ length)", ylabel="t / T")
    ax.set_title(f"Cycle-averaged velocity wave, {nphase} phases, c = {speed:.2f}",
                 loc="left", weight="bold")
    fig.colorbar(image, ax=ax, label="x velocity - time average (LJ units)")
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip", type=int, default=4, help="cycles to discard at the start")
    args = parser.parse_args()

    start, dt, period, dp, _, rho, buffer, length = np.loadtxt("drive.dat")
    steps, x, density, velocity = read_profile("profile.dat")
    stride = steps[1] - steps[0]
    nphase = int(round(period / stride))
    ncycles = len(steps) // nphase
    if ncycles - args.skip < 2:
        raise SystemExit("Need at least two cycles after the skipped ones")

    keep = slice(args.skip * nphase, ncycles * nphase)
    # each profile is an average over the preceding stride steps
    phase = (steps[:nphase] - start - 0.5 * (stride - 1)) / period
    u, u_err = cycle_average(velocity[keep], nphase)
    n, n_err = cycle_average(density[keep], nphase)
    roi = (x > buffer) & (x < length - buffer)
    n0, u0 = n[:, roi].mean(), u[:, roi].mean()
    u -= u.mean(axis=0)
    n -= n.mean(axis=0)
    np.savez("cycle_average.npz", phase=phase, x=x, velocity=u, velocity_error=u_err,
             density=n, density_error=n_err)

    used = ncycles - args.skip
    speed, right, left = fit_waves(x[roi], u[:, roi], phase, period * dt)
    print(f"Averaged cycles:                  {used}")
    print(f"Mean density, mean velocity:      {n0:.4f}, {u0:.4f}")
    print(f"Sound speed from fit:             {speed:.2f}")
    print(f"Velocity amplitude right-moving:  {right:.4f}")
    print(f"Velocity amplitude left-moving:   {left:.4f}")
    print(f"Mean standard error of velocity:  {u_err[:, roi].mean():.4f}")

    snapshots(x, u, u_err, phase, buffer, length, "x velocity - time average",
              f"Velocity at ten times of the period T, average of {used} cycles",
              "velocity.png")
    snapshots(x, n, n_err, phase, buffer, length, "number density - time average",
              f"Density at ten times of the period T, average of {used} cycles",
              "density.png")
    space_time(x, u, buffer, length, speed, "space_time.png")


if __name__ == "__main__":
    main()
