"""Read the coupled profiles written by in.equilibrium and in.ultrasound."""

import numpy as np

LEFT, RIGHT = 48, 112    # DPD region between the two LBM regions
DENSITY = 4.0            # LJ density of one lattice density unit
CELLS = 4                # averaging bin, the interfaces lie on bin edges


def read_lattice(filename="LBM_X_Profile.out"):
    """Return steps, cell centers, density and lattice velocity as [step, cell]."""
    data = np.loadtxt(filename, usecols=(0, 2, 4, 5))
    steps = np.unique(data[:, 0])
    data = data.reshape(len(steps), -1, 4)
    return steps, data[0, :, 1], data[:, :, 2] * DENSITY, data[:, :, 3]


def read_particles(filename="dpd.out"):
    """Return steps, bin centers, density and velocity as [step, bin]."""
    steps, blocks = [], []
    with open(filename) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            step, nbins = line.split()[:2]
            steps.append(int(step))
            blocks.append([[float(v) for v in next(f).split()] for _ in range(int(nbins))])
    data = np.array(blocks)
    return np.array(steps), data[0, :, 1], data[:, :, 4], data[:, :, 3]


def core(x):
    """Select the cells of the DPD region without the overlapping buffers."""
    return (x > LEFT) & (x < RIGHT)
