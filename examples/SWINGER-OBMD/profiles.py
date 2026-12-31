"""Read the profiles along x of the SWINGER-OBMD examples and estimate their errors."""

import numpy as np

LENGTH = 0.3166           # LJ length in nm
DENSITY = 0.83718         # LJ mass density in g/cm^3
VELOCITY = 201.525        # LJ velocity in m/s
TEMPERATURE = 78.150      # LJ temperature in K
DT = 0.001                # time step in ps


def read(filename):
    """Read a file of fix ave/chunk. Return steps, x and a dictionary of [time, bin]."""
    names, steps, blocks = None, [], []
    with open(filename) as f:
        for line in f:
            if line.startswith("# Chunk"):
                names = line.split()[2:]
            if line.startswith("#") or not line.strip():
                continue
            step, nbins = line.split()[:2]
            steps.append(int(step))
            blocks.append([[float(v) for v in next(f).split()[1:]] for _ in range(int(nbins))])
    data = np.array(blocks)
    fields = {name: data[:, :, i] for i, name in enumerate(names)}
    return np.array(steps), fields["Coord1"][0], fields


def merge(x, fields, width):
    """Combine every "width" bins. Left-over bins at the right end are dropped."""
    n = len(x) // width
    shape = (-1, n, width)
    count = fields["Ncount"][:, :n * width].reshape(shape)
    out = {"Ncount": count.sum(axis=2)}
    for name, values in fields.items():
        values = values[:, :n * width].reshape(shape)
        if name == "density/mass":
            out[name] = values.mean(axis=2)
        elif name not in ("Coord1", "Ncount"):
            out[name] = (values * count).sum(axis=2) / np.maximum(out["Ncount"], 1e-9)
    return x[:n * width].reshape(n, width).mean(axis=1), out


def average(fields, name, times=slice(None)):
    """Time average. Velocity and temperature are averages over atoms."""
    values = fields[name][times]
    if name == "density/mass":
        return values.mean(axis=0)
    count = fields["Ncount"][times]
    return (values * count).sum(axis=0) / np.maximum(count.sum(axis=0), 1e-9)


def bootstrap(fields, name, block, samples=1000, seed=1):
    """Standard error of the time average from a block bootstrap.

    Profiles that follow each other are correlated, so blocks of "block"
    consecutive profiles are drawn with replacement, not single profiles.
    """
    rng = np.random.RandomState(seed)
    ntimes = len(fields[name])
    block = min(block, ntimes)
    ndraw = int(np.ceil(ntimes / block))
    results = []
    for _ in range(samples):
        start = rng.randint(0, ntimes - block + 1, ndraw)
        times = (start[:, None] + np.arange(block)).ravel()[:ntimes]
        results.append(average(fields, name, times))
    return np.std(results, axis=0, ddof=1)
