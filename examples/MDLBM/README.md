# Coupled lattice Boltzmann and particle fluid (fix wlblmp, fix obmd)

A DPD fluid at density 4 fills 48 < x < 112 of a 160 x 6 x 6 box. waLBerla solves
the fluid on both sides with the lattice Boltzmann method (LBM). `fix obmd` opens
the DPD region and `fix wlblmp` exchanges momentum between the two.

```bash
bash run.sh                   # equilibrium, about 3 minutes on 4 cores
bash run.sh ultrasound        # sound wave, about 4 minutes
```

Each case is compared with a stored simulation. `run.sh` exits with an error if
the run fails or the root mean square error (RMSE) is too large. All files are
written to `output/equilibrium` or `output/ultrasound`, replacing those of the
previous run. Git ignores `output/`.

`run.sh` uses the executable in `LAMMPS_BIN`, a loaded EasyBuild LAMMPS module,
`build/lmp_mpi` (made by `mpi_build.sh` with EESSI), or `build-mdlbm/lmp_mpi`, in
this order. LAMMPS needs the DPD-BASIC, OBMD and MDLBM packages. `NP` sets the
number of MPI ranks. Other arguments go to LAMMPS, e.g.
`bash run.sh ultrasound -var cycles 10`. No other environment variables are
needed.

## Python

The checks need Python 3.6 or later with NumPy. The plots also need Matplotlib.
On EESSI, `run.sh` or the CI loads both. Elsewhere, create an environment at the
top of the repository, which `run.sh` finds by itself:

```bash
/usr/bin/python3.8 -m venv build-venv
build-venv/bin/pip install numpy matplotlib
```

Use a Python version that is also installed on the compute nodes. `PYTHON`
selects another interpreter.

## Equilibrium

`in.equilibrium` measures the pressure of the periodic DPD fluid, opens its ends,
and runs the coupled system for 6000 steps with zero velocity at both ends of the
box. `check_equilibrium.py` averages the density over the last 4000 steps and
compares it with `reference_equilibrium.dat`, LBM and DPD regions together, in
bins of 4 cells. `density.png` shows both.

| Case | RMSE (tolerance 0.035) |
|---|---|
| Same seed, repeated | 0 |
| Same seed, 2 or 8 MPI ranks | 0.017, 0.008 |
| Other seeds (12 runs) | 0.008 to 0.024 |
| Reference pressure 3% too low or high (`-var pscale 0.97`), not detected | 0.021, 0.023 |
| LBM and DPD velocities not matched at the interfaces | 0.17 |

## Ultrasound

`in.ultrasound` runs 1280 steps at rest and then moves the left end of the lattice
as a piston with velocity amplitude 0.2 for 6 periods of 1280 steps. The right end
is a nonreflecting (Sommerfeld) outlet. `check_ultrasound.py` averages the last 4
cycles and compares the velocity and density waves with
`reference_ultrasound.dat`, in bins of 4 cells and 1/16 of the period.
`velocity.png` shows the averaged axial velocity along x at piston phases of 0, 45
and 90 degrees, together with the reference.

| Case | RMSE velocity (tolerance 0.03) | RMSE density (tolerance 0.04) |
|---|---|---|
| Same seed, repeated | 0 | 0 |
| Same seed, 2 or 8 MPI ranks | 0.011, 0.011 | 0.012, 0.015 |
| Other seeds (12 runs) | 0.007 to 0.018 | 0.011 to 0.025 |
| Piston amplitude 0.16 or 0.24, not detected | 0.025, 0.024 | 0.015, 0.017 |
| Piston amplitude 0.12, detected | 0.050 | 0.027 |
| Velocities not matched while at rest | 0.025 | 0.11 |

Change the drive with `-var amplitude`, `-var period` (a multiple of 160 steps)
and `-var cycles` (more than 2). `plot.py` makes further plots of the wave when
run in `output/ultrasound`.

## Notes

- The random number seeds are fixed in the input files.
- The references are single runs on 4 MPI ranks (x86). Other
  rank counts, compilers or processors change the particle trajectories, and only
  the averages agree. This sets the size of the tolerances.
- After an intended change of the model, run a case and then, in its output
  directory, `python3 ../../check_equilibrium.py --save-reference` or
  `python3 ../../check_ultrasound.py --save-reference`.
- `coupling ultrasound` on `fix wlblmp` selects the interface treatment for both
  cases, including the matching of the LBM and DPD velocities.
- The five-cell particle buffers overlap the lattice outside of the DPD region.
  The checks and plots use the LBM values there.
