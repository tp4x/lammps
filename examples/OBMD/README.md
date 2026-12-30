# Open boundary molecular dynamics (fix obmd)

A DPD fluid at number density 3 in a 30 x 10 x 10 box with open x boundaries. A
buffer of length 5 at each end leaves a region of interest from x = 5 to 25.

```bash
bash run.sh                   # equilibrium, about 1 minute on 4 cores
bash run.sh ultrasound        # sound wave, about 3 minutes
```

`run.sh` uses the executable in `LAMMPS_BIN`, a loaded EasyBuild LAMMPS module,
or `build/lmp_mpi`, in this order. If there is none it builds LAMMPS with the
DPD-BASIC and OBMD packages in `build-obmd` at the top of the repository. Delete
that directory after changing the source code. Compilers and MPI come from
EESSI 2025.06 if it is available and from the loaded modules otherwise.

`NP` sets the number of MPI ranks and `PYTHON` the Python interpreter (default: `build-venv` at the top of the
repository if it exists, see `examples/MDLBM/README.md`). Other
arguments go to LAMMPS, e.g. `bash run.sh equilibrium -var seed 777`. All files
are written to `output/equilibrium` or `output/ultrasound`, replacing those of
the previous run. Git ignores `output/`.

## Equilibrium

`in.equilibrium` equilibrates a periodic fluid, measures its pressure, and opens
the x boundaries with that pressure as `pressure_ref`. The density profile is
averaged over 4000 steps. `check_equilibrium.py` compares all 30 bins, including
the buffers, with `reference_equilibrium.dat` and exits with an error if the root
mean square error (RMSE) exceeds 0.015. It needs only NumPy; `density.png`
requires Matplotlib.

The reference is a single run with the default seed on 4 MPI ranks (GCC 9.4, Open
MPI 4.1.1, x86). The same seed reproduces it exactly only with the same number of
ranks and the same floating-point rounding. Otherwise the particle trajectories
diverge and only the averages agree, which sets the size of the tolerance:

| Case | RMSE |
|---|---|
| Same seed, repeated or compiled with `-O0` | 0 |
| Same seed, build with fused multiply-add instructions | 0.006 |
| Same seed, 2 MPI ranks | 0.008 |
| Other seeds (26 runs) | 0.006 to 0.009 |
| Reference pressure 2% too low or high (`-var pscale 0.98`) | 0.027 to 0.028 |
| Buffers filled to 80% instead of 75% | 0.093 |

After an intended change of the model, run `bash run.sh`, then
`python3 ../../check_equilibrium.py --save-reference` in `output/equilibrium`.

The sampling must start at a multiple of its block length, so keep `equil` a
multiple of `block` when changing them.

## Ultrasound

`in.ultrasound` prepares the same fluid and adds an oscillating pressure to the
left buffer. `plot.py` discards the first 4 cycles, averages equal phases of the
others, and plots the velocity and density at ten times of the period
(`velocity.png`, `density.png`) and the velocity against position and time
(`space_time.png`). It needs Matplotlib. There is no pass/fail check yet.

Change the pressure amplitude `dp`, the `period` in MD steps (a multiple of
100), and the number of `cycles` with `-var`. The right end is held at constant
pressure and reflects part of the wave, so the amplitude varies along x.

## Notes on the input

- With `coupling 0`, `fix obmd` applies a constant pressure and does not use its
  `dpxx` and `freq` arguments. `in.ultrasound` adds the oscillating pressure with
  `fix addforce`, using the same weight function over the left buffer.
- The buffers end 0.001 inside the box so that `fix obmd` deletes leaving atoms
  before LAMMPS counts them as lost.
- "Can not insert particle/molecule" messages are failed insertion attempts.
  They are harmless and `run.sh` filters them out.
