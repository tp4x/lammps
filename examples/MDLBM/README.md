# Ultrasound through a DPD fluid

A sinusoidal piston drives a wave from the left waLBerla lattice into a
central DPD fluid and out through a second lattice with an extrapolation
outlet. This is a reduced version of the solvent ultrasound case in
`test_coupling/scaling_mar2026/tests/production/solvent/ultrasound`.

From the repository root on an EESSI machine, run

```bash
./mpi_build.sh
./examples/MDLBM/run.sh
```

The launcher uses two MPI ranks and writes each run to a fresh
`build/ultrasound.*` directory. For a shorter test, use
`./examples/MDLBM/run.sh -var cycles 1`. To use another MPI installation,
run `mpirun -np 2 /path/to/lmp_mpi -in /path/to/in.ultrasound` in an empty
directory with the DPD-BASIC, OBMD and MDLBM packages enabled. Then run
`python3 /path/to/plot.py` there with NumPy and Matplotlib installed.

The input creates 10,656 beads, measures the pressure of the periodic fluid
over the last half of 2,000 preparation steps, then opens the x boundaries.
It runs the coupled system at rest for 1,280 MD steps before starting the
piston. The default velocity amplitude is 0.20 in LJ units. Each of the four
periods lasts 1,280 MD steps, or 128 lattice updates. Set `-var amplitude`
and `-var period` to change the drive. Use a period that is a multiple of
10 MD steps and longer than 20 steps.

The `coupling ultrasound` keyword on `fix wlblmp` selects post-stream
second-order faces, shared normal momentum flux, tapered paired velocity
relaxation with unit gain, an on-site inlet and an extrapolation outlet.
These settings apply during preparation and driving. The piston stays at
rest until `fix_modify 3 start_ultrasound`. No coupling environment variables
are required.

## Plots

- `ultrasound.png` shows axial velocity in space and time. Follow the wave
  from left to right as time increases upward.
- `density.png` shows mass density averaged over four adjacent cells.
  Red and blue show compression and rarefaction relative to density 4.
- `velocity.png` compares velocity over time at x = 12, 80 and 148. Each
  trace averages four cells around the probe.
- `phases.png` shows axial velocity along x at four piston phases in the
  last cycle. The central DPD region is shaded.

The plots use `dpd.out` between x = 48 and 112 and `LBM_X_Profile.out`
outside this region. The overlapping five-cell particle buffers are
excluded. The script converts lattice values to LJ units and checks the
inlet velocity against the requested sinusoid.

This short example uses a 160 by 6 by 6 box. Expect fluctuations in the
instantaneous velocity, especially in the particle region. Use a larger
cross section and average over many cycles for quantitative analysis.
