# Triple-scale water at zero imposed flow

Run `./run.sh` here with an MPI build of this checkout including MDLBM
(waLBerla), OBMD, SWINGER-OBMD, DPD-BASIC, MOLECULE and RIGID. Set
`LAMMPS_BIN` to an absolute executable path if needed. The script uses two
ranks and requires Python with NumPy and Matplotlib. Use `./run.sh long` for
500 LBM steps in output/long. This starts
from the same water file and preserves the 50-step LBM run in output/. Set NP=17
to use 17 ranks along x. For other lengths use `./run.sh -var steps 5000`
in the default output directory. The steps argument counts MD steps (20 per LBM step). Use multiples of five LBM steps.

For multiples of 50 LBM steps starting at 100, convergence.png and windows.dat
report non-overlapping 50-step LBM averages of particle velocity, density and
temperature, and lattice density. The velocity is mass weighted over the
physical particle region. The cumulative RMS uses the time-averaged
velocity of each particle bin from step zero to the end of each window.
It includes any net drift.

Two short cases validate the code, each with 50 LBM steps:

    ./run.sh equilibrium     # stored thermodynamic force
    ./run.sh td-update       # force starts at zero and is corrected twice

They compare density, temperature and, in the second case, the final force with
reference_equilibrium.dat and reference_td_update.dat. The exit status is
nonzero if an error exceeds its tolerance. The number of ranks must divide the
34 lattice cells along x: 1, 2, 17 or 34. The first case uses in.triple-scale.
The second uses in.td_update, which also finds a new force when it is run for
longer. See ../SWINGER-OBMD/README.md for the keywords.

The example reads equilibrium.data, bundle.mol, td_force_lj.dat and
profiles.py from ../SWINGER-OBMD. The two halves are mirror images in
geometry, with periodic y and z. Distances below are in oxygen LJ units.

| Distance from center | Physical model |
| --- | --- |
| 0 to 5.0537 | Rigid SPC water, bundling starts at 3.1586 |
| 5.0537 to 7.8964 | SWINGER transition with tabulated thermodynamic force |
| 7.8964 to 15.5687 | DPD interactions between bundles of four waters |
| 15.5687 to 26.4667 | waLBerla overlapping open particle buffers |

The bundle-aware OBMD implementation in `fix swinger/obmd` owns the open
boundaries. Adding a separate `fix obmd` would duplicate boundary forces
and interfere with whole-bundle exchange. The new `obmd wlblmp lb` option
takes the left and right normal stresses from fix ID lb through the same
interface used by OBMD. Constant pressure remains available as `obmd pxx P`.

With `average_flux yes`, MDLBM samples mass, momentum and stress in
two DPD cells on each side after SHAKE at every MD step. It sends their
means over 20 MD steps to waLBerla once per LBM step. The buffers use the published
normal pressures from the following MD step until the next update.
The default `average_flux no` samples only on lattice updates.

The `coupling equilibrium` option uses the same velocity correction on
both sides in CPU mode EQ. At the end of each coupling step it estimates
each face velocity as 1.5 times the nearest cell velocity minus 0.5 times
the next one. It exchanges equal and opposite impulses between the two
MD cells and three weighted lattice planes. This matches the extrapolated
velocities up to the lattice population limit. The ultrasound option
extends the correction on the left to four MD cells and six LB planes.
Neither option enforces zero velocity throughout the fluid. This example
keeps the ends at rest and does not transfer shear traction to the buffers.

The 34 x 6 x 6 lattice has unit reference density, mapped to 1 g/cm^3.
The pressure offset sets the initial normal pressure to 10.5 LJ, the pressure at
which the starting water and the thermodynamic force were equilibrated. Use
`-var pref 7.6` for the earlier reference, which gave a DPD density of 0.90. The
lattice viscosity 0.14525 comes from the MDLBM example. Neither viscosity
nor sound speed has been fitted to this water model.

## Pressure tests

Run `./run.sh lb-pressure` to map the lattice reference pressure to 13.69
in MD input units. Run `./run.sh fixed-pressure` to keep that mapping
and impose 13.69 directly on both OBMD buffers. Both runs use 500 LBM
steps and save results in separate subdirectories of output/ named after
the run. Both retain paired velocity corrections and MD stress sampling.
The fixed case bypasses normal pressure feedback from waLBerla, so it
is a diagnostic and does not guarantee balanced normal momentum transfer.
The numbers in this section and the plots made before 31 December 2026 used the
earlier start file and force. Their default and long runs had the 7.6 reference.
Run `./compare_pressure.py` after all three runs to plot their 50-step
windows together in output/pressure-comparison.png.

For a matched control, `./run.sh no-td` omits the thermodynamic force
from the fixed-pressure input. Add `--no-td` to compare_pressure.py to
include that run. The comparison infers the DPD slab normal momentum
flux as twice the published pressure minus the incoming LB normal flux.
This identity assumes the standard EQ arithmetic mean and reservoir
sampling in this example. The plotted pressure differences use the same
7.6 datum for every run. The imposed buffer term, the published pressure
and the measured particle flux are separate quantities.

## Reading the results

Plots and summaries use dimensionless lattice units. Position is in cells,
time in lattice steps and velocity in cells per lattice step. The particle
temperature is shown as T/T0 with T0 = 3.8132 in the input's LJ units.
The input and raw solver files retain their native units.

In scales.dat, the interface distance is ten cell widths, rho is the MD
reference density, speed is one cell width per lattice step in MD units,
and stride is the MD step count per lattice step. The final two fields
are the pressure reference pref and the fixed-pressure flag. Divide MD density by
rho and velocity by speed. The lattice pressure is
`1/3 + (P_MD - pref)/(rho * speed^2)`. The offset cancels for differences.
Divide MD impulse by `rho * dx^3 * speed`, where dx is the cell width.

See output/equilibrium.png and output/summary.txt. The spatial panels
average the entire run, showing particles inside the interfaces and
lattice cells outside. Velocity uses particle mass weighting. Temperature
uses two kinetic degrees of freedom per atom for rigid water. The
isothermal lattice has no measured molecular temperature. The bottom
panel shows the instantaneous pressures published by waLBerla.

buffer-pressure.dat reconstructs the normal pressure term used by each
buffer during each interval. For comparison across runs it uses 7.6 as
the common pressure datum in the conversion above. The first interval
uses pref, then each interval uses the previous publication unless fixed.
This excludes forces that return deleted momentum or compensate the
thermodynamic force.

The run script enables LB_COUPLING_DIAGNOSTICS. The summary reconstructs
the normal velocity gap after correction from MD_LB_NormalRelaxation.out
using the applied MD impulse, weighted MD mass and LB velocity change.
The profile samples particles every 10 steps, including the corrected
velocities every 20 steps. Adjacent bin centers need not have equal speeds.
The profile RMS is computed over the time-averaged physical particle bins
relative to zero, with no center-of-mass velocity subtracted.

The default 50-step LBM run tests communication and bundle exchange. MD pressure can fluctuate through zero and
individual bins can have appreciable velocities. Establishing equilibrium
would require longer block averages, checks for drift and matching the
transport properties across the interfaces.

## Short velocity comparison

These measurements used the same starting file, seeds, two MPI ranks and
50 LBM steps. To repeat the coupled cases, vary the two keywords on
`fix lb`. The control replaces `obmd wlblmp lb` with `obmd pxx 7.6` and
omits `fix lb`. It only produces particle profiles, so skip the LB plot
for that case.

| Coupling | average_flux | Particle profile RMS (LB) | RMS left-right pressure difference (LB) |
| --- | --- | ---: | ---: |
| ultrasound | no | 8.1208e-04 | 3.6153e-03 |
| equilibrium | no | 5.6577e-04 | 3.4325e-03 |
| ultrasound | yes | 4.3866e-04 | 6.8030e-04 |
| equilibrium | yes | 4.0494e-04 | 6.9279e-04 |
| Fixed pressure control | - | 2.7272e-04 | 0 |

The initial axial center-of-mass velocity is -1.044e-04 LB. Removing it once
with `velocity all zero linear` gave 4.6403e-04 profile RMS with the revised
coupling. The example preserves the original velocities. These short runs
illustrate sensitivity to the settings and do not establish long-time bias.
