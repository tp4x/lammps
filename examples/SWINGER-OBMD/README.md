# SWINGER-OBMD: atomistic water coupled to coarse-grained water

SPC water in the middle of an open box changes into DPD particles towards both
ends. One DPD particle is a bundle of 4 water molecules.

    bash run.sh equilibrium            # validation test, 1 minute on 4 cores
    bash run.sh td-update              # validation test of the force correction, 1 minute
    NP=96 bash run.sh shear            # shear flow, large

Output goes to `output/<case>/`. On a cluster, run it inside a job.

| File | Purpose |
|---|---|
| `equilibrium.data` | equilibrated small box (12,810 atoms), start of both examples |
| `in.equilibrium` | small box at rest |
| `check_equilibrium.py`, `reference_equilibrium.dat` | comparison with the stored run |
| `in.td_update` | finds the thermodynamic force, starting from zero |
| `check_td_update.py`, `reference_td_update.dat` | comparison of a short `in.td_update` with the stored run |
| `in.swinger_dpd_obmd`, `plot_shear.py` | shear flow in 2 x 2 copies of the small box, and its plot |
| `profiles.py` | reads the profiles, averages, bootstrap errors |
| `bundle.mol`, `td_force_lj.dat` | molecule template and thermodynamic force |

## Validation

The seeds are fixed and the run is short (1 ps), so a correct run repeats the
stored profiles on any number of cores. The test fails if the root mean square
error exceeds 0.01 g/cm^3 or 1 K. It checks that the program still computes the
same, not that the physics is right. The plot also shows the average of a longer
simulation (2 runs of 50 ps) for comparison.

The `td-update` case starts from zero force and corrects it twice within 1 ps. It
fails if the root mean square error of the force exceeds 0.05 in LJ units. This
force is far from finished and must not be used in other runs.

## Thermodynamic force

The thermodynamic force acts on the bundles between 3.8 and 9.15 LJ lengths from
the center and keeps the density even there. `fix swinger/obmd` either reads it
from a file and keeps it fixed, or corrects it during the run:

    tdforce FILE                              # fixed force, or start of the correction
    tdupdate f_ID[N] strength start end smooth
    tdwrite FILE                              # save the final force

With `tdupdate`, the fix takes the density from column N of `fix ave/chunk` ID
each time a new average is complete. The new force is the old force minus
`strength` times the slope of the density relative to the middle. The density is
smoothed over the length `smooth`. Without `tdforce` the force starts at zero.
Without `tdwrite` no file is written.

The water needs about 10 ps to follow a change of the force. If the corrections
are too strong or too frequent, the force overshoots.

## Errors of the profiles

Profiles that follow each other in time are correlated. The errors therefore come
from a block bootstrap: long blocks of consecutive profiles are drawn at random
with replacement. Blocks that are too short make the errors too small.

## Known limits

- The DPD regions are about 3% less dense than the atomistic region.
- The thermostat makes the water about 10 times more viscous than real water.
