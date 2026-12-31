# SWINGER-OBMD: atomistic water coupled to coarse-grained water

SPC water in the middle of an open box changes into DPD particles towards both
ends. One DPD particle is a bundle of 4 water molecules.

    bash run.sh equilibrium            # validation test, 1 minute on 4 cores
    NP=96 bash run.sh shear            # shear flow, large

Output goes to `output/<case>/`. On a cluster, run it inside a job.

| File | Purpose |
|---|---|
| `equilibrium.data` | equilibrated small box (12,810 atoms), start of both examples |
| `in.equilibrium` | small box at rest |
| `check_equilibrium.py`, `reference_equilibrium.dat` | comparison with the stored run |
| `in.swinger_dpd_obmd`, `plot_shear.py` | shear flow in 2 x 2 copies of the small box, and its plot |
| `profiles.py` | reads the profiles, averages, bootstrap errors |
| `bundle.mol`, `td_force_lj.dat` | molecule template and thermodynamic force |

## Validation

The seeds are fixed and the run is short (1 ps), so a correct run repeats the
stored profiles on any number of cores. The test fails if the root mean square
error exceeds 0.01 g/cm^3 or 1 K. It checks that the program still computes the
same, not that the physics is right. The plot also shows the average of a longer
simulation (2 runs of 50 ps) for comparison.

## Errors of the profiles

Profiles that follow each other in time are correlated. The errors therefore come
from a block bootstrap: long blocks of consecutive profiles are drawn at random
with replacement. Blocks that are too short make the errors too small.

## Known limits

- The DPD regions are about 3% less dense than the atomistic region.
- The thermostat makes the water about 10 times more viscous than real water.
