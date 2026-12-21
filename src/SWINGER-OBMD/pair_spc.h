/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* AdResS AT pair style (LJ + GRF Coulomb) scaled by w_i*w_j (clusterW from swinger fix)

   pair_style spc rc epsilon_rf
   pair_coeff i j epsilon_lj sigma_lj [cutoff [caprad]]
*/

#ifdef PAIR_CLASS
// clang-format off
PairStyle(spc, PairSpc)
// clang-format on
#else

#ifndef LMP_PAIR_SPC_H
#define LMP_PAIR_SPC_H

#include "pair.h"

namespace LAMMPS_NS {

class PairSpc : public Pair {
 public:
  PairSpc(class LAMMPS *);
  ~PairSpc() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;

 private:
  double cut_global;
  double epsilon_rf;
  double C_rf;         // (epsilon_rf - 1) / (2*epsilon_rf + 1)

  double **epsilon_lj;
  double **sigma_lj;
  double **cut;

  double **lj1, **lj2;    // 48*eps*sig^12, 24*eps*sig^6
  double **lj3, **lj4;    // 4*eps*sig^12, 4*eps*sig^6
  double **crf_shift;     // (1 + C_rf) / rc
  double **rc3inv;        // 1 / rc^3
  double **caprad;        // force-cap radius, 0 = none
  double **capradsq;

  int index_clusterW;  // atom->dvector index of per-atom AdResS weight

  void allocate();
};

}    // namespace LAMMPS_NS

#endif
#endif
