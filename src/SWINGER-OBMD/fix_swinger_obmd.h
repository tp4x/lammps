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

/* SWINGER + AdResS with open boundaries (OBMD) along x; units lj, boundary f p p.

   fix ID group swinger/obmd N x_ATc x_ATwB x_HY x_CG [swinger keywords ...] &
       obmd (pxx P | wlblmp ID) alpha A tau T nbuf NB buffer B mol TEMPLATE shake FIXID [keyword value ...]

   swinger part: as fix swinger
   obmd keywords:
     pxx          normal pressure on the buffers
     wlblmp       use left and right normal pressures from fix wlblmp instead of pxx
     alpha        buffer target = alpha * nbuf bundles
     tau          relaxation time of the buffer bundle count
     nbuf         reference bundle count per buffer
     buffer       buffer width from each x wall
     mol          molecule template of one bundle (N molecules, Molecules section)
     shake        fix shake ID using the same template (mol keyword)
     gfac         fraction of buffer width with smooth force ramp, default 0.25
     nfreq        steps between insertion/deletion, default 10
     usher        etarget ds0 nattempt: USHER on BCG-BCG energy, defaults 0 1 40
     maxattempt   USHER restarts per insertion, default 1
     seed         RNG seed, default 4321
     rebundle     min steps between full rebundles (others keep bundle IDs), default 150
     tdsub        yes/no: subtract total TD force, half on each buffer, default yes

   buffer force per side: +-pxx*A + returned momentum of deleted atoms - half the total TD
   force (tdsub): total momentum conserved with TD force.
   bundles crossing a wall (any atom outside the box) are deleted whole; their momentum
   is returned as an impulse to the same buffer. inserted bundles: zero velocity, fresh ID.
   global vector: inserted, deleted, bundles in left buffer, bundles in right buffer,
                  failed insertions (USHER did not reach etarget inside the buffer)
*/

#ifdef FIX_CLASS
// clang-format off
FixStyle(swinger/obmd, FixSwingerObmd)
// clang-format on
#else

#ifndef LMP_FIX_SWINGER_OBMD_H
#define LMP_FIX_SWINGER_OBMD_H

#include "fix_swinger.h"

#include <string>

namespace LAMMPS_NS {

class FixSwingerObmd : public FixSwinger {
 public:
  FixSwingerObmd(class LAMMPS *, int, char **);
  ~FixSwingerObmd() override;

  int setmask() override;
  void init() override;
  void setup_post_neighbor() override;
  void post_neighbor() override;
  void pre_exchange() override;
  void post_force(int) override;
  double compute_vector(int) override;

 private:
  double pxx, alpha, tau, nbuf, buffer, gfac;
  std::string lb_id;
  const double *pressure_left = nullptr, *pressure_right = nullptr;
  int nfreq, nattempt, maxattempt, seed_obmd, rebundle_every;
  bool tdsub;                  // cancel net TD force on buffers
  double etarget, ds0;
  char *idmol, *idshake;

  class Molecule *onemol;
  class Fix *fixshake;
  class RanPark *obmd_random;  // same sequence on all ranks

  bigint last_exchange;        // step of previous pre_exchange
  bigint last_rebundle;        // step of previous full rebundle
  double impulse[2][3];        // momentum of deleted atoms per buffer, applied next post_force
  bool   impulse_pending;
  bigint ninserted, ndeleted, nfailed;
  int    nbuf_left, nbuf_right;
  tagint maxtag_all, maxmol_all;

  double **coords;
  imageint *imageflags;

  void delete_crossers();
  int insert_bundles(int side, int ninsert, std::vector<std::array<double,3>> &extra);
  double usher_energy(const double *c, const std::vector<std::array<double,3>> &extra,
                      double *fc) const;
  double gweight(double x) const;
  void buffer_force(int side, const double *ftot);
  void find_maxid();
};

}    // namespace LAMMPS_NS

#endif
#endif
