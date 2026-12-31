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

/* SWINGER + AdResS (Zavadlav, Marrink & Praprotnik, JCTC 12, 4138, 2016;
   Zavadlav & Praprotnik, JCP 147, 114110, 2017)

   fix ID group swinger N x_ATc x_ATwB x_HY x_CG [keyword value ...]   (alias swinger/dpd)
     N            molecules per bundle
     x_ATc        box center (absolute x)
     x_ATwB/HY/CG zone boundaries, distance from x_ATc (A)
   keywords (real units):
     rskin        bundling skin (A), default neighbor skin
     kspring      bundling spring constant (kcal/mol/A^2)
     r0           bundling spring rest length (A)
     rmax         bundling spring off beyond this O-O distance (A), 0 = no limit
     bcut1/bcut2  greedy bundling cutoffs, members 2-4 / 5+ (A)
     seed         RNG seed
     oxygen_type  atom type of central atom
     tdforce      TD force table file (X_dist F)
     tdupdate     f_ID[N] C_td start end smooth: correct the TD force during the run with
                  every new density profile of fix ave/chunk ID (column N), see update_td_force.
                  Starts from the tdforce file, or from zero force without tdforce
     tdwrite      write the final TD force to this file at the end of the run, to start
                  another simulation from it with tdforce. Without it nothing is written
     cg           BCG-BCG conservative force: dpd (default) or lj (MARTINI)
     a_dpd        BCG-BCG conservative strength (kcal/mol/A), F = a*(1-r/rc_dpd)
     gamma_dpd    BCG-BCG friction (kcal*fs/(mol*A^2)), omega = 1/r
     T_dpd        DPD temperature (K)
     rc_dpd       BCG-BCG conservative cutoff (A)
     cut_dpd      BCG-BCG dissipative/random cutoff (A), default rc_dpd
     eps_cg       cg lj: epsilon (kcal/mol)
     sigma_cg     cg lj: sigma (A)
     rc_cg        cg lj: cutoff (A)
     cap_cg       cg lj: force-cap radius (A), 0 = none
     gamma_at     AT-level DPD friction (kcal*fs/(mol*A^2)), 0 = off
     rc_at_dpd    AT-level DPD cutoff (A)
     at_dpd       bundle = AT-level DPD inside bundles only (use with fix nvt)
                  all = all inter-molecule pairs, all regions (use with fix nve)
     bundles      name of fix property/atom d_ vector synced with bundle IDs
                  (read_data/write_data), e.g. bundles bundle for d_bundle
*/

#ifdef FIX_CLASS
// clang-format off
FixStyle(swinger, FixSwinger)
FixStyle(swinger/dpd, FixSwinger)
// clang-format on
#else

#ifndef LMP_FIX_SWINGER_H
#define LMP_FIX_SWINGER_H

#include "fix.h"
#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

class FixSwinger : public Fix {
 public:
  FixSwinger(class LAMMPS *, int, char **);
  ~FixSwinger() override;

  int setmask() override;
  void init() override;
  void init_list(int, class NeighList *) override;
  void setup_post_neighbor() override;
  void post_neighbor() override;
  void pre_force(int) override;
  void setup_pre_force(int) override;
  void setup(int) override;
  void post_force(int) override;
  void post_run() override;

  // per-atom data management
  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_border(int, int *, double *) override;
  int unpack_border(int, int, double *) override;
  int pack_forward_comm(int, int *, double *, int, int *) override;
  void unpack_forward_comm(int, int, double *) override;
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;
  int pack_restart(int, double *) override;
  void unpack_restart(int, int) override;
  int size_restart(int) override;
  int maxsize_restart() override;
  double memory_usage() override;

 protected:
  int    nmap;
  double x_ATc;
  double x_ATwB;
  double x_HY;
  double x_CG;
  double rskin;
  double kspring;
  double r0;
  double rmax_spring;
  double bcut1;
  double bcut2;
  int    seed_rng;
  int    oxy_type;

  double a_dpd;
  double gamma_dpd;
  double T_dpd;
  double rc_dpd;
  double cut_dpd;
  int    cg_lj;
  double eps_cg, sigma_cg, rc_cg, cap_cg;
  double gamma_at;
  double rc_at_dpd;
  int    at_dpd_all;      // at_dpd all
  class NeighList *list;  // half list, at_dpd all only

  int     nmax;
  double *clusterID;      // per-atom bundle ID, 0 = free
  int     index_clusterW; // atom->dvector index of per-atom AdResS weight
  std::string bundles_name; // custom d_ vector for bundle IDs, empty = none
  int     index_bundles;  // atom->dvector index of bundles_name
  bool    bundles_init;   // bundle IDs synced once at first init
  double **vsw;           // per-atom virial incl. ghosts, reverse-communicated
  int     maxvsw;

  class RanPark *mc_random;  // same seed and sequence on all ranks
  double next_cid;           // next unused bundle ID
  bool   cid_init;
  bool   rebundle_skip;     // post_neighbor keeps bundle IDs, no rebundle

  // global bundle list (same on all ranks), set in post_neighbor
  std::vector<tagint> bundle_ids;
  std::unordered_map<tagint, int> bundle_index;
  std::vector<std::array<double,3>> bundle_ref;  // min-image reference: last CoM

  // per bundle index (bundle_ids order), rebuilt each pre_force
  std::vector<std::array<double,3>> bundle_pos;    // CoM
  std::vector<std::array<double,3>> bundle_vel;
  std::vector<double>               bundle_mass;   // 0: no atoms anywhere
  std::vector<double>               bundle_w;
  std::vector<std::vector<int>>     bundle_local;  // local atom indices

  // CoM cell grid for BCG-BCG pairs, rebuilt each apply_cg_forces
  std::vector<int> cell_head, cell_next;

  // TD force table
  std::string td_file;
  std::vector<double> td_x, td_f;

  // correction of the TD force during the run, keywords tdupdate and tdwrite
  std::string td_dens_id;         // ID of the fix ave/chunk with the density, empty = no updates
  class Fix *td_dens = nullptr;   // this fix
  int td_dens_col = 0;            // its column with the density
  double C_td = 0.0;              // strength of one correction
  double td_start = 0.0;          // the force is corrected between these distances from x_ATc
  double td_end = 0.0;
  double td_smooth = 0.0;         // width of the Gaussian that smooths the density
  bigint td_last = -1;            // step of the last density profile that was used
  std::string td_write;           // file for the final force, empty = none

  struct MolInfo {
    tagint mol_id;
    tagint prev_cid;   // ID before rebuild, 0 = free
    tagint cid;        // ID after rebuild, 0 = free
    double com[3];     // CoM, wrapped
    double X;          // |com_x - x_ATc|
    int    pool;       // 0 none, 1 main, 2 skin
    int    bundle;     // index into bundles, -1 = none
  };

  struct Bundle {
    std::vector<int> mem;  // indices into mols
    double com[3];         // mean of member CoMs
    double E;              // spring energy
  };

  void gather_mol_data(std::vector<MolInfo> &mols);
  void bundle_unbundle(std::vector<MolInfo> &mols);
  void copy_bundles(bool to_custom);
  void vpair(int i, int j, double fpair, double dx, double dy, double dz, bool ghost_ok);
  void vfinish();
  void bundle_com(const std::vector<MolInfo> &mols, Bundle &b) const;
  double bundle_energy(const std::vector<MolInfo> &mols,
                       const std::vector<int> &mem) const;
  double mol_dist2(const double *a, const double *b) const;

  void compute_cluster_weights();
  void update_td_force(bigint);
  void apply_td_force();
  void apply_cg_forces();
  void apply_intrabundle_at_thermostat();
  void apply_system_at_thermostat();

  double w(double X_dist) const;
  double gamma(double X_dist) const;
  double interp_td(double X_dist) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
