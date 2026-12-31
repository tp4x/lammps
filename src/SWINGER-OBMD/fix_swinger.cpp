/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

// SWINGER + AdResS with DPD or MARTINI (LJ) coarse-grained model; see fix_swinger.h

#include "fix_swinger.h"

#include "arg_info.h"
#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "pair.h"
#include "neighbor.h"
#include "random_park.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ----------------------------------------------------------------------
   uniform [0,1) hashed from (a, b, step, salt), symmetric in a,b: same on all ranks
------------------------------------------------------------------------- */

static inline uint64_t splitmix64(uint64_t z)
{
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static double pair_uniform(uint64_t a, uint64_t b, uint64_t step, uint64_t salt)
{
  if (a > b) std::swap(a, b);
  uint64_t x = splitmix64(salt);
  x = splitmix64(x ^ a);
  x = splitmix64(x ^ b);
  x = splitmix64(x ^ step);
  return (x >> 11) * (1.0 / 9007199254740992.0);
}

/* ---------------------------------------------------------------------- */

FixSwinger::FixSwinger(LAMMPS *lmp, int narg, char **arg)
    : Fix(lmp, narg, arg), clusterID(nullptr), mc_random(nullptr), next_cid(0.0), cid_init(false), rebundle_skip(false), nmax(0), index_clusterW(-1), index_bundles(-1), bundles_init(false), vsw(nullptr), maxvsw(0)
{
  if (narg < 8) error->all(FLERR, "Illegal fix swinger command");

  nmap   = utils::inumeric(FLERR, arg[3], false, lmp);
  x_ATc  = utils::numeric(FLERR,  arg[4], false, lmp);
  x_ATwB = utils::numeric(FLERR,  arg[5], false, lmp);
  x_HY   = utils::numeric(FLERR,  arg[6], false, lmp);
  x_CG   = utils::numeric(FLERR,  arg[7], false, lmp);

  if (nmap < 2) error->all(FLERR, "fix swinger N must be >= 2");
  if (x_ATwB >= x_HY || x_HY >= x_CG)
    error->all(FLERR, "fix swinger requires x_ATwB < x_HY < x_CG");

  // defaults
  rskin    = -1.0;
  kspring  = 1.195;
  r0       = 0.3;
  rmax_spring = 0.0;
  bcut1    = 3.9;
  bcut2    = 5.5;
  seed_rng = 12345;
  oxy_type = 1;
  a_dpd    = 0.0;
  gamma_dpd = 0.0;
  T_dpd    = 298.0;
  rc_dpd   = 7.1;
  cut_dpd  = -1.0;   // -1 = rc_dpd
  cg_lj    = 0;
  eps_cg   = 0.0;
  sigma_cg = 0.0;
  rc_cg    = 0.0;
  cap_cg   = 0.0;
  gamma_at = 0.0;    // 0 = AT thermostat off
  rc_at_dpd = 12.0;
  at_dpd_all = 0;
  list = nullptr;

  int iarg = 8;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "rskin") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger rskin");
      rskin = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "kspring") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger kspring");
      kspring = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "r0") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger r0");
      r0 = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "rmax") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger rmax");
      rmax_spring = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "bcut1") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger bcut1");
      bcut1 = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "bcut2") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger bcut2");
      bcut2 = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "seed") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger seed");
      seed_rng = utils::inumeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "oxygen_type") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger oxygen_type");
      oxy_type = utils::inumeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "bundles") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger bundles");
      bundles_name = arg[iarg+1];
      iarg += 2;
    } else if (strcmp(arg[iarg], "tdforce") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger tdforce");
      td_file = arg[iarg+1];
      iarg += 2;
    } else if (strcmp(arg[iarg], "tdupdate") == 0) {
      if (iarg + 6 > narg) error->all(FLERR, "Illegal fix swinger tdupdate");
      ArgInfo density(arg[iarg+1], ArgInfo::FIX);
      if (density.get_type() != ArgInfo::FIX || density.get_dim() != 1)
        error->all(FLERR, "fix swinger tdupdate requires a density f_ID[N], not {}", arg[iarg+1]);
      td_dens_id  = density.get_name();
      td_dens_col = density.get_index1();
      C_td      = utils::numeric(FLERR, arg[iarg+2], false, lmp);
      td_start  = utils::numeric(FLERR, arg[iarg+3], false, lmp);
      td_end    = utils::numeric(FLERR, arg[iarg+4], false, lmp);
      td_smooth = utils::numeric(FLERR, arg[iarg+5], false, lmp);
      if (td_start <= 0.0 || td_end <= td_start || td_smooth <= 0.0)
        error->all(FLERR, "fix swinger tdupdate requires 0 < start < end and smooth > 0");
      iarg += 6;
    } else if (strcmp(arg[iarg], "tdwrite") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger tdwrite");
      td_write = arg[iarg+1];
      iarg += 2;
    } else if (strcmp(arg[iarg], "cg") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger cg");
      if (strcmp(arg[iarg+1], "lj") == 0) cg_lj = 1;
      else if (strcmp(arg[iarg+1], "dpd") == 0) cg_lj = 0;
      else error->all(FLERR, "fix swinger cg must be 'dpd' or 'lj'");
      iarg += 2;
    } else if (strcmp(arg[iarg], "eps_cg") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger eps_cg");
      eps_cg = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "sigma_cg") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger sigma_cg");
      sigma_cg = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "rc_cg") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger rc_cg");
      rc_cg = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "cap_cg") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger cap_cg");
      cap_cg = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "a_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger a_dpd");
      a_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "gamma_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger gamma_dpd");
      gamma_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "T_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger T_dpd");
      T_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "rc_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger rc_dpd");
      rc_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "cut_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger cut_dpd");
      cut_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "gamma_at") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger gamma_at");
      gamma_at = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "rc_at_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger rc_at_dpd");
      rc_at_dpd = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "at_dpd") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal fix swinger at_dpd");
      if (strcmp(arg[iarg+1], "all") == 0) at_dpd_all = 1;
      else if (strcmp(arg[iarg+1], "bundle") == 0) at_dpd_all = 0;
      else error->all(FLERR, "fix swinger at_dpd must be 'all' or 'bundle'");
      iarg += 2;
    } else {
      error->all(FLERR, "Unknown fix swinger keyword: {}", arg[iarg]);
    }
  }

  if (cg_lj) {
    if (eps_cg <= 0.0 || sigma_cg <= 0.0 || rc_cg <= 0.0)
      error->all(FLERR, "fix swinger cg lj requires eps_cg, sigma_cg, rc_cg > 0");
    if (cap_cg < 0.0 || cap_cg >= rc_cg)
      error->all(FLERR, "fix swinger requires 0 <= cap_cg < rc_cg");
  } else if (a_dpd <= 0.0) {
    error->all(FLERR, "fix swinger cg dpd requires a_dpd > 0");
  }
  if (gamma_dpd < 0.0)
    error->all(FLERR, "fix swinger requires gamma_dpd >= 0");
  if (gamma_at < 0.0)
    error->all(FLERR, "fix swinger requires gamma_at >= 0");
  if (cut_dpd < 0.0) cut_dpd = rc_dpd;

  // per-atom data flags
  peratom_flag      = 1;
  size_peratom_cols = 0;
  peratom_freq      = 1;
  restart_peratom   = 1;
  comm_border       = 1;
  comm_forward      = 2;   // clusterID + clusterW
  maxexchange       = 1;
  comm_reverse      = 6;   // per-atom virial
  virial_global_flag = virial_peratom_flag = 1;
  thermo_virial     = 1;

  FixSwinger::grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::BORDER);
  atom->add_callback(Atom::RESTART);

  index_clusterW = atom->add_custom("clusterW", 1, 0);

  mc_random = new RanPark(lmp, seed_rng);
}

/* ---------------------------------------------------------------------- */

FixSwinger::~FixSwinger()
{
  atom->delete_callback(id, Atom::GROW);
  atom->delete_callback(id, Atom::BORDER);
  atom->delete_callback(id, Atom::RESTART);
  atom->remove_custom(index_clusterW, 1, 0);
  memory->destroy(clusterID);
  memory->destroy(vsw);
  delete mc_random;
}

/* ---------------------------------------------------------------------- */

int FixSwinger::setmask()
{
  int mask = 0;
  mask |= POST_NEIGHBOR;
  mask |= PRE_FORCE;
  mask |= POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSwinger::init()
{
  if (rskin < 0.0) rskin = neighbor->skin;

  if (atom->molecule == nullptr)
    error->all(FLERR, "fix swinger requires atoms have molecule IDs");
  if (atom->tag_enable == 0)
    error->all(FLERR, "fix swinger requires atom IDs");

  if (at_dpd_all && gamma_at > 0.0) {
    if (force->pair == nullptr)
      error->all(FLERR, "fix swinger at_dpd all requires a pair style");
    if (rc_at_dpd > force->pair->cutforce + neighbor->skin)
      error->all(FLERR, "fix swinger rc_at_dpd {} exceeds pair cutoff + neighbor skin {}",
                 rc_at_dpd, force->pair->cutforce + neighbor->skin);
    if (!comm->ghost_velocity)
      error->all(FLERR, "fix swinger at_dpd all requires comm_modify vel yes");
    neighbor->add_request(this);
  }

  if (!bundles_name.empty()) {
    int flag, cols;
    index_bundles = atom->find_custom(bundles_name.c_str(), flag, cols);
    if (index_bundles < 0 || flag != 1 || cols != 0)
      error->all(FLERR, "fix swinger bundles requires fix property/atom d_{}", bundles_name);
    if (!bundles_init) {
      // restart IDs take precedence over data-file IDs
      double mine = 0.0, any = 0.0;
      for (int i = 0; i < atom->nlocal; i++) mine = std::max(mine, fabs(clusterID[i]));
      MPI_Allreduce(&mine, &any, 1, MPI_DOUBLE, MPI_MAX, world);
      copy_bundles(any > 0.0);
      bundles_init = true;
    }
  }

  if (!td_dens_id.empty()) {
    td_dens = modify->get_fix_by_id(td_dens_id);
    if (!td_dens || strcmp(td_dens->style, "ave/chunk") != 0)
      error->all(FLERR, "fix swinger tdupdate requires fix ave/chunk with ID {}", td_dens_id);
    // columns: 1 = x, 2 = number of atoms, 3 = first averaged quantity
    if (td_dens_col < 3 || td_dens_col > td_dens->size_array_cols)
      error->all(FLERR, "fix swinger tdupdate: fix {} has no density in column {}", td_dens_id,
                 td_dens_col);
    if (td_last < 0) td_last = update->ntimestep;

    // without a tdforce file start with zero force
    if (td_file.empty() && td_x.empty()) {
      int npoints = 1000;
      for (int k = 0; k < npoints; k++) {
        td_x.push_back(td_end * k / (npoints - 1));
        td_f.push_back(0.0);
      }
    }
  }

  // with tdupdate the file is only read once, a second run continues with the corrected force
  if (!td_file.empty() && (td_x.empty() || td_dens_id.empty())) {
    td_x.clear();
    td_f.clear();
    std::ifstream ifs(td_file);
    if (!ifs.is_open())
      error->all(FLERR, "fix swinger cannot open tdforce file: {}", td_file);
    double xi, fi;
    while (ifs >> xi >> fi) {
      td_x.push_back(xi);
      td_f.push_back(fi);
    }
    if (td_x.empty())
      error->all(FLERR, "fix swinger tdforce file is empty: {}", td_file);

    std::vector<int> idx(td_x.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return td_x[a] < td_x[b]; });
    std::vector<double> tx(td_x.size()), tf(td_x.size());
    for (int i = 0; i < (int)idx.size(); i++) {
      tx[i] = td_x[idx[i]];
      tf[i] = td_f[idx[i]];
    }
    td_x = tx;
    td_f = tf;
  }
}

/* ---------------------------------------------------------------------- */

void FixSwinger::init_list(int /*id*/, NeighList *ptr)
{
  list = ptr;
}

/* ---------------------------------------------------------------------- */

void FixSwinger::grow_arrays(int n)
{
  memory->grow(clusterID, n, "swinger:clusterID");
  vector_atom = clusterID;
  for (int i = nmax; i < n; i++) clusterID[i] = 0.0;
  if (index_clusterW >= 0) {
    memory->grow(atom->dvector[index_clusterW], n, "swinger:clusterW");
    for (int i = nmax; i < n; i++) atom->dvector[index_clusterW][i] = 1.0;
  }
  nmax = n;
}

/* ---------------------------------------------------------------------- */

void FixSwinger::copy_arrays(int i, int j, int /*delflag*/)
{
  clusterID[j] = clusterID[i];
}

/* ---------------------------------------------------------------------- */

int FixSwinger::pack_exchange(int i, double *buf)
{
  buf[0] = clusterID[i];
  return 1;
}

int FixSwinger::unpack_exchange(int nlocal, double *buf)
{
  clusterID[nlocal] = buf[0];
  return 1;
}

/* ---------------------------------------------------------------------- */

int FixSwinger::pack_border(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) buf[m++] = clusterID[list[i]];
  return m;
}

int FixSwinger::unpack_border(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; i++) clusterID[i] = buf[m++];
  return m;
}

/* ---------------------------------------------------------------------- */

int FixSwinger::pack_forward_comm(int n, int *list, double *buf,
                                     int /*pbc_flag*/, int * /*pbc*/)
{
  double *clusterW = atom->dvector[index_clusterW];
  int m = 0;
  for (int i = 0; i < n; i++) {
    buf[m++] = clusterID[list[i]];
    buf[m++] = clusterW[list[i]];
  }
  return m;
}

void FixSwinger::unpack_forward_comm(int n, int first, double *buf)
{
  double *clusterW = atom->dvector[index_clusterW];
  int m = 0;
  for (int i = first; i < first + n; i++) {
    clusterID[i] = buf[m++];
    clusterW[i]  = buf[m++];
  }
}

/* ---------------------------------------------------------------------- */

double FixSwinger::memory_usage()
{
  return (double)nmax * 2 * sizeof(double);
}

/* ---------------------------------------------------------------------- */

int FixSwinger::pack_restart(int i, double *buf)
{
  buf[0] = 2;
  buf[1] = clusterID[i];
  return 2;
}

void FixSwinger::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;
  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int>(extra[nlocal][m]);
  m++;
  clusterID[nlocal] = extra[nlocal][m];
}

int FixSwinger::size_restart(int /*n*/) { return 2; }
int FixSwinger::maxsize_restart()       { return 2; }

/* ----------------------------------------------------------------------
   post_neighbor: rebundle every neighbor list rebuild
------------------------------------------------------------------------- */

void FixSwinger::setup_post_neighbor()
{
  post_neighbor();
}

/* ---------------------------------------------------------------------- */

void FixSwinger::post_neighbor()
{
  std::vector<MolInfo> mols;
  gather_mol_data(mols);
  if (rebundle_skip)
    for (auto &mi : mols) mi.cid = mi.prev_cid;
  else
    bundle_unbundle(mols);

  std::unordered_map<tagint, double> mol_to_cid;
  mol_to_cid.reserve(mols.size());
  for (auto &mi : mols) mol_to_cid[mi.mol_id] = (double) mi.cid;

  // global bundle list; reference = previous CoM, else first member CoM
  std::vector<tagint> ids;
  std::unordered_map<tagint, int> index;
  std::vector<std::array<double,3>> ref;
  for (auto &mi : mols) {
    if (mi.cid == 0 || index.count(mi.cid)) continue;
    index[mi.cid] = (int) ids.size();
    ids.push_back(mi.cid);
    auto it = bundle_index.find(mi.cid);
    if (it != bundle_index.end()) ref.push_back(bundle_ref[it->second]);
    else ref.push_back({mi.com[0], mi.com[1], mi.com[2]});
  }
  bundle_ids.swap(ids);
  bundle_index.swap(index);
  bundle_ref.swap(ref);

  tagint *mol = atom->molecule;
  int *mask   = atom->mask;
  int nlocal  = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    auto it = mol_to_cid.find(mol[i]);
    clusterID[i] = (it != mol_to_cid.end()) ? it->second : 0.0;
  }
  if (index_bundles >= 0) copy_bundles(true);
}

/* ----------------------------------------------------------------------
   copy bundle IDs between clusterID and the custom d_ vector
------------------------------------------------------------------------- */

void FixSwinger::copy_bundles(bool to_custom)
{
  double *b  = atom->dvector[index_bundles];
  int nlocal = atom->nlocal;
  if (to_custom) for (int i = 0; i < nlocal; i++) b[i] = clusterID[i];
  else           for (int i = 0; i < nlocal; i++) clusterID[i] = b[i];
}

/* ---------------------------------------------------------------------- */

void FixSwinger::pre_force(int vflag)
{
  v_init(vflag);
  if (evflag) {
    int nall = atom->nlocal + atom->nghost;
    if (atom->nmax > maxvsw) {
      maxvsw = atom->nmax;
      memory->destroy(vsw);
      memory->create(vsw, maxvsw, 6, "swinger:vsw");
    }
    for (int i = 0; i < nall; i++)
      for (int k = 0; k < 6; k++) vsw[i][k] = 0.0;
  }
  compute_cluster_weights();
  comm->forward_comm(this);
  // in pre_force so ghost forces go through reverse comm
  if (at_dpd_all) apply_system_at_thermostat();
}

/* ---------------------------------------------------------------------- */

void FixSwinger::setup_pre_force(int vflag)
{
  pre_force(vflag);
}

void FixSwinger::setup(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   pair virial, half to each atom; ghost halves only if reverse-communicated
------------------------------------------------------------------------- */

void FixSwinger::vpair(int i, int j, double fpair, double dx, double dy, double dz,
                       bool ghost_ok)
{
  int nlocal = atom->nlocal;
  double v[6] = {dx*dx, dy*dy, dz*dz, dx*dy, dx*dz, dy*dz};
  double h = 0.5 * fpair;
  if (i < nlocal || ghost_ok) for (int k = 0; k < 6; k++) vsw[i][k] += h * v[k];
  if (j < nlocal || ghost_ok) for (int k = 0; k < 6; k++) vsw[j][k] += h * v[k];
}

/* ----------------------------------------------------------------------
   sum ghost virial to owners, then fill global and per-atom virial
------------------------------------------------------------------------- */

void FixSwinger::vfinish()
{
  comm->reverse_comm(this);
  int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    if (vflag_global) for (int k = 0; k < 6; k++) virial[k] += vsw[i][k];
    if (vflag_atom)   for (int k = 0; k < 6; k++) vatom[i][k] += vsw[i][k];
  }
}

int FixSwinger::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; i++)
    for (int k = 0; k < 6; k++) buf[m++] = vsw[i][k];
  return m;
}

void FixSwinger::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 6; k++) vsw[list[i]][k] += buf[m++];
}

/* ----------------------------------------------------------------------
   gather CoM + clusterID of all molecules on all ranks, sorted by mol_id
------------------------------------------------------------------------- */

void FixSwinger::gather_mol_data(std::vector<MolInfo> &mols)
{
  double **x      = atom->x;
  imageint *image = atom->image;
  int *type       = atom->type;
  int *mask       = atom->mask;
  tagint *mol     = atom->molecule;
  double *mass    = atom->mass;
  double *rmass   = atom->rmass;
  int nlocal      = atom->nlocal;

  // {M, Mx, My, Mz, clusterID}
  std::unordered_map<tagint, std::array<double, 5>> local_data;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double unwrap[3];
    domain->unmap(x[i], image[i], unwrap);
    double massone = rmass ? rmass[i] : mass[type[i]];
    auto &d = local_data[mol[i]];
    d[0] += massone;
    d[1] += unwrap[0] * massone;
    d[2] += unwrap[1] * massone;
    d[3] += unwrap[2] * massone;
    if (clusterID[i] != 0.0) d[4] = clusterID[i];
  }

  std::vector<double> sendbuf;
  sendbuf.reserve(local_data.size() * 6);
  for (auto &kv : local_data) {
    sendbuf.push_back((double) kv.first);
    for (int k = 0; k < 5; k++) sendbuf.push_back(kv.second[k]);
  }

  int sendcount = (int) sendbuf.size();
  std::vector<int> recvcounts(comm->nprocs);
  MPI_Allgather(&sendcount, 1, MPI_INT, recvcounts.data(), 1, MPI_INT, world);
  std::vector<int> displs(comm->nprocs, 0);
  int total = 0;
  for (int p = 0; p < comm->nprocs; p++) {
    displs[p] = total;
    total += recvcounts[p];
  }
  std::vector<double> recvbuf(total);
  MPI_Allgatherv(sendbuf.data(), sendcount, MPI_DOUBLE, recvbuf.data(),
                 recvcounts.data(), displs.data(), MPI_DOUBLE, world);

  std::map<tagint, std::array<double, 5>> global_data;
  for (int i = 0; i < total; i += 6) {
    auto &d = global_data[(tagint) recvbuf[i]];
    for (int k = 0; k < 4; k++) d[k] += recvbuf[i+1+k];
    if (recvbuf[i+5] != 0.0) d[4] = recvbuf[i+5];
  }

  mols.clear();
  mols.reserve(global_data.size());
  for (auto &kv : global_data) {
    MolInfo mi;
    mi.mol_id   = kv.first;
    mi.prev_cid = (tagint) kv.second[4];
    mi.cid      = 0;
    mi.pool     = 0;
    mi.bundle   = -1;
    double m    = kv.second[0];
    for (int k = 0; k < 3; k++) mi.com[k] = (m > 0.0) ? kv.second[1+k] / m : 0.0;
    // remap CoM into primary box
    if (domain->xperiodic)
      mi.com[0] -= floor((mi.com[0] - domain->boxlo[0]) / domain->xprd) * domain->xprd;
    if (domain->yperiodic)
      mi.com[1] -= floor((mi.com[1] - domain->boxlo[1]) / domain->yprd) * domain->yprd;
    if (domain->zperiodic)
      mi.com[2] -= floor((mi.com[2] - domain->boxlo[2]) / domain->zprd) * domain->zprd;
    mi.X = fabs(mi.com[0] - x_ATc);
    mols.push_back(mi);
  }
}

/* ----------------------------------------------------------------------
   rebundle:
   - frozen: complete bundles with CoM beyond x_ATwB+rskin
   - main pool: others beyond x_ATwB; skin pool: [x_ATwB-2*rskin, x_ATwB]
   - greedy from farthest (bcut1 members 2-4, bcut2 5+), completed from skin
   - Metropolis annealing of member swaps on spring energy
   - dissolve bundles with CoM < x_ATwB; unchanged member set keeps old ID
------------------------------------------------------------------------- */

void FixSwinger::bundle_unbundle(std::vector<MolInfo> &mols)
{
  int nmols = (int) mols.size();

  if (!cid_init) {
    double mx = 0.0;
    for (auto &mi : mols)
      mx = std::max(mx, std::max((double) mi.mol_id, (double) mi.prev_cid));
    next_cid = mx + 1.0;
    cid_init = true;
  }

  const double bL  = x_ATwB;
  const double bR  = x_ATwB + rskin;
  const double bLs = x_ATwB - 2.0 * rskin;

  // previous clusters
  std::map<tagint, std::vector<int>> old;
  for (int i = 0; i < nmols; i++)
    if (mols[i].prev_cid != 0) old[mols[i].prev_cid].push_back(i);

  std::map<std::vector<tagint>, tagint> old_sets;   // non-frozen only
  for (auto &kv : old) {
    Bundle b;
    b.mem = kv.second;
    bundle_com(mols, b);
    bool frozen = ((int) b.mem.size() == nmap) && fabs(b.com[0] - x_ATc) >= bR;
    if (frozen) {
      for (int i : b.mem) mols[i].cid = kv.first;
    } else {
      std::vector<tagint> ids;
      for (int i : b.mem) {
        mols[i].pool = (mols[i].X > bL) ? 1 : 2;
        ids.push_back(mols[i].mol_id);
      }
      std::sort(ids.begin(), ids.end());
      old_sets[ids] = kv.first;
    }
  }
  for (auto &mi : mols)
    if (mi.prev_cid == 0) mi.pool = (mi.X > bL) ? 1 : ((mi.X > bLs) ? 2 : 0);

  std::vector<int> main_idx, skin_idx;
  for (int i = 0; i < nmols; i++) {
    if (mols[i].pool == 1) main_idx.push_back(i);
    else if (mols[i].pool == 2) skin_idx.push_back(i);
  }
  std::sort(main_idx.begin(), main_idx.end(), [&](int a, int b) {
    if (mols[a].X != mols[b].X) return mols[a].X > mols[b].X;
    return mols[a].mol_id < mols[b].mol_id;
  });

  auto nearest = [&](const std::vector<int> &cand, const double *c, double &d2best) {
    int best = -1;
    d2best = std::numeric_limits<double>::max();
    for (int j : cand) {
      if (mols[j].bundle >= 0) continue;
      double d2 = mol_dist2(mols[j].com, c);
      if (d2 < d2best) { d2best = d2; best = j; }
    }
    return best;
  };

  // greedy
  std::vector<Bundle> bundles;
  for (int s : main_idx) {
    if (mols[s].bundle >= 0) continue;
    int nb = (int) bundles.size();
    Bundle b;
    b.mem.push_back(s);
    mols[s].bundle = nb;
    double comp[3] = {mols[s].com[0], mols[s].com[1], mols[s].com[2]};

    auto add = [&](int j) {
      int n = (int) b.mem.size();
      double d[3] = {mols[j].com[0] - mols[s].com[0], mols[j].com[1] - mols[s].com[1],
                     mols[j].com[2] - mols[s].com[2]};
      domain->minimum_image(FLERR, d[0], d[1], d[2]);
      for (int k = 0; k < 3; k++) comp[k] = (comp[k] * n + mols[s].com[k] + d[k]) / (n + 1);
      b.mem.push_back(j);
      mols[j].bundle = nb;
    };

    int need = 0;
    for (int wat = 1; wat < nmap; wat++) {
      double d2;
      int j = nearest(main_idx, comp, d2);
      double cut = (wat < 4) ? bcut1 : bcut2;
      if (j >= 0 && d2 < cut * cut) add(j);
      else { need = nmap - wat; break; }
    }
    for (int k = 0; k < need; k++) {
      double d2;
      int j = nearest(skin_idx, comp, d2);
      if (j < 0) j = nearest(main_idx, comp, d2);
      if (j < 0) break;
      add(j);
    }

    if ((int) b.mem.size() < nmap) {   // pools exhausted: leave free
      for (int i : b.mem) mols[i].bundle = -1;
      continue;
    }
    bundle_com(mols, b);
    b.E = bundle_energy(mols, b.mem);
    bundles.push_back(b);
  }

  // simulated annealing
  int nb = (int) bundles.size();
  double Etot = 0.0;
  for (auto &b : bundles) Etot += b.E;
  if (nb >= 2 && Etot > 0.0) {
    double T = force->boltz * T_dpd;
    for (int stage = 0; stage < 5; stage++) {
      for (long trial = 0; trial < 100L * nb; trial++) {
        int b1 = std::min((int) (mc_random->uniform() * nb), nb - 1);
        int k1 = std::min((int) (mc_random->uniform() * nmap), nmap - 1);
        int m1 = bundles[b1].mem[k1];

        int b2 = -1;
        double best = std::numeric_limits<double>::max();
        for (int b = 0; b < nb; b++) {
          if (b == b1) continue;
          double d2 = mol_dist2(mols[m1].com, bundles[b].com);
          if (d2 < best) { best = d2; b2 = b; }
        }
        int k2 = 0;
        best = std::numeric_limits<double>::max();
        for (int k = 0; k < nmap; k++) {
          double d2 = mol_dist2(mols[bundles[b2].mem[k]].com, mols[m1].com);
          if (d2 < best) { best = d2; k2 = k; }
        }
        int m2 = bundles[b2].mem[k2];

        std::vector<int> mem1 = bundles[b1].mem, mem2 = bundles[b2].mem;
        mem1[k1] = m2;
        mem2[k2] = m1;
        double E1 = bundle_energy(mols, mem1);
        double E2 = bundle_energy(mols, mem2);
        double dE = (E1 + E2) - (bundles[b1].E + bundles[b2].E);
        if (dE <= 0.0 || mc_random->uniform() < exp(-dE / T)) {
          bundles[b1].mem = mem1;
          bundles[b2].mem = mem2;
          bundles[b1].E = E1;
          bundles[b2].E = E2;
          bundle_com(mols, bundles[b1]);
          bundle_com(mols, bundles[b2]);
        }
      }
      T /= 1.3;
    }
  }

  // dissolve bundles that ended in the AT region; assign IDs
  for (auto &b : bundles) {
    if (fabs(b.com[0] - x_ATc) < bL) continue;
    std::vector<tagint> ids;
    for (int i : b.mem) ids.push_back(mols[i].mol_id);
    std::sort(ids.begin(), ids.end());
    auto it = old_sets.find(ids);
    tagint cid;
    if (it != old_sets.end()) cid = it->second;
    else {
      cid = (tagint) next_cid;
      next_cid += 1.0;
    }
    for (int i : b.mem) mols[i].cid = cid;
  }
}

/* ---------------------------------------------------------------------- */

void FixSwinger::bundle_com(const std::vector<MolInfo> &mols, Bundle &b) const
{
  const double *ref = mols[b.mem[0]].com;
  double c[3] = {0.0, 0.0, 0.0};
  for (int i : b.mem) {
    double d[3] = {mols[i].com[0] - ref[0], mols[i].com[1] - ref[1], mols[i].com[2] - ref[2]};
    domain->minimum_image(FLERR, d[0], d[1], d[2]);
    for (int k = 0; k < 3; k++) c[k] += d[k];
  }
  for (int k = 0; k < 3; k++) b.com[k] = ref[k] + c[k] / b.mem.size();
  if (domain->xperiodic)
    b.com[0] -= floor((b.com[0] - domain->boxlo[0]) / domain->xprd) * domain->xprd;
  if (domain->yperiodic)
    b.com[1] -= floor((b.com[1] - domain->boxlo[1]) / domain->yprd) * domain->yprd;
  if (domain->zperiodic)
    b.com[2] -= floor((b.com[2] - domain->boxlo[2]) / domain->zprd) * domain->zprd;
}

/* ---------------------------------------------------------------------- */

double FixSwinger::bundle_energy(const std::vector<MolInfo> &mols,
                                    const std::vector<int> &mem) const
{
  double E = 0.0;
  int n = (int) mem.size();
  for (int a = 0; a < n - 1; a++)
    for (int b = a + 1; b < n; b++) {
      double r = sqrt(mol_dist2(mols[mem[a]].com, mols[mem[b]].com));
      if (r > r0) E += 0.5 * kspring * (r - r0) * (r - r0);
    }
  return E;
}

/* ---------------------------------------------------------------------- */

double FixSwinger::mol_dist2(const double *a, const double *b) const
{
  double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  domain->minimum_image(FLERR, dx, dy, dz);
  return dx*dx + dy*dy + dz*dz;
}

/* ---------------------------------------------------------------------- */

double FixSwinger::w(double X_dist) const
{
  if (X_dist <= x_HY) return 1.0;
  if (X_dist >= x_CG) return 0.0;
  double arg = M_PI * (X_dist - x_HY) / (2.0 * (x_CG - x_HY));
  double c = cos(arg);
  return c * c;
}

/* ---------------------------------------------------------------------- */

double FixSwinger::gamma(double X_dist) const
{
  // spring scale: cos ramp 0 -> 1 over [x_ATwB, x_CG]
  if (X_dist <= x_ATwB) return 0.0;
  if (X_dist >= x_CG) return 1.0;
  double arg = M_PI * (x_CG - X_dist) / (2.0 * (x_CG - x_ATwB));
  return cos(arg);
}

/* ---------------------------------------------------------------------- */

double FixSwinger::interp_td(double X_dist) const
{
  if (td_x.empty()) return 0.0;
  if (X_dist <= td_x.front()) return td_f.front();
  if (X_dist >= td_x.back())  return td_f.back();
  auto it  = std::lower_bound(td_x.begin(), td_x.end(), X_dist);
  int  idx = (int)(it - td_x.begin());
  int  i0  = idx - 1;
  double t = (X_dist - td_x[i0]) / (td_x[idx] - td_x[i0]);
  return td_f[i0] + t * (td_f[idx] - td_f[i0]);
}

/* ----------------------------------------------------------------------
   cluster CoMs, velocities, masses, weights, local atom lists
------------------------------------------------------------------------- */
void FixSwinger::compute_cluster_weights()
{
  double **x      = atom->x;
  double **v      = atom->v;
  double *mass    = atom->mass;
  double *rmass   = atom->rmass;
  int *type       = atom->type;
  int *mask       = atom->mask;
  int nlocal      = atom->nlocal;

  // global per-bundle {M, M*dx, M*dy, M*dz, M*vx, M*vy, M*vz}, dx min-image to bundle_ref
  const int NB = 7;
  int nb = (int) bundle_ids.size();
  std::vector<double> sum_local(NB * nb, 0.0), sum(NB * nb, 0.0);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    tagint cid = (tagint)clusterID[i];
    if (cid == 0) continue;
    auto it = bundle_index.find(cid);
    if (it == bundle_index.end()) continue;
    int k = it->second;
    double dx = x[i][0] - bundle_ref[k][0];
    double dy = x[i][1] - bundle_ref[k][1];
    double dz = x[i][2] - bundle_ref[k][2];
    domain->minimum_image(FLERR, dx, dy, dz);
    double mi = rmass ? rmass[i] : mass[type[i]];
    double *a = &sum_local[NB * k];
    a[0] += mi;
    a[1] += dx * mi;
    a[2] += dy * mi;
    a[3] += dz * mi;
    a[4] += v[i][0] * mi;
    a[5] += v[i][1] * mi;
    a[6] += v[i][2] * mi;
  }
  if (nb > 0) MPI_Allreduce(sum_local.data(), sum.data(), NB * nb, MPI_DOUBLE, MPI_SUM, world);

  bundle_pos.assign(nb, {0.0, 0.0, 0.0});
  bundle_vel.assign(nb, {0.0, 0.0, 0.0});
  bundle_mass.assign(nb, 0.0);
  bundle_w.assign(nb, 1.0);
  bundle_local.assign(nb, std::vector<int>());

  // local atoms only (force targets)
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    tagint cid = (tagint)clusterID[i];
    if (cid == 0) continue;
    auto it = bundle_index.find(cid);
    if (it != bundle_index.end()) bundle_local[it->second].push_back(i);
  }

  for (int k = 0; k < nb; k++) {
    double *a   = &sum[NB * k];
    double m    = a[0];
    if (m == 0.0) continue;

    std::array<double,3> com = {bundle_ref[k][0] + a[1]/m, bundle_ref[k][1] + a[2]/m,
                                bundle_ref[k][2] + a[3]/m};
    domain->remap(com.data());
    bundle_ref[k] = com;

    bundle_pos[k]  = com;
    bundle_vel[k]  = {a[4]/m, a[5]/m, a[6]/m};
    bundle_mass[k] = m;
    bundle_w[k]    = w(fabs(com[0] - x_ATc));
  }

  double *clusterW = atom->dvector[index_clusterW];
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) { clusterW[i] = 1.0; continue; }
    tagint cid = (tagint)clusterID[i];
    if (cid == 0) {
      // unclustered: positional weight (1.0 would let deep-CG pairs overlap)
      clusterW[i] = w(fabs(x[i][0] - x_ATc));
    } else {
      double w_atom = w(fabs(x[i][0] - x_ATc));
      auto it = bundle_index.find(cid);
      double w_cluster = (it != bundle_index.end() && bundle_mass[it->second] > 0.0)
                       ? bundle_w[it->second] : w_atom;
      clusterW[i] = std::max(w_cluster, w_atom);
    }
  }

}

/* ----------------------------------------------------------------------
   correct the TD force with a new density profile:
     F_new(r) = F_old(r) - C_td * d(rho/rho_AT)/dr   with r = |x - x_ATc|
   Where the density has a peak, this pushes bundles away from it.
   laststep = last step that is complete. The density is read directly from the memory
   of fix ave/chunk, which has a new profile after every multiple of its Nfreq.
------------------------------------------------------------------------- */

void FixSwinger::update_td_force(bigint laststep)
{
  bigint nfreq = td_dens->global_freq;
  bigint finished = laststep / nfreq * nfreq;
  if (finished <= td_last) return;
  td_last = finished;

  // density in each bin and its distance from the center, average density of the AT zone
  int nbins = td_dens->size_array_rows;
  std::vector<double> r(nbins), rho(nbins);
  double rho_AT = 0.0, r_max = 0.0;
  int n_AT = 0;
  for (int i = 0; i < nbins; i++) {
    r[i]   = fabs(td_dens->compute_array(i, 0) - x_ATc);
    rho[i] = td_dens->compute_array(i, td_dens_col - 1);
    r_max  = std::max(r_max, r[i]);
    if (r[i] < td_start) {
      rho_AT += rho[i];
      n_AT++;
    }
  }
  if (n_AT == 0 || r_max < td_end)
    error->all(FLERR, "fix swinger tdupdate: the bins of fix {} do not cover the TD region. "
               "Use compute chunk/atom bin/1d x with units box", td_dens_id);
  if (rho_AT <= 0.0) return;    // fix ave/chunk has no complete profile yet
  rho_AT /= n_AT;

  // relative density at distance d: Gaussian average over the bins on both sides of the center
  auto density = [&](double d) {
    double sum = 0.0, norm = 0.0;
    for (int i = 0; i < nbins; i++) {
      double u = (r[i] - d) / td_smooth;
      double g = exp(-0.5 * u * u);
      sum  += g * rho[i];
      norm += g;
    }
    return sum / norm / rho_AT;
  };

  double h = 0.1 * td_smooth;
  for (int k = 0; k < (int) td_x.size(); k++) {
    double d = td_x[k];
    if (d <= td_start || d >= td_end) continue;
    double slope = (density(d + h) - density(d - h)) / (2.0 * h);
    // the correction goes smoothly to zero at both ends of the region
    double s = std::min(1.0, std::min(d - td_start, td_end - d) / td_smooth);
    td_f[k] -= C_td * slope * s * s * (3.0 - 2.0 * s);
  }
  // make sure that all ranks use exactly the same force
  MPI_Bcast(td_f.data(), (int) td_f.size(), MPI_DOUBLE, 0, world);
}

/* ----------------------------------------------------------------------
   end of the run: use the last density profile, write the final TD force if requested
------------------------------------------------------------------------- */

void FixSwinger::post_run()
{
  if (td_dens && update->whichflag == 1) update_td_force(update->ntimestep);   // not after minimize

  if (comm->me == 0 && !td_write.empty()) {
    std::ofstream out(td_write);
    for (int k = 0; k < (int) td_x.size(); k++)
      out << fmt::format("{:.6f} {:.6f}\n", td_x[k], td_f[k]);
    if (!out) error->one(FLERR, "fix swinger cannot write tdwrite file: {}", td_write);
  }
}

/* ---------------------------------------------------------------------- */

void FixSwinger::apply_td_force()
{
  if (td_x.empty()) return;

  double **f    = atom->f;
  double *mass  = atom->mass;
  double *rmass = atom->rmass;
  int *type     = atom->type;

  for (int k = 0; k < (int)bundle_ids.size(); k++) {
    if (bundle_local[k].empty()) continue;

    double com_x  = bundle_pos[k][0];
    double X_dist = fabs(com_x - x_ATc);
    int    side   = (com_x > x_ATc) ? 1 : -1;

    double F_TD    = interp_td(X_dist);
    double F_signed = side * F_TD;

    double M_alpha = bundle_mass[k];

    for (int i : bundle_local[k]) {
      double mi = rmass ? rmass[i] : mass[type[i]];
      f[i][0] += (mi / M_alpha) * F_signed;
    }
  }
}

/* ----------------------------------------------------------------------
   BCG-BCG forces (DPD or LJ + optional DPD) between cluster CoMs, scaled by (1 - w_a*w_b)
------------------------------------------------------------------------- */
void FixSwinger::apply_cg_forces()
{
  int nb = (int)bundle_ids.size();
  if (nb == 0) return;

  double **f    = atom->f;
  double *mass  = atom->mass;
  double *rmass = atom->rmass;
  int *type     = atom->type;

  double rc_cons  = cg_lj ? rc_cg : rc_dpd;
  double rcut_max = std::max(rc_cons, gamma_dpd > 0.0 ? cut_dpd : 0.0);
  double rcut_max2 = rcut_max * rcut_max;
  double dt     = update->dt;
  double sigma  = sqrt(24.0 * gamma_dpd * force->boltz * T_dpd / dt);

  // cell grid over CoMs (cell >= rcut_max) holding bundles with w < 1
  const double w_full = 1.0 - 1.0e-10;
  int nc[3];
  int periodic[3] = {domain->xperiodic, domain->yperiodic, domain->zperiodic};
  for (int d = 0; d < 3; d++)
    nc[d] = std::max(1, (int)(domain->prd[d] / rcut_max));
  auto cell_coord = [&](const double *c, int d) {
    int ic = (int)((c[d] - domain->boxlo[d]) / domain->prd[d] * nc[d]);
    return std::min(std::max(ic, 0), nc[d] - 1);
  };
  cell_head.assign(nc[0] * nc[1] * nc[2], -1);
  cell_next.assign(nb, -1);
  for (int k = 0; k < nb; k++) {
    if (bundle_mass[k] == 0.0 || bundle_w[k] >= w_full) continue;
    const double *c = bundle_pos[k].data();
    int ic = (cell_coord(c, 2) * nc[1] + cell_coord(c, 1)) * nc[0] + cell_coord(c, 0);
    cell_next[k] = cell_head[ic];
    cell_head[ic] = k;
  }

  // neighbor cells along d (deduplicated for small periodic grids)
  auto nbr_cells = [&](int ic, int d) {
    std::vector<int> out;
    for (int o = -1; o <= 1; o++) {
      int jc = ic + o;
      if (periodic[d]) jc = (jc + nc[d]) % nc[d];
      else if (jc < 0 || jc >= nc[d]) continue;
      if (std::find(out.begin(), out.end(), jc) == out.end()) out.push_back(jc);
    }
    return out;
  };

  // pairs with >= 1 bundle having local atoms; each pair once per rank
  for (int ka = 0; ka < nb; ka++) {
    if (bundle_local[ka].empty() || bundle_mass[ka] == 0.0 || bundle_w[ka] >= w_full) continue;
    const double *ca = bundle_pos[ka].data();
    std::vector<int> cx = nbr_cells(cell_coord(ca, 0), 0);
    std::vector<int> cy = nbr_cells(cell_coord(ca, 1), 1);
    std::vector<int> cz = nbr_cells(cell_coord(ca, 2), 2);

    for (int iz : cz) for (int iy : cy) for (int ix : cx)
    for (int kb = cell_head[(iz * nc[1] + iy) * nc[0] + ix]; kb >= 0; kb = cell_next[kb]) {
      if (kb == ka) continue;
      if (!bundle_local[kb].empty() && bundle_ids[kb] < bundle_ids[ka]) continue;

      // orientation: lower bundle ID first
      int a = ka, b = kb;
      if (bundle_ids[b] < bundle_ids[a]) std::swap(a, b);
      tagint sa = bundle_ids[a], sb = bundle_ids[b];
      double wa = bundle_w[a], wb = bundle_w[b];
      double Ma = bundle_mass[a], Mb = bundle_mass[b];
      const double *coma = bundle_pos[a].data(), *comb = bundle_pos[b].data();
      const double *Va = bundle_vel[a].data(), *Vb = bundle_vel[b].data();

      double dx = coma[0] - comb[0];
      double dy = coma[1] - comb[1];
      double dz = coma[2] - comb[2];
      domain->minimum_image(FLERR, dx, dy, dz);
      double r2 = dx*dx + dy*dy + dz*dz;
      if (r2 >= rcut_max2 || r2 < 1.0e-10) continue;

      double r    = sqrt(r2);
      double rinv = 1.0 / r;
      double ex = dx * rinv, ey = dy * rinv, ez = dz * rinv;

      double Fc = 0.0;
      if (cg_lj) {
        if (r < rc_cg) {
          // below cap_cg: magnitude at cap_cg
          double rr  = std::max(r, cap_cg);
          double sr2 = sigma_cg * sigma_cg / (rr * rr);
          double sr6 = sr2 * sr2 * sr2;
          Fc = 24.0 * eps_cg * (2.0 * sr6 * sr6 - sr6) / rr;
        }
      } else if (r < rc_dpd) {
        Fc = a_dpd * (1.0 - r / rc_dpd);
      }

      // multiplies raw (not unit) separation vector: bounded as r->0
      double dr_coeff = 0.0;
      if (gamma_dpd > 0.0 && r < cut_dpd) {
        double omega_d = rinv;
        double veldiff = (Va[0]-Vb[0])*dx + (Va[1]-Vb[1])*dy + (Va[2]-Vb[2])*dz;
        dr_coeff -= gamma_dpd * omega_d * omega_d * veldiff;
        double u = pair_uniform((uint64_t) sa, (uint64_t) sb, (uint64_t) update->ntimestep,
                                (uint64_t) seed_rng * 2 + 1);
        dr_coeff += sigma * omega_d * (u - 0.5);
      }

      double scale = 1.0 - wa * wb;
      double Fx = scale * (Fc * ex + dr_coeff * dx);
      double Fy = scale * (Fc * ey + dr_coeff * dy);
      double Fz = scale * (Fc * ez + dr_coeff * dz);

      double v[6] = {dx*Fx, dy*Fy, dz*Fz, dx*Fy, dx*Fz, dy*Fz};

      for (int i : bundle_local[a]) {
        double mi = rmass ? rmass[i] : mass[type[i]];
        f[i][0] += (mi / Ma) * Fx;
        f[i][1] += (mi / Ma) * Fy;
        f[i][2] += (mi / Ma) * Fz;
        if (evflag) for (int k = 0; k < 6; k++) vsw[i][k] += 0.5 * (mi / Ma) * v[k];
      }
      for (int j : bundle_local[b]) {
        double mj = rmass ? rmass[j] : mass[type[j]];
        f[j][0] -= (mj / Mb) * Fx;
        f[j][1] -= (mj / Mb) * Fy;
        f[j][2] -= (mj / Mb) * Fz;
        if (evflag) for (int k = 0; k < 6; k++) vsw[j][k] += 0.5 * (mj / Mb) * v[k];
      }
    }
  }
}

/* ----------------------------------------------------------------------
   AT-level DPD between atoms of different molecules in the same bundle
------------------------------------------------------------------------- */
void FixSwinger::apply_intrabundle_at_thermostat()
{
  if (gamma_at <= 0.0) return;

  double **x   = atom->x;
  double **v   = atom->v;
  double **f   = atom->f;
  tagint *mol  = atom->molecule;
  tagint *tag  = atom->tag;
  int *mask    = atom->mask;
  int nlocal   = atom->nlocal;
  int nall     = nlocal + atom->nghost;

  // members incl. ghosts (cross-rank pairs), one copy per tag, local first
  std::unordered_set<tagint> seen;
  std::map<tagint, std::vector<int>> members_of;
  for (int i = 0; i < nall; i++) {
    if (!(mask[i] & groupbit)) continue;
    tagint cid = (tagint) clusterID[i];
    if (cid == 0) continue;
    if (!seen.insert(tag[i]).second) continue;
    members_of[cid].push_back(i);
  }

  double rc2   = rc_at_dpd * rc_at_dpd;
  double dt    = update->dt;
  double sigma = sqrt(24.0 * gamma_at * force->boltz * T_dpd / dt);
  uint64_t step = (uint64_t) update->ntimestep;
  uint64_t salt = (uint64_t) seed_rng * 2 + 2;

  for (auto &kv : members_of) {
    auto &members = kv.second;
    int n = (int) members.size();
    for (int a = 0; a < n - 1; a++) {
      int i = members[a];
      for (int b = a + 1; b < n; b++) {
        int j = members[b];
        if (i >= nlocal && j >= nlocal) continue;
        if (mol[i] == mol[j]) continue;

        double dx = x[i][0] - x[j][0];
        double dy = x[i][1] - x[j][1];
        double dz = x[i][2] - x[j][2];
        domain->minimum_image(FLERR, dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 >= rc2 || r2 < 1.0e-10) continue;

        double omega = 1.0 / sqrt(r2);

        double vdot = (v[i][0]-v[j][0])*dx + (v[i][1]-v[j][1])*dy + (v[i][2]-v[j][2])*dz;
        double friction = gamma_at * omega * omega * vdot;
        double u = pair_uniform((uint64_t) tag[i], (uint64_t) tag[j], step, salt);
        double fpair = sigma * omega * (u - 0.5) - friction;

        if (i < nlocal) {
          f[i][0] += fpair * dx;
          f[i][1] += fpair * dy;
          f[i][2] += fpair * dz;
        }
        if (j < nlocal) {
          f[j][0] -= fpair * dx;
          f[j][1] -= fpair * dy;
          f[j][2] -= fpair * dz;
        }
        if (evflag) vpair(i, j, fpair, dx, dy, dz, false);
      }
    }
  }
}

/* ----------------------------------------------------------------------
   AT-level DPD between atoms of different molecules, all regions (half list)
------------------------------------------------------------------------- */
void FixSwinger::apply_system_at_thermostat()
{
  if (gamma_at <= 0.0 || list == nullptr) return;

  double **x   = atom->x;
  double **v   = atom->v;
  double **f   = atom->f;
  tagint *mol  = atom->molecule;
  tagint *tag  = atom->tag;
  int *mask    = atom->mask;
  int nlocal   = atom->nlocal;
  int newton_pair = force->newton_pair;

  double rc2   = rc_at_dpd * rc_at_dpd;
  double sigma = sqrt(24.0 * gamma_at * force->boltz * T_dpd / update->dt);
  uint64_t key = splitmix64(((uint64_t) seed_rng * 2 + 2) ^
                            splitmix64((uint64_t) update->ntimestep));

  int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    if (!(mask[i] & groupbit)) continue;
    int *jlist = firstneigh[i];
    int jnum = numneigh[i];
    double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    double vxi = v[i][0], vyi = v[i][1], vzi = v[i][2];
    uint64_t ti = (uint64_t) tag[i];
    double fx = 0.0, fy = 0.0, fz = 0.0;
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      double dx = xi - x[j][0];
      double dy = yi - x[j][1];
      double dz = zi - x[j][2];
      double r2 = dx*dx + dy*dy + dz*dz;
      if (r2 >= rc2 || r2 < 1.0e-10) continue;
      if (mol[i] == mol[j] || !(mask[j] & groupbit)) continue;

      double omega2 = 1.0 / r2;
      double vdot = (vxi-v[j][0])*dx + (vyi-v[j][1])*dy + (vzi-v[j][2])*dz;
      uint64_t tj = (uint64_t) tag[j];
      uint64_t pk = (ti < tj) ? (ti | (tj << 32)) : (tj | (ti << 32));
      double u = (splitmix64(key ^ pk) >> 11) * (1.0 / 9007199254740992.0);
      double fpair = sigma * sqrt(omega2) * (u - 0.5) - gamma_at * omega2 * vdot;
      fx += fpair * dx;
      fy += fpair * dy;
      fz += fpair * dz;
      if (newton_pair || j < nlocal) {
        f[j][0] -= fpair * dx;
        f[j][1] -= fpair * dy;
        f[j][2] -= fpair * dz;
      }
      if (evflag) vpair(i, j, fpair, dx, dy, dz, newton_pair);
    }
    f[i][0] += fx;
    f[i][1] += fy;
    f[i][2] += fz;
  }
}

/* ---------------------------------------------------------------------- */

void FixSwinger::post_force(int /*vflag*/)
{
  double **x = atom->x;
  double **f = atom->f;
  int *type  = atom->type;
  int *mask  = atom->mask;
  int nlocal = atom->nlocal;

  if (td_dens) update_td_force(update->ntimestep - 1);
  apply_cg_forces();
  if (!at_dpd_all) apply_intrabundle_at_thermostat();

  // bundling springs between oxygens; ghosts included, dedup by tag
  {
    int nall = nlocal + atom->nghost;
    tagint *tag_sw = atom->tag;
    std::unordered_set<tagint> seen_oxy;
    std::unordered_map<tagint, std::vector<int>> oxy_cluster;
    for (int i = 0; i < nall; i++) {
      if (!(mask[i] & groupbit)) continue;
      if (type[i] != oxy_type) continue;
      tagint cid = (tagint)clusterID[i];
      if (cid == 0) continue;
      if (!seen_oxy.insert(tag_sw[i]).second) continue;
      oxy_cluster[cid].push_back(i);
    }

    for (auto &kv : oxy_cluster) {
      tagint seed    = kv.first;
      auto  &members = kv.second;
      int    n       = (int)members.size();
      if (n < 2) continue;

      double X_dist;
      auto itb = bundle_index.find(seed);
      if (itb != bundle_index.end() && bundle_mass[itb->second] > 0.0) {
        X_dist = fabs(bundle_pos[itb->second][0] - x_ATc);
      } else {
        double cx = 0.0;
        for (int i : members) cx += x[i][0];
        cx /= n;
        X_dist = fabs(cx - x_ATc);
      }

      double gam = gamma(X_dist);
      if (gam == 0.0) continue;

      for (int a = 0; a < n - 1; a++) {
        int ia = members[a];
        for (int b = a + 1; b < n; b++) {
          int ib = members[b];
          double ddx = x[ia][0] - x[ib][0];
          double ddy = x[ia][1] - x[ib][1];
          double ddz = x[ia][2] - x[ib][2];
          domain->minimum_image(FLERR, ddx, ddy, ddz);
          double r = sqrt(ddx*ddx + ddy*ddy + ddz*ddz);
          // pull only
          if (r <= r0 || (rmax_spring > 0.0 && r > rmax_spring)) continue;
          double fmag = gam * kspring * (r - r0) / r;
          if (ia < nlocal) {
            f[ia][0] -= fmag * ddx;
            f[ia][1] -= fmag * ddy;
            f[ia][2] -= fmag * ddz;
          }
          if (ib < nlocal) {
            f[ib][0] += fmag * ddx;
            f[ib][1] += fmag * ddy;
            f[ib][2] += fmag * ddz;
          }
          if (evflag) vpair(ia, ib, -fmag, ddx, ddy, ddz, false);
        }
      }
    }
  }

  // TD force is an external field: no virial
  apply_td_force();
  if (evflag) vfinish();
}
