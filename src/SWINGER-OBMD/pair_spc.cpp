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

/* GRF (Tironi et al., JCP 102, 5451, 1995):
     C_rf   = (eps_rf - 1) / (2*eps_rf + 1)
     F_coul = qqrd2e*qi*qj * (r^-3 - 2*C_rf*rc^-3)
     E_coul = qqrd2e*qi*qj * [1/r + C_rf*r^2/rc^3 - (1+C_rf)/rc]
*/

#include "pair_spc.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

PairSpc::PairSpc(LAMMPS *lmp) : Pair(lmp),
  epsilon_lj(nullptr), sigma_lj(nullptr), cut(nullptr),
  lj1(nullptr), lj2(nullptr), lj3(nullptr), lj4(nullptr),
  crf_shift(nullptr), rc3inv(nullptr), caprad(nullptr), capradsq(nullptr)
{
  single_enable = 0;
  restartinfo   = 0;
  // f already holds fix swinger pre_force forces: tally pairs, no f.r
  no_virial_fdotr_compute = 1;
}

/* ---------------------------------------------------------------------- */

PairSpc::~PairSpc()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(epsilon_lj);
    memory->destroy(sigma_lj);
    memory->destroy(cut);
    memory->destroy(lj1);
    memory->destroy(lj2);
    memory->destroy(lj3);
    memory->destroy(lj4);
    memory->destroy(crf_shift);
    memory->destroy(rc3inv);
    memory->destroy(caprad);
    memory->destroy(capradsq);
  }
}

/* ---------------------------------------------------------------------- */

void PairSpc::allocate()
{
  allocated = 1;
  int n = atom->ntypes + 1;

  memory->create(setflag,    n, n, "pair:setflag");
  memory->create(cutsq,      n, n, "pair:cutsq");
  memory->create(epsilon_lj, n, n, "pair:epsilon_lj");
  memory->create(sigma_lj,   n, n, "pair:sigma_lj");
  memory->create(cut,        n, n, "pair:cut");
  memory->create(lj1,        n, n, "pair:lj1");
  memory->create(lj2,        n, n, "pair:lj2");
  memory->create(lj3,        n, n, "pair:lj3");
  memory->create(lj4,        n, n, "pair:lj4");
  memory->create(crf_shift,  n, n, "pair:crf_shift");
  memory->create(rc3inv,     n, n, "pair:rc3inv");
  memory->create(caprad,     n, n, "pair:caprad");
  memory->create(capradsq,   n, n, "pair:capradsq");

  for (int i = 1; i < n; i++)
    for (int j = i; j < n; j++)
      setflag[i][j] = 0;
}

/* ---------------------------------------------------------------------- */

void PairSpc::settings(int narg, char **arg)
{
  if (narg != 2) error->all(FLERR, "Illegal pair_style spc: need rc epsilon_rf");

  cut_global  = utils::numeric(FLERR, arg[0], false, lmp);
  epsilon_rf  = utils::numeric(FLERR, arg[1], false, lmp);

  if (cut_global <= 0.0) error->all(FLERR, "pair spc: rc must be > 0");
  if (epsilon_rf <= 0.0) error->all(FLERR, "pair spc: epsilon_rf must be > 0");

  C_rf    = (epsilon_rf - 1.0) / (2.0 * epsilon_rf + 1.0);

  // pair_style rerun: reset cutoffs to rc
  if (allocated) {
    int n = atom->ntypes;
    for (int i = 1; i <= n; i++)
      for (int j = i; j <= n; j++)
        if (setflag[i][j]) cut[i][j] = cut_global;
  }
}

/* ---------------------------------------------------------------------- */

void PairSpc::coeff(int narg, char **arg)
{
  if (narg < 4 || narg > 6)
    error->all(FLERR, "Illegal pair_coeff spc: need i j epsilon sigma [cutoff [caprad]]");

  if (!allocated) allocate();

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  double eps = utils::numeric(FLERR, arg[2], false, lmp);
  double sig = utils::numeric(FLERR, arg[3], false, lmp);
  double rc  = (narg >= 5) ? utils::numeric(FLERR, arg[4], false, lmp) : cut_global;
  double cap = (narg == 6) ? utils::numeric(FLERR, arg[5], false, lmp) : 0.0;

  if (cap < 0.0) error->all(FLERR, "pair spc caprad must be >= 0");

  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      epsilon_lj[i][j] = eps;
      sigma_lj[i][j]   = sig;
      cut[i][j]        = rc;
      caprad[i][j]     = cap;
      setflag[i][j]    = 1;
    }
  }
}

/* ---------------------------------------------------------------------- */

void PairSpc::init_style()
{
  if (!atom->q_flag)
    error->all(FLERR, "pair spc requires atom charges (q)");

  int flag_type, flag_cols;
  index_clusterW = atom->find_custom("clusterW", flag_type, flag_cols);
  if (index_clusterW < 0)
    error->all(FLERR, "pair spc requires fix swinger to be defined first");

  neighbor->add_request(this);
}

/* ---------------------------------------------------------------------- */

double PairSpc::init_one(int i, int j)
{
  if (setflag[i][j] == 0) {
    // Lorentz-Berthelot mixing
    epsilon_lj[i][j] = sqrt(epsilon_lj[i][i] * epsilon_lj[j][j]);
    sigma_lj[i][j]   = 0.5 * (sigma_lj[i][i] + sigma_lj[j][j]);
    cut[i][j]        = cut_global;
    caprad[i][j]     = 0.0;
  }

  double eps = epsilon_lj[i][j];
  double sig = sigma_lj[i][j];
  double rc  = cut[i][j];

  lj1[i][j] = 48.0 * eps * pow(sig, 12.0);
  lj2[i][j] = 24.0 * eps * pow(sig,  6.0);
  lj3[i][j] =  4.0 * eps * pow(sig, 12.0);
  lj4[i][j] =  4.0 * eps * pow(sig,  6.0);
  crf_shift[i][j] = (1.0 + C_rf) / rc;
  rc3inv[i][j]    = 1.0 / (rc * rc * rc);

  capradsq[i][j] = caprad[i][j] * caprad[i][j];

  // symmetrise
  lj1[j][i]       = lj1[i][j];
  lj2[j][i]       = lj2[i][j];
  lj3[j][i]       = lj3[i][j];
  lj4[j][i]       = lj4[i][j];
  crf_shift[j][i] = crf_shift[i][j];
  rc3inv[j][i]    = rc3inv[i][j];
  cut[j][i]       = rc;
  caprad[j][i]    = caprad[i][j];
  capradsq[j][i]  = capradsq[i][j];

  cutsq[i][j] = cutsq[j][i] = rc * rc;

  return rc;
}

/* ---------------------------------------------------------------------- */

void PairSpc::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);

  double **x       = atom->x;
  double **f       = atom->f;
  double *q        = atom->q;
  int    *type     = atom->type;
  int    *mask     = atom->mask;
  int     nlocal   = atom->nlocal;
  int     newton_pair = force->newton_pair;
  double  qqrd2e   = force->qqrd2e;

  double *clusterW = atom->dvector[index_clusterW];

  int inum         = list->inum;
  int *ilist       = list->ilist;
  int *numneigh    = list->numneigh;
  int **firstneigh = list->firstneigh;

  for (int ii = 0; ii < inum; ii++) {
    int i      = ilist[ii];
    int itype  = type[i];
    double qi  = q[i];
    double wi  = clusterW[i];

    int *jlist = firstneigh[i];
    int  jnum  = numneigh[i];

    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj];
      double factor_lj   = force->special_lj[sbmask(j)];
      double factor_coul = force->special_coul[sbmask(j)];
      j &= NEIGHMASK;

      double dx  = x[i][0] - x[j][0];
      double dy  = x[i][1] - x[j][1];
      double dz  = x[i][2] - x[j][2];
      double rsq = dx*dx + dy*dy + dz*dz;

      int jtype = type[j];
      if (rsq >= cutsq[itype][jtype]) continue;

      double wj    = clusterW[j];
      double scale = wi * wj;
      if (scale < 1.0e-10) continue;

      if (rsq == 0.0) continue;
      double r2inv = 1.0 / rsq;
      double fpair = 0.0;
      double ecoul = 0.0, evdwl = 0.0;

      // LJ
      if (lj1[itype][jtype] > 0.0) {
        double rsq_lj = rsq;
        if (capradsq[itype][jtype] > 0.0 && rsq < capradsq[itype][jtype])
          rsq_lj = capradsq[itype][jtype];
        double r2inv_lj = 1.0 / rsq_lj;
        double r6inv_lj = r2inv_lj * r2inv_lj * r2inv_lj;
        double forcelj  = r6inv_lj * (lj1[itype][jtype] * r6inv_lj - lj2[itype][jtype]);
        // F(r_cap) along r
        fpair += factor_lj * forcelj * sqrt(r2inv_lj * r2inv);
        if (eflag) evdwl = factor_lj * r6inv_lj *
                           (lj3[itype][jtype] * r6inv_lj - lj4[itype][jtype]);
      }

      // GRF Coulomb, capped
      if (qi != 0.0 && q[j] != 0.0) {
        bool in_cap = (capradsq[itype][jtype] > 0.0 && rsq < capradsq[itype][jtype]);
        double rsq_c   = in_cap ? capradsq[itype][jtype] : rsq;
        double r2inv_c = 1.0 / rsq_c;
        double rinv_c  = sqrt(r2inv_c);
        bool flip = in_cap && qi * q[j] < 0.0;
        double fcoul = factor_coul * qqrd2e * qi * q[j] *
                       (r2inv_c * rinv_c - 2.0 * C_rf * rc3inv[itype][jtype]);
        // attractive pairs inside cap become repulsive
        if (flip) fcoul = -fcoul;
        fpair += fcoul * sqrt(rsq_c * r2inv);
        if (eflag) {
          ecoul = factor_coul * qqrd2e * qi * q[j] *
                  (rinv_c + C_rf * rsq_c * rc3inv[itype][jtype] - crf_shift[itype][jtype]);
          if (flip) ecoul = -ecoul;
        }
      }

      fpair *= scale;

      f[i][0] += fpair * dx;
      f[i][1] += fpair * dy;
      f[i][2] += fpair * dz;
      if (newton_pair || j < nlocal) {
        f[j][0] -= fpair * dx;
        f[j][1] -= fpair * dy;
        f[j][2] -= fpair * dz;
      }

      if (evflag) ev_tally(i, j, nlocal, newton_pair,
                          scale * evdwl, scale * ecoul, fpair, dx, dy, dz);
    }
  }

  if (vflag_fdotr) virial_fdotr_compute();
}

/* ---------------------------------------------------------------------- */

double PairSpc::memory_usage()
{
  if (!allocated) return 0.0;
  int n = atom->ntypes + 1;
  return 11.0 * n * n * sizeof(double);
}
