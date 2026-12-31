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

#include "fix_swinger_obmd.h"

#include "atom.h"
#include "atom_vec.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "math_const.h"
#include "math_extra.h"
#include "memory.h"
#include "modify.h"
#include "molecule.h"
#include "random_park.h"
#include "update.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <set>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace MathConst;

static constexpr double FORCE_TINY = 1.0e-12;   // USHER: no direction below this force
static constexpr double USHER_TOL  = 1.0e-6;    // USHER: accept U < etarget + tol (descent converges onto etarget)
static constexpr int    SEED_MOD   = 900000000; // keeps reseeded RNG seed positive

/* ---------------------------------------------------------------------- */

// number of args before the "obmd" keyword
static int swinger_narg(int narg, char **arg)
{
  for (int i = 3; i < narg; i++)
    if (strcmp(arg[i], "obmd") == 0) return i;
  return narg;
}

/* ---------------------------------------------------------------------- */

FixSwingerObmd::FixSwingerObmd(LAMMPS *lmp, int narg, char **arg) :
    FixSwinger(lmp, swinger_narg(narg, arg), arg), idmol(nullptr), idshake(nullptr),
    onemol(nullptr), fixshake(nullptr), obmd_random(nullptr), coords(nullptr),
    imageflags(nullptr)
{
  int iarg = swinger_narg(narg, arg);
  if (iarg == narg) error->all(FLERR, "fix swinger/obmd requires the obmd keyword");
  iarg++;

  pxx = alpha = tau = nbuf = buffer = -1.0;
  gfac = 0.25;
  nfreq = 10;
  etarget = 0.0;
  ds0 = 1.0;
  nattempt = 40;
  maxattempt = 1;
  seed_obmd = 4321;
  rebundle_every = 150;
  tdsub = true;
  bool usher_set = false;

  while (iarg < narg) {
    auto need = [&](int n) {
      if (iarg + n >= narg) error->all(FLERR, "Illegal fix swinger/obmd {}", arg[iarg]);
    };
    if (strcmp(arg[iarg], "pxx") == 0) {
      need(1);
      pxx = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (pxx < 0.0) error->all(FLERR, "Fix swinger/obmd requires nonnegative pxx");
      iarg += 2;
    } else if (strcmp(arg[iarg], "wlblmp") == 0) {
      need(1);
      lb_id = arg[iarg + 1];
      iarg += 2;
    } else if (strcmp(arg[iarg], "alpha") == 0) {
      need(1); alpha = utils::numeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "tau") == 0) {
      need(1); tau = utils::numeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "nbuf") == 0) {
      need(1); nbuf = utils::numeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "buffer") == 0) {
      need(1); buffer = utils::numeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "gfac") == 0) {
      need(1); gfac = utils::numeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "nfreq") == 0) {
      need(1); nfreq = utils::inumeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "maxattempt") == 0) {
      need(1); maxattempt = utils::inumeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "seed") == 0) {
      need(1); seed_obmd = utils::inumeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "rebundle") == 0) {
      need(1); rebundle_every = utils::inumeric(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "tdsub") == 0) {
      need(1); tdsub = utils::logical(FLERR, arg[iarg+1], false, lmp); iarg += 2;
    } else if (strcmp(arg[iarg], "mol") == 0) {
      need(1); idmol = utils::strdup(arg[iarg+1]); iarg += 2;
    } else if (strcmp(arg[iarg], "shake") == 0) {
      need(1); idshake = utils::strdup(arg[iarg+1]); iarg += 2;
    } else if (strcmp(arg[iarg], "usher") == 0) {
      need(3);
      etarget  = utils::numeric(FLERR, arg[iarg+1], false, lmp);
      ds0      = utils::numeric(FLERR, arg[iarg+2], false, lmp);
      nattempt = utils::inumeric(FLERR, arg[iarg+3], false, lmp);
      usher_set = true;
      iarg += 4;
    } else {
      error->all(FLERR, "Unknown fix swinger/obmd keyword: {}", arg[iarg]);
    }
  }

  if ((pxx < 0.0) == lb_id.empty())
    error->all(FLERR, "Fix swinger/obmd requires either pxx or wlblmp");
  if (alpha <= 0.0 || tau <= 0.0 || nbuf <= 0.0 || buffer <= 0.0)
    error->all(FLERR, "fix swinger/obmd requires alpha, tau, nbuf, buffer > 0");
  if (gfac < 0.0 || gfac > 1.0) error->all(FLERR, "fix swinger/obmd requires 0 <= gfac <= 1");
  if (nfreq < 1 || maxattempt < 1 || nattempt < 1 || seed_obmd <= 0 || rebundle_every < 0)
    error->all(FLERR, "fix swinger/obmd: nfreq, maxattempt, nattempt, seed must be > 0");
  if (!idmol || !idshake) error->all(FLERR, "fix swinger/obmd requires mol and shake");
  if (!usher_set) error->all(FLERR, "fix swinger/obmd requires usher etarget ds0 nattempt");
  if (ds0 <= 0.0) error->all(FLERR, "fix swinger/obmd requires usher ds0 > 0");

  vector_flag = 1;
  size_vector = 5;
  global_freq = 1;
  extvector   = 0;

  force_reneighbor = 1;
  next_reneighbor  = update->ntimestep + 1;
  last_exchange    = update->ntimestep;
  last_rebundle    = update->ntimestep;
  impulse_pending  = false;
  for (auto &s : impulse) s[0] = s[1] = s[2] = 0.0;
  ninserted = ndeleted = nfailed = 0;
  nbuf_left = nbuf_right = 0;

  obmd_random = new RanPark(lmp, seed_obmd);
}

/* ---------------------------------------------------------------------- */

FixSwingerObmd::~FixSwingerObmd()
{
  delete[] idmol;
  delete[] idshake;
  delete obmd_random;
  memory->destroy(coords);
  memory->destroy(imageflags);
}

/* ---------------------------------------------------------------------- */

int FixSwingerObmd::setmask()
{
  return FixSwinger::setmask() | PRE_EXCHANGE;
}

/* ---------------------------------------------------------------------- */

void FixSwingerObmd::init()
{
  FixSwinger::init();

  // As in fix obmd, use the most recent stress until the next lattice update.
  pressure_left = pressure_right = &pxx;
  if (!lb_id.empty()) {
    auto *lb = modify->get_fix_by_id(lb_id);
    if (!lb || strcmp(lb->style, "wlblmp") != 0)
      error->all(FLERR, "Fix swinger/obmd requires fix wlblmp with ID {}", lb_id);
    int dim = 0;
    pressure_left = static_cast<double *>(lb->extract("pxxL_to_obmd", dim));
    pressure_right = static_cast<double *>(lb->extract("pxxR_to_obmd", dim));
    if (!pressure_left || !pressure_right)
      error->all(FLERR, "Cannot extract normal stresses from fix wlblmp");
  }

  if (domain->xperiodic || !domain->yperiodic || !domain->zperiodic)
    error->all(FLERR, "fix swinger/obmd requires boundary f p p");
  if (domain->triclinic) error->all(FLERR, "fix swinger/obmd requires an orthogonal box");
  if (atom->molecular != Atom::MOLECULAR)
    error->all(FLERR, "fix swinger/obmd requires a molecular atom style");
  if (2.0 * buffer >= domain->xprd) error->all(FLERR, "fix swinger/obmd buffers overlap");
  if (x_ATc - domain->boxlo[0] - buffer < x_CG || domain->boxhi[0] - buffer - x_ATc < x_CG)
    error->all(FLERR, "fix swinger/obmd buffers must lie beyond x_CG");

  int imol = atom->find_molecule(idmol);
  if (imol < 0) error->all(FLERR, "fix swinger/obmd molecule template {} not found", idmol);
  onemol = atom->molecules[imol];
  if (!onemol->xflag || !onemol->typeflag || !onemol->moleculeflag)
    error->all(FLERR, "fix swinger/obmd template needs Coords, Types, Molecules");
  if (onemol->nmolecules != nmap)
    error->all(FLERR, "fix swinger/obmd template must hold {} molecules", nmap);
  onemol->compute_mass();
  onemol->compute_com();

  fixshake = modify->get_fix_by_id(idshake);
  if (!fixshake) error->all(FLERR, "fix swinger/obmd shake fix {} not found", idshake);
  int tmp;
  if ((Molecule **) fixshake->extract("onemol", tmp) != &atom->molecules[imol])
    error->all(FLERR, "fix swinger/obmd and fix shake must use the same template");

  memory->destroy(coords);
  memory->destroy(imageflags);
  memory->create(coords, onemol->natoms, 3, "swinger/obmd:coords");
  memory->create(imageflags, onemol->natoms, "swinger/obmd:imageflags");

  // fresh but reproducible sequence per run segment
  obmd_random->reset(seed_obmd + (int) (update->ntimestep % SEED_MOD));
  next_reneighbor = update->ntimestep + nfreq;
  last_exchange   = update->ntimestep;
}

/* ---------------------------------------------------------------------- */

void FixSwingerObmd::setup_post_neighbor()
{
  rebundle_skip = false;
  last_rebundle = update->ntimestep;
  FixSwinger::post_neighbor();
}

/* ---------------------------------------------------------------------- */

void FixSwingerObmd::post_neighbor()
{
  rebundle_skip = (update->ntimestep - last_rebundle < rebundle_every);
  if (!rebundle_skip) last_rebundle = update->ntimestep;
  FixSwinger::post_neighbor();
  rebundle_skip = false;
}

/* ----------------------------------------------------------------------
   delete wall crossers (whole bundles), then insert bundles into buffers
------------------------------------------------------------------------- */

void FixSwingerObmd::pre_exchange()
{
  double dt_elapsed = (update->ntimestep - last_exchange) * update->dt;
  last_exchange = update->ntimestep;
  next_reneighbor = update->ntimestep + nfreq;

  delete_crossers();

  // bundles per buffer, from atom counts
  double **x = atom->x;
  int nlocal = atom->nlocal;
  double lo = domain->boxlo[0], hi = domain->boxhi[0];
  int cnt[2] = {0, 0}, cnt_all[2];
  for (int i = 0; i < nlocal; i++) {
    if (x[i][0] < lo + buffer) cnt[0]++;
    else if (x[i][0] > hi - buffer) cnt[1]++;
  }
  MPI_Allreduce(cnt, cnt_all, 2, MPI_INT, MPI_SUM, world);
  double per_bundle = (double) onemol->natoms;
  nbuf_left  = (int) std::lround(cnt_all[0] / per_bundle);
  nbuf_right = (int) std::lround(cnt_all[1] / per_bundle);

  int nins[2];
  nins[0] = -(int) std::lround((cnt_all[0] / per_bundle - alpha * nbuf) * dt_elapsed / tau);
  nins[1] = -(int) std::lround((cnt_all[1] / per_bundle - alpha * nbuf) * dt_elapsed / tau);
  if (nins[0] <= 0 && nins[1] <= 0) return;

  // ghosts are overwritten by new atoms; exchange/borders follow
  if (atom->map_style != Atom::MAP_NONE) atom->map_clear();
  atom->nghost = 0;
  atom->avec->clear_bonus();
  find_maxid();

  std::vector<std::array<double,3>> extra;
  int done = 0;
  for (int side = 0; side < 2; side++)
    if (nins[side] > 0) {
      int ok = insert_bundles(side, nins[side], extra);
      nfailed += nins[side] - ok;
      done += ok;
    }

  if (atom->map_style != Atom::MAP_NONE) {
    atom->map_init();
    atom->map_set();
  }
  ninserted += done;
}

/* ----------------------------------------------------------------------
   any atom outside [boxlo, boxhi) in x: delete its bundle (or free molecule)
------------------------------------------------------------------------- */

void FixSwingerObmd::delete_crossers()
{
  double **x = atom->x;
  double **v = atom->v;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  tagint *mol = atom->molecule;
  int nlocal = atom->nlocal;
  double lo = domain->boxlo[0], hi = domain->boxhi[0];
  double mid = 0.5 * (lo + hi);

  // key: bundle ID > 0, or -molecule ID for free molecules
  auto key = [&](int i) { return clusterID[i] != 0.0 ? clusterID[i] : -(double) mol[i]; };

  std::vector<double> mine;
  for (int i = 0; i < nlocal; i++)
    if ((mask[i] & groupbit) && (x[i][0] < lo || x[i][0] >= hi)) mine.push_back(key(i));
  std::sort(mine.begin(), mine.end());
  mine.erase(std::unique(mine.begin(), mine.end()), mine.end());

  int n = (int) mine.size();
  std::vector<int> counts(comm->nprocs), displs(comm->nprocs, 0);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, world);
  int total = 0;
  for (int p = 0; p < comm->nprocs; p++) {
    displs[p] = total;
    total += counts[p];
  }
  if (total == 0) return;
  std::vector<double> all(total);
  MPI_Allgatherv(mine.data(), n, MPI_DOUBLE, all.data(), counts.data(), displs.data(),
                 MPI_DOUBLE, world);
  std::set<double> doomed(all.begin(), all.end());
  ndeleted += (bigint) doomed.size();

  int ndel = 0;
  int ndeltopo[2] = {0, 0};
  AtomVec *avec = atom->avec;
  for (int i = nlocal - 1; i >= 0; i--) {
    if (!(mask[i] & groupbit) || !doomed.count(key(i))) continue;
    double mi = rmass ? rmass[i] : mass[type[i]];
    int side = (x[i][0] < mid) ? 0 : 1;
    for (int k = 0; k < 3; k++) impulse[side][k] += mi * v[i][k];

    if (atom->avec->bonds_allow) {
      if (force->newton_bond) ndeltopo[0] += atom->num_bond[i];
      else
        for (int j = 0; j < atom->num_bond[i]; j++)
          if (tag[i] < atom->bond_atom[i][j]) ndeltopo[0]++;
    }
    if (atom->avec->angles_allow) {
      if (force->newton_bond) ndeltopo[1] += atom->num_angle[i];
      else
        for (int j = 0; j < atom->num_angle[i]; j++)
          if (atom->angle_atom2[i][j] == tag[i]) ndeltopo[1]++;
    }

    avec->copy(atom->nlocal - 1, i, 1);
    atom->nlocal--;
    ndel++;
  }
  impulse_pending = true;

  int ndel_all, topo_all[2];
  MPI_Allreduce(&ndel, &ndel_all, 1, MPI_INT, MPI_SUM, world);
  MPI_Allreduce(ndeltopo, topo_all, 2, MPI_INT, MPI_SUM, world);
  atom->natoms -= ndel_all;
  atom->nbonds -= topo_all[0];
  atom->nangles -= topo_all[1];

  // deleted bundles drop out of USHER neighbors
  for (double d : doomed) {
    auto it = bundle_index.find((tagint) d);
    if (d > 0.0 && it != bundle_index.end()) bundle_mass[it->second] = 0.0;
  }

  atom->nghost = 0;
  if (atom->map_style != Atom::MAP_NONE) {
    atom->map_init();
    atom->map_set();
  }
}

/* ----------------------------------------------------------------------
   insert up to ninsert bundles into buffer side (0 left, 1 right); same draws on all ranks
------------------------------------------------------------------------- */

int FixSwingerObmd::insert_bundles(int side, int ninsert,
                                   std::vector<std::array<double,3>> &extra)
{
  double lo = domain->boxlo[0], hi = domain->boxhi[0];
  double xmin = (side == 0) ? lo : hi - buffer;
  double xmax = (side == 0) ? lo + buffer : hi;
  int natom = onemol->natoms;
  double *sublo = domain->sublo, *subhi = domain->subhi;
  const imageint image_zero =
      ((imageint) IMGMAX << IMG2BITS) | ((imageint) IMGMAX << IMGBITS) | IMGMAX;

  int ndone = 0;
  for (int n = 0; n < ninsert; n++) {
    bool ok = false;
    double c[3], quat[4];

    for (int attempt = 0; attempt < maxattempt && !ok; attempt++) {
      c[0] = xmin + obmd_random->uniform() * (xmax - xmin);
      c[1] = domain->boxlo[1] + obmd_random->uniform() * domain->yprd;
      c[2] = domain->boxlo[2] + obmd_random->uniform() * domain->zprd;

      // uniform random rotation
      double u1 = obmd_random->uniform(), u2 = obmd_random->uniform();
      double u3 = obmd_random->uniform();
      quat[0] = sqrt(1.0 - u1) * sin(MY_2PI * u2);
      quat[1] = sqrt(1.0 - u1) * cos(MY_2PI * u2);
      quat[2] = sqrt(u1) * sin(MY_2PI * u3);
      quat[3] = sqrt(u1) * cos(MY_2PI * u3);

      // USHER: steepest descent of BCG-BCG energy down to etarget
      for (int it = 0; it < nattempt; it++) {
        double fc[3];
        double U = usher_energy(c, extra, fc);
        if (U < etarget + USHER_TOL) { ok = true; break; }
        double fmag = sqrt(fc[0]*fc[0] + fc[1]*fc[1] + fc[2]*fc[2]);
        if (fmag < FORCE_TINY) break;
        double ds = std::min((U - etarget) / fmag, ds0);
        for (int k = 0; k < 3; k++) c[k] += fc[k] / fmag * ds;
        domain->remap(c);
        if (c[0] < xmin || c[0] > xmax) break;
      }
      if (!ok) continue;

      double rotmat[3][3];
      MathExtra::quat_to_mat(quat, rotmat);
      for (int m = 0; m < natom; m++) {
        MathExtra::matvec(rotmat, onemol->dxcom[m], coords[m]);
        for (int k = 0; k < 3; k++) coords[m][k] += c[k];
        if (coords[m][0] < lo || coords[m][0] >= hi) ok = false;
        imageflags[m] = image_zero;
        domain->remap(coords[m], imageflags[m]);
      }
    }
    if (!ok) continue;

    // create atoms owned by this rank
    int nlocalprev = atom->nlocal;
    double zero[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < natom; m++) {
      const double *p = coords[m];
      if (p[0] < sublo[0] || p[0] >= subhi[0] || p[1] < sublo[1] || p[1] >= subhi[1] ||
          p[2] < sublo[2] || p[2] >= subhi[2])
        continue;
      atom->avec->create_atom(onemol->type[m], coords[m]);
      int i = atom->nlocal - 1;
      atom->tag[i] = maxtag_all + m + 1;
      atom->molecule[i] = maxmol_all + onemol->molecule[m];
      atom->mask[i] = 1 | groupbit;
      atom->image[i] = imageflags[m];
      atom->v[i][0] = atom->v[i][1] = atom->v[i][2] = 0.0;
      if (onemol->qflag && atom->q_flag) atom->q[i] = onemol->q[m];
      atom->add_molecule_atom(onemol, m, i, maxtag_all);
      modify->create_attribute(i);
      clusterID[i] = next_cid;
    }
    fixshake->set_molecule(nlocalprev, maxtag_all, 0, c, zero, quat);

    int mine = atom->nlocal - nlocalprev, placed;
    MPI_Allreduce(&mine, &placed, 1, MPI_INT, MPI_SUM, world);
    if (placed != natom) error->all(FLERR, "fix swinger/obmd placed {} of {} atoms", placed, natom);

    atom->natoms += natom;
    atom->nbonds += onemol->nbonds;
    atom->nangles += onemol->nangles;
    maxtag_all += natom;
    maxmol_all += onemol->nmolecules;
    next_cid += 1.0;
    extra.push_back({c[0], c[1], c[2]});
    ndone++;
  }
  return ndone;
}

/* ----------------------------------------------------------------------
   BCG-BCG conservative energy of a bundle at CoM c, and force on it
------------------------------------------------------------------------- */

double FixSwingerObmd::usher_energy(const double *c,
                                    const std::vector<std::array<double,3>> &extra,
                                    double *fc) const
{
  double U = 0.0;
  fc[0] = fc[1] = fc[2] = 0.0;
  double rc2 = rc_dpd * rc_dpd;

  auto pair = [&](const double *o) {
    double d[3] = {c[0] - o[0], c[1] - o[1], c[2] - o[2]};
    domain->minimum_image(FLERR, d[0], d[1], d[2]);
    double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    if (r2 >= rc2) return;
    double r = sqrt(r2);
    double s = 1.0 - r / rc_dpd;
    U += 0.5 * a_dpd * rc_dpd * s * s;
    if (r > 0.0) for (int k = 0; k < 3; k++) fc[k] += a_dpd * s * d[k] / r;
  };

  for (int k = 0; k < (int) bundle_ids.size(); k++)
    if (bundle_mass[k] > 0.0) pair(bundle_pos[k].data());
  for (auto &e : extra) pair(e.data());
  return U;
}

/* ----------------------------------------------------------------------
   smooth buffer weight: 1 near the wall, cos ramp over gfac*buffer, 0 in ROI
------------------------------------------------------------------------- */

double FixSwingerObmd::gweight(double d) const
{
  if (d >= buffer) return 0.0;
  double flat = (1.0 - gfac) * buffer;
  if (d <= flat) return 1.0;
  return 0.5 * (1.0 + cos(MY_PI * (d - flat) / (gfac * buffer)));
}

/* ----------------------------------------------------------------------
   distribute total force ftot over atoms of buffer side by mass * weight
------------------------------------------------------------------------- */

void FixSwingerObmd::buffer_force(int side, const double *ftot)
{
  double **x = atom->x;
  double **f = atom->f;
  double *mass = atom->mass;
  double *rmass = atom->rmass;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  double lo = domain->boxlo[0], hi = domain->boxhi[0];

  auto wall_dist = [&](int i) { return side == 0 ? x[i][0] - lo : hi - x[i][0]; };

  double gsum = 0.0, gsum_all;
  for (int i = 0; i < nlocal; i++) {
    double g = gweight(wall_dist(i));
    if (g > 0.0) gsum += g * (rmass ? rmass[i] : mass[type[i]]);
  }
  MPI_Allreduce(&gsum, &gsum_all, 1, MPI_DOUBLE, MPI_SUM, world);
  if (gsum_all <= 0.0) return;

  for (int i = 0; i < nlocal; i++) {
    double g = gweight(wall_dist(i));
    if (g <= 0.0) continue;
    double s = g * (rmass ? rmass[i] : mass[type[i]]) / gsum_all;
    for (int k = 0; k < 3; k++) f[i][k] += s * ftot[k];
  }
}

/* ---------------------------------------------------------------------- */

void FixSwingerObmd::post_force(int vflag)
{
  FixSwinger::post_force(vflag);

  double area = domain->yprd * domain->zprd;
  double dt = update->dt;
  double fl[3] = {*pressure_left * area, 0.0, 0.0};
  double fr[3] = {-*pressure_right * area, 0.0, 0.0};

  // momentum of deleted atoms returned once, summed over ranks
  if (impulse_pending) {
    double all[2][3];
    MPI_Allreduce(&impulse[0][0], &all[0][0], 6, MPI_DOUBLE, MPI_SUM, world);
    for (int k = 0; k < 3; k++) {
      fl[k] += all[0][k] / dt;
      fr[k] += all[1][k] / dt;
    }
    for (auto &s : impulse) s[0] = s[1] = s[2] = 0.0;
    impulse_pending = false;
  }

  // cancel total TD force, half on each buffer (mean ~0 by symmetry; bundle data global)
  if (tdsub && !td_x.empty()) {
    double ftd = 0.0;
    for (int k = 0; k < (int) bundle_ids.size(); k++) {
      if (bundle_mass[k] == 0.0) continue;
      double com_x = bundle_pos[k][0];
      double F_TD = interp_td(fabs(com_x - x_ATc));
      ftd += (com_x > x_ATc) ? F_TD : -F_TD;
    }
    fl[0] -= 0.5 * ftd;
    fr[0] -= 0.5 * ftd;
  }

  buffer_force(0, fl);
  buffer_force(1, fr);
}

/* ---------------------------------------------------------------------- */

void FixSwingerObmd::find_maxid()
{
  tagint *tag = atom->tag;
  tagint *mol = atom->molecule;
  int nlocal = atom->nlocal;
  tagint mt = 0, mm = 0;
  for (int i = 0; i < nlocal; i++) {
    mt = MAX(mt, tag[i]);
    mm = MAX(mm, mol[i]);
  }
  MPI_Allreduce(&mt, &maxtag_all, 1, MPI_LMP_TAGINT, MPI_MAX, world);
  MPI_Allreduce(&mm, &maxmol_all, 1, MPI_LMP_TAGINT, MPI_MAX, world);
}

/* ---------------------------------------------------------------------- */

double FixSwingerObmd::compute_vector(int n)
{
  if (n == 0) return (double) ninserted;
  if (n == 1) return (double) ndeleted;
  if (n == 2) return (double) nbuf_left;
  if (n == 3) return (double) nbuf_right;
  return (double) nfailed;
}
