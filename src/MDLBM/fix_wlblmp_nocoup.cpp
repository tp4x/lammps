// clang-format off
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

/* ----------------------------------------------------------------------
   Contributing authors: Petra Papež, Tilen Potisk
------------------------------------------------------------------------- */

#include "fix_wlblmp_nocoup.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "respa.h"
#include "update.h"
#include "domain.h"
#include "modify.h"
#include "compute.h"
#include "region_block.h"
#include "tests_common_lb.hpp"
#ifdef MULTIXSCALE_CUDA_BRIDGE
#include <walberla_bridge/lattice_boltzmann/lb_walberla_init.hpp>
#include <cstdlib>
#endif
#include <walberla_bridge/LatticeWalberla.hpp>
#include <walberla_bridge/lattice_boltzmann/LBWalberlaBase.hpp>
#include <walberla_bridge/lattice_boltzmann/lb_walberla_init.hpp>
#include <walberla_bridge/VTKHandle.hpp>
#include "core/DataTypes.h"
#include "blockforest/loadbalancing/Cartesian.h"
#include "stencil/D3Q19.h"
#include "stencil/Directions.h"
#include <cmath>
#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>
#include <fstream>
#include "comm.h"

using Utils::hadamard_product;

using namespace LAMMPS_NS;
using namespace FixConst;

using Utils::Vector3d;
using Utils::Vector3i;

static Vector3i mpi_shape;

// constructor 
FixWlblmpNoCoup::FixWlblmpNoCoup(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg < 17) error->all(FLERR,"Illegal fix wlblmp command: not enough arguments for interface and md blocks");

  nevery = utils::inumeric(FLERR,arg[3],false,lmp);
  lbm_kbt = utils::numeric(FLERR,arg[4],false,lmp);
  lbm_viscosity = utils::numeric(FLERR,arg[5],false,lmp);
  lbm_density = utils::numeric(FLERR,arg[6],false,lmp);
  lbm_seed = utils::inumeric(FLERR,arg[7],false,lmp);
  dx = utils::numeric(FLERR,arg[8],false,lmp);
  
  // Initial OBMD target stresses before the first WLBLMP coupling update.
  pxxL_to_obmd = 0.0;
  pxxR_to_obmd = 0.0;

  pxyL_to_obmd = 0.0;
  pxyR_to_obmd = 0.0;

  pxzL_to_obmd = 0.0;
  pxzR_to_obmd = 0.0;


  parse_blocks(narg - 9, &arg[9]);
  if (nevery <= 0 || !std::isfinite(dx) || dx <= 0.0 ||
      !std::isfinite(lbm_density) || lbm_density <= 0.0 ||
      !std::isfinite(rho_md_ref) || rho_md_ref <= 0.0)
    error->all(FLERR, "Fix wlblmp requires positive finite density, spacing and coupling interval");
  pxxL_to_obmd = pxxR_to_obmd = (rho_md_ref / 3.0) *
      std::pow(dx / (nevery * update->dt), 2.0);

  double lx = domain->boxhi[0] - domain->boxlo[0];
  double ly = domain->boxhi[1] - domain->boxlo[1];
  double lz = domain->boxhi[2] - domain->boxlo[2];

  auto rounded_cells = [&](double L, const char *name) -> int {
  const double n_real = L / dx;
  const long n_round = std::lround(n_real);

  if (std::abs(n_real - static_cast<double>(n_round)) > 1e-10) {
    if (comm->me == 0) {
      std::cerr << "fix wlblmp: " << name
                << " is not an integer number of LBM cells. "
                << "L/dx = " << n_real << std::endl;
    }
    error->all(FLERR, "Simulation box is not aligned with LBM lattice");
  }

  return static_cast<int>(n_round);
  };

  int gx = rounded_cells(lx, "Lx");
  int gy = rounded_cells(ly, "Ly");
  int gz = rounded_cells(lz, "Lz");

  params.grid_dimensions = Vector3i{gx, gy, gz};
  params.box_dimensions = Vector3d{lx, ly, lz};

  // Store cell indices for interface and md regions

if (!leftinterface_reg->bboxflag)
  error->all(FLERR, "fix wlblmp requires leftinterface to have a bounding box");
if (!rightinterface_reg->bboxflag)
  error->all(FLERR, "fix wlblmp requires rightinterface to have a bounding box");
if (!leftMDS_reg->bboxflag)
  error->all(FLERR, "fix wlblmp requires leftMDS to have a bounding box");
if (!rightMDS_reg->bboxflag)
  error->all(FLERR, "fix wlblmp requires rightMDS to have a bounding box");

  // Interface regions: for LBM stress exchange
intL_lo = pos_to_cell(Vector3d{
    leftinterface_reg->extent_xlo,
    leftinterface_reg->extent_ylo,
    leftinterface_reg->extent_zlo});
intL_hi = pos_to_cell_hi(Vector3d{
    leftinterface_reg->extent_xhi,
    leftinterface_reg->extent_yhi,
    leftinterface_reg->extent_zhi});

intR_lo = pos_to_cell(Vector3d{
    rightinterface_reg->extent_xlo,
    rightinterface_reg->extent_ylo,
    rightinterface_reg->extent_zlo});
intR_hi = pos_to_cell_hi(Vector3d{
    rightinterface_reg->extent_xhi,
    rightinterface_reg->extent_yhi,
    rightinterface_reg->extent_zhi});

CSL_lo = Vector3i{intL_lo[0] - 1, intL_lo[1], intL_lo[2]};
CSL_hi = Vector3i{intL_hi[0] - 1, intL_hi[1], intL_hi[2]};

CSR_lo = Vector3i{intR_lo[0] + 1, intR_lo[1], intR_lo[2]};
CSR_hi = Vector3i{intR_hi[0] + 1, intR_hi[1], intR_hi[2]};

if (CSL_lo[0] < 0)
  error->all(FLERR, "Left CS plane is outside LBM domain");

if (CSR_hi[0] > params.grid_dimensions[0])
  error->all(FLERR, "Right CS plane is outside LBM domain");

// MDS regions: for MD stress sampling
mdL_lo = pos_to_cell(Vector3d{
    leftMDS_reg->extent_xlo,
    leftMDS_reg->extent_ylo,
    leftMDS_reg->extent_zlo});
mdL_hi = pos_to_cell_hi(Vector3d{
    leftMDS_reg->extent_xhi,
    leftMDS_reg->extent_yhi,
    leftMDS_reg->extent_zhi});

mdR_lo = pos_to_cell(Vector3d{
    rightMDS_reg->extent_xlo,
    rightMDS_reg->extent_ylo,
    rightMDS_reg->extent_zlo});
mdR_hi = pos_to_cell_hi(Vector3d{
    rightMDS_reg->extent_xhi,
    rightMDS_reg->extent_yhi,
    rightMDS_reg->extent_zhi});
 
  params.seed = lbm_seed;
  params.kT = lbm_kbt;
  params.viscosity = lbm_viscosity;
  params.density = lbm_density;

  int pgrid[3];
  int ***gtp;
  
  // comm->procgrid[0] no. of proc in x direction
  pgrid[0] = comm->procgrid[0];
  pgrid[1] = comm->procgrid[1];
  pgrid[2] = comm->procgrid[2];
  gtp = comm->grid2proc;


  int px = pgrid[0];
  int py = pgrid[1];
  int pz = pgrid[2];
  
  static std::vector<walberla::uint_t> processIdMap;
  processIdMap.resize(px * py * pz);

  for (int z = 0; z < pz; ++z) {
      for (int y = 0; y < py; ++y) {
          for (int x = 0; x < px; ++x) {
              int lammps_rank = gtp[x][y][z];  // LAMMPS grid uses [x][y][z]
              int index = z * px * py + y * px + x;  // waLBerla uses [z][y][x] flattened
              processIdMap[index] = static_cast<int>(lammps_rank);
          }
      }
  }

  
  walberla::mpi_init(); // will be defined once when fix is called // potential other location in "main.cpp" of lammps?

  mpi_shape[0] = px;
  mpi_shape[1] = py;
  mpi_shape[2] = pz;
  
  params.lattice = std::make_shared<LatticeWalberla>(params.grid_dimensions, mpi_shape, mpi_shape, 2u, &processIdMap);  
  
  if (gpu_backend && (flow_mode != "EQ" || vtk_output ||
                      std::getenv("MULTIXSCALE_SLIT_Y") ||
                      std::getenv("MULTIXSCALE_POST_STREAM")))
    error->all(FLERR, "Fix wlblmp backend gpu requires default EQ with vtk no");
#ifndef MULTIXSCALE_CUDA_BRIDGE
  if (gpu_backend)
    error->all(FLERR, "Fix wlblmp backend gpu requires a CUDA waLBerla build");
#endif
  gen = thermalized_lbs();
  #ifdef MULTIXSCALE_CUDA_BRIDGE
  if (gpu_backend) {
    set_device_id_per_rank();
    lb = new_lb_walberla_gpu(params.lattice, params.viscosity, params.density, false);
    lb->set_collision_model(params.kT, params.seed);
    lb->ghost_communication();
    if (comm->me == 0) utils::logmesg(lmp, "waLBerla CUDA backend selected\n");
  } else
#endif
  {
    lb = gen[0](params);
  }

  lb->set_flow_mode(flow_mode);
  const double lb_time = nevery * update->dt;
  const double amplitude_lbu = flow_mode == "US" ? (us_configured ? us_amplitude_md * lb_time / dx : 0.05) : 0.0;
  const double frequency_lbu = flow_mode == "US" ? (us_configured ? us_frequency_md * lb_time : 1.0 / 24.0) : 0.0;
  const double shear_lbu = flow_mode == "shear" ? (shear_configured ? shear_velocity_md * lb_time / dx : 0.04) : 0.0;
  if (frequency_lbu >= 0.5)
    error->all(FLERR, "Ultrasound frequency must be below the LB Nyquist frequency");
  lb->set_flow_parameters(amplitude_lbu, frequency_lbu, shear_lbu);
  if (comm->me == 0)
    std::cout << "WLBLMP units: LB_dt=" << lb_time << " rho_MD=" << rho_md_ref
              << " reference_pressure_MD=" << pxxL_to_obmd
              << " US_velocity_LB=" << amplitude_lbu << " US_frequency_LB=" << frequency_lbu
              << " shear_velocity_LB=" << shear_lbu << std::endl;

  if (comm->me == 0)
    std::cout << "WLBLMP flow mode = "
              << flow_mode << std::endl;

if (vtk_output) {
std::unordered_map<std::string, double> const velocity_units = {
    {"velocity", 1.0}
};

auto const velocity_flag =
    static_cast<std::underlying_type_t<OutputVTK>>(OutputVTK::velocity_vector);

lb->create_vtk(
    0u,
    0u,
    velocity_flag,
    velocity_units,
    "velocity",
    "vtk_out",
    "step");

std::unordered_map<std::string, double> const density_units = {
    {"density", 1.0}
};

auto const density_flag =
    static_cast<std::underlying_type_t<OutputVTK>>(OutputVTK::density);

lb->create_vtk(
    0u,
    0u,
    density_flag,
    density_units,
    "density",
    "vtk_out",
    "step");
}

  
  dynamic_group_allow = 1;
  time_integrate = 0;
  
  lb->ghost_communication();  
}

int FixWlblmpNoCoup::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= END_OF_STEP;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixWlblmpNoCoup::init()
{
  if (comm->me == 0) {
    auto blocks = params.lattice->get_blocks();
    std::cout << "Number of blocks: " << blocks->size() << "\n";

    int id = 0;
    for (auto const &b : *blocks) {
      auto lo = params.lattice->get_block_corner(b, true);
      auto hi = params.lattice->get_block_corner(b, false);

      std::cout << "Block " << id++
                << " lo=(" << lo[0] << "," << lo[1] << "," << lo[2] << ")"
                << " hi=(" << hi[0] << "," << hi[1] << "," << hi[2] << ")"
                << "\n";
    }

    // Physical region extents read from LAMMPS
    // CS_region = control surface (where LBM stress is measured)
    std::cout << "left interface region extent: ["
              << leftinterface_reg->extent_xlo << "," << leftinterface_reg->extent_xhi << "] x ["
              << leftinterface_reg->extent_ylo << "," << leftinterface_reg->extent_yhi << "] x ["
              << leftinterface_reg->extent_zlo << "," << leftinterface_reg->extent_zhi << "]\n";

    std::cout << "right interface region extent: ["
              << rightinterface_reg->extent_xlo << "," << rightinterface_reg->extent_xhi << "] x ["
              << rightinterface_reg->extent_ylo << "," << rightinterface_reg->extent_yhi << "] x ["
              << rightinterface_reg->extent_zlo << "," << rightinterface_reg->extent_zhi << "]\n";

    std::cout << "leftMDS extent: ["
              << leftMDS_reg->extent_xlo << "," << leftMDS_reg->extent_xhi << "] x ["
              << leftMDS_reg->extent_ylo << "," << leftMDS_reg->extent_yhi << "] x ["
              << leftMDS_reg->extent_zlo << "," << leftMDS_reg->extent_zhi << "]\n";

    std::cout << "rightMDS extent: ["
              << rightMDS_reg->extent_xlo << "," << rightMDS_reg->extent_xhi << "] x ["
              << rightMDS_reg->extent_ylo << "," << rightMDS_reg->extent_yhi << "] x ["
              << rightMDS_reg->extent_zlo << "," << rightMDS_reg->extent_zhi << "]\n";

    // Cell bounds: CS cells (LBM stress measurement) and interface cells (apply / MD-LBM coupling)
    std::cout << "left interface cells from input leftI: lo=("
              << intL_lo[0] << "," << intL_lo[1] << "," << intL_lo[2]
              << ") hi=("
              << intL_hi[0] << "," << intL_hi[1] << "," << intL_hi[2] << ")\n";

    std::cout << "right interface cells from input rightI: lo=("
              << intR_lo[0] << "," << intR_lo[1] << "," << intR_lo[2]
              << ") hi=("
              << intR_hi[0] << "," << intR_hi[1] << "," << intR_hi[2] << ")\n";

    std::cout << "left CS cells derived from interface: lo=("
              << CSL_lo[0] << "," << CSL_lo[1] << "," << CSL_lo[2]
              << ") hi=("
              << CSL_hi[0] << "," << CSL_hi[1] << "," << CSL_hi[2] << ")\n";

    std::cout << "right CS cells derived from interface: lo=("
              << CSR_lo[0] << "," << CSR_lo[1] << "," << CSR_lo[2]
              << ") hi=("
              << CSR_hi[0] << "," << CSR_hi[1] << "," << CSR_hi[2] << ")\n";

    std::cout << "leftMDS cells: lo=("
              << mdL_lo[0] << "," << mdL_lo[1] << "," << mdL_lo[2]
              << ") hi=("
              << mdL_hi[0] << "," << mdL_hi[1] << "," << mdL_hi[2] << ")\n";

    std::cout << "rightMDS cells: lo=("
              << mdR_lo[0] << "," << mdR_lo[1] << "," << mdR_lo[2]
              << ") hi=("
              << mdR_hi[0] << "," << mdR_hi[1] << "," << mdR_hi[2] << ")\n";

    // Cell counts
    const int nCSL   = (CSL_hi[0]        - CSL_lo[0])        * (CSL_hi[1]        - CSL_lo[1])        * (CSL_hi[2]        - CSL_lo[2]);
    const int nCSR   = (CSR_hi[0]        - CSR_lo[0])        * (CSR_hi[1]        - CSR_lo[1])        * (CSR_hi[2]        - CSR_lo[2]);
    const int nIntL  = (intL_hi[0] - intL_lo[0]) * (intL_hi[1] - intL_lo[1]) * (intL_hi[2] - intL_lo[2]);
    const int nIntR  = (intR_hi[0] - intR_lo[0]) * (intR_hi[1] - intR_lo[1]) * (intR_hi[2] - intR_lo[2]);
    const int nMdL   = (mdL_hi[0]         - mdL_lo[0])         * (mdL_hi[1]         - mdL_lo[1])         * (mdL_hi[2]         - mdL_lo[2]);
    const int nMdR   = (mdR_hi[0]         - mdR_lo[0])         * (mdR_hi[1]         - mdR_lo[1])         * (mdR_hi[2]         - mdR_lo[2]);

    std::cout << "nCells left CS_cells  = " << nCSL  << "\n";
    std::cout << "nCells right CS_cells = " << nCSR  << "\n";
    std::cout << "nCells left interface (apply)  = " << nIntL << "\n";
    std::cout << "nCells right interface (apply) = " << nIntR << "\n";
    std::cout << "nCells leftMDS  = " << nMdL << "\n";
    std::cout << "nCells rightMDS = " << nMdR << "\n";
  }
}

void FixWlblmpNoCoup::setup(int /*vflag*/)
{
  // This reference does not consume MD moments. Other fixes/outputs schedule
  // their own computes; no per-atom virial tally is needed for LB updates.
}

void FixWlblmpNoCoup::end_of_step() {}

void FixWlblmpNoCoup::output()
{
  output_lbm_x_profile();
}


void FixWlblmpNoCoup::post_force(int vflag)
{
  lb->ghost_communication();

  const bigint step = update->ntimestep;

  const bool write_vtk = vtk_output && (
      (step == 0) ||
      (step <= 20 * nevery && step % nevery == 0) ||
      (step >  20 * nevery && step % (50 * nevery) == 0));

  if (step % (nevery) == 0)
  {
  lb->ghost_communication();
  

  lb->integrate();


  lb->ghost_communication();
  }
  
  if (write_vtk) {
    lb->ghost_communication();

    lb->write_vtk("vtk_out/velocity");
    lb->write_vtk("vtk_out/density");
  } 


if (update->ntimestep % nevery == 0) {
  output();
}
}


void FixWlblmpNoCoup::parse_blocks(int narg, char **arg)
{
  int iarg = 0;

  while (iarg < narg) {
    if (strcmp(arg[iarg], "leftI") == 0) {
      if (iarg + 1 >= narg)
        error->all(FLERR, "Illegal leftinterface specification in fix wlblmp");

      leftinterface_reg = domain->get_region_by_id(arg[iarg + 1]);
      if (!leftinterface_reg)
        error->all(FLERR, "Region ID for leftinterface does not exist");

      iarg += 2;
    }
    else if (strcmp(arg[iarg], "rightI") == 0) {
      if (iarg + 1 >= narg)
        error->all(FLERR, "Illegal rightinterface specification in fix wlblmp");

      rightinterface_reg = domain->get_region_by_id(arg[iarg + 1]);
      if (!rightinterface_reg)
        error->all(FLERR, "Region ID for rightinterface does not exist");

      iarg += 2;
    }
    else if (strcmp(arg[iarg], "leftMDS") == 0) {
      if (iarg + 1 >= narg)
        error->all(FLERR, "Illegal leftMDS specification in fix wlblmp");

      leftMDS_reg = domain->get_region_by_id(arg[iarg + 1]);
      if (!leftMDS_reg)
        error->all(FLERR, "Region ID for leftMDS does not exist");

      iarg += 2;
    }
    else if (strcmp(arg[iarg], "rightMDS") == 0) {
    if (iarg + 1 >= narg)
        error->all(FLERR, "Illegal rightMDS specification in fix wlblmp");

    rightMDS_reg = domain->get_region_by_id(arg[iarg + 1]);

    if (!rightMDS_reg)
        error->all(FLERR, "Region ID for rightMDS does not exist");

    iarg += 2;
}

else if (strcmp(arg[iarg], "backend") == 0) {
    if (iarg + 1 >= narg ||
        (strcmp(arg[iarg + 1], "cpu") != 0 && strcmp(arg[iarg + 1], "gpu") != 0))
      error->all(FLERR, "Fix wlblmp backend must be cpu or gpu");
    gpu_backend = strcmp(arg[iarg + 1], "gpu") == 0;
    iarg += 2;
}
else if (strcmp(arg[iarg], "rho_md") == 0) {
    if (iarg + 1 >= narg) error->all(FLERR, "Missing rho_md value");
    rho_md_ref = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    iarg += 2;
}
else if (strcmp(arg[iarg], "ultrasound") == 0) {
    if (iarg + 2 >= narg) error->all(FLERR, "ultrasound requires velocity amplitude and frequency in MD units");
    us_amplitude_md = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    us_frequency_md = utils::numeric(FLERR, arg[iarg + 2], false, lmp);
    if (!std::isfinite(us_amplitude_md) || us_amplitude_md < 0.0 ||
        !std::isfinite(us_frequency_md) || us_frequency_md < 0.0)
      error->all(FLERR, "Ultrasound amplitude and frequency must be finite and nonnegative");
    us_configured = true;
    iarg += 3;
}
else if (strcmp(arg[iarg], "shear_velocity") == 0) {
    if (iarg + 1 >= narg) error->all(FLERR, "Missing shear_velocity in MD units");
    shear_velocity_md = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (!std::isfinite(shear_velocity_md)) error->all(FLERR, "Shear velocity must be finite");
    shear_configured = true;
    iarg += 2;
}
else if (strcmp(arg[iarg], "mode") == 0) {

    if (iarg + 1 >= narg)
        error->all(FLERR, "Missing mode value in fix wlblmp");

    if (!flow_mode.empty())
        error->all(FLERR, "Specify exactly one flow mode; repeated mode keywords are not allowed");
    flow_mode = arg[iarg + 1];

    if (flow_mode != "shear" &&
        flow_mode != "US" &&
        flow_mode != "EQ")
        error->all(
            FLERR,
            "Fix wlblmp mode must be 'shear', 'US', or 'EQ'"
        );

    iarg += 2;
}

else if (strcmp(arg[iarg], "vtk") == 0) {
    if (iarg + 1 >= narg)
        error->all(FLERR, "Missing vtk value in fix wlblmp/nocoup (use yes or no)");

    if (strcmp(arg[iarg + 1], "yes") == 0) vtk_output = true;
    else if (strcmp(arg[iarg + 1], "no") == 0) vtk_output = false;
    else error->all(FLERR, "Fix wlblmp/nocoup vtk must be yes or no");

    iarg += 2;
}

else {
    error->all(FLERR, "Unknown keyword in fix wlblmp");
}
  }

  if (us_configured && flow_mode != "US")
    error->all(FLERR, "ultrasound parameters require mode US; flow modes cannot be combined");
  if (shear_configured && flow_mode != "shear")
    error->all(FLERR, "shear_velocity requires mode shear; flow modes cannot be combined");
  if (!leftinterface_reg || !rightinterface_reg || !leftMDS_reg || !rightMDS_reg)
    error->all(FLERR, "Fix wlblmp requires leftinterface, rightinterface, leftMDS, and rightMDS regions");
    if (flow_mode.empty())
    error->all(
        FLERR,
        "Fix wlblmp requires exactly one mode: shear, US, or EQ"
    );
}

Utils::Vector3i FixWlblmpNoCoup::pos_to_cell(const Utils::Vector3d &pos) const
{
  return Utils::Vector3i{
      coord_to_cell_lo(pos[0], 0),
      coord_to_cell_lo(pos[1], 1),
      coord_to_cell_lo(pos[2], 2)};
}

Utils::Vector3i FixWlblmpNoCoup::pos_to_cell_hi(const Utils::Vector3d &pos) const
{
  return Utils::Vector3i{
      coord_to_cell_hi(pos[0], 0),
      coord_to_cell_hi(pos[1], 1),
      coord_to_cell_hi(pos[2], 2)};
}

int FixWlblmpNoCoup::coord_to_cell_lo(double x, int dim) const
{
  const double s = (x - domain->boxlo[dim]) / dx;
  const double r = std::round(s);

  int idx;
  if (std::abs(s - r) < 1e-10)
    idx = static_cast<int>(r);
  else
    idx = static_cast<int>(std::floor(s));

  return std::max(0, std::min(idx, params.grid_dimensions[dim]));
}

int FixWlblmpNoCoup::coord_to_cell_hi(double x, int dim) const
{
  const double s = (x - domain->boxlo[dim]) / dx;
  const double r = std::round(s);

  int idx;
  if (std::abs(s - r) < 1e-10)
    idx = static_cast<int>(r);
  else
    idx = static_cast<int>(std::ceil(s));

  return std::max(0, std::min(idx, params.grid_dimensions[dim]));
}

// Calculates compute stress/atom for each atom in the thin md region, sums it up and divide by the whole volume of the slab. 
// Returns a vector of 6 components in Voigt order: [xx yy zz xy xz yz]

std::vector<double> FixWlblmpNoCoup::compute_md_stress_region(
    const double xlo_region, const double xhi_region,
    const double ylo_region, const double yhi_region,
    const double zlo_region, const double zhi_region)
{
  
  if (xhi_region <= xlo_region || yhi_region <= ylo_region || zhi_region <= zlo_region)
    error->all(FLERR, "Invalid MD stress region extents in fix wlblmp");

  std::vector<double> md_flux(7, 0.0);

  const int icompute = modify->find_compute("peratom");
  if (icompute < 0)
    error->all(FLERR, "Fix wlblmp requires: compute peratom all stress/atom NULL");

  auto *cstress = modify->compute[icompute];
  if (!cstress->peratom_flag || cstress->size_peratom_cols < 6)
    error->all(FLERR, "Compute peratom must provide 6 per-atom stress components");

  if (!(cstress->invoked_flag & Compute::INVOKED_PERATOM)) {
    cstress->compute_peratom();
    cstress->invoked_flag |= Compute::INVOKED_PERATOM;
  }

  double **x = atom->x;
  double **stress_atom = cstress->array_atom;
  int *amask = atom->mask;
  int nlocal = atom->nlocal;
    
  for (int i = 0; i < nlocal; i++) {
    if (!(amask[i] & groupbit)) continue;

    if (x[i][0] < xlo_region || x[i][0] >= xhi_region ||
        x[i][1] < ylo_region || x[i][1] >= yhi_region ||
        x[i][2] < zlo_region || x[i][2] >= zhi_region)
      continue;

    for (int k = 0; k < 6; ++k)
      md_flux[k] += stress_atom[i][k];
  }
  MPI_Allreduce(MPI_IN_PLACE, md_flux.data(), 6, MPI_DOUBLE, MPI_SUM, world);

  const double slab_volume =
      (xhi_region - xlo_region) *
      (yhi_region - ylo_region) *
      (zhi_region - zlo_region);

  // Count particles in region for density diagnostic
  int64_t local_count = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(amask[i] & groupbit)) continue;
    if (x[i][0] < xlo_region || x[i][0] >= xhi_region ||
        x[i][1] < ylo_region || x[i][1] >= yhi_region ||
        x[i][2] < zlo_region || x[i][2] >= zhi_region) continue;
    ++local_count;
  }
  int64_t global_count = 0;
  MPI_Allreduce(&local_count, &global_count, 1, MPI_INT64_T, MPI_SUM, world);

  for (int k = 0; k < 6; ++k)
    md_flux[k] = -md_flux[k] / slab_volume;
  md_flux[6] = static_cast<double>(global_count) / slab_volume; // number density [1/σ³]

  return md_flux;
}

// Returns 10 independent components of the symmetric rank-3 kinetic moment
// tensor Q_abc = (1/V) * sum_i m_i * v_a * v_b * v_c, ordered:
// [xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]
std::vector<double> FixWlblmpNoCoup::compute_md_third_moments(
    const double xlo_region, const double xhi_region,
    const double ylo_region, const double yhi_region,
    const double zlo_region, const double zhi_region)
{
  if (xhi_region <= xlo_region || yhi_region <= ylo_region || zhi_region <= zlo_region)
    error->all(FLERR, "Invalid MD stress region extents in fix wlblmp");

  std::vector<double> q(10, 0.0);

  double **x     = atom->x;
  double **v     = atom->v;
  double  *mass  = atom->mass;
  int     *type  = atom->type;
  int     *amask = atom->mask;
  int      nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    if (!(amask[i] & groupbit)) continue;

    if (x[i][0] < xlo_region || x[i][0] >= xhi_region ||
        x[i][1] < ylo_region || x[i][1] >= yhi_region ||
        x[i][2] < zlo_region || x[i][2] >= zhi_region)
      continue;

    const double m  = mass[type[i]];
    const double vx = v[i][0];
    const double vy = v[i][1];
    const double vz = v[i][2];

    q[0] += m * vx * vx * vx;  // xxx
    q[1] += m * vx * vx * vy;  // xxy
    q[2] += m * vx * vx * vz;  // xxz
    q[3] += m * vx * vy * vy;  // xyy
    q[4] += m * vx * vy * vz;  // xyz
    q[5] += m * vx * vz * vz;  // xzz
    q[6] += m * vy * vy * vy;  // yyy
    q[7] += m * vy * vy * vz;  // yyz
    q[8] += m * vy * vz * vz;  // yzz
    q[9] += m * vz * vz * vz;  // zzz
  }

  MPI_Allreduce(MPI_IN_PLACE, q.data(), 10, MPI_DOUBLE, MPI_SUM, world);

  const double slab_volume =
      (xhi_region - xlo_region) *
      (yhi_region - ylo_region) *
      (zhi_region - zlo_region);

  for (double &val : q)
    val /= slab_volume;

  return q;
}

std::vector<double> FixWlblmpNoCoup::compute_md_fourth_moments(
    const double xlo_region, const double xhi_region,
    const double ylo_region, const double yhi_region,
    const double zlo_region, const double zhi_region)
{
  if (xhi_region <= xlo_region || yhi_region <= ylo_region || zhi_region <= zlo_region)
    error->all(FLERR, "Invalid MD stress region extents in fix wlblmp");

  std::vector<double> r(15, 0.0);

  double **x     = atom->x;
  double **v     = atom->v;
  double  *mass  = atom->mass;
  int     *type  = atom->type;
  int     *amask = atom->mask;
  int      nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    if (!(amask[i] & groupbit)) continue;

    if (x[i][0] < xlo_region || x[i][0] >= xhi_region ||
        x[i][1] < ylo_region || x[i][1] >= yhi_region ||
        x[i][2] < zlo_region || x[i][2] >= zhi_region)
      continue;

    const double m   = mass[type[i]];
    const double vx  = v[i][0];
    const double vy  = v[i][1];
    const double vz  = v[i][2];
    const double vx2 = vx * vx;
    const double vy2 = vy * vy;
    const double vz2 = vz * vz;

    r[ 0] += m * vx2 * vx2;       // xxxx
    r[ 1] += m * vx2 * vx * vy;   // xxxy
    r[ 2] += m * vx2 * vx * vz;   // xxxz
    r[ 3] += m * vx2 * vy2;       // xxyy
    r[ 4] += m * vx2 * vy * vz;   // xxyz
    r[ 5] += m * vx2 * vz2;       // xxzz
    r[ 6] += m * vx * vy2 * vy;   // xyyy
    r[ 7] += m * vx * vy2 * vz;   // xyyz
    r[ 8] += m * vx * vy * vz2;   // xyzz
    r[ 9] += m * vx * vz2 * vz;   // xzzz
    r[10] += m * vy2 * vy2;       // yyyy
    r[11] += m * vy2 * vy * vz;   // yyyz
    r[12] += m * vy2 * vz2;       // yyzz
    r[13] += m * vy * vz2 * vz;   // yzzz
    r[14] += m * vz2 * vz2;       // zzzz
  }

  MPI_Allreduce(MPI_IN_PLACE, r.data(), 15, MPI_DOUBLE, MPI_SUM, world);

  const double slab_volume =
      (xhi_region - xlo_region) *
      (yhi_region - ylo_region) *
      (zhi_region - zlo_region);

  for (double &val : r)
    val /= slab_volume;

  return r;

}

std::array<double,4> FixWlblmpNoCoup::compute_md_density_momentum_region(
    const double xlo_region, const double xhi_region,
    const double ylo_region, const double yhi_region,
    const double zlo_region, const double zhi_region)
{
  if (xhi_region <= xlo_region || yhi_region <= ylo_region || zhi_region <= zlo_region)
    error->all(FLERR, "Invalid MD density/momentum region extents in fix wlblmp");

  std::array<double,4> r{0.0, 0.0, 0.0, 0.0};

  double **x      = atom->x;
  double **v      = atom->v;
  double  *mass   = atom->mass;
  double  *rmass  = atom->rmass;
  int     *type   = atom->type;
  int     *amask  = atom->mask;
  int      nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    if (!(amask[i] & groupbit)) continue;

    if (x[i][0] < xlo_region || x[i][0] >= xhi_region ||
        x[i][1] < ylo_region || x[i][1] >= yhi_region ||
        x[i][2] < zlo_region || x[i][2] >= zhi_region)
      continue;

    const double m = rmass ? rmass[i] : mass[type[i]];

    r[0] += m;           // mass
    r[1] += m * v[i][0]; // x momentum
    r[2] += m * v[i][1]; // y momentum
    r[3] += m * v[i][2]; // z momentum
  }

  MPI_Allreduce(MPI_IN_PLACE, r.data(), 4, MPI_DOUBLE, MPI_SUM, world);

  const double slab_volume =
      (xhi_region - xlo_region) *
      (yhi_region - ylo_region) *
      (zhi_region - zlo_region);

  for (double &val : r)
    val /= slab_volume;

  return r;
}

void FixWlblmpNoCoup::interface_flux_planes(){

md_flux_L = compute_md_stress_region(
    leftMDS_reg->extent_xlo,
    leftMDS_reg->extent_xhi,
    leftMDS_reg->extent_ylo,
    leftMDS_reg->extent_yhi,
    leftMDS_reg->extent_zlo,
    leftMDS_reg->extent_zhi);

md_flux_R = compute_md_stress_region(
    rightMDS_reg->extent_xlo,
    rightMDS_reg->extent_xhi,
    rightMDS_reg->extent_ylo,
    rightMDS_reg->extent_yhi,
    rightMDS_reg->extent_zlo,
    rightMDS_reg->extent_zhi);

auto third_moments_L = compute_md_third_moments(
    leftMDS_reg->extent_xlo,
    leftMDS_reg->extent_xhi,
    leftMDS_reg->extent_ylo,
    leftMDS_reg->extent_yhi,
    leftMDS_reg->extent_zlo,
    leftMDS_reg->extent_zhi);

auto third_moments_R = compute_md_third_moments(
    rightMDS_reg->extent_xlo,
    rightMDS_reg->extent_xhi,
    rightMDS_reg->extent_ylo,
    rightMDS_reg->extent_yhi,
    rightMDS_reg->extent_zlo,
    rightMDS_reg->extent_zhi);

auto fourth_moments_L = compute_md_fourth_moments(
    leftMDS_reg->extent_xlo,
    leftMDS_reg->extent_xhi,
    leftMDS_reg->extent_ylo,
    leftMDS_reg->extent_yhi,
    leftMDS_reg->extent_zlo,
    leftMDS_reg->extent_zhi);

auto fourth_moments_R = compute_md_fourth_moments(
    rightMDS_reg->extent_xlo,
    rightMDS_reg->extent_xhi,
    rightMDS_reg->extent_ylo,
    rightMDS_reg->extent_yhi,
    rightMDS_reg->extent_zlo,
    rightMDS_reg->extent_zhi);


  lb->ghost_communication();

  std::array<double,6> Target_stress_sum_L{};
  std::array<double,6> Target_stress_sum_R{};
  int64_t num_interface_cells_L = 0;
  int64_t num_interface_cells_R = 0;
  
  std::vector<double> md_flux_L_lbu = md_flux_L;
  std::vector<double> md_flux_R_lbu = md_flux_R;
  md_flux_L_lbu.resize(6);
  md_flux_R_lbu.resize(6);

  const double rho_lbm_ref = lbm_density;
  const double dt_lbm_md = static_cast<double>(nevery) * update->dt;

  const double stress_to_lbu = (rho_lbm_ref / rho_md_ref) * std::pow(dt_lbm_md / dx, 2.0);

  const double stress_to_md = 1.0 / stress_to_lbu;


    for (int s = 0; s < 6; ++s) {
    md_flux_L_lbu[s] = md_flux_L[s] * stress_to_lbu;
    md_flux_R_lbu[s] = md_flux_R[s] * stress_to_lbu;
    }

  const double third_to_lbu  = stress_to_lbu * (dt_lbm_md / dx);
  const double fourth_to_lbu = stress_to_lbu * std::pow(dt_lbm_md / dx, 2.0);

  std::vector<double> third_moments_L_lbu(10), third_moments_R_lbu(10);
  std::vector<double> fourth_moments_L_lbu(15), fourth_moments_R_lbu(15);
  for (int i = 0; i < 10; ++i) {
    third_moments_L_lbu[i] = third_moments_L[i] * third_to_lbu;
    third_moments_R_lbu[i] = third_moments_R[i] * third_to_lbu;
  }
  for (int i = 0; i < 15; ++i) {
    fourth_moments_L_lbu[i] = fourth_moments_L[i] * fourth_to_lbu;
    fourth_moments_R_lbu[i] = fourth_moments_R[i] * fourth_to_lbu;
  }

//to check
auto md_rho_mom_L = compute_md_density_momentum_region(
    leftMDS_reg->extent_xlo,
    leftMDS_reg->extent_xhi,
    leftMDS_reg->extent_ylo,
    leftMDS_reg->extent_yhi,
    leftMDS_reg->extent_zlo,
    leftMDS_reg->extent_zhi);

auto md_rho_mom_R = compute_md_density_momentum_region(
    rightMDS_reg->extent_xlo,
    rightMDS_reg->extent_xhi,
    rightMDS_reg->extent_ylo,
    rightMDS_reg->extent_yhi,
    rightMDS_reg->extent_zlo,
    rightMDS_reg->extent_zhi);


const double rho_factor = rho_lbm_ref / rho_md_ref;
const double u_factor   = dt_lbm_md / dx;

std::array<double,4> md_rho_mom_L_lbu{};
std::array<double,4> md_rho_mom_R_lbu{};

// density
md_rho_mom_L_lbu[0] = md_rho_mom_L[0] * rho_factor;
md_rho_mom_R_lbu[0] = md_rho_mom_R[0] * rho_factor;

// momentum density
md_rho_mom_L_lbu[1] = md_rho_mom_L[1] * rho_factor * u_factor;
md_rho_mom_L_lbu[2] = md_rho_mom_L[2] * rho_factor * u_factor;
md_rho_mom_L_lbu[3] = md_rho_mom_L[3] * rho_factor * u_factor;

md_rho_mom_R_lbu[1] = md_rho_mom_R[1] * rho_factor * u_factor;
md_rho_mom_R_lbu[2] = md_rho_mom_R[2] * rho_factor * u_factor;
md_rho_mom_R_lbu[3] = md_rho_mom_R[3] * rho_factor * u_factor;



lb->set_moment_tensors(
    CSL_lo, CSL_hi,        // measure here
    intL_lo, intL_hi,      // apply here
    md_flux_L_lbu,
    "West",                 
    Target_stress_sum_L,
    num_interface_cells_L,
    md_rho_mom_L_lbu,
    third_moments_L_lbu,
    fourth_moments_L_lbu);

lb->set_moment_tensors(
    CSR_lo, CSR_hi,        // measure here
    intR_lo, intR_hi,      // apply here
    md_flux_R_lbu,
    "East",                 
    Target_stress_sum_R,
    num_interface_cells_R,
    md_rho_mom_R_lbu,
    third_moments_R_lbu,
    fourth_moments_R_lbu);

if (num_interface_cells_L == 0 || num_interface_cells_R == 0)
    error->all(FLERR, "No interface cells found while averaging LBM stress");

  // Target_stress_sum_L/R now hold the scalar averaged targets (in LBU).
  // Convert directly to MD units for OBMD.
  pxxL_to_obmd = Target_stress_sum_L[0] * stress_to_md;
  pxxR_to_obmd = Target_stress_sum_R[0] * stress_to_md;

  pxyL_to_obmd = Target_stress_sum_L[3] * stress_to_md;
  pxyR_to_obmd = Target_stress_sum_R[3] * stress_to_md;

  pxzL_to_obmd = Target_stress_sum_L[4] * stress_to_md;
  pxzR_to_obmd = Target_stress_sum_R[4] * stress_to_md;
}


void *FixWlblmpNoCoup::extract(const char *str, int &dim)
{
  dim = 0;
  if (strcmp(str, "pxxL_to_obmd") == 0) return &pxxL_to_obmd;
  if (strcmp(str, "pxxR_to_obmd") == 0) return &pxxR_to_obmd;
  if (strcmp(str, "pxyL_to_obmd") == 0) return &pxyL_to_obmd;
  if (strcmp(str, "pxyR_to_obmd") == 0) return &pxyR_to_obmd;
  if (strcmp(str, "pxzL_to_obmd") == 0) return &pxzL_to_obmd;
  if (strcmp(str, "pxzR_to_obmd") == 0) return &pxzR_to_obmd;
  return nullptr;
}


void FixWlblmpNoCoup::output_lbm_x_profile()
{
  const int gx = params.grid_dimensions[0];
  std::vector<double> local_rho_sum, local_ux_sum, local_uy_sum, local_uz_sum;
  std::vector<int64_t> local_count;
  lb->get_local_x_profile(local_rho_sum, local_ux_sum, local_uy_sum,
                          local_uz_sum, local_count);
  // Keep the established collective order/message sizes. A packed root-only
  // Reduce variant regressed measured512-rank performance despite fewer calls.
  std::vector<double> rho_sum(gx), ux_sum(gx), uy_sum(gx), uz_sum(gx);
  std::vector<int64_t> count(gx,0);
  MPI_Allreduce(local_rho_sum.data(),rho_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(local_ux_sum.data(),ux_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(local_uy_sum.data(),uy_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(local_uz_sum.data(),uz_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(local_count.data(),count.data(),gx,MPI_INT64_T,MPI_SUM,world);

  if (comm->me == 0) {
    static bool first_write = true;
    std::ofstream fout("LBM_X_Profile.out", std::ios::app);

    if (first_write) {
      fout << "# step ix x count rho ux uy uz region\n";
      first_write = false;
    }

    for (int ix = 0; ix < gx; ++ix) {
      if (count[ix] == 0) continue;

      const double xcenter = domain->boxlo[0] + (static_cast<double>(ix) + 0.5) * dx;

      const double rho = rho_sum[ix] / static_cast<double>(count[ix]);
      const double ux  = ux_sum[ix]  / static_cast<double>(count[ix]);
      const double uy  = uy_sum[ix]  / static_cast<double>(count[ix]);
      const double uz  = uz_sum[ix]  / static_cast<double>(count[ix]);

      std::string region = "MD_middle";
      if (ix < intL_lo[0]) region = "LBM_left";
      else if (ix >= intR_hi[0]) region = "LBM_right";
      else if (ix >= intL_lo[0] && ix < intL_hi[0]) region = "interface_left";
      else if (ix >= intR_lo[0] && ix < intR_hi[0]) region = "interface_right";

      fout << update->ntimestep << " "
           << ix << " "
           << xcenter << " "
           << count[ix] << " "
           << rho << " "
           << ux << " "
           << uy << " "
           << uz << " "
           << region << "\n";
    }

    fout << "\n";
  }
}


