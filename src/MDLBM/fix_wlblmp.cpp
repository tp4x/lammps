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

#include "fix_wlblmp.h"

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
#include <cstdlib>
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

static double ramp_fraction(bigint step, bigint start, bigint duration)
{
  if (step < start) return 0.0;
  return duration ? std::min(1.0, double(step-start)/duration) : 1.0;
}

// constructor 
FixWLBLMP::FixWLBLMP(LAMMPS *lmp, int narg, char **arg) :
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


  if (nevery <= 0 || dx <= 0.0 || lbm_density <= 0.0)
    error->all(FLERR, "Fix wlblmp requires positive coupling interval, spacing and density");

  parse_blocks(narg - 9, &arg[9]);
  // The wider left velocity correction is specific to the piston configuration.
  if (ultrasound_coupling || equilibrium_coupling) {
    if (equilibrium_coupling && (gpu_backend || flow_mode != "EQ"))
      error->all(FLERR, "Fix wlblmp coupling equilibrium requires CPU mode EQ");
    if (ultrasound_coupling && (gpu_backend || flow_mode == "shear"))
      error->all(FLERR, "Fix wlblmp coupling ultrasound requires CPU mode EQ or US");
    coupling.post_stream = coupling.second_order = true;
    coupling.tapered = true;
    coupling.wide_left = ultrasound_coupling;
    coupling.onsite_inlet = coupling.extrapolate_right = true;
  }
  impose_normal_flux = equilibrium_coupling || ultrasound_coupling ||
      std::getenv("MULTIXSCALE_IMPOSE_NORMAL_FLUX");
  taper_left_md = ultrasound_coupling || std::getenv("MULTIXSCALE_TAPER_LEFT_MD_RELAXATION");
  if (nevery <= 0 || !std::isfinite(dx) || dx <= 0.0 ||
      !std::isfinite(lbm_density) || lbm_density <= 0.0 ||
      !std::isfinite(rho_md_ref) || rho_md_ref <= 0.0)
    error->all(FLERR, "Fix wlblmp requires positive finite density, spacing and coupling interval");
  if (const char *mode = std::getenv("MULTIXSCALE_X_PRESSURE_TRACTION"))
    x_pressure_traction = utils::logical(FLERR, mode, false, lmp);
  const char *wall_start = std::getenv("MULTIXSCALE_SHEAR_START_MD");
  const char *wall_ramp = std::getenv("MULTIXSCALE_SHEAR_RAMP_MD");
  schedule_shear_walls = wall_start || wall_ramp;
  if (schedule_shear_walls) {
    if (flow_mode != "shear" || x_pressure_traction)
      error->all(FLERR, "Scheduled shear wall velocity requires moving-wall shear mode");
    if (wall_start) shear_start_md = utils::bnumeric(FLERR, wall_start, false, lmp);
    if (wall_ramp) shear_ramp_md = utils::bnumeric(FLERR, wall_ramp, false, lmp);
    if (shear_start_md < 0 || shear_ramp_md < 0)
      error->all(FLERR, "Shear wall start and ramp must be nonnegative MD step counts");
  }
  if (x_pressure_traction) {
    if (gpu_backend || flow_mode != "shear" || lbm_density != 1.0 || std::getenv("MULTIXSCALE_SLIT_Y"))
      error->all(FLERR, "Outer pressure/traction requires CPU shear mode, periodic transverse directions and LB reference density 1");
    if (const char *value = std::getenv("MULTIXSCALE_X_SHEAR_STRESS_MD"))
      x_shear_stress_md = utils::numeric(FLERR, value, false, lmp);
    if (const char *value = std::getenv("MULTIXSCALE_X_TRACTION_START_MD"))
      traction_start_md = utils::bnumeric(FLERR, value, false, lmp);
    if (const char *value = std::getenv("MULTIXSCALE_X_TRACTION_RAMP_MD"))
      traction_ramp_md = utils::bnumeric(FLERR, value, false, lmp);
    if (traction_start_md < 0 || traction_ramp_md < 0 || !std::isfinite(x_shear_stress_md))
      error->all(FLERR, "Invalid outer pressure/traction switch, ramp or target");
  }
  const char *relaxation = std::getenv("MULTIXSCALE_NORMAL_RELAXATION");
  if (const char *continuum = std::getenv("MULTIXSCALE_BUSCALIONI_NORMAL_RELAXATION")) {
    if (relaxation) error->all(FLERR, "Select only one normal velocity relaxation mode");
    relaxation = continuum;
    continuum_relaxation = true;
  }
  if (ultrasound_coupling || equilibrium_coupling) {
    if (relaxation) error->all(FLERR, "Fix wlblmp coupling already enables paired relaxation");
    paired_face_relaxation = true;
    velocity_relaxation = 1.0;
  } else if (const char *paired = std::getenv("MULTIXSCALE_PAIRED_FACE_RELAXATION")) {
    if (relaxation) error->all(FLERR, "Select only one normal velocity relaxation mode");
    relaxation = paired;
    paired_face_relaxation = true;
  }
  if (relaxation) {
    char *end = nullptr;
    velocity_relaxation = std::strtod(relaxation, &end);
    if (end == relaxation || *end || !std::isfinite(velocity_relaxation) ||
        velocity_relaxation < 0.0)
      error->all(FLERR, "Normal velocity relaxation must be finite and nonnegative");
    if (paired_face_relaxation) {
      // For an unclipped update the remaining face gap is (1 - gain) times
      // the previous gap. Over-relaxation must still shrink its magnitude.
      if (velocity_relaxation >= 2.0)
        error->all(FLERR, "Paired face velocity relaxation gain must be in [0,2)");
    } else if (velocity_relaxation > 1.0) {
      error->all(FLERR, "Normal velocity relaxation must be a fraction in [0,1]");
    }
  }
  if (velocity_relaxation > 0.0) {
    if (!coupling.post_stream || std::getenv("MULTIXSCALE_ACOUSTIC_C_MD_LBU"))
      error->all(FLERR, "Normal velocity relaxation requires post-stream coupling without the characteristic option");
    if (leftMDS_reg->extent_xhi > rightMDS_reg->extent_xlo ||
        leftinterface_reg->extent_xhi > rightinterface_reg->extent_xlo)
      error->all(FLERR, "Normal velocity relaxation requires disjoint left and right slabs");
  }
  if (const char *gain = std::getenv("MULTIXSCALE_LEFT_GRADIENT_RELAXATION")) {
    char *end = nullptr;
    gradient_relaxation = std::strtod(gain, &end);
    if (end == gain || *end || !std::isfinite(gradient_relaxation) ||
        gradient_relaxation < 0 || gradient_relaxation > 1)
      error->all(FLERR, "Left gradient relaxation gain must be in [0,1]");
    if (gradient_relaxation > 0 && (!paired_face_relaxation || velocity_relaxation <= 0 ||
        !coupling.tapered ||
        !taper_left_md ||
        std::getenv("MULTIXSCALE_COSINE_LEFT_MD_RELAXATION") ||
        std::getenv("MULTIXSCALE_RELAXATION_VIA_OBMD")))
      error->all(FLERR, "Left gradient relaxation requires paired normal feedback with four-bin MD taper");
  }
  if (const char *gain = std::getenv("MULTIXSCALE_TANGENTIAL_RELAXATION")) {
    char *end = nullptr;
    tangential_relaxation = std::strtod(gain, &end);
    if (end == gain || *end || !std::isfinite(tangential_relaxation) ||
        tangential_relaxation < 0.0 || tangential_relaxation > 1.0)
      error->all(FLERR, "Tangential velocity relaxation gain must be in [0,1]");
  }
  shear_normal_relaxation = std::getenv("MULTIXSCALE_SHEAR_NORMAL_RELAXATION") != nullptr;
  if (shear_normal_relaxation &&
      (flow_mode != "shear" || !paired_face_relaxation || velocity_relaxation <= 0.0))
    error->all(FLERR, "Shear normal relaxation requires shear mode and positive paired face gain");
  relaxation_via_obmd = std::getenv("MULTIXSCALE_RELAXATION_VIA_OBMD") != nullptr;
  if (relaxation_via_obmd &&
      (flow_mode != "shear" || !(shear_normal_relaxation || tangential_relaxation_active())))
    error->all(FLERR, "OBMD relaxation routing requires paired relaxation in shear mode");
  if (const char *budget = std::getenv("MULTIXSCALE_STREAMED_SHEAR_BUDGET")) {
    if (strcmp(budget, "reservoir") == 0) shear_budget = ShearBudget::Reservoir;
    else if (strcmp(budget, "layer") == 0) shear_budget = ShearBudget::ReservoirWithLayer;
    else error->all(FLERR, "Streamed shear budget must be reservoir or layer");
    if (!std::getenv("MULTIXSCALE_STREAMED_SHEAR_TRACTION") ||
        !tangential_relaxation_active() || relaxation_via_obmd ||
        std::getenv("MULTIXSCALE_IMPOSE_SHEAR_FLUX") || std::getenv("MULTIXSCALE_SLIT_Y"))
      error->all(FLERR, "Shear budget requires periodic transverse faces, streamed traction and direct tangential relaxation");
  }
  if (tangential_relaxation_active() || shear_normal_relaxation) {
    if (!coupling.post_stream)
      error->all(FLERR, "Shear velocity relaxation requires post-stream coupling");
    const double tol = 1e-8 * dx;
    if (leftMDS_reg->extent_xhi > rightMDS_reg->extent_xlo ||
        std::abs(leftMDS_reg->extent_xhi - leftMDS_reg->extent_xlo - 2 * dx) > tol ||
        std::abs(rightMDS_reg->extent_xhi - rightMDS_reg->extent_xlo - 2 * dx) > tol ||
        leftinterface_reg->extent_xlo - domain->boxlo[0] < 2 * dx - tol ||
        domain->boxhi[0] - rightinterface_reg->extent_xhi < 2 * dx - tol)
      error->all(FLERR, "Shear relaxation requires disjoint two-cell MD slabs and LB neighbors clear of the walls");
  }
  if (((continuum_relaxation || paired_face_relaxation) && velocity_relaxation > 0.0) ||
      tangential_relaxation_active()) {
    const double tol = 1e-8 * dx;
    if (std::abs(leftMDS_reg->extent_xlo - leftinterface_reg->extent_xhi) > tol ||
        std::abs(rightMDS_reg->extent_xhi - rightinterface_reg->extent_xlo) > tol ||
        std::abs(leftinterface_reg->extent_xhi - leftinterface_reg->extent_xlo - dx) > tol ||
        std::abs(rightinterface_reg->extent_xhi - rightinterface_reg->extent_xlo - dx) > tol ||
        leftinterface_reg->extent_xlo - domain->boxlo[0] < dx - tol ||
        domain->boxhi[0] - rightinterface_reg->extent_xhi < dx - tol)
      error->all(FLERR, "Face extrapolation requires adjacent MD sampling slabs and one-cell LB faces with interior neighbors");
  }
  pxxL_to_obmd = pxxR_to_obmd = pressure_offset_md + (rho_md_ref / 3.0) *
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
 
  if (std::getenv("MULTIXSCALE_SLIT_Y")) {
    if (domain->xperiodic || domain->yperiodic || !domain->zperiodic || gy < 5 ||
        (flow_mode != "EQ" && flow_mode != "US") ||
        !coupling.post_stream ||
        std::getenv("MULTIXSCALE_RIGHT_CHARACTERISTIC_OUTFLOW") ||
        std::getenv("MULTIXSCALE_ACOUSTIC_C_MD_LBU"))
      error->all(FLERR, "LBM slit requires nonperiodic x/y, periodic z, post-stream EQ or US");

    for (const Region *region : {leftinterface_reg, rightinterface_reg, leftMDS_reg, rightMDS_reg}) {
      const double tol = 1.0e-8 * dx;
      if (std::abs(region->extent_ylo - (domain->boxlo[1] + dx)) > tol ||
          std::abs(region->extent_yhi - (domain->boxhi[1] - dx)) > tol ||
          std::abs(region->extent_zlo - domain->boxlo[2]) > tol ||
          std::abs(region->extent_zhi - domain->boxhi[2]) > tol)
        error->all(FLERR, "LBM slit regions must cover the fluid y-z cross section");
    }
  }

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
                      coupling.post_stream))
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

  lb->set_coupling_options(coupling);
  lb->set_flow_mode(flow_mode);
  configure_virtual_core_isolation();
  const double lb_time = nevery * update->dt;
  const double amplitude_lbu = flow_mode == "US" ? (us_configured ? us_amplitude_md * lb_time / dx : 0.05) : 0.0;
  const double frequency_lbu = flow_mode == "US" ? (us_configured ? us_frequency_md * lb_time : 1.0 / 24.0) : 0.0;
  const double shear_lbu = flow_mode == "shear" ? (shear_configured ? shear_velocity_md * lb_time / dx : 0.04) : 0.0;
  if (frequency_lbu >= 0.5)
    error->all(FLERR, "Ultrasound frequency must be below the LB Nyquist frequency");
  const double initial_shear = schedule_shear_walls ?
      shear_lbu * ramp_fraction(update->ntimestep, shear_start_md, shear_ramp_md) : shear_lbu;
  lb->set_flow_parameters(amplitude_lbu, frequency_lbu, initial_shear);
  if (comm->me == 0)
    std::cout << "WLBLMP units: LB_dt=" << lb_time << " rho_MD=" << rho_md_ref
              << " reference_pressure_MD=" << pxxL_to_obmd
              << " US_velocity_LB=" << amplitude_lbu << " US_frequency_LB=" << frequency_lbu
              << " shear_velocity_LB=" << initial_shear << std::endl;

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

int FixWLBLMP::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= END_OF_STEP;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixWLBLMP::init()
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

void FixWLBLMP::setup(int /*vflag*/)
{
  if (shear_budget == ShearBudget::ReservoirWithLayer)
    for (int side : {0, 1})
      for (int component : {1, 2})
        previous_layer_momentum[side][component] = layer_momentum(side, component);
  modify->addstep_compute_all(update->ntimestep + (average_flux ? 1 : nevery));
}

int FixWLBLMP::modify_param(int narg, char **arg)
{
  if (strcmp(arg[0], "start_ultrasound") != 0) return 0;
  if (gpu_backend)
    error->all(FLERR, "start_ultrasound requires fix wlblmp backend cpu");
  if (narg < 3 || flow_mode != "EQ" || update->ntimestep % nevery != 0)
    error->all(FLERR, "start_ultrasound requires EQ mode, an LB update step, amplitude and frequency");

  const double amplitude = utils::numeric(FLERR, arg[1], false, lmp);
  const double frequency = utils::numeric(FLERR, arg[2], false, lmp);
  const double lb_time = nevery * update->dt;
  if (!std::isfinite(amplitude) || amplitude <= 0.0 ||
      !std::isfinite(frequency) || frequency <= 0.0 || frequency * lb_time >= 0.5)
    error->all(FLERR, "start_ultrasound requires positive amplitude and frequency below LB Nyquist");

  // Keep both fluids and the open boundary fix in memory. The first US
  // integration uses phase zero because EQ never increments the US clock.
  lb->set_flow_parameters(amplitude * lb_time / dx, frequency * lb_time, 0.0);
  lb->set_flow_mode("US");
  flow_mode = "US";
  if (comm->me == 0)
    std::cout << "WLBLMP US start after step " << update->ntimestep
              << ": amplitude_MD=" << amplitude << " frequency_MD=" << frequency << std::endl;
  return 3;
}

void FixWLBLMP::communicate_lb_ghosts()
{
  lb->ghost_communication();
}

void FixWLBLMP::integrate_lb()
{
  if (x_pressure_traction) {
    const double fraction = ramp_fraction(update->ntimestep, traction_start_md, traction_ramp_md);
    const double stress_to_md = (rho_md_ref / lbm_density) * std::pow(dx / (nevery * update->dt), 2);
    lb->set_x_pressure_traction(fraction * x_shear_stress_md / stress_to_md, update->ntimestep);
  }
  if (schedule_shear_walls) {
    const double target = shear_configured ? shear_velocity_md * nevery * update->dt / dx : 0.04;
    const double fraction = ramp_fraction(update->ntimestep, shear_start_md, shear_ramp_md);
    lb->set_flow_parameters(0.0, 0.0, target * fraction);
  }
  lb->integrate();
}

void FixWLBLMP::configure_virtual_core_isolation()
{
  auto enabled = [this](const char *name) {
    const char *value = std::getenv(name);
    if (!value || strcmp(value, "0") == 0) return false;
    if (strcmp(value, "1") == 0) return true;
    error->all(FLERR, "{} must be 0 or 1", name);
    return false;
  };
  isolate_virtual_core = enabled("MULTIXSCALE_ISOLATE_VIRTUAL_CORE");
  const bool trace = enabled("MULTIXSCALE_TRACE_VIRTUAL_CORE");
  if (!isolate_virtual_core) return;

  if (gpu_backend || (flow_mode != "EQ" && flow_mode != "US") ||
      domain->xperiodic || !domain->yperiodic || !domain->zperiodic ||
      domain->triclinic || std::getenv("MULTIXSCALE_SLIT_Y") ||
      std::getenv("MULTIXSCALE_ACOUSTIC_C_MD_LBU") ||
      !coupling.post_stream ||
      !coupling.second_order ||
      !impose_normal_flux)
    error->all(FLERR, "Virtual core isolation requires CPU EQ/US with periodic transverse axes, "
                      "post-stream second-order faces and shared normal flux");
  if (intL_hi[0] - intL_lo[0] != 1 || intR_hi[0] - intR_lo[0] != 1)
    error->all(FLERR, "Virtual core isolation requires one lattice reconstruction plane per side");
  for (int axis : {1, 2})
    if (intL_lo[axis] != 0 || intR_lo[axis] != 0 ||
        intL_hi[axis] != params.grid_dimensions[axis] ||
        intR_hi[axis] != params.grid_dimensions[axis])
      error->all(FLERR, "Virtual core isolation requires complete transverse faces");

  using CpuLB = walberla::LBWalberlaImpl<double, lbmpy::Arch::CPU>;
  auto model = std::dynamic_pointer_cast<CpuLB>(lb);
  if (!model) error->all(FLERR, "Virtual core isolation requires the double-precision CPU bridge");
  model->configure_virtual_core_isolation(intL_hi[0], intR_lo[0], trace);
  if (comm->me == 0)
    utils::logmesg(lmp, "WLBLMP virtual core isolation active: core cuts {}, {}; "
                   "normal stress sampled at reservoir cuts {}, {} (x lattice indices)\n",
                   intL_hi[0], intR_lo[0], intL_lo[0], intR_hi[0]);
}

bool FixWLBLMP::velocity_relaxation_active() const
{
  return velocity_relaxation > 0.0 &&
      (flow_mode == "US" || (flow_mode == "shear" && shear_normal_relaxation) ||
       (flow_mode == "EQ" && paired_face_relaxation &&
        (equilibrium_coupling || ultrasound_coupling ||
         std::getenv("MULTIXSCALE_EQ_PAIRED_RELAXATION"))));
}

void FixWLBLMP::end_of_step()
{
  if (velocity_relaxation_active() && continuum_relaxation)
    sample_relaxation_velocity(0);
  // Modify schedules this callback using Fix::nevery. The coupling
  // stride lives in FixWLBLMP, so gate the impulse explicitly.
  const bool normal = velocity_relaxation_active();
  const bool tangential = tangential_relaxation_active();
  if (update->ntimestep % nevery == 0 && (normal || tangential)) {
    if (normal) {
      if (paired_face_relaxation) sample_relaxation_velocity(0);
      relax_interface_velocity(0);
    }
    if (tangential) {
      for (int component : {1, 2}) {
        sample_relaxation_velocity(component);
        relax_interface_velocity(component);
      }
    }
    communicate_lb_ghosts();
    if (std::getenv("MULTIXSCALE_TRACE_SHEAR_BUDGET")) trace_shear_storage("end");
    output();
  }
  // Request the per-atom virial on every step used for the slab averages.
  modify->addstep_compute_all(update->ntimestep + (average_flux ? 1 : nevery));
}

void FixWLBLMP::sample_relaxation_velocity(int component)
{
  Region *slabs[2] = {leftMDS_reg, rightMDS_reg};
  for (int i = 0; i < atom->nlocal; ++i) {
    if (!(atom->mask[i] & groupbit)) continue;
    const auto *x = atom->x[i];
    const double mass = atom->rmass ? atom->rmass[i] : atom->mass[atom->type[i]];
    for (int side = 0; side < 2; ++side) {
      const auto *slab = slabs[side];
      if (x[0] < slab->extent_xlo || x[0] >= slab->extent_xhi ||
          x[1] < slab->extent_ylo || x[1] >= slab->extent_yhi ||
          x[2] < slab->extent_zlo || x[2] >= slab->extent_zhi) continue;
      const double middle = 0.5 * (slab->extent_xlo + slab->extent_xhi);
      const bool near = side == 0 ? x[0] < middle : x[0] >= middle;
      const int bin = 4 * side + (near ? 0 : 2);
      relaxation_samples[bin] += mass;
      relaxation_samples[bin+1] += mass * atom->v[i][component];
    }
  }
}

// Momentum in the reconstructed overlap cells, in MD units. Each node is
// visited on its owner. This retains density-velocity covariance across y,z.
double FixWLBLMP::layer_momentum(int side, int component) const
{
  const auto &lo = side == 0 ? intL_lo : intR_lo;
  const auto &hi = side == 0 ? intL_hi : intR_hi;
  double momentum = 0.0;
  for (int x = lo[0]; x < hi[0]; ++x)
    for (int y = lo[1]; y < hi[1]; ++y)
      for (int z = lo[2]; z < hi[2]; ++z) {
        const Vector3i node{x, y, z};
        const auto rho = lb->get_node_density(node);
        if (rho) momentum += *rho * (*lb->get_node_velocity(node))[component];
      }
  MPI_Allreduce(MPI_IN_PLACE, &momentum, 1, MPI_DOUBLE, MPI_SUM, world);
  return momentum * (rho_md_ref / lbm_density) * std::pow(dx, 4) / (nevery * update->dt);
}

// Raw PDF moments in the two active LB reservoirs (excluding wall planes)
// and in their two reconstruction layers. Units are those of MD.
void FixWLBLMP::trace_shear_storage(const char *stage) const
{
  using Stencil = walberla::stencil::D3Q19;
  const std::array<int, 4> lo{1, intL_lo[0], intR_lo[0], intR_hi[0]};
  const std::array<int, 4> hi{intL_lo[0], intL_hi[0], intR_hi[0],
                              params.grid_dimensions[0] - 1};
  std::array<double, 16> moments{};
  for (std::size_t region = 0; region < lo.size(); ++region) {
    for (int x = lo[region]; x < hi[region]; ++x)
      for (int y = 0; y < params.grid_dimensions[1]; ++y)
        for (int z = 0; z < params.grid_dimensions[2]; ++z) {
          const auto pop = lb->get_node_population(Vector3i{x, y, z});
          if (!pop) continue;
          const std::size_t k = 4 * region;
          for (std::size_t q = 0; q < Stencil::Size; ++q) {
            const auto dir = Stencil::dir[q];
            const double f = (*pop)[q];
            moments[k] += f;
            moments[k + 1] += f * walberla::stencil::cx[dir];
            moments[k + 2] += f * walberla::stencil::cy[dir];
            moments[k + 3] += f * walberla::stencil::cz[dir];
          }
        }
  }
  MPI_Allreduce(MPI_IN_PLACE, moments.data(), moments.size(), MPI_DOUBLE, MPI_SUM, world);
  if (comm->me == 0) {
    const double mass_scale = (rho_md_ref / lbm_density) * dx * dx * dx;
    const double momentum_scale = mass_scale * dx / (nevery * update->dt);
    std::ofstream trace("LBM_ShearBudgetStorage.out", std::ios::app);
    if (trace.tellp() == 0)
      trace << "# step stage region (0=left reservoir,1=left layer,2=right layer,3=right reservoir)"
               " mass px py pz (MD units)\n";
    trace.precision(17);
    for (std::size_t region = 0; region < lo.size(); ++region) {
      const std::size_t k = 4 * region;
      trace << update->ntimestep << ' ' << stage << ' ' << region << ' '
            << mass_scale * moments[k] << ' ' << momentum_scale * moments[k+1] << ' '
            << momentum_scale * moments[k+2] << ' ' << momentum_scale * moments[k+3] << '\n';
    }
  }
}

void FixWLBLMP::relax_interface_velocity(int component)
{
  // End-of-step follows the final Verlet kick. Apply before ave/chunk
  // samples in the canonical input, where fix wlblmp is defined first.
  const bool tangential = component != 0;
  const bool continuum_only = !tangential && continuum_relaxation;
  const bool paired = tangential || paired_face_relaxation;
  const double gain = tangential ? tangential_relaxation : velocity_relaxation;
  const double mass_to_lb = (lbm_density / rho_md_ref) / (dx * dx * dx);
  const double velocity_to_lb = nevery * update->dt / dx;
  Region *slabs[2] = {leftMDS_reg, rightMDS_reg};
  const Vector3i lowers[2] = {intL_lo, intR_lo};
  const Vector3i uppers[2] = {intL_hi, intR_hi};
  if (continuum_only || paired)
    MPI_Allreduce(MPI_IN_PLACE, relaxation_samples.data(), 8, MPI_DOUBLE, MPI_SUM, world);
  std::ofstream log;
  if (comm->me == 0 && std::getenv("LB_COUPLING_DIAGNOSTICS")) {
    log.open(tangential ? "MD_LB_TangentialRelaxation.out" : "MD_LB_NormalRelaxation.out",
             std::ios::app);
    if (log.tellp() == 0) {
      log << (tangential ? "# step side component md_mass lb_mass md_u_before lb_u_before " :
                           "# step side md_mass lb_mass md_ux_before lb_ux_before ")
          << "requested_lb_impulse "
             "applied_lb_impulse applied_md_impulse min_axial_pdf";
      if (!tangential && paired && coupling.tapered)
        log << " lb_extrapolated_ux_change";
      log << '\n';
    }
    log.precision(17);
  }

  for (int side = 0; side < 2; ++side) {
    const auto *slab = slabs[side];
    const bool taper_md = side == 0 && !tangential && paired &&
        !relaxation_via_obmd && taper_left_md;
    const bool cosine_md = taper_md && std::getenv("MULTIXSCALE_COSINE_LEFT_MD_RELAXATION");
    constexpr int cosine_bins = 6;
    const double xmax = cosine_md ? slab->extent_xlo + cosine_bins * dx :
                        slab->extent_xhi + (taper_md ? 2.0 * dx : 0.0);
    std::array<double, cosine_bins> cosine_weights{};
    if (cosine_md) {
      constexpr double pi = 3.14159265358979323846;
      for (int bin = 0; bin < cosine_bins; ++bin)
        cosine_weights[bin] = 0.5 * (1.0 + std::cos(pi * (bin + 0.5) / cosine_bins));
      // Normalize to unit response of the existing two-bin face estimate.
      const double response = 1.5 * cosine_weights[0] - 0.5 * cosine_weights[1];
      for (auto &weight : cosine_weights) weight /= response;
    }
    if (taper_md && xmax > slabs[1]->extent_xlo)
      error->all(FLERR, "Left MD relaxation taper overlaps the right sampling slab");
    auto visit = [&](auto &&process) {
      for (int i = 0; i < atom->nlocal; ++i) {
        const auto *x = atom->x[i];
        if (!(atom->mask[i] & groupbit) ||
            x[0] < slab->extent_xlo || x[0] >= xmax ||
            x[1] < slab->extent_ylo || x[1] >= slab->extent_yhi ||
            x[2] < slab->extent_zlo || x[2] >= slab->extent_zhi) continue;
        const double mass = atom->rmass ? atom->rmass[i] : atom->mass[atom->type[i]];
        double weight = 1.0;
        if (cosine_md) {
          const int bin = static_cast<int>((x[0] - slab->extent_xlo) / dx);
          weight = cosine_weights[std::min(bin, cosine_bins - 1)];
        } else if (taper_md && x[0] >= slab->extent_xhi)
          weight = x[0] < slab->extent_xhi + dx ? 2.0 / 3.0 : 1.0 / 3.0;
        process(atom->v[i][component], mass, weight, x[0]);
      }
    };
    double md_mass = 0.0;
    double md_u = 0.0;
    if (continuum_only || paired) {
      const double *bins = relaxation_samples.data() + 4 * side;
      if (!(bins[0] > 0.0 && bins[2] > 0.0 &&
            std::isfinite(bins[1]) && std::isfinite(bins[3])))
        error->all(FLERR, "Empty or invalid MD sampling bin for velocity extrapolation");
      md_mass = (bins[0] + bins[2]) / (continuum_only ? nevery : 1);
      md_u = 1.5 * bins[1] / bins[0] - 0.5 * bins[3] / bins[2];
    } else {
      std::array<double, 2> md{};
      visit([&](double vx, double mass, double, double) {
        md[0] += mass;
        md[1] += mass * vx;
      });
      MPI_Allreduce(MPI_IN_PLACE, md.data(), 2, MPI_DOUBLE, MPI_SUM, world);
      if (!(md[0] > 0.0 && std::isfinite(md[0]) && std::isfinite(md[1])))
        error->all(FLERR, "Invalid MD slab state before velocity relaxation");
      md_mass = md[0];
      md_u = md[1] / md[0];
    }
    if (taper_md) {
      double weighted_mass = 0.0;
      visit([&](double, double mass, double weight, double) { weighted_mass += mass * weight; });
      MPI_Allreduce(MPI_IN_PLACE, &weighted_mass, 1, MPI_DOUBLE, MPI_SUM, world);
      md_mass = weighted_mass;
    }
    const auto impulse = lb->relax_face_velocity(
        lowers[side], uppers[side], md_mass * mass_to_lb, md_u * velocity_to_lb,
        gain, (continuum_only || paired) ? (side == 0 ? -1 : 1) : 0,
        paired, component);
    const double lb_impulse_md = impulse.applied / (mass_to_lb * velocity_to_lb);
    double md_impulse = 0.0;
    if (relaxation_via_obmd) {
      // OBMD reads this force before the next MD step and holds it until
      // the next coupling update. The MD velocity sample remains in the ROI.
      obmd_relaxation_force[side][component] = -lb_impulse_md / (nevery * update->dt);
    } else if (!continuum_only) {
      const double dv = -lb_impulse_md / md_mass;
      visit([&](double &velocity, double mass, double weight, double) {
        const double before = velocity;
        velocity += weight * dv;
        md_impulse += mass * (velocity - before);
      });
    }

    if (taper_md && gradient_relaxation > 0) {
      std::array<double, 8> state{};
      auto bin_index = [&](double x) {
        return std::min(3, static_cast<int>((x - slab->extent_xlo) / dx));
      };
      visit([&](double velocity, double mass, double, double x) {
        const int bin = bin_index(x);
        state[bin] += mass;
        state[bin + 4] += mass * velocity;
      });
      MPI_Allreduce(MPI_IN_PLACE, state.data(), 8, MPI_DOUBLE, MPI_SUM, world);
      for (int i = 0; i < 4; ++i)
        if (!(state[i] > 0 && std::isfinite(state[i + 4])))
          error->all(FLERR, "Invalid MD bin for left gradient relaxation");
      const double md_difference = -2 * state[4] / state[0] +
                                  3 * state[5] / state[1] - state[6] / state[2];
      const double lb_difference = impulse.left_face_derivative_after / velocity_to_lb;
      // Shape (1,3,-r,-r) leaves the linear face estimate and net momentum fixed.
      // Its quadratic face derivative in cell units is 7+r.
      const double r = (state[0] + 3 * state[1]) / (state[2] + state[3]);
      const double scale = gradient_relaxation * (lb_difference - md_difference) / (7 + r);
      const std::array<double, 4> dv{scale, 3 * scale, -r * scale, -r * scale};
      std::array<double, 4> delta_momentum{};
      visit([&](double &velocity, double mass, double, double x) {
        const int bin = bin_index(x);
        const double before = velocity;
        velocity += dv[bin];
        delta_momentum[bin] += mass * (velocity - before);
      });
      for (double delta : delta_momentum) md_impulse += delta;
      if (std::getenv("LB_COUPLING_DIAGNOSTICS")) {
        MPI_Allreduce(MPI_IN_PLACE, delta_momentum.data(), 4, MPI_DOUBLE, MPI_SUM, world);
        if (comm->me == 0) {
          std::ofstream grad("MD_LeftGradientRelaxation.out", std::ios::app);
          if (grad.tellp() == 0) grad << "# step grad_lb grad_md_pre grad_md_post face_change net_impulse\n";
          double d[4];
          double sum = 0;
          for (int i = 0; i < 4; ++i) {
            d[i] = delta_momentum[i] / state[i];
            sum += delta_momentum[i];
          }
          grad.precision(17);
          grad << update->ntimestep << ' ' << lb_difference / dx << ' ' << md_difference / dx
               << ' ' << (md_difference - 2*d[0] + 3*d[1] - d[2]) / dx << ' '
               << 1.5*d[0] - 0.5*d[1] << ' ' << sum << '\n';
        }
      }
    }

    const bool budget = tangential && shear_budget != ShearBudget::Off;
    if (budget || std::getenv("LB_COUPLING_DIAGNOSTICS"))
      MPI_Allreduce(MPI_IN_PLACE, &md_impulse, 1, MPI_DOUBLE, MPI_SUM, world);

    if (budget) {
      double storage = 0.0;
      if (shear_budget == ShearBudget::ReservoirWithLayer) {
        const double current = layer_momentum(side, component);
        storage = current - previous_layer_momentum[side][component];
        previous_layer_momentum[side][component] = current;
      }
      const double signed_area_time = (side == 0 ? 1.0 : -1.0) * domain->yprd * domain->zprd *
                                     nevery * update->dt;
      double &held = component == 1 ? (side == 0 ? pxyL_to_obmd : pxyR_to_obmd)
                                    : (side == 0 ? pxzL_to_obmd : pxzR_to_obmd);
      const double link_impulse = held * signed_area_time;
      held -= (md_impulse + storage) / signed_area_time;
      if (comm->me == 0 && std::getenv("LB_COUPLING_DIAGNOSTICS")) {
        std::ofstream ledger("ShearBudget.out", std::ios::app);
        if (ledger.tellp() == 0)
          ledger << "# step side component link_impulse direct_md_impulse layer_change held_nominal_impulse\n";
        ledger.precision(17);
        ledger << update->ntimestep << ' ' << side << ' ' << component << ' ' << link_impulse
               << ' ' << md_impulse << ' ' << storage << ' ' << held * signed_area_time << '\n';
      }
    }
    if (std::getenv("LB_COUPLING_DIAGNOSTICS")) {
      if (log) {
        log << update->ntimestep << ' ' << side << ' ';
        if (tangential) log << component << ' ';
        log << md_mass << ' '
            << impulse.mass / mass_to_lb << ' ' << md_u << ' '
            << impulse.velocity_before / velocity_to_lb << ' '
            << impulse.requested / (mass_to_lb * velocity_to_lb) << ' '
            << lb_impulse_md << ' ' << md_impulse << ' ' << impulse.min_axial_pdf;
        if (impulse.face_velocity_change) log << ' ' << *impulse.face_velocity_change / velocity_to_lb;
        log << '\n';
      }
    }
  }
  relaxation_samples.fill(0.0);
}


void FixWLBLMP::output()
{
  output_lbm_x_profile();
}


void FixWLBLMP::apply_closed_slit_mass_balance(const std::array<double, 2> &before)
{
  const double mass_to_md = (rho_md_ref / lbm_density) * dx * dx * dx;
  double crossing[2] = {roi_mass_crossing[0], roi_mass_crossing[1]};
  MPI_Allreduce(MPI_IN_PLACE, crossing, 2, MPI_DOUBLE, MPI_SUM, world);
  roi_mass_crossing[0] = roi_mass_crossing[1] = 0.0;

  const auto predicted = lb->slit_reservoir_mass(intL_hi[0], intR_lo[0]);
  const int cells[2] = {intL_hi[0] - 1, intR_lo[0]};
  const auto exterior = flow_mode == "US" ? lb->slit_exterior_mass()
                                          : LBWalberlaBase::SlitExteriorMass{};
  // Diagnostic ablation keeps the crossings and exterior ledger active.
  // Both branches use the same mass feedback throughout equilibration.
  const bool skip_correction = flow_mode == "US" &&
                               std::getenv("MULTIXSCALE_SLIT_TEST_SUPPRESS_US_MASS");
  const bool spread_mass = std::getenv("MULTIXSCALE_SLIT_SPREAD_MASS");
  const int nx = static_cast<int>(std::lround(domain->xprd / dx));
  if (spread_mass && (cells[0] < 3 || cells[1] > nx - 4))
    error->all(FLERR, "Three-column slit mass correction requires three reservoir columns inside each exterior end");
  std::array<double, 2> applied{};
  for (int side = 0; side < 2; ++side) {
    const double exterior_gain = exterior.stock_change[side] - exterior.from_interior[side];
    const double target = exterior_gain - crossing[side] / mass_to_md;
    const double correction = target - (predicted[side] - before[side]);
    if (skip_correction) continue;
    if (spread_mass) {
      // Taper the scalar mass source away from the face. The rest PDFs
      // carry no momentum or stress. Keep the integrated source the same.
      constexpr std::array<double, 3> weights{0.5, 1.0 / 3.0, 1.0 / 6.0};
      const int into_reservoir = side == 0 ? -1 : 1;
      for (int offset = 0; offset < int(weights.size()); ++offset)
        applied[side] += lb->add_slit_rest_mass(cells[side] + offset * into_reservoir,
                                                weights[offset] * correction);
    } else {
      applied[side] = lb->add_slit_rest_mass(cells[side], correction);
    }
  }

  if (comm->me == 0) {
    std::ofstream trace("LBM_ClosedFaceMass.out", std::ios::app);
    trace.precision(17);
    trace << update->ntimestep;
    for (int side = 0; side < 2; ++side)
      trace << ' ' << crossing[side] << ' ' << mass_to_md * (predicted[side] - before[side])
            << ' ' << mass_to_md * applied[side];
    trace << '\n';
    if (flow_mode == "US") {
      std::ifstream previous("LBM_ExteriorMass.out");
      const bool first_record = previous.peek() == std::ifstream::traits_type::eof();
      std::ofstream external("LBM_ExteriorMass.out", std::ios::app);
      if (first_record)
        external << "# step left_stock_change left_in_from_interior left_net_exterior "
                    "right_stock_change right_in_from_interior right_net_exterior (MD mass units)\n";
      external.precision(17);
      external << update->ntimestep;
      for (int side = 0; side < 2; ++side)
        external << ' ' << mass_to_md * exterior.stock_change[side]
                 << ' ' << mass_to_md * exterior.from_interior[side]
                 << ' ' << mass_to_md * (exterior.stock_change[side] - exterior.from_interior[side]);
      external << '\n';
    }
  }
}

void FixWLBLMP::post_force(int vflag)
{
  communicate_lb_ghosts();

  const bigint step = update->ntimestep;
  const bool trace_streamed_flux = std::getenv("MULTIXSCALE_TRACE_STREAMED_FLUX");
  const bool trace_shear_budget = std::getenv("MULTIXSCALE_TRACE_SHEAR_BUDGET");
  const bool use_streamed_flux = std::getenv("MULTIXSCALE_STREAMED_SHEAR_TRACTION");
  const bool impose_streamed_flux = std::getenv("MULTIXSCALE_IMPOSE_SHEAR_FLUX");
  const bool trace_normal_flux = std::getenv("MULTIXSCALE_TRACE_NORMAL_FLUX") || impose_normal_flux;
  // With an isolated core, both half ranges of the target must be physical.
  // The reservoir cut already sampled below supplies the normal stress.
  const bool normal_at_dpd_face = !isolate_virtual_core &&
      std::getenv("MULTIXSCALE_NORMAL_FLUX_AT_DPD_FACE");
  if (normal_at_dpd_face && (!impose_normal_flux ||
      !coupling.second_order || std::getenv("MULTIXSCALE_SLIT_Y")))
    error->all(FLERR, "DPD-face sampling requires shared normal flux and a periodic second-order face");
  const bool trace_face_mass = std::getenv("MULTIXSCALE_TRACE_FACE_MASS");
  const bool close_face_mass = std::getenv("MULTIXSCALE_CONSERVE_FACE_MASS");
  if (close_face_mass && ((flow_mode != "EQ" && flow_mode != "US") ||
      !std::getenv("MULTIXSCALE_SLIT_Y") ||
      !coupling.post_stream || velocity_relaxation_active() ||
      tangential_relaxation_active()))
    error->all(FLERR, "Conservative face mass requires an EQ or US post-stream slit without velocity relaxation");
  if (close_face_mass && !roi_mass_crossing) {
    const auto fixes = modify->get_fix_by_style("^obmd");
    if (fixes.size() != 1) error->all(FLERR, "Conservative face mass requires one OBMD fix");
    int dim{};
    roi_mass_crossing = static_cast<double *>(fixes.front()->extract("roi_mass_crossing", dim));
    const auto *planes = static_cast<double *>(fixes.front()->extract("roi_mass_planes", dim));
    if (!roi_mass_crossing || !planes ||
        std::abs(planes[0] - (domain->boxlo[0] + intL_hi[0] * dx)) > 1e-8 * dx ||
        std::abs(planes[1] - (domain->boxlo[0] + intR_lo[0] * dx)) > 1e-8 * dx)
      error->all(FLERR, "OBMD ROI cut must coincide with the LB control volume cut");
  }
  if (trace_face_mass && (!std::getenv("MULTIXSCALE_SLIT_Y") ||
                          !coupling.post_stream))
    error->all(FLERR, "Face mass diagnostics require post-stream slit-y coupling");
  if (pressure_offset_md != 0.0 && !impose_normal_flux)
    error->all(FLERR, "pressure_offset_md requires shared normal link flux");
  if (trace_normal_flux && ((flow_mode != "EQ" && flow_mode != "US") ||
      !coupling.post_stream ||
      (impose_normal_flux && std::getenv("MULTIXSCALE_ACOUSTIC_C_MD_LBU"))))
    error->all(FLERR, "Normal link flux requires post-stream EQ or US without a competing acoustic target");
  if (impose_streamed_flux && use_streamed_flux)
    error->all(FLERR, "Select one streamed shear traction mode");
  if ((trace_streamed_flux || use_streamed_flux || impose_streamed_flux) &&
      (flow_mode != "shear" || !coupling.post_stream))
    error->all(FLERR, "Streamed shear traction requires post-stream shear coupling");
  if (trace_shear_budget &&
      (!use_streamed_flux || shear_budget == ShearBudget::Off || impose_streamed_flux))
    error->all(FLERR, "Shear budget trace requires the streamed shear impulse budget");

  if (average_flux || step % nevery == 0) sample_md_slabs();

  const bool write_vtk = vtk_output && (
      (step == 0) ||
      (step <= 20 * nevery && step % nevery == 0) ||
      (step >  20 * nevery && step % (50 * nevery) == 0));

  if (step % (nevery) == 0)
  {
    // *** multixscale: test on-site face reconstruction after streaming.
    // The legacy order collides the imposed stress, then overwrites the
    // reconstructed arrivals with populations streamed from the LB interior.
    if (coupling.post_stream) {
      std::array<double, 2> reservoir_before{};
      if (close_face_mass)
        reservoir_before = lb->slit_reservoir_mass(intL_hi[0], intR_lo[0]);
      integrate_lb();
      std::array<double, 3> left{}, right{};
      if (trace_streamed_flux || use_streamed_flux || impose_streamed_flux || trace_normal_flux ||
          trace_face_mass) {
        std::array<double, 2> left_mass{}, right_mass{};
        left = lb->streamed_momentum_flux(intL_lo[0], trace_face_mass ? &left_mass : nullptr);
        right = lb->streamed_momentum_flux(intR_hi[0], trace_face_mass ? &right_mass : nullptr);
        if (trace_face_mass && comm->me == 0) {
          const double mass_to_md = (rho_md_ref / lbm_density) * dx * dx * dx;
          std::ifstream previous("LBM_FaceMass.out");
          const bool first_record = previous.peek() == std::ifstream::traits_type::eof();
          std::ofstream trace("LBM_FaceMass.out", std::ios::app);
          if (first_record)
            trace << "# step left_into_md left_into_lb right_into_md right_into_lb (MD mass units)\n";
          trace.precision(17);
          trace << step << ' ' << mass_to_md * left_mass[0] << ' '
                << mass_to_md * left_mass[1] << ' ' << mass_to_md * right_mass[1]
                << ' ' << mass_to_md * right_mass[0] << '\n';
        }
      }
      if (trace_shear_budget) {
        trace_shear_storage("stream");
        const std::array<int, 6> cuts{1, intL_lo[0], intL_hi[0], intR_lo[0],
                                      intR_hi[0], params.grid_dimensions[0] - 1};
        const double dt_lb = nevery * update->dt;
        const double impulse_scale = domain->yprd * domain->zprd * rho_md_ref / lbm_density *
                                     dx * dx / dt_lb;
        const double mass_scale = (rho_md_ref / lbm_density) * dx * dx * dx;
        for (std::size_t i = 0; i < cuts.size(); ++i) {
          std::array<double, 2> mass{};
          const auto flux = lb->streamed_momentum_flux(cuts[i], &mass);
          if (comm->me == 0) {
            std::ofstream trace("LBM_ShearBudgetLinks.out", std::ios::app);
            if (trace.tellp() == 0)
              trace << "# step cut_index Jx Jy Jz M_plus_x M_minus_x (MD units)\n";
            trace.precision(17);
            trace << step << ' ' << cuts[i] << ' ' << impulse_scale * flux[2] << ' '
                  << impulse_scale * flux[0] << ' ' << impulse_scale * flux[1] << ' '
                  << mass_scale * mass[0] << ' ' << mass_scale * mass[1] << '\n';
          }
        }
      }
      communicate_lb_ghosts();
      const bool average_link_flux = impose_streamed_flux &&
                                     std::getenv("MULTIXSCALE_AVERAGE_LINK_SHEAR");
      auto left_target_sample = left;
      auto right_target_sample = right;
      if (normal_at_dpd_face) {
        left_target_sample[2] = lb->streamed_momentum_flux(intL_hi[0])[2];
        right_target_sample[2] = lb->streamed_momentum_flux(intR_lo[0])[2];
      }
      // Select the DPD-edge measurement for the shared target. Apply the
      // target using the actual streaming flux at the reservoir actuator.
      interface_flux_planes(average_link_flux || impose_normal_flux ? &left_target_sample : nullptr,
                            average_link_flux || impose_normal_flux ? &right_target_sample : nullptr,
                            impose_normal_flux);
      if (trace_streamed_flux || use_streamed_flux || impose_streamed_flux || trace_normal_flux) {
        const double stress_to_md = rho_md_ref / lbm_density *
                                    std::pow(dx / (nevery * update->dt), 2);
        if (trace_normal_flux) {
          const double left_raw = left[2], right_raw = right[2];
          if (impose_normal_flux) {
            left[2] += lb->impose_streamed_momentum_flux(intL_lo[0], -1,
                {0.0, 0.0, (pxxL_to_obmd - pressure_offset_md) / stress_to_md - left_raw})[2];
            right[2] += lb->impose_streamed_momentum_flux(intR_hi[0], 1,
                {0.0, 0.0, (pxxR_to_obmd - pressure_offset_md) / stress_to_md - right_raw})[2];
          }
          if (comm->me == 0) {
            std::ofstream trace("LBM_StreamedNormalFlux.out", std::ios::app);
            trace.precision(17);
            trace << step << ' ' << (left_raw * stress_to_md + pressure_offset_md) << ' '
                  << (right_raw * stress_to_md + pressure_offset_md) << ' ' << (left[2] * stress_to_md + pressure_offset_md) << ' '
                  << (right[2] * stress_to_md + pressure_offset_md) << ' ' << pxxL_to_obmd << ' '
                  << pxxR_to_obmd << '\n';
          }
        }
        if (impose_streamed_flux) {
          const auto left_change = lb->impose_streamed_momentum_flux(intL_lo[0], -1,
              {pxyL_to_obmd / stress_to_md - left[0],
               pxzL_to_obmd / stress_to_md - left[1]});
          const auto right_change = lb->impose_streamed_momentum_flux(intR_hi[0], 1,
              {pxyR_to_obmd / stress_to_md - right[0],
               pxzR_to_obmd / stress_to_md - right[1]});
          for (int component = 0; component < 2; ++component) {
            left[component] += left_change[component];
            right[component] += right_change[component];
          }
        }
        for (auto &value : left) value *= stress_to_md;
        for (auto &value : right) value *= stress_to_md;
        if (comm->me == 0 && !trace_normal_flux) {
          std::ofstream trace("LBM_StreamedShearFlux.out", std::ios::app);
          trace.precision(17);
          trace << step << ' ' << left[0] << ' ' << right[0] << ' '
                << left[1] << ' ' << right[1] << ' '
                << pxyL_to_obmd << ' ' << pxyR_to_obmd << ' '
                << pxzL_to_obmd << ' ' << pxzR_to_obmd << '\n';
        }
        if (use_streamed_flux) {
          pxyL_to_obmd = left[0];
          pxyR_to_obmd = right[0];
          pxzL_to_obmd = left[1];
          pxzR_to_obmd = right[1];
        }
      }
      if (close_face_mass) apply_closed_slit_mass_balance(reservoir_before);
    } else {
      interface_flux_planes();
      communicate_lb_ghosts();
      integrate_lb();
    }
    communicate_lb_ghosts();
  }

  if (write_vtk) {
    communicate_lb_ghosts();

    lb->write_vtk("vtk_out/velocity");
    lb->write_vtk("vtk_out/density");
  }


if (update->ntimestep % nevery == 0 && !velocity_relaxation_active() &&
    !tangential_relaxation_active()) {
  output();
}
}


void FixWLBLMP::parse_blocks(int narg, char **arg)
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

else if (strcmp(arg[iarg], "coupling") == 0) {
    if (iarg + 1 >= narg) error->all(FLERR, "Missing coupling mode for fix wlblmp");
    equilibrium_coupling = strcmp(arg[iarg + 1], "equilibrium") == 0;
    ultrasound_coupling = strcmp(arg[iarg + 1], "ultrasound") == 0;
    if (!equilibrium_coupling && !ultrasound_coupling)
      error->all(FLERR, "Fix wlblmp coupling expects ultrasound or equilibrium");
    iarg += 2;
}
else if (strcmp(arg[iarg], "average_flux") == 0) {
    if (iarg + 1 >= narg) error->all(FLERR, "Missing average_flux value for fix wlblmp");
    average_flux = utils::logical(FLERR, arg[iarg + 1], false, lmp);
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
else if (strcmp(arg[iarg], "pressure_offset_md") == 0) {
    if (iarg + 1 >= narg) error->all(FLERR, "Missing pressure_offset_md value");
    pressure_offset_md = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (!std::isfinite(pressure_offset_md))
      error->all(FLERR, "pressure_offset_md must be finite");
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
        error->all(FLERR, "Missing vtk value in fix wlblmp (use yes or no)");

    if (strcmp(arg[iarg + 1], "yes") == 0) vtk_output = true;
    else if (strcmp(arg[iarg + 1], "no") == 0) vtk_output = false;
    else error->all(FLERR, "Fix wlblmp vtk must be yes or no");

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

Utils::Vector3i FixWLBLMP::pos_to_cell(const Utils::Vector3d &pos) const
{
  return Utils::Vector3i{
      coord_to_cell_lo(pos[0], 0),
      coord_to_cell_lo(pos[1], 1),
      coord_to_cell_lo(pos[2], 2)};
}

Utils::Vector3i FixWLBLMP::pos_to_cell_hi(const Utils::Vector3d &pos) const
{
  return Utils::Vector3i{
      coord_to_cell_hi(pos[0], 0),
      coord_to_cell_hi(pos[1], 1),
      coord_to_cell_hi(pos[2], 2)};
}

int FixWLBLMP::coord_to_cell_lo(double x, int dim) const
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

int FixWLBLMP::coord_to_cell_hi(double x, int dim) const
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

std::vector<double> FixWLBLMP::compute_md_stress_region(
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

  if (cstress->invoked_peratom != update->ntimestep) {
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
std::vector<double> FixWLBLMP::compute_md_third_moments(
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

std::vector<double> FixWLBLMP::compute_md_fourth_moments(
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

std::array<double,4> FixWLBLMP::compute_md_density_momentum_region(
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

// Accumulate on each rank before reducing once per lattice update.
void FixWLBLMP::sample_md_slabs()
{
  ++flux_samples;
  Region *slabs[2] = {leftMDS_reg, rightMDS_reg};
  const int icompute = modify->find_compute("peratom");
  if (icompute < 0)
    error->all(FLERR, "Fix wlblmp requires: compute peratom all stress/atom NULL");
  auto *cstress = modify->compute[icompute];
  if (!cstress->peratom_flag || cstress->size_peratom_cols < 6)
    error->all(FLERR, "Compute peratom must provide 6 per-atom stress components");
  if (cstress->invoked_peratom != update->ntimestep) {
    cstress->compute_peratom();
    cstress->invoked_flag |= Compute::INVOKED_PERATOM;
  }
  for (int i = 0; i < atom->nlocal; ++i) {
    if (!(atom->mask[i] & groupbit)) continue;
    const auto *x = atom->x[i];
    const double mass = atom->rmass ? atom->rmass[i] : atom->mass[atom->type[i]];
    for (int side = 0; side < 2; ++side) {
      const auto *slab = slabs[side];
      if (x[0] < slab->extent_xlo || x[0] >= slab->extent_xhi ||
          x[1] < slab->extent_ylo || x[1] >= slab->extent_yhi ||
          x[2] < slab->extent_zlo || x[2] >= slab->extent_zhi) continue;
      const int offset = 11 * side;
      for (int k = 0; k < 6; ++k) slab_sums[offset+k] += cstress->array_atom[i][k];
      slab_sums[offset+6] += mass;
      for (int k = 0; k < 3; ++k) slab_sums[offset+7+k] += mass * atom->v[i][k];
      slab_sums[offset+10] += 1.0;
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixWLBLMP::interface_flux_planes(const std::array<double, 3> *left_flux,
                                        const std::array<double, 3> *right_flux,
                                        bool share_normal_flux)
{
  Region *slabs[2] = {leftMDS_reg, rightMDS_reg};
  std::array<double, 22> sampled{};
  MPI_Allreduce(slab_sums.data(), sampled.data(), 22, MPI_DOUBLE, MPI_SUM, world);
  for (auto &value : sampled) value /= flux_samples;
  slab_sums.fill(0.0);
  flux_samples = 0;
  std::array<double,4> md_rho_mom_L{}, md_rho_mom_R{};
  std::array<double,4> *rho_mom[2] = {&md_rho_mom_L, &md_rho_mom_R};
  std::vector<double> *flux[2] = {&md_flux_L, &md_flux_R};
  for (int side = 0; side < 2; ++side) {
    const auto *slab = slabs[side];
    const double volume = (slab->extent_xhi-slab->extent_xlo) *
                          (slab->extent_yhi-slab->extent_ylo) *
                          (slab->extent_zhi-slab->extent_zlo);
    if (volume <= 0.0) error->all(FLERR, "Invalid MD sampling slab volume");
    flux[side]->assign(7, 0.0);
    for (int k = 0; k < 6; ++k) (*flux[side])[k] = -sampled[11*side+k]/volume;
    (*flux[side])[6] = sampled[11*side+10]/volume;
    for (int k = 0; k < 4; ++k) (*rho_mom[side])[k] = sampled[11*side+6+k]/volume;
  }
  const std::vector<double> third_moments_L(10,0.0), third_moments_R(10,0.0);
  const std::vector<double> fourth_moments_L(15,0.0), fourth_moments_R(15,0.0);

  communicate_lb_ghosts();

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
    // The symmetric tensor is stored as xx, yy, zz, xy, xz, yz.
    const double offset = s < 3 ? pressure_offset_md : 0.0;
    md_flux_L_lbu[s] = (md_flux_L[s] - offset) * stress_to_lbu;
    md_flux_R_lbu[s] = (md_flux_R[s] - offset) * stress_to_lbu;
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



  {
    lb->set_moment_tensors(
        CSL_lo, CSL_hi,        // measure here
        intL_lo, intL_hi,      // apply here
        md_flux_L_lbu,
        "West",
        Target_stress_sum_L,
        num_interface_cells_L,
        md_rho_mom_L_lbu,
        third_moments_L_lbu,
        fourth_moments_L_lbu, left_flux, share_normal_flux);

    lb->set_moment_tensors(
        CSR_lo, CSR_hi,        // measure here
        intR_lo, intR_hi,      // apply here
        md_flux_R_lbu,
        "East",
        Target_stress_sum_R,
        num_interface_cells_R,
        md_rho_mom_R_lbu,
        third_moments_R_lbu,
        fourth_moments_R_lbu, right_flux, share_normal_flux);
  }

if (num_interface_cells_L == 0 || num_interface_cells_R == 0)
    error->all(FLERR, "No interface cells found while averaging LBM stress");

  // multixscale: Target_stress_sum_L/R hold the averaged traction targets (in LBU).
  // Convert directly to MD units for OBMD.
  pxxL_to_obmd = Target_stress_sum_L[0] * stress_to_md + pressure_offset_md;
  pxxR_to_obmd = Target_stress_sum_R[0] * stress_to_md + pressure_offset_md;

  pxyL_to_obmd = Target_stress_sum_L[3] * stress_to_md;
  pxyR_to_obmd = Target_stress_sum_R[3] * stress_to_md;

  pxzL_to_obmd = Target_stress_sum_L[4] * stress_to_md;
  pxzR_to_obmd = Target_stress_sum_R[4] * stress_to_md;
  if (comm->me == 0 && std::getenv("MULTIXSCALE_TRACE_HANDOFF")) {
    std::ofstream trace("MDLBM_TractionPublished.out", std::ios::app);
    trace.precision(17);
    trace << update->ntimestep << ' ' << pxxL_to_obmd << ' ' << pxxR_to_obmd << ' '
          << pxyL_to_obmd << ' ' << pxyR_to_obmd << ' '
          << pxzL_to_obmd << ' ' << pxzR_to_obmd << '\n';
  }


  // *** multixscale: record the source and returned normal momentum flux
  // at the same update. The bridge returns their arithmetic mean.
  // *** multixscale: this inference applies only to the arithmetic blend.
  const bool acoustic = flow_mode == "US" && std::getenv("MULTIXSCALE_ACOUSTIC_C_MD_LBU");
  if (!acoustic && comm->me == 0 && std::getenv("MULTIXSCALE_TRACE")) {
    std::ofstream trace("MD_LB_Traction.out", std::ios::app);
    trace.precision(17);
    for (int side = 0; side < 2; ++side) {
      const double md = (*flux[side])[0];
      const double target = side == 0 ? pxxL_to_obmd : pxxR_to_obmd;
      const auto &state = *rho_mom[side];
      trace << update->ntimestep << ' ' << side << ' ' << md << ' '
            << 2.0 * target - md << ' ' << target << ' ' << state[0]
            << ' ' << state[1] << '\n';
    }
  }
}


void *FixWLBLMP::extract(const char *str, int &dim)
{
  dim = 0;
  if (relaxation_via_obmd && strcmp(str, "relaxation_force_left") == 0)
    return obmd_relaxation_force[0].data();
  if (relaxation_via_obmd && strcmp(str, "relaxation_force_right") == 0)
    return obmd_relaxation_force[1].data();
  if (strcmp(str, "pxxL_to_obmd") == 0) return &pxxL_to_obmd;
  if (strcmp(str, "pxxR_to_obmd") == 0) return &pxxR_to_obmd;
  if (strcmp(str, "pxyL_to_obmd") == 0) return &pxyL_to_obmd;
  if (strcmp(str, "pxyR_to_obmd") == 0) return &pxyR_to_obmd;
  if (strcmp(str, "pxzL_to_obmd") == 0) return &pxzL_to_obmd;
  if (strcmp(str, "pxzR_to_obmd") == 0) return &pxzR_to_obmd;
  return nullptr;
}


void FixWLBLMP::output_lbm_x_profile()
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
  {
    MPI_Allreduce(local_rho_sum.data(),rho_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(local_ux_sum.data(),ux_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(local_uy_sum.data(),uy_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(local_uz_sum.data(),uz_sum.data(),gx,MPI_DOUBLE,MPI_SUM,world);
    MPI_Allreduce(local_count.data(),count.data(),gx,MPI_INT64_T,MPI_SUM,world);
  }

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
    // Global lattice mass in lattice units, including MD_middle cells. This
    // diagnostic is distinct from physical MD mass and from reservoir mass.
    if (std::getenv("LB_COUPLING_DIAGNOSTICS")) {
      double total_lattice_mass = 0.0;
      double reservoir_lattice_mass = 0.0;
      for (int ix = 0; ix < gx; ++ix) {
        total_lattice_mass += rho_sum[ix];
        if (ix < intL_hi[0] || ix >= intR_lo[0])
          reservoir_lattice_mass += rho_sum[ix];
      }
      std::ofstream mass_log("LBM_Mass.out", std::ios::app);
      mass_log.precision(17);
      mass_log << update->ntimestep << ' ' << total_lattice_mass << ' '
               << reservoir_lattice_mass << '\n';
    }
  }
}


