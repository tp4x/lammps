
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

#ifdef FIX_CLASS
FixStyle(wlblmp/nocoup,FixWlblmpNoCoup);
#else

#ifndef LMP_FIX_WLBLMP_NOCOUP_H
#define LMP_FIX_WLBLMP_NOCOUP_H

#include "fix.h"
#include "tests_common_lb.hpp"
#include "region.h"
#include <string>
#include <array>
#include <memory>
#include <vector>

//namespace walberla {
//class Environment;
//}  

namespace LAMMPS_NS {

class FixWlblmpNoCoup : public Fix {
 public:

  FixWlblmpNoCoup(class LAMMPS *, int, char **);

  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;
  void end_of_step() override;
std::vector<double> compute_md_stress_region(
    double xlo_region, double xhi_region,
    double ylo_region, double yhi_region,
    double zlo_region, double zhi_region);

  std::vector<double> compute_md_third_moments(
    double xlo_region, double xhi_region,
    double ylo_region, double yhi_region,
    double zlo_region, double zhi_region);

  std::vector<double> compute_md_fourth_moments(
    double xlo_region, double xhi_region,
    double ylo_region, double yhi_region,
    double zlo_region, double zhi_region);

  std::array<double,4> compute_md_density_momentum_region(
    double xlo_region, double xhi_region,
    double ylo_region, double yhi_region,
    double zlo_region, double zhi_region);
 protected:

  //void options(int, char **);
  int nevery, lbm_seed;

  double dx, lbm_kbt, lbm_viscosity, lbm_density;

  std::string flow_mode;
  double rho_md_ref = 3.0; // MD mass density, not particle number density
  double us_amplitude_md = 0.0, us_frequency_md = 0.0, shear_velocity_md = 0.0;
  bool us_configured = false, shear_configured = false;
  bool vtk_output = false;
  bool gpu_backend = false;

  Utils::Vector3i CSL_lo, CSL_hi, CSR_lo, CSR_hi;
  Utils::Vector3i intL_lo, intL_hi, intR_lo, intR_hi;
  Utils::Vector3i mdL_lo, mdL_hi, mdR_lo, mdR_hi;
  
  Region *leftinterface_reg = nullptr;
  Region *rightinterface_reg = nullptr;
  Region *leftMDS_reg = nullptr;
  Region *rightMDS_reg = nullptr;
  
  LBTestParameters params;
  std::shared_ptr<LBWalberlaBase> lb;
  LbGeneratorVector gen;

  Utils::Vector3i pos_to_cell(const Utils::Vector3d &pos) const;
  Utils::Vector3i pos_to_cell_hi(const Utils::Vector3d &pos) const;

  int coord_to_cell_lo(double x, int dim) const;
  int coord_to_cell_hi(double x, int dim) const;



  void parse_blocks(int, char **);
  void interface_flux_planes();
  void *extract(const char *str, int &dim) override;

  void output(); 
  void output_lbm_x_profile();


    
  std::vector<double> md_flux_L;
  std::vector<double> md_flux_R;
  std::shared_ptr<VTKHandle> vtk_velocity;
  std::shared_ptr<VTKHandle> vtk_density;
  
  double pxxL_to_obmd;
  double pxxR_to_obmd;
  double pxyL_to_obmd;
  double pxyR_to_obmd;
  double pxzL_to_obmd;
  double pxzR_to_obmd;

};

}    // namespace LAMMPS_NS

#endif
#endif
