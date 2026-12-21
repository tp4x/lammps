/*
 * Copyright (C) 2019-2023 The ESPResSo project
 *
 * This file is part of ESPResSo.
 *
 * ESPResSo is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * ESPResSo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

/**
 * @file
 * @ref LBWalberlaBase provides the public interface of the LB
 * waLBerla bridge. It relies on type erasure to hide the waLBerla
 * implementation details from the ESPResSo core. It is implemented
 * by @ref walberla::LBWalberlaImpl.
 */

#include <walberla_bridge/LatticeModel.hpp>
#include <walberla_bridge/lattice_boltzmann/LeesEdwardsPack.hpp>

#include <utils/Vector.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>
#include <string>

/** @brief Interface of a lattice-based fluid model. */
class LBWalberlaBase : public LatticeModel {
public:
  ~LBWalberlaBase() override = default;

  // Keep the original defaults for callers without an explicit coupling setup.
  struct CouplingOptions {
    bool post_stream = std::getenv("MULTIXSCALE_POST_STREAM") != nullptr;
    bool second_order = std::getenv("MULTIXSCALE_SECOND_ORDER_FACE") != nullptr;
    bool tapered = std::getenv("MULTIXSCALE_TAPERED_FACE_RELAXATION") != nullptr;
    bool wide_left = std::getenv("MULTIXSCALE_WIDE_LEFT_FACE_RELAXATION") != nullptr;
    bool onsite_inlet = std::getenv("MULTIXSCALE_US_ONSITE_INLET") != nullptr;
    bool extrapolate_right = std::getenv("MULTIXSCALE_RIGHT_EXTRAPOLATION_OUTFLOW") != nullptr;
  };

  void set_coupling_options(CouplingOptions const &options) { m_coupling = options; }

protected:
  CouplingOptions m_coupling;

public:

  /**
   * @brief Integrate LB for one time step.
   * The ghost layer may be out-of-date after integration.
   * Call @ref ghost_communication() to refresh them before
   * calling any getter function that reads from the halo region.
   */
  virtual void integrate() = 0;
  // Mean signed fluxes of y, z, and x momentum across the full yz plane.
  virtual std::array<double, 3> streamed_momentum_flux(
      int right_x, std::array<double, 2> *crossing_mass = nullptr) const = 0;
  virtual std::array<double, 3> impose_streamed_momentum_flux(
      int right_x, int into_reservoir, std::array<double, 3> const &flux_delta) = 0;



  // Fluid-cell mass at x < left_cut and x >= right_cut, in lattice units.
  virtual std::array<double, 2> slit_reservoir_mass(int left_cut, int right_cut) const = 0;
  struct SlitExteriorMass {
    std::array<double, 2> stock_change{};
    std::array<double, 2> from_interior{};
  };
  // Last US tick, before/after end-row storage and raw adjacent streaming.
  virtual SlitExteriorMass slit_exterior_mass() const = 0;
  // Apply mass to a single plane without changing local momentum or second moments.
  virtual double add_slit_rest_mass(int global_x, double mass) = 0;

  /** @brief Perform a full ghost communication. */
  virtual void ghost_communication() = 0;

  /** @brief Perform a ghost communication of the PDF field. */
  virtual void ghost_communication_pdf() = 0;

  /** @brief Perform a ghost communication of the velocity field. */
  virtual void ghost_communication_vel() = 0;

  /** @brief Perform a ghost communication of the last applied forces field. */
  virtual void ghost_communication_laf() = 0;

  /** @brief Accumulate x-profile sums over owned cells, excluding halos.
   *
   * All output vectors are reset to the global x dimension. Density and
   * velocity use the same accessors as the node getters. Cells with nonfinite
   * density are skipped, including their velocity and count contributions.
   * This method performs no MPI reduction or ghost communication.
   */
  virtual void get_local_x_profile(
      std::vector<double> &rho_sum, std::vector<double> &ux_sum,
      std::vector<double> &uy_sum, std::vector<double> &uz_sum,
      std::vector<std::int64_t> &count) const = 0;

  /** @brief Number of discretized velocities in the PDF. */
  virtual std::size_t stencil_size() const noexcept = 0;

  /** @brief Whether kernels use double-precision floating point numbers. */
  [[nodiscard]] virtual bool is_double_precision() const noexcept = 0;

  /** @brief Get interpolated velocities at a position. */
  virtual std::optional<Utils::Vector3d>
  get_velocity_at_pos(Utils::Vector3d const &position,
                      bool consider_points_in_halo = false) const = 0;

  /** @brief Get interpolated velocities at positions. */
  virtual std::vector<Utils::Vector3d>
  get_velocities_at_pos(std::vector<Utils::Vector3d> const &pos) = 0;

  /** @brief Get interpolated densities at a position. */
  virtual std::optional<double>
  get_density_at_pos(Utils::Vector3d const &position,
                     bool consider_points_in_halo = false) const = 0;

  /**
   * @brief Interpolate a force to the stored forces to be applied on nodes
   * in the next time step.
   */
  virtual bool add_force_at_pos(Utils::Vector3d const &position,
                                Utils::Vector3d const &force) = 0;

  /**
   * @brief Interpolate forces to the stored forces to be applied on nodes
   * in the next time step.
   */
  virtual void
  add_forces_at_pos(std::vector<Utils::Vector3d> const &positions,
                    std::vector<Utils::Vector3d> const &forces) = 0;

  /** @brief Get stored force to be applied on node in the next time step. */
  virtual std::optional<Utils::Vector3d>
  get_node_force_to_be_applied(Utils::Vector3i const &node) const = 0;

  /** @brief Get stored force that was applied on node in the last time step. */
  virtual std::optional<Utils::Vector3d>
  get_node_last_applied_force(Utils::Vector3i const &node,
                              bool consider_ghosts = false) const = 0;

  /** @brief Set stored force that was applied on node in the last time step. */
  virtual bool set_node_last_applied_force(Utils::Vector3i const &node,
                                           Utils::Vector3d const &force) = 0;

  /** @brief Get stored force that was applied on slice in the last time step.
   */
  virtual std::vector<double>
  get_slice_last_applied_force(Utils::Vector3i const &lower_corner,
                               Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Set stored force that was applied on slice in the last time step.
   */
  virtual void
  set_slice_last_applied_force(Utils::Vector3i const &lower_corner,
                               Utils::Vector3i const &upper_corner,
                               std::vector<double> const &force) = 0;

  /** @brief Get node population. */
  virtual std::optional<std::vector<double>>
  get_node_population(Utils::Vector3i const &node,
                      bool consider_ghosts = false) const = 0;

  /** @brief Set node population. */
  virtual bool set_node_population(Utils::Vector3i const &node,
                                   std::vector<double> const &population) = 0;

  /** @brief Get slice population. */
  virtual std::vector<double>
  get_slice_population(Utils::Vector3i const &lower_corner,
                       Utils::Vector3i const &upper_corner) const = 0;
  
  /** @brief Set slice population. */
  virtual void set_slice_population(Utils::Vector3i const &lower_corner,
                                    Utils::Vector3i const &upper_corner,
                                    std::vector<double> const &population) = 0;
  

  virtual void enable_boundary_handling() = 0;
  /**
   * @brief Replace stress-tensor moments and reconstruct PDFs on a slice.
   *
   * For each cell in [lower_corner, upper_corner):
   *   1. Read 19 PDFs
   *   2. Forward-transform to 19 raw moments via lbmpy moment matrix
   *   3. Replace moments 4–9 (stress tensor) with the supplied target values
   *   4. Back-transform to reconstruct 19 PDFs
   *
   * @param lower_corner       Lower inclusive corner of the slab.
   * @param upper_corner       Upper exclusive corner of the slab.
   * @param md_stress          Flattened MD stress tensors, 6 doubles per cell
   *                           in order [xx, yy, zz, xy, xz, yz].
   *                           Cell ordering: x-slowest, z-fastest.
   *                           m4/m7/m8 target = 0.5*(LBM + MD).
   * @param md_third_moments   10 components of MD 3rd-order velocity moment
   *                           tensor (in LBU), indexed:
   *                           [xxx,xxy,xxz,xyy,xyz,xzz,yyy,yyz,yzz,zzz]
   *                           Components [1,2,3,5,7,8] map to LBM m10-m15.
   * @param md_fourth_moments  15 components of MD 4th-order velocity moment
   *                           tensor (in LBU), indexed:
   *                           [xxxx,xxxy,...,zzzz]
   *                           Components [3,5,12] map to LBM m16-m18.
   * @param md_momentum        3-component MD momentum density [jx, jy, jz] (in LBU).
   *                           Maps to LBM m1/m2/m3; used for edge and corner cells.
   */
virtual void set_moment_tensors(
    Utils::Vector3i const &measure_lower,
    Utils::Vector3i const &measure_upper,
    Utils::Vector3i const &apply_lower,
    Utils::Vector3i const &apply_upper,
    std::vector<double> const &md_stress,
    std::string const &boundary,
    std::array<double,6> &lbm_stress_sum,
    int64_t &num_interface_cells,
    std::array<double,4> const &md_rho_momentum,
    std::vector<double> const &md_third_moments,
    std::vector<double> const &md_fourth_moments,
    std::array<double, 3> const *streamed_flux = nullptr,
    bool share_normal_flux = false) = 0;

  struct FaceImpulse {
    double mass{};
    double velocity_before{};
    double requested{};
    double applied{};
    double min_axial_pdf{};
    std::optional<double> face_velocity_change;
    double left_face_derivative_after{}; // lattice velocity per lattice spacing
  };

  // Apply a mass-neutral axial impulse over the owned cells of a face.
  // Arguments and result are in lattice units (total mass and momentum).
  virtual FaceImpulse relax_face_velocity(
      Utils::Vector3i const &lower, Utils::Vector3i const &upper,
      double md_mass, double md_velocity, double fraction,
      int reservoir_direction, bool paired_face, int component) = 0;

  /** @brief Select flow mode: "shear" or "US". */
  virtual void set_flow_mode(std::string const &mode) = 0;
  // Driving parameters in lattice units; shear is the signed upper-wall speed.
  virtual void set_x_pressure_traction(double xy_flux_lbu, int64_t md_step) = 0;
  virtual void set_flow_parameters(double amplitude, double frequency, double shear) = 0;
  virtual void apply_x_moving_wall_bc(double uy_xlo, double uy_xhi) = 0;
  
  /** @brief Get node velocity. */
  virtual std::optional<Utils::Vector3d>
  get_node_velocity(Utils::Vector3i const &node,
                    bool consider_ghosts = false) const = 0;

  /** @brief Set node velocity. */
  virtual bool set_node_velocity(Utils::Vector3i const &node,
                                 Utils::Vector3d const &v) = 0;

  /** @brief Get slice velocity. */
  virtual std::vector<double>
  get_slice_velocity(Utils::Vector3i const &lower_corner,
                     Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Set slice velocity. */
  virtual void set_slice_velocity(Utils::Vector3i const &lower_corner,
                                  Utils::Vector3i const &upper_corner,
                                  std::vector<double> const &velocity) = 0;

  /** @brief Get node density. */
  virtual std::optional<double>
  get_node_density(Utils::Vector3i const &node,
                   bool consider_ghosts = false) const = 0;

  /** @brief Set node density. */
  virtual bool set_node_density(Utils::Vector3i const &node,
                                double density) = 0;

  /** @brief Get slice density. */
  virtual std::vector<double>
  get_slice_density(Utils::Vector3i const &lower_corner,
                    Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Set slice density. */
  virtual void set_slice_density(Utils::Vector3i const &lower_corner,
                                 Utils::Vector3i const &upper_corner,
                                 std::vector<double> const &density) = 0;

  /** @brief Get node velocity boundary conditions. */
  virtual std::optional<Utils::Vector3d>
  get_node_velocity_at_boundary(Utils::Vector3i const &node,
                                bool consider_ghosts = false) const = 0;

  /** @brief Set node velocity boundary conditions. */
  virtual bool
  set_node_velocity_at_boundary(Utils::Vector3i const &node,
                                Utils::Vector3d const &velocity) = 0;

  /** @brief Get slice velocity boundary conditions. */
  virtual std::vector<std::optional<Utils::Vector3d>>
  get_slice_velocity_at_boundary(Utils::Vector3i const &lower_corner,
                                 Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Set slice velocity boundary conditions. */
  virtual void set_slice_velocity_at_boundary(
      Utils::Vector3i const &lower_corner, Utils::Vector3i const &upper_corner,
      std::vector<std::optional<Utils::Vector3d>> const &velocity) = 0;

  /** @brief Get (stored) force applied on node due to boundary condition. */
  virtual std::optional<Utils::Vector3d>
  get_node_boundary_force(Utils::Vector3i const &node) const = 0;

  /** @brief Remove a node from the boundaries. */
  virtual bool remove_node_from_boundary(Utils::Vector3i const &node) = 0;

  /** @brief Check if node has velocity boundary conditions. */
  virtual std::optional<bool>
  get_node_is_boundary(Utils::Vector3i const &node,
                       bool consider_ghosts = false) const = 0;

  /** @brief Check if slice has velocity boundary conditions. */
  virtual std::vector<bool>
  get_slice_is_boundary(Utils::Vector3i const &lower_corner,
                        Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Rebuild the UBB field. This is an expensive operation. */
  virtual void reallocate_ubb_field() = 0;

  /** @brief Clear the boundary flag field and the UBB field. */
  virtual void clear_boundaries() = 0;

  /** @brief Update boundary conditions from a rasterized shape. */
  virtual void update_boundary_from_shape(std::vector<int> const &,
                                          std::vector<double> const &) = 0;

  /** @brief Configure the default collision model. */
  virtual void set_collision_model(double kT, unsigned int seed) = 0;

  /** @brief Configure a thermalized collision model for Lees-Edwards. */
  virtual void
  set_collision_model(std::unique_ptr<LeesEdwardsPack> &&lees_edwards_pack) = 0;

  /** @brief Check Lees-Edwards boundary conditions. */
  virtual void check_lebc(unsigned int shear_direction,
                          unsigned int shear_plane_normal) const = 0;

  /** @brief Get node pressure tensor. */
  virtual std::optional<Utils::VectorXd<9>>
  get_node_pressure_tensor(Utils::Vector3i const &node) const = 0;

  /** @brief Get slice pressure tensor. */
  virtual std::vector<double>
  get_slice_pressure_tensor(Utils::Vector3i const &lower_corner,
                            Utils::Vector3i const &upper_corner) const = 0;

  /** @brief Calculate average pressure tensor of the local domain. */
  virtual Utils::VectorXd<9> get_pressure_tensor() const = 0;

  /** @brief Calculate momentum of the local domain. */
  virtual Utils::Vector3d get_momentum() const = 0;

  /** @brief Set a global external force. */
  virtual void set_external_force(Utils::Vector3d const &ext_force) = 0;

  /** @brief Get the global external force. */
  virtual Utils::Vector3d get_external_force() const noexcept = 0;

  /** @brief Set the fluid viscosity. */
  virtual void set_viscosity(double viscosity) = 0;

  /** @brief Get the fluid viscosity. */
  virtual double get_viscosity() const noexcept = 0;

  /** @brief Get the fluid density. */
  virtual double get_density() const noexcept = 0;

  /** @brief Get the fluid temperature (if thermalized). */
  virtual double get_kT() const noexcept = 0;

  /** @brief Get the RNG seed (if thermalized). */
  virtual unsigned int get_seed() const noexcept = 0;

  /** @brief Set the RNG counter (if thermalized). */
  [[nodiscard]] virtual std::optional<uint64_t> get_rng_state() const = 0;

  /** @brief Set the RNG counter (if thermalized). */
  virtual void set_rng_state(uint64_t counter) = 0;

  /** @brief Get the velocity field id */
  [[nodiscard]] virtual std::size_t get_velocity_field_id() const noexcept = 0;

  /** @brief Get the force field id */
  [[nodiscard]] virtual std::size_t get_force_field_id() const noexcept = 0;

  /** @brief Get whether the kernels run on GPUs. */
  [[nodiscard]] virtual bool is_gpu() const noexcept = 0;
};
