#pragma once
#include <core/DataTypes.h>
namespace walberla {
namespace gpu { template <typename T> class GPUField; }
void apply_eq_wall_cuda(gpu::GPUField<double> &, cell_idx_t x, bool right, double uy);
}
