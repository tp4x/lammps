#pragma once
#include <array>
#include <core/DataTypes.h>
#include <core/cell/CellInterval.h>

namespace walberla {
namespace gpu { template <typename T> class GPUField; }

std::array<double, 6> measure_eq_face_cuda(const gpu::GPUField<double> &, const CellInterval &);
void reconstruct_eq_face_cuda(gpu::GPUField<double> &, const CellInterval &, bool east,
                              std::array<double, 5>);
}
