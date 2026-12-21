#include "eq_interface_cuda.h"
#include <core/cell/CellInterval.h>
#include <gpu/GPUField.h>
#include <gpu/GPUWrapper.h>
#include <thrust/device_vector.h>

namespace walberla {
namespace {
struct Extent {
  cell_idx_t nx, ny, nz, sx, sy, sz, sf;
  __device__ cell_idx_t offset(cell_idx_t i) const {
    return (i % nx) * sx + ((i / nx) % ny) * sy + (i / (nx * ny)) * sz;
  }
};

constexpr unsigned threads_per_block = 128;
__global__ void measure(const double *data, Extent e, double *sum) {
  const cell_idx_t i = blockIdx.x * blockDim.x + threadIdx.x;
  double moment[6] = {};
  if (i < e.nx * e.ny * e.nz) {
    const auto *pdf = data + e.offset(i);
    // D3Q19 raw stress rows in the live CPU transform.
    const double nw = pdf[7*e.sf], ne = pdf[8*e.sf], sw = pdf[9*e.sf], se = pdf[10*e.sf];
    const double tw = pdf[13*e.sf], te = pdf[14*e.sf], bw = pdf[17*e.sf], be = pdf[18*e.sf];
    const double tn = pdf[11*e.sf], ts = pdf[12*e.sf], bn = pdf[15*e.sf], bs = pdf[16*e.sf];
    moment[0] = pdf[3*e.sf] + pdf[4*e.sf] + nw + ne + sw + se + tw + te + bw + be;
    moment[1] = pdf[1*e.sf] + pdf[2*e.sf] + nw + ne + sw + se + tn + ts + bn + bs;
    moment[2] = pdf[5*e.sf] + pdf[6*e.sf] + tn + ts + tw + te + bn + bs + bw + be;
    moment[3] = -nw + ne + sw - se;
    moment[4] = -tw + te + bw - be;
    moment[5] = tn - ts - bn + bs;
  }
  // Reduce each stress component within a warp before accumulating.
  for (unsigned component = 0; component < 6; ++component) {
    for (int delta = 16; delta > 0; delta /= 2)
      moment[component] += __shfl_down_sync(0xffffffff, moment[component], delta);
    if (threadIdx.x % 32 == 0) atomicAdd(sum + component, moment[component]);
  }
}

struct Target { double xx, xy, xz, xxyy, xxzz; };
__global__ void reconstruct(double *data, Extent e, bool east, Target target) {
  const cell_idx_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= e.nx * e.ny * e.nz) return;
  auto *pdf = data + e.offset(i);
  const int side = east ? 1 : 0;
  const double sign = east ? 1.0 : -1.0;
  const int known = 1 - side;
  const double yplus = pdf[(7+known)*e.sf], yminus = pdf[(9+known)*e.sf];
  const double zplus = pdf[(13+known)*e.sf], zminus = pdf[(17+known)*e.sf];
  // Residuals after subtracting contributions from the five opposite links.
  // Links with cx = 0 contribute zero to all five constrained moments.
  const double xx = target.xx - (pdf[(3+known)*e.sf] + yplus + yminus + zplus + zminus);
  const double xy = target.xy + sign * (yplus - yminus);
  const double xz = target.xz + sign * (zplus - zminus);
  const double yy = target.xxyy - (yplus + yminus);
  const double zz = target.xxzz - (zplus + zminus);
  pdf[(3+side)*e.sf] = xx - yy - zz;
  pdf[(7+side)*e.sf] = 0.5 * (yy + sign * xy);
  pdf[(9+side)*e.sf] = 0.5 * (yy - sign * xy);
  pdf[(13+side)*e.sf] = 0.5 * (zz + sign * xz);
  pdf[(17+side)*e.sf] = 0.5 * (zz - sign * xz);
}

Extent extent(const gpu::GPUField<double> &pdf, const CellInterval &ci) {
  return {cell_idx_c(ci.xSize()), cell_idx_c(ci.ySize()), cell_idx_c(ci.zSize()),
          pdf.xStride(), pdf.yStride(), pdf.zStride(), pdf.fStride()};
}
unsigned grid(const CellInterval &ci) {
  return static_cast<unsigned>((ci.numCells() + threads_per_block - 1) / threads_per_block);
}
} // namespace

std::array<double, 6> measure_eq_face_cuda(const gpu::GPUField<double> &pdf,
                                          const CellInterval &ci) {
  thrust::device_vector<double> device(6, 0.0);
  double *sum = thrust::raw_pointer_cast(device.data());
  measure<<<grid(ci), threads_per_block>>>(pdf.dataAt(ci.xMin(), ci.yMin(), ci.zMin(), 0),
                                            extent(pdf, ci), sum);
  WALBERLA_GPU_CHECK(gpuGetLastError())
  std::array<double, 6> host{};
  WALBERLA_GPU_CHECK(gpuMemcpy(host.data(), sum, sizeof(host), gpuMemcpyDeviceToHost))
  return host;
}

void reconstruct_eq_face_cuda(gpu::GPUField<double> &pdf, const CellInterval &ci,
                              bool east, std::array<double, 5> values) {
  const Target target{values[0], values[1], values[2], values[3], values[4]};
  reconstruct<<<grid(ci), threads_per_block>>>(pdf.dataAt(ci.xMin(), ci.yMin(), ci.zMin(), 0),
                                                extent(pdf, ci), east, target);
  WALBERLA_GPU_CHECK(gpuGetLastError())
  WALBERLA_GPU_CHECK(gpuDeviceSynchronize())
}
} // namespace walberla
