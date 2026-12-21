// Generated from the current double-precision CPU wall equations.
#include "eq_wall_cuda.h"
#include <gpu/GPUField.h>
#include <gpu/GPUWrapper.h>

namespace walberla {
namespace {
struct Plane {
  double *data;
  cell_idx_t sy, sz, sf;
  __device__ double &get(cell_idx_t, cell_idx_t y, cell_idx_t z, cell_idx_t q) const {
    return data[y * sy + z * sz + q * sf];
  }
};
template <typename PdfField>
__device__ inline void apply_xlo_wall(PdfField &pdf,
                           const cell_idx_t x,
                           const cell_idx_t y,
                           const cell_idx_t z,
                           const double uy)
{
  // xlo wall: unknown incoming PDFs have cx > 0:
  // {4, 8, 10, 14, 18}

  const double f0  = pdf.get(x, y, z, 0);
  const double f1  = pdf.get(x, y, z, 1);
  const double f2  = pdf.get(x, y, z, 2);
  const double f3  = pdf.get(x, y, z, 3);
  const double f5  = pdf.get(x, y, z, 5);
  const double f6  = pdf.get(x, y, z, 6);
  const double f7  = pdf.get(x, y, z, 7);
  const double f9  = pdf.get(x, y, z, 9);
  const double f11 = pdf.get(x, y, z, 11);
  const double f12 = pdf.get(x, y, z, 12);
  const double f13 = pdf.get(x, y, z, 13);
  const double f15 = pdf.get(x, y, z, 15);
  const double f16 = pdf.get(x, y, z, 16);
  const double f17 = pdf.get(x, y, z, 17);

  const double rho =
      f0 + f1 + f2 + f5 + f6
      + f11 + f12 + f15 + f16
      + 2.0 * (f3 + f7 + f9 + f13 + f17);

  const double uy2 = uy * uy;

  const double f8_new =
      rho * (1.0 / 6.0 + 0.5 * uy + 0.5 * uy2)
      - f1 - f7 - f11 - f15;

  const double f10_new =
      rho * (1.0 / 6.0 - 0.5 * uy + 0.5 * uy2)
      - f2 - f9 - f12 - f16;

  const double f14_new =
      rho * (1.0 / 6.0)
      - f5 - f11 - f12 - f13;

  const double f18_new =
      rho * (1.0 / 6.0)
      - f6 - f15 - f16 - f17;

  const double f4_new =
      f3 + f7 + f9 + f13 + f17
      - f8_new - f10_new - f14_new - f18_new;

  pdf.get(x, y, z, 4)  = f4_new;
  pdf.get(x, y, z, 8)  = f8_new;
  pdf.get(x, y, z, 10) = f10_new;
  pdf.get(x, y, z, 14) = f14_new;
  pdf.get(x, y, z, 18) = f18_new;
}


template <typename PdfField>
__device__ inline void apply_xhi_wall(PdfField &pdf,
                           const cell_idx_t x,
                           const cell_idx_t y,
                           const cell_idx_t z,
                           const double uy)
{
  // xhi wall: unknown incoming PDFs have cx < 0:
  // {3, 7, 9, 13, 17}

  const double f0  = pdf.get(x, y, z, 0);
  const double f1  = pdf.get(x, y, z, 1);
  const double f2  = pdf.get(x, y, z, 2);
  const double f4  = pdf.get(x, y, z, 4);
  const double f5  = pdf.get(x, y, z, 5);
  const double f6  = pdf.get(x, y, z, 6);
  const double f8  = pdf.get(x, y, z, 8);
  const double f10 = pdf.get(x, y, z, 10);
  const double f11 = pdf.get(x, y, z, 11);
  const double f12 = pdf.get(x, y, z, 12);
  const double f14 = pdf.get(x, y, z, 14);
  const double f15 = pdf.get(x, y, z, 15);
  const double f16 = pdf.get(x, y, z, 16);
  const double f18 = pdf.get(x, y, z, 18);

  const double rho =
      f0 + f1 + f2 + f5 + f6
      + f11 + f12 + f15 + f16
      + 2.0 * (f4 + f8 + f10 + f14 + f18);

  const double uy2 = uy * uy;

  const double f7_new =
      rho * (1.0 / 6.0 + 0.5 * uy + 0.5 * uy2)
      - f1 - f8 - f11 - f15;

  const double f9_new =
      rho * (1.0 / 6.0 - 0.5 * uy + 0.5 * uy2)
      - f2 - f10 - f12 - f16;

  const double f13_new =
      rho * (1.0 / 6.0)
      - f5 - f11 - f12 - f14;

  const double f17_new =
      rho * (1.0 / 6.0)
      - f6 - f15 - f16 - f18;

  const double f3_new =
      f4 + f8 + f10 + f14 + f18
      - f7_new - f9_new - f13_new - f17_new;

  pdf.get(x, y, z, 3)  = f3_new;
  pdf.get(x, y, z, 7)  = f7_new;
  pdf.get(x, y, z, 9)  = f9_new;
  pdf.get(x, y, z, 13) = f13_new;
  pdf.get(x, y, z, 17) = f17_new;
}

__global__ void wall(Plane pdf, cell_idx_t ny, cell_idx_t nz, bool right, double uy) {
  const cell_idx_t y = blockIdx.x * blockDim.x + threadIdx.x;
  const cell_idx_t z = blockIdx.y * blockDim.y + threadIdx.y;
  if (y >= ny || z >= nz) return;
  if (right) apply_xhi_wall(pdf, 0, y, z, uy);
  else apply_xlo_wall(pdf, 0, y, z, uy);
}
} // namespace

void apply_eq_wall_cuda(gpu::GPUField<double> &pdf, cell_idx_t x, bool right, double uy) {
  const dim3 threads(16, 8);
  const dim3 blocks((pdf.ySize() + threads.x - 1) / threads.x,
                    (pdf.zSize() + threads.y - 1) / threads.y);
  Plane plane{pdf.dataAt(x, 0, 0, 0), pdf.yStride(), pdf.zStride(), pdf.fStride()};
  wall<<<blocks, threads>>>(plane, cell_idx_c(pdf.ySize()), cell_idx_c(pdf.zSize()), right, uy);
  WALBERLA_GPU_CHECK(gpuGetLastError())
  WALBERLA_GPU_CHECK(gpuDeviceSynchronize())
}
} // namespace walberla
