#include "momentum_flux_out.h"

#ifndef FUNC_PREFIX
#define FUNC_PREFIX
#endif

#ifndef RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#else
#define RESTRICT
#endif
#endif

#include <cstdint>

extern "C" FUNC_PREFIX void momentum_flux_out_kernel(
    double const *RESTRICT data_f,
    double *RESTRICT data_out,
    int64_t const size_f_0,
    int64_t const size_f_1,
    int64_t const size_f_2,
    int64_t const stride_f_0,
    int64_t const stride_f_1,
    int64_t const stride_f_2,
    int64_t const stride_f_3,
    int64_t const out_base_cell,
    int64_t const out_cell_stride_0,
    int64_t const out_cell_stride_1,
    int64_t const out_cell_stride_2) {
#pragma omp parallel
  {
#pragma omp for schedule(static)
    for (int64_t ctr_0 = 0; ctr_0 < size_f_0; ctr_0 += 1) {
      for (int64_t ctr_1 = 0; ctr_1 < size_f_1; ctr_1 += 1) {
        for (int64_t ctr_2 = 0; ctr_2 < size_f_2; ctr_2 += 1) {
          auto const fbase = stride_f_0 * ctr_0 + stride_f_1 * ctr_1 +
                             stride_f_2 * ctr_2;
          auto const out_cell = out_base_cell + out_cell_stride_0 * ctr_0 +
                                out_cell_stride_1 * ctr_1 +
                                out_cell_stride_2 * ctr_2;
          auto *RESTRICT out_ptr = data_out + 6 * out_cell;

          out_ptr[0] = data_f[fbase + 10 * stride_f_3] +
                       data_f[fbase + 13 * stride_f_3] +
                       data_f[fbase + 14 * stride_f_3] +
                       data_f[fbase + 17 * stride_f_3] +
                       data_f[fbase + 18 * stride_f_3] +
                       data_f[fbase + 3 * stride_f_3] +
                       data_f[fbase + 4 * stride_f_3] +
                       data_f[fbase + 7 * stride_f_3] +
                       data_f[fbase + 8 * stride_f_3] +
                       data_f[fbase + 9 * stride_f_3];

          out_ptr[1] = -data_f[fbase + 10 * stride_f_3] -
                       data_f[fbase + 7 * stride_f_3] +
                       data_f[fbase + 8 * stride_f_3] +
                       data_f[fbase + 9 * stride_f_3];

          out_ptr[2] = -data_f[fbase + 13 * stride_f_3] +
                       data_f[fbase + 14 * stride_f_3] +
                       data_f[fbase + 17 * stride_f_3] -
                       data_f[fbase + 18 * stride_f_3];

          out_ptr[3] = data_f[fbase + 10 * stride_f_3] +
                       data_f[fbase + 11 * stride_f_3] +
                       data_f[fbase + 12 * stride_f_3] +
                       data_f[fbase + 15 * stride_f_3] +
                       data_f[fbase + 16 * stride_f_3] +
                       data_f[fbase + 2 * stride_f_3] +
                       data_f[fbase + 7 * stride_f_3] +
                       data_f[fbase + 8 * stride_f_3] +
                       data_f[fbase + 9 * stride_f_3] + data_f[fbase + stride_f_3];

          out_ptr[4] = data_f[fbase + 11 * stride_f_3] -
                       data_f[fbase + 12 * stride_f_3] -
                       data_f[fbase + 15 * stride_f_3] +
                       data_f[fbase + 16 * stride_f_3];

          out_ptr[5] = data_f[fbase + 11 * stride_f_3] +
                       data_f[fbase + 12 * stride_f_3] +
                       data_f[fbase + 13 * stride_f_3] +
                       data_f[fbase + 14 * stride_f_3] +
                       data_f[fbase + 15 * stride_f_3] +
                       data_f[fbase + 16 * stride_f_3] +
                       data_f[fbase + 17 * stride_f_3] +
                       data_f[fbase + 18 * stride_f_3] +
                       data_f[fbase + 5 * stride_f_3] +
                       data_f[fbase + 6 * stride_f_3];
        }
      }
    }
  }
}
