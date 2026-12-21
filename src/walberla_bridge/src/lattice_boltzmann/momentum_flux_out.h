#pragma once

#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define RESTRICT __restrict__
#else
#define RESTRICT
#endif

#ifdef __cplusplus
extern "C" {
#endif

void momentum_flux_out_kernel(
    double const *RESTRICT data_f,
    double *RESTRICT data_out,
    int64_t size_f_0, int64_t size_f_1, int64_t size_f_2,
    int64_t stride_f_0, int64_t stride_f_1, int64_t stride_f_2,
    int64_t stride_f_3,
    int64_t out_base_cell,
    int64_t out_cell_stride_0,
    int64_t out_cell_stride_1,
    int64_t out_cell_stride_2);

#ifdef __cplusplus
}
#endif
