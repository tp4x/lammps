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

void kernel(
    double const * RESTRICT _data_f,
    double * RESTRICT _data_pxx,
    double * RESTRICT _data_pxy,
    double * RESTRICT _data_pxz,
    double * RESTRICT _data_pyy,
    double * RESTRICT _data_pyz,
    double * RESTRICT _data_pzz,
    int64_t _size_f_0, int64_t _size_f_1, int64_t _size_f_2,
    int64_t _stride_f_0, int64_t _stride_f_1, int64_t _stride_f_2, int64_t _stride_f_3,
    int64_t _stride_pxx_0, int64_t _stride_pxx_1, int64_t _stride_pxx_2,
    int64_t _stride_pxy_0, int64_t _stride_pxy_1, int64_t _stride_pxy_2,
    int64_t _stride_pxz_0, int64_t _stride_pxz_1, int64_t _stride_pxz_2,
    int64_t _stride_pyy_0, int64_t _stride_pyy_1, int64_t _stride_pyy_2,
    int64_t _stride_pyz_0, int64_t _stride_pyz_1, int64_t _stride_pyz_2,
    int64_t _stride_pzz_0, int64_t _stride_pzz_1, int64_t _stride_pzz_2);

#ifdef __cplusplus
}
#endif

