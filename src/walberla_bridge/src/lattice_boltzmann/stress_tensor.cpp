#include "stress_tensor.h"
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

    extern "C" FUNC_PREFIX void kernel(double const * RESTRICT _data_f, double * RESTRICT  _data_pxx, double * RESTRICT  _data_pxy, double * RESTRICT  _data_pxz, double * RESTRICT  _data_pyy, double * RESTRICT  _data_pyz, double * RESTRICT  _data_pzz, int64_t const _size_f_0, int64_t const _size_f_1, int64_t const _size_f_2, int64_t const _stride_f_0, int64_t const _stride_f_1, int64_t const _stride_f_2, int64_t const _stride_f_3, int64_t const _stride_pxx_0, int64_t const _stride_pxx_1, int64_t const _stride_pxx_2, int64_t const _stride_pxy_0, int64_t const _stride_pxy_1, int64_t const _stride_pxy_2, int64_t const _stride_pxz_0, int64_t const _stride_pxz_1, int64_t const _stride_pxz_2, int64_t const _stride_pyy_0, int64_t const _stride_pyy_1, int64_t const _stride_pyy_2, int64_t const _stride_pyz_0, int64_t const _stride_pyz_1, int64_t const _stride_pyz_2, int64_t const _stride_pzz_0, int64_t const _stride_pzz_1, int64_t const _stride_pzz_2)
{
   #pragma omp parallel
   {
      #pragma omp for schedule(static)
      for (int64_t ctr_0 = 0; ctr_0 < _size_f_0; ctr_0 += 1)
      {
         for (int64_t ctr_1 = 0; ctr_1 < _size_f_1; ctr_1 += 1)
         {
            for (int64_t ctr_2 = 0; ctr_2 < _size_f_2; ctr_2 += 1)
            {
               _data_pxx[_stride_pxx_0*ctr_0 + _stride_pxx_1*ctr_1 + _stride_pxx_2*ctr_2] = _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 10*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 13*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 14*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 17*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 18*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 3*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 4*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 7*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 8*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 9*_stride_f_3];
               _data_pxy[_stride_pxy_0*ctr_0 + _stride_pxy_1*ctr_1 + _stride_pxy_2*ctr_2] = -_data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 10*_stride_f_3] - _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 7*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 8*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 9*_stride_f_3];
               _data_pxz[_stride_pxz_0*ctr_0 + _stride_pxz_1*ctr_1 + _stride_pxz_2*ctr_2] = -_data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 13*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 14*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 17*_stride_f_3] - _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 18*_stride_f_3];
               _data_pyy[_stride_pyy_0*ctr_0 + _stride_pyy_1*ctr_1 + _stride_pyy_2*ctr_2] = _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 10*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 11*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 12*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 15*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 16*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 2*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 7*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 8*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 9*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + _stride_f_3];
               _data_pyz[_stride_pyz_0*ctr_0 + _stride_pyz_1*ctr_1 + _stride_pyz_2*ctr_2] = _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 11*_stride_f_3] - _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 12*_stride_f_3] - _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 15*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 16*_stride_f_3];
               _data_pzz[_stride_pzz_0*ctr_0 + _stride_pzz_1*ctr_1 + _stride_pzz_2*ctr_2] = _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 11*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 12*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 13*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 14*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 15*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 16*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 17*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 18*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 5*_stride_f_3] + _data_f[_stride_f_0*ctr_0 + _stride_f_1*ctr_1 + _stride_f_2*ctr_2 + 6*_stride_f_3];
            }
         }
      }
   }
}
