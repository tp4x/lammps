#include "MomentNoSlipWallSweepDoublePrecision.h"

#include "core/DataTypes.h"
#include "field/GhostLayerField.h"
#include "domain_decomposition/IBlock.h"
#include "domain_decomposition/StructuredBlockStorage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace walberla {
namespace pystencils {
namespace internal {

// Moment matrix rows matching your D3Q19 ordering.
// Used only to build reduced boundary systems.
// No full 19x19 inverse is used.
static constexpr double M[19][19] = {
   // m0 = rho
   {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1},

   // m1 = jx
   {0,0,0,-1,1,0,0,-1,1,-1,1,0,0,-1,1,0,0,-1,1},

   // m2 = jy
   {0,1,-1,0,0,0,0,1,1,-1,-1,1,-1,0,0,1,-1,0,0},

   // m3 = jz
   {0,0,0,0,0,1,-1,0,0,0,0,1,1,1,1,-1,-1,-1,-1},

   // m4 = Pi_xx
   {0,0,0,1,1,0,0,1,1,1,1,0,0,1,1,0,0,1,1},

   // m5 = Pi_yy
   {0,1,1,0,0,0,0,1,1,1,1,1,1,0,0,1,1,0,0},

   // m6 = Pi_zz
   {0,0,0,0,0,1,1,0,0,0,0,1,1,1,1,1,1,1,1},

   // m7 = Pi_xy
   {0,0,0,0,0,0,0,-1,1,1,-1,0,0,0,0,0,0,0,0},

   // m8 = Pi_xz
   {0,0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0,1,-1},

   // m9 = Pi_yz
   {0,0,0,0,0,0,0,0,0,0,0,1,-1,0,0,-1,1,0,0},

   // m10
   {0,0,0,0,0,0,0,1,1,-1,-1,0,0,0,0,0,0,0,0},

   // m11
   {0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,-1,-1},

   // m12
   {0,0,0,0,0,0,0,-1,1,-1,1,0,0,0,0,0,0,0,0},

   // m13
   {0,0,0,0,0,0,0,0,0,0,0,0,0,-1,1,0,0,-1,1},

   // m14
   {0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,-1,-1,0,0},

   // m15
   {0,0,0,0,0,0,0,0,0,0,0,1,-1,0,0,1,-1,0,0},

   // m16
   {0,0,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0},

   // m17
   {0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,1,1},

   // m18
   {0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,1,1,0,0}
};

static bool solveSmallLinearSystem(double A[12][12], double b[12], double x[12], int n)
{
   for (int i = 0; i < n; ++i) {
      int pivot = i;
      double maxAbs = std::abs(A[i][i]);

      for (int r = i + 1; r < n; ++r) {
         const double v = std::abs(A[r][i]);
         if (v > maxAbs) {
            maxAbs = v;
            pivot = r;
         }
      }

      if (maxAbs < 1e-14) return false;

      if (pivot != i) {
         for (int c = i; c < n; ++c) std::swap(A[i][c], A[pivot][c]);
         std::swap(b[i], b[pivot]);
      }

      const double diag = A[i][i];
      for (int c = i; c < n; ++c) A[i][c] /= diag;
      b[i] /= diag;

      for (int r = 0; r < n; ++r) {
         if (r == i) continue;

         const double factor = A[r][i];
         for (int c = i; c < n; ++c) A[r][c] -= factor * A[i][c];
         b[r] -= factor * b[i];
      }
   }

   for (int i = 0; i < n; ++i) x[i] = b[i];
   return true;
}

static bool isUnknownDirection(int q, const int unknown[12], int nUnknown)
{
   for (int c = 0; c < nUnknown; ++c) {
      if (unknown[c] == q) return true;
   }
   return false;
}

static void momentNoSlipWallKernel(
   double * const pdfs,
   int64_t const sx,
   int64_t const sy,
   int64_t const sz,
   int64_t const strideX,
   int64_t const strideY,
   int64_t const strideZ,
   int64_t const strideF,
   int const wallFlag,        // 0 = xmin, 1 = xmax
   int64_t const global_y0,
   int64_t const global_z0,
   int64_t const globalNy,
   int64_t const globalNz,
   int const useYZBoundaryEdges)
{
   for (int64_t ix = 0; ix < sx; ++ix) {
      for (int64_t iy = 0; iy < sy; ++iy) {
         for (int64_t iz = 0; iz < sz; ++iz) {

            const auto base = strideX * ix + strideY * iy + strideZ * iz;

            double f[19];
            for (int q = 0; q < 19; ++q) {
               f[q] = pdfs[base + q * strideF];
            }

            bool incoming[19] = {false};

            // x-wall contribution.
            // xmin: fluid is toward +x, unknown incoming PDFs have cx > 0.
            // xmax: fluid is toward -x, unknown incoming PDFs have cx < 0.
            if (wallFlag == 0) {
               incoming[4]  = true;  // E
               incoming[8]  = true;  // NE
               incoming[10] = true;  // SE
               incoming[14] = true;  // TE
               incoming[18] = true;  // BE
            } else {
               incoming[3]  = true;  // W
               incoming[7]  = true;  // NW
               incoming[9]  = true;  // SW
               incoming[13] = true;  // TW
               incoming[17] = true;  // BW
            }

            const int64_t global_y = global_y0 + iy;
            const int64_t global_z = global_z0 + iz;

            const bool isYMin = useYZBoundaryEdges && (global_y == 0);
            const bool isYMax = useYZBoundaryEdges && (global_y == globalNy - 1);
            const bool isZMin = useYZBoundaryEdges && (global_z == 0);
            const bool isZMax = useYZBoundaryEdges && (global_z == globalNz - 1);

            // y-boundary contribution.
            if (isYMin) {
               incoming[1]  = true;  // N
               incoming[7]  = true;  // NW
               incoming[8]  = true;  // NE
               incoming[11] = true;  // TN
               incoming[15] = true;  // BN
            }

            if (isYMax) {
               incoming[2]  = true;  // S
               incoming[9]  = true;  // SW
               incoming[10] = true;  // SE
               incoming[12] = true;  // TS
               incoming[16] = true;  // BS
            }

            // z-boundary contribution.
            if (isZMin) {
               incoming[5]  = true;  // T
               incoming[11] = true;  // TN
               incoming[12] = true;  // TS
               incoming[13] = true;  // TW
               incoming[14] = true;  // TE
            }

            if (isZMax) {
               incoming[6]  = true;  // B
               incoming[15] = true;  // BN
               incoming[16] = true;  // BS
               incoming[17] = true;  // BW
               incoming[18] = true;  // BE
            }

            int unknown[12];
            int nUnknown = 0;

            for (int q = 0; q < 19; ++q) {
               if (incoming[q]) {
                  unknown[nUnknown++] = q;
               }
            }

            // D3Q19 straight boundary cases:
            // face   : 5 unknown incoming PDFs
            // edge   : 9 unknown incoming PDFs
            // corner : 12 unknown incoming PDFs
            if (!(nUnknown == 5 || nUnknown == 9 || nUnknown == 12)) {
               continue;
            }

            const bool hasY = isYMin || isYMax;
            const bool hasZ = isZMin || isZMax;

            int rows[12];
            int nRows = 0;

            if (!hasY && !hasZ) {
               // x-face no-slip:
               // jx, jy, jz, Pi_yy, Pi_zz
               const int r[5] = {1, 2, 3, 5, 6};
               nRows = 5;
               for (int i = 0; i < nRows; ++i) rows[i] = r[i];
            }
            else if (hasY && !hasZ) {
               // x-y edge no-slip:
               // momenta + second-order closure moments
               const int r[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
               nRows = 9;
               for (int i = 0; i < nRows; ++i) rows[i] = r[i];
            }
            else if (!hasY && hasZ) {
               // x-z edge no-slip:
               // momenta + second-order closure moments
               const int r[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
               nRows = 9;
               for (int i = 0; i < nRows; ++i) rows[i] = r[i];
            }
            else {
               // x-y-z corner no-slip:
               // momenta + all second-order + selected higher-order closures
               const int r[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
               nRows = 12;
               for (int i = 0; i < nRows; ++i) rows[i] = r[i];
            }

            if (nRows != nUnknown) {
               continue;
            }

            // Local density used only for equilibrium stress closure.
            // No density row is imposed and rho is not an extra unknown.
            const double rho =
               f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] +
               f[7] + f[8] + f[9] + f[10] + f[11] + f[12] +
               f[13] + f[14] + f[15] + f[16] + f[17] + f[18];

            double A[12][12] = {};
            double b[12] = {};
            double x[12] = {};

            for (int r = 0; r < nUnknown; ++r) {
               const int mr = rows[r];

               for (int c = 0; c < nUnknown; ++c) {
                  A[r][c] = M[mr][unknown[c]];
               }

               double targetConst = 0.0;

               if (mr == 1 || mr == 2 || mr == 3) {
                  // No-slip: jx = jy = jz = 0
                  targetConst = 0.0;
               }
               else if (mr == 4 || mr == 5 || mr == 6) {
                  // Equilibrium diagonal stress closure for u = 0
                  targetConst = rho / 3.0;
               }
               else {
                  // Shear and higher-order closures are zero
                  targetConst = 0.0;
               }

               double knownContribution = 0.0;

               for (int q = 0; q < 19; ++q) {
                  if (!isUnknownDirection(q, unknown, nUnknown)) {
                     knownContribution += M[mr][q] * f[q];
                  }
               }

               b[r] = targetConst - knownContribution;
            }

            const bool ok = solveSmallLinearSystem(A, b, x, nUnknown);
            if (!ok) continue;

            for (int c = 0; c < nUnknown; ++c) {
               const int q = unknown[c];
               pdfs[base + q * strideF] = x[c];
            }
         }
      }
   }
}

} // namespace internal

void MomentNoSlipWallSweepDoublePrecision::runOnCellInterval(
   const shared_ptr<StructuredBlockStorage> &blocks,
   const CellInterval &globalCellInterval,
   cell_idx_t ghostLayers,
   IBlock *block,
   int64_t const globalNy,
   int64_t const globalNz,
   int const useYZBoundaryEdges)
{
   CellInterval ci = globalCellInterval;

   CellInterval blockBB = blocks->getBlockCellBB(*block);
   blockBB.expand(ghostLayers);

   ci.intersect(blockBB);
   if (ci.empty()) return;

   const int64_t global_y0 = int64_t(ci.yMin());
   const int64_t global_z0 = int64_t(ci.zMin());

   blocks->transformGlobalToBlockLocalCellInterval(ci, *block);
   if (ci.empty()) return;

   auto pdfs = block->getData<field::GhostLayerField<double, 19>>(pdfsID);

   internal::momentNoSlipWallKernel(
      pdfs->dataAt(ci.xMin(), ci.yMin(), ci.zMin(), 0),
      int64_t(ci.xSize()),
      int64_t(ci.ySize()),
      int64_t(ci.zSize()),
      int64_t(pdfs->xStride()),
      int64_t(pdfs->yStride()),
      int64_t(pdfs->zStride()),
      int64_t(pdfs->fStride()),
      wallFlag_,
      global_y0,
      global_z0,
      globalNy,
      globalNz,
      useYZBoundaryEdges
   );
}

} // namespace pystencils
} // namespace walberla