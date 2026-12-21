#include "MovingWallVelocityBCSweepDoublePrecision.h"

#include "field/GhostLayerField.h"

#include <algorithm>
#include <stdexcept>

namespace walberla {
namespace pystencils {

namespace {

// Adjust this typedef if your actual pdf field typedef is different.
using PdfField_T = field::GhostLayerField<double, 19>;
template <typename PdfField>
inline void apply_xlo_wall(PdfField &pdf,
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
inline void apply_xhi_wall(PdfField &pdf,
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

} // namespace


void MovingWallVelocityBCSweepDoublePrecision::run(IBlock * /*block*/)
{
  throw std::runtime_error(
      "MovingWallVelocityBCSweepDoublePrecision::run() should not be used. "
      "Use runOnCellInterval() with the global xlo/xhi wall interval.");
}


void MovingWallVelocityBCSweepDoublePrecision::runOnCellInterval(
    const shared_ptr<StructuredBlockStorage> &blocks,
    const CellInterval &globalCellInterval,
    cell_idx_t /*ghostLayers*/,
    IBlock *block)
{
  auto *pdfField = block->getData<PdfField_T>(pdfsID);

  const CellInterval blockBB = blocks->getBlockCellBB(*block);

  const cell_idx_t gxMin = std::max(globalCellInterval.xMin(), blockBB.xMin());
  const cell_idx_t gxMax = std::min(globalCellInterval.xMax(), blockBB.xMax());

  const cell_idx_t gyMin = std::max(globalCellInterval.yMin(), blockBB.yMin());
  const cell_idx_t gyMax = std::min(globalCellInterval.yMax(), blockBB.yMax());

  const cell_idx_t gzMin = std::max(globalCellInterval.zMin(), blockBB.zMin());
  const cell_idx_t gzMax = std::min(globalCellInterval.zMax(), blockBB.zMax());

  // This block does not intersect the requested global wall interval.
  if (gxMin > gxMax || gyMin > gyMax || gzMin > gzMax) {
    return;
  }

  for (cell_idx_t gz = gzMin; gz <= gzMax; ++gz) {
    for (cell_idx_t gy = gyMin; gy <= gyMax; ++gy) {
      for (cell_idx_t gx = gxMin; gx <= gxMax; ++gx) {

        const cell_idx_t lx = gx - blockBB.xMin();
        const cell_idx_t ly = gy - blockBB.yMin();
        const cell_idx_t lz = gz - blockBB.zMin();

        if (wallFlag == 0) {
          apply_xlo_wall(*pdfField, lx, ly, lz, uyWall);
        } else if (wallFlag == 1) {
          apply_xhi_wall(*pdfField, lx, ly, lz, uyWall);
        } else {
          throw std::runtime_error(
              "MovingWallVelocityBCSweepDoublePrecision: invalid wallFlag. "
              "Use 0 for xlo wall and 1 for xhi wall.");
        }
      }
    }
  }
}

} // namespace pystencils
} // namespace walberla
