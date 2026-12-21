#pragma once

#include "domain_decomposition/BlockDataID.h"
#include "domain_decomposition/IBlock.h"
#include "domain_decomposition/StructuredBlockStorage.h"

#include <cstdint>
#include <functional>
#include <memory>

namespace walberla {
namespace pystencils {

class MovingWallVelocityBCSweepDoublePrecision {
public:
  // pdfsID_ - BlockDataID of GhostLayerField<double,19>  (in/out)
  //
  // wallFlag:
  //   0 = physical xlo wall, incoming PDFs have cx > 0:
  //       {4, 8, 10, 14, 18}
  //
  //   1 = physical xhi wall, incoming PDFs have cx < 0:
  //       {3, 7, 9, 13, 17}
  //
  // uyWall_ is in LBM lattice units.
  MovingWallVelocityBCSweepDoublePrecision(BlockDataID pdfsID_,
                                           int wallFlag_,
                                           double uyWall_)
      : pdfsID(pdfsID_), wallFlag(wallFlag_), uyWall(uyWall_) {}

  void run(IBlock *block);

  void runOnCellInterval(const shared_ptr<StructuredBlockStorage> &blocks,
                         const CellInterval &globalCellInterval,
                         cell_idx_t ghostLayers,
                         IBlock *block);

  void operator()(IBlock *block) { run(block); }

  static std::function<void(IBlock *)>
  getSweep(const shared_ptr<MovingWallVelocityBCSweepDoublePrecision> &kernel) {
    return [kernel](IBlock *b) { kernel->run(b); };
  }

private:
  BlockDataID pdfsID;
  int wallFlag;
  double uyWall;
};

} // namespace pystencils
} // namespace walberla
