#pragma once

#include "blockforest/BlockDataHandling.h"
#include "core/DataTypes.h"
#include "domain_decomposition/IBlock.h"
#include "domain_decomposition/StructuredBlockStorage.h"
#include "domain_decomposition/BlockStorage.h"

namespace walberla {
namespace pystencils {

class MomentNoSlipWallSweepDoublePrecision
{
public:
   MomentNoSlipWallSweepDoublePrecision(BlockDataID pdfsID, int wallFlag)
      : pdfsID(pdfsID), wallFlag_(wallFlag)
   {}

void runOnCellInterval(
   const shared_ptr<StructuredBlockStorage> &blocks,
   const CellInterval &globalCellInterval,
   cell_idx_t ghostLayers,
   IBlock *block,
   int64_t globalNy,
   int64_t globalNz,
   int useYZBoundaryEdges);

private:
   BlockDataID pdfsID;
   int wallFlag_; // 0 = xmin, 1 = xmax
};

} // namespace pystencils
} // namespace walberla
