#pragma once

#include "plamatrix/internal/ops/indexing.h"

namespace plamatrix::backend::v1
{
    using internal::IndexingWorkspace;
    using internal::compactRowsAsync;
    using internal::exclusiveScan;
    using internal::exclusiveScanAsync;
    using internal::gatherRowsAsync;
} // namespace plamatrix::backend::v1
