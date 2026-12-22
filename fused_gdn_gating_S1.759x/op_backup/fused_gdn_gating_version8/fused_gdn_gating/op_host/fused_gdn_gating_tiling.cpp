/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
 */

/*!
 * \file fused_gdn_gating_tiling.cpp
 * \brief Tiling implementation for FusedGdnGating.
 */

#include "fused_gdn_gating_tiling.h"
#include "fused_gdn_gating_tiling_utils.h"

#include "register/op_impl_registry.h"
#include "securec.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "../op_kernel/fused_gdn_gating_tiling_data.h"

using namespace FusedGdnGating;

namespace optiling {

namespace {

constexpr uint64_t TILING_KEY_BF16 = 1;
constexpr uint64_t TILING_KEY_FP16 = 2;
constexpr uint64_t TILING_KEY_PARAM_BF16_OFFSET = 2;
constexpr uint64_t TILING_KEY_PARAM_FP16_OFFSET = 4;
constexpr size_t INPUT_INDEX_A_LOG = 0;
constexpr size_t INPUT_INDEX_A = 1;
constexpr size_t INPUT_INDEX_DT_BIAS = 3;

// Integer square root (ceil).
inline uint32_t CeilSqrt(uint32_t v)
{
    if (v <= 1) { return 1; }
    uint32_t s = 1;
    while (s * s < v) { s++; }
    return s;
}

} // namespace

ge::graphStatus FusedGdnGatingTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = 1;
    }

    auto *shapeA = context->GetInputShape(INPUT_INDEX_A);
    if (shapeA == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &storageShape = shapeA->GetStorageShape();
    if (storageShape.GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    int64_t numBatches = storageShape.GetDim(0);
    int64_t numHeads   = storageShape.GetDim(1);
    if (numBatches <= 0 || numHeads <= 0) {
        return ge::GRAPH_FAILED;
    }

    float beta = 1.0f;
    float threshold = 20.0f;
    auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float *betaAttr = attrs->GetAttrPointer<float>(0);
        if (betaAttr != nullptr)      { beta      = *betaAttr; }
        const float *thresholdAttr = attrs->GetAttrPointer<float>(1);
        if (thresholdAttr != nullptr) { threshold = *thresholdAttr; }
    }

    auto *aDesc = context->GetInputDesc(INPUT_INDEX_A);
    auto *aLogDesc = context->GetInputDesc(INPUT_INDEX_A_LOG);
    auto *dtBiasDesc = context->GetInputDesc(INPUT_INDEX_DT_BIAS);
    if (aDesc == nullptr || aLogDesc == nullptr || dtBiasDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType aDtype = aDesc->GetDataType();
    ge::DataType aLogDtype = aLogDesc->GetDataType();
    ge::DataType dtBiasDtype = dtBiasDesc->GetDataType();
    if (aLogDtype != dtBiasDtype) {
        return ge::GRAPH_FAILED;
    }
    uint64_t tilingKey = TILING_KEY_BF16;
    if (aDtype == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
    }
    if (aLogDtype == ge::DT_BF16) {
        tilingKey += TILING_KEY_PARAM_BF16_OFFSET;
    } else if (aLogDtype == ge::DT_FLOAT16) {
        tilingKey += TILING_KEY_PARAM_FP16_OFFSET;
    }

    uint32_t numHeadsU32 = static_cast<uint32_t>(numHeads);
    uint32_t numBatchesU32 = static_cast<uint32_t>(numBatches);
    uint32_t rowsConservative = ComputeRowsPerIter(numHeadsU32, ubSize);

    // Target core count. Per-core launch overhead is comparable to per-row
    // compute, so the optimal core count scales with sqrt(total work).
    // Using numBatches*numHeads/32 keeps the nh=32 behaviour identical to the
    // sqrt(numBatches) heuristic while reducing cores for small numHeads
    // (tiny per-row work -> per-core overhead dominates) and increasing them
    // for large numHeads (more work per row -> more parallelism helps).
    uint32_t targetCores = aivNum;
    if (numBatchesU32 < aivNum * aivNum) {
        uint64_t totalWork = static_cast<uint64_t>(numBatchesU32) * numHeadsU32;
        uint32_t workUnits = static_cast<uint32_t>(totalWork / 32);
        if (workUnits < 1) { workUnits = 1; }
        targetCores = CeilSqrt(workUnits);
        if (targetCores > aivNum) { targetCores = aivNum; }
    }
    if (targetCores < 1) { targetCores = 1; }

    // rowsPerIter = smallest power of two >= ceil(numBatches / targetCores),
    // capped by the UB budget. Keeping it a power of two avoids the
    // non-power-of-two repeat-count issues in the multi-core DMA path.
    uint32_t rpiNeeded = (numBatchesU32 + targetCores - 1) / targetCores;
    uint32_t rowsPerIter = 1;
    while (rowsPerIter < rpiNeeded && rowsPerIter * 2 <= rowsConservative) {
        rowsPerIter *= 2;
    }
    if (rowsPerIter > rowsConservative) { rowsPerIter = rowsConservative; }
    if (rowsPerIter < 1) { rowsPerIter = 1; }

    uint32_t totalChunks = (numBatchesU32 + rowsPerIter - 1) / rowsPerIter;
    uint32_t blockDim;
    if (totalChunks <= aivNum) {
        // One chunk per core: no idle cores, minimal per-core overhead.
        blockDim = totalChunks;
    } else {
        // More chunks than cores: use the largest power of two <= aivNum so
        // the strided chunk distribution (core i -> chunks [i*c, (i+1)*c))
        // leaves no idle cores when totalChunks is a power of two (nh=32).
        blockDim = 1;
        while (blockDim * 2 <= aivNum) { blockDim *= 2; }
    }
    if (blockDim == 0) { blockDim = 1; }

    bool useBulkDma = CanUseBulkDma(numHeadsU32, rowsPerIter);

    FusedGdnGatingTilingData td{};
    td.numHeads      = numHeadsU32;
    td.numBatches    = numBatchesU32;
    td.rowsPerIter   = rowsPerIter;
    td.useBulkDma    = useBulkDma ? 1u : 0u;
    td.beta          = beta;
    td.threshold     = threshold;

    const size_t tilingSize = sizeof(FusedGdnGatingTilingData);
    auto *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetCapacity() < tilingSize) {
        return ge::GRAPH_FAILED;
    }
    errno_t rc = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
                          &td, tilingSize);
    if (rc != EOK) {
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(tilingSize);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(tilingKey);

    // No GM workspace needed.
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForFusedGdnGating(gert::TilingParseContext *context)
{
    // Required by CANN tiling framework for "_pattern" registration.
    (void)context;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

IMPL_OP_OPTILING(FusedGdnGating)
    .Tiling(optiling::FusedGdnGatingTilingFunc)
    .TilingParse<optiling::FusedGdnGatingCompileInfo>(optiling::TilingPrepareForFusedGdnGating);