/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm.cpp
 * \brief rmsnorm kernel file
 */
#include "rms_norm.h"
#include "reduce_common.h"
#if ((defined(__CCE_AICORE__) && __CCE_AICORE__ != 310) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)) && \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ != 5102)
#include "rms_norm_split_d.h"
#endif
#if ((defined(__CCE_AICORE__) && __CCE_AICORE__ == 310) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)) && \
    !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)
#include "arch35/rms_norm_regbase.h"
#include "arch35/rms_norm_regbase_split_d.h"
#endif
#include "rms_norm_whole_reduce_sum.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 100
#include "rms_norm_merge_n.h"
#include "rms_norm_single_row.h"
#endif

using namespace AscendC;
using namespace RmsNorm;

#define RMSNORM_TILING_NORMAL 0
#define RMSNORM_TILING_SPILT_D 1
#define RMSNORM_TILING_MERGE_N 2
#define RMSNORM_TILING_SINGLE_ROW 3

#define GENERAL_OP_IMPL(templateClass, ...)      \
    do {                                         \
        templateClass<__VA_ARGS__> op;           \
        op.Init(x, gamma, y, rstd, &tilingData); \
        op.Process();                            \
    } while (0)

namespace RmsNormPipe {
using namespace AscendC;

__aicore__ inline uint64_t MinU64(uint64_t a, uint64_t b)
{
    return a < b ? a : b;
}

template <typename T, typename T_GAMMA>
class KernelRmsNormPipe {
public:
    __aicore__ inline KernelRmsNormPipe() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, const RMSNormTilingData* tiling,
                                GM_ADDR usrWorkspace)
    {
        numRow = tiling->num_row;
        numCol = tiling->num_col;
        blockFactor = tiling->block_factor;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avg_factor;

        blockIdx_ = GetBlockIdx();
        if (blockIdx_ < GetBlockNum() - 1) {
            rowWork = blockFactor;
        } else {
            rowWork = numRow - (uint64_t)(GetBlockNum() - 1) * blockFactor;
        }

        xGm.SetGlobalBuffer((__gm__ T*)x + (uint64_t)blockIdx_ * blockFactor * numCol, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numCol);
        yGm.SetGlobalBuffer((__gm__ T*)y + (uint64_t)blockIdx_ * blockFactor * numCol, rowWork * numCol);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + (uint64_t)blockIdx_ * blockFactor, blockFactor);

        colAlign = (uint32_t)ROUND_UP(numCol, 64);
        // Per-row UB footprint (data is stored numCol-stride/contiguous; colAlign only for alignment headroom).
        uint64_t bytesPerRow;
        if constexpr (std::is_same<T, float>::value) {
            bytesPerRow = (uint64_t)colAlign * 16 + 264; // inQueueX(2x) + sqx + tmp(64f) + rstd + dst
        } else {
            bytesPerRow = (uint64_t)colAlign * 14 + 264; // inQueueX(2x) + xFp32 + sqx + tmp(64f) + rstd + dst
        }
        uint64_t maxTile = (112 * 1024) / bytesPerRow;
        if (maxTile < 1) {
            maxTile = 1;
        }
        if (maxTile > rowWork) {
            maxTile = rowWork;
        }
        tileRows = (uint32_t)maxTile;

        pipe.InitBuffer(inQueueX, 2, (uint32_t)(tileRows * colAlign * sizeof(T)));
        pipe.InitBuffer(inQueueGamma, 1, colAlign * sizeof(T_GAMMA));
        pipe.InitBuffer(outQueueY, 1, (uint32_t)(tileRows * colAlign * sizeof(T)));
        pipe.InitBuffer(outQueueRstd, 1, tileRows * sizeof(float));
        if constexpr (!std::is_same<T, float>::value) {
            pipe.InitBuffer(xFp32Buf, (uint32_t)(tileRows * colAlign * sizeof(float)));
        }
        pipe.InitBuffer(sqxBuf, (uint32_t)(tileRows * colAlign * sizeof(float)));
        if constexpr (!std::is_same<T_GAMMA, float>::value) {
            pipe.InitBuffer(gammaFp32Buf, colAlign * sizeof(float));
        }
        pipe.InitBuffer(reduceWorkBuf, tileRows * 64 * sizeof(float));
        pipe.InitBuffer(reduceOutBuf, tileRows * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> gammaFp32;
        if constexpr (!std::is_same<T_GAMMA, float>::value) {
            LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.AllocTensor<T_GAMMA>();
            DataCopy(gammaLocal, gammaGm, numCol);
            inQueueGamma.EnQue(gammaLocal);
            LocalTensor<T_GAMMA> gammaDeq = inQueueGamma.DeQue<T_GAMMA>();
            gammaFp32 = gammaFp32Buf.Get<float>();
            Cast(gammaFp32, gammaDeq, RoundMode::CAST_NONE, numCol);
            inQueueGamma.FreeTensor(gammaDeq);
        } else {
            LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
            DataCopy(gammaLocal, gammaGm, numCol);
            inQueueGamma.EnQue(gammaLocal);
            gammaFp32 = inQueueGamma.DeQue<float>();
        }
        PipeBarrier<PIPE_V>();

        if (rowWork == 0) {
            return;
        }
        uint64_t numTiles = (rowWork + tileRows - 1) / tileRows;
        uint32_t firstRows = (uint32_t)MinU64((uint64_t)tileRows, rowWork);
        LocalTensor<T> xLocal0 = inQueueX.AllocTensor<T>();
        DataCopy(xLocal0, xGm[0], firstRows * numCol);
        inQueueX.EnQue(xLocal0);

        uint64_t rowsDone = 0;
        for (uint64_t t = 0; t < numTiles; t++) {
            uint32_t calcRows = (uint32_t)MinU64((uint64_t)tileRows, rowWork - rowsDone);
            uint64_t gmBias = rowsDone * numCol;
            if (t + 1 < numTiles) {
                uint32_t nextRows = (uint32_t)MinU64((uint64_t)tileRows, rowWork - rowsDone - calcRows);
                LocalTensor<T> xLocalNext = inQueueX.AllocTensor<T>();
                DataCopy(xLocalNext, xGm[gmBias + (uint64_t)calcRows * numCol], nextRows * numCol);
                inQueueX.EnQue(xLocalNext);
            }
            LocalTensor<T> xDeq = inQueueX.DeQue<T>();
            LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
            LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
            ComputeTile(xDeq, yLocal, rstdLocal, gammaFp32, calcRows);
            inQueueX.FreeTensor(xDeq);
            outQueueY.EnQue(yLocal);
            LocalTensor<T> yDeq = outQueueY.DeQue<T>();
            DataCopy(yGm[gmBias], yDeq, calcRows * numCol);
            outQueueY.FreeTensor(yDeq);
            outQueueRstd.EnQue<float>(rstdLocal);
            LocalTensor<float> rstdDeq = outQueueRstd.DeQue<float>();
            DataCopy(rstdGm[rowsDone], rstdDeq, calcRows);
            outQueueRstd.FreeTensor(rstdDeq);
            rowsDone += calcRows;
        }
    }

private:
    __aicore__ inline void ComputeTile(LocalTensor<T>& xLocal, LocalTensor<T>& yLocal, LocalTensor<float>& rstdLocal,
                                       LocalTensor<float>& gammaFp32, uint32_t calcRows)
    {
        LocalTensor<float> dstLocal = reduceOutBuf.Get<float>(); // (calcRows,) sums
        LocalTensor<float> sqx = sqxBuf.Get<float>();            // (calcRows, numCol) contiguous
        LocalTensor<float> tmpBuf = reduceWorkBuf.Get<float>();  // (calcRows, 64)
        uint64_t totalElems = (uint64_t)calcRows * numCol;
        if constexpr (std::is_same<T, float>::value) {
            Mul(sqx, xLocal, xLocal, totalElems);
            PipeBarrier<PIPE_V>();
            ReduceSumMultiN(dstLocal, sqx, tmpBuf, calcRows, numCol, numCol);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < calcRows; i++) {
                float sum = dstLocal.GetValue(i);
                float rstd = 1.0f / sqrt(sum * avgFactor + epsilon);
                rstdLocal.SetValue(i, rstd);
            }
            for (uint32_t i = 0; i < calcRows; i++) {
                uint64_t off = (uint64_t)i * numCol;
                Muls(yLocal[off], xLocal[off], rstdLocal.GetValue(i), numCol);
                Mul(yLocal[off], yLocal[off], gammaFp32, numCol);
            }
        } else {
            LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
            Cast(xFp32, xLocal, RoundMode::CAST_NONE, totalElems);
            PipeBarrier<PIPE_V>();
            Mul(sqx, xFp32, xFp32, totalElems);
            PipeBarrier<PIPE_V>();
            ReduceSumMultiN(dstLocal, sqx, tmpBuf, calcRows, numCol, numCol);
            PipeBarrier<PIPE_V>();
            for (uint32_t i = 0; i < calcRows; i++) {
                float sum = dstLocal.GetValue(i);
                float rstd = 1.0f / sqrt(sum * avgFactor + epsilon);
                rstdLocal.SetValue(i, rstd);
            }
            for (uint32_t i = 0; i < calcRows; i++) {
                uint64_t off = (uint64_t)i * numCol;
                Muls(xFp32[off], xFp32[off], rstdLocal.GetValue(i), numCol);
                Mul(xFp32[off], xFp32[off], gammaFp32, numCol);
                Cast(yLocal[off], xFp32[off], RoundMode::CAST_NONE, numCol);
            }
        }
    }

private:
    uint64_t numRow = 0;
    uint64_t numCol = 0;
    uint64_t blockFactor = 0;
    uint64_t rowWork = 0;
    uint32_t colAlign = 0;
    uint32_t tileRows = 1;
    int32_t blockIdx_ = 0;
    float epsilon = 0.0f;
    float avgFactor = 0.0f;

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, 1> outQueueY;
    TQue<QuePosition::VECOUT, 1> outQueueRstd;
    TBuf<QuePosition::VECCALC> xFp32Buf;
    TBuf<QuePosition::VECCALC> sqxBuf;
    TBuf<QuePosition::VECCALC> gammaFp32Buf;
    TBuf<QuePosition::VECCALC> reduceWorkBuf;
    TBuf<QuePosition::VECCALC> reduceOutBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> rstdGm;
};
} // namespace RmsNormPipe

extern "C" __global__ __aicore__ void rms_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR workspace,
                                               GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
#if ((defined(__CCE_AICORE__) && __CCE_AICORE__ != 310) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)) && \
    (defined(__NPU_ARCH__) && __NPU_ARCH__ != 5102)
    if (TILING_KEY_IS(RMSNORM_TILING_NORMAL)) {
        RmsNormPipe::KernelRmsNormPipe<DTYPE_X, DTYPE_GAMMA> rms_norm_normal;
        rms_norm_normal.Init(x, gamma, y, rstd, &tilingData, usrWorkspace);
        rms_norm_normal.Process();
    } else if (TILING_KEY_IS(RMSNORM_TILING_SPILT_D)) {
        GENERAL_OP_IMPL(KernelRmsNormSplitD, DTYPE_X, DTYPE_GAMMA);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 100
    } else if (TILING_KEY_IS(RMSNORM_TILING_MERGE_N)) {
        GENERAL_OP_IMPL(KernelRmsNormMergeN, DTYPE_X, DTYPE_GAMMA);
    } else if (TILING_KEY_IS(RMSNORM_TILING_SINGLE_ROW)) {
        GENERAL_OP_IMPL(KernelRmsNormSingleRow, DTYPE_X, DTYPE_GAMMA);
#endif
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    } else if (TILING_KEY_IS(1110)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, half, true);
    } else if (TILING_KEY_IS(1120)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, float, true);
    } else if (TILING_KEY_IS(1130)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, bfloat16_t, true);
    } else if (TILING_KEY_IS(1010)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, half, false);
    } else if (TILING_KEY_IS(1020)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, float, false);
    } else if (TILING_KEY_IS(1030)) {
        GENERAL_OP_IMPL(KernelRmsNormWholeReduceSum, bfloat16_t, false);
#endif
    }
#endif
#if ((defined(__CCE_AICORE__) && __CCE_AICORE__ == 310) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)) && \
    !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3113)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(5000)) {
        GENERAL_OP_IMPL(RmsNorm::KernelRmsNormRegBase, DTYPE_X, DTYPE_GAMMA, false);
    } else if (TILING_KEY_IS(2001)) {
        GENERAL_OP_IMPL(RmsNorm::KernelRmsNormRegBaseSplitD, DTYPE_X, DTYPE_GAMMA, false);
    }
#endif
}
