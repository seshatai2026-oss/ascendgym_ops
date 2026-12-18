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
        rowFactor = tiling->row_factor;
        epsilon = tiling->epsilon;
        avgFactor = tiling->avg_factor;

        blockIdx_ = GetBlockIdx();
        if (blockIdx_ < GetBlockNum() - 1) {
            rowWork = blockFactor;
        } else {
            rowWork = numRow - (GetBlockNum() - 1) * blockFactor;
        }

        xGm.SetGlobalBuffer((__gm__ T*)x + (uint64_t)blockIdx_ * blockFactor * numCol, rowWork * numCol);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numCol);
        yGm.SetGlobalBuffer((__gm__ T*)y + (uint64_t)blockIdx_ * blockFactor * numCol, rowWork * numCol);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + (uint64_t)blockIdx_ * blockFactor, blockFactor);

        uint32_t colAlign = (uint32_t)ROUND_UP(numCol, 64);
        pipe.InitBuffer(inQueueX, 2, colAlign * sizeof(T));
        pipe.InitBuffer(inQueueGamma, 1, colAlign * sizeof(T_GAMMA));
        pipe.InitBuffer(outQueueY, 1, colAlign * sizeof(T));
        pipe.InitBuffer(outQueueRstd, 1, rowFactor * sizeof(float));
        if constexpr (!std::is_same<T, float>::value) {
            pipe.InitBuffer(xFp32Buf, colAlign * sizeof(float));
        }
        pipe.InitBuffer(sqxBuf, colAlign * sizeof(float));
        if constexpr (!std::is_same<T_GAMMA, float>::value) {
            pipe.InitBuffer(gammaFp32Buf, colAlign * sizeof(float));
        }
        pipe.InitBuffer(reduceWorkBuf, 64 * sizeof(float));
        pipe.InitBuffer(reduceOutBuf, 8 * sizeof(float));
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

        uint64_t i_o_max = (rowWork + rowFactor - 1) / rowFactor;
        uint64_t rowTail = rowWork - (i_o_max - 1) * rowFactor;
        for (uint64_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            SubProcess(i_o, rowFactor, gammaFp32);
        }
        SubProcess(i_o_max - 1, rowTail, gammaFp32);
    }

    __aicore__ inline void SubProcess(uint64_t i_o, uint64_t calcRowNum, LocalTensor<float>& gammaFp32)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
        if (calcRowNum > 0) {
            uint64_t gmBiasFirst = i_o * rowFactor * numCol;
            CopyIn(gmBiasFirst);
        }
        for (uint32_t i_i = 0; i_i < calcRowNum; i_i++) {
            uint64_t gmBias = (i_o * rowFactor + i_i) * numCol;
            if (i_i + 1 < calcRowNum) {
                CopyIn(gmBias + numCol);
            }
            Compute(i_i, gammaFp32, rstdLocal);
            CopyOutY(gmBias);
        }
        outQueueRstd.EnQue<float>(rstdLocal);
        CopyOutRstd(i_o, calcRowNum);
    }

private:
    __aicore__ inline void CopyIn(uint64_t gmBias)
    {
        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopy(xLocal, xGm[gmBias], numCol);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t innerIdx, LocalTensor<float>& gammaFp32, LocalTensor<float>& rstdLocal)
    {
        LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        LocalTensor<float> workLocal = reduceWorkBuf.Get<float>();
        LocalTensor<float> dstLocal = reduceOutBuf.Get<float>();
        LocalTensor<float> sqx = sqxBuf.Get<float>();
        LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

        if constexpr (std::is_same<T, float>::value) {
            Mul(sqx, xLocal, xLocal, numCol);
            PipeBarrier<PIPE_V>();
            ReduceSumFP32(dstLocal, sqx, workLocal, (int32_t)numCol);
            PipeBarrier<PIPE_V>();
            float sum = dstLocal.GetValue(0);
            float rstd = 1.0f / sqrt(sum * avgFactor + epsilon);
            rstdLocal.SetValue(innerIdx, rstd);
            Muls(yLocal, xLocal, rstd, numCol);
            PipeBarrier<PIPE_V>();
            Mul(yLocal, yLocal, gammaFp32, numCol);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
            Cast(xFp32, xLocal, RoundMode::CAST_NONE, numCol);
            PipeBarrier<PIPE_V>();
            Mul(sqx, xFp32, xFp32, numCol);
            PipeBarrier<PIPE_V>();
            ReduceSumFP32(dstLocal, sqx, workLocal, (int32_t)numCol);
            PipeBarrier<PIPE_V>();
            float sum = dstLocal.GetValue(0);
            float rstd = 1.0f / sqrt(sum * avgFactor + epsilon);
            rstdLocal.SetValue(innerIdx, rstd);
            Muls(xFp32, xFp32, rstd, numCol);
            PipeBarrier<PIPE_V>();
            Mul(xFp32, xFp32, gammaFp32, numCol);
            PipeBarrier<PIPE_V>();
            Cast(yLocal, xFp32, RoundMode::CAST_NONE, numCol);
        }
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutY(uint64_t gmBias)
    {
        LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        DataCopy(yGm[gmBias], yLocal, numCol);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutRstd(uint64_t i_o, uint64_t calcRowNum)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();
        DataCopy(rstdGm[i_o * rowFactor], rstdLocal, calcRowNum);
        outQueueRstd.FreeTensor(rstdLocal);
    }

private:
    uint64_t numRow = 0;
    uint64_t numCol = 0;
    uint64_t blockFactor = 0;
    uint32_t rowFactor = 0;
    uint64_t rowWork = 0;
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
