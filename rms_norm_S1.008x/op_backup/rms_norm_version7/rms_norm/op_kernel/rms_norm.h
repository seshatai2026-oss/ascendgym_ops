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
 * \file rms_norm.h
 * \brief rms norm h file
 */
#ifndef RMS_NORM_H_
#define RMS_NORM_H_
#include "rms_norm_base.h"

namespace RmsNorm {
using namespace AscendC;

// Max number of elements (rows*cols) kept on-chip for the batched fp32 buffers.
// 8192 * 4B = 32KB per buffer, keeping the total UB well within the 256KB budget.
constexpr uint32_t RMSNORM_BATCH_MAX_ELEMS = 8192;
// Cap on rows per batch so the reduce tmp buffer (rows*64*4B) stays small.
constexpr uint32_t RMSNORM_BATCH_MAX_ROWS = 128;

template <typename T, typename T_GAMMA>
class KernelRmsNorm : KernelRmsNormBase<T, T_GAMMA> {
public:
    __aicore__ inline KernelRmsNorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, const RMSNormTilingData* tiling,
                                GM_ADDR usrWorkspace)
    {
        ASSERT(GetBlockNum() != 0 && "block dim2 can not be zero!");
        InitVar(tiling);

        // Batch size: process several rows together so the per-row reduce + scalar sync is amortized.
        uint32_t maxBatchByUb = static_cast<uint32_t>(RMSNORM_BATCH_MAX_ELEMS / num_col);
        if (maxBatchByUb < 1) {
            maxBatchByUb = 1;
        }
        if (maxBatchByUb > RMSNORM_BATCH_MAX_ROWS) {
            maxBatchByUb = RMSNORM_BATCH_MAX_ROWS;
        }
        batch_size_ = static_cast<uint32_t>(row_factor) < maxBatchByUb ? static_cast<uint32_t>(row_factor) : maxBatchByUb;

        blockIdx_ = GetBlockIdx();
        if (blockIdx_ < GetBlockNum() - 1) {
            this->row_work = block_factor;
        } else if (blockIdx_ == GetBlockNum() - 1) {
            this->row_work = num_row - (GetBlockNum() - 1) * block_factor;
        }
        // get start index for current core, core parallel
        xGm.SetGlobalBuffer((__gm__ T*)x + static_cast<uint64_t>(blockIdx_) * block_factor * num_col,
                            static_cast<uint64_t>(row_work) * num_col);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, num_col);
        yGm.SetGlobalBuffer((__gm__ T*)y + static_cast<uint64_t>(blockIdx_) * block_factor * num_col,
                            static_cast<uint64_t>(row_work) * num_col);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + static_cast<uint64_t>(blockIdx_) * block_factor, block_factor);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        InitRstdData(usrWorkspace);
#endif
        // pipe alloc memory to queue, the unit is Bytes
        uint32_t batchElems = batch_size_ * num_col;
        uint32_t tmpElems = batch_size_ * NUM_PER_REP_FP32;
        if (tmpElems < batchElems) {
            tmpElems = batchElems;
        }
        pipe.InitBuffer(inQueueGamma, BUFFER_NUM, num_col * sizeof(T_GAMMA));
        pipe.InitBuffer(outQueueRstd, BUFFER_NUM, row_factor * sizeof(float));
        pipe.InitBuffer(batchXBuf, batchElems * sizeof(T));
        pipe.InitBuffer(batchX2Buf, batchElems * sizeof(float));
        if (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
            pipe.InitBuffer(batchXFp32Buf, batchElems * sizeof(float));
        }
        pipe.InitBuffer(batchTmpBuf, tmpElems * sizeof(float));
        pipe.InitBuffer(batchRstdBuf, batch_size_ * sizeof(float));
        pipe.InitBuffer(gammaBuf, batchElems * sizeof(float));
        pipe.InitBuffer(gammaSrcBuf, num_col * sizeof(float));
    }

    __aicore__ inline void InitRstdData(GM_ADDR usrWorkspace)
    {
        uint32_t row_factor_align = ROUND_UP(row_factor, NUM_PER_BLK_FP32);
        pipe.InitBuffer(outTmpZeroBuf, row_factor_align * sizeof(float));
        LocalTensor<float> temp_zero_tensor = outTmpZeroBuf.Get<float>();
        Duplicate(temp_zero_tensor, (float)0.0, row_factor_align);
        PipeBarrier<PIPE_ALL>();
        uint64_t i_o_max = CeilDiv(row_work, static_cast<uint64_t>(row_factor));
        uint64_t row_tail = row_work - (i_o_max - 1) * row_factor;
        for (uint64_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            DataCopy(rstdGm[i_o * row_factor], temp_zero_tensor, row_factor_align);
        }
        DataCopy(rstdGm[(i_o_max - 1) * row_factor], temp_zero_tensor,
                 ROUND_UP(static_cast<uint32_t>(row_tail), NUM_PER_BLK_FP32));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitVar(const RMSNormTilingData* tiling)
    {
        is_gemma = tiling->is_gemma;
        num_row = tiling->num_row;
        num_col = tiling->num_col;
        block_factor = tiling->block_factor;
        row_factor = tiling->row_factor;
        ub_factor = tiling->ub_factor;
        epsilon = tiling->epsilon;
        if (num_col != 0) {
            avg_factor = (float)1.0 / num_col;
        } else {
            avg_factor = 0;
        }

        num_row_align = ROUND_UP(num_row, NUM_PER_BLK_FP32);
    }
    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.DeQue<T_GAMMA>();
        BroadcastGamma(gammaLocal);

        uint64_t i_o_max = CeilDiv(row_work, static_cast<uint64_t>(row_factor));
        uint64_t row_tail = row_work - (i_o_max - 1) * row_factor;

        for (uint64_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            SubProcess(i_o, row_factor, gammaLocal);
        }
        SubProcess(i_o_max - 1, row_tail, gammaLocal);
        inQueueGamma.FreeTensor(gammaLocal);
    }

    // Broadcast gamma (num_col) to gammaBuf (batch_size_ x num_col) once, in fp32.
    __aicore__ inline void BroadcastGamma(LocalTensor<T_GAMMA> gammaLocal)
    {
        LocalTensor<float> gammaBufT = gammaBuf.Get<float>();
        LocalTensor<uint8_t> bcastTmp = batchTmpBuf.Get<uint8_t>();
        const uint32_t srcShape[2] = {1, static_cast<uint32_t>(num_col)};
        const uint32_t dstShape[2] = {batch_size_, static_cast<uint32_t>(num_col)};
        if constexpr (is_same<T_GAMMA, float>::value) {
            BroadCast<float, DIM_NUM, 0>(gammaBufT, gammaLocal, dstShape, srcShape, bcastTmp);
        } else {
            LocalTensor<float> gammaSrc = gammaSrcBuf.Get<float>();
            Cast(gammaSrc, gammaLocal, RoundMode::CAST_NONE, num_col);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 0>(gammaBufT, gammaSrc, dstShape, srcShape, bcastTmp);
        }
        PipeBarrier<PIPE_V>();
        if (is_gemma == 1) {
            Adds(gammaBufT, gammaBufT, static_cast<float>(1.0), batch_size_ * num_col);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void SubProcess(uint64_t i_o, uint64_t calc_row_num, LocalTensor<T_GAMMA>& gammaLocal)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.AllocTensor<float>();
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
        Duplicate(rstdLocal, (float)0.0,
                  static_cast<uint32_t>((calc_row_num + NUM_PER_BLK_FP32 - 1) / NUM_PER_BLK_FP32 * NUM_PER_BLK_FP32));
#endif
        uint64_t baseRow = static_cast<uint64_t>(i_o) * row_factor;
        uint32_t done = 0;
        while (done < calc_row_num) {
            uint32_t curB = static_cast<uint32_t>(calc_row_num - done);
            if (curB > batch_size_) {
                curB = batch_size_;
            }
            ComputeBatch(baseRow + done, done, curB, rstdLocal);
            done += curB;
        }
        outQueueRstd.EnQue<float>(rstdLocal);
        CopyOutRstd(i_o, calc_row_num);
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.AllocTensor<T_GAMMA>();
        DataCopyCustom<T_GAMMA>(gammaLocal, gammaGm, num_col);
        inQueueGamma.EnQue(gammaLocal);
    }

    // Batched compute for curB consecutive rows starting at globalRowOffset.
    // localStart is the offset of the first row within the current outer block (for rstdLocal).
    __aicore__ inline void ComputeBatch(uint64_t globalRowOffset, uint32_t localStart, uint32_t curB,
                                        LocalTensor<float> rstdLocal)
    {
        uint32_t elementNum = curB * num_col;
        LocalTensor<T> xLocal = batchXBuf.Get<T>();
        LocalTensor<float> x2 = batchX2Buf.Get<float>();
        LocalTensor<float> tmpLocal = batchTmpBuf.Get<float>();
        LocalTensor<float> bRstd = batchRstdBuf.Get<float>();
        LocalTensor<float> gammaBufT = gammaBuf.Get<float>();
        LocalTensor<float> xFp32;
        if constexpr (is_same<T, float>::value) {
            xFp32 = batchXBuf.Get<float>();
        } else {
            xFp32 = batchXFp32Buf.Get<float>();
        }

        // 1. Load x for curB rows and compute x^2 (fp32).
        DataCopyCustom<T>(xLocal, xGm[globalRowOffset * num_col], curB * num_col);
        if constexpr (is_same<T, float>::value) {
            Mul(x2, xFp32, xFp32, elementNum);
        } else {
            Cast(xFp32, xLocal, RoundMode::CAST_NONE, elementNum);
            PipeBarrier<PIPE_V>();
            Mul(x2, xFp32, xFp32, elementNum);
        }
        PipeBarrier<PIPE_V>();

        // 2. Multi-row reduce: bRstd[r] = sum(x^2) for row r.
        ReduceSumMultiN(bRstd, x2, tmpLocal, curB, num_col, num_col);
        PipeBarrier<PIPE_V>();
        Muls(bRstd, bRstd, avg_factor, curB);
        PipeBarrier<PIPE_V>();
        Adds(bRstd, bRstd, epsilon, curB);
        PipeBarrier<PIPE_V>();
        Sqrt(bRstd, bRstd, curB);
        PipeBarrier<PIPE_V>();
        Duplicate(tmpLocal, ONE, curB);
        PipeBarrier<PIPE_V>();
        Div(bRstd, tmpLocal, bRstd, curB);
        PipeBarrier<PIPE_V>();

        // Store rstd for these rows into the output rstd buffer.
        event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);
        for (uint32_t r = 0; r < curB; r++) {
            rstdLocal.SetValue(localStart + r, bRstd.GetValue(r));
        }

        // 3. x2 = x * rstd (broadcast rstd across the row).
        const uint32_t srcShape[2] = {curB, 1};
        const uint32_t dstShape[2] = {curB, static_cast<uint32_t>(num_col)};
        auto sharedTmpLocal = tmpLocal.ReinterpretCast<uint8_t>();
        BroadCast<float, DIM_NUM, 1>(x2, bRstd, dstShape, srcShape, sharedTmpLocal);
        PipeBarrier<PIPE_V>();
        Mul(x2, xFp32, x2, elementNum);
        PipeBarrier<PIPE_V>();

        // 4. x2 = x2 * gamma (gamma already broadcast to (batch_size_ x num_col)).
        Mul(x2, x2, gammaBufT, elementNum);
        PipeBarrier<PIPE_V>();

        // 5. Cast to T and copy out y.
        if constexpr (is_same<T, float>::value) {
            DataCopyCustom<float>(yGm[globalRowOffset * num_col], x2, curB * num_col);
        } else {
            LocalTensor<T> yLocal = batchXBuf.Get<T>();
            if constexpr (is_same<T, half>::value) {
                Cast(yLocal, x2, RoundMode::CAST_NONE, elementNum);
            } else {
                Cast(yLocal, x2, RoundMode::CAST_RINT, elementNum);
            }
            PipeBarrier<PIPE_V>();
            DataCopyCustom<T>(yGm[globalRowOffset * num_col], yLocal, curB * num_col);
        }
    }

    __aicore__ inline void CopyOutRstd(uint64_t outer_progress, uint64_t num)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();
        uint32_t copyRstdNumAlgin32 = static_cast<uint32_t>((num + NUM_PER_BLK_FP32 - 1) / NUM_PER_BLK_FP32 *
                                                            NUM_PER_BLK_FP32);
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        DataCopyCustom<float>(rstdGm[outer_progress * row_factor], rstdLocal, num);
#else
        SetAtomicAdd<float>();
        DataCopy(rstdGm[outer_progress * row_factor], rstdLocal, copyRstdNumAlgin32);
        SetAtomicNone();
#endif
        outQueueRstd.FreeTensor(rstdLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGamma;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueRstd;

    TBuf<TPosition::VECCALC> batchXBuf;
    TBuf<TPosition::VECCALC> batchX2Buf;
    TBuf<TPosition::VECCALC> batchXFp32Buf;
    TBuf<TPosition::VECCALC> batchTmpBuf;
    TBuf<TPosition::VECCALC> batchRstdBuf;
    TBuf<TPosition::VECCALC> gammaBuf;
    TBuf<TPosition::VECCALC> gammaSrcBuf;
    TBuf<TPosition::VECCALC> outTmpZeroBuf;
    GlobalTensor<T> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> rstdGm;

    uint64_t num_row;
    uint64_t num_col;
    uint64_t block_factor; // number of calculations rows on each core
    uint32_t row_factor;
    uint32_t ub_factor;
    uint32_t batch_size_ = 1;
    uint64_t num_row_align;
    float epsilon;
    float avg_factor;
    int32_t blockIdx_;
    uint64_t row_work = 1;
    uint8_t is_gemma = 0;
};
} // namespace RmsNorm
#endif // RMS_NORM_H_