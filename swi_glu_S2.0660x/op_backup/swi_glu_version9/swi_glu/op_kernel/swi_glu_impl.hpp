#ifndef OPP_SWI_GLU_IMPL_HPP
#define OPP_SWI_GLU_IMPL_HPP
#include "kernel_operator.h"

using namespace AscendC;
template <typename inType, typename outType, uint16_t bufferNum>
class SwigluVector {
public:
    __aicore__ inline SwigluVector() {}
    __aicore__ inline ~SwigluVector() = default;

protected:
    __aicore__ inline void InitUbBuffer(uint64_t tileLength);
    __aicore__ inline void Compute(uint64_t curTileLen);
    float beta = 1.0;
    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueA;
    TQue<QuePosition::VECIN, bufferNum> inQueueB;
    TQue<QuePosition::VECOUT, bufferNum> outQueueC;
    TBuf<TPosition::VECCALC> tmpQueue;

    GlobalTensor<inType> aGm;
    GlobalTensor<inType> bGm;
    GlobalTensor<outType> cGm;
};

template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::InitUbBuffer(uint64_t tileLength)
{
    pipe.InitBuffer(inQueueA, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(inQueueB, bufferNum, tileLength * sizeof(inType));
    pipe.InitBuffer(outQueueC, bufferNum, tileLength * sizeof(outType));
    pipe.InitBuffer(tmpQueue, tileLength * sizeof(float));
}

template <typename inType, typename outType, uint16_t bufferNum>
__aicore__ inline void SwigluVector<inType, outType, bufferNum>::Compute(uint64_t curTileLen)
{
    LocalTensor<inType> aLocal = inQueueA.template DeQue<inType>();
    LocalTensor<outType> cLocal = outQueueC.template AllocTensor<outType>();
    PipeBarrier<PIPE_V>();
    Muls(cLocal, aLocal, beta, curTileLen);
    PipeBarrier<PIPE_V>();
    Exp(cLocal, cLocal, curTileLen);
    PipeBarrier<PIPE_V>();
    Adds(cLocal, cLocal, (outType)(1.0), curTileLen);
    PipeBarrier<PIPE_V>();
    Div(cLocal, aLocal, cLocal, curTileLen);
    PipeBarrier<PIPE_V>();
    inQueueA.template FreeTensor(aLocal);

    LocalTensor<inType> bLocal = inQueueB.template DeQue<inType>();
    PipeBarrier<PIPE_V>();
    Mul(cLocal, cLocal, bLocal, curTileLen);
    PipeBarrier<PIPE_V>();
    inQueueB.template FreeTensor(bLocal);
    outQueueC.template EnQue<outType>(cLocal);
}
#endif // OPP_SWI_GLU_IMPL_HPP
