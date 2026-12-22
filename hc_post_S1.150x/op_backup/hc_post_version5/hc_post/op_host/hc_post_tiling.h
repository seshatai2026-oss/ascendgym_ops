#ifndef HC_POST_TILING_H_
#define HC_POST_TILING_H_

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "error/ops_error.h"
#include "platform/platform_info.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HcPostTilingData)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, bsParam);
TILING_DATA_FIELD_DEF(int64_t, hcParam);
TILING_DATA_FIELD_DEF(int64_t, dParam);
TILING_DATA_FIELD_DEF(int64_t, batchOneCore);
TILING_DATA_FIELD_DEF(int64_t, batchOneCoreTail);
TILING_DATA_FIELD_DEF(int64_t, frontCore);
TILING_DATA_FIELD_DEF(int64_t, dSplitTime);
TILING_DATA_FIELD_DEF(int64_t, dOnceDealing);
TILING_DATA_FIELD_DEF(int64_t, dLastDealing);
TILING_DATA_FIELD_DEF(int64_t, totalTasks);
TILING_DATA_FIELD_DEF(int64_t, tasksPerCore);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(HcPost, HcPostTilingData)

struct HcPostCompileInfo {
};

class HcPostTilingRegbase {
public:
    explicit HcPostTilingRegbase(gert::TilingContext* context) : context_(context) {}
    ~HcPostTilingRegbase() {}
    ge::graphStatus RunTilingRegbase();
protected:
    ge::graphStatus DoOpTilingRegbase();
    ge::graphStatus GetPlatformInfoRegbase();
    ge::graphStatus GetShapeInfoRegbase();
    ge::graphStatus GetInputShapeInfoRegbase();
    ge::graphStatus PostTilingRegbase();
private:
    ge::graphStatus GetInputDtypeInfoRegbase();
    HcPostTilingData tilingRegbaseData_;
    int64_t coreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t ubBlockSize_ = 0;
    int64_t bsParam_ = 0;
    int64_t dParam_ = 0;
    int64_t hcParam_ = 0;
    int64_t batchSize_ = 0;
    int64_t tilingKey_ = 0;
    gert::TilingContext *context_ = nullptr;
};

class HcPostTiling {
public:
    explicit HcPostTiling(gert::TilingContext* context) : context_(context) {}
    ~HcPostTiling() {}
    ge::graphStatus RunTiling();
protected:
    ge::graphStatus DoOpTiling();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeInfo();
    ge::graphStatus GetInputShapeInfo();
    ge::graphStatus PostTiling();
private:
    ge::graphStatus GetInputDtypeInfo();
    HcPostTilingData tilingData_;
    int64_t coreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t ubBlockSize_ = 0;
    int64_t bsParam_ = 0;
    int64_t dParam_ = 0;
    int64_t hcParam_ = 0;
    gert::TilingContext *context_ = nullptr;
};

} // namespace optiling

#endif // HC_POST_TILING_H_