#include "fixture.h"

extern "C" TYLOINFER_PLUGIN_EXPORT const TyloInferPluginV1* TYLOINFER_PLUGIN_CALL
tyloinfer_optimization_query(const TyloInferPluginHostV1*) {
    static constexpr auto api = fixture(TYLOINFER_PLUGIN_ABI + 1);
    return &api;
}
