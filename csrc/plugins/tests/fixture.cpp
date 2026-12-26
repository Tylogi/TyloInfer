#include "plugins/abi.h"
namespace {
int32_t TYLOINFER_PLUGIN_CALL probe(char*, size_t) { return 1; }
const void* TYLOINFER_PLUGIN_CALL interface(const char*, uint32_t) { return nullptr; }
const TyloInferPluginV1 api{sizeof(TyloInferPluginV1),
#ifdef TYLOINFER_TEST_BAD_ABI
                            TYLOINFER_PLUGIN_ABI + 1,
#else
                            TYLOINFER_PLUGIN_ABI,
#endif
                            TYLOINFER_PLUGIN_CUDA,     12, "fixture", "1", probe, interface};
} // namespace
extern "C" TYLOINFER_PLUGIN_EXPORT const TyloInferPluginV1* TYLOINFER_PLUGIN_CALL
tyloinfer_optimization_query(const TyloInferPluginHostV1*) {
    return &api;
}
