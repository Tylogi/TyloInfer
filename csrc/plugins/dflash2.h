#ifndef TYLOINFER_PLUGIN_DFLASH2_H
#define TYLOINFER_PLUGIN_DFLASH2_H
#include "plugins/abi.h"

#define TYLOINFER_DFLASH2_INTERFACE "dflash2.cuda"
#define TYLOINFER_DFLASH2_INTERFACE_VERSION 1u

enum TyloInferDFlash2ModeV1 {
    TYLOINFER_DFLASH2_EDGES = 0,      /* [1 + (rows - 1) * candidates, candidates] packed scores/IDs */
    TYLOINFER_DFLASH2_CONFIDENCE = 1, /* [rows] packed probabilities/IDs */
    TYLOINFER_DFLASH2_WINDOW = 2      /* [rows + 1] anchor followed by greedy IDs */
};

typedef struct TyloInferDFlash2BlockV1 {
    const int64_t* compact;
    const int64_t* anchor;
    const uint16_t* predecessor;
    const uint16_t* successor;
    const float* hidden;
    int64_t* output;
    void* stream;
    int32_t rows, candidates, rank, vocabulary;
    uint32_t compact_successor, mode;
} TyloInferDFlash2BlockV1;

typedef struct TyloInferDFlash2V1 {
    uint32_t struct_size, version;
    int32_t(TYLOINFER_PLUGIN_CALL* select_cuda)(const TyloInferDFlash2BlockV1*, char*, size_t);
    /* Optional prefix planner for an adaptive, single-lane greedy block. */
    int32_t(TYLOINFER_PLUGIN_CALL* verification_width)(const int64_t*, int32_t, int32_t, double, double);
    int32_t(TYLOINFER_PLUGIN_CALL* initial_width)(int32_t maximum, int32_t lanes);
    /* Completed short prefixes and attempts are specific to this request. */
    int32_t(TYLOINFER_PLUGIN_CALL* plan_with_history)(const int64_t*, int32_t, int32_t, double, double,
                                                      uint64_t prefix_hits, uint64_t prefix_trials);
} TyloInferDFlash2V1;
#endif
