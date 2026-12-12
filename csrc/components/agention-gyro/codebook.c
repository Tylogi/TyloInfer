/* Copyright 2026 AgentionAI (Laurent Zuijdwijk).
 * Apache-2.0; see LICENSE and NOTICE. */
#include "gyro_internal.h"

const uint16_t tq_codebook_f16[2 * TQ_CB_SIZE] = {
#include "codebook_f16.inc"
};
