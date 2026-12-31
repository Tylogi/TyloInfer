#pragma once

#include "engine/tensor/encoding/encoded.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::encoding {

// FP8 SQ: one packed blob with per-row quantization and symbol offsets.
class Fp8SqTensor final : public EncodedTensor {
    std::shared_ptr<EncodedTensor> cloned() const override { return std::make_shared<Fp8SqTensor>(*this); }

  public:
    std::string dtype;
    tensor::DenseTensor blob;
    tensor::DenseTensor row_q;
    tensor::DenseTensor row_symbol_byte_offsets;
    int64_t out = 0;
    int64_t neuron_len = 0;
    int64_t block_rows = 0;
    int64_t block_columns = 0;
    int64_t scale_rows = 0;
    int64_t scale_columns = 0;
    int64_t scale_kind = 0;
    int64_t palettes_offset = 0;
    int64_t symbols_offset = 0;
    int64_t scales_offset = 0;
    // An expert may begin inside the first retained native scale block.
    int64_t scale_row_offset = 0;
    int format_version = 0;
    double aggregate_bpw = 0.0;
    double distribution_entropy = 0.0;

    std::vector<const tensor::DenseTensor*> buffers() const override {
        return {&blob, &row_q, &row_symbol_byte_offsets};
    }

  protected:
    const tensor::DenseTensor& primary() const override { return blob; }
    std::int64_t logical_rows() const override { return out; }
    std::int64_t logical_columns() const override { return neuron_len; }
};

// MXFP4 SQ: packed 4-bit payload plus per-row quantization and auxiliary codes.
class Mxfp4SqTensor final : public EncodedTensor {
    std::shared_ptr<EncodedTensor> cloned() const override { return std::make_shared<Mxfp4SqTensor>(*this); }

  public:
    tensor::DenseTensor blob;
    tensor::DenseTensor row_q;
    tensor::DenseTensor row_symbol_byte_offsets;
    tensor::DenseTensor row_auxiliary;
    int64_t bits = 0;
    int64_t out = 0;
    int64_t neuron_len = 0;
    int64_t matrix_scale_base = 0;
    int64_t q_sum = 0;
    int64_t sq4_rows = 0;
    int format_version = 0;
    double aggregate_bpw = 0.0;
    double distribution_entropy = 0.0;

    std::vector<const tensor::DenseTensor*> buffers() const override {
        return {&blob, &row_q, &row_symbol_byte_offsets, &row_auxiliary};
    }

  protected:
    const tensor::DenseTensor& primary() const override { return blob; }
    std::int64_t logical_rows() const override { return out; }
    std::int64_t logical_columns() const override { return neuron_len; }
};

} // namespace tyloi::encoding
