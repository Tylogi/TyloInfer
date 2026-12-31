#pragma once

#include "engine/tensor/encoding/encoded.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace tyloi::encoding {

inline constexpr int64_t kNvq2JscXlGroupExecKernelFormat = 16;
inline constexpr int64_t kNvq3JscLGroupExecKernelFormat = 17;

// NVQ: vector-quantized indices plus auxiliary codes and a codebook.
class NvqTensor final : public EncodedTensor {
    std::shared_ptr<EncodedTensor> cloned() const override { return std::make_shared<NvqTensor>(*this); }

  public:
    tensor::DenseTensor indices_packed;
    tensor::DenseTensor aux_packed;
    tensor::DenseTensor sub_scale_packed;
    tensor::DenseTensor neuron_scale;
    tensor::DenseTensor codebook;
    // Optional decode-only int8 digits: NVQ1-L 8*v+delta, S 32*v+5*delta.
    // Canonical books retain the dense/CPU and reference decode contract.
    tensor::DenseTensor integer_codebook;
    // Complete NVQ1 GS24 records (S 4B, L 5B) replace indices_packed.
    bool decode_records_packed = false;
    // One byte-preserving group stream replaces indices/aux/states.
    bool dense_groups = false;
    uint32_t bank_map = 0;
    int64_t format = 0;
    int64_t kernel_format = 0;
    int64_t sign_mode = 0;
    int64_t sub_bits = 0;
    int64_t gs = 0;
    int64_t out = 0;
    int64_t ng = 0;
    int64_t neuron_len = 0;
    std::vector<int64_t> shape;

    const tensor::DenseTensor& decode_records() const noexcept {
        static const tensor::DenseTensor undefined;
        return decode_records_packed ? indices_packed : undefined;
    }

    std::vector<const tensor::DenseTensor*> buffers() const override {
        return {&indices_packed, &aux_packed, &sub_scale_packed, &neuron_scale, &codebook, &integer_codebook};
    }

  protected:
    const tensor::DenseTensor& primary() const override { return indices_packed; }
    std::int64_t logical_rows() const override { return out; }
    std::int64_t logical_columns() const override { return neuron_len; }
};

} // namespace tyloi::encoding
