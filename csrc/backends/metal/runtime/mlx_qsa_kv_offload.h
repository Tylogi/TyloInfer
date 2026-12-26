#pragma once

#include "mlx_transformer.h"
#include "engine/state/kv/qsa_sequence.h"

#include <memory>
#include <optional>

namespace tyloi::metal {

inline constexpr int kMlxQsaIndexPriority = 2;

struct MlxQsaKvSnapshot {
    tyloi::cache::QsaKvSequenceSnapshot rows;
    int heads = 0;
    int dimension = 0;
    int maximum = 0;
    mlx::core::Dtype dtype = mlx::core::float16;
    tyloi::state::KvQuantization quantization;
    MlxKvCacheSnapshot materialize(int start, int count) const;
    MlxQsaKvSnapshot prefix(int position) const;
};

struct MlxQsaIndexSnapshot {
    tyloi::cache::QsaKvSequenceSnapshot rows;
    int width = 0;
    mlx::core::Dtype dtype = mlx::core::float16;
};

struct MlxQsaStagedRows {
    mlx::core::array rows;
    // A visibility mask for dense attention, or per-query row indices after remapping.
    mlx::core::array selection;
    bool remapped = false;
};

class MlxQsaIndexOffload {
  public:
    MlxQsaIndexOffload(std::shared_ptr<tyloi::cache::QsaKvStore> store, int width, mlx::core::Dtype dtype,
                       int priority);
    void append(const mlx::core::array& keys);
    mlx::core::array view(int start, int count) const;
    std::optional<mlx::core::array> try_view() const;
    mlx::core::array gather(const mlx::core::array& indices) const;
    // Read overlapping selections into a shared key buffer when it fits.
    // Remapping can share unpacking for selections beyond the dense mask limit.
    std::optional<MlxQsaStagedRows> gather_union(const mlx::core::array& indices,
                                                 const mlx::core::array* resident = nullptr,
                                                 bool allow_remap = false) const;
    // With reserve_current_group, the last index is the query's own group.
    // Unused history entries in that mode are represented by -1.
    mlx::core::array select(const mlx::core::array& query, int offset, int ratio, int budget,
                            const std::optional<mlx::core::array>& head_weights = std::nullopt,
                            bool reserve_current_group = false) const;
    MlxQsaIndexSnapshot snapshot() const;
    void restore(const MlxQsaIndexSnapshot& state);
    void trim(int position);
    int position() const noexcept;

  private:
    tyloi::cache::QsaKvSequence rows_;
    int width_;
    mlx::core::Dtype dtype_;
};

std::shared_ptr<tyloi::cache::QsaKvStore> mlx_qsa_kv_offload_store();
void mlx_set_qsa_kv_offload_store(const std::shared_ptr<tyloi::cache::QsaKvStore>& store);
std::shared_ptr<tyloi::cache::QsaKvStore> mlx_configure_qsa_kv_offload(int maximum, int layers, int heads,
                                                                       int dimension, int index_width, int ratio);

class MlxQsaKvOffload {
  public:
    MlxQsaKvOffload(std::shared_ptr<tyloi::cache::QsaKvStore> store, int heads, int dimension, int maximum, int ratio);
    void append(const mlx::core::array& key, const mlx::core::array& value);
    void append_snapshot(const MlxKvCacheSnapshot& source);
    mlx::core::array attention(const mlx::core::array& query, const std::optional<mlx::core::array>& blocks,
                               int query_offset, int budget) const;
    MlxQsaKvSnapshot snapshot() const;
    void restore(const MlxQsaKvSnapshot& state);
    void trim(int position);
    int position() const noexcept;
    std::size_t resident_bytes() const noexcept;

  private:
    std::shared_ptr<tyloi::cache::QsaKvStore> store_;
    tyloi::state::KvQuantization quantization_;
    tyloi::cache::QsaKvSequence rows_;
    int heads_, dimension_, maximum_, ratio_;
    mlx::core::Dtype dtype_ = mlx::core::float16;
};

} // namespace tyloi::metal
