#pragma once

#include "engine/weights/source/gguf.h"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace tyloi::gguf {

Record prepare(const ShardTensorInfo& tensor, std::string name, std::vector<std::int64_t> shape,
               bool engram_rows = false);
void normalize(Record& record, const ShardTensorInfo& tensor, bool decay_log);
Record join(std::string name, const Record& query, const Record& key);
std::array<Record, 2> split_fusion(const Record& packed, int type, std::int64_t hidden,
                                   std::array<std::string, 2> names);
Record join_experts(std::string name, const std::string& bank_prefix, const Record& type_map,
                    const std::unordered_map<std::string, Record>& records, Metadata::Array& layout,
                    std::vector<std::string>& bank_names);
Record integers(std::string name, const std::vector<std::int64_t>& values);

} // namespace tyloi::gguf
