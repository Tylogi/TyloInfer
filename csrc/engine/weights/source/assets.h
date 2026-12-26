#pragma once

#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tyloi::source {

class Assets final {
  public:
    void add(std::string name, const std::filesystem::path& path);
    void add(std::string name, std::string payload);
    void add_directory(const std::filesystem::path& directory);

    bool has(std::string_view name) const noexcept;
    std::vector<std::byte> read(std::string_view name,
                                std::size_t maximum = std::numeric_limits<std::size_t>::max()) const;
    std::vector<std::string> names() const;
    const auto& files() const noexcept { return paths_; }

  private:
    std::unordered_map<std::string, std::filesystem::path> paths_;
    std::unordered_map<std::string, std::vector<std::byte>> inline_;
};

} // namespace tyloi::source
