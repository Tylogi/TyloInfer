#pragma once

#include "transport/rpc/server.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace tyloi::host {

class Process final : public rpc::WorkerProcess {
  public:
    Process(const std::filesystem::path& worker_bin, const std::string& devices, std::string log_level);
    ~Process() override;

    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    const std::string& address() const override;
    const std::string& token() const override;
    int wait() override;
    void terminate() override;

  private:
    struct Impl;
    static void terminate_noexcept(Impl&) noexcept;
    static void reap_noexcept(Impl&) noexcept;
    std::unique_ptr<Impl> impl_;
    std::string address_;
    std::string token_;
};

} // namespace tyloi::host
