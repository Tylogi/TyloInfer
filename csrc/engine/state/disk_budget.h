#pragma once

#include "engine/io/path.h"

#include <cstdint>
#include <filesystem>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace tyloi::cache {

class DiskBudgetLock {
  public:
    explicit DiskBudgetLock(const std::filesystem::path& path, bool wait = true);
    ~DiskBudgetLock();
    DiskBudgetLock(const DiskBudgetLock&) = delete;
    DiskBudgetLock& operator=(const DiskBudgetLock&) = delete;
    bool locked() const { return locked_; }

  private:
    bool locked_ = false;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

std::filesystem::path disk_budget_directory();

std::uint64_t disk_volume(const std::filesystem::path& path);

std::uint64_t disk_reserved_locked(const std::filesystem::path& root, std::uint64_t volume);

class DiskWriteGuard {
  public:
    DiskWriteGuard(const std::filesystem::path& directory, std::uint64_t bytes, std::uint64_t margin = 0,
                   const std::filesystem::path& budget_directory = disk_budget_directory());
    bool allowed() const { return allowed_; }

  private:
    static std::filesystem::path prepare(const std::filesystem::path& root);
    std::filesystem::path root_;
    DiskBudgetLock lock_;
    bool allowed_ = false;
};

std::uint64_t unreserved_disk_space(const std::filesystem::path& directory, std::uint64_t managed = 0);

} // namespace tyloi::cache
