#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace tyloi::rpc {

struct Endpoint {
    std::string address;
    std::string token;
};
Endpoint read_endpoint(const std::filesystem::path& file, std::uint64_t expected_pid);

// Owns the local listener name and its discovery file for the lifetime of a
// running server.  The caller keeps this object alive until Server::Shutdown.
class EndpointLease final {
  public:
    // The parent directory is created as owner-only when it does not exist.
    // An existing directory is accepted only when it is already owner-only.
    static EndpointLease prepare_unix(std::filesystem::path socket_path);

    // Loopback is used by Windows and is also available on Unix for callers
    // that explicitly request a TCP endpoint (for example, discovery tests).
    static EndpointLease prepare_loopback(std::filesystem::path endpoint_file = {});

    EndpointLease(const EndpointLease&) = delete;
    EndpointLease& operator=(const EndpointLease&) = delete;
    ~EndpointLease();

    const std::string& address() const noexcept { return address_; }
    const std::string& bearer_token() const noexcept { return bearer_token_; }
    bool bearer_required() const noexcept { return !bearer_token_.empty(); }

    // Call once after BuildAndStart has returned.  For loopback, port must be
    // the selected OS port; for Unix it is ignored.  The discovery file is
    // written only when the caller supplied one to prepare_*.
    void publish(std::uint16_t port, std::uint64_t pid = 0);

  private:
    enum class Kind { unix_socket, loopback };

    EndpointLease(Kind kind, std::filesystem::path socket_path, std::filesystem::path endpoint_file,
                  std::string address, std::string bearer_token);

    void release() noexcept;

    Kind kind_;
    std::filesystem::path socket_path_;
    std::filesystem::path endpoint_file_;
    std::string address_;
    std::string bearer_token_;
    std::string published_json_;
    std::uint64_t socket_device_ = 0;
    std::uint64_t socket_inode_ = 0;
    bool published_ = false;
};

} // namespace tyloi::rpc
