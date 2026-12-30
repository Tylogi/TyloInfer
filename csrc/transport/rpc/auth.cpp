#include "auth.h"
#include "bearer.h"

#include <nlohmann/json.hpp>
#include <openssl/crypto.h>
#include <openssl/rand.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <AccCtrl.h>
#include <Aclapi.h>
#else
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace tyloi::rpc {
namespace {

constexpr std::string_view kBearerPrefix = "Bearer ";

[[noreturn]] void throw_error(const char* operation) {
#ifdef _WIN32
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
#else
    throw std::system_error(errno, std::generic_category(), operation);
#endif
}

std::string random_hex() {
    std::array<unsigned char, 32> bytes{};
    if (RAND_bytes(bytes.data(), bytes.size()) != 1)
        throw std::runtime_error("Cannot obtain endpoint randomness");
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2);
    for (const auto byte : bytes) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 0xf]);
    }
    return result;
}

#ifndef _WIN32
void check_private_directory(const std::filesystem::path& path) {
    struct stat info{};
    if (lstat(path.c_str(), &info) != 0)
        throw_error("lstat endpoint directory");
    if (!S_ISDIR(info.st_mode))
        throw std::runtime_error("endpoint parent is not a directory");
    if (info.st_uid != geteuid() || (info.st_mode & 0777) != 0700)
        throw std::runtime_error("endpoint parent must be owner-only (0700)");
}

void ensure_private_directory(const std::filesystem::path& path) {
    if (path.empty() || !path.is_absolute())
        throw std::invalid_argument("endpoint parent must be an absolute path");

    std::vector<std::filesystem::path> missing;
    auto cursor = path;
    for (;;) {
        struct stat info{};
        if (stat(cursor.c_str(), &info) == 0)
            break;
        if (errno != ENOENT)
            throw_error("stat endpoint parent");
        missing.push_back(cursor);
        const auto parent = cursor.parent_path();
        if (parent.empty() || parent == cursor)
            throw std::runtime_error("endpoint parent has no existing ancestor");
        cursor = parent;
    }

    for (auto it = missing.rbegin(); it != missing.rend(); ++it) {
        if (mkdir(it->c_str(), 0700) != 0 && errno != EEXIST)
            throw_error("mkdir endpoint parent");
        check_private_directory(*it);
    }
    if (missing.empty())
        check_private_directory(path);
}

struct FileIdentity {
    std::uint64_t device = 0;
    std::uint64_t inode = 0;
};

FileIdentity socket_identity(const std::filesystem::path& path) {
    struct stat info{};
    if (lstat(path.c_str(), &info) != 0)
        throw_error("lstat Unix socket");
    if (!S_ISSOCK(info.st_mode) || info.st_uid != geteuid())
        throw std::runtime_error("listener path is not an owned Unix socket");
    return {static_cast<std::uint64_t>(info.st_dev), static_cast<std::uint64_t>(info.st_ino)};
}

void remove_stale_socket(const std::filesystem::path& path) {
    struct stat initial{};
    if (lstat(path.c_str(), &initial) != 0) {
        if (errno == ENOENT)
            return;
        throw_error("lstat listener path");
    }
    if (!S_ISSOCK(initial.st_mode) || initial.st_uid != geteuid())
        throw std::runtime_error("listener path is not an owned Unix socket");

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const std::string native_path = path.string();
    if (native_path.size() >= sizeof(address.sun_path))
        throw std::invalid_argument("Unix socket path is too long");
    std::memcpy(address.sun_path, native_path.c_str(), native_path.size() + 1);

    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0)
        throw_error("socket stale listener probe");
    const int result = connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address));
    const int connect_errno = result == 0 ? 0 : errno;
    close(fd);
    if (result == 0)
        throw std::runtime_error("Unix listener is already live");
    if (connect_errno != ECONNREFUSED && connect_errno != ECONNRESET) {
        if (connect_errno == ENOENT)
            return;
        errno = connect_errno;
        throw_error("probe Unix listener");
    }

    struct stat current{};
    if (lstat(path.c_str(), &current) != 0) {
        if (errno == ENOENT)
            return;
        throw_error("recheck Unix listener");
    }
    if (current.st_dev != initial.st_dev || current.st_ino != initial.st_ino)
        throw std::runtime_error("Unix listener changed during stale probe");
    if (unlink(path.c_str()) != 0 && errno != ENOENT)
        throw_error("remove stale Unix listener");
}

void chmod_socket(const std::filesystem::path& path) {
    (void)socket_identity(path);
    if (chmod(path.c_str(), 0600) != 0)
        throw_error("chmod Unix listener");
}

void remove_owned_socket(const std::filesystem::path& path, FileIdentity identity) noexcept {
    struct stat info{};
    if (lstat(path.c_str(), &info) != 0 || !S_ISSOCK(info.st_mode) || info.st_uid != geteuid() ||
        info.st_dev != static_cast<dev_t>(identity.device) || info.st_ino != static_cast<ino_t>(identity.inode))
        return;
    (void)unlink(path.c_str());
}

std::uint64_t current_pid() { return static_cast<std::uint64_t>(getpid()); }
#else

void ensure_private_directory(const std::filesystem::path& path) {
    if (path.empty())
        throw std::invalid_argument("endpoint parent must not be empty");
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error)
        throw std::system_error(error, "create endpoint parent");
}

std::uint64_t current_pid() { return static_cast<std::uint64_t>(GetCurrentProcessId()); }

class OwnerOnlyFileSecurity final {
  public:
    OwnerOnlyFileSecurity() {
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
            throw_error("OpenProcessToken");
        try {
            DWORD size = 0;
            (void)GetTokenInformation(token, TokenUser, nullptr, 0, &size);
            if (size == 0)
                throw_error("GetTokenInformation size");
            sid_.resize(size);
            if (!GetTokenInformation(token, TokenUser, sid_.data(), size, &size))
                throw_error("GetTokenInformation");

            const auto* user = reinterpret_cast<const TOKEN_USER*>(sid_.data());
            EXPLICIT_ACCESSW access{};
            access.grfAccessPermissions = GENERIC_ALL;
            access.grfAccessMode = SET_ACCESS;
            access.grfInheritance = NO_INHERITANCE;
            access.Trustee.TrusteeForm = TRUSTEE_IS_SID;
            access.Trustee.TrusteeType = TRUSTEE_IS_USER;
            access.Trustee.ptstrName = reinterpret_cast<LPWSTR>(user->User.Sid);

            const DWORD acl_result = SetEntriesInAclW(1, &access, nullptr, &acl_);
            if (acl_result != ERROR_SUCCESS)
                throw std::system_error(static_cast<int>(acl_result), std::system_category(), "SetEntriesInAcl");
            if (!InitializeSecurityDescriptor(&descriptor_, SECURITY_DESCRIPTOR_REVISION))
                throw_error("InitializeSecurityDescriptor");
            if (!SetSecurityDescriptorDacl(&descriptor_, TRUE, acl_, FALSE))
                throw_error("SetSecurityDescriptorDacl");
            if (!SetSecurityDescriptorControl(&descriptor_, SE_DACL_PROTECTED, SE_DACL_PROTECTED))
                throw_error("SetSecurityDescriptorControl");
            attributes_.nLength = sizeof(attributes_);
            attributes_.lpSecurityDescriptor = &descriptor_;
            attributes_.bInheritHandle = FALSE;
            CloseHandle(token);
            token = nullptr;
        } catch (...) {
            if (token != nullptr)
                CloseHandle(token);
            if (acl_)
                LocalFree(acl_);
            throw;
        }
    }

    OwnerOnlyFileSecurity(const OwnerOnlyFileSecurity&) = delete;
    OwnerOnlyFileSecurity& operator=(const OwnerOnlyFileSecurity&) = delete;

    ~OwnerOnlyFileSecurity() {
        if (acl_ != nullptr)
            LocalFree(acl_);
    }

    SECURITY_ATTRIBUTES* attributes() noexcept { return &attributes_; }

  private:
    std::vector<unsigned char> sid_;
    PACL acl_ = nullptr;
    SECURITY_DESCRIPTOR descriptor_{};
    SECURITY_ATTRIBUTES attributes_{};
};
#endif

std::filesystem::path temporary_name(const std::filesystem::path& target) {
    auto temporary = target;
    temporary += ".tmp-" + random_hex().substr(0, 16);
    return temporary;
}

#ifndef _WIN32
void write_all(int fd, std::string_view data) {
    std::size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t count = write(fd, data.data() + offset, data.size() - offset);
        if (count > 0) {
            offset += static_cast<std::size_t>(count);
            continue;
        }
        if (count < 0 && errno == EINTR)
            continue;
        throw_error("write endpoint file");
    }
}
#else
void write_handle(HANDLE handle, std::string_view data) {
    std::size_t offset = 0;
    while (offset < data.size()) {
        const DWORD count = static_cast<DWORD>(std::min<std::size_t>(data.size() - offset, MAXDWORD));
        DWORD written = 0;
        if (!WriteFile(handle, data.data() + offset, count, &written, nullptr) || written == 0)
            throw_error("write endpoint file");
        offset += written;
    }
}
#endif

void remove_file_noexcept(const std::filesystem::path& path) noexcept {
#ifdef _WIN32
    (void)DeleteFileW(path.c_str());
#else
    (void)unlink(path.c_str());
#endif
}

void write_private_atomic(const std::filesystem::path& target, std::string_view data) {
    ensure_private_directory(target.parent_path());
    const auto temporary = temporary_name(target);
#ifdef _WIN32
    OwnerOnlyFileSecurity security;
    HANDLE handle = CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, security.attributes(), CREATE_NEW,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        throw_error("create endpoint file");
    try {
        write_handle(handle, data);
        if (!FlushFileBuffers(handle))
            throw_error("flush endpoint file");
        if (!CloseHandle(handle)) {
            handle = INVALID_HANDLE_VALUE;
            throw_error("close endpoint file");
        }
        handle = INVALID_HANDLE_VALUE;
        if (!MoveFileExW(temporary.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw_error("rename endpoint file");
    } catch (...) {
        if (handle != INVALID_HANDLE_VALUE)
            (void)CloseHandle(handle);
        remove_file_noexcept(temporary);
        throw;
    }
#else
    const int fd = open(temporary.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0)
        throw_error("create endpoint file");
    bool open = true;
    try {
        write_all(fd, data);
        if (fsync(fd) != 0)
            throw_error("flush endpoint file");
        open = false;
        if (close(fd) != 0)
            throw_error("close endpoint file");
        if (rename(temporary.c_str(), target.c_str()) != 0)
            throw_error("rename endpoint file");
    } catch (...) {
        if (open)
            (void)close(fd);
        remove_file_noexcept(temporary);
        throw;
    }
#endif
}

bool same_file_contents(const std::filesystem::path& path, std::string_view expected) noexcept {
    try {
        if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path)) ||
            std::filesystem::file_size(path) != expected.size())
            return false;
        std::ifstream input(path, std::ios::binary);
        return input && std::equal(expected.begin(), expected.end(), std::istreambuf_iterator<char>(input),
                                   std::istreambuf_iterator<char>());
    } catch (const std::exception&) {
        return false;
    }
}

void remove_endpoint_if_owned(const std::filesystem::path& path, std::string_view expected) noexcept {
    if (!expected.empty() && same_file_contents(path, expected))
        remove_file_noexcept(path);
}

bool authorized(const std::multimap<grpc::string_ref, grpc::string_ref>& metadata, std::string_view expected_token) {
    if (expected_token.empty())
        return false;
    const auto [first, end] = metadata.equal_range("authorization");
    if (first == end || std::next(first) != end)
        return false;
    const std::string_view supplied(first->second.data(), first->second.size());
    return supplied.size() == kBearerPrefix.size() + expected_token.size() && supplied.starts_with(kBearerPrefix) &&
           CRYPTO_memcmp(supplied.data() + kBearerPrefix.size(), expected_token.data(), expected_token.size()) == 0;
}

class BearerInterceptor final : public grpc::experimental::Interceptor {
  public:
    BearerInterceptor(grpc::ServerContextBase* context, std::string token)
        : context_(context), token_(std::move(token)) {}

    void Intercept(grpc::experimental::InterceptorBatchMethods* methods) override {
        if (methods->QueryInterceptionHookPoint(
                grpc::experimental::InterceptionHookPoints::POST_RECV_INITIAL_METADATA) &&
            !authorized(context_->client_metadata(), token_)) {
            unauthorized_ = true;
        }
        if (unauthorized_ &&
            methods->QueryInterceptionHookPoint(grpc::experimental::InterceptionHookPoints::PRE_SEND_STATUS))
            methods->ModifySendStatus({grpc::StatusCode::UNAUTHENTICATED, "invalid bearer token"});
        methods->Proceed();
    }

  private:
    grpc::ServerContextBase* const context_;
    const std::string token_;
    bool unauthorized_ = false;
};

class BearerInterceptorFactory final : public grpc::experimental::ServerInterceptorFactoryInterface {
  public:
    explicit BearerInterceptorFactory(std::string token) : token_(std::move(token)) {}

    grpc::experimental::Interceptor* CreateServerInterceptor(grpc::experimental::ServerRpcInfo* info) override {
        return new BearerInterceptor(info->server_context(), token_);
    }

  private:
    const std::string token_;
};

} // namespace

Endpoint read_endpoint(const std::filesystem::path& file, std::uint64_t expected_pid) {
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(file)) ||
        std::filesystem::file_size(file) > 4096)
        throw std::invalid_argument("Invalid worker discovery file");
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
        throw std::system_error(errno, std::generic_category(), "Open worker endpoint");
    const auto document = nlohmann::json::parse(stream);
    if (document.size() != 4 || document.at("protocol_version") != 1 || document.at("pid") != expected_pid)
        throw std::invalid_argument("Unexpected worker process or protocol version");
    Endpoint result{document.at("endpoint").get<std::string>(), document.at("token").get<std::string>()};
    constexpr std::string_view prefix = "127.0.0.1:";
    if (!result.address.starts_with(prefix) || result.token.size() != 64 ||
        result.token.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("Invalid local endpoint or bearer token");
    std::uint16_t port = 0;
    const auto* end = result.address.data() + result.address.size();
    const auto parsed = std::from_chars(result.address.data() + prefix.size(), end, port);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !port)
        throw std::invalid_argument("Invalid worker port");
    return result;
}

EndpointLease EndpointLease::prepare_unix(std::filesystem::path socket_path) {
#ifdef _WIN32
    (void)socket_path;
    throw std::runtime_error("Unix domain sockets are unavailable on Windows");
#else
    if (!socket_path.is_absolute() || socket_path.native().find('\0') != std::string::npos ||
        socket_path.native().size() >= sizeof(sockaddr_un::sun_path))
        throw std::invalid_argument("Unix listener requires a short absolute path");
    ensure_private_directory(socket_path.parent_path());
    remove_stale_socket(socket_path);
    const auto address = "unix://" + socket_path.string();
    return EndpointLease(Kind::unix_socket, std::move(socket_path), {}, address, {});
#endif
}

EndpointLease EndpointLease::prepare_loopback(std::filesystem::path endpoint_file) {
    if (!endpoint_file.empty() && !endpoint_file.is_absolute())
        throw std::invalid_argument("endpoint file path must be absolute");
    return EndpointLease(Kind::loopback, {}, std::move(endpoint_file), "127.0.0.1:0", random_hex());
}

EndpointLease::EndpointLease(Kind kind, std::filesystem::path socket_path, std::filesystem::path endpoint_file,
                             std::string address, std::string bearer_token)
    : kind_(kind), socket_path_(std::move(socket_path)), endpoint_file_(std::move(endpoint_file)),
      address_(std::move(address)), bearer_token_(std::move(bearer_token)) {}

EndpointLease::~EndpointLease() { release(); }

void EndpointLease::publish(std::uint16_t port, std::uint64_t pid) {
    if (published_)
        throw std::logic_error("endpoint already published");
    if (pid == 0)
        pid = current_pid();

    if (kind_ == Kind::loopback) {
        if (port == 0)
            throw std::invalid_argument("loopback listener did not select a port");
        address_ = "127.0.0.1:" + std::to_string(port);
    } else {
#ifndef _WIN32
        chmod_socket(socket_path_);
        const auto identity = socket_identity(socket_path_);
        socket_device_ = identity.device;
        socket_inode_ = identity.inode;
#endif
    }

    published_ = true;
    if (!endpoint_file_.empty()) {
        try {
            published_json_ =
                nlohmann::json{{"endpoint", address_}, {"token", bearer_token_}, {"pid", pid}, {"protocol_version", 1}}
                    .dump();
            write_private_atomic(endpoint_file_, published_json_);
        } catch (...) {
            release();
            throw;
        }
    }
}

void EndpointLease::release() noexcept {
    if (!published_) {
#ifndef _WIN32
        if (kind_ == Kind::unix_socket && !socket_path_.empty()) {
            try {
                // BuildAndStart may bind before a later setup step fails. The
                // stale probe removes only an unconnected socket, never a
                // listener that won a race with this lease.
                remove_stale_socket(socket_path_);
            } catch (...) {
            }
        }
#endif
        return;
    }
    remove_endpoint_if_owned(endpoint_file_, published_json_);
#ifndef _WIN32
    if (kind_ == Kind::unix_socket)
        remove_owned_socket(socket_path_, {socket_device_, socket_inode_});
#endif
    published_ = false;
}

namespace internal {

BearerAuth::BearerAuth(std::string bearer_token) : token_(std::move(bearer_token)) {
    if (token_.empty())
        throw std::invalid_argument("bearer token must not be empty");
}

grpc::Status BearerAuth::check(const grpc::ServerContextBase& context) const {
    if (authorized(context.client_metadata(), token_))
        return grpc::Status::OK;
    return {grpc::StatusCode::UNAUTHENTICATED, "invalid bearer token"};
}

std::vector<std::unique_ptr<grpc::experimental::ServerInterceptorFactoryInterface>>
BearerAuth::make_interceptor_creators() const {
    std::vector<std::unique_ptr<grpc::experimental::ServerInterceptorFactoryInterface>> creators;
    creators.push_back(std::make_unique<BearerInterceptorFactory>(token_));
    return creators;
}

} // namespace internal
} // namespace tyloi::rpc
