#include "process.h"
#include "transport/rpc/auth.h"

#include <algorithm>
#include <cerrno>
#include <string_view>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <Aclapi.h>

#else
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdlib>
#endif

namespace tyloi::host {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;

void remove_directory_noexcept(const fs::path& directory) noexcept {
    if (directory.empty())
        return;
    std::error_code error;
    fs::remove_all(directory, error);
}

#ifdef _WIN32

[[noreturn]] void throw_last_error(const char* operation) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}

class OwnerOnlySecurity final {
  public:
    OwnerOnlySecurity() {
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
            throw_last_error("OpenProcessToken");
        try {
            DWORD size = 0;
            (void)GetTokenInformation(token, TokenUser, nullptr, 0, &size);
            if (size == 0)
                throw_last_error("GetTokenInformation size");
            sid_.resize(size);
            if (!GetTokenInformation(token, TokenUser, sid_.data(), size, &size))
                throw_last_error("GetTokenInformation");

            const auto* user = reinterpret_cast<const TOKEN_USER*>(sid_.data());
            EXPLICIT_ACCESSW access{};
            access.grfAccessPermissions = GENERIC_ALL;
            access.grfAccessMode = SET_ACCESS;
            access.grfInheritance = NO_INHERITANCE;
            access.Trustee.TrusteeForm = TRUSTEE_IS_SID;
            access.Trustee.TrusteeType = TRUSTEE_IS_USER;
            access.Trustee.ptstrName = reinterpret_cast<LPWSTR>(user->User.Sid);

            const DWORD acl_error = SetEntriesInAclW(1, &access, nullptr, &acl_);
            if (acl_error != ERROR_SUCCESS)
                throw std::system_error(static_cast<int>(acl_error), std::system_category(), "SetEntriesInAcl");
            if (!InitializeSecurityDescriptor(&descriptor_, SECURITY_DESCRIPTOR_REVISION))
                throw_last_error("InitializeSecurityDescriptor");
            if (!SetSecurityDescriptorDacl(&descriptor_, TRUE, acl_, FALSE))
                throw_last_error("SetSecurityDescriptorDacl");
            if (!SetSecurityDescriptorControl(&descriptor_, SE_DACL_PROTECTED, SE_DACL_PROTECTED))
                throw_last_error("SetSecurityDescriptorControl");
            attributes_.nLength = sizeof(attributes_);
            attributes_.lpSecurityDescriptor = &descriptor_;
            attributes_.bInheritHandle = FALSE;
            CloseHandle(token);
            token = nullptr;
        } catch (...) {
            if (token != nullptr)
                CloseHandle(token);
            if (acl_ != nullptr)
                LocalFree(acl_);
            throw;
        }
    }

    OwnerOnlySecurity(const OwnerOnlySecurity&) = delete;
    OwnerOnlySecurity& operator=(const OwnerOnlySecurity&) = delete;

    ~OwnerOnlySecurity() {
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

fs::path make_private_directory() {
    const fs::path base = fs::temp_directory_path();
    OwnerOnlySecurity security;
    for (unsigned int attempt = 0; attempt != 128; ++attempt) {
        const auto name = L"tyloi-worker-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                          std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(attempt);
        const fs::path directory = base / name;
        if (CreateDirectoryW(directory.c_str(), security.attributes()))
            return directory;
        if (GetLastError() != ERROR_ALREADY_EXISTS)
            throw_last_error("CreateDirectory worker directory");
    }
    throw std::runtime_error("Cannot allocate a unique worker directory");
}

std::wstring command_quote(const std::wstring& value) {
    std::wstring result;
    result.push_back(L'"');
    std::size_t slashes = 0;
    for (const wchar_t character : value) {
        if (character == L'\\') {
            ++slashes;
            continue;
        }
        if (character == L'"')
            result.append(slashes * 2 + 1, L'\\');
        else
            result.append(slashes, L'\\');
        slashes = 0;
        result.push_back(character);
    }
    result.append(slashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

#endif

} // namespace

struct Process::Impl {
    std::mutex mutex;
    std::condition_variable completed;
    bool waiting = false;
    bool reaped = false;
    int exit_code = 0;
    fs::path directory;
#ifdef _WIN32
    HANDLE process = nullptr;
    HANDLE job = nullptr;
#else
    pid_t process = -1;
#endif
};

void Process::terminate_noexcept(Impl& impl) noexcept {
    std::lock_guard lock(impl.mutex);
    if (impl.reaped)
        return;
#ifdef _WIN32
    if (impl.process != nullptr && !TerminateProcess(impl.process, 1)) {
        const DWORD error = GetLastError();
        if (error != ERROR_ACCESS_DENIED && error != ERROR_INVALID_HANDLE)
            return;
    }
#else
    if (impl.process > 0)
        (void)kill(impl.process, SIGKILL);
#endif
}

void Process::reap_noexcept(Impl& impl) noexcept {
#ifdef _WIN32
    HANDLE process;
    {
        std::lock_guard lock(impl.mutex);
        if (impl.reaped || impl.process == nullptr)
            return;
        process = impl.process;
    }
    if (WaitForSingleObject(process, INFINITE) == WAIT_FAILED)
        return;
    DWORD code = 1;
    (void)GetExitCodeProcess(process, &code);
    std::lock_guard lock(impl.mutex);
    if (impl.reaped)
        return;
    impl.reaped = true;
    impl.exit_code = static_cast<int>(code);
    CloseHandle(impl.process);
    impl.process = nullptr;
    if (impl.job != nullptr) {
        CloseHandle(impl.job);
        impl.job = nullptr;
    }
    impl.completed.notify_all();
#else
    pid_t process;
    {
        std::lock_guard lock(impl.mutex);
        if (impl.reaped || impl.process <= 0)
            return;
        process = impl.process;
    }
    int status = 0;
    while (waitpid(process, &status, 0) < 0 && errno == EINTR) {
    }
    std::lock_guard lock(impl.mutex);
    if (impl.reaped)
        return;
    impl.reaped = true;
    impl.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1;
    impl.completed.notify_all();
#endif
}

Process::Process(const fs::path& worker_bin, const std::string& devices, std::string log_level)
    : impl_(std::make_unique<Impl>()) {
    try {
        if (worker_bin.empty() || worker_bin.native().find('\0') != fs::path::string_type::npos)
            throw std::invalid_argument("worker binary path must not be empty");

        std::string visibility;
#ifdef TYLOINFER_HOST_BACKEND
        if (!devices.empty()) {
            constexpr std::string_view backend = TYLOINFER_HOST_BACKEND;
            if (backend == "cuda")
                visibility = "CUDA_VISIBLE_DEVICES=" + devices;
            if (backend == "hip")
                visibility = "HIP_VISIBLE_DEVICES=" + devices;
        }
#else
        (void)devices;
#endif
#ifdef _WIN32
        impl_->directory = make_private_directory();
        const fs::path endpoint_file = impl_->directory / "worker.endpoint.json";
        address_ = "127.0.0.1:0";
        const std::wstring executable = worker_bin.wstring();
        std::wstring command_line = command_quote(executable);
        command_line += L" --listen ";
        command_line += command_quote(L"127.0.0.1:0");
        command_line += L" --endpoint-file ";
        command_line += command_quote(endpoint_file.wstring());
        if (!log_level.empty())
            command_line += L" --log-level " + command_quote(std::wstring(log_level.begin(), log_level.end()));
        std::vector<wchar_t> command(command_line.begin(), command_line.end());
        command.push_back(L'\0');

        std::vector<std::wstring> variables;
        for (const auto* key : {L"APPDATA", L"LOCALAPPDATA", L"PATH", L"PROGRAMDATA", L"SystemRoot", L"TEMP", L"TMP",
                                L"USERPROFILE", L"WINDIR"}) {
            const auto size = GetEnvironmentVariableW(key, nullptr, 0);
            if (!size)
                continue;
            std::wstring value(size, L'\0');
            const auto length = GetEnvironmentVariableW(key, value.data(), size);
            if (!length || length >= size)
                throw std::runtime_error("Cannot read worker system paths");
            value.resize(length);
            variables.emplace_back(std::wstring(key) + L"=" + value);
        }
        if (!visibility.empty())
            variables.emplace_back(visibility.begin(), visibility.end());
        std::sort(variables.begin(), variables.end(),
                  [](const auto& a, const auto& b) { return _wcsicmp(a.c_str(), b.c_str()) < 0; });
        std::wstring environment;
        for (const auto& variable : variables)
            environment.append(variable).push_back(L'\0');
        environment.push_back(L'\0');

        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        if (job == nullptr)
            throw_last_error("Create worker job");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
            CloseHandle(job);
            throw_last_error("Configure worker job");
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION info{};
        if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, FALSE,
                            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED, environment.data(), nullptr,
                            &startup, &info)) {
            CloseHandle(job);
            throw_last_error("Create worker process");
        }
        try {
            if (!AssignProcessToJobObject(job, info.hProcess))
                throw_last_error("Assign worker job");
            if (ResumeThread(info.hThread) == static_cast<DWORD>(-1))
                throw_last_error("Resume worker process");
        } catch (...) {
            (void)TerminateProcess(info.hProcess, 1);
            (void)WaitForSingleObject(info.hProcess, INFINITE);
            CloseHandle(info.hThread);
            CloseHandle(info.hProcess);
            CloseHandle(job);
            throw;
        }
        CloseHandle(info.hThread);
        impl_->process = info.hProcess;
        impl_->job = job;

        const auto deadline = std::chrono::steady_clock::now() + 15s;
        for (;;) {
            std::error_code error;
            const auto status = fs::symlink_status(endpoint_file, error);
            if (!error && fs::exists(status)) {
                try {
                    const auto endpoint = rpc::read_endpoint(endpoint_file, info.dwProcessId);
                    address_ = endpoint.address;
                    token_ = endpoint.token;
                    break;
                } catch (const std::system_error& e) {
                    if (e.code() != std::errc::permission_denied && e.code() != std::errc::device_or_resource_busy)
                        throw;
                }
            }
            const DWORD state = WaitForSingleObject(impl_->process, 0);
            if (state == WAIT_OBJECT_0)
                throw std::runtime_error("worker exited before publishing its endpoint");
            if (state == WAIT_FAILED)
                throw_last_error("Inspect worker process");
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("worker endpoint publication timed out");
            std::this_thread::sleep_for(10ms);
        }
#else
        impl_->directory = [&] {
            const fs::path base = fs::temp_directory_path();
            std::string pattern = (base / "tyloi-worker-XXXXXX").string();
            std::vector<char> writable(pattern.begin(), pattern.end());
            writable.push_back('\0');
            char* directory = mkdtemp(writable.data());
            if (directory == nullptr)
                throw std::system_error(errno, std::generic_category(), "Create worker directory");
            struct stat info{};
            if (stat(directory, &info) != 0) {
                const int error = errno;
                (void)rmdir(directory);
                throw std::system_error(error, std::generic_category(), "Verify worker directory");
            }
            if (info.st_uid != geteuid() || (info.st_mode & 0777) != 0700) {
                (void)rmdir(directory);
                throw std::runtime_error("worker directory is not owner-only");
            }
            return fs::path(directory);
        }();
        const fs::path socket = impl_->directory / "worker.sock";
        if (socket.string().size() >= sizeof(sockaddr_un::sun_path))
            throw std::invalid_argument("worker Unix socket path is too long");
        address_ = "unix://" + socket.string();
        std::string executable = worker_bin.string();
        char listen[] = "--listen";
        char level[] = "--log-level";
        char* args[]{executable.data(), listen, address_.data(), log_level.empty() ? nullptr : level,
                     log_level.data(), nullptr};
        std::vector<std::string> variables;
        for (const auto* key : {"PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "XDG_CACHE_HOME",
                                "XDG_RUNTIME_DIR"}) {
            if (const char* value = std::getenv(key))
                variables.emplace_back(std::string(key) + "=" + value);
        }
        if (!visibility.empty())
            variables.push_back(std::move(visibility));
        std::vector<char*> environment;
        for (auto& variable : variables)
            environment.push_back(variable.data());
        environment.push_back(nullptr);
        pid_t child;
        if (const auto error = posix_spawn(&child, executable.c_str(), nullptr, nullptr, args, environment.data()))
            throw std::system_error(error, std::generic_category(), "Create worker process");
        impl_->process = child;
#endif
    } catch (...) {
        terminate_noexcept(*impl_);
        reap_noexcept(*impl_);
        remove_directory_noexcept(impl_->directory);
        throw;
    }
}

Process::~Process() {
    try {
        terminate();
        (void)wait();
    } catch (...) {
        terminate_noexcept(*impl_);
        reap_noexcept(*impl_);
    }
    remove_directory_noexcept(impl_->directory);
}

const std::string& Process::address() const { return address_; }

const std::string& Process::token() const { return token_; }

int Process::wait() {
    std::unique_lock lock(impl_->mutex);
    impl_->completed.wait(lock, [&] { return !impl_->waiting; });
    if (impl_->reaped)
        return impl_->exit_code;
    impl_->waiting = true;
#ifdef _WIN32
    const HANDLE process = impl_->process;
    lock.unlock();
    const DWORD state = WaitForSingleObject(process, INFINITE);
    if (state == WAIT_FAILED) {
        const int error = static_cast<int>(GetLastError());
        lock.lock();
        impl_->waiting = false;
        impl_->completed.notify_all();
        throw std::system_error(error, std::system_category(), "Wait for worker process");
    }
    DWORD code = 1;
    if (!GetExitCodeProcess(process, &code)) {
        const int error = static_cast<int>(GetLastError());
        lock.lock();
        impl_->waiting = false;
        impl_->completed.notify_all();
        throw std::system_error(error, std::system_category(), "Read worker exit code");
    }
    lock.lock();
    if (impl_->reaped)
        return impl_->exit_code;
    impl_->reaped = true;
    impl_->waiting = false;
    impl_->exit_code = static_cast<int>(code);
    CloseHandle(impl_->process);
    impl_->process = nullptr;
    if (impl_->job != nullptr) {
        CloseHandle(impl_->job);
        impl_->job = nullptr;
    }
    impl_->completed.notify_all();
    return impl_->exit_code;
#else
    const pid_t process = impl_->process;
    lock.unlock();
    // Keep the PID owned until terminate() can no longer race the reap.
    siginfo_t info{};
    while (waitid(P_PID, process, &info, WEXITED | WNOWAIT) != 0 && errno == EINTR) {
    }
    lock.lock();
    int status = 0;
    pid_t result;
    do {
        result = waitpid(process, &status, 0);
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
        const int error = errno;
        impl_->waiting = false;
        impl_->completed.notify_all();
        throw std::system_error(error, std::generic_category(), "Wait for worker process");
    }
    impl_->reaped = true;
    impl_->waiting = false;
    impl_->exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : -1;
    impl_->completed.notify_all();
    return impl_->exit_code;
#endif
}

void Process::terminate() {
    std::lock_guard lock(impl_->mutex);
    if (impl_->reaped)
        return;
#ifdef _WIN32
    if (impl_->process != nullptr && !TerminateProcess(impl_->process, 1)) {
        const DWORD error = GetLastError();
        if (error != ERROR_ACCESS_DENIED && error != ERROR_INVALID_HANDLE)
            throw std::system_error(static_cast<int>(error), std::system_category(), "Terminate worker process");
    }
#else
    if (impl_->process > 0 && kill(impl_->process, SIGKILL) != 0 && errno != ESRCH)
        throw std::system_error(errno, std::generic_category(), "Terminate worker process");
#endif
}

} // namespace tyloi::host
