#include "child.h"

#include <system_error>

#ifdef _WIN32
#include <windows.h>

#include <atomic>
#include <cwchar>
#include <fcntl.h>
#include <io.h>
#include <memory>
#else
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <fcntl.h>

extern char** environ;
#endif

#include <mutex>
#include <utility>

namespace tyloi::host {

#ifdef _WIN32

namespace {

[[noreturn]] void throw_last_error(const char* what) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), what);
}

std::wstring to_wide(const std::string& s) {
    if (s.empty())
        return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

// Windows command-line quoting (see CommandLineToArgvW rules).
std::wstring command_quote(const std::wstring& s) {
    std::wstring out;
    out += L'"';
    size_t slashes = 0;
    for (const wchar_t c : s) {
        if (c == L'\\') {
            slashes++;
            continue;
        }
        if (c == L'"')
            out.append(slashes * 2 + 1, L'\\');
        else
            out.append(slashes, L'\\');
        slashes = 0;
        out += c;
    }
    out.append(slashes * 2, L'\\');
    out += L'"';
    return out;
}

struct PipePair {
    HANDLE server = nullptr; // Kept by the parent (as a CRT fd).
    HANDLE client = nullptr; // Handed to the child, then closed here.
};

// Creates a connected duplex named pipe: the parent keeps the server end,
// the client end is for the child.
PipePair create_connected_pipe(bool duplex = true) {
    static std::atomic<unsigned long long> counter{0};
    const std::wstring name = L"\\\\.\\pipe\\tyloinfer-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                              std::to_wstring(counter++) + L"-" + std::to_wstring(GetTickCount64());

    PipePair pair;
    pair.server = CreateNamedPipeW(
        name.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 0, 0, 0, nullptr);
    if (pair.server == INVALID_HANDLE_VALUE)
        throw_last_error("CreateNamedPipeW");

    // CreateFile connects to an available instance even before ConnectNamedPipe.
    pair.client = CreateFileW(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                              duplex ? FILE_FLAG_OVERLAPPED : 0, nullptr);
    if (pair.client == INVALID_HANDLE_VALUE) {
        CloseHandle(pair.server);
        throw_last_error("CreateFileW");
    }
    return pair;
}

void close_pair(PipePair& p) {
    if (p.client && p.client != INVALID_HANDLE_VALUE)
        CloseHandle(p.client);
    if (p.server && p.server != INVALID_HANDLE_VALUE)
        CloseHandle(p.server);
    p = {};
}

} // namespace

struct Child::Impl {
    HANDLE process = nullptr;
    std::mutex mutex;
    bool reaped = false;
    int exit_code = 0;
};

Child::Child(const std::string& executable, const std::vector<std::string>& args,
             const std::map<std::string, std::string>& environment)
    : control(-1), inference(-1), logs(-1), pid(-1), impl_(std::make_unique<Impl>()) {
    PipePair control_pipe, inference_pipe, logs_pipe;
    try {
        control_pipe = create_connected_pipe();
        inference_pipe = create_connected_pipe();
        logs_pipe = create_connected_pipe(false);

        // Inheritable only for the spawn window; the handle list below is the
        // sole inheritance source, so nothing else can leak in.
        HANDLE client_fds[3] = {control_pipe.client, inference_pipe.client, logs_pipe.client};
        for (HANDLE h : client_fds)
            if (!SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
                throw_last_error("SetHandleInformation");

        std::map<std::wstring, std::wstring> env;
        LPWSTR block = GetEnvironmentStringsW();
        if (!block)
            throw_last_error("GetEnvironmentStringsW");
        for (LPWSTR p = block; *p; p += wcslen(p) + 1) {
            const LPWSTR eq = wcschr(p, L'=');
            if (eq)
                env[std::wstring(p, eq)] = std::wstring(eq + 1, p + wcslen(p));
        }
        FreeEnvironmentStringsW(block);
        for (const auto& [k, v] : environment)
            if (!k.empty())
                env[to_wide(k)] = to_wide(v);
        std::vector<wchar_t> env_block;
        for (const auto& [k, v] : env) {
            env_block.insert(env_block.end(), k.begin(), k.end());
            env_block.push_back(L'=');
            env_block.insert(env_block.end(), v.begin(), v.end());
            env_block.push_back(L'\0');
        }
        env_block.push_back(L'\0');

        std::wstring command_line = command_quote(to_wide(executable));
        for (const auto& a : args) {
            command_line += L' ';
            command_line += command_quote(to_wide(a));
        }
        std::vector<wchar_t> command_block(command_line.begin(), command_line.end());
        command_block.push_back(L'\0');

        SIZE_T attr_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
        std::vector<unsigned char> attr_storage(attr_size);
        auto* attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_storage.data());
        if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size))
            throw_last_error("InitializeProcThreadAttributeList");
        const auto restore_attr = [&] { DeleteProcThreadAttributeList(attr_list); };
        if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, client_fds,
                                       sizeof(client_fds), nullptr, nullptr)) {
            restore_attr();
            throw_last_error("UpdateProcThreadAttribute");
        }

        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = client_fds[0];
        startup.StartupInfo.hStdOutput = client_fds[1];
        startup.StartupInfo.hStdError = client_fds[2];
        startup.lpAttributeList = attr_list;

        PROCESS_INFORMATION info{};
        const std::wstring app = to_wide(executable);
        if (!CreateProcessW(app.empty() ? nullptr : app.c_str(), command_block.data(), nullptr, nullptr, TRUE,
                            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                            env_block.data(), nullptr, &startup.StartupInfo, &info)) {
            restore_attr();
            throw_last_error("CreateProcessW");
        }
        restore_attr();

        pid = static_cast<int>(GetProcessId(info.hProcess));
        control = _open_osfhandle(reinterpret_cast<intptr_t>(control_pipe.server), _O_BINARY | _O_RDWR);
        inference = _open_osfhandle(reinterpret_cast<intptr_t>(inference_pipe.server), _O_BINARY | _O_RDWR);
        logs = _open_osfhandle(reinterpret_cast<intptr_t>(logs_pipe.server), _O_BINARY | _O_RDONLY);
        if (control < 0 || inference < 0 || logs < 0) {
            const int err = errno;
            if (control >= 0)
                control_pipe.server = nullptr;
            if (inference >= 0)
                inference_pipe.server = nullptr;
            if (logs >= 0)
                logs_pipe.server = nullptr;
            TerminateProcess(info.hProcess, 1);
            WaitForSingleObject(info.hProcess, INFINITE);
            CloseHandle(info.hProcess);
            CloseHandle(info.hThread);
            throw std::system_error(err, std::generic_category(), "_open_osfhandle");
        }
        impl_->process = info.hProcess;
        CloseHandle(info.hThread);

        // The child owns the client ends now; drop the parent's copies so the
        // child observes real EOF/broken-pipe when the peers go away.
        for (HANDLE h : client_fds) {
            SetHandleInformation(h, HANDLE_FLAG_INHERIT, 0);
            CloseHandle(h);
        }
        control_pipe.client = INVALID_HANDLE_VALUE;
        inference_pipe.client = INVALID_HANDLE_VALUE;
        logs_pipe.client = INVALID_HANDLE_VALUE;
    } catch (...) {
        if (control >= 0)
            _close(control);
        if (inference >= 0)
            _close(inference);
        if (logs >= 0)
            _close(logs);
        control = inference = logs = -1;
        close_pair(control_pipe);
        close_pair(inference_pipe);
        close_pair(logs_pipe);
        throw;
    }
}

Child::~Child() {
    kill();
    wait();
    if (control >= 0)
        _close(control);
    if (inference >= 0)
        _close(inference);
    if (logs >= 0)
        _close(logs);
    control = inference = logs = -1;
}

void Child::kill() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->reaped && impl_->process)
        TerminateProcess(impl_->process, 1);
}

int Child::wait() {
    HANDLE process;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        if (impl_->reaped)
            return impl_->exit_code;
        process = impl_->process;
    }
    WaitForSingleObject(process, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(process, &code);
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->reaped)
        return impl_->exit_code;
    impl_->reaped = true;
    impl_->exit_code = static_cast<int>(code);
    CloseHandle(process);
    impl_->process = nullptr;
    return impl_->exit_code;
}

#else // Unix

namespace {

void set_cloexec(int fd) {
    fcntl(fd, F_SETFD, FD_CLOEXEC);
}

// Host environment overlaid with the caller's overrides (deduplicated).
std::map<std::string, std::string> merged_environment(const std::map<std::string, std::string>& overrides) {
    std::map<std::string, std::string> env;
    for (char** e = environ; e && *e; ++e) {
        const std::string entry(*e);
        const auto eq = entry.find('=');
        if (eq != std::string::npos)
            env[entry.substr(0, eq)] = entry.substr(eq + 1);
    }
    for (const auto& [k, v] : overrides)
        if (!k.empty())
            env[k] = v;
    return env;
}

} // namespace

struct Child::Impl {
    std::mutex mutex;
    bool reaped = false;
    int exit_code = 0;
};

Child::Child(const std::string& executable, const std::vector<std::string>& args,
             const std::map<std::string, std::string>& environment)
    : control(-1), inference(-1), logs(-1), pid(-1), impl_(std::make_unique<Impl>()) {
    const auto fail = [](int err, const char* what) {
        throw std::system_error(err, std::generic_category(), what);
    };

    int control_fds[2], inference_fds[2], logs_fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, control_fds) != 0)
        fail(errno, "socketpair");
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, inference_fds) != 0) {
        close(control_fds[0]);
        close(control_fds[1]);
        fail(errno, "socketpair");
    }
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, logs_fds) != 0) {
        close(control_fds[0]);
        close(control_fds[1]);
        close(inference_fds[0]);
        close(inference_fds[1]);
        fail(errno, "socketpair");
    }
    // Close-on-exec on everything we own: only the three dup'd child ends
    // survive into the child, via the file actions below.
    for (int fd :
         {control_fds[0], control_fds[1], inference_fds[0], inference_fds[1], logs_fds[0], logs_fds[1]})
        set_cloexec(fd);

    const auto env = merged_environment(environment);
    std::vector<std::string> env_store;
    std::vector<char*> envp;
    env_store.reserve(env.size());
    for (const auto& [k, v] : env)
        env_store.push_back(k + "=" + v);
    for (auto& s : env_store)
        envp.push_back(s.data());
    envp.push_back(nullptr);

    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(executable.c_str()));
    for (const auto& a : args)
        argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    const int child_fds[3] = {control_fds[1], inference_fds[1], logs_fds[1]};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    for (int i = 0; i < 3; ++i) {
        posix_spawn_file_actions_adddup2(&actions, child_fds[i], i);
        posix_spawn_file_actions_addclose(&actions, child_fds[i]);
    }

    pid_t child_pid = -1;
    posix_spawnattr_t attr;
    posix_spawnattr_init(&attr);
#ifdef __APPLE__
    posix_spawnattr_setflags(&attr, POSIX_SPAWN_CLOEXEC_DEFAULT);
#elif defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#endif
#endif
    const int err = posix_spawn(&child_pid, executable.c_str(), &actions, &attr, argv.data(), envp.data());
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&actions);
    // The child ends are dead weight here; keeping them open would hide EOF
    // from the child.
    close(child_fds[0]);
    close(child_fds[1]);
    close(child_fds[2]);
    if (err != 0) {
        close(control_fds[0]);
        close(inference_fds[0]);
        close(logs_fds[0]);
        fail(err, "posix_spawn");
    }

    control = control_fds[0];
    inference = inference_fds[0];
    logs = logs_fds[0];
    pid = static_cast<int>(child_pid);
}

Child::~Child() {
    kill();
    wait();
    if (control >= 0)
        close(control);
    if (inference >= 0)
        close(inference);
    if (logs >= 0)
        close(logs);
    control = inference = logs = -1;
}

void Child::kill() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->reaped)
        ::kill(pid, SIGKILL);
}

int Child::wait() {
    // Observe exit before reaping, so kill() cannot race a reused PID.
    siginfo_t info{};
    while (waitid(P_PID, pid, &info, WEXITED | WNOWAIT) < 0 && errno == EINTR) {
    }
    std::lock_guard lock(impl_->mutex);
    if (impl_->reaped)
        return impl_->exit_code;
    for (;;) {
        int status = 0;
        const pid_t r = waitpid(pid, &status, 0);
        if (r == pid) {
            impl_->exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
            impl_->reaped = true;
            return impl_->exit_code;
        }
        if (r < 0 && errno == EINTR)
            continue;
        // Another thread already reaped it, or the pid is not ours.
        impl_->reaped = true;
        impl_->exit_code = -1;
        return -1;
    }
}

#endif

} // namespace tyloi::host
