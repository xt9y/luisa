#pragma once
#include <chrono>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace cook_process {
#ifdef _WIN32
inline std::wstring quote(const std::wstring &arg) {
    std::wstring result = L"\"";
    size_t slash = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { ++slash; continue; }
        result.append(slash * (c == L'"' ? 2 : 1), L'\\');
        slash = 0;
        if (c == L'"') result += L'\\';
        result += c;
    }
    result.append(slash * 2, L'\\');
    result += L'"';
    return result;
}
#endif
inline void run(const std::string &executable, const std::string &source,
                const std::string &archive, float size,
                const std::function<void()> &checkpoint,
                const std::vector<std::string> &region_args = {}) {
    const auto source_path = std::filesystem::absolute(source).string();
    const auto archive_path = std::filesystem::absolute(archive).string();
    const auto chunk_size = std::to_string(size);
#ifdef _WIN32
    std::vector<wchar_t> module(32768);
    const auto count = GetModuleFileNameW(nullptr, module.data(), DWORD(module.size()));
    if (!count || count >= module.size()) throw std::runtime_error("Cannot locate cooker executable");
    const std::wstring exe(module.data(), count);
    auto command = quote(exe) + (region_args.empty() ? L" --cook-world " : L" --cook-region ") +
        quote(std::filesystem::path(source_path).wstring()) + L" " +
        quote(std::filesystem::path(archive_path).wstring()) + L" " +
        quote(std::filesystem::path(chunk_size).wstring());
    for(const auto &arg:region_args) command+=L" "+quote(std::filesystem::path(arg).wstring());
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE,
                        0, nullptr, nullptr, &startup, &process))
        throw std::runtime_error("Cannot launch isolated world cooker");
    CloseHandle(process.hThread);
    DWORD code = 1;
    try {
        for (;;) {
            if (checkpoint) checkpoint();
            const DWORD result = WaitForSingleObject(process.hProcess, 100);
            if (result == WAIT_OBJECT_0) break;
            if (result != WAIT_TIMEOUT) throw std::runtime_error("Waiting for world cooker failed");
        }
        if (!GetExitCodeProcess(process.hProcess, &code))
            throw std::runtime_error("Cannot retrieve world cooker result");
    } catch (...) {
        TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, INFINITE);
        CloseHandle(process.hProcess);
        throw;
    }
    CloseHandle(process.hProcess);
    if (code != 0) throw std::runtime_error("World cooker failed; see console output");
#else
    std::string exe = executable;
    if (std::filesystem::is_regular_file(exe)) exe = std::filesystem::absolute(exe).string();
    std::vector<std::string> args{exe, region_args.empty()?"--cook-world":"--cook-region", source_path, archive_path, chunk_size};
    args.insert(args.end(),region_args.begin(),region_args.end());
    std::vector<char *> argv;
    for (auto &arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid{};
    const int error = posix_spawnp(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ);
    if (error) throw std::runtime_error("Cannot launch isolated world cooker: " + std::to_string(error));
    int status{};
    bool reaped = false;
    try {
        for (;;) {
            if (checkpoint) checkpoint();
            const auto result = waitpid(pid, &status, WNOHANG);
            if (result == pid) { reaped = true; break; }
            if (result < 0 && errno != EINTR) throw std::runtime_error("Waiting for world cooker failed");
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } catch (...) {
        if (!reaped) {
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        }
        throw;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("World cooker failed or ran out of memory; see console output");
#endif
}
}
