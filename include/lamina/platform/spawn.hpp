// include/lamina/platform/spawn.hpp - this program run again as a child process, its output read: for a check that
// could take the CUDA context it runs in down with it (core::PeerLinks' check of peer copies).
#pragma once

#include <string>
#include <vector>

namespace lamina::platform {

/// This process's own program file (Linux: /proc/self/exe; Windows: GetModuleFileNameW); "" where the system does not
/// say.
std::string self_program();
/// This process's id (a name of its own for a file other processes write too)
unsigned long self_process_id();

/// Runs `program` with `args` (its argv[1...]; this process's environment, its stderr this process's), its stdout into
/// `out`; waits up to `timeout_s`, then kills it.  Its exit code; -1 with `why` when it could not start, was killed
/// for the time or ended by a signal.  Linux: posix_spawn, which copies none of this process's pages (fork would copy
/// the pinned ones).
int run_capture(const std::string& program, const std::vector<std::string>& args, double timeout_s, std::string& out,
                std::string& why);

}   // namespace lamina::platform
