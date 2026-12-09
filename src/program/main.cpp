// src/program/main.cpp - the `lamina-engine` binary: the engine on the command line, --serve on stdin and stdout.
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/program/engine.hpp"

#include <cstdio>
#include <exception>
#include <string_view>

int main(int argc, char** argv) {
    // UNBUFFERED, BECAUSE THE INTERESTING OUTPUT IS THE OUTPUT BEFORE A CRASH. `stdout` redirected to a pipe or a
    // file is block-buffered, so a program that dies loses every line it had already printed.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // the check of peer copies between GPUs, in a process of its own (core::PeerLinks)
    if (argc > 1 && std::string_view(argv[1]) == "--peer-probe") return lamina::core::peer_probe_main(argc, argv);
    lamina::core::peer_probe_answered(true);
    // the program's, before either engine path's parser (no option of theirs takes "-v" for a value)
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "-v" || a == "--version") {
            std::fputs("lamina-engine " LAMINA_VERSION "\n", stdout);
            return 0;
        }
    }
    try {
        return lamina::program::run(argc, argv);
    } catch (const std::exception& e) {   // an error the engine threw (a kernel's among them), said here
        std::fprintf(stderr, "lamina-engine: %s\n", e.what());
        return lamina::core::failed_call_code();
    }
}
