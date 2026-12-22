// include/lamina/socket/engine.hpp - the engine path of a model whose engine is a DLL behind Lamina's engine socket
// (lamina/engine_socket.h).  To the rest of Lamina it is a path like the others: the same command line, the same serve
// loop, the same conversation cache.
#pragma once

namespace lamina::socket {

/// The engine path: the DLL `library` names (a name such as "glimmer-turbo": engines/<name>/lamina-<name> beside the
/// program; --engine-library FILE: that file) on the current CUDA GPU.  `title`: the model's name for messages
int run(int argc, char** argv, const char* library, const char* title);
/// Its command line read, nothing loaded: 0, else the exit code (said)
int check_args(int argc, char** argv);

}   // namespace lamina::socket
