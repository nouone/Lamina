// src/socket/library.hpp - an engine DLL: found, loaded once for the process, its table of functions.
#pragma once

#include "lamina/engine_socket.h"

#include <string>

namespace lamina::socket {

/// The table of the engine `file` (a path), null with `why` where it is missing or speaks another ABI.  The DLL stays
/// loaded for the process's life: its threads and its GPU buffers may outlive a model
const lamina_engine_api* load_library(const std::string& file, std::string& why);
/// Where Lamina keeps the engine `name`: <the program's folder>/engines/<name>/lamina-<name>.dll (.so)
std::string library_file(const std::string& name);

}   // namespace lamina::socket
