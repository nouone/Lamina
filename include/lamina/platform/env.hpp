// include/lamina/platform/env.hpp - the process's environment set: a variable given a value or taken out, over one
// already there or only where there is none.  Header-only: the tests and CUDA-free programs compile it alone.
#pragma once

#include <cstdlib>
#include <string>

namespace lamina::platform {

/// `name` set to `value`; an empty value takes the variable out, on every system as Windows' _putenv_s does (POSIX's
/// setenv would keep it, empty: CUDA_VISIBLE_DEVICES="" hides every GPU, an unset one none).  `overwrite` false keeps a
/// value already there.
inline void set_env(const std::string& name, const std::string& value, bool overwrite = true) {
    if (!overwrite && std::getenv(name.c_str()) != nullptr) return;
#ifdef _WIN32
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) unsetenv(name.c_str());
    else setenv(name.c_str(), value.c_str(), 1);
#endif
}

}   // namespace lamina::platform
