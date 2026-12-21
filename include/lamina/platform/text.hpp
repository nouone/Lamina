// include/lamina/platform/text.hpp - ASCII text the engine's parts share: a string lower-cased, trimmed of white space
// (or of other characters).  Header-only: CUDA-free programs and tests compile its users alone.
#pragma once

#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lamina::platform {

/// White space as isspace takes it in the C locale: blanks, tabs, line ends, form feeds.
inline constexpr std::string_view kSpace = " \t\n\v\f\r";

/// `s` lower-cased, ASCII's letters alone (the C locale's tolower).
inline std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = (char) std::tolower((unsigned char) c);
    return out;
}

/// `s` without `chars` (white space unless given) at either end.
inline std::string_view trim(std::string_view s, std::string_view chars = kSpace) {
    const size_t a = s.find_first_not_of(chars);
    if (a == std::string_view::npos) return {};
    return s.substr(a, s.find_last_not_of(chars) - a + 1);
}

/// Ascending numbers as runs: {3, 4, 5, 7} -> "3-5, 7"
inline std::string ranges_text(const std::vector<int64_t>& v) {
    std::string out;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j + 1 < v.size() && v[j + 1] == v[j] + 1) ++j;
        out += (out.empty() ? "" : ", ") + std::to_string(v[i]) + (j > i ? "-" + std::to_string(v[j]) : "");
        i = j + 1;
    }
    return out;
}

}   // namespace lamina::platform
