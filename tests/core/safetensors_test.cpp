// tests/core/safetensors_test.cpp - a safetensors file's header (lamina::SafeTensors, the checkpoints' drafters), CPU
// only, on small files written here:
//
//   1. a whole file of a BF16 and an F32 tensor opens, each read back as floats with its shape;
//   2. a header that does not hold together is refused at open, naming the tensor: the file cut short (a download that
//      stopped), a span of 2^40 bytes, a shape that is not its span's bytes, a negative dimension;
//   3. a dtype whose size is not known (a 4-bit one) is checked by its span alone.
#include "lamina/core/safetensors.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

struct Entry {
    std::string name, dtype, shape;   // shape as JSON: "[4,8]"
    uint64_t begin, end;
};

/// A safetensors file of `entries` over `data` bytes (each byte its offset's low bits), `cut` of them dropped
void write(const fs::path& p, const std::vector<Entry>& entries, uint64_t data, uint64_t cut = 0) {
    std::string head = "{";
    for (const Entry& e : entries) {
        if (head.size() > 1) head += ",";
        head += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + e.shape + ",\"data_offsets\":[" +
                std::to_string(e.begin) + "," + std::to_string(e.end) + "]}";
    }
    head += "}";
    std::vector<uint8_t> b(8);
    const uint64_t n = head.size();
    std::memcpy(b.data(), &n, 8);
    b.insert(b.end(), head.begin(), head.end());
    for (uint64_t i = 0; i + cut < data; ++i) b.push_back((uint8_t) i);
    std::ofstream(p, std::ios::binary | std::ios::trunc).write((const char*) b.data(), (std::streamsize) b.size());
}

/// open()'s refusal of the file ("" when it opens)
std::string refusal(const fs::path& p) {
    lamina::SafeTensors st;
    std::string err;
    return st.open(p.string(), err) ? std::string() : err;
}

}   // namespace

int main() {
    std::printf("safetensors_test\n");
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec) / "lamina-safetensors-test";
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const fs::path p = dir / "t.safetensors";
    const std::vector<Entry> whole = {{"w", "BF16", "[4,8]", 0, 64}, {"b", "F32", "[3]", 64, 76}};
    write(p, whole, 76);
    {
        lamina::SafeTensors st;
        std::string err;
        std::vector<float> v;
        std::vector<int64_t> shape;
        const bool opened = st.open(p.string(), err);
        check(opened, "a whole file opens" + (opened ? std::string() : ": " + err));
        check(opened && st.read("w", v, shape) && v.size() == 32 && shape == std::vector<int64_t>{4, 8},
              "its BF16 tensor read as 32 floats of [4, 8]");
        check(opened && st.read("b", v, shape) && v.size() == 3 && shape == std::vector<int64_t>{3},
              "its F32 tensor read as 3 floats");
    }
    write(p, whole, 76, 10);
    std::string e = refusal(p);
    check(e.find("b: its data lies past the file's end") != std::string::npos,
          "cut by 10 bytes: refused, b named: " + e);
    write(p, {{"w", "BF16", "[4,8]", 0, uint64_t(1) << 40}}, 64);
    e = refusal(p);
    check(e.find("w: its data lies past the file's end") != std::string::npos, "a span of 2^40 bytes: refused: " + e);
    write(p, {{"b", "F32", "[3]", 0, 16}}, 16);
    e = refusal(p);
    check(e.find("b: its shape's F32 values are not its 16 bytes") != std::string::npos,
          "3 F32 values in 16 bytes: refused: " + e);
    write(p, {{"b", "F32", "[-1,4]", 0, 16}}, 16);
    e = refusal(p);
    check(e.find("b: a negative dimension") != std::string::npos, "a dimension of -1: refused: " + e);
    write(p, {{"q", "F4", "[8]", 0, 4}}, 4);
    e = refusal(p);
    check(e.empty(), "a 4-bit dtype's span alone checked: it opens" + (e.empty() ? std::string() : ": " + e));
    fs::remove_all(dir, ec);
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
