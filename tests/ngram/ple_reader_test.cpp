// tests/ngram/ple_reader_test.cpp - the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU; DirectFile's
//                                               contract first; under Linux all of it through io_uring (where the
//                                               kernel gives it), then again through the threads
//   ple_reader_test --gguf TABLE [--rows N]     the real table (the GGUF that holds it): Direct vs Mmap for N
//                                               random rows (+ the 16 rows of every token in --tokens FILE),
//                                               with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/ngram/ple_reader.hpp"
#include "lamina/platform/direct_file.hpp"

#include "ggml.h"
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ng = lamina::ngram;
namespace k = lamina::kernels;
using lamina::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) {
        CHECK(false, "%s: collect failed: %s", what, err.c_str());
        return false;
    }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

/// EVERY FORMAT OF THE TABLE, END TO END: IQ4_NL and Q8_0 (the model files), Q5_1 and BF16 (unsloth's engram tables),
/// the types `PleTable::open` takes, in rows of 160 values (Flash-Next's) and of 128 (Qwen4-35B-A3B's). A minimal
/// PLE-only GGUF holds `rows` rows of that format's row size, each filled
/// with bytes that encode the row, and every I/O mode must return exactly what `ple_dequant_row` makes of those bytes -
/// so the row width, the offset and the type have to be right for every format, not only for IQ4_NL.
struct Format {
    const char* name;
    uint32_t gguf_type;
    uint32_t row_bytes;
};
constexpr Format kFormats[] = {{"IQ4_NL", 20, k::PLE_ROW_BYTES_IQ4_NL},
                               {"Q5_1", 7, k::PLE_ROW_BYTES_Q5_1},
                               {"Q8_0", 8, k::PLE_ROW_BYTES_Q8_0},
                               {"BF16", 30, k::PLE_ROW_BYTES_BF16}};
constexpr Format kQ5_0 = {"Q5_0", 6, 110};   // a table type other GGUFs have, which `open` refuses

/// `ple_dequant_row` against ggml's own `to_float` (llama.cpp's reading of the table), every format, bit for bit, on
/// rows of random bytes with finite values (a NaN's payload is no part of the contract).
void rows_match_ggml() {
    std::mt19937 rng(5);
    for (const Format& f : kFormats) {
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) f.gguf_type)->to_float;
        std::vector<uint8_t> row(f.row_bytes);
        float got[k::PLE_HEAD_DIM], want[k::PLE_HEAD_DIM];
        for (int i = 0; i < 2000; ++i) {
            for (auto& b : row) b = (uint8_t) rng();
            // the exponents below all ones: every BF16 value, or each block's fp16 scale (and Q5_1's min after it)
            if (f.gguf_type == 30)
                for (uint32_t at = 1; at < f.row_bytes; at += 2) row[at] &= 0xBF;
            else
                for (uint32_t at = 0; at < f.row_bytes; at += f.row_bytes / 5) {
                    row[at + 1] &= 0xBF;
                    if (f.gguf_type == 7) row[at + 3] &= 0xBF;
                }
            to_float(row.data(), want, k::PLE_HEAD_DIM);
            k::ple_dequant_row((int) f.gguf_type, row.data(), got);
            if (std::memcmp(got, want, sizeof got) != 0) {
                CHECK(false, "%s: row %d decodes otherwise than ggml's to_float", f.name, i);
                break;
            }
        }
    }
}

constexpr k::PleIo kModes[] = {k::PleIo::Direct, k::PleIo::Mmap, k::PleIo::Ram};
const char* mode_name(k::PleIo m) { return m == k::PleIo::Direct ? "direct" : m == k::PleIo::Mmap ? "mmap" : "ram"; }

/// `path` opened as `io` says; in Ram mode the table is read into RAM first, so the rows come from there.
bool open_table(k::PleTable& t, const std::string& path, const k::PleIoOptions& io, std::string& err) {
    if (!t.open(path, err, io)) return false;
    if (io.mode != k::PleIo::Ram) return true;
    if (!t.start_ram_load(err)) return false;
    t.wait_ram_load();
    if (!t.ram_ready()) {
        err = "the table was not read into RAM";
        return false;
    }
    return true;
}

/// A row's bytes of `f` at `width` values (Flash-Next's 160: the format's own; Qwen4-35B-A3B's 128: ple_row_bytes')
uint32_t row_bytes_at(const Format& f, int width) {
    return width == k::PLE_HEAD_DIM ? f.row_bytes : (uint32_t) k::ple_row_bytes((int) f.gguf_type, width);
}

// `claimed_rows` is the row count the header states; `rows` rows are actually written (equal unless a test lies);
// `width` a row's values
std::string write_format_table(const std::string& dir, const Format& f, uint32_t rows, uint64_t claimed_rows = 0,
                               int width = k::PLE_HEAD_DIM) {
    const std::string path = dir + "/ple_format_selftest.gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return {};
    }
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(1ull, 8);
    head += str("general.architecture") + le(8u, 4) + str("lamina-ple");
    head += str("per_layer_token_embd.weight") + le(2u, 4);
    head += le((uint64_t) width, 8) + le(claimed_rows != 0 ? claimed_rows : (uint64_t) rows, 8);
    head += le(f.gguf_type, 4) + le(0ull, 8);
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    const uint32_t rb = row_bytes_at(f, width);
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        out.write((const char*) r.data(), (std::streamsize) rb);
    }
    out.close();
    return out ? path : std::string();
}

/// `width`: a row's values, Flash-Next's 160 or Qwen4-35B-A3B's 128 (the table's own: PleTable::head_dim)
void format_round_trip(const std::string& dir, const Format& f, uint32_t rows, int width = k::PLE_HEAD_DIM) {
    const std::string path = write_format_table(dir, f, rows, 0, width);
    const uint32_t rb = row_bytes_at(f, width);
    const size_t row_floats = (size_t) width * sizeof(float);
    if (path.empty()) {
        CHECK(false, "%s: no table was written", f.name);
        return;
    }
    std::mt19937 rng(13);
    std::vector<uint32_t> want(rows);
    for (uint32_t i = 0; i < rows; ++i) want[i] = rng() % rows;
    want[0] = 0;
    want[1] = rows - 1;
    for (k::PleIo mode : kModes) {
        const char* name = mode_name(mode);
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.mode = mode;
        io.max_inflight = 8;
        io.cache_rows = 0;
        CHECK(open_table(t, path, io, err), "%s: open in %s mode: %s", f.name, name, err.c_str());
        if (g_fail) break;
        CHECK(t.rows() == rows && t.head_dim() == width, "%s: rows %llu of %d values, not %u of %d", f.name,
              (unsigned long long) t.rows(), t.head_dim(), rows, width);
        std::vector<uint8_t> raw(rb);
        float got[k::PLE_HEAD_DIM], ref[k::PLE_HEAD_DIM];
        for (uint32_t r : want) {
            t.read_row(r, got);
            expected_row(r, rb, raw.data());
            k::ple_dequant_row((int) f.gguf_type, raw.data(), ref, width);
            if (std::memcmp(got, ref, row_floats) != 0) {
                CHECK(false, "%s: %s: row %u differs from the format's own dequantizer", f.name, name, r);
                break;
            }
        }
        // the 16-row path a token takes, one batch: head h's values at h x width
        float tok[16 * k::PLE_HEAD_DIM];
        uint32_t rows16[16];
        for (int h = 0; h < 16; ++h) rows16[h] = want[(size_t) h + 2];
        CHECK(t.gather_batch(rows16, 1, tok, err), "%s: %s: gather: %s", f.name, name, err.c_str());
        for (int h = 0; h < 16; ++h) {
            expected_row(rows16[h], rb, raw.data());
            k::ple_dequant_row((int) f.gguf_type, raw.data(), ref, width);
            CHECK(std::memcmp(tok + (size_t) h * width, ref, row_floats) == 0, "%s: %s: gather head %d differs", f.name,
                  name, h);
        }
        // a prompt chunk: gather_batch over more rows than one prefetch window (4096), one of them past the table's end
        {
            const size_t nt = 700, nr = nt * 16;   // 11200 rows, three windows
            std::vector<uint32_t> br(nr);
            for (size_t i = 0; i < nr; ++i) br[i] = want[i % want.size()];
            br[5000] = rows + 7;   // out of range: zeros, as read_row gives
            std::vector<float> bo(nr * (size_t) width);
            std::string e2;
            CHECK(t.gather_batch(br.data(), nt, bo.data(), e2), "%s: %s: gather_batch: %s", f.name, name, e2.c_str());
            size_t bad = 0;
            for (size_t i = 0; i < nr && !g_fail; ++i) {
                if (br[i] >= rows) {
                    for (int d = 0; d < width; ++d) bad += bo[i * (size_t) width + (size_t) d] != 0.0f;
                    continue;
                }
                expected_row(br[i], rb, raw.data());
                k::ple_dequant_row((int) f.gguf_type, raw.data(), ref, width);
                bad += std::memcmp(bo.data() + i * (size_t) width, ref, row_floats) != 0;
            }
            CHECK(bad == 0, "%s: %s: gather_batch differs in %zu rows", f.name, name, bad);
        }
    }
    std::filesystem::remove(path);
}

/// A table whose header does not match the file is refused with a message, never read past its end: one row short,
/// one row long (a single-tensor shard must be filled exactly), and a row count that wraps the 64-bit size; so is a
/// table of a type this reader has no dequantizer for.
void bad_tables_are_refused(const std::string& dir) {
    struct Case {
        const Format* f;
        const char* what;
        uint32_t rows;
        uint64_t claimed;
    };
    std::vector<Case> cases;
    for (const Format& f : kFormats) {
        cases.push_back({&f, "claims one row more than the file holds", 500, 501});
        cases.push_back({&f, "claims one row less than the file holds", 500, 499});
        cases.push_back({&f, "claims a row count that wraps 2^64", 8, (uint64_t) 0x4000000000000000ull / 3 * 2});
    }
    cases.push_back({&kQ5_0, "is of another type", 500, 0});
    for (const auto& c : cases) {
        const std::string path = write_format_table(dir, *c.f, c.rows, c.claimed);
        if (path.empty()) {
            CHECK(false, "%s: no table was written", c.f->name);
            continue;
        }
        for (k::PleIo mode : kModes) {
            k::PleTable t;
            std::string err;
            k::PleIoOptions io;
            io.mode = mode;
            io.cache_rows = 0;
            CHECK(!t.open(path, err, io), "%s: a table that %s was accepted (%s)", c.f->name, c.what, mode_name(mode));
            CHECK(!err.empty(), "%s: refused without a message (%s)", c.f->name, c.what);
            CHECK(!t.is_open(), "%s: left open after refusing (%s)", c.f->name, c.what);
        }
        std::filesystem::remove(path);
    }
}

/// The read-ahead slots (`ahead`, the verify window's tokens): in every I/O mode a slot gives the bytes the mapped
/// reader gives for its rows and holds exactly those rows until they are collected, a slot still holding rows takes
/// others, the slots are collected in any order, and each row is asked for once.
void ahead_slots_hold_their_rows(const std::string& dir, const Format& f) {
    const std::string path = write_format_table(dir, f, 4096);
    if (path.empty()) {
        CHECK(false, "%s: cannot write the read-ahead table", f.name);
        return;
    }
    constexpr int S = k::PleTable::kAheadSlots, kTokens = 32, kReplaced = 20;
    const auto keys = [](int id) {   // token `id`'s 16 rows
        std::vector<uint32_t> r;
        for (int h = 0; h < k::PLE_N_HEADS; ++h) r.push_back((uint32_t) (id * kTokens + h));
        return r;
    };
    const auto requests = [](const k::PleTable& t) {
        unsigned long long n = 0;
        const std::string s = t.io_report();
        return std::sscanf(s.c_str(), "ple io: %llu rows", &n) == 1 ? (uint64_t) n : ~0ull;
    };
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::vector<float> ref(kTokens * tok);
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) {
            CHECK(false, "%s: mapped open: %s", f.name, err.c_str());
            return;
        }
        for (int id = 0; id < kTokens; ++id)
            CHECK(mapped.gather_batch(keys(id).data(), 1, ref.data() + id * tok, err), "%s: mapped gather: %s", f.name,
                  err.c_str());
    }
    struct Arm {
        const char* name;
        k::PleIo mode;
        uint64_t cache;
        bool worker;
    };
    const Arm arms[] = {{"direct", k::PleIo::Direct, 0, false},
                        {"direct, worker", k::PleIo::Direct, 0, true},
                        {"direct, row cache", k::PleIo::Direct, 256, true},
                        {"mmap", k::PleIo::Mmap, 0, true},
                        {"ram", k::PleIo::Ram, 0, true}};
    const float sentinel = -12345.5f;
    std::vector<float> out(tok + 2);
    for (const Arm& a : arms) {
        const std::string label = std::string(f.name) + ", " + a.name;
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = a.mode;
        io.cache_rows = a.cache;
        io.io_thread = a.worker;
        io.max_inflight = 8;
        std::string err;
        if (!open_table(t, path, io, err)) {
            CHECK(false, "%s: open: %s", label.c_str(), err.c_str());
            continue;
        }
        const uint64_t rq = requests(t);
        for (int s = 0; s < S; ++s) t.ahead(s, keys(s).data());
        for (int s = 0; s < S; ++s)
            CHECK(t.ahead_holds(s, keys(s).data()) && !t.ahead_holds(s, keys(s + 1).data()),
                  "%s: slot %d holds other rows", label.c_str(), s);
        t.ahead(3, keys(kReplaced).data());   // a slot still holding rows takes others
        CHECK(t.ahead_holds(3, keys(kReplaced).data()) && !t.ahead_holds(3, keys(3).data()),
              "%s: slot 3 kept its earlier rows", label.c_str());
        for (int s = S - 1; s >= 0; --s) {   // collected in reverse order
            const int id = s == 3 ? kReplaced : s;
            std::fill(out.begin(), out.end(), sentinel);
            CHECK(t.ahead_collect(s, out.data() + 1, err), "%s: slot %d: %s", label.c_str(), s, err.c_str());
            CHECK(std::memcmp(out.data() + 1, ref.data() + id * tok, tok * sizeof(float)) == 0,
                  "%s: slot %d differs from the mapped reader", label.c_str(), s);
            CHECK(out.front() == sentinel && out.back() == sentinel, "%s: slot %d wrote outside the output",
                  label.c_str(), s);
            CHECK(!t.ahead_holds(s, keys(id).data()), "%s: slot %d still holds its rows after the collect",
                  label.c_str(), s);
        }
        err.clear();
        CHECK(!t.ahead_collect(0, out.data(), err) && !err.empty(), "%s: an empty slot was collected", label.c_str());
        t.ahead(-1, keys(0).data());   // slots out of range are ignored
        t.ahead(S, keys(0).data());
        CHECK(!t.ahead_holds(S, keys(0).data()) && !t.ahead_collect(S, out.data(), err), "%s: slot %d was used",
              label.c_str(), S);
        if (a.mode == k::PleIo::Direct)   // S slots and the replaced one's new rows
            CHECK(requests(t) - rq == (uint64_t) (S + 1) * k::PLE_N_HEADS, "%s: %llu rows asked for, want %d",
                  label.c_str(), (unsigned long long) (requests(t) - rq), (S + 1) * k::PLE_N_HEADS);
    }
    std::filesystem::remove(path);
}

/// The notice of a table in more pieces than ntfs3 keeps the map of: none up to NTFS3_MAP_PIECES, past it one that
/// names the file and its pieces; and the count itself on a file of the test's: one piece or more on ntfs3, 0 on any
/// other file system (and system).
void scattered_tables_are_named(const std::string& dir) {
    const std::string few = ng::scattered_notice("t.gguf", ng::NTFS3_MAP_PIECES);
    CHECK(ng::scattered_notice("t.gguf", 0).empty() && few.empty(), "a notice for a table in few pieces: %s",
          few.c_str());
    const std::string many = ng::scattered_notice("t.gguf", ng::NTFS3_MAP_PIECES + 1);
    CHECK(many.rfind("t.gguf: ", 0) == 0 &&
              many.find(" " + std::to_string(ng::NTFS3_MAP_PIECES + 1) + " pieces") != std::string::npos,
          "the notice of a scattered table: \"%s\"", many.c_str());
    const std::string path = write_format_table(dir, kFormats[0], 4096);
    if (path.empty()) {
        CHECK(false, "cannot write the pieces' table");
        return;
    }
    bool ntfs3 = false;
#if defined(__linux__)
    if (const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {   // its pieces on the drive, not delayed
        (void) fsync(fd);
        close(fd);
    }
    struct statfs sf{};
    ntfs3 = statfs(path.c_str(), &sf) == 0 && (unsigned long) sf.f_type == 0x7366746eul;
#endif
    const uint64_t size = std::filesystem::file_size(path);
    const uint64_t all = lamina::platform::ntfs3_pieces(path, 0, size);
    const uint64_t part = lamina::platform::ntfs3_pieces(path, size / 2, size / 4);
    CHECK(ntfs3 ? all >= 1 && part >= 1 && part <= all : all == 0 && part == 0,
          "%s (%s): %llu pieces, %llu in its third quarter", path.c_str(), ntfs3 ? "ntfs3" : "not ntfs3",
          (unsigned long long) all, (unsigned long long) part);
    CHECK(lamina::platform::ntfs3_pieces(dir + "/no such file", 0, 1) == 0, "pieces of a file that is not there");
    std::filesystem::remove(path);
    if (g_fail == 0)
        std::printf("ntfs3's pieces (%s: %s), the scattered table's notice: OK\n", dir.c_str(),
                    ntfs3 ? "ntfs3" : "not ntfs3");
}

/// A mapped table's rows asked for ahead (`ahead`, the verify windows'; `issue`): their pages are in the page cache
/// before anything reads them, each asked for on a page of the system's size (madvise refuses an address off one, as a
/// 4 KiB rounding is on 16 and 64 KiB arm64 kernels). Linux, where the page cache can let the file go (not tmpfs).
void mapped_rows_asked_ahead(const std::string& dir) {
#if defined(__linux__)
    const Format& f = kFormats[0];
    // a token's rows 4,096 apart (360 KiB in IQ4_NL), none on the header's page (the table's mapping holds it)
    constexpr uint32_t kRows = 1u << 17, kApart = 4096;
    const std::string path = write_format_table(dir, f, kRows);
    if (path.empty()) {
        CHECK(false, "cannot write the mapped table");
        return;
    }
    uint64_t data = 0;
    try {
        const lamina::GgufFile g(path);
        data = g.data_start() + g.find("per_layer_token_embd.weight")->offset;
    } catch (const std::exception& e) {
        CHECK(false, "the mapped table's header: %s", e.what());
        return;
    }
    const auto token = [&](int id) {
        std::vector<uint32_t> r;
        for (int h = 0; h < k::PLE_N_HEADS; ++h)
            r.push_back((uint32_t) ((id * k::PLE_N_HEADS + h) * kApart + kApart / 2));
        return r;
    };
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    void* m =
        fd >= 0 && fstat(fd, &st) == 0 ? mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    if (m == MAP_FAILED) {
        CHECK(false, "cannot map %s", path.c_str());
        if (fd >= 0) close(fd);
        return;
    }
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    const auto cached = [&](const std::vector<uint32_t>& rows) {   // the rows' pages in the page cache: how many
        int n = 0;
        for (const uint32_t row : rows) {
            unsigned char v = 0;   // mincore of a file of the caller's own: the page cache's, faulted in or not
            const uint64_t at = (data + (uint64_t) row * f.row_bytes) / page * page;
            n += mincore((char*) m + at, 1, &v) == 0 && (v & 1) != 0;
        }
        return n;
    };
    const auto wait_cached = [&](const std::vector<uint32_t>& rows) {
        for (int i = 0; i < 2000 && cached(rows) < (int) rows.size(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return cached(rows);
    };
    k::PleTable t;
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    std::string err;
    CHECK(t.open(path, err, io), "mapped open: %s", err.c_str());
    (void) fsync(fd);   // written back, so that the page cache can let it go
    (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    const int before = cached(token(0)) + cached(token(1));
    if (before > 0) {
        std::printf("mapped rows asked ahead: not checked, %s keeps %d of 32 pages in the page cache\n", dir.c_str(),
                    before);
    } else if (t.is_open()) {
        const int n = k::PLE_N_HEADS;
        t.ahead(0, token(0).data());
        CHECK(wait_cached(token(0)) == n, "ahead: %d of %d mapped rows' pages in the page cache after 2 s",
              cached(token(0)), n);
        std::vector<float> out((size_t) n * k::PLE_HEAD_DIM);
        CHECK(t.ahead_collect(0, out.data(), err), "the mapped rows: %s", err.c_str());
        if (g_fail == 0) std::printf("mapped rows asked ahead (pages of %llu bytes): OK\n", (unsigned long long) page);
    }
    t.close();
    munmap(m, (size_t) st.st_size);
    close(fd);
    std::filesystem::remove(path);
#else
    (void) dir;
#endif
}

/// DirectFile's own contract, on a file of 37 pages and 1,000 bytes whose 8-byte words hold their own offsets: more
/// reads than the depth (the rest wait their turn), each completed once with its bytes, the last page short at the end
/// of the file and a read past it empty, a tag of wake()'s refused, wake() ending a wait with nothing in flight, a
/// timed wait ending empty after its time, and close() with reads out.
void direct_file_contract(const std::string& dir) {
    namespace pf = lamina::platform;
    constexpr uint32_t P = pf::DirectFile::alignment();
    constexpr uint64_t kSize = 37ull * P + 1000;
    constexpr int kReads = 38, kDepth = 4;
    const std::string path = dir + "/direct_file_selftest.bin";
    {
        std::ofstream out(path, std::ios::binary);
        for (uint64_t at = 0; at < kSize; at += 8) out.write((const char*) &at, 8);
        if (!out) {
            CHECK(false, "DirectFile: cannot write %s", path.c_str());
            return;
        }
    }
    uint8_t* buf = (uint8_t*) pf::DirectFile::alloc_aligned((size_t) (kReads + 1) * P);
    {
        pf::DirectFile f;
        std::string err;
        if (!f.open(path, err, kDepth)) {
            CHECK(false, "DirectFile: open: %s", err.c_str());
            pf::DirectFile::free_aligned(buf);
            return;
        }
        const std::string way = f.way();
        CHECK(f.size() == kSize, "DirectFile (%s): size %llu, not %llu", way.c_str(), (unsigned long long) f.size(),
              (unsigned long long) kSize);
        for (int i = 0; i <= kReads; ++i)   // the last one past the end of the file
            CHECK(f.submit((uint64_t) i * P, buf + (size_t) i * P, P, (uint64_t) i, err),
                  "DirectFile (%s): read %d: %s", way.c_str(), i, err.c_str());
        std::vector<int> seen(kReads + 1, 0);
        for (int got = 0; got <= kReads && !g_fail;) {
            pf::Completion c[8];
            const int n = f.wait(c, 8, 5000);
            CHECK(n > 0, "DirectFile (%s): a wait of 5 s ended empty, %d of %d reads in", way.c_str(), got, kReads + 1);
            for (int k = 0; k < n && !g_fail; ++k) {
                if (c[k].tag == pf::DirectFile::WAKE_TAG) continue;
                const uint64_t t = c[k].tag;
                const uint32_t want = t < (uint64_t) kReads - 1 ? P : t == (uint64_t) kReads - 1 ? 1000 : 0;
                CHECK(t <= (uint64_t) kReads && c[k].ok && c[k].bytes == want,
                      "DirectFile (%s): read %llu: ok %d, %u bytes, want %u", way.c_str(), (unsigned long long) t,
                      (int) c[k].ok, c[k].bytes, want);
                if (g_fail) break;
                ++seen[t];
                ++got;
                for (uint32_t w = 0; w < c[k].bytes; w += 8) {
                    uint64_t v = 0;
                    std::memcpy(&v, buf + t * P + w, 8);
                    if (v != t * P + w) {
                        CHECK(false, "DirectFile (%s): read %llu holds %llu at %u", way.c_str(), (unsigned long long) t,
                              (unsigned long long) v, w);
                        break;
                    }
                }
            }
            if (n == 0) break;
        }
        for (int i = 0; i <= kReads && !g_fail; ++i)
            CHECK(seen[i] == 1, "DirectFile (%s): read %d completed %d times", way.c_str(), i, seen[i]);
        err.clear();
        CHECK(!f.submit(0, buf, P, pf::DirectFile::WAKE_TAG, err) && !err.empty(),
              "DirectFile (%s): a read with wake()'s tag was queued", way.c_str());
        // wake() ends a wait with nothing in flight
        std::thread waker([&f] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            f.wake();
        });
        pf::Completion c[4];
        int n = f.wait(c, 4, -1);
        waker.join();
        CHECK(n == 1 && c[0].tag == pf::DirectFile::WAKE_TAG,
              "DirectFile (%s): the wait ended with %d completions, "
              "not the wake",
              way.c_str(), n);
        // a timed wait with nothing in flight ends empty after its time
        const double t0 = now_us();
        n = f.wait(c, 4, 100);
        const double ms = (now_us() - t0) / 1000.0;
        CHECK(n == 0 && ms >= 90 && ms < 2000, "DirectFile (%s): a wait of 100 ms ended after %.0f ms with %d",
              way.c_str(), ms, n);
        // close() with reads out: it returns once they are done (their buffer is freed after it)
        for (int i = 0; i < 16; ++i)
            CHECK(f.submit((uint64_t) i * P, buf + (size_t) i * P, P, (uint64_t) i, err), "%s", err.c_str());
        f.close();
        CHECK(!f.is_open() && std::string(f.way()).empty(), "DirectFile (%s): open after close", way.c_str());
        if (g_fail == 0) std::printf("DirectFile through %s (depth %d): OK\n", way.c_str(), kDepth);
    }
    pf::DirectFile::free_aligned(buf);
    std::filesystem::remove(path);
}

void all_formats_round_trip(const std::string& dir) {
    rows_match_ggml();
    bad_tables_are_refused(dir);
    for (const Format& f : kFormats) {
        ahead_slots_hold_their_rows(dir, f);
        format_round_trip(dir, f, 2000);
        format_round_trip(dir, f, 2000, 128);   // Qwen4-35B-A3B's rows
    }
    scattered_tables_are_named(dir);
    mapped_rows_asked_ahead(dir);
    if (g_fail == 0) {
        std::printf("ple formats");
        for (const Format& f : kFormats) std::printf(" %s", f.name);
        std::printf(" (direct, mmap, ram; rows of 160 and 128 values) vs ple_dequant_row, ");
        std::printf("ple_dequant_row vs ggml's to_float, ");
        std::printf("bad tables refused, read-ahead slots: OK\n");
    }
}

// row_bytes: each format's (90 IQ4_NL, 120 Q5_1, 170 Q8_0, 320 BF16), through the reader's one generic row_bytes path.
// `full` (the first format's): every in-flight depth, and the reader's behavior that does not depend on the row size
// (injected delays, keep-alive, failures); the others at one depth (8) in each mode, threads and row cache.
int selftest(const std::string& dir, uint32_t rb, bool full) {
    const uint32_t N = 500000;   // 45-85 MB: large enough for thousands of distinct pages
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(rb) + ".bin";
    if (!make_table(path, N, rb)) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return 2;
    }
    std::mt19937 rng(7);
    for (bool thr : {false, true})
        for (uint64_t cache : {0ull, 4096ull}) {
            for (uint32_t inflight : {1u, 8u, 64u}) {
                if (!full && inflight != 8) continue;
                ng::PleReader rd;
                std::string err;
                CHECK(rd.open(path, HEADER, N, inflight, cache, err, thr, rb), "open: %s", err.c_str());
                // decode-shaped tickets: 16 random rows; the last one asked again (the row cache serves it)
                std::vector<uint32_t> rows(16);
                for (int t = 0; t < 50; ++t) {
                    for (auto& r : rows) r = rng() % N;
                    check_rows(rd, rows, N, rb, "decode");
                }
                check_rows(rd, rows, N, rb, "decode, asked again");
                // rows that straddle a 4 KiB boundary: byte offset of row r is HEADER + rb * r
                std::vector<uint32_t> straddle;
                for (uint32_t r = 0; r < N && straddle.size() < 64; ++r) {
                    const uint64_t a = HEADER + (uint64_t) r * rb;
                    if (a / 4096 != (a + rb - 1) / 4096) straddle.push_back(r);
                }
                check_rows(rd, straddle, N, rb, "straddle");
                // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
                check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, rb, "dedup/edges");
                // a prefill-shaped ticket much larger than the in-flight window
                std::vector<uint32_t> bulk(2000);
                for (auto& r : bulk) r = rng() % N;
                check_rows(rd, bulk, N, rb, "bulk");
                // two tickets in flight at once, collected in reverse order
                std::vector<uint32_t> a(16), b(16);
                for (auto& r : a) r = rng() % N;
                for (auto& r : b) r = rng() % N;
                std::vector<uint8_t> oa(16 * rb), ob(16 * rb);
                const auto ta = rd.issue(a.data(), 16, oa.data());
                const auto tb = rd.issue(b.data(), 16, ob.data());
                CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
                std::vector<uint8_t> want(rb);
                for (int i = 0; i < 16; ++i) {
                    expected_row(a[i], rb, want.data());
                    CHECK(!std::memcmp(want.data(), &oa[i * rb], rb), "ticket a row %d", i);
                    expected_row(b[i], rb, want.data());
                    CHECK(!std::memcmp(want.data(), &ob[i * rb], rb), "ticket b row %d", i);
                }
                if (cache > 0)
                    CHECK(rd.stats().cache_hits >= 16, "the row cache served %llu rows, not the ticket asked again",
                          (unsigned long long) rd.stats().cache_hits);
                CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
            }
        }
    const auto finish = [&] {
        std::filesystem::remove(path);
        std::printf("ple_reader selftest (row_bytes=%u%s): %s\n", rb, full ? "" : ", depth 8",
                    g_fail ? "FAILED" : "OK");
        return g_fail ? 1 : 0;
    };
    if (!full) return finish();
    // fault injection: no read completes sooner than the injected delay (one that would have is held back, and its
    // latency counts to its release), and the bytes stay the same. 200 ms, longer than a busy machine holds up the
    // thread that takes the completions: with every logical processor loaded, 3 ms always and 30 ms once in three
    // runs saw every read come in after the delay, none held back
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        const double delay_us = 200e3;
        rd.set_injected_delay_us(delay_us);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, rb, "delayed");
        CHECK(now_us() - t0 >= delay_us, "injected delay not observed (%.0f us)", now_us() - t0);
        const ng::ReaderStats st = rd.snapshot();
        const double fastest = st.read_us.empty() ? 0.0 : *std::min_element(st.read_us.begin(), st.read_us.end());
        CHECK(!st.read_us.empty() && fastest >= delay_us, "a read completed %.0f us after its issue, inside the delay",
              fastest);
        CHECK(st.late_injected > 0, "no read was held back");
    }
    // keep-alive: while rows are asked for, a page goes out after `period` without a read; it stops once the
    // window after the last issue has passed, starts again with the next issue (even one the row cache serves),
    // and never shows up as a row read or changes a row. Its reads are judged against the time that passed, by what
    // they are for - no 250 ms without one, the SSDs' sleep - and by the period, never faster: a loaded machine
    // stretches a round past the period (GitHub's Windows runner: 7 in 300 ms), and a slow disk's single read takes
    // most of it (GitHub's Windows runner: 189 ms), so a count in a fixed sleep fails there
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 4096, err, true, rb), "open: %s", err.c_str());
        const double period_ms = 20.0;
        rd.set_keepalive(period_ms, 0.5);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        // The keep-alive watched until a read comes in past `ms` (2 at least), for twice `ms` at most: its reads, and
        // the longest time without one (from the start, between them, to the end) as the SSD sees it, less the
        // slowest read (the drive's time on it) and the longest this thread was held up itself (the machine's stall,
        // not the reader's); returns the count so far
        const auto watch = [&](const char* what, int ms) {
            const uint64_t k0 = rd.snapshot().keepalive_reads;
            const double t0 = now_us(), span = ms * 1e3;
            double t = t0, prev = t0, last = t0, gap = 0, stall = 0;
            uint64_t k = k0;
            while (!(k - k0 >= 2 && last - t0 >= span) && (t = now_us()) - t0 < 2 * span) {
                stall = std::max(stall, t - prev);
                prev = t;
                const uint64_t kn = rd.snapshot().keepalive_reads;
                if (kn != k) {
                    gap = std::max(gap, t - last);
                    last = t;
                    k = kn;
                }
                nap(1);
            }
            gap = std::max(gap, t - last);
            const uint64_t n = k - k0;
            // (a read counts once it completes, and the next goes out after it: a gap holds one read's time)
            const double slowest = rd.snapshot().keepalive_us_max;
            CHECK(n >= 2 && gap - slowest < 250e3 + stall,
                  "%s: %llu keep-alive reads in %.0f ms, %.0f ms without one (%.0f ms "
                  "this thread was held up; the slowest keep-alive read %.0f ms)",
                  what, (unsigned long long) n, (t - t0) / 1e3, gap / 1e3, stall / 1e3, slowest / 1e3);
            CHECK(n <= (t - t0) / (period_ms * 1e3) + 3,
                  "%s: %llu keep-alive reads in %.0f ms, past its %.0f ms period", what, (unsigned long long) n,
                  (t - t0) / 1e3, period_ms);
            return k;
        };
        check_rows(rd, rows, N, rb, "keep-alive, first ticket");
        const uint64_t reads0 = rd.snapshot().reads;
        const uint64_t k1 = watch("keep-alive", 300);
        CHECK(rd.snapshot().reads == reads0, "keep-alive reads were counted as row reads");
        nap(600);   // the 0.5 s window has passed
        const uint64_t k2 = rd.snapshot().keepalive_reads;
        nap(300);
        const uint64_t k3 = rd.snapshot().keepalive_reads;
        CHECK(k3 == k2, "keep-alive went on after the window (%llu -> %llu)", (unsigned long long) k2,
              (unsigned long long) k3);
        CHECK(k2 <= k1 + 20, "keep-alive: %llu reads by the end of a 0.5 s window", (unsigned long long) k2);
        check_rows(rd, rows, N, rb, "keep-alive, cached ticket");   // the row cache serves all 16: no row read
        CHECK(rd.snapshot().reads == reads0, "cached rows were read again");
        watch("keep-alive started again by a cached ticket", 300);
        std::vector<uint32_t> more(2000);
        for (auto& r : more) r = rng() % N;
        check_rows(rd, more, N, rb, "keep-alive, rows afterwards");
        rd.set_keepalive(0, 0.5);   // off
        const uint64_t k4 = rd.snapshot().keepalive_reads;
        nap(200);
        CHECK(rd.snapshot().keepalive_reads <= k4 + 1, "keep-alive went on after it was turned off");
        rd.reset_stats();
        CHECK(rd.snapshot().keepalive_reads == 0 && rd.snapshot().keepalive_us_max == 0,
              "reset_stats kept keep-alive counts");
    }
    {   // the caller's thread does the reads: no worker, so no keep-alive
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, false, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 1.0);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, caller thread");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(rd.snapshot().keepalive_reads == 0, "keep-alive without the worker thread");
    }
    // a failed read: its ticket and every later one report the error; none waits for reads that never go out
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        rd.set_injected_failures(1);
        std::vector<uint32_t> rows(16);
        std::vector<uint8_t> out(16 * rb);
        for (int k = 0; k < 3; ++k) {
            for (auto& r : rows) r = rng() % N;
            err.clear();
            CHECK(!rd.collect(rd.issue(rows.data(), 16, out.data()), err) && !err.empty(),
                  "ticket %d after a failed read (%s): no error", k, thr ? "worker" : "caller thread");
        }
    }
    {   // an open that fails once the file is open: close() waits for no read, as none went out
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, true, rb), "open: %s", err.c_str());
        CHECK(!rd.open(path, HEADER, (uint64_t) N * 4, 16, 0, err, true, rb), "a table past the file's end opened");
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        {   // a ticket of the reader the failed open left closed: an error at once, no wait for reads never sent
            std::vector<uint8_t> out(16 * rb);
            err.clear();
            CHECK(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err) && !err.empty(),
                  "a closed reader's ticket was collected");
        }
        CHECK(rd.open(path, HEADER, N, 16, 0, err, true, rb), "open after a failed one: %s", err.c_str());
        check_rows(rd, rows, N, rb, "after a failed open");
    }
    return finish();
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, bool sync_submit) {
    k::PleTable mm, direct;
    std::string err;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;   // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    dopt.io_thread = !sync_submit;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) {
        std::fprintf(stderr, "mmap open: %s\n", err.c_str());
        return 2;
    }
    if (!direct.open(gguf, err, dopt)) {
        std::fprintf(stderr, "direct open: %s\n", err.c_str());
        return 2;
    }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text)
            if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_ahead = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                if (!mm.gather_batch(r.data(), 1, a.data(), err)) {
                    std::fprintf(stderr, "mmap: %s\n", err.c_str());
                    return 1;
                }
                t_mm += now_us() - t0;
            } else {
                direct.ahead(0, r.data());
                t_ahead += now_us() - t0;
                if (!direct.ahead_collect(0, b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)),
                  "token rows differ between mmap and direct");
    }
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (ahead on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_ahead / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

}   // namespace

int main(int argc, char** argv) {
    std::string gguf, dir = std::filesystem::temp_directory_path().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool sync_submit = false;
    bool self = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--sync") sync_submit = true;
        else {
            std::fprintf(stderr,
                         "usage: ple_reader_test --selftest [--dir D] | --gguf TABLE [--rows N] [--tokens F]\n");
            return 2;
        }
    }
    if (self) {
#if defined(__linux__)
        const char* ways[] = {"1", "0"};   // LAMINA_IO_URING: io_uring where the kernel gives it, then the threads
#else
        const char* ways[] = {""};
#endif
        for ([[maybe_unused]] const char* uring : ways) {
#if defined(__linux__)
            setenv("LAMINA_IO_URING", uring, 1);
#endif
            direct_file_contract(dir);
            all_formats_round_trip(dir);   // every format, every I/O mode, vs ple_dequant_row
            if (g_fail != 0) return 1;
            for (const Format& f : kFormats)
                if (const int r = selftest(dir, f.row_bytes, &f == &kFormats[0]); r != 0) return r;
        }
        return 0;
    }
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, sync_submit);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
}
