#include "unicode.hpp"

#include <algorithm>
#include <bit>
#include <iterator>
#include <vector>

namespace lamina {
namespace {

struct CategoryRun {
    uint32_t first;
    uint16_t cls;
};
struct CaseRun {
    uint32_t first;
    uint8_t c;
};
struct CaseMapping {
    uint32_t cp, to;
};
constexpr uint8_t kCaseUpper = 1, kCaseLower = 2;   // a letter's case in a CaseRun
constexpr int kWhiteBit = 3, kCaseShift = 4;        // class_bytes' bits past the category's index
#include "unicode_tables.inc"

constexpr uint32_t kCodePoints = 0x110000;

/// each code point's classes in a byte: its category's bit (0-7), 8 for White_Space, its case (kCaseUpper,
/// kCaseLower) from bit 4
const uint8_t* class_bytes() {
    static const std::vector<uint8_t> table = [] {
        std::vector<uint8_t> t(kCodePoints);
        const size_t n = std::size(kCategoryRuns);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t end = i + 1 < n ? kCategoryRuns[i + 1].first : kCodePoints;
            std::fill(t.begin() + kCategoryRuns[i].first, t.begin() + end,
                      (uint8_t) std::countr_zero((unsigned) kCategoryRuns[i].cls));
        }
        for (const uint32_t cp : kWhiteSpace) t[cp] |= 1u << kWhiteBit;
        const size_t nc = std::size(kCaseRuns);
        for (size_t i = 0; i < nc; ++i) {
            const uint32_t end = i + 1 < nc ? kCaseRuns[i + 1].first : kCodePoints;
            for (uint32_t cp = kCaseRuns[i].first; cp < end && kCaseRuns[i].c != 0; ++cp)
                t[cp] |= (uint8_t) (kCaseRuns[i].c << kCaseShift);
        }
        return t;
    }();
    return table.data();
}

template <size_t N> uint32_t mapped(const CaseMapping (&map)[N], uint32_t cp) {
    const auto it =
        std::lower_bound(std::begin(map), std::end(map), cp, [](const CaseMapping& m, uint32_t c) { return m.cp < c; });
    return it != std::end(map) && it->cp == cp ? it->to : cp;
}

}   // namespace

uint16_t cp_class(uint32_t cp) {
    if (cp >= kCodePoints) return kCpUndefined;
    const uint8_t v = class_bytes()[cp];
    const unsigned c = (unsigned) v >> kCaseShift;
    return (uint16_t) ((1u << (v & 7)) | (v & (1u << kWhiteBit) ? kCpWhitespace : 0) |
                       (c == kCaseUpper ? kCpUpper : 0) | (c == kCaseLower ? kCpLower : 0));
}

uint32_t cp_lower(uint32_t cp) { return mapped(kLowerCase, cp); }

uint32_t cp_upper(uint32_t cp) { return mapped(kUpperCase, cp); }

}   // namespace lamina
