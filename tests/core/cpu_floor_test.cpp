// tests/core/cpu_floor_test.cpp - cpu_floor_missing, the programs' CPU check at their start
// (src/platform/cpu_floor.cpp): this CPU meets the build's floor (the development PC and the CI runners have AVX2), and
// LAMINA_FORCE_ISA=avx2, which caps the engine's own probes, leaves the answer alone.  isa_levels_of, which the probes
// answer from, on CPUID words: every feature the kernels' files are compiled for present runs both levels; each one
// taken away alone (a hypervisor's masked CPUID can split what no CPU sold does) takes its level and the one above.
// (CPU only.)
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/platform/env.hpp"

#include <cstdio>
#include <cstdlib>

namespace cpu = lamina::kernels::cpu;

namespace {
int fails = 0;
void expect(bool ok, const char* what, const cpu::IsaLevels& l) {
    if (ok) return;
    std::printf("FAIL: %s (avx2 %d, avx512 %d)\n", what, l.avx2, l.avx512);
    ++fails;
}

void levels_of_words() {
    // FMA, OSXSAVE, AVX, F16C; BMI1, AVX2, BMI2, AVX512F, DQ, CD, BW, VL; VBMI, VNNI; the x87, SSE, AVX and AVX-512
    // state saved
    const cpu::CpuidWords all{0x1F, (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29),
                              (1u << 3) | (1u << 5) | (1u << 8) | (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) |
                                  (1u << 31),
                              (1u << 1) | (1u << 11), 0xE7};
    const cpu::IsaLevels full = cpu::isa_levels_of(all);
    expect(full.avx2 && full.avx512, "every feature: both levels", full);
    struct Without {
        const char* what;
        unsigned cpu::CpuidWords::* word;
        int bit;
        bool avx2;   // the AVX2 level stays
    };
    const Without cases[] = {
        {"without FMA: neither level", &cpu::CpuidWords::ecx1, 12, false},
        {"without OSXSAVE: neither level", &cpu::CpuidWords::ecx1, 27, false},
        {"without AVX: neither level", &cpu::CpuidWords::ecx1, 28, false},
        {"without F16C: neither level", &cpu::CpuidWords::ecx1, 29, false},
        {"without BMI1: neither level", &cpu::CpuidWords::ebx7, 3, false},
        {"without AVX2: neither level", &cpu::CpuidWords::ebx7, 5, false},
        {"without BMI2: neither level", &cpu::CpuidWords::ebx7, 8, false},
        {"without AVX512F: AVX2 alone", &cpu::CpuidWords::ebx7, 16, true},
        {"without AVX512DQ: AVX2 alone", &cpu::CpuidWords::ebx7, 17, true},
        {"without AVX512CD: AVX2 alone", &cpu::CpuidWords::ebx7, 28, true},
        {"without AVX512BW: AVX2 alone", &cpu::CpuidWords::ebx7, 30, true},
        {"without AVX512VL: AVX2 alone", &cpu::CpuidWords::ebx7, 31, true},
        {"without AVX512VBMI: AVX2 alone", &cpu::CpuidWords::ecx7, 1, true},
        {"without AVX512VNNI: AVX2 alone", &cpu::CpuidWords::ecx7, 11, true},
    };
    for (const Without& c : cases) {
        cpu::CpuidWords w = all;
        w.*c.word &= ~(1u << c.bit);
        const cpu::IsaLevels l = cpu::isa_levels_of(w);
        expect(l.avx2 == c.avx2 && !l.avx512, c.what, l);
    }
    cpu::CpuidWords w = all;
    w.xcr0 = 0x3;   // the OS saves no AVX state
    cpu::IsaLevels l = cpu::isa_levels_of(w);
    expect(!l.avx2 && !l.avx512, "no AVX state saved: neither level", l);
    w.xcr0 = 0x7;   // nor the AVX-512 one
    l = cpu::isa_levels_of(w);
    expect(l.avx2 && !l.avx512, "no AVX-512 state saved: AVX2 alone", l);
    w = all;
    w.max_leaf = 6;
    l = cpu::isa_levels_of(w);
    expect(!l.avx2 && !l.avx512, "no leaf 7: neither level", l);
}
}   // namespace

int main() {
    lamina::platform::set_env("LAMINA_FORCE_ISA", "avx2");
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu::cpu_avx512_ok()) {
        std::printf("FAIL: LAMINA_FORCE_ISA=avx2 left cpu_avx512_ok true\n");
        ++fails;
    }
#endif
    if (const char* missing = cpu::cpu_floor_missing()) {
        std::printf("FAIL: this CPU has no %s\n", missing);
        ++fails;
    }
    levels_of_words();
    std::printf(fails ? "cpu_floor_test: %d failures\n" : "cpu_floor_test: ok\n", fails);
    return fails ? 1 : 0;
}
