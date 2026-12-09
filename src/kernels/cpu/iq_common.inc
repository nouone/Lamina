// src/kernels/cpu/iq_common.inc - what iq_avx2.cpp and iq_avx512.cpp share: unaligned loads and the prefetch ahead
// of the rows.  Included INSIDE each file's anonymous namespace, after its own includes: each file compiles it with
// its own /arch flags, and the anonymous namespace keeps every copy to its file (an ordinary inline function would
// leave the linker one copy for all callers, possibly the AVX-512 build's).

inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// The pool streams the expert rows from DRAM (4 KB pages where large pages are refused), so the kernels ask for the
// bytes a few blocks before the decode needs them: LAMINA_IQ_PREFETCH is the distance in bytes, 0 = off, default
// 2048 (two gate/up rows ahead, a row is ~1 KB), read on first use as every switch of a wider-ISA file (no
// initializer runs before main on every CPU).  Measured on IQ3_S decode: the AVX-512 gate/up time -2-3%; on a Zen 3
// 5700X3D (no AVX-512) the gate/up phase -4%, +1.0 GB/s over the rows, -1.3% ms a round end to end.  The
// non-temporal hint measured worse than T0 at the same distance, so this keeps T0.
int prefetch_distance() {
    static const int d = [] {
        const char* v = std::getenv("LAMINA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    return d;
}

inline void rows_ahead(const uint8_t* blk, int pf) {
    if (pf <= 0) return;
    _mm_prefetch((const char*) blk + pf, _MM_HINT_T0);
    _mm_prefetch((const char*) blk + pf + 64, _MM_HINT_T0);
}
