// include/lamina/artifact/ggml_type.hpp - ggml's tensor type ids as a GGUF file stores them, their names and block
// sizes, IQ4_NL's codebook: dependency-free, for the loaders and the kernels alike.
#pragma once

#include <cstddef>
#include <cstdint>

/// IQ4_NL's codebook (ggml-common.h's kvalues_iq4nl: non-linear, so exact) as a brace initializer, for the
/// tables that keep it in their own memory space
#define LAMINA_IQ4NL_VALUES {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

namespace lamina {

// The q8 blocks' sizes: q8_0 and q8_1 (32 int8 values with an fp16 scale; q8_1 also their sum) and q8_K (256 int8
// values, a float scale and 16 sums of 16), as the activations, the q8_0 weights and the K/V cells hold them
inline constexpr int kQ8Values = 32;     // QK8_0, QK8_1
inline constexpr int kQ8_0Bytes = 34;    // block_q8_0
inline constexpr int kQ8_1Bytes = 36;    // block_q8_1
inline constexpr int kQ8KValues = 256;   // QK_K
inline constexpr int kQ8KBytes = 292;    // block_q8_K

// Zeroed bytes after a weight matrix on the GPU: the prompt path's MMQ steps along a row 256 values at a time (512
// for FP4 on an RTX 50) and reads past the last row of a matrix whose rows are no whole steps, against zero
// activations, so what it reads there must be finite in the row's format (it reads ~255 B at most; ggml pads 512
// values)
inline constexpr std::size_t kWeightPad = 4096;

// ggml.h's enum ggml_type (model_check.cpp static_asserts them against the build's ggml): Q2_0 (42) is PrismML's
// ternary 2-bit encoding, F8_E4M3 (43) one byte a value with no scale; and the forks' ids this engine names: 143-149
// Agention's APR trellis types (the engine's kernels take TQP5-TQP7, Gyro-L's), MXFP8 (63) unsloth's Inkling fork's,
// which wrote it as 43 before mainline took 43 (GgufFile tells the two apart by their bytes).  Unscoped in a struct:
// the names are scoped, the values compare and switch as the int literals they name.
struct GgmlType {
    enum : int {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q5_0 = 6,
        Q5_1 = 7,
        Q8_0 = 8,
        Q8_1 = 9,
        Q2_K = 10,
        Q3_K = 11,
        Q4_K = 12,
        Q5_K = 13,
        Q6_K = 14,
        Q8_K = 15,
        IQ2_XXS = 16,
        IQ2_XS = 17,
        IQ3_XXS = 18,
        IQ1_S = 19,
        IQ4_NL = 20,
        IQ3_S = 21,
        IQ2_S = 22,
        IQ4_XS = 23,
        I8 = 24,
        I16 = 25,
        I32 = 26,
        I64 = 27,
        F64 = 28,
        IQ1_M = 29,
        BF16 = 30,
        TQ1_0 = 34,
        TQ2_0 = 35,
        MXFP4 = 39,
        NVFP4 = 40,
        Q1_0 = 41,
        Q2_0 = 42,
        F8_E4M3 = 43,
        MXFP8 = 63,
        PTQ1_0 = 143,
        TQ2_T = 144,
        TQK6 = 145,
        TQK7 = 146,
        TQP5 = 147,
        TQP6 = 148,
        TQP7 = 149,
        // ids ggml has removed (ggml.h keeps them as comments): an old file's, named in messages, of no block size
        Q4_2 = 4,
        Q4_3 = 5,
        Q4_0_4_4 = 31,
        Q4_0_4_8 = 32,
        Q4_0_8_8 = 33,
        IQ4_NL_4_4 = 36,
        IQ4_NL_4_8 = 37,
        IQ4_NL_8_8 = 38,
    };
};

// The type's name as llama.cpp's tools print it, "?" for an id this engine does not know.
inline const char* ggml_type_name(uint32_t t) {
    switch (t) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S: return "IQ1_S";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ2_S: return "IQ2_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";
        case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";
        case GgmlType::F64: return "F64";
        case GgmlType::IQ1_M: return "IQ1_M";
        case GgmlType::BF16: return "BF16";
        case GgmlType::TQ1_0: return "TQ1_0";
        case GgmlType::TQ2_0: return "TQ2_0";
        case GgmlType::MXFP4: return "MXFP4";
        case GgmlType::NVFP4: return "NVFP4";
        case GgmlType::Q1_0: return "Q1_0";
        case GgmlType::Q2_0: return "Q2_0";
        case GgmlType::F8_E4M3: return "F8_E4M3";
        case GgmlType::MXFP8: return "MXFP8";
        // Agention's llama.cpp fork: the APR trellis expert types (the engine's kernels: TQP5-TQP7, Gyro-L's)
        case GgmlType::PTQ1_0: return "PTQ1_0";
        case GgmlType::TQ2_T: return "TQ2_T";
        case GgmlType::TQK6: return "TQK6";
        case GgmlType::TQK7: return "TQK7";
        case GgmlType::TQP5: return "TQP5";
        case GgmlType::TQP6: return "TQP6";
        case GgmlType::TQP7: return "TQP7";
        case GgmlType::Q4_2: return "Q4_2";
        case GgmlType::Q4_3: return "Q4_3";
        case GgmlType::Q4_0_4_4: return "Q4_0_4_4";
        case GgmlType::Q4_0_4_8: return "Q4_0_4_8";
        case GgmlType::Q4_0_8_8: return "Q4_0_8_8";
        case GgmlType::IQ4_NL_4_4: return "IQ4_NL_4_4";
        case GgmlType::IQ4_NL_4_8: return "IQ4_NL_4_8";
        case GgmlType::IQ4_NL_8_8: return "IQ4_NL_8_8";
        default: return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18 - proven from this artifact's
// own offset brackets.
inline bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
        case GgmlType::F32:
            elems = 1;
            bytes = 4;
            return true;
        case GgmlType::F16:
        case GgmlType::BF16:
            elems = 1;
            bytes = 2;
            return true;
        case GgmlType::Q4_0:
            elems = 32;
            bytes = 18;
            return true;
        case GgmlType::Q4_1:
            elems = 32;
            bytes = 20;
            return true;
        case GgmlType::Q5_0:
            elems = 32;
            bytes = 22;
            return true;
        case GgmlType::Q5_1:
            elems = 32;
            bytes = 24;
            return true;
        case GgmlType::Q8_0:
            elems = kQ8Values;
            bytes = kQ8_0Bytes;
            return true;
        case GgmlType::Q8_1:
            elems = kQ8Values;
            bytes = kQ8_1Bytes;
            return true;
        case GgmlType::Q2_K:
            elems = 256;
            bytes = 84;
            return true;
        case GgmlType::Q3_K:
            elems = 256;
            bytes = 110;
            return true;
        case GgmlType::Q4_K:
            elems = 256;
            bytes = 144;
            return true;
        case GgmlType::Q5_K:
            elems = 256;
            bytes = 176;
            return true;
        case GgmlType::Q6_K:
            elems = 256;
            bytes = 210;
            return true;
        case GgmlType::Q8_K:
            elems = kQ8KValues;
            bytes = kQ8KBytes;
            return true;
        case GgmlType::IQ2_XXS:
            elems = 256;
            bytes = 66;
            return true;
        case GgmlType::IQ2_XS:
            elems = 256;
            bytes = 74;
            return true;
        case GgmlType::IQ3_XXS:
            elems = 256;
            bytes = 98;
            return true;
        case GgmlType::IQ1_S:
            elems = 256;
            bytes = 50;
            return true;
        case GgmlType::IQ4_NL:
            elems = 32;
            bytes = 18;
            return true;
        case GgmlType::IQ3_S:
            elems = 256;
            bytes = 110;
            return true;
        case GgmlType::IQ2_S:
            elems = 256;
            bytes = 82;
            return true;
        case GgmlType::IQ4_XS:
            elems = 256;
            bytes = 136;
            return true;
        case GgmlType::IQ1_M:
            elems = 256;
            bytes = 56;
            return true;
        case GgmlType::I8:        // raw bytes (the FP8 PLE table of tools/ple_fp8_pack.py)
        case GgmlType::F8_E4M3:   // one byte a value, no scale (Hy4-flash's Engram table)
            elems = 1;
            bytes = 1;
            return true;
        case GgmlType::I16:
            elems = 1;
            bytes = 2;
            return true;
        case GgmlType::I32:   // the draft layer's draft_vocab (tools/mtp_rt.py)
            elems = 1;
            bytes = 4;
            return true;
        case GgmlType::I64:
        case GgmlType::F64:
            elems = 1;
            bytes = 8;
            return true;
        case GgmlType::TQ1_0:   // 48 bytes of base-3 digits, 4 of their fifth digits, an fp16 scale
            elems = 256;
            bytes = 54;
            return true;
        case GgmlType::TQ2_0:   // 2 bits a value, an fp16 scale
            elems = 256;
            bytes = 66;
            return true;
        case GgmlType::Q1_0:   // an fp16 scale, 1 bit a value
            elems = 128;
            bytes = 18;
            return true;
        case GgmlType::NVFP4:   // 64 values = 4 UE4M3 sub-block scales + 32 bytes of E2M1 codes
            elems = 64;
            bytes = 36;
            return true;
        case GgmlType::MXFP4:   // one E8M0 scale + 16 bytes of 4-bit values (Qwen3.6's MXFP4_MOE experts)
            elems = 32;
            bytes = 17;
            return true;
        case GgmlType::MXFP8:   // one E8M0 scale + 32 E4M3 values
            elems = 32;
            bytes = 33;
            return true;
        case GgmlType::Q2_0:
            elems = 64;
            bytes = 18;
            return true;
        // APR trellis types: 128 values = fp16 scale + 32 steps of K bits (K = 8 TQ2_T, 6 TQK6, 7 TQK7);
        // PTQ1_0 = 26 B of base-3 digits + fp16 scale
        case GgmlType::PTQ1_0:
            elems = 128;
            bytes = 28;
            return true;
        case GgmlType::TQ2_T:
            elems = 128;
            bytes = 34;
            return true;
        case GgmlType::TQK6:
            elems = 128;
            bytes = 26;
            return true;
        case GgmlType::TQK7:
            elems = 128;
            bytes = 30;
            return true;
        // the pair trellis: fp16 scale + 64 steps of K bits (K = 5, 6, 7)
        case GgmlType::TQP5:
            elems = 128;
            bytes = 42;
            return true;
        case GgmlType::TQP6:
            elems = 128;
            bytes = 50;
            return true;
        case GgmlType::TQP7:
            elems = 128;
            bytes = 58;
            return true;
        default: return false;
    }
}

}   // namespace lamina
