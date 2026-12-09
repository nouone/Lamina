// tests/core/gpu_select_test.cpp - find_gpu (gpu_select.hpp), how the options name a card: an ordinal, a UUID or a
// start only one card's has, a PCI bus id in any of its three forms, a whole name or a part only one card's has (a
// number only as a word of it; white space, a line's end and quotes around it aside), and why none is found where
// several match or none; a number past int's range none (card_number), the bus ids' forms (parse_pci_bus).  Cards made
// up; CPU only, no device asked but for the empty list's reason.
#include "lamina/core/gpu_select.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using lamina::core::GpuInfo;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

GpuInfo card(int ordinal, const char* name, const char* bus, const char* uuid) {
    GpuInfo g;
    g.ordinal = ordinal;
    g.name = name;
    g.bus_id = bus;
    g.uuid = uuid;
    return g;
}

/// find_gpu(spec) is `want`; where it is -1, `why` holds `says`
void expect(const std::vector<GpuInfo>& gpus, const std::string& spec, int want, const std::string& says = "") {
    std::string why;
    const int got = lamina::core::find_gpu(gpus, spec, why);
    const bool ok = got == want && (want >= 0 || why.find(says) != std::string::npos);
    check(ok, "\"" + spec + "\": " + std::to_string(got) + (why.empty() ? "" : " (" + why + ")"));
}

}   // namespace

int main() {
    std::printf("gpu_select_test\n");
    const std::vector<GpuInfo> gpus = {
        card(0, "NVIDIA GeForce RTX 3090", "0000:02:00.0", "GPU-aaaaaaaa-0000-0000-0000-000000000000"),
        card(1, "NVIDIA GeForce RTX 3090", "0000:10:00.0", "GPU-bbbbbbbb-0000-0000-0000-000000000000"),
        card(2, "NVIDIA GeForce RTX 5070 Ti", "0000:01:00.0", "GPU-aaaabbbb-0000-0000-0000-000000000000"),
    };
    std::printf("an ordinal\n");
    expect(gpus, "2", 2);
    expect(gpus, " 1 ", 1);
    std::printf("a UUID or a start of one\n");
    expect(gpus, "GPU-bbbbbbbb-0000-0000-0000-000000000000", 1);
    expect(gpus, "gpu-BBBB", 1);
    expect(gpus, "GPU-aaaa", -1, "several GPUs match GPU-aaaa");
    std::printf("a PCI bus id\n");
    expect(gpus, "10:00.0", 1);
    expect(gpus, "0000:10:00.0", 1);
    expect(gpus, "00000000:10:00.0", 1);
    expect(gpus, "1:0", 2);
    expect(gpus, "20:00.0", -1, "no visible GPU is 20:00.0");
    std::printf("a name, whole or a part\n");
    expect(gpus, "NVIDIA GeForce RTX 5070 Ti", 2);
    expect(gpus, "rtx 5070 ti", 2);
    expect(gpus, "rtx 5070 ti\r", 2);   // a line read with its end (a CRLF file)
    expect(gpus, "'5070'", 2);
    expect(gpus, "5070", 2);
    expect(gpus, "RTX 3090", -1, "several GPUs match RTX 3090");
    expect(gpus, "507", -1, "no visible CUDA device 507 (3 visible) or GPU named so");
    expect(gpus, "7", -1, "no visible CUDA device 7");
    expect(gpus, "4294967296", -1, "no visible CUDA device 4294967296");   // (atoi wrapped it to 0 on glibc)
    expect(gpus, "99999999999", -1, "no visible CUDA device 99999999999");
    expect(gpus, "A100", -1, "no visible GPU is A100");
    expect(gpus, "", -1, "no GPU named");
    const std::vector<GpuInfo> pair = {card(0, "NVIDIA RTX A6000", "0000:03:00.0", "GPU-cccccccc"),
                                       card(1, "NVIDIA RTX A6000 Ada Generation", "0000:04:00.0", "GPU-dddddddd")};
    expect(pair, "nvidia rtx a6000", 0);   // a whole name over a part of another's
    expect({}, "0", -1, "no CUDA device is visible");
    std::printf("a number, a bus id\n");
    using lamina::core::card_number;
    using lamina::core::parse_pci_bus;
    using lamina::core::PciBus;
    check(card_number("2") == 2 && card_number("0") == 0 && card_number("2147483647") == 2147483647,
          "numbers up to int's largest");
    check(!card_number("2147483648") && !card_number("99999999999") && !card_number("-1") && !card_number("+1") &&
              !card_number(" 1") && !card_number("1a") && !card_number(""),
          "no number: past int's, signed, padded, not digits alone, empty");
    check(parse_pci_bus("10:00.0") == PciBus{0, 0x10, 0} && parse_pci_bus("0000:10:00.0") == PciBus{0, 0x10, 0} &&
              parse_pci_bus("00000000:10:00.0") == PciBus{0, 0x10, 0} && parse_pci_bus("1:0") == PciBus{0, 1, 0} &&
              parse_pci_bus("A:1F:3.1") == PciBus{0xa, 0x1f, 3},
          "bus ids: CUDA's, nvidia-smi's, shortened, with a function");
    check(!parse_pci_bus("RTX 3090") && !parse_pci_bus("GPU-aaaa") && !parse_pci_bus("10:") && !parse_pci_bus(":1") &&
              !parse_pci_bus("1:2:3:4") && !parse_pci_bus("10:00.x") && !parse_pci_bus("fffffffffffffffff:02:00.0"),
          "no bus id: a name, a UUID, a field missing or too many, not hexadecimal, past 64 bits");
    std::printf(g_fail == 0 ? "all passed\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
