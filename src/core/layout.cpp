// src/core/layout.cpp - see include/lamina/core/layout.hpp.
#include "lamina/core/layout.hpp"

#include "lamina/artifact/block_name.hpp"

namespace lamina::core {

std::string FlashLayer::name(const WeightRef* const& slot) const {
    const char* found = "?";
    for_each_flash_tensor(*this, qsa, [&](const char* suffix, const WeightRef* const& member) {
        if (&member == &slot) found = suffix;
    });
    return block_name(layer, found);
}

bool bind_flash_layer(const WeightTable& wt, const ModelGeometry& g, int64_t l, FlashLayer& L, std::string& err) {
    L = FlashLayer{};
    L.layer = l;
    L.qsa = is_qsa_layer(g, l);
    bool ok = true;
    for_each_flash_tensor(L, L.qsa, [&](const char* suffix, const WeightRef*& slot) {
        slot = wt.find(block_name(l, suffix));
        if (slot == nullptr && ok) {
            err = block_name(l, suffix) + " is missing";
            ok = false;
        }
    });
    L.cvec = wt.find(block_name(l, "cvec"));
    return ok;
}

}   // namespace lamina::core
