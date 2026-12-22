// include/lamina/core/warm_up.hpp - a request after a pause keeps the GPUs running from its start (--warm-ms), so the
// driver brings their clocks up beside its first work.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <vector>

namespace lamina::core {

/// A request that comes kPauseMs or more after the last one's end (the first one too) runs a one-warp kernel on each
/// GPU for `ms` from its start, on a stream of the lowest priority (made at init: a request does not pay for it).
/// The driver sees a pending kernel as full use and raises the card's clocks; a card that works only a part of each
/// token (a tier's shares, a layer split's part) otherwise stays at the clocks the pause left it, an RTX 3090 often at
/// half its memory clock for a whole answer.  A device-wide wait (cudaDeviceSynchronize, cudaFree, cudaFreeHost,
/// cudaHostRegister) would wait for the kernel's rest: such a call runs under a Pause, which stops the kernels (a flag
/// in mapped host memory) and starts them again for the warm-up's rest.  A kernel's first launch (lazy loading) still
/// waits for it.
class WarmUp {
public:
    static constexpr int kDefaultMs = 500;
    /// A pause this long since the last request's end lets the cards' clocks drop: the next request is warmed
    static constexpr double kPauseMs = 1000.0;

    /// The streams and the flag on `devices` (CUDA ordinals), `ms` a warm-up (0 or no device: off)
    void init(const std::vector<int>& devices, int ms);
    bool on() const { return !st_.empty(); }
    /// A request starts: after a pause the kernels launched, returning at once
    void begin();
    /// A request ended: the next one's pause counts from now
    void end();

    /// The warm-up stopped while one lives (null: none), started again for its rest after the last
    class Pause {
    public:
        explicit Pause(WarmUp* w);
        ~Pause();
        Pause(const Pause&) = delete;
        Pause& operator=(const Pause&) = delete;

    private:
        WarmUp* w_;
    };

private:
    using Clock = std::chrono::steady_clock;
    /// the kernels launched for the warm-up's rest (none once it has passed)
    void launch();
    int ms_ = 0;
    std::vector<int> devs_;
    std::vector<cudaStream_t> st_;
    std::vector<int*> flag_d_;   // the flag as each GPU reads it
    int* flag_ = nullptr;        // mapped host memory: nonzero stops the kernels
    int paused_ = 0;             // the Pauses alive
    Clock::time_point until_{}, last_end_{};
    bool served_ = false;
};

}   // namespace lamina::core
