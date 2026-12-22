// src/core/warm_up.cu - see include/lamina/core/warm_up.hpp: the GPUs kept running from a request's start after a
// pause.
#include "lamina/core/warm_up.hpp"

#include "lamina/core/cuda_host.hpp"
#include "lamina/core/run_owned.hpp"

#include <exception>

namespace lamina::core {
namespace {

/// A card kept running for `ns` (one warp spinning on the global timer), or until *stop (mapped host memory) is set:
/// its driver sees it busy and brings its clocks up
__global__ void k_keep(unsigned long long ns, const volatile int* stop) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        __nanosleep(200);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns && *stop == 0);
}

constexpr unsigned long long kSetupNs = 1000;   // init's launch: the kernel's first-launch setup done at the start

}   // namespace

void WarmUp::init(const std::vector<int>& devices, int ms) {
    if (ms <= 0 || devices.empty()) return;
    ms_ = ms;
    devs_ = devices;
    st_.assign(devs_.size(), nullptr);
    flag_d_.assign(devs_.size(), nullptr);
    for (size_t i = 0; i < devs_.size(); ++i) {
        const OnDevice on(devs_[i]);
        int lo = 0, hi = 0;
        LAMINA_CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        st_[i] = stream_new(cudaStreamNonBlocking, lo);
        if (i == 0) flag_ = hmapped<int>(1, &flag_d_[0]);
        else LAMINA_CK(cudaHostGetDevicePointer((void**) &flag_d_[i], flag_, 0));
        k_keep<<<1, 32, 0, st_[i]>>>(kSetupNs, flag_d_[i]);
    }
}

void WarmUp::begin() {
    if (!on() || (served_ && ms_since(last_end_) < kPauseMs)) return;   // back to back: at speed already
    until_ = Clock::now() + std::chrono::milliseconds(ms_);
    launch();
}

void WarmUp::end() {
    last_end_ = Clock::now();
    served_ = true;
}

void WarmUp::launch() {
    const double ns = std::chrono::duration<double, std::nano>(until_ - Clock::now()).count();
    if (ns <= 0) return;
    *static_cast<volatile int*>(flag_) = 0;
    for (size_t i = 0; i < devs_.size(); ++i) {
        const OnDevice on(devs_[i]);
        k_keep<<<1, 32, 0, st_[i]>>>((unsigned long long) ns, flag_d_[i]);
    }
}

WarmUp::Pause::Pause(WarmUp* w) : w_(w != nullptr && w->on() ? w : nullptr) {
    if (w_ != nullptr && w_->paused_++ == 0) *static_cast<volatile int*>(w_->flag_) = 1;
}

WarmUp::Pause::~Pause() {
    if (w_ == nullptr || --w_->paused_ > 0 || std::uncaught_exceptions() > 0) return;
    if (Clock::now() >= w_->until_) return;
    for (size_t i = 0; i < w_->st_.size(); ++i) {   // the stopped kernels through first
        const OnDevice on(w_->devs_[i]);
        (void) cudaStreamSynchronize(w_->st_[i]);
    }
    w_->launch();
}

}   // namespace lamina::core
