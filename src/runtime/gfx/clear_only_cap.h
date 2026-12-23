#pragma once
// Paces redundant consecutive unchanged clear-only Present submissions (zero
// draws, zero uploads, unchanged backbuffer dimensions & clear color) to
// ~60 Hz: tight loading/transition loops can otherwise submit tens of
// thousands of identical empty frames per second. Every frame is still
// submitted and shown, so what else is on the screen (an overlay, a window
// just uncovered or resized, the gamma ramp) does not wait for the loop to
// end. A draw, a clear-color fade or a resize is not held up.

#include <cstdint>

namespace recomp::gfx {

struct ClearOnlyCap {
  static constexpr uint64_t kIntervalNs = 16'666'667ull;  // ~60 Hz cadence
  static constexpr uint32_t kWarmupFrames = 2;            // identical frames not paced yet

  struct Signature {
    int w = 0;
    int h = 0;
    uint32_t clear_flags = 0;
    uint32_t clear_argb = 0;
    bool operator==(const Signature& o) const {
      return w == o.w && h == o.h && clear_flags == o.clear_flags && clear_argb == o.clear_argb;
    }
  };

  Signature last_{};
  uint32_t streak_ = 0;
  uint64_t last_step_ns_ = 0;

  void Reset() {
    streak_ = 0;
    last_step_ns_ = 0;
  }

  // How long to sleep after this frame, in ns (0: not at all).
  uint64_t Evaluate(bool enabled, bool is_clear_only, const Signature& sig, uint64_t now_ns) {
    if (!enabled || !is_clear_only || sig.w <= 0 || sig.h <= 0) {
      Reset();
      return 0;
    }
    if (streak_ > 0 && sig == last_) {
      streak_++;
    } else {
      last_ = sig;
      streak_ = 1;
      last_step_ns_ = now_ns;
      return 0;
    }
    if (streak_ <= kWarmupFrames) {
      last_step_ns_ = now_ns;
      return 0;
    }
    const uint64_t elapsed = now_ns >= last_step_ns_ ? (now_ns - last_step_ns_) : 0;
    if (elapsed < kIntervalNs) {
      last_step_ns_ += kIntervalNs;
      return kIntervalNs - elapsed;
    }
    last_step_ns_ = now_ns;
    return 0;
  }
};

}  // namespace recomp::gfx
