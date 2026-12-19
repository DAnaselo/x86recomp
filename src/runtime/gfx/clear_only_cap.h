#pragma once
// Caps redundant consecutive unchanged clear-only Present submissions (zero
// draws, zero uploads, unchanged backbuffer dimensions & clear color, no
// active overlay). Tight loading/transition loops can otherwise submit tens
// of thousands of identical empty frames per second; letting the first two
// frames render populates both swapchain buffers, and subsequent unchanged
// clear-only frames skip redundant GPU submission and pace to ~60 Hz while
// immediately resuming on any draw, clear-color fade, resize, or overlay.

#include <cstdint>

namespace recomp::gfx {

struct ClearOnlyCap {
  static constexpr uint64_t kIntervalNs = 16'666'667ull;  // ~60 Hz cadence
  static constexpr uint32_t kWarmupFrames = 2;            // populate front & back buffers

  struct Signature {
    int w = 0;
    int h = 0;
    uint32_t clear_flags = 0;
    uint32_t clear_argb = 0;
    bool operator==(const Signature& o) const {
      return w == o.w && h == o.h && clear_flags == o.clear_flags && clear_argb == o.clear_argb;
    }
  };

  struct Decision {
    bool skip_gpu = false;
    uint64_t sleep_ns = 0;
  };

  Signature last_{};
  uint32_t streak_ = 0;
  uint64_t last_step_ns_ = 0;

  void Reset() {
    streak_ = 0;
    last_step_ns_ = 0;
  }

  Decision Evaluate(bool enabled, bool is_clear_only, const Signature& sig, uint64_t now_ns) {
    if (!enabled || !is_clear_only || sig.w <= 0 || sig.h <= 0) {
      Reset();
      return {};
    }
    if (streak_ > 0 && sig == last_) {
      streak_++;
    } else {
      last_ = sig;
      streak_ = 1;
      last_step_ns_ = now_ns;
      return {};
    }
    if (streak_ <= kWarmupFrames) {
      last_step_ns_ = now_ns;
      return {};
    }
    Decision d;
    d.skip_gpu = true;
    const uint64_t elapsed = now_ns >= last_step_ns_ ? (now_ns - last_step_ns_) : 0;
    if (elapsed < kIntervalNs) {
      d.sleep_ns = kIntervalNs - elapsed;
      last_step_ns_ += kIntervalNs;
    } else {
      last_step_ns_ = now_ns;
    }
    return d;
  }
};

}  // namespace recomp::gfx
