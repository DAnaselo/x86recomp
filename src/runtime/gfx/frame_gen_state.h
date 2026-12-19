#pragma once
// State tracking for MetalFX Frame Interpolation history validity and
// interpolator cache keys.
//
// 1. History validity: Apple requires `shouldResetHistory = YES` whenever the
//    previous color texture is not the exact frame that was last encoded into
//    the interpolator (e.g., after a camera cut, a skipped/missing drawable,
//    or recreating the interpolator). We keep `pending_reset` latched until an
//    interpolation encode actually occurs AND verify that the serial stored in
//    `prev_color` equals the serial last passed as `color` to the interpolator.
// 2. Cache key: When coupled scaler creation fails and standalone creation
//    succeeds, caching the *requested* scaler pointer alongside dimensions
//    prevents recreating the interpolator on every subsequent frame.

#include <cstddef>
#include <cstdint>

namespace recomp::gfx {

struct FrameGenHistoryState {
  bool pending_reset = true;
  uint64_t last_encoded_serial = 0;  // serial of colorTexture on last actual encode
  uint64_t prev_texture_serial = 0;  // serial currently stored in prevColorTexture

  void OnRecreateOrResize() {
    pending_reset = true;
    last_encoded_serial = 0;
    prev_texture_serial = 0;
  }

  void OnSkippedEncode() { pending_reset = true; }

  // Called right before encoding an interpolated frame. Returns the value to
  // pass to `MTLFXFrameInterpolator.shouldResetHistory`.
  bool ShouldResetForEncode(bool frame_cut_reset) const {
    if (frame_cut_reset || pending_reset) return true;
    if (last_encoded_serial == 0 || prev_texture_serial == 0) return true;
    return prev_texture_serial != last_encoded_serial;
  }

  // Called only after `[fi encodeToCommandBuffer:...]` actually ran for `serial`.
  void NoteEncoded(uint64_t serial) {
    pending_reset = false;
    last_encoded_serial = serial;
  }

  // Called when `fg_scene_` (holding `serial`) is copied into `fg_prev_scene_`.
  void NoteHistoryCopied(uint64_t serial) { prev_texture_serial = serial; }
};

struct FrameGenCacheKey {
  size_t in_w = 0;
  size_t in_h = 0;
  size_t out_w = 0;
  size_t out_h = 0;
  const void* requested_scaler = nullptr;

  bool operator==(const FrameGenCacheKey& o) const {
    return in_w == o.in_w && in_h == o.in_h && out_w == o.out_w && out_h == o.out_h &&
           requested_scaler == o.requested_scaler;
  }
  bool operator!=(const FrameGenCacheKey& o) const { return !(*this == o); }
};

}  // namespace recomp::gfx
