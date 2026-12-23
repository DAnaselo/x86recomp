// The port's overlay (SetPresentOverlay) is asked by one thread only, the
// one that uploads its pixels: they are valid until the next call, so a call
// from the thread that presents would free them under it. Empty frames
// (a clear and a Present, what a loading screen may send) and frames drawn
// into, while an overlay has something to show.
//
//   metal_overlay_thread_test   (skipped, exit 77, without a Metal device
//                                or a window)

#include <SDL3/SDL.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>

#include "runtime/achievements.h"
#include "runtime/gfx/device.h"

namespace {

using namespace recomp::gfx;

constexpr int kW = 64, kH = 64;
std::thread::id g_presenting;
std::atomic<int> g_calls{0}, g_here{0}, g_at_once{0}, g_inside{0};

bool Overlay(int, int, float, bool, recomp::PresentOverlayBitmap* out) {
  static const uint8_t pixels[4 * 4 * 4] = {};
  if (g_inside.fetch_add(1) != 0) g_at_once++;
  g_calls++;
  if (std::this_thread::get_id() == g_presenting) g_here++;
  *out = {pixels, 4, 4, 0, 0, 1};
  g_inside--;
  return true;
}

}  // namespace

int main() {
  SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::printf("no video: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  SDL_Window* win = SDL_CreateWindow("metal_overlay_thread_test", kW, kH, SDL_WINDOW_HIDDEN | SDL_WINDOW_METAL);
  if (!win) {
    std::printf("no window: skipped (%s)\n", SDL_GetError());
    return 77;
  }
  {
    std::unique_ptr<Device> d = CreateMetalDevice(win);
    if (!d) {
      std::printf("no Metal device: skipped\n");
      return 77;
    }
    d->ResetSwapChain(kW, kH, false);
    g_presenting = std::this_thread::get_id();
    recomp::SetPresentOverlay(Overlay);
    const TextureId rt = d->CreateTexture(kW, kH, 1, Format::A8R8G8B8, true);
    for (int frame = 0; frame < 30; frame++) {
      d->Clear(0, nullptr, 1, 0xFF000000, 1.0f, 0);
      if (frame >= 20) d->StretchRect({rt, 0}, {0, 0, kW, kH}, {0, 0}, {0, 0, kW, kH}, false);
      d->Present();
    }
    recomp::SetPresentOverlay(nullptr);
    d->DestroyTexture(rt);
  }
  SDL_DestroyWindow(win);
  SDL_Quit();
  std::printf("%d calls, %d of them on the presenting thread, %d while another was under way\n", g_calls.load(),
              g_here.load(), g_at_once.load());
  if (g_here || g_at_once) {
    std::printf("FAIL: the overlay asked by the presenting thread as well\n");
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
