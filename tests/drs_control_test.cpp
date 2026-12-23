#include <cmath>
#include <cstdio>
#include <vector>

#include "runtime/gfx/clear_only_cap.h"
#include "runtime/gfx/drs_control.h"
#include "runtime/gfx/frame_gen_state.h"
#include "runtime/gfx/shader_jobs.h"

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
      g_fail++;                                                            \
    }                                                                      \
  } while (0)

void TestAllFourCaps() {
  // 100% cap -> multiple tiers ending at exact 1.00
  auto t100 = recomp::gfx::BuildDrsTiers(0.50f, 1.00f);
  CHECK(t100.size() >= 4, "100% cap should have multiple tiers");
  CHECK(std::fabs(t100.front() - 0.50f) < 1e-4f, "100% min tier should be 0.50");
  CHECK(std::fabs(t100.back() - 1.00f) < 1e-4f, "100% max tier should be exact 1.00");

  // 67% cap -> includes exact 0.67 at top and lower tiers below it
  auto t67 = recomp::gfx::BuildDrsTiers(0.50f, 0.67f);
  CHECK(t67.size() >= 2, "67% cap should have at least 2 tiers");
  CHECK(std::fabs(t67.back() - 0.67f) < 1e-4f, "67% max tier must be exact 0.67");

  // 58% cap -> includes exact 0.58 and 0.50
  auto t58 = recomp::gfx::BuildDrsTiers(0.50f, 0.58f);
  CHECK(t58.size() == 2, "58% cap with 0.50 min should have 2 tiers (0.50, 0.58)");
  CHECK(std::fabs(t58.front() - 0.50f) < 1e-4f && std::fabs(t58.back() - 0.58f) < 1e-4f,
        "58% tiers should be {0.50, 0.58}");

  // 50% cap -> fixed scale (1 tier), no stepping
  auto t50 = recomp::gfx::BuildDrsTiers(0.50f, 0.50f);
  CHECK(t50.size() == 1 && std::fabs(t50[0] - 0.50f) < 1e-4f,
        "50% cap at 0.50 hardware floor must report fixed single tier");
}

void TestSerialGatingOverloadAndRecovery() {
  recomp::gfx::DrsController c;
  c.Configure(0.50f, 0.67f, 0.67f);
  float scale = 0.67f;

  // Repeated same serial must be ignored even under overload
  for (int i = 0; i < 30; i++) {
    CHECK(!c.Step(1, 25.0, 60, &scale), "Repeated serial must never advance DRS");
  }
  // Invalid/zero GPU durations must be ignored
  CHECK(!c.Step(2, 0.0, 60, &scale), "Zero GPU time must be ignored");
  CHECK(!c.Step(3, 999.0, 60, &scale), "Out-of-range GPU time must be ignored");

  // Sustained GPU overload across distinct serials -> steps down from 0.67
  bool stepped_down = false;
  uint64_t serial = 10;
  for (int i = 0; i < 20; i++) {
    if (c.Step(++serial, 18.0, 60, &scale)) {
      stepped_down = true;
      break;
    }
  }
  CHECK(stepped_down && scale < 0.67f, "Sustained GPU overload should step down below 0.67");

  // Sustained low GPU load -> recovers all the way back to exact 0.67
  bool recovered = false;
  for (int i = 0; i < 120; i++) {
    if (c.Step(++serial, 5.0, 60, &scale)) {
      if (std::fabs(scale - 0.67f) < 1e-4f) {
        recovered = true;
        break;
      }
    }
  }
  CHECK(recovered, "DRS must recover all the way back to exact 0.67 cap");
}

void TestAsyncDrsCommitAndCooldown() {
  recomp::gfx::DrsController c;
  c.Configure(0.33f, 0.58f, 0.58f);
  int next_tier = -1;
  float scale = 0.58f;
  uint64_t serial = 100;
  bool suggested = false;
  for (int i = 0; i < 20; i++) {
    if (c.SuggestStep(++serial, 15.0, 120, &next_tier, &scale)) {
      suggested = true;
      break;
    }
  }
  CHECK(suggested && next_tier == c.cur_tier - 1, "SuggestStep proposes lower tier without mutating cur_tier");
  const int before_commit = c.cur_tier;
  CHECK(before_commit == int(c.tiers.size()) - 1, "SuggestStep must not mutate cur_tier before CommitTier");

  // Commit at serial 150 with 12-frame cooldown; older serials (<=150) must be ignored.
  c.CommitTier(next_tier, 150, 12);
  CHECK(c.cur_tier == next_tier, "CommitTier advances cur_tier");
  for (uint64_t s = 120; s <= 150; s++) {
    CHECK(!c.SuggestStep(s, 25.0, 120, &next_tier, &scale), "Older-generation serials must be ignored after CommitTier");
  }
  // During the 12-frame cooldown, fresh samples warm EMA without triggering another step.
  for (uint64_t s = 151; s <= 162; s++) {
    CHECK(!c.SuggestStep(s, 25.0, 120, &next_tier, &scale), "Cooldown must suppress immediate re-stepping");
  }
}

void TestClearOnlyCap() {
  recomp::gfx::ClearOnlyCap cap;
  const recomp::gfx::ClearOnlyCap::Signature black{1920, 1080, 1, 0xFF000000u};
  const recomp::gfx::ClearOnlyCap::Signature fade{1920, 1080, 1, 0xFF101010u};
  uint64_t t = 1'000'000'000ull;

  // The first 2 identical clear-only frames are not held up.
  CHECK(cap.Evaluate(true, true, black, t) == 0, "First clear-only frame is not paced");
  CHECK(cap.Evaluate(true, true, black, t + 100'000ull) == 0, "Nor is the second");

  // From the 3rd on they pace to ~60 Hz, the time between them counted.
  CHECK(cap.Evaluate(true, true, black, t + 500'000ull) > 15'000'000ull, "3rd identical clear-only frame paces");
  uint64_t now = t + 500'000ull + 16'266'667ull;  // (as if it had slept)
  for (int i = 0; i < 60; i++) now += cap.Evaluate(true, true, black, now) + 1'000'000ull;
  CHECK(now - t > 990'000'000ull && now - t < 1'050'000'000ull, "60 of them take a second, also with work between them");
  CHECK(cap.Evaluate(true, true, black, now + 20'000'000ull) == 0, "One already late is not held up");

  // Clear-color change (fade) is not held up.
  CHECK(cap.Evaluate(true, true, fade, now + 21'000'000ull) == 0, "Clear-color fade must not wait");

  // Drawing a frame resets streak.
  CHECK(cap.Evaluate(true, false, black, now + 22'000'000ull) == 0 && cap.streak_ == 0,
        "Non-clear frame resets clear-only streak");
  for (int i = 0; i < 4; i++)
    CHECK(cap.Evaluate(false, true, black, now + 23'000'000ull) == 0, "Off, nothing is held up");
}

void TestFrameGenHistoryAndCacheKey() {
  recomp::gfx::FrameGenHistoryState h;
  // First encode after creation always resets history.
  CHECK(h.ShouldResetForEncode(false), "Initial encode must reset history");
  h.NoteEncoded(10);
  h.NoteHistoryCopied(10);

  // Normal consecutive frame 11: prev texture holds 10 == last encoded 10 -> keep history.
  CHECK(!h.ShouldResetForEncode(false), "Consecutive frame with matching prev serial keeps history");
  h.NoteEncoded(11);
  h.NoteHistoryCopied(11);

  // Frame 12 skipped (camera cut or missing drawable), but frame 12 still copied into prev texture.
  h.OnSkippedEncode();
  h.NoteHistoryCopied(12);

  // Frame 13 arrives without cut flag: prev texture has 12 != last encoded 11 -> MUST reset history!
  CHECK(h.ShouldResetForEncode(false), "Frame after skipped encode/cut must reset history");
  h.NoteEncoded(13);
  h.NoteHistoryCopied(13);
  CHECK(!h.ShouldResetForEncode(false), "Subsequent normal frame keeps history again");

  // Recreating interpolator latches reset again.
  h.OnRecreateOrResize();
  CHECK(h.ShouldResetForEncode(false), "Recreate/resize must latch history reset");

  // Cache key matches requested scaler pointer even after fallback to standalone.
  int dummy_scaler = 0;
  recomp::gfx::FrameGenCacheKey k1{1286, 724, 1920, 1080, &dummy_scaler};
  recomp::gfx::FrameGenCacheKey k2{1286, 724, 1920, 1080, &dummy_scaler};
  recomp::gfx::FrameGenCacheKey k3{1114, 626, 1920, 1080, &dummy_scaler};
  CHECK(k1 == k2 && k1 != k3, "FrameGenCacheKey matches identical requested scaler+dims and detects resizes");
}

void TestOnceJobsTryGetReady() {
  recomp::gfx::OnceJobs<uint64_t, int> jobs;
  jobs.Add(42, [](bool) { return 777; });
  CHECK(jobs.TryGetReady(42) == nullptr, "Idle job must not be reported ready");
  jobs.Prefetch(42, [](std::function<void()> fn) { fn(); });
  auto ready = jobs.TryGetReady(42);
  CHECK(ready != nullptr && *ready == 777, "Completed job must be returned immediately by TryGetReady");
}

}  // namespace

int main() {
  TestAllFourCaps();
  TestSerialGatingOverloadAndRecovery();
  TestAsyncDrsCommitAndCooldown();
  TestClearOnlyCap();
  TestFrameGenHistoryAndCacheKey();
  TestOnceJobsTryGetReady();
  if (g_fail) return 1;
  std::printf("ok\n");
  return 0;
}
