#include <cstdint>
#include <cstdio>
#include <vector>

#include "runtime/dispatch_table.h"

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
      g_fail++;                                                            \
    }                                                                      \
  } while (0)

void TestExhaustiveEquivalence() {
  constexpr uint64_t kBase = 0x00401000ull;
  constexpr uint64_t kSize = 0x10000ull;  // 64 KiB section
  std::vector<recomp::LiftedFn> fns;
  std::vector<recomp::GuestFn> ref(kSize, nullptr);

  // Mix of 16-byte aligned, unaligned, null holes, first byte, last byte, and out-of-range entries.
  for (uint64_t off = 0; off < kSize; off += 16) {
    if ((off / 16) % 3 == 0) {
      auto fn = reinterpret_cast<recomp::GuestFn>(uintptr_t(0x100000 + off));
      fns.push_back({kBase + off, fn});
      ref[off] = fn;
    }
  }
  for (uint64_t off : {1ull, 3ull, 7ull, 15ull, 17ull, 0x1234ull + 5, kSize - 1, kSize - 3}) {
    auto fn = reinterpret_cast<recomp::GuestFn>(uintptr_t(0x200000 + off));
    fns.push_back({kBase + off, fn});
    ref[off] = fn;
  }
  // Out-of-range entries (must be ignored safely)
  fns.push_back({kBase - 16, reinterpret_cast<recomp::GuestFn>(uintptr_t(0x300000))});
  fns.push_back({kBase + kSize, reinterpret_cast<recomp::GuestFn>(uintptr_t(0x300010))});

  recomp::CompactCodeRange range;
  range.Build(kBase, kSize, fns.data(), uint32_t(fns.size()));

  for (uint64_t off = 0; off < kSize; off++) {
    CHECK(range.LookupOffset(off) == ref[off], "LookupOffset mismatch");
    CHECK(range.LookupVa(kBase + off) == ref[off], "LookupVa mismatch");
  }
  CHECK(range.LookupVa(kBase - 1) == nullptr, "Before base must return nullptr");
  CHECK(range.LookupVa(kBase + kSize) == nullptr, "At end must return nullptr");
  CHECK(range.LookupOffset(kSize) == nullptr, "Out-of-range offset must return nullptr");
  CHECK(range.PayloadBytes() < kSize * sizeof(recomp::GuestFn) / 4,
        "Compact table should use much less memory than 1-ptr-per-byte");
}

void TestAlignedOnlyNoUnaligned() {
  constexpr uint64_t kBase = 0x10001000ull;  // arbitrary DLL base
  constexpr uint64_t kSize = 0x4000ull;
  recomp::LiftedFn fns[] = {
      {kBase + 0x00, reinterpret_cast<recomp::GuestFn>(uintptr_t(0x400000))},
      {kBase + 0x40, reinterpret_cast<recomp::GuestFn>(uintptr_t(0x400040))},
  };
  recomp::CompactCodeRange range;
  range.Build(kBase, kSize, fns, 2);
  CHECK(range.LookupVa(kBase) == fns[0].fn, "DLL base entry");
  CHECK(range.LookupVa(kBase + 1) == nullptr, "Must never round down");
  CHECK(range.LookupVa(kBase + 0x40) == fns[1].fn, "DLL offset 0x40");
  CHECK(range.LookupVa(kBase + 0x45) == nullptr, "Must never round down 0x45");
}

}  // namespace

int main() {
  TestExhaustiveEquivalence();
  TestAlignedOnlyNoUnaligned();
  if (g_fail) return 1;
  std::printf("ok\n");
  return 0;
}
