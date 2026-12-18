#include <cstdint>
#include <cstdio>
#include <cstring>

#include "runtime/guest_alloc.h"
#include "runtime/guest_memory.h"

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
      g_fail++;                                                            \
    }                                                                      \
  } while (0)

void TestBatchedCommitPreservesDataAndZeroOnRecommit() {
  recomp::GuestMemory mem;
  CHECK(mem.Reserve(26), "Reserve 64 MiB arena");
  recomp::GuestAllocator alloc;
  alloc.Init(&mem, 0x00100000ull, 0x03F00000ull);

  constexpr uint64_t kPage = recomp::GuestMemory::kPageSize;
  const uint64_t base = alloc.Reserve(0, 1024 * kPage);  // 4 MiB
  CHECK(base != 0, "Reserve 4 MiB");

  // Commit pages [2, 4) and write sentinel bytes.
  CHECK(alloc.Commit(base + 2 * kPage, 2 * kPage, recomp::Prot::RW), "Commit middle 2 pages");
  std::memset(mem.ptr(base + 2 * kPage), 0xA5, 2 * kPage);

  // Batch commit [0, 8) spanning uncommitted + committed + uncommitted!
  CHECK(alloc.Commit(base, 8 * kPage, recomp::Prot::R), "Mixed batch commit");
  for (uint64_t i = 0; i < 8; i++) {
    CHECK(mem.IsCommitted(base + i * kPage), "All 8 pages should be committed");
    CHECK(mem.QueryProt(base + i * kPage) == recomp::Prot::R, "Prot should update to R");
  }
  // Middle pages must preserve 0xA5; fresh pages must be zero.
  CHECK(mem.ptr(base + 2 * kPage)[0] == 0xA5 && mem.ptr(base + 3 * kPage)[kPage - 1] == 0xA5,
        "Already-committed pages must survive batched MEM_COMMIT");
  CHECK(mem.ptr(base)[0] == 0 && mem.ptr(base + 7 * kPage)[0] == 0,
        "Freshly committed pages must be zero");

  // Restore RW, write sentinels on shared host-page neighbors, decommit subset with zero=true.
  CHECK(alloc.Commit(base, 8 * kPage, recomp::Prot::RW), "Restore RW");
  std::memset(mem.ptr(base), 0x5A, 8 * kPage);
  // Decommit [1, 3) (inside first 16 KiB host page, leaving page 0 and page 3 live!)
  CHECK(alloc.Decommit(base + 1 * kPage, 2 * kPage), "Decommit shared host-page subset");
  CHECK(mem.IsCommitted(base) && mem.ptr(base)[0] == 0x5A, "Neighbor page 0 must survive");
  CHECK(mem.IsCommitted(base + 3 * kPage) && mem.ptr(base + 3 * kPage)[0] == 0x5A,
        "Neighbor page 3 must survive");
  // Recommit [1, 3) -> must read back zero!
  CHECK(alloc.Commit(base + 1 * kPage, 2 * kPage, recomp::Prot::RW), "Recommit shared subset");
  CHECK(mem.ptr(base + 1 * kPage)[0] == 0 && mem.ptr(base + 2 * kPage)[kPage - 1] == 0,
        "Recommitted pages inside shared host page must be zero");

  // Full release (coalesced mmap across many host pages) + re-reserve & commit -> zero.
  CHECK(alloc.Release(base), "Release 4 MiB");
  const uint64_t base2 = alloc.Reserve(base, 1024 * kPage);
  CHECK(base2 == base, "Re-reserve same base");
  CHECK(alloc.Commit(base2, 1024 * kPage, recomp::Prot::RW), "Batch commit 4 MiB");
  CHECK(mem.ptr(base2)[0] == 0 && mem.ptr(base2 + 1023 * kPage)[kPage - 1] == 0,
        "Full recommit must be zero");
}

}  // namespace

int main() {
  TestBatchedCommitPreservesDataAndZeroOnRecommit();
  if (g_fail) return 1;
  std::printf("ok\n");
  return 0;
}
