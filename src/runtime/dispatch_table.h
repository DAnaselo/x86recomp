#pragma once
// Compact indirect-call lookup table for lifted guest code (§7).
//
// Instead of storing one 8-byte function pointer per byte of .text (~75 MiB
// for a 10 MB executable), 16-byte-aligned entries (the common case, >90% of
// MSVC functions) go into a dense aligned array (~4.7 MiB) and unaligned
// entries go into a compact power-of-2 open-addressed hash table (~256 KiB).
// Lookups never round down and return nullptr for every non-entry offset.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "runtime/lifted.h"

namespace recomp {

struct CompactCodeRange {
  uint64_t lo = 0;
  uint64_t size = 0;
  std::vector<GuestFn> aligned;  // indexed by off >> 4 when (off & 15) == 0

  struct UnalignedSlot {
    uint64_t off = UINT64_MAX;
    GuestFn fn = nullptr;
  };
  std::vector<UnalignedSlot> unaligned;
  uint64_t unaligned_mask = 0;

  void Build(uint64_t base_va, uint64_t text_size, const LiftedFn* fns, uint32_t count) {
    lo = base_va;
    size = text_size;
    aligned.assign((size + 15u) >> 4, nullptr);
    unaligned.clear();
    unaligned_mask = 0;
    if (!size || !fns || !count) return;

    // Count unaligned entries inside [lo, lo + size) first so the open-addressed
    // table is sized once at <= 50% load factor.
    size_t unaligned_count = 0;
    for (uint32_t i = 0; i < count; i++) {
      const uint64_t off = fns[i].va - lo;
      if (off >= size) continue;
      if ((off & 15u) == 0) {
        aligned[off >> 4] = fns[i].fn;
      } else if (fns[i].fn) {
        unaligned_count++;
      }
    }
    if (unaligned_count == 0) return;

    size_t cap = 16;
    while (cap < unaligned_count * 2) cap <<= 1;
    unaligned.assign(cap, UnalignedSlot{});
    unaligned_mask = cap - 1;

    for (uint32_t i = 0; i < count; i++) {
      const uint64_t off = fns[i].va - lo;
      if (off >= size || (off & 15u) == 0 || !fns[i].fn) continue;
      uint64_t slot = HashOffset(off) & unaligned_mask;
      for (;;) {
        if (unaligned[slot].off == UINT64_MAX || unaligned[slot].off == off) {
          unaligned[slot] = UnalignedSlot{off, fns[i].fn};
          break;
        }
        slot = (slot + 1) & unaligned_mask;
      }
    }
  }

  GuestFn LookupOffset(uint64_t off) const {
    if (off >= size) return nullptr;
    if ((off & 15u) == 0) return aligned[off >> 4];
    if (unaligned.empty()) return nullptr;
    uint64_t slot = HashOffset(off) & unaligned_mask;
    for (;;) {
      const UnalignedSlot& e = unaligned[slot];
      if (e.off == off) return e.fn;
      if (e.off == UINT64_MAX) return nullptr;
      slot = (slot + 1) & unaligned_mask;
    }
  }

  GuestFn LookupVa(uint64_t va) const {
    const uint64_t off = va - lo;
    return off < size ? LookupOffset(off) : nullptr;
  }

  size_t PayloadBytes() const {
    return aligned.size() * sizeof(GuestFn) + unaligned.size() * sizeof(UnalignedSlot);
  }

 private:
  static uint64_t HashOffset(uint64_t off) {
    uint64_t x = off * 0x9E3779B97F4A7C15ull;
    return x ^ (x >> 32);
  }
};

}  // namespace recomp
