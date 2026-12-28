#ifndef BLINK_LIVE_H_
#define BLINK_LIVE_H_
#include <stdbool.h>
#include <stddef.h>

#include "blink/machine.h"

// Live shared memory (walios): the pages of a shared map are in a memory outside this process's
// own, one for all processes, so a store in one is there for the others at once. See live.c.

#define LIVE_EXISTING 16  // LiveSegment(): only if other maps of the file are live

u32 LiveSegment(int, i64, i64, int);
u8 *ResolveLive(struct Machine *, i64, bool, u32 *);
u64 LiveEntry(struct Machine *, u64);
void LiveIn(void *, u32, size_t);
void LiveOut(struct Machine *, u32, const void *, size_t);
void LiveMove(struct Machine *, u8 *, u32, const u8 *, u32, size_t);
bool LiveCas(struct Machine *, u32, const void *, const void *, size_t);
int LiveWait(u32, u32, i64);
int LiveNotify(u32, u32);
u8 *LiveCode(struct Machine *, u64, i64);
void *LiveBounce(struct Machine *, u32, size_t, bool);
bool LiveRegister(struct Machine *, u32, void *, size_t);
void LiveCommit(struct Machine *, size_t);
void LiveUnmap(u64, i64);
bool LiveUnmapped(void);
void LiveDrop(void);
void LiveDropAll(void);
void LiveDropOne(u64, i64);
void LiveSync(u64, i64);
void LiveLock(P, size_t);
void LiveCommitLocked(struct Machine *);

// after LookupAddress2() returned NULL: the place in the shared memory if it was a live page
static inline u32 TakeLive(struct Machine *m) {
  u32 a = m->liveaddr;
  m->liveaddr = 0;
  return a;
}

// the host address, or NULL and *live, or NULL and 0 (a fault)
static inline u8 *LookupLive(struct Machine *m, i64 v, u64 mask, u64 need,
                             u32 *live) {
  u8 *p = LookupAddress2(m, v, mask, need);
  *live = p ? 0 : TakeLive(m);
  return p;
}

// where [v, v + n) is if the thread remembers that page as a live one that allows `need`, else 0
static inline u32 LiveHit(struct Machine *m, i64 v, size_t n, u64 need) {
  struct MachineTlb *t = m->tlb + ((v >> 12) & (BLINK_TLB_ENTRIES - 1));
  need |= PAGE_V | PAGE_SHM | PAGE_U;
  if (t->page != (v & -4096) || (t->entry & need) != need || (v & 4095) + n > 4096 ||
      atomic_load_explicit(&m->invalidated, memory_order_acquire)) {
    return 0;
  }
  return (t->entry & PAGE_TA) | (v & 4095);
}

#endif /* BLINK_LIVE_H_ */
