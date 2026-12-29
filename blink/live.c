// Live shared memory (walios).
//
// A process in walios is a wasm program with a memory of its own, so a MAP_SHARED map used to be a
// copy, merged with the file at some system calls: no use to processes that wait for each other in
// shared memory. The kernel now keeps the pages of such maps in one more memory, which every worker
// reaches through a small wasm module ("walishm": loads, stores, compare and swap, wait, wake).
//
// A page table entry with PAGE_SHM says which page of which segment it is (14 and 22 bits, in
// PAGE_TA); it never changes, so a fork child's tables are right as they are. FindPageTableEntry()
// puts the page's place in the shared memory in the TLB's copy of the entry instead. There is no
// host pointer to such a page: LookupAddress2() returns NULL and leaves the place in m->liveaddr,
// and code that does not ask for it (TakeLive) sees a fault. Instructions work on the stash (as for
// a page-crossing access), system calls on a copy (LiveBounce).
//
// The kernel says which maps are live (LiveSegment). Elsewhere than in walios none is.
#include "blink/live.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#include "blink/assert.h"
#include "blink/atomic.h"
#include "blink/blockcache.h"
#include "blink/endian.h"
#include "blink/likely.h"
#include "blink/log.h"
#include "blink/macros.h"
#include "blink/rde.h"
#include "blink/thread.h"
#include "blink/util.h"

#define LIVE_CACHE 1024
#define LIVE_IDX   22  // bits for the page's number in its segment

#ifdef __wasm__
#define IMPORT(M, N) __attribute__((import_module(M), import_name(N))) extern
IMPORT("walishm", "l1") u32 ShmL1(u32);
IMPORT("walishm", "l2") u32 ShmL2(u32);
IMPORT("walishm", "l4") u32 ShmL4(u32);
IMPORT("walishm", "l8") u64 ShmL8(u32);
IMPORT("walishm", "s1") void ShmS1(u32, u32);
IMPORT("walishm", "s2") void ShmS2(u32, u32);
IMPORT("walishm", "s4") void ShmS4(u32, u32);
IMPORT("walishm", "s8") void ShmS8(u32, u64);
IMPORT("walishm", "c1") u32 ShmC1(u32, u32, u32);
IMPORT("walishm", "c2") u32 ShmC2(u32, u32, u32);
IMPORT("walishm", "c4") u32 ShmC4(u32, u32, u32);
IMPORT("walishm", "c8") u64 ShmC8(u32, u64, u64);
IMPORT("walishm", "wait") int ShmWait(u32, u32, i64);
IMPORT("walishm", "wake") int ShmWake(u32, u32);
IMPORT("walishm", "get") void ShmGet(void *, u32, u32);
IMPORT("walishm", "put") void ShmPut(u32, const void *, u32);
// (imports of their own, not syscall(): see WaliMemfdCreate)
IMPORT("wali", "SYS_shm_live") i64 WaliShmLive(int, i64, i64, int);
IMPORT("wali", "SYS_shm_page") i64 WaliShmPage(u32, u32);
IMPORT("wali", "SYS_shm_drop") i64 WaliShmDrop(u32, i64);
IMPORT("wali", "SYS_shm_sync") i64 WaliShmSync(u32, i64, i64);
#else
static u32 ShmL1(u32 a) { Abort(); }
static u32 ShmL2(u32 a) { Abort(); }
static u32 ShmL4(u32 a) { Abort(); }
static u64 ShmL8(u32 a) { Abort(); }
static void ShmS1(u32 a, u32 x) { Abort(); }
static void ShmS2(u32 a, u32 x) { Abort(); }
static void ShmS4(u32 a, u32 x) { Abort(); }
static void ShmS8(u32 a, u64 x) { Abort(); }
static u32 ShmC1(u32 a, u32 x, u32 y) { Abort(); }
static u32 ShmC2(u32 a, u32 x, u32 y) { Abort(); }
static u32 ShmC4(u32 a, u32 x, u32 y) { Abort(); }
static u64 ShmC8(u32 a, u64 x, u64 y) { Abort(); }
static int ShmWait(u32 a, u32 x, i64 ns) { Abort(); }
static int ShmWake(u32 a, u32 n) { Abort(); }
static void ShmGet(void *p, u32 a, u32 n) { Abort(); }
static void ShmPut(u32 a, const void *p, u32 n) { Abort(); }
static i64 WaliShmLive(int fd, i64 off, i64 size, int prot) { return 0; }
static i64 WaliShmPage(u32 seg, u32 i) { return 0; }
static i64 WaliShmDrop(u32 seg, i64 n) { return 0; }
static i64 WaliShmSync(u32 seg, i64 i, i64 n) { return 0; }
#endif

struct LiveCache {
  u64 key;  // PAGE_TA of the entry
  u64 page;
};

static _Atomic(u32) g_livegen = 1;  // maps went: what threads remember of the pages' places is old
static bool g_live;                 // this process has or had live maps

// The segment the shared map of [off, off + size) of fd (-1: anonymous) is in, or 0.
u32 LiveSegment(int fd, i64 off, i64 size, int prot) {
  i64 seg;
  if ((off + size) >> 12 >= (i64)1 << LIVE_IDX) return 0;
  if ((seg = WaliShmLive(fd, off, size, prot)) <= 0) return 0;
  g_live = true;
  return seg;
}

// a page table entry as the TLB has it: with the page's place. 0 if there is no memory for it
u64 LiveEntry(struct Machine *m, u64 entry) {
  i64 page;
  u32 gen;
  struct LiveCache *c;
  u64 key = entry & PAGE_TA, id = key >> 12;
  gen = atomic_load_explicit(&g_livegen, memory_order_acquire);
  if (!m->livecache || m->livegen != gen) {
    if (!m->livecache &&
        !(m->livecache = (struct LiveCache *)malloc(LIVE_CACHE * sizeof(*c)))) {
      return 0;
    }
    memset(m->livecache, 0, LIVE_CACHE * sizeof(*c));
    m->livegen = gen;
  }
  c = m->livecache + ((id ^ id >> LIVE_IDX) & (LIVE_CACHE - 1));
  if (c->key != key) {
    page = WaliShmPage(id >> LIVE_IDX, id & (((u32)1 << LIVE_IDX) - 1));
    if (page <= 0) {
      errno = ENOMEM;
      return 0;
    }
    c->page = page << 12;
    c->key = key;
  }
  entry = (entry & ~(u64)(PAGE_TA | PAGE_RSRV)) | c->page;
  if (entry & PAGE_COW) entry &= ~(u64)PAGE_RW;  // see LivePrivate()
  return entry;
}

// ---- code ----
// Instructions are decoded from host memory: a live page that is executed has a copy, which this
// process's stores into the page go to as well (.NET writes its code through a second map).

struct LiveCodePage {
  struct LiveCodePage *next;
  u32 page;
  i64 virt;
  u8 b[4096];
};

static _Atomic(bool) g_livecode;
static _Atomic(u32) g_livecodelock;
static struct LiveCodePage *g_livecodes[1024], *g_livecodefree;

static void LockCode(void) {
  while (atomic_exchange_explicit(&g_livecodelock, 1, memory_order_acquire)) {
  }
}

static void UnlockCode(void) {
  atomic_store_explicit(&g_livecodelock, 0, memory_order_release);
}

u8 *LiveCode(struct Machine *m, u64 entry, i64 virt) {
  struct LiveCodePage *c;
  u32 page = (entry & PAGE_TA) >> 12;
  i64 at = virt & -4096;
  LockCode();
  atomic_store(&g_livecode, true);
  for (c = g_livecodes[page & 1023]; c; c = c->next) {
    if (c->page == page && c->virt == at) break;
  }
  if (!c) {
    if ((c = g_livecodefree)) {
      g_livecodefree = c->next;
    } else {
      c = (struct LiveCodePage *)malloc(sizeof(*c));
    }
    if (c) {
      c->page = page;
      c->virt = at;
      c->next = g_livecodes[page & 1023];
      g_livecodes[page & 1023] = c;
      LiveIn(c->b, page << 12, 4096);
    }
  }
  UnlockCode();
  return c ? c->b + (virt & 4095) : 0;
}

static void LiveCodeStore(struct Machine *m, u32 a, const void *src, size_t n) {
  struct LiveCodePage *c;
  LockCode();
  for (c = g_livecodes[(a >> 12) & 1023]; c; c = c->next) {
    if (c->page != a >> 12) continue;
    memcpy(c->b + (a & 4095), src, n);
#if defined(BLINK_BLOCKCACHE) && defined(BLINK_WASMJIT)
    if (m) JitCodeWritten(m, (c->virt & -4096) + (a & 4095), n);
#endif
  }
  UnlockCode();
}

static void LiveCodeDrop(i64 virt) {
  unsigned i;
  struct LiveCodePage *c, **p;
  if (!atomic_load_explicit(&g_livecode, memory_order_relaxed)) return;
  LockCode();
  for (i = 0; i < ARRAYLEN(g_livecodes); ++i) {
    for (p = g_livecodes + i; (c = *p);) {
      if (c->virt == virt) {
        *p = c->next;
        c->next = g_livecodefree;
        g_livecodefree = c;
      } else {
        p = &c->next;
      }
    }
  }
  UnlockCode();
}

// ---- access ----
// [a, a + n) is in one page. An aligned 1, 2, 4 or 8 bytes are one atomic access.

void LiveIn(void *dst, u32 a, size_t n) {
  u8 *d = (u8 *)dst;
  if (n > 128) {
    ShmGet(dst, a, n);
    return;
  }
  while (n) {
    if (n >= 8 && !(a & 7)) {
      Write64(d, ShmL8(a));
      d += 8, a += 8, n -= 8;
    } else if (n >= 4 && !(a & 3)) {
      Write32(d, ShmL4(a));
      d += 4, a += 4, n -= 4;
    } else if (n >= 2 && !(a & 1)) {
      Write16(d, ShmL2(a));
      d += 2, a += 2, n -= 2;
    } else {
      *d++ = ShmL1(a++);
      --n;
    }
  }
}

void LiveOut(struct Machine *m, u32 a, const void *src, size_t n) {
  const u8 *s = (const u8 *)src;
  if (UNLIKELY(atomic_load_explicit(&g_livecode, memory_order_relaxed))) {
    LiveCodeStore(m, a, src, n);
  }
  if (n > 128) {
    ShmPut(a, src, n);
    return;
  }
  while (n) {
    if (n >= 8 && !(a & 7)) {
      ShmS8(a, Read64(s));
      s += 8, a += 8, n -= 8;
    } else if (n >= 4 && !(a & 3)) {
      ShmS4(a, Read32(s));
      s += 4, a += 4, n -= 4;
    } else if (n >= 2 && !(a & 1)) {
      ShmS2(a, Read16(s));
      s += 2, a += 2, n -= 2;
    } else {
      ShmS1(a++, *s++);
      --n;
    }
  }
}

// n bytes, in one page on either side, from s or the live sl to d or the live dl
void LiveMove(struct Machine *m, u8 *d, u32 dl, const u8 *s, u32 sl, size_t n) {
  u8 b[4096];
  if (dl && sl) {
    LiveIn(b, sl, n);
    LiveOut(m, dl, b, n);
  } else if (dl) {
    LiveOut(m, dl, s, n);
  } else if (sl) {
    LiveIn(d, sl, n);
  } else {
    memmove(d, s, n);
  }
}

// neu goes to a if old is there. 16 bytes, or an address that is not aligned, are under a lock all
// processes take (the memory's first word): atomic among themselves.
bool LiveCas(struct Machine *m, u32 a, const void *old, const void *neu,
             size_t n) {
  int i;
  bool ok;
  u8 now[16];
  switch (n | (a & (n - 1)) << 8) {
    case 1:
      ok = ShmC1(a, Read8((const u8 *)old), Read8((const u8 *)neu)) ==
           Read8((const u8 *)old);
      break;
    case 2:
      ok = ShmC2(a, Read16((const u8 *)old), Read16((const u8 *)neu)) ==
           Read16((const u8 *)old);
      break;
    case 4:
      ok = ShmC4(a, Read32((const u8 *)old), Read32((const u8 *)neu)) ==
           Read32((const u8 *)old);
      break;
    case 8:
      ok = ShmC8(a, Read64((const u8 *)old), Read64((const u8 *)neu)) ==
           Read64((const u8 *)old);
      break;
    default:
      unassert(n <= sizeof(now));
      // (a process killed in here leaves it locked: it is taken over after a while)
      for (i = 0; ShmC4(0, 0, 1) && i < 1000000; ++i) {
      }
      LiveIn(now, a, n);
      if ((ok = !memcmp(now, old, n))) LiveOut(m, a, neu, n);
      ShmS4(0, 0);
      return ok;
  }
  if (ok && UNLIKELY(atomic_load_explicit(&g_livecode, memory_order_relaxed))) {
    LiveCodeStore(m, a, neu, n);
  }
  return ok;
}

// A locked instruction ran on the stash. Its result goes to memory if that still holds what the
// instruction read; else it runs again.
void LiveLock(P, size_t n) {
  struct LiveLock *l = &m->livelock;
  if (!m->stashlive || n > sizeof(l->old)) return;
  l->on = true;
  l->rde = rde;
  l->disp = disp;
  l->uimm0 = uimm0;
  l->flags = m->flags;
  memcpy(l->old, m->opcache->stash, n);
  memcpy(l->regs, m->beg, sizeof(l->regs));
}

void LiveCommitLocked(struct Machine *m) {
  struct LiveLock *l = &m->livelock;
  size_t n = m->opcache->stashsize;
  while (l->on) {
    l->on = false;
    m->stashaddr = 0;
    if (!memcmp(m->opcache->stash, l->old, n) ||
        LiveCas(m, m->stashlive, l->old, m->opcache->stash, n)) {
      return;
    }
    m->flags = l->flags;
    memcpy(m->beg, l->regs, sizeof(l->regs));
    GetOp(Mopcode(l->rde))(m, l->rde, l->disp, l->uimm0);
  }
}

// 0: woken, 1: the word is not `expect`, 2: the time is up
int LiveWait(u32 a, u32 expect, i64 ns) {
  return ShmWait(a, expect, ns);
}

int LiveNotify(u32 a, u32 n) {
  return ShmWake(a, n);
}

// ---- system calls: they work on a copy ----

struct LiveCopy {
  u32 a, n;
  size_t mark;  // freelist entry that has it
  u8 *now, *was;
};

// When the system call is over, what it changed in now[0, n) goes to the live page at a.
bool LiveRegister(struct Machine *m, u32 a, void *now, size_t n) {
  u8 *was;
  struct LiveCopy *c;
  if (!(was = (u8 *)malloc(n))) return false;
  if (!(c = (struct LiveCopy *)realloc(m->livecopies,
                                       (m->nlivecopies + 1) * sizeof(*c)))) {
    free(was);
    return false;
  }
  m->livecopies = c;
  c += m->nlivecopies++;
  memcpy(was, now, n);
  c->a = a;
  c->n = n;
  c->mark = m->freelist.n;
  c->now = (u8 *)now;
  c->was = was;
  return true;
}

void *LiveBounce(struct Machine *m, u32 a, size_t n, bool writable) {
  void *p;
  if (!(p = malloc(n))) return 0;
  LiveIn(p, a, n);
  if (!(p = AddToFreeList(m, p))) return 0;
  if (writable && !LiveRegister(m, a, p, n)) return 0;
  return p;
}

// the copies made since the free list had `mark` entries
void LiveCommit(struct Machine *m, size_t mark) {
  u32 i, j;
  struct LiveCopy *c;
  while (m->nlivecopies) {
    c = m->livecopies + m->nlivecopies - 1;
    if (c->mark <= mark) break;
    for (i = 0; i < c->n; i = j) {
      if (c->now[i] == c->was[i]) {
        j = i + 1;
        continue;
      }
      for (j = i + 1; j < c->n && c->now[j] != c->was[j]; ++j) {
      }
      // (whole words, so that one written is written at once)
      if ((c->a & 3) == 0) {
        i &= -4;
        j = MIN(ROUNDUP(j, 4), c->n);
      }
      LiveOut(m, c->a + i, c->now + i, j - i);
    }
    --m->nlivecopies;
    free(c->was);
  }
}

// ---- unmapping, under mmap_lock ----

static struct {
  u32 seg;
  i64 pages;
} g_livegone[16];
static bool g_liveany;

static void LiveDropSlot(int i) {
  if (g_livegone[i].seg) WaliShmDrop(g_livegone[i].seg, g_livegone[i].pages);
  g_livegone[i].seg = 0;
}

// the page with this entry is no longer mapped at virt
void LiveUnmap(u64 entry, i64 virt) {
  u32 seg = (entry & PAGE_TA) >> (12 + LIVE_IDX);
  int i = seg & (ARRAYLEN(g_livegone) - 1);
  if (!(entry & PAGE_XD)) LiveCodeDrop(virt & -4096);
  if (g_livegone[i].seg != seg) {
    LiveDropSlot(i);
    g_livegone[i].seg = seg;
    g_livegone[i].pages = 0;
  }
  ++g_livegone[i].pages;
  g_liveany = true;
}

bool LiveUnmapped(void) {
  return g_liveany;
}

// once no thread will use what it remembers of them
void LiveDrop(void) {
  int i;
  if (!g_liveany) return;
  g_liveany = false;
  atomic_fetch_add(&g_livegen, 1);
  for (i = 0; i < ARRAYLEN(g_livegone); ++i) LiveDropSlot(i);
}

// the page of a private map became the process's own
void LiveDropOne(u64 entry, i64 virt) {
  if (!(entry & PAGE_XD)) LiveCodeDrop(virt & -4096);
  atomic_fetch_add(&g_livegen, 1);
  WaliShmDrop((entry & PAGE_TA) >> (12 + LIVE_IDX), 1);
}

void LiveDropAll(void) {  // the program is replaced
  if (!g_live) return;
  g_live = false;
  atomic_fetch_add(&g_livegen, 1);
  WaliShmDrop(0, 0);
}

// msync(): one page
void LiveSync(u64 entry, i64 pages) {
  u64 id = (entry & PAGE_TA) >> 12;
  WaliShmSync(id >> LIVE_IDX, id & (((u32)1 << LIVE_IDX) - 1), pages);
}
