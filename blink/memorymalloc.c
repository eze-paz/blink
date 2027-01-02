/*-*- mode:c;indent-tabs-mode:nil;c-basic-offset:2;tab-width:8;coding:utf-8 -*-│
│ vi: set et ft=c ts=2 sts=2 sw=2 fenc=utf-8                               :vi │
╞══════════════════════════════════════════════════════════════════════════════╡
│ Copyright 2022 Justine Alexandra Roberts Tunney                              │
│                                                                              │
│ Permission to use, copy, modify, and/or distribute this software for         │
│ any purpose with or without fee is hereby granted, provided that the         │
│ above copyright notice and this permission notice appear in all copies.      │
│                                                                              │
│ THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL                │
│ WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED                │
│ WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE             │
│ AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL         │
│ DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR        │
│ PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER               │
│ TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR             │
│ PERFORMANCE OF THIS SOFTWARE.                                                │
╚─────────────────────────────────────────────────────────────────────────────*/
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>

#include "blink/assert.h"
#include "blink/blockcache.h"
#include "blink/atomic.h"
#include "blink/bitscan.h"
#include "blink/builtin.h"
#include "blink/bus.h"
#include "blink/debug.h"
#include "blink/errno.h"
#include "blink/fds.h"
#include "blink/jit.h"
#include "blink/likely.h"
#include "blink/linux.h"
#include "blink/log.h"
#include "blink/live.h"
#include "blink/machine.h"
#include "blink/macros.h"
#include "blink/map.h"
#include "blink/pml4t.h"
#include "blink/random.h"
#include "blink/signal.h"
#include "blink/thread.h"
#include "blink/timespec.h"
#include "blink/types.h"
#include "blink/util.h"
#include "blink/vfs.h"
#include "blink/x86.h"

struct Allocator {
  pthread_mutex_t_ lock;
  struct HostPage *pages GUARDED_BY(lock);
  long free;  // how many
} g_allocator = {
    PTHREAD_MUTEX_INITIALIZER_,
};

struct Machine g_bssmachine;

static void FillPage(void *p, int c) {
  memset(p, c, 4096);
}

static void ClearPage(void *p) {
  FillPage(p, 0);
}

static struct HostPage *NewHostPage(void) {
  return (struct HostPage *)malloc(sizeof(struct HostPage));
}

static void FreeHostPage(struct HostPage *hp) {
  free(hp);
}

// A page table entry holds the page's host address itself. (It held an index into a table of
// addresses, which grew without a lock: two threads touching new memory at once could get the
// same index, so both guest pages were one host page, and the table moved while others read it.)
static u64 TrackHostPage(u8 *ptr) {
  unassert(!((uintptr_t)ptr & ~(uintptr_t)PAGE_TA));
  return (uintptr_t)ptr;
}

static bool IsZeroPage(const u8 *);
#ifdef BLINK_WINDOW
static void SlotPoison(i64, bool);
static void WindowWritten(i64);
static void WindowFile(i64, i64, int, i64);
#ifndef MADV_WIPEONFORK
#define MADV_WIPEONFORK 18
#define MADV_KEEPONFORK 19
#endif
#endif

#ifdef BLINK_WINDOW
// ---- flat memory ----
//
// Programs, libraries, stacks and private memory are at guest addresses that are their host address
// less g_winbase, so that translated code (wasmjit.c) reads them with one compare and no page lookup.
// The page table stays the truth, for system calls, the interpreter, stores and all other memory:
//
// - a page that may be read and is private is at its slot, g_winbase + its address, always;
// - the slot of any other page that was ever used, or can be used some way, holds 0xF7 bytes: a load
//   that sees them looks at the page table, and finds the fault, or the page elsewhere;
// - slots come from the host as the program maps memory, they are not one big block: a fork copies and
//   a process holds what is used. What the host gives to the emulator itself in between is no map of
//   the guest's. They are not given back, only used again.
//
// A map at an address that is not ours to give ends it all: WindowOff.
u8 *g_winbase;
i64 g_winlow;                             // the lowest slot
bool g_flat;                              // translated code may use the slots
static u64 g_winpages, g_wincap;          // number of slots, and how many we may take
static i64 g_wintop;                      // past the last one
static i64 g_brkroom, g_brkroomend;       // not for maps
static u64 g_winours[kWindowSize / 65536 / 64];
static u64 g_winfree[kWindowSize / 4096 / 64];  // ours, and nothing is mapped there
static u64 g_winlive[kWindowSize / 4096 / 64];  // the page is at its slot

static bool WindowOwns(i64 virt, i64 size) {
  i64 a;
  if ((u64)virt >= kWindowSize || size > kWindowSize - virt) return false;
  for (a = virt & -65536; a < virt + size; a += 65536) {
    if (!(g_winours[a >> 22] >> (a >> 16 & 63) & 1)) return false;
  }
  return true;
}

static void SetLive(i64 virt, bool live) {
  u64 bit = (u64)1 << (virt >> 12 & 63);
  if (live) {
    g_winlive[virt >> 18] |= bit;
  } else {
    g_winlive[virt >> 18] &= ~bit;
  }
}

static void WindowMark(i64 virt, i64 size, bool isfree) {
  i64 a;
  for (a = virt >> 12; a < (virt + size + 4095) >> 12; ++a) {
    if (isfree) {
      g_winfree[a >> 6] |= (u64)1 << (a & 63);
    } else {
      g_winfree[a >> 6] &= ~((u64)1 << (a & 63));
    }
  }
}

bool WindowIsFree(i64 virt, i64 size) {
  i64 a;
  if (!WindowOwns(virt, size)) return false;
  for (a = virt >> 12; a < (virt + size + 4095) >> 12; ++a) {
    if (!(g_winfree[a >> 6] >> (a & 63) & 1)) return false;
  }
  return true;
}

static void WindowTake(i64 virt, i64 size) {
  i64 a;
  for (a = virt; a < virt + size; a += 65536) g_winours[a >> 22] |= (u64)1 << (a >> 16 & 63);
  WindowMark(virt, size, true);
  g_winpages += size >> 12;
  g_wintop = MAX(g_wintop, virt + size);
}

// size bytes of free slots; -1 = none
i64 WindowAlloc(i64 size) {
  u8 *p;
  u64 w;
  i64 a, v, n, top = g_wintop >> 12, run = 0;
  if (!g_flat) return -1;
  n = ROUNDUP(size, 4096) >> 12;
  for (a = g_winlow >> 12; a < top;) {
    if ((a | 63) >= g_brkroom >> 12 && a < g_brkroomend >> 12) {
      a = g_brkroomend >> 12;
      run = 0;
      continue;
    }
    w = g_winfree[a >> 6] >> (a & 63);
    if (!w) {
      run = 0;
      a = (a | 63) + 1;
    } else if (w == ~(u64)0) {
      run += 64, a += 64;
    } else {
      run = w & 1 ? run + 1 : 0, ++a;
    }
    if (run >= n) return (a - run) << 12;
  }
  size = ROUNDUP(size, 65536);
  if (g_winpages + (size >> 12) > g_wincap) return -1;
  if (!(p = (u8 *)AllocateBig(size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS_, -1, 0))) return -1;
  v = (i64)(uintptr_t)p - (i64)(uintptr_t)g_winbase;
  if (v < g_winlow || v + size > kWindowSize || (v & 65535)) {
    FreeBig(p, size);
    return -1;
  }
  WindowTake(v, size);
  for (a = v + (n << 12); a < v + size; a += 4096) SlotPoison(a, true);
  return v;
}

// Before a program is loaded: its place, size bytes at *virt or, if that is 0, anywhere.
// false = not in flat memory
bool WindowStart(i64 *virt, i64 size) {
  u8 *p;
  i64 at, want = *virt ? *virt : kWindowImage;
  static bool tried;
  struct rlimit lim;
  if (HasLinearMapping()) return false;
  size = ROUNDUP(size, 65536) + (getenv("BLINK_BRK") ? (i64)atoi(getenv("BLINK_BRK")) << 20 : kBrkRoom);
  if (!tried) {
    tried = true;
    // half of what the host can give at most: these pages can't be swapped out. Hosts with little
    // (phones) go without.
    if (getenv("BLINK_FLAT") && !atoi(getenv("BLINK_FLAT"))) return false;
    if (getrlimit(RLIMIT_AS, &lim) || lim.rlim_cur < 0x40000000) return false;
    g_wincap = MIN(lim.rlim_cur, kWindowSize) / 2 >> 12;
    if ((want & 65535) || want < 65536 || (u64)size >> 12 > g_wincap) return false;
    if (!(p = (u8 *)AllocateBig(size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS_, -1, 0))) return false;
    if ((uintptr_t)p < want || want + size > kWindowSize) {
      FreeBig(p, size);
      return false;
    }
    g_winbase = p - want;
    g_winlow = want;
    g_flat = true;
    WindowTake(want, size);
  } else if (!g_winbase) {
    return false;
  } else if (g_flat = true, !WindowIsFree(want, size)) {  // (another program in the same process)
    g_brkroom = g_brkroomend = 0;
    if (*virt || (at = WindowAlloc(size)) == -1) {
      g_flat = false;
      return false;
    }
    want = at;
  }
  g_brkroom = want;
  g_brkroomend = want + size;
  *virt = want;
  return true;
}

// The program has its own idea of where something is to be: from here on translated code uses the
// page table only, which is right for all memory.
static void WindowOff(struct System *s, i64 virt) {
  if (!g_flat) return;
  LOGF("map at %#" PRIx64 ", not in flat memory: no flat memory", virt);
  g_flat = false;
  InvalidateSystem(s, true, true);
}

static bool IsAtSlot(i64 virt, u64 pt) {
  return (pt & (PAGE_V | PAGE_HOST | PAGE_RSRV)) == (PAGE_V | PAGE_HOST) &&
         (pt & PAGE_TA) == (uintptr_t)(g_winbase + (virt & -4096)) && WindowOwns(virt & -4096, 4096);
}
// for translated code: is page virt, whose entry is pt, where it looks?
bool IsFlatPage(i64 virt, u64 pt) {
  return g_flat && IsAtSlot(virt, pt);
}

static void SlotPoison(i64 virt, bool always) {  // (a page never used stays out of the RAM)
  u8 *p = g_winbase + virt;
  if (always || !IsZeroPage(p)) memset(p, 0xF7, 4096);
}
static void SlotClear(i64 virt) {
  u8 *p = g_winbase + virt;
  if (!IsZeroPage(p)) memset(p, 0, 4096);
}
// Page a of a map or mprotect of [virt, end), which can't be read: must its slot say so? In a big
// reservation nobody uses, only at the ends, where programs run into it.
static bool IsGuard(i64 a, i64 virt, i64 end) {
  return a < virt + 65536 || a >= end - 65536;
}

static bool IsElfFile(int fd) {
  char b[4];
  int err = errno;
  bool res = VfsPread(fd, b, 4, 0) == 4 && !memcmp(b, "\177ELF", 4);
  errno = err;
  return res;
}
static i64 BigReserve(void) {
  static i64 v;
  if (!v) v = getenv("BLINK_RES") ? (i64)atoi(getenv("BLINK_RES")) << 20 : kBigReserve;
  return v;
}
// may a new private map be in flat memory? Of files only programs: they are read at once
bool IsForWindow(i64 size, int prot, int fd) {
  return g_flat && (prot & (PROT_WRITE | PROT_EXEC)) != (PROT_WRITE | PROT_EXEC) &&
         (prot || size <= BigReserve()) && (fd == -1 || IsElfFile(fd));
}

// [virt, end) was mapped
static void WindowMapped(i64 virt, i64 end, bool slots, bool usable, int fd, i64 offset) {
  i64 a;
  long want = end - virt, got = 0, rc;
  WindowMark(virt, end - virt, false);
  for (a = virt; a < end; a += 4096) {
    SetLive(a, slots);
    if (slots) {
      SlotClear(a);
    } else {
      SlotPoison(a, usable || IsGuard(a, virt, end));
    }
  }
  if (!slots || fd == -1) return;
  while (got < want) {
    rc = VfsPread(fd, g_winbase + virt + got, want - got, offset + got);
    if (rc > 0) {
      got += rc;
    } else if (!(rc == -1 && errno == EINTR)) {
      break;
    }
  }
}
#endif

void FreeAnonymousPage(struct System *s, u8 *page) {
  struct HostPage *h;
  unassert((h = NewHostPage()));
  LOCK(&g_allocator.lock);
  h->page = page;
  h->next = g_allocator.pages;
  g_allocator.pages = h;
  ++g_allocator.free;
  UNLOCK(&g_allocator.lock);
}

// Private file maps are read a page at a time, when a page is first touched: a browser maps
// hundreds of MB of program and touches a part. Until then the page table entry has PAGE_RSRV
// and PAGE_LAZY, and its address bits hold a slot of g_lazy and the page number in that file.
// Each such entry holds a reference on the slot, whose descriptor is our own: the guest may
// close its one, and it is out of the way of the numbers the guest uses.
#define kLazyPageBits 26
#define kLazyFd       0x10000000
static struct LazyFile {
  int fd;
  u64 refs;  // 0 = free
  bool swap;  // the pages are of memory swapped out (see g_swap)
  struct stat st;
} g_lazy[1024];
static pthread_mutex_t_ g_lazy_lock = PTHREAD_MUTEX_INITIALIZER_;
static void SwapPut(u64);

void LockLazyFiles(bool lock) {  // around fork
  if (lock) {
    LOCK(&g_lazy_lock);
    LOCK(&g_allocator.lock);
  } else {
    UNLOCK(&g_allocator.lock);
    UNLOCK(&g_lazy_lock);
  }
}

static bool IsSameFile(const struct stat *a, const struct stat *b) {
  return a->st_dev == b->st_dev && a->st_ino == b->st_ino &&
         a->st_size == b->st_size && a->st_mtim.tv_sec == b->st_mtim.tv_sec &&
         a->st_mtim.tv_nsec == b->st_mtim.tv_nsec &&
         a->st_ctim.tv_sec == b->st_ctim.tv_sec &&
         a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}

// the slot for `pages` pages of fd's file, with a reference for each; -1 = read them now
static int GetLazyFile(int fd, i64 offset, i64 pages) {
  int i, slot = -1, err = errno;
  struct stat st;
  if (HasLinearMapping()) return -1;
  if ((offset >> 12) + pages >= (i64)1 << kLazyPageBits) return -1;
  if (VfsFstat(fd, &st) || !S_ISREG(st.st_mode)) {
    errno = err;
    return -1;
  }
  LOCK(&g_lazy_lock);
  for (i = 0; i < ARRAYLEN(g_lazy); ++i) {
    if (!g_lazy[i].refs) {
      if (slot == -1) slot = i;
    } else if (IsSameFile(&g_lazy[i].st, &st)) {
      slot = i;
      break;
    }
  }
  if (slot != -1 && !g_lazy[slot].refs) {
    if ((g_lazy[slot].fd = VfsFcntl(fd, F_DUPFD_CLOEXEC, kLazyFd)) == -1) {
      slot = -1;
    } else {
      g_lazy[slot].st = st;
      g_lazy[slot].swap = false;
    }
  }
  if (slot != -1) g_lazy[slot].refs += pages;
  UNLOCK(&g_lazy_lock);
  errno = err;
  return slot;
}

// is this descriptor one of ours (not the guest's)?
bool IsLazyFd(int fd) {
  int i;
  bool res = false;
  if (fd < kLazyFd) return false;
  LOCK(&g_lazy_lock);
  for (i = 0; i < ARRAYLEN(g_lazy) && !res; ++i) {
    res = g_lazy[i].refs && g_lazy[i].fd == fd;
  }
  UNLOCK(&g_lazy_lock);
  return res;
}

static int LazySlot(u64 entry) {
  return (entry & PAGE_TA) >> (12 + kLazyPageBits);
}

// give back n references of a slot
static void PutLazyRef(int slot, u64 n) {
  int fd = -1, err = errno;
  struct LazyFile *f = g_lazy + slot;
  LOCK(&g_lazy_lock);
  unassert(f->refs >= n);
  if (!(f->refs -= n)) fd = f->fd;
  UNLOCK(&g_lazy_lock);
  if (fd != -1) VfsClose(fd);
  errno = err;
}

// the entry is gone from the page table: so is its reference
void PutLazyPage(u64 entry) {
  if (g_lazy[LazySlot(entry)].swap) {
    LOCK(&g_lazy_lock);
    SwapPut(entry);
    UNLOCK(&g_lazy_lock);
  }
  PutLazyRef(LazySlot(entry), 1);
}

// The pages around a touched one come with it, as Linux's fault-around does (64 KB there too):
// code and data are touched in runs, and each read is a call to the kernel.
#define kLazyAround 16

// a thread's own, for good: a program that swaps needs it all the time
static u8 *SwapBuffer(void) {
  struct Machine *m = g_machine;
  if (!m) return 0;
  if (!m->swapbuf) m->swapbuf = (u8 *)malloc(kLazyAround * 4096);
  return m->swapbuf;
}

// the neighbours in pslot's page table that are the file's next pages, not read yet: -> their
// range [*lo, *hi) in pages from pslot's
static void LazyAround(u8 *pslot, u64 entry, i64 pgno, i64 size, int *lo, int *hi) {
  int i, slot = ((uintptr_t)pslot & 4095) / 8, first = slot & -kLazyAround;
  for (i = slot - 1; i >= first && pgno - (slot - i) >= 0; --i) {
    if (LoadPte(pslot - (slot - i) * 8) != entry - ((u64)(slot - i) << 12)) break;
  }
  *lo = i + 1 - slot;
  for (i = slot + 1; i < first + kLazyAround && (pgno + (i - slot)) << 12 < size; ++i) {
    if (LoadPte(pslot + (i - slot) * 8) != entry + ((u64)(i - slot) << 12)) break;
  }
  *hi = i - slot;
}

// a new page with the bytes that entry (found in pslot) stands for; 0 = the entry has
// changed, -1 = no memory
u64 ReadLazyPage(struct System *s, u8 *pslot, u64 entry) {
  u8 *pg;
  ssize_t rc;
  bool swap;
  u8 *all;
  int i, n, lo, hi, fd, err = errno;
  long got = 0;
  u64 e, x, page, pages[kLazyAround];
  struct iovec iov[kLazyAround];
  struct LazyFile *f = g_lazy + LazySlot(entry);
  i64 offset = (i64)(((entry & PAGE_TA) >> 12) & (((u64)1 << kLazyPageBits) - 1)) << 12;
  // while the entry is there so is its reference; one of our own keeps the file open after
  // that, whoever else resolves or unmaps the page meanwhile
  LOCK(&g_lazy_lock);
  if (LoadPte(pslot) != entry) {
    UNLOCK(&g_lazy_lock);
    return 0;
  }
  ++f->refs;
  fd = f->fd;
  swap = f->swap;
  LazyAround(pslot, entry, offset >> 12, f->st.st_size, &lo, &hi);
  UNLOCK(&g_lazy_lock);
  if (hi - lo > 1) {
    for (n = 0; n < hi - lo; ++n) {
      if ((pages[n] = AllocateAnonymousPage(s)) == (u64)-1) break;
      iov[n].iov_base = FindHostPage(pages[n]);
      iov[n].iov_len = 4096;
    }
    // all of it (but the end of the file) in one read, or a page at a time below
    x = MIN((i64)n << 12, f->st.st_size - (offset + ((i64)lo << 12)));
    rc = -1;
    if (n < hi - lo) {
    } else if (!swap) {
      rc = VfsPreadv(fd, iov, n, offset + ((i64)lo << 12));
    } else if ((all = SwapBuffer())) {  // (one read for the walios kernel, not n)
      if ((rc = pread(fd, all, x, offset + ((i64)lo << 12))) == (ssize_t)x) {
        for (i = 0; i < n; ++i) memcpy(iov[i].iov_base, all + i * 4096, 4096);
      }
    }
    if (rc == (ssize_t)x) {
      for (i = 0; i < n; ++i) {
        if (i == -lo) continue;
        e = entry + ((u64)(i64)(lo + i) << 12);
        if (CasPte(pslot + (lo + i) * 8, e,
                   (pages[i] & (PAGE_TA | PAGE_HOST)) | (e & ~(PAGE_TA | PAGE_RSRV | PAGE_LAZY)))) {
          s->memstat.committed += 1;
          s->memstat.reserved -= 1;
          PutLazyPage(e);
        } else {
          DropLazyPage(s, pages[i]);
        }
      }
      PutLazyRef(f - g_lazy, 1);
      errno = err;
      return pages[-lo];
    }
    for (i = 0; i < n; ++i) DropLazyPage(s, pages[i]);
  }
  if ((page = AllocateAnonymousPage(s)) != (u64)-1) {
    pg = FindHostPage(page);
    while (got < 4096) {
      rc = VfsPread(fd, pg + got, 4096 - got, offset + got);
      if (rc > 0) {
        got += rc;
      } else if (rc == -1 && errno == EINTR) {
        continue;
      } else {
        if (rc == -1) LOGF("reading a mapped page: %s", DescribeHostErrno(errno));
        break;
      }
    }
    // (past the end of the file: zeros, as pages of the pool are)
    if (swap && got < 4096) {
      DropLazyPage(s, page);
      page = -1;
    }
  }
  PutLazyRef(f - g_lazy, 1);
  errno = err;
  return page;
}

void DropLazyPage(struct System *s, u64 page) {
  ClearPage(FindHostPage(page));
  FreeAnonymousPage(s, FindHostPage(page));
  s->rss -= 1;
}

static size_t GetBigSize(size_t n) {
  unassert(n);
  long z = FLAG_pagesize;
  return ROUNDUP(n, z);
}

static void FreeFileMap(struct FileMap *fm) {
  if (fm) {
    free(fm->present);
    free(fm->path);
    free(fm);
  }
}

void FreeBig(void *p, size_t n) {
  if (!p) return;
  unassert(!Munmap(p, n));
}

void *AllocateBig(size_t n, int prot, int flags, int fd, off_t off) {
  void *p = Mmap(0, n, prot, flags, fd, off, "big");
  return p != MAP_FAILED ? p : 0;
}

static void FreePageTable(struct System *s, u8 *page) {
  FreeAnonymousPage(s, page);
  s->memstat.tables -= 1;
  s->rss -= 1;
}

// turn the 2 MiB reservation `entry` found in pslot into a page table that says the same. The
// new entry; or what another thread put there meanwhile; -1 = no memory
u64 SplitReserve(struct System *s, u8 *pslot, u64 entry) {
  int i;
  u8 *page;
  u64 table;
  do {
    if ((table = AllocatePageTable(s)) == (u64)-1) return -1;
    page = FindHostPage(table);
    for (i = 0; i < 512; ++i) StorePte(page + i * 8, entry & ~(u64)PAGE_PS);
    if (CasPte(pslot, entry, table)) return table;
    ClearPage(page);
    FreePageTable(s, page);
    entry = LoadPte(pslot);
  } while (IsReserve2M(entry));
  return entry;
}

// true if [virt, end) has all of the 2 MiB that virt is in
static bool IsWhole2M(i64 virt, i64 end) {
  return !(virt & 0x1fffff) && end - virt >= 0x200000;
}

static bool FreeEmptyPageTables(struct System *s, u64 pt, long level) {
  u8 *mi;
  long i;
  bool isempty = true;
  mi = GetPageAddress(s, pt, level == 1);
  for (i = 0; i < 512; ++i) {
    if (level == 4) {
      if (LoadPte(mi + i * 8)) {
        isempty = false;
      }
    } else {
      pt = LoadPte(mi + i * 8);
      if (level == 3 && IsReserve2M(pt)) {
        isempty = false;  // in use, and there is no table below it
      } else if (pt & PAGE_V) {
        if (FreeEmptyPageTables(s, pt, level + 1)) {
          StorePte(mi + i * 8, 0);
        } else {
          isempty = false;
        }
      } else {
        unassert(!pt);
      }
    }
  }
  if (isempty) {
    FreePageTable(s, mi);
  }
  return isempty;
}

static void FreeHostPages(struct System *s) {
  if (!s->real && s->cr3) {
    unassert(!FreeVirtual(s, -0x800000000000, 0x1000000000000));
    unassert(FreeEmptyPageTables(s, s->cr3, 1));
#if 0
    unassert(!s->memstat.committed);
    unassert(!s->memstat.reserved);
    unassert(!s->memstat.tables);
    unassert(!s->vss);
    unassert(!s->rss);
#endif
    s->cr3 = 0;
  } else if (s->real) {
    Munmap(s->real, ROUNDUP(kRealSize, FLAG_pagesize));
  }
  s->real = 0;
}

static void FreeFileMaps(struct System *s) {
  struct Dll *e;
  while ((e = dll_first(s->filemaps))) {
    dll_remove(&s->filemaps, e);
    FreeFileMap(FILEMAP_CONTAINER(e));
  }
}

void CleanseMemory(struct System *s, size_t size) {
  i64 oldrss;
  if (s->memchurn >= (s->rss >> 1)) {
    bool locked = SwapLock();
    (void)(oldrss = s->rss);
    FreeEmptyPageTables(s, s->cr3, 1);
    SwapUnlock(locked);
    MEM_LOGF("freed %" PRId64 " page tables", oldrss - s->rss);
    s->memchurn = 0;
  }
}

int GetFileDescriptorLimit(struct System *s) {
  u64 lim;
  LOCK(&s->mmap_lock);
  lim = Read64(s->rlim[RLIMIT_NOFILE_LINUX].cur);
  UNLOCK(&s->mmap_lock);
  if (lim > INT_MAX) lim = INT_MAX;
  return lim;
}

long GetMaxVss(struct System *s) {
  return MIN(kMaxVirtual, Read64(s->rlim[RLIMIT_AS_LINUX].cur)) / 4096;
}

long GetMaxRss(struct System *s) {
  return MIN(kMaxResident, Read64(s->rlim[RLIMIT_AS_LINUX].cur)) / 4096;
}

struct System *NewSystem(struct XedMachineMode mode) {
  long i;
  struct System *s;
  unassert(mode.omode == XED_MODE_REAL ||    //
           mode.omode == XED_MODE_LEGACY ||  //
           mode.omode == XED_MODE_LONG);
  unassert(mode.genmode == XED_GEN_MODE_REAL ||  //
           mode.genmode == XED_GEN_MODE_PROTECTED);
  if (posix_memalign((void **)&s, _Alignof(struct System), sizeof(*s))) {
    enomem();
    return 0;
  }
  memset(s, 0, sizeof(*s));
  s->mode = mode;
  if (s->mode.omode == XED_MODE_REAL) {
    u8 *real =
        Mmap(NULL, ROUNDUP(kRealSize, FLAG_pagesize), PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS_, -1, 0, "real");
    if (!real) {
      free(s);
      enomem();
      return 0;
    }
    s->real = real;
    s->gdt_limit = s->idt_limit = 0xFFFF;
    s->gdt_base = s->idt_base = 0;
  }
#ifdef HAVE_JIT
  InitJit(&s->jit, (uintptr_t)JitlessDispatch);
#endif
  InitFds(&s->fds);
  unassert(!pthread_mutex_init(&s->sig_lock, 0));
  unassert(!pthread_mutex_init(&s->mmap_lock, 0));
  unassert(!pthread_mutex_init(&s->exec_lock, 0));
  unassert(!pthread_cond_init(&s->machines_cond, 0));
  unassert(!pthread_mutex_init(&s->machines_lock, 0));
  unassert(!pthread_cond_init(&s->pagelocks_cond, 0));
  unassert(!pthread_mutex_init(&s->pagelocks_lock, 0));
  s->blinksigs = (u64)1 << (SIGSYS_LINUX - 1) |   //
                 (u64)1 << (SIGILL_LINUX - 1) |   //
                 (u64)1 << (SIGFPE_LINUX - 1) |   //
                 (u64)1 << (SIGSEGV_LINUX - 1) |  //
                 (u64)1 << (SIGBUS_LINUX - 1) |   //
                 (u64)1 << (SIGPIPE_LINUX - 1) |  //
                 (u64)1 << (SIGTRAP_LINUX - 1);
  for (i = 0; i < RLIM_NLIMITS_LINUX; ++i) {
    Write64(s->rlim[i].cur, RLIM_INFINITY_LINUX);
    Write64(s->rlim[i].max, RLIM_INFINITY_LINUX);
  }
  s->pid = getpid();
  return s;
}

static void FreeMachineUnlocked(struct Machine *m) {
  THR_LOGF("pid=%d tid=%d FreeMachine", m->system->pid, m->tid);
#ifdef __wasm__
  WaliThreadReg(m->tid, 0, 0);
#endif
  UnlockRobustFutexes(m);
  if (IsMakingPath(m)) {
    AbandonJit(&m->system->jit, m->path.jb);
  }
  m->sysdepth = 0;
  CollectPageLocks(m);
  CollectGarbage(m, 0);
  free(m->pagelocks.p);
  free(m->swapbuf);
  free(m->livecache);
  free(m->livecopies);
  free(m->freelist.p);
#ifdef BLINK_BLOCKCACHE
  FreeBlockCache(m);
#endif
  free(m);
  if (g_machine == m) {
    g_machine = 0;
  }
}

bool IsOrphan(struct Machine *m) {
  bool res;
  LOCK(&m->system->machines_lock);
  if (m->system->machines == m->system->machines->next &&
      m->system->machines == m->system->machines->prev) {
    unassert(m == MACHINE_CONTAINER(m->system->machines));
    res = true;
  } else {
    res = false;
  }
  UNLOCK(&m->system->machines_lock);
  return res;
}

void KillOtherThreads(struct System *s) {
#ifdef HAVE_THREADS
  int r, t;
  struct Dll *e;
  struct Machine *m;
  struct timespec deadline;
  if (atomic_exchange(&s->killer, true)) {
    FreeMachine(g_machine);
    pthread_exit(EXIT_SUCCESS);
  }
  unassert(s == g_machine->system);
  unassert(!dll_is_empty(s->machines));
  for (t = 0; !IsOrphan(g_machine); ++t) {
    LOCK(&s->machines_lock);
    for (e = dll_first(s->machines); e; e = dll_next(s->machines, e)) {
      if ((m = MACHINE_CONTAINER(e)) != g_machine) {
        THR_LOGF("pid=%d tid=%d is killing tid %d", s->pid, g_machine->tid,
                 m->tid);
        atomic_store_explicit(&m->killed, true, memory_order_release);
        atomic_store_explicit(&m->attention, true, memory_order_release);
        if (t < 10) {
          pthread_kill(m->thread, SIGSYS);
        } else {
          // A thread blocked in the host (e.g. a futex wait the host's
          // signal can't interrupt) is left alone: exiting the process
          // ends it anyway, while SIGKILL here would end the process
          // before the exit status or the fatal signal is reported.
          LOGF("tid %d didn't stop after 10 tries; leaving it", m->tid);
          UNLOCK(&s->machines_lock);
          return;
        }
      }
    }
    deadline = AddTime(GetTime(), FromMilliseconds(kPollingMs));
    r = pthread_cond_timedwait(&s->machines_cond, &s->machines_lock, &deadline);
    unassert(r == 0 || r == ETIMEDOUT);
    UNLOCK(&s->machines_lock);
  }
#endif
}

void RemoveOtherThreads(struct System *s) {
#ifdef HAVE_THREADS
  struct Dll *e, *g;
  struct Machine *m;
  LOCK(&s->machines_lock);
  for (e = dll_first(s->machines); e; e = g) {
    g = dll_next(s->machines, e);
    m = MACHINE_CONTAINER(e);
    if (m != g_machine) {
      dll_remove(&s->machines, e);
      FreeMachineUnlocked(m);
    }
  }
  UNLOCK(&s->machines_lock);
#endif
}

void FreeSystem(struct System *s) {
  THR_LOGF("pid=%d FreeSystem", s->pid);
  LiveDropAll();
  unassert(dll_is_empty(s->machines));  // Use KillOtherThreads & FreeMachine
  FreeHostPages(s);
  unassert(!pthread_mutex_destroy(&s->machines_lock));
  unassert(!pthread_cond_destroy(&s->machines_cond));
  unassert(!pthread_mutex_destroy(&s->pagelocks_lock));
  unassert(!pthread_cond_destroy(&s->pagelocks_cond));
  unassert(!pthread_mutex_destroy(&s->exec_lock));
  unassert(!pthread_mutex_destroy(&s->mmap_lock));
  // TODO(jart): Figure out why sig_lock sometimes fails to destroy
  (void)pthread_mutex_destroy(&s->sig_lock);
  free(s->elf.interpreter);
  DestroyFds(&s->fds);
  free(s->elf.execfn);
  free(s->elf.prog);
  FreeFileMaps(s);
#ifdef HAVE_JIT
  DestroyJit(&s->jit);
#endif
  free(s);
}

struct Machine *NewMachine(struct System *system, struct Machine *parent) {
  _Static_assert(IS2POW(kMaxThreadIds), "");
  struct Machine *m;
  unassert(system);
  unassert(!parent || system == parent->system);
  if (posix_memalign((void **)&m, _Alignof(struct Machine), sizeof(*m))) {
    enomem();
    return 0;
  }
  // TODO(jart): We shouldn't be doing expensive ops in an allocator.
  LOCK(&system->machines_lock);
  if (parent) {
    memcpy(m, parent, sizeof(*m));
    memset(&m->path, 0, sizeof(m->path));
    m->livecache = 0;
    m->livecopies = 0;
    m->nlivecopies = 0;
    memset(&m->freelist, 0, sizeof(m->freelist));
    memset(&m->pagelocks, 0, sizeof(m->pagelocks));
#ifdef BLINK_BLOCKCACHE
    m->bcache = 0;  // per thread, built lazily
#endif
    ResetInstructionCache(m);
    m->insyscall = false;
    m->swapbuf = 0;
    m->invalidated = true;  // the translations are the parent's, for its system call
    m->nofault = false;
    m->sysdepth = 0;
    m->sigdepth = 0;
    m->signals = 0;
    m->remotesigs = 0;
  } else {
    memset(m, 0, sizeof(*m));
    ResetCpu(m);
  }
  m->ctid = 0;
  m->oplen = 0;
  m->system = system;
  m->mode = system->mode;
  m->thread = pthread_self();
  Write32(m->sigaltstack.flags, SS_DISABLE_LINUX);
  if (parent) {
    m->tid = (system->next_tid++ & (kMaxThreadIds - 1)) + kMinThreadId;
  } else {
    // TODO(jart): We shouldn't be doing system calls in an allocator.
    m->tid = m->system->pid;
  }
  dll_init(&m->elem);
  // TODO(jart): Child thread should add itself to system.
  dll_make_first(&system->machines, &m->elem);
  UNLOCK(&system->machines_lock);
  THR_LOGF("new machine thread pid=%d tid=%d", m->system->pid, m->tid);
  return m;
}

void CollectGarbage(struct Machine *m, size_t mark) {
  long i;
  if (m->nlivecopies) LiveCommit(m, mark);
  for (i = mark; i < m->freelist.n; ++i) {
    free(m->freelist.p[i]);
  }
  m->freelist.n = mark;
}

void FreeMachine(struct Machine *m) {
  bool orphan;
  struct System *s;
  if (m) {
    unassert((s = m->system));
    m->sysdepth = 0;
    CollectPageLocks(m);
    LOCK(&s->machines_lock);
    dll_remove(&s->machines, &m->elem);
    if (!(orphan = dll_is_empty(s->machines))) {
      unassert(!pthread_cond_signal(&s->machines_cond));
    }
    UNLOCK(&s->machines_lock);
    FreeMachineUnlocked(m);
    if (orphan) {
      FreeSystem(s);
    } else {
      THR_LOGF("more threads remain in operation");
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
// Swap (walios). The host gives a wasm program 4 GB at most, less on a small device, and a
// guest may use more. Once the host has refused memory, pages the guest has not used lately
// go to a file nobody else sees; their entries say where, as those of a file's untouched pages
// do (PAGE_LAZY above), and they are read back when touched.
//
// A thread may hold the host address of any page while it runs an instruction, so pages only
// leave while every thread is `safe`: between two instructions, or in a system call, which
// locks the pages it uses (PAGE_LOCKS). A program that never runs out pays for two stores a
// system call.

#define kSwapPages 256  // written at once
#ifdef HAVE_THREADS
#define SWAP_COND_INITIALIZER PTHREAD_COND_INITIALIZER
#else
#define SWAP_COND_INITIALIZER 0
#endif
static struct Swap {
  pthread_mutex_t_ lock;  // the evictor's; and whoever must not meet one
  _Atomic(struct Machine *) owner;
  _Atomic(bool) stop;  // the evictor wants everybody safe
  _Atomic(bool) want;  // somebody saw few free pages, and could not evict there and then
  pthread_mutex_t_ stoplock;
  pthread_cond_t_ cond;
  void *spare;  // memory kept for the day the host has no more: untouched, so it costs nothing
  size_t sparelen;
  long total;  // pages in the pool or in use
  long low;    // fewer free pages than this: evict
  long batch;  // how many at a time
  int slot;    // of g_lazy, or -1: no file yet
  u64 *used;   // a bit for each page of the file; under g_lazy_lock, as slot is
  size_t words, next;
  i64 hand;  // the clock's
  struct timespec retry;
  u8 *buf;
  struct SwapPage {
    u8 *pslot;
    u64 was, now;
  } *pages;
} g_swap = {
    .lock = PTHREAD_MUTEX_INITIALIZER_,
    .stoplock = PTHREAD_MUTEX_INITIALIZER_,
    .cond = SWAP_COND_INITIALIZER,
    .slot = -1,
};
_Atomic(bool) g_swapon;

// this thread holds no host address of a page it has not locked
void SwapSafe(struct Machine *m) {
  atomic_store(&m->running, false);
  if (atomic_load(&g_swap.stop)) {
    LOCK(&g_swap.stoplock);
    unassert(!pthread_cond_broadcast(&g_swap.cond));
    UNLOCK(&g_swap.stoplock);
  }
}

// it may, from here on (once an eviction under way is over)
void SwapUnsafe(struct Machine *m) {
  for (;;) {
    atomic_store(&m->running, true);
    if (!atomic_load(&g_swap.stop)) return;
    atomic_store(&m->running, false);
    LOCK(&g_swap.stoplock);
    unassert(!pthread_cond_broadcast(&g_swap.cond));
    while (atomic_load(&g_swap.stop)) {
      unassert(!pthread_cond_wait(&g_swap.cond, &g_swap.stoplock));
    }
    UNLOCK(&g_swap.stoplock);
  }
}

static void SwapResume(void) {
  LOCK(&g_swap.stoplock);
  atomic_store(&g_swap.stop, false);
  unassert(!pthread_cond_broadcast(&g_swap.cond));
  UNLOCK(&g_swap.stoplock);
}

// all other threads safe, and without translations; false = the program is ending
static bool SwapStop(struct Machine *self) {
  int r;
  bool busy;
  struct Dll *e;
  struct Machine *m;
  struct timespec deadline;
  struct System *s = self->system;
  atomic_store(&g_swap.stop, true);
  for (;;) {
    if (atomic_load(&s->killer)) {  // (it may be waiting for this thread)
      SwapResume();
      return false;
    }
    busy = false;
    LOCK(&s->machines_lock);
    for (e = dll_first(s->machines); e; e = dll_next(s->machines, e)) {
      m = MACHINE_CONTAINER(e);
      if (m != self && atomic_load(&m->running)) {
        atomic_store_explicit(&m->attention, true, memory_order_release);
        busy = true;
      }
    }
    UNLOCK(&s->machines_lock);
    if (!busy) break;
    LOCK(&g_swap.stoplock);
    deadline = AddTime(GetTime(), FromMilliseconds(1));
    r = pthread_cond_timedwait(&g_swap.cond, &g_swap.stoplock, &deadline);
    unassert(r == 0 || r == ETIMEDOUT || r == EINTR);
    UNLOCK(&g_swap.stoplock);
  }
  InvalidateSystem(s, true, false);
  return true;
}

// Keeps evictions away from system calls that change the page table other than an entry at a
// time. true = to be given to SwapUnlock
bool SwapLock(void) {
  if (g_machine && atomic_load(&g_swap.owner) == g_machine) return false;
  LOCK(&g_swap.lock);
  atomic_store(&g_swap.owner, g_machine);
  return true;
}

void SwapUnlock(bool locked) {
  if (!locked) return;
  atomic_store(&g_swap.owner, 0);
  UNLOCK(&g_swap.lock);
}

bool IsSwapEntry(u64 entry) {
  return (entry & (PAGE_V | PAGE_RSRV | PAGE_LAZY)) == (PAGE_V | PAGE_RSRV | PAGE_LAZY) &&
         g_lazy[LazySlot(entry)].swap;
}

static u64 SwapIndex(u64 entry) {
  return ((entry & PAGE_TA) >> 12) & (((u64)1 << kLazyPageBits) - 1);
}

// the page of the file that entry stands for is free. Under g_lazy_lock.
static void SwapPut(u64 entry) {
  if (LazySlot(entry) == g_swap.slot) {
    g_swap.used[SwapIndex(entry) / 64] &= ~((u64)1 << (SwapIndex(entry) & 63));
  }
}

// Around fork: parent and child both have entries for the file as it is, so neither writes to
// it again; each starts a new one. This one goes when its last page is read or unmapped.
void SwapSeal(void) {
  int slot;
  LOCK(&g_lazy_lock);
  slot = g_swap.slot;
  g_swap.slot = -1;
  free(g_swap.used);
  g_swap.used = 0;
  g_swap.words = g_swap.next = 0;
  UNLOCK(&g_lazy_lock);
  if (slot != -1) PutLazyRef(slot, 1);
}

#ifdef __wasm__
// Not by syscall(): that can be any system call, so fork too, and asyncify then instruments whatever
// can get here, which is all that touches guest memory (10% slower, swap or no swap)
__attribute__((import_module("wali"), import_name("SYS_memfd_create"))) long long WaliMemfdCreate(
    const char *, int);
__attribute__((import_module("wali"), import_name("SYS_fadvise"))) long long WaliFadvise(
    int, long long, long long, int);
#endif

// "not needed in memory": the walios kernel, whose files are in memory, puts it on the disk
static void SwapToDisk(int fd) {
#ifdef __wasm__
  WaliFadvise(fd, 0, 0, 4 /* POSIX_FADV_DONTNEED */);
#else
  (void)fd;
#endif
}

static bool SwapOpen(void) {
  int fd = -1, own, i;
  if (g_swap.slot != -1) return true;
#ifdef __wasm__
  if ((fd = WaliMemfdCreate("swap", 1 /* MFD_CLOEXEC */)) < 0) fd = -1;
#endif
  if (fd == -1) {
    char tmpl[] = "/tmp/.blink-swap-XXXXXX";
    if ((fd = mkstemp(tmpl)) == -1) return false;
    unlink(tmpl);
  }
  own = fcntl(fd, F_DUPFD_CLOEXEC, kLazyFd);
  if (own == -1) own = fcntl(fd, F_DUPFD_CLOEXEC, 512);  // (a host with a lower limit)
  close(fd);
  if (own == -1) return false;
  LOCK(&g_lazy_lock);
  for (i = 0; i < ARRAYLEN(g_lazy) && g_lazy[i].refs; ++i) (void)0;
  if (i < ARRAYLEN(g_lazy)) {
    memset(&g_lazy[i].st, 0, sizeof(g_lazy[i].st));
    g_lazy[i].st.st_size = (i64)1 << (kLazyPageBits + 12);
    g_lazy[i].fd = own;
    g_lazy[i].refs = 1;
    g_lazy[i].swap = true;
    g_swap.slot = i;
  }
  UNLOCK(&g_lazy_lock);
  if (g_swap.slot != -1) return true;
  close(own);
  return false;
}

// a free page of the file, near the last one; -1 = none. Under g_lazy_lock.
static i64 SwapTake(void) {
  size_t i, n;
  u64 *p, w;
  for (i = 0; i < g_swap.words; ++i) {
    n = (g_swap.next / 64 + i) % g_swap.words;
    w = g_swap.used[n];
    if (!i) w |= ((u64)1 << (g_swap.next & 63)) - 1;
    if (~w) {
      n = n * 64 + bsf(~w);
      goto Found;
    }
  }
  if (g_swap.words && ~g_swap.used[g_swap.next / 64 % g_swap.words]) {
    n = g_swap.next / 64 % g_swap.words;
    n = n * 64 + bsf(~g_swap.used[n]);
    goto Found;
  }
  n = g_swap.words;
  if (n * 64 >= (size_t)1 << (kLazyPageBits - 1)) return -1;
  if (!(p = (u64 *)realloc(g_swap.used, (n * 2 + 64) * 8))) return -1;
  memset(p + n, 0, (n + 64) * 8);
  g_swap.used = p;
  g_swap.words = n * 2 + 64;
  n *= 64;
Found:
  g_swap.used[n / 64] |= (u64)1 << (n & 63);
  g_swap.next = n + 1;
  if (g_swap.next >= g_swap.words * 64) g_swap.next = 0;
  return n;
}

// pages not used since the hand last came by: -> how many. (Used = a translation was made of
// it, see FindPageTableEntry; they are all dropped before each eviction.)
static long SwapPick(struct System *s, struct SwapPage *v, long want) {
  u8 *mi;
  u64 pt;
  int level, laps = 0;
  long n = 0;
  i64 virt = g_swap.hand;
  const u64 kind = PAGE_V | PAGE_U | PAGE_XD | PAGE_HOST;
  while (n < want) {
    if (virt >= 0x800000000000) {
      virt = 0;
      if (++laps == 3) break;
    }
    for (pt = s->cr3, level = 39;; level -= 9) {
      mi = GetPageAddress(s, pt, level == 39) + ((virt >> level) & 511) * 8;
      pt = LoadPte(mi);
      if (level == 12 || !(pt & PAGE_V) || (pt & PAGE_PS)) break;
    }
    if (level > 12) {
      virt = (virt & -((i64)1 << level)) + ((i64)1 << level);
      continue;
    }
    do {
      pt = LoadPte(mi);
      // private memory, and not code: what is decoded or translated of that isn't looked up again
      if ((pt & (kind | PAGE_RSRV | PAGE_MAP | PAGE_MUG | PAGE_LOCKS)) == kind
#ifdef BLINK_WINDOW
          && !IsAtSlot(virt, pt)
#endif
      ) {
        if ((pt & PAGE_ACC) && laps < 2) {
          CasPte(mi, pt, pt & ~PAGE_ACC);
        } else {
          v[n].pslot = mi;
          v[n].was = pt;
          ++n;
        }
      }
      mi += 8;
      virt += 4096;
    } while ((virt & 0x1fffff) && n < want);
  }
  g_swap.hand = virt;
  return n;
}

static bool IsZeroPage(const u8 *p) {
  int i;
  u64 x;
  for (i = 0; i < 4096; i += 8) {
    memcpy(&x, p + i, 8);
    if (x) return false;
  }
  return true;
}

// n pages, one after the other in the file, whose bytes are in g_swap.buf
static bool SwapWrite(struct System *s, struct SwapPage *v, int n) {
  u64 pt;
  int i, fd;
  bool kept;
  ssize_t rc;
  size_t got = 0, size = (size_t)n * 4096;
  if (!n) return true;
  fd = g_lazy[LazySlot(v[0].now)].fd;
  while (got < size) {
    rc = pwrite(fd, g_swap.buf + got, size - got, ((off_t)SwapIndex(v[0].now) << 12) + got);
    if (rc > 0) {
      got += rc;
    } else if (!(rc == -1 && errno == EINTR)) {
      break;
    }
  }
  for (i = 0; i < n; ++i) {
    kept = false;
    if (got < size) {  // no room: the page stays (unless it was unmapped meanwhile)
      for (;;) {
        pt = LoadPte(v[i].pslot);
        if (!(pt & PAGE_LAZY) || ((pt ^ v[i].now) & PAGE_TA)) break;
        if (CasPte(v[i].pslot, pt,
                   (pt & ~(PAGE_TA | PAGE_RSRV | PAGE_LAZY)) |
                       (v[i].was & (PAGE_TA | PAGE_HOST)))) {
          PutLazyPage(pt);
          s->memstat.committed += 1;
          s->memstat.reserved -= 1;
          s->rss += 1;
          kept = true;
          break;
        }
      }
    }
    if (!kept) {
      ClearPage(FindHostPage(v[i].was));
      FreeAnonymousPage(s, FindHostPage(v[i].was));
    }
  }
  return got == size;
}

static bool SwapEvict(struct System *s) {
  u8 *page;
  int k = 0;
  u64 entry;
  bool ok = true;
  long i, n, gone = 0;
  i64 idx = -1, last = -1;
  struct SwapPage *v = g_swap.pages;
  if (!(n = SwapPick(s, v, g_swap.batch))) return false;
  LOCK(&g_lazy_lock);
  g_lazy[g_swap.slot].refs += n;
  UNLOCK(&g_lazy_lock);
  for (i = 0; i < n && ok; ++i) {
    if (idx == -1) {
      LOCK(&g_lazy_lock);
      idx = SwapTake();
      UNLOCK(&g_lazy_lock);
      if (idx == -1) break;
    }
    if (k && (k == kSwapPages || idx != last + 1)) {
      ok = SwapWrite(s, v + i - k, k);
      k = 0;
      if (!ok) break;
    }
    entry = (v[i].was & ~(PAGE_TA | PAGE_HOST | PAGE_ACC)) | PAGE_RSRV | PAGE_LAZY |
            (u64)g_swap.slot << (12 + kLazyPageBits) | (u64)idx << 12;
    if (!CasPte(v[i].pslot, v[i].was, entry)) {  // a system call has it: it stays
      if (k) {
        ok = SwapWrite(s, v + i - k, k);
        k = 0;
      }
      continue;
    }
    ++gone;
    s->memstat.committed -= 1;
    s->memstat.reserved += 1;
    s->rss -= 1;
    page = FindHostPage(v[i].was);
    if (IsZeroPage(page) && CasPte(v[i].pslot, entry, entry & ~(PAGE_TA | PAGE_LAZY))) {
      FreeAnonymousPage(s, page);
      LOCK(&g_lazy_lock);  // (its place goes to the next one)
      --g_lazy[g_swap.slot].refs;
      UNLOCK(&g_lazy_lock);
      if (k) {
        ok = SwapWrite(s, v + i - k, k);
        k = 0;
      }
      continue;
    }
    v[i].now = entry;
    memcpy(g_swap.buf + k * 4096, page, 4096);
    ++k;
    last = idx;
    idx = -1;
  }
  if (k && !SwapWrite(s, v + i - k, k)) ok = false;
  LOCK(&g_lazy_lock);
  if (idx != -1) {
    g_swap.used[idx / 64] &= ~((u64)1 << (idx & 63));
    g_swap.next = idx;
  }
  UNLOCK(&g_lazy_lock);
  if (n - gone) PutLazyRef(g_swap.slot, n - gone);
  SwapToDisk(g_lazy[g_swap.slot].fd);
  return ok && gone;
}

static void AddPages(u8 *p, long n) {
  long i;
  struct HostPage *h;
  LOCK(&g_allocator.lock);
  for (i = n; i--;) {
    unassert((h = NewHostPage()));
    h->page = p + i * 4096;
    h->next = g_allocator.pages;
    g_allocator.pages = h;
  }
  g_allocator.free += n;
  g_swap.total += n;
  UNLOCK(&g_allocator.lock);
}

// makes room; the caller is safe
static bool SwapOut(struct Machine *m) {
  void *p;
  bool ok = true;
  int err = errno;
  static bool said;
  struct timespec now;
  bool locked = SwapLock();
  if (!locked) return false;
  if (g_allocator.free < g_swap.low * 2) {
    // the host may have memory again, now that another program has ended
    now = GetTime();
    if (CompareTime(now, g_swap.retry) >= 0) {
      g_swap.retry = AddTime(now, FromMilliseconds(1000));
      if ((p = AllocateBig(g_swap.sparelen, PROT_READ | PROT_WRITE,
                           MAP_ANONYMOUS_ | MAP_PRIVATE, -1, 0))) {
        FreeBig(p, g_swap.sparelen);
        if ((p = AllocateBig(g_swap.batch * 4096, PROT_READ | PROT_WRITE,
                             MAP_ANONYMOUS_ | MAP_PRIVATE, -1, 0))) {
          AddPages((u8 *)p, g_swap.batch);
          goto Done;
        }
      }
    }
    ok = false;
    if (SwapOpen() && SwapStop(m)) {
      ok = SwapEvict(m->system);
      SwapResume();
    }
    if (!ok && !said) {
      said = true;
      ERRF("no room to swap: %s", DescribeHostErrno(errno));
    }
  }
Done:
  SwapUnlock(locked);
  errno = err;
  return ok;
}

// few pages are left
static void SwapWanted(void) {
  struct Machine *m = g_machine;
  if (!m || atomic_load(&g_swap.owner) == m) return;
  if (atomic_load(&m->running) || m->nofault) {
    atomic_store(&g_swap.want, true);
    atomic_store_explicit(&m->attention, true, memory_order_release);
  } else if (m->insyscall) {
    SwapOut(m);
  }
}

// before a swapped page is read in by a system call, which keeps evictions away meanwhile
void SwapRoom(void) {
  if (g_allocator.free < g_swap.low) SwapWanted();
}

// between two instructions
void SwapPoint(struct Machine *m) {
  if (m->insyscall) return;
  if (atomic_load(&g_swap.want) || atomic_load(&g_swap.stop)) {
    SwapSafe(m);
    if (atomic_exchange(&g_swap.want, false)) SwapOut(m);
    SwapUnsafe(m);
  }
}

// BLINK_SWAP_AT=<MB>: as if the host had no more than that (tests)
static long SwapAt(void) {
  static long at = -1;
  const char *e;
  if (at == -1) at = (e = getenv("BLINK_SWAP_AT")) ? atol(e) * 256 : 0;
  return at;
}

// The host has no more memory: swap from here on, with what was kept for it.
static bool SwapStart(void) {
  u8 *p;
  long n;
  bool ok = false;
  LOCK(&g_swap.stoplock);
  if (atomic_load(&g_swapon)) {
    ok = g_allocator.free > 0;  // another thread was here first
  } else if (g_swap.spare) {
    FreeBig(g_swap.spare, g_swap.sparelen);
    g_swap.spare = 0;
    n = g_swap.sparelen / 4096 / 4;  // the rest is for the emulator itself
    if ((p = (u8 *)AllocateBig(n * 4096, PROT_READ | PROT_WRITE,
                               MAP_ANONYMOUS_ | MAP_PRIVATE, -1, 0))) {
      g_swap.batch = MIN(n / 2, 4096);
      g_swap.low = MIN(n / 4, 2048);
      if ((g_swap.buf = (u8 *)malloc(kSwapPages * 4096)) &&
          (g_swap.pages = (struct SwapPage *)malloc(g_swap.batch * sizeof(*g_swap.pages)))) {
        AddPages(p, n);
        atomic_store(&g_swapon, true);
        ok = true;
      } else {
        free(g_swap.buf);
        FreeBig(p, n * 4096);
      }
    }
  }
  UNLOCK(&g_swap.stoplock);
  return ok;
}

// keep a sixteenth of the program's memory (from 64 MB on) out of its reach
static void SwapSpare(void) {
  void *p;
  size_t want;
  if (atomic_load_explicit(&g_swapon, memory_order_relaxed)) return;
  if (g_swap.total < 16384 || g_swap.sparelen / 4096 * 32 > g_swap.total) return;
  LOCK(&g_swap.stoplock);
  want = ROUNDUP((size_t)g_swap.total * 4096 / 16, 65536);
  if (!atomic_load(&g_swapon) && g_swap.sparelen < want &&
      (p = AllocateBig(want, PROT_READ | PROT_WRITE, MAP_ANONYMOUS_ | MAP_PRIVATE, -1, 0))) {
    FreeBig(g_swap.spare, g_swap.sparelen);
    g_swap.spare = p;
    g_swap.sparelen = want;
  }
  UNLOCK(&g_swap.stoplock);
}

u64 AllocateAnonymousPage(struct System *s) {
  u8 *page;
  size_t i, n = 64;
  struct HostPage *h;
  if (UNLIKELY(atomic_load_explicit(&g_swapon, memory_order_relaxed)) &&
      g_allocator.free < g_swap.low) {
    SwapWanted();
  }
  for (;;) {
    LOCK(&g_allocator.lock);
    if ((h = g_allocator.pages)) {
      g_allocator.pages = h->next;
      --g_allocator.free;
      UNLOCK(&g_allocator.lock);
      break;
    }
    UNLOCK(&g_allocator.lock);
    if ((!SwapAt() || g_swap.total < SwapAt() || atomic_load(&g_swapon)) &&
        (page = (u8 *)AllocateBig(n * 4096, PROT_READ | PROT_WRITE,
                                  MAP_ANONYMOUS_ | MAP_PRIVATE, -1, 0))) {
      AddPages(page, n);
      SwapSpare();
    } else if (!SwapStart()) {
      return -1;
    }
  }
  page = h->page;
  FreeHostPage(h);
  s->rss += 1;
  i = TrackHostPage(page);
  unassert(!(i & ~PAGE_TA));
  return i | PAGE_HOST | PAGE_U | PAGE_RW | PAGE_V;
}

u64 AllocatePageTable(struct System *s) {
  u64 res;
  if ((res = AllocateAnonymousPage(s)) != -1) {
    s->memstat.tables += 1;
    res &= ~PAGE_U;
  }
  return res;
}

bool IsValidAddrSize(i64 virt, i64 size) {
  virt = (i64)((u64)virt << 16) >> 16;
  return size > 0 &&                 //
         !(virt & 4095) &&           //
         virt >= -0x800000000000 &&  //
         virt < 0x800000000000 &&    //
         size <= 0x1000000000000 &&  //
         virt + size <= 0x800000000000;
}

void InvalidateSystem(struct System *s, bool tlb, bool icache) {
  struct Dll *e;
  struct Machine *m;
  if (tlb || icache) {
    LOCK(&s->machines_lock);
    for (e = dll_first(s->machines); e; e = dll_next(s->machines, e)) {
      m = MACHINE_CONTAINER(e);
      if (tlb) {
        atomic_store_explicit(&m->invalidated, true, memory_order_release);
      }
      if (icache) {
        atomic_store_explicit(&m->opcache->resetall, true, memory_order_release);
        atomic_store_explicit(&m->codestale, true,
                              memory_order_release);
      }
    }
    UNLOCK(&s->machines_lock);
  }
}

struct FileMap *AddFileMap(struct System *s, i64 virt, i64 size,
                           const char *path, u64 offset) {
  struct FileMap *fm;
  size_t pages, words;
  if (!path) return 0;
  if ((fm = (struct FileMap *)calloc(1, sizeof(struct FileMap)))) {
    fm->virt = virt;
    fm->size = size;
    fm->path = strdup(path);
    fm->offset = offset;
    pages = ROUNDUP(size, 4096) / 4096;
    words = ROUNDUP(pages, 64) / 64;
    if (fm->path && (fm->present = (u64 *)malloc(words * sizeof(u64)))) {
      memset(fm->present, -1, pages / 64 * sizeof(u64));
      if (pages % 64) {
        fm->present[pages / 64] = ((u64)1 << (pages % 64)) - 1;
      }
      fm->pages = pages;
      dll_init(&fm->elem);
      dll_make_first(&s->filemaps, &fm->elem);
      ELF_LOGF("AddFileMap(%#" PRIx64 ", %#" PRIx64 ", %s, %#" PRIx64 ")", virt,
               size, path, offset);
      return fm;
    }
  }
  FreeFileMap(fm);
  return 0;
}

static void AddFileMapViaMap(struct System *s, i64 virt, i64 size, int fildes,
                             u64 offset) {
  char *path;
  struct Fd *fd;
  struct FileMap *fm;
  LOCK(&s->fds.lock);
  path = (fd = GetFd(&s->fds, fildes)) && fd->path ? strdup(fd->path) : 0;
  UNLOCK(&s->fds.lock);
  fm = AddFileMap(s, virt, size, path, offset);
  free(path);
  if (fm && s->dis && s->onfilemap) {
    s->onfilemap(s, fm);
  }
}

struct FileMap *GetFileMap(struct System *s, i64 virt) {
  u64 i;
  struct Dll *e;
  struct FileMap *fm;
  for (e = dll_first(s->filemaps); e; e = dll_next(s->filemaps, e)) {
    fm = FILEMAP_CONTAINER(e);
    if (virt >= fm->virt && virt < fm->virt + fm->size) {
      i = virt - fm->virt;
      i /= 4096;
      if (fm->present[i / 64] & ((u64)1 << (i % 64))) {
        return fm;
      }
    }
  }
  return 0;
}

static void UnmarkFilePage(struct System *s, i64 virt) {
  u64 i;
  bool lru;
  struct Dll *e;
  struct FileMap *fm;
  lru = false;
  for (e = dll_first(s->filemaps); e; e = dll_next(s->filemaps, e)) {
    fm = FILEMAP_CONTAINER(e);
    if (virt >= fm->virt && virt < fm->virt + fm->size) {
      unassert(fm->pages);
      i = virt - fm->virt;
      i /= 4096;
      if (fm->present[i / 64] & ((u64)1 << (i % 64))) {
        fm->present[i / 64] &= ~((u64)1 << (i % 64));
        if (!--fm->pages) {
          dll_remove(&s->filemaps, e);
          FreeFileMap(fm);
        } else if (lru) {
          dll_remove(&s->filemaps, e);
          dll_make_first(&s->filemaps, e);
        }
        break;
      }
    }
    lru = true;
  }
}

static void WaitForPageToNotBeLocked(struct System *s, i64 virt, u8 *pte) {
  unassert(g_machine);
#ifdef DEBUG
  unassert(!IsOrphan(g_machine));
  unassert(!HasPageLock(g_machine, virt & -4096));
#endif
  LOCK(&s->pagelocks_lock);
  while (LoadPte(pte) & PAGE_LOCKS) {
    unassert(!pthread_cond_wait(&s->pagelocks_cond, &s->pagelocks_lock));
  }
  UNLOCK(&s->pagelocks_lock);
}

// Shared file maps of one process, by file and range. A second guest map of a range already mapped points its pages into the
// same host memory, as Linux's page cache does: two host maps of one file are separate memories on a host whose shared maps
// are copies merged at system calls (Penguin's adapter), so one map did not see what the other wrote (Chromium in one process
// maps each Mojo shared buffer twice, once per end). A host map is unmapped when its last guest page goes. Under mmap_lock.
static struct SharedRun {
  dev_t dev;
  ino_t ino;
  i64 off, len;  // file range of host[0, len)
  u8 *host, *base;
  long baselen, pages;
} g_sruns[256];

static struct SharedRun *FindSharedRun(int fd, i64 off, i64 len) {
  int i;
  struct stat st;
  if (fd == -1 || VfsFstat(fd, &st) == -1) return 0;
  for (i = 0; i < ARRAYLEN(g_sruns); ++i) {
    if (g_sruns[i].host && g_sruns[i].dev == st.st_dev &&
        g_sruns[i].ino == st.st_ino && off >= g_sruns[i].off &&
        off + len <= g_sruns[i].off + g_sruns[i].len) {
      return g_sruns + i;
    }
  }
  return 0;
}

static void AddSharedRun(int fd, i64 off, i64 len, u8 *host, u8 *base,
                         long baselen, long pages) {
  int i;
  struct stat st;
  if (fd == -1 || VfsFstat(fd, &st) == -1) return;
  for (i = 0; i < ARRAYLEN(g_sruns); ++i) {
    if (!g_sruns[i].host) {
      g_sruns[i].dev = st.st_dev;
      g_sruns[i].ino = st.st_ino;
      g_sruns[i].off = off;
      g_sruns[i].len = len;
      g_sruns[i].host = host;
      g_sruns[i].base = base;
      g_sruns[i].baselen = baselen;
      g_sruns[i].pages = pages;
      return;
    }
  }
}

// BLINK_CHECKPTE: before host memory behind guest pages is unmapped, no other guest page may
// still point into it (else the guest writes into whatever the host reuses it for)
static long ScanPtes(struct System *s, u64 pt, int level, i64 base, u8 *lo, u8 *hi,
                     i64 except, const char *who) {
  long n = 0;
  unsigned i;
  u64 e;
  i64 v;
  u8 *t = GetPageAddress(s, pt, level == 39), *h;
  for (i = 0; i < 512; ++i) {
    e = LoadPte(t + i * 8);
    if (!(e & PAGE_V)) continue;
    v = base | ((i64)i << level);
    if (level == 21 && IsReserve2M(e)) continue;
    if (level > 12) {
      n += ScanPtes(s, e, level - 9, v, lo, hi, except, who);
    } else if ((e & PAGE_HOST) && !(e & PAGE_RSRV) && v != except) {
      h = FindHostPage(e);
      if (h >= lo && h < hi) {
        if (n < 8) {
          LOGF("CheckPte %s: guest page %#" PRIx64 " (pte %#" PRIx64 ") -> host %p, in [%p,%p) being unmapped (freeing %#" PRIx64 ")",
               who, v, e, (void *)h, (void *)lo, (void *)hi, except);
        }
        ++n;
      }
    }
  }
  return n;
}
// BLINK_QUARANTINE: host memory behind guest pages is not unmapped but filled with 0xa5 and
// kept; QuarantineCheck() reports the first one written to afterwards (a stale translation)
static struct Quarantined {
  u8 *p;
  long len;
  i64 virt;
  int tid;
  bool reported;
} g_quar[4096];
static int g_nquar;
static pthread_mutex_t g_quar_lock = PTHREAD_MUTEX_INITIALIZER;
static bool Quarantine(u8 *p, long len, i64 virt) {
  static int on = -1;
  bool ok = false;
  if (on < 0) on = !!getenv("BLINK_QUARANTINE");
  if (!on) return false;
  pthread_mutex_lock(&g_quar_lock);
  if (g_nquar < (int)ARRAYLEN(g_quar)) {
    memset(p, 0xa5, len);
    g_quar[g_nquar].p = p;
    g_quar[g_nquar].len = len;
    g_quar[g_nquar].virt = virt;
    g_quar[g_nquar].tid = g_machine ? g_machine->tid : -1;
    g_quar[g_nquar].reported = false;
    ++g_nquar;
    ok = true;
  }
  pthread_mutex_unlock(&g_quar_lock);
  return ok;
}
void QuarantineCheck(const char *where) {
  int i, n;
  long k;
  pthread_mutex_lock(&g_quar_lock);
  n = g_nquar;
  pthread_mutex_unlock(&g_quar_lock);
  for (i = 0; i < n; ++i) {
    if (g_quar[i].reported) continue;
    for (k = 0; k < g_quar[i].len; ++k) {
      if (g_quar[i].p[k] != 0xa5) {
        const u8 *b = g_quar[i].p + (k & ~15);
        g_quar[i].reported = true;
        LOGF("Quarantine (%s): host %p (guest %#" PRIx64 ", unmapped by tid %d, %ld bytes) written at +%#lx: "
             "%02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x %02x%02x%02x%02x",
             where, (void *)g_quar[i].p, g_quar[i].virt, g_quar[i].tid, g_quar[i].len, k,
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
        break;
      }
    }
  }
}

static void CheckNoPteInto(struct System *s, u8 *lo, u8 *hi, i64 except, const char *who) {
  static int on = -1;
  if (on < 0) on = !!getenv("BLINK_CHECKPTE");
  if (!on) return;
  if (ScanPtes(s, s->cr3, 39, 0, lo, hi, except, who)) abort();
}

// true if the page belonged to a shared run (unmapped with its last page)
static bool PutSharedRunPage(struct System *s, i64 virt, u8 *real) {
  int i;
  for (i = 0; i < ARRAYLEN(g_sruns); ++i) {
    if (g_sruns[i].host && real >= g_sruns[i].host &&
        real < g_sruns[i].host + g_sruns[i].len) {
      if (!--g_sruns[i].pages) {
        CheckNoPteInto(s, g_sruns[i].base, g_sruns[i].base + g_sruns[i].baselen, virt, "shared run");
        if (Quarantine(g_sruns[i].base, g_sruns[i].baselen, virt)) {
          g_sruns[i].host = 0;
          return true;
        }
        unassert(!Munmap(g_sruns[i].base, g_sruns[i].baselen));
        g_sruns[i].host = 0;
      }
      return true;
    }
  }
  return false;
}

static bool FreePage(struct System *s, i64 virt, u64 entry, u64 size,
                     bool *executable_code_was_made_non_executable,
                     long *rss_delta) {
  u8 *page;
  long pagesize;
  unassert(entry & PAGE_V);
  if (entry & PAGE_FILE) UnmarkFilePage(s, virt);
  if (!(entry & PAGE_XD) && (entry & (PAGE_RSRV | PAGE_SHM)) != PAGE_RSRV) {
    *executable_code_was_made_non_executable = true;
#ifndef DISABLE_JIT
    if (!IsJitDisabled(&s->jit)) {
      ResetJitPage(&s->jit, virt);
    }
#endif
  }
  if (entry & PAGE_SHM) {
    s->memstat.reserved -= 1;
    LiveUnmap(entry, virt);
    return false;
  }
  if ((entry & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) == PAGE_HOST) {
    unassert(~entry & PAGE_RSRV);
    s->memstat.committed -= 1;
#ifdef BLINK_WINDOW
    if (IsAtSlot(virt, entry)) {
      WindowWritten(virt & -4096);
      SetLive(virt & -4096, false);
      SlotPoison(virt & -4096, false);
      --*rss_delta;
      return false;
    }
#endif
    ClearPage((page = FindHostPage(entry)));
    FreeAnonymousPage(s, page);
    --*rss_delta;
    return false;
  } else if ((entry & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
             (PAGE_HOST | PAGE_MAP | PAGE_MUG)) {
    u8 *real, *mug;
    pagesize = FLAG_pagesize;
    real = mug = FindHostPage(entry);
    // only this 4 KiB: a shared page is part of a map of its whole range (above), and walking back to the
    // host's page size (64 KiB on a wasm host) would unmap its neighbours
    (void)pagesize;
    if (!PutSharedRunPage(s, virt, real)) {
      CheckNoPteInto(s, (u8 *)((uintptr_t)real & ~(uintptr_t)4095),
                     (u8 *)((uintptr_t)real & ~(uintptr_t)4095) + 4096, virt, "page");
      if (!Quarantine((u8 *)((uintptr_t)real & ~(uintptr_t)4095), 4096, virt))
      unassert(!Munmap((u8 *)((uintptr_t)real & ~(uintptr_t)4095), 4096));
    }
    if (entry & PAGE_RSRV) {
      s->memstat.reserved -= 1;
    } else {
      s->memstat.committed -= 1;
      --*rss_delta;
    }
    return false;
  } else if ((entry & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
             (PAGE_HOST | PAGE_MAP)) {
    unassert(!(entry & PAGE_RSRV));
    s->memstat.committed -= 1;
    --*rss_delta;
    return true;  // call is responsible for freeing
  } else if (entry & PAGE_RSRV) {
    s->memstat.reserved -= 1;
    if (entry & PAGE_LAZY) PutLazyPage(entry);
    return false;
  } else {
    unassert(!"impossible memory");
    return false;
  }
}

static void AddPageToRanges(struct ContiguousMemoryRanges *ranges, i64 virt,
                            i64 end) {
  if (!(ranges->i && ranges->p[ranges->i - 1].b == virt)) {
    if (ranges->i == ranges->n) {
      if (ranges->n) {
        ranges->n += ranges->n >> 1;
      } else {
        ranges->n = 8;
      }
      unassert(ranges->p = (struct ContiguousMemoryRange *)realloc(
                   ranges->p, ranges->n * sizeof(*ranges->p)));
    }
    ranges->p[ranges->i++].a = virt;
  }
  ranges->p[ranges->i - 1].b = virt + MIN(4096, end - virt);
}

// removes page table entries. anonymous pages will be added to the
// system's free list. mug pages will be freed one by one. linear pages
// won't be freed, and will instead have their intervals pooled in the
// ranges data structure; the caller is responsible for freeing those.
static void RemoveVirtual(struct System *s, i64 virt, i64 size,
                          struct ContiguousMemoryRanges *ranges,
                          bool *executable_code_was_made_non_executable,
                          bool *address_space_was_mutated,  //
                          long *vss_delta, long *rss_delta) {
  i64 end;
  u64 i, pt;
  u8 *pp, *pde;
  unsigned pi, p1;
  unassert(!(virt & 4095));
  MEM_LOGF("RemoveVirtual(%#" PRIx64 ", %#" PRIx64 ")", virt, size);
  // (virt goes to the start of the next entry: it may be in the middle of an empty one)
  for (pde = 0, end = virt + size; virt < end;
       virt = (virt & -((i64)1 << i)) + ((i64)1 << i)) {
    for (pt = s->cr3, i = 39;; i -= 9) {
      pi = p1 = (virt >> i) & 511;
      pp = GetPageAddress(s, pt, i == 39) + pi * 8;
      if (i == 12 + 9) pde = pp;
      pt = LoadPte(pp);
      while (i == 21 && IsReserve2M(pt)) {
        if (!IsWhole2M(virt, end)) {
          if ((pt = SplitReserve(s, pp, pt)) == (u64)-1) {
            WriteErrorString("munmap() crisis: ran out of page table memory\n");
            exit(250);
          }
        } else if (CasPte(pp, pt, 0)) {
          pt = 0;
          s->memstat.reserved -= 512;
          *vss_delta -= 512;
          *address_space_was_mutated = true;
        } else {
          pt = LoadPte(pp);
        }
      }
      if (i > 12 && !(pt & PAGE_V)) break;
      if (i > 12) continue;
    LastLevel:
      if (pt & PAGE_V) {
        for (;;) {
          if (pt & PAGE_LOCKS) {
            WaitForPageToNotBeLocked(s, virt, pp);
          } else if (CasPte(pp, pt, 0)) {
            break;
          }
          pt = LoadPte(pp);
          unassert(pt & PAGE_V);
        }
        if (FreePage(s, virt, pt, MIN(4096, end - virt),
                     executable_code_was_made_non_executable, rss_delta) &&
            HasLinearMapping()) {
          AddPageToRanges(ranges, virt, end);
        }
#ifdef BLINK_WINDOW
        if (WindowOwns(virt, 4096)) WindowMark(virt, 4096, true);
#endif
        *address_space_was_mutated = true;
        --*vss_delta;
      }
      if (virt + 4096 < end && pi < 511) {
        pi += 1;
        pp += 8;
        pt = LoadPte(pp);
        virt += 4096;
        goto LastLevel;
      } else if (!p1 && pi == 511) {
        // when more than 512*4096 bytes are being unmapped, we
        // opportunistically unmap page directories too, if the
        // requested interval overlaps an entire page table. we
        // guarantee safety because mmap_lock is held, which is
        // required to create/remove (but not edit) the entries
        // therefore if we observed all entries are zero we can
        // say for certain it's safe to free. the only question
        // becomes readers like FindPageTableEntry() that still
        // crawl an old pointer to a free page table. free page
        // tables may be crawled because they always get zero'd
        // before being put into a freelist fifo that cools off
        bool locked = SwapLock();
        FreePageTable(s, GetPageAddress(s, LoadPte(pde), i == 39));
        StorePte(pde, 0);
        SwapUnlock(locked);
      }
      break;
    }
  }
}

#define EXIT_FAILURE_MMAP_PANIC 250

_Noreturn static void PanicDueToMmap(void) {
#ifndef NDEBUG
  WriteErrorString(
      "unrecoverable mmap() crisis: see log for further details\n");
#else
  WriteErrorString(
      "unrecoverable mmap() crisis: Blink was built with NDEBUG\n");
#endif
  exit(EXIT_FAILURE_MMAP_PANIC);
}

static int FailDueToHostAlignment(i64 virt, long pagesize, const char *kind) {
  LOGF("app chose mmap %s (%#" PRIx64 ") that's not aligned "
       "to the platform page size (%#lx) while using linear mode "
       "(try using `blink -m`)",
       kind, virt, pagesize);
  return einval();
}

static int DetermineHostProtection(int prot) {
  int sysprot;
  // blink never executes guest memory on metal
  sysprot = prot & ~PROT_EXEC;
  // when memory is being fully virtualized,
  // blink will check permissions on its own
  // note we can't force write permission in
  // some cases such as shared file mappings
  if (!HasLinearMapping()) {
    sysprot |= PROT_READ;
  }
  return sysprot;
}

i64 ReserveVirtual(struct System *s, i64 virt, i64 size, u64 flags, int fd,
                   i64 offset, bool shared, bool fixedmap) {
  u8 *mi;
  int demand;
  int method;
  i64 result;
  bool mutated;
  void *got, *want;
  long i, pagesize;
  int prot, sysprot;
  long vss_delta, rss_delta;
  i64 ti, pt, end, pages, level, entry;
  bool executable_code_was_made_non_executable;
  struct ContiguousMemoryRanges ranges;

  // we determine these
  unassert(!(flags & PAGE_TA));
  unassert(!(flags & PAGE_MAP));
  unassert(!(flags & PAGE_HOST));
  unassert(!(flags & PAGE_RSRV));
  unassert(s->mode.omode == XED_MODE_LONG);

  // determine memory protection
  u32 seg;
  u64 live = 0;  // of the next page: its segment and place there (live.c)
  prot = GetProtection(flags);
  sysprot = DetermineHostProtection(prot);

  MEM_LOGF("ReserveVirtual(%#" PRIx64 ", %#" PRIx64 ", %s)", virt, size,
           DescribeProt(prot));

  if (!IsValidAddrSize(virt, size)) {
    LOGF("mmap(addr=%#" PRIx64 ", size=%#" PRIx64 ") is not a legal mapping",
         virt, size);
    return einval();
  }

  if (fd != -1 && (offset & 4095)) {
    LOGF("mmap(offset=%#" PRIx64 ") isn't 4096-byte page aligned", offset);
    return einval();
  }

  pagesize = FLAG_pagesize;

#ifdef BLINK_WINDOW
  bool mine = WindowOwns(virt, size);
  bool slots = mine && !shared && (flags & PAGE_U) && (fd == -1 || IsElfFile(fd));
  if (!mine && (u64)virt < kWindowSize) WindowOff(s, virt);
#else
  const bool mine = false, slots = false;
#endif

  if (HasLinearMapping()) {
    if (virt & (pagesize - 1)) {
      return FailDueToHostAlignment(virt, pagesize, "address");
    }
    if (offset & (pagesize - 1)) {
      return FailDueToHostAlignment(offset, pagesize, "file offset");
    }
  }

  // remove existing mapping
  vss_delta = 0;
  rss_delta = 0;
  mutated = false;
  executable_code_was_made_non_executable = false;
  pages = ROUNDUP(size, 4096) / 4096;
  if (HasLinearMapping() && FLAG_vabits <= 47) {
    if (fixedmap) {
      method = MAP_FIXED;
    } else if (virt) {
      method = MAP_DEMAND;
    } else {
      method = 0;
    }
  } else {
    if (FLAG_vabits <= 47) {
      demand = MAP_DEMAND;
    } else {
      demand = MAP_FIXED;
    }
    memset(&ranges, 0, sizeof(ranges));
    RemoveVirtual(s, virt, size, &ranges,
                  &executable_code_was_made_non_executable, &mutated,
                  &vss_delta, &rss_delta);
    if (ranges.i) {
      // linear mappings exist within the requested interval
      if (ranges.i == 1 &&          //
          ranges.p[0].a == virt &&  //
          ranges.p[0].b == virt + size) {
        // it should be 100% safe to let the kernel blow it away
        method = MAP_FIXED;
      } else {
        // holes exist; try to create a greenfield
        for (i = 0; i < ranges.i; ++i) {
          Munmap(ToHost(ranges.p[i].a), ranges.p[i].b - ranges.p[i].a);
          mutated = true;
        }
        // errors in Munmap() should propagate to Mmap() below
        method = demand;
      }
      free(ranges.p);
    } else {
      // requested interval should be a greenfield
      method = demand;
    }
  }

  if (HasLinearMapping()) {
    // create a linear mapping. doing this runs the risk of destroying
    // things the kernel put into our address space that blink doesn't
    // know about. systems like linux and freebsd have a feature which
    // lets us report a friendly error to the user, when that happens.
    // the solution is most likely to rebuild with -Wl,-Ttext-segment=
    // please note we need to take off the seatbelt after an execve().
    errno = 0;
    want = virt ? ToHost(virt) : 0;
    if ((got = Mmap(want, size, sysprot,                    //
                    (method |                               //
                     (fd == -1 ? MAP_ANONYMOUS_ : 0) |      //
                     (shared ? MAP_SHARED : MAP_PRIVATE)),  //
                    fd, offset, "linear")) != want) {
      if (got == MAP_FAILED && errno == ENOMEM && !mutated) {
        LOGF("host system returned ENOMEM");
        return -1;
      } else if (got != MAP_FAILED && !want) {
        virt = ToGuest(got);
        unassert(IsValidAddrSize(virt, size));
      } else {
        ERRF("mmap(%#" PRIx64 "[%p], %#" PRIx64 ")"
             " -> %#" PRIx64 "[%p] crisis: %s",
             virt, want, size, ToGuest(got), got,
             (method == MAP_DEMAND && errno == MAP_DENIED)
                 ? "requested memory overlapped blink image or system memory. "
                   "try using `blink -m` to disable memory optimizations, or "
                   "try compiling blink using -Wl,--image-base=0x23000000 or "
                   "possibly -Wl,-Ttext-segment=0x23000000 in LDFLAGS"
                 : DescribeHostErrno(errno));
        PanicDueToMmap();
      }
    }
    s->memstat.committed += pages;
    flags |= PAGE_HOST | PAGE_MAP;
    vss_delta += pages;
    rss_delta += pages;
  } else if (shared && (fd == -1 || !FindSharedRun(fd, offset, ROUNDUP(size, 4096))) &&
             (seg = LiveSegment(fd, fd == -1 ? 0 : offset, size, prot))) {
    vss_delta += pages;
    s->memstat.reserved += pages;
    flags |= PAGE_SHM | PAGE_RSRV;
    live = (u64)seg << 34 | (fd == -1 ? 0 : offset);
  } else if (slots) {
    vss_delta += pages;
    rss_delta += pages;
    s->memstat.committed += pages;
  } else if (fd != -1 && !shared && (seg = LiveSegment(fd, offset, size, LIVE_EXISTING))) {
    // (Linux shows what others store through their shared maps in a private one until it is
    // written to, and Wine depends on it)
    vss_delta += pages;
    s->memstat.reserved += pages;
    flags |= PAGE_SHM | PAGE_COW | PAGE_RSRV;
    live = (u64)seg << 34 | offset;
  } else if (fd != -1 || shared) {
    vss_delta += pages;
    s->memstat.reserved += pages;
    flags |= PAGE_HOST | PAGE_MAP | PAGE_MUG | PAGE_RSRV;
  } else {
    flags |= PAGE_RSRV;
    vss_delta += pages;
    s->memstat.reserved += pages;
  }

  MEM_LOGF("reserving virtual [%#" PRIx64 ",%#" PRIx64 ") w/ %" PRId64 " kb",
           virt, virt + size, size / 1024);

  // create a filemap object
  if (fd != -1 && !(flags & PAGE_FILE)) {
    flags |= PAGE_FILE;
    AddFileMapViaMap(s, virt, size, fd, offset);
  }

  int lazy = -1;
  i64 offset0 = offset;
  (void)offset0;
  if (fd != -1 && !shared && !slots) lazy = GetLazyFile(fd, offset, pages);

  // a shared map is ONE host map of the whole range, its guest pages pointing into it: a host map per 4 KiB page
  // ran out of the host's shared-map slots (Penguin's adapter keeps 56 per process: Chromium's shared memory)
  u8 *srun = 0;
  u64 srunvirt = 0;
  bool replaced = false;
  // add pml4t entries ensuring intermediary tables exist
  for (result = virt, end = virt + size;;) {
    for (pt = s->cr3, level = 39; level >= 12; level -= 9) {
      ti = (virt >> level) & 511;
      mi = GetPageAddress(s, pt, level == 39) + ti * 8;
      if (level > 12) {
        pt = LoadPte(mi);
        if (level == 21 && !(pt & PAGE_V) && IsWhole2M(virt, end) && !mine &&
            (flags & PAGE_RSRV) &&
            !(flags & (PAGE_HOST | PAGE_MAP | PAGE_MUG | PAGE_FILE | PAGE_SHM))) {
          StorePte(mi, flags | kReserve2M);
          virt += 0x200000;
          goto Mapped;
        }
        if (!(pt & PAGE_V)) {
          if ((pt = AllocatePageTable(s)) == -1) {
            WriteErrorString("mmap() crisis: ran out of page table memory\n");
            exit(EXIT_FAILURE_MMAP_PANIC);
          }
          StorePte(mi, pt);
        }
        continue;
      }
      for (;;) {
        u64 real;
#ifdef BLINK_WINDOW
        if (slots) {
          entry = (uintptr_t)(g_winbase + virt) | flags | PAGE_HOST | PAGE_V;
        } else
#endif
        if (flags & PAGE_SHM) {
          entry = live | flags | PAGE_V;
          live += 4096;
        } else if (lazy != -1) {
          entry = (u64)lazy << (12 + kLazyPageBits) | (u64)offset | PAGE_LAZY |
                  PAGE_V | (flags & ~(PAGE_MAP | PAGE_MUG | PAGE_HOST));
          offset += 4096;
        } else if ((flags & PAGE_MAP) && (flags & PAGE_MUG) && !shared) {
          // A private page (file or anonymous) is a copy: one 4 KiB page of the pool, the
          // file's bytes read in. Not a host mmap of its own per guest page: a wasm host
          // (walios) rounds every mmap to its 64 KiB page, so a 125 MB binary needed ~2 GB
          // and its map failed ("mmap crisis: EPERM": lld, lldb, mesa, rustc, gitea).
          u64 a;
          u8 *pg;
          long want = MIN(4096, end - virt), got = 0, rc;
          if ((a = AllocateAnonymousPage(s)) == (u64)-1) {
            ERRF("mmap(virt=%" PRIx64 ") crisis: no anonymous page: %s", virt,
                 DescribeHostErrno(errno));
            PanicDueToMmap();
          }
          pg = FindHostPage(a);
          if (fd != -1) {
            while (got < want) {
              rc = VfsPread(fd, pg + got, want - got, offset + got);
              if (rc > 0) {
                got += rc;
              } else if (rc == -1 && errno == EINTR) {
                continue;
              } else {
                break;
              }
            }
            offset += 4096;
          }
          if (got < 4096) memset(pg + got, 0, 4096 - got);
          entry = (a & PAGE_TA) | (flags & ~(PAGE_MAP | PAGE_MUG | PAGE_RSRV)) |
                  PAGE_HOST | PAGE_V;
          s->memstat.reserved -= 1;
          s->memstat.committed += 1;  // (AllocateAnonymousPage counted the rss)
        } else if (flags & PAGE_MAP) {
          if ((flags & PAGE_MUG) && shared) {
            struct SharedRun *sr;
            if (!srun && (sr = FindSharedRun(fd, offset, ROUNDUP(end - virt, 4096)))) {
              srun = sr->host + (offset - sr->off);
              srunvirt = virt;
              sr->pages += ROUNDUP(end - virt, 4096) / 4096;
            }
            if (!srun) {
              long skew = fd != -1 ? offset - ROUNDDOWN(offset, pagesize) : 0;
              srun = AllocateBig(ROUNDUP(end - virt, 4096) + skew, sysprot,
                                 MAP_SHARED | (fd == -1 ? MAP_ANONYMOUS_ : 0), fd,
                                 fd != -1 ? ROUNDDOWN(offset, pagesize) : 0);
              if (!srun) {
                ERRF("mmap(virt=%" PRIx64 ", size=%" PRIx64 ", shared, fd=%d, offset=%#" PRIx64
                     ") crisis: %s", virt, end - virt, fd, (u64)offset, DescribeHostErrno(errno));
                PanicDueToMmap();
              }
              AddSharedRun(fd, offset, ROUNDUP(end - virt, 4096), srun + skew, srun,
                           ROUNDUP(end - virt, 4096) + skew, ROUNDUP(end - virt, 4096) / 4096);
              srun += skew;
              srunvirt = virt;
            }
            real = TrackHostPage(srun + (virt - srunvirt));
            if (fd != -1) offset += 4096;
          } else if (flags & PAGE_MUG) {
            u8 *mug;
            off_t mugoff;
            int mugflags;
            long mugsize;
            long mugskew;
            mugsize = MIN(4096, end - virt);
            if (fd != -1) {
              mugskew = offset - ROUNDDOWN(offset, pagesize);
              mugoff = ROUNDDOWN(offset, pagesize);
              mugsize += mugskew;
            } else {
              mugoff = 0;
              mugskew = 0;
            }
            mugflags = (shared ? MAP_SHARED : MAP_PRIVATE) |
                       (fd == -1 ? MAP_ANONYMOUS_ : 0);
            mug = AllocateBig(mugsize, sysprot, mugflags, fd, mugoff);
            if (!mug) {
              ERRF("mmap(virt=%" PRIx64
                   ", size=%ld, flags=%#x, fd=%d, offset=%#" PRIx64
                   ") crisis: %s",
                   virt, mugsize, mugflags, fd, (u64)mugoff,
                   DescribeHostErrno(errno));
              PanicDueToMmap();
            }
            real = TrackHostPage(mug + mugskew);
            offset += 4096;
          } else {
            real = (uintptr_t)ToHost(virt);
          }
          unassert(!(real & ~PAGE_TA));
          entry = real | flags | PAGE_V;
        } else {
          entry = flags | PAGE_V;
        }
        for (;;) {
          pt = LoadPte(mi);
          if (pt & PAGE_LOCKS) {
            unassert(pt & PAGE_V);
            WaitForPageToNotBeLocked(s, virt, mi);
          } else if (CasPte(mi, pt, entry)) {
            break;
          }
        }
        if (pt & PAGE_V) {
          replaced = true;
          FreePage(s, virt, pt, 4096, &executable_code_was_made_non_executable,
                   &rss_delta);
        }
        virt += 4096;
      Mapped:
        if (virt >= end) {
#ifdef BLINK_WINDOW
          if (slots && fd != -1 && !(flags & PAGE_RW)) WindowFile(result, end, fd, offset0);
          if (mine) WindowMapped(result, end, slots, shared || fd != -1 || (flags & PAGE_RW), fd, offset0);
#endif
          s->rss += rss_delta;
          s->vss += vss_delta;
#ifndef DISABLE_JIT
          if (HasLinearMapping() && !IsJitDisabled(&s->jit)) {
            result = ProtectRwxMemory(s, result, result, size, pagesize, prot);
          }
#endif
          // (rss_delta is 0 when as many pages came as went: threads still have to forget the old ones)
          // (new pages where there were none: nobody has to forget anything)
          InvalidateSystem(s, replaced || mutated || (rss_delta && !slots),
                           executable_code_was_made_non_executable);
          LiveDrop();
          return result;
        }
        if (level != 12 || ++ti == 512) {
          level = 12;  // on to the next table (or directory entry), from the top
          break;
        }
        mi += 8;
      }
    }
  }
}

// the page table entry's slot of a mapped page; a 2 MiB reserve is returned as is (*is2m) or,
// with split, made a table first. 0 if there is none.
static u8 *FindPteSlot(struct System *s, i64 virt, bool split, bool *is2m) {
  u8 *mi;
  u64 pt = s->cr3;
  int level = 39;
  for (*is2m = false;; level -= 9) {
    mi = GetPageAddress(s, pt, level == 39) + ((virt >> level) & 511) * 8;
    pt = LoadPte(mi);
    if (!(pt & PAGE_V)) return 0;
    if (level == 12) return mi;
    if (level == 21 && IsReserve2M(pt)) {
      if (!split) {
        *is2m = true;
        return mi;
      }
      if ((pt = SplitReserve(s, mi, pt)) == (u64)-1 || !(pt & PAGE_V)) return 0;
    }
  }
}

// A store to the page of a private map that still shows a live one: it becomes a copy. Returns the
// page's entry, without PAGE_RW if it may not be written; 0 if there is no memory.
u64 LivePrivate(struct Machine *m, i64 page) {
  u8 *slot;
  bool is2m;
  u64 a, pt, mine, live;
  if (m->nofault) {
    errno = ENOBUFS;
    return 0;
  }
  for (;;) {
    if (!(slot = FindPteSlot(m->system, page, false, &is2m)) || is2m) {
      efault();
      return 0;
    }
    pt = LoadPte(slot);
    if (!(pt & PAGE_COW)) return FindPageTableEntry(m, page);  // another thread did
    if (!(pt & PAGE_RW)) return pt;
    if (!(live = LiveEntry(m, pt)) || (a = AllocateAnonymousPage(m->system)) == (u64)-1) return 0;
    LiveIn(FindHostPage(a), live & PAGE_TA, 4096);
    mine = (a & (PAGE_TA | PAGE_HOST)) | (pt & ~(u64)(PAGE_TA | PAGE_RSRV | PAGE_SHM | PAGE_COW));
    if (CasPte(slot, pt, mine)) break;
    FreeAnonymousPage(m->system, FindHostPage(a));
    m->system->rss -= 1;
  }
  m->system->memstat.committed += 1;
  m->system->memstat.reserved -= 1;
  InvalidateSystem(m->system, true, !(pt & PAGE_XD));
  LiveDropOne(pt, page);
  return FindPageTableEntry(m, page);
}

// The protection all of [virt, virt + size) has, as ReserveVirtual() takes it, if that is private
// anonymous memory of one kind; else -1.
i64 GetAnonymousFlags(struct System *s, i64 virt, i64 size) {
  u8 *mi;
  bool is2m;
  i64 end = virt + size;
  u64 pt, flags = 0, first = 0;
  const u64 kind = PAGE_V | PAGE_U | PAGE_RW | PAGE_XD | PAGE_GROW;
  while (virt < end) {
    if (!(mi = FindPteSlot(s, virt, false, &is2m))) return -1;
    pt = LoadPte(mi);
    if (pt & (PAGE_MAP | PAGE_MUG | PAGE_FILE | PAGE_SHM)) return -1;
    if ((pt & PAGE_LAZY) && !IsSwapEntry(pt)) return -1;
    if (!first) {
      first = 1;
      flags = pt & kind;
    } else if ((pt & kind) != flags) {
      return -1;
    }
    virt = is2m ? (virt & -(i64)0x200000) + 0x200000 : virt + 4096;
  }
  return flags & ~(u64)PAGE_V;
}

// Swaps the pages in use at [from, from + size) with the untouched ones at [to, to + size): the
// memory moves without being copied. Under mmap_lock.
bool MoveVirtual(struct System *s, i64 from, i64 to, i64 size) {
  i64 i;
  u64 a, b;
  u8 *pa, *pb;
  bool is2m, ok = true;
  bool locked = SwapLock();
  for (i = 0; i < size;) {
    if (!(pa = FindPteSlot(s, from + i, false, &is2m))) {
      ok = false;
      break;
    }
    if (is2m) {
      i = ((from + i) & -(i64)0x200000) + 0x200000 - from;
      continue;
    }
    if (!(LoadPte(pa) & PAGE_RSRV) || (LoadPte(pa) & PAGE_LAZY)) {
      if (!(pb = FindPteSlot(s, to + i, true, &is2m))) {
        ok = false;
        break;
      }
      b = LoadPte(pb);
      for (;;) {
        a = LoadPte(pa);
        if (a & PAGE_LOCKS) {
          WaitForPageToNotBeLocked(s, from + i, pa);
        } else if (CasPte(pa, a, b)) {
          break;
        }
      }
      StorePte(pb, a);
    }
    i += 4096;
  }
  SwapUnlock(locked);
  InvalidateSystem(s, true, false);
  return ok;
}

i64 FindVirtual(struct System *s, i64 virt, i64 size) {
  u64 i, pt, got, orig_virt = virt;
  (void)orig_virt;
StartOver:
  if (!IsValidAddrSize(virt, size)) {
    LOGF("FindVirtual [%#" PRIx64 ",%#" PRIx64 ") -> "
         "[%#" PRIx64 ",%#" PRIx64 ") not possible",
         orig_virt, orig_virt + size, virt, virt + size);
    return enomem();
  }
  got = 0;
  do {
    for (i = 39, pt = s->cr3;; i -= 9) {
      pt = LoadPte(GetPageAddress(s, pt, i == 39) +
                   (((virt + got) >> i) & 511) * 8);
      if (i == 12 || !(pt & PAGE_V) || (i == 21 && IsReserve2M(pt))) break;
    }
    // (up to the next entry: virt + got may be in the middle of this one)
    got = ((virt + got) & -((u64)1 << i)) + ((u64)1 << i) - virt;
    if ((pt & PAGE_V)) {
      virt += got;
      goto StartOver;
    }
  } while (got < size);
  return virt;
}

int FreeVirtual(struct System *s, i64 virt, i64 size) {
  int rc;
  long i;
  bool mutated;
  long vss_delta, rss_delta;
  bool executable_code_was_made_non_executable;
  struct ContiguousMemoryRanges ranges;
  MEM_LOGF("freeing virtual [%#" PRIx64 ",%#" PRIx64 ") w/ %" PRId64 " kb",
           virt, virt + size, size / 1024);
  if (!IsValidAddrSize(virt, size)) {
    LOGF("invalid addr size");
    return einval();
  }
  vss_delta = 0;
  rss_delta = 0;
  memset(&ranges, 0, sizeof(ranges));
  executable_code_was_made_non_executable = false;
  RemoveVirtual(s, virt, size, &ranges,
                &executable_code_was_made_non_executable, &mutated, &vss_delta,
                &rss_delta);
  for (rc = i = 0; i < ranges.i; ++i) {
    if (Munmap(ToHost(ranges.p[i].a), ranges.p[i].b - ranges.p[i].a)) {
      LOGF("failed to %s subrange"
           " [%" PRIx64 ",%" PRIx64 ") within requested range"
           " [%" PRIx64 ",%" PRIx64 "): %s",
           "munmap", ranges.p[i].a, ranges.p[i].b, virt, virt + size,
           DescribeHostErrno(errno));
      rc = einval();
    }
  }
  free(ranges.p);
  s->vss += vss_delta;
  s->rss += rss_delta;
  s->memchurn -= vss_delta;
  InvalidateSystem(s, rss_delta || LiveUnmapped(), executable_code_was_made_non_executable);
  LiveDrop();
  return rc;
}

int GetProtection(u64 key) {
  int prot = 0;
  if (key & PAGE_U) prot |= PROT_READ;
  if (key & PAGE_RW) prot |= PROT_WRITE;
  if (!(key & PAGE_XD)) prot |= PROT_EXEC;
  return prot;
}

u64 SetProtection(int prot) {
  u64 key = 0;
  if (prot & PROT_READ) key |= PAGE_U;
  if (prot & PROT_WRITE) key |= PAGE_RW;
  if (~prot & PROT_EXEC) key |= PAGE_XD;
  return key;
}

bool IsFullyMapped(struct System *s, i64 virt, i64 size) {
  u8 *mi;
  u64 pt;
  i64 ti, end, level;
  for (end = virt + size;;) {
    for (pt = s->cr3, level = 39; level >= 12; level -= 9) {
      ti = (virt >> level) & 511;
      mi = GetPageAddress(s, pt, level == 39) + ti * 8;
      pt = LoadPte(mi);
      if (level > 12) {
        if (!(pt & PAGE_V)) {
          return false;
        }
        if (level == 21 && IsReserve2M(pt)) {
          virt = (virt & -(i64)0x200000) + 0x200000;
          if (virt >= end) return true;
          break;
        }
        continue;
      }
      for (;;) {
        if (!(pt & PAGE_V)) {
          return false;
        }
        if ((virt += 4096) >= end) {
          return true;
        }
        if (++ti == 512) break;
        pt = LoadPte((mi += 8));
      }
    }
  }
}

bool IsFullyUnmapped(struct System *s, i64 virt, i64 size) {
  u8 *mi;
  i64 end;
  u64 i, pt;
  for (end = virt + size; virt < end;
       virt = (virt & -((i64)1 << i)) + ((i64)1 << i)) {
    for (pt = s->cr3, i = 39;; i -= 9) {
      mi = GetPageAddress(s, pt, i == 39) + ((virt >> i) & 511) * 8;
      pt = LoadPte(mi);
      if (!(pt & PAGE_V)) {
        break;
      } else if (i == 12 || (i == 21 && IsReserve2M(pt))) {
        return false;
      }
    }
  }
  return true;
}

#ifdef BLINK_WINDOW
// A fork would copy all of each library's code, and look through all that is reserved or free. So
// only pages that are at their slots are in it (madvise MADV_WIPEONFORK), less those of files that were
// never writable, and so are as the file has them: the child reads these when they are touched, as
// without flat memory. Which the child then does without, until it executes another program.
static struct WinFile {
  i64 virt, end, offset, left;  // left: of its pages, those still in g_winclean
  int lazy;                     // of which we have that many references
} g_winfiles[1024];
static u64 g_winclean[kWindowSize / 4096 / 64];

static bool IsClean(i64 a) {
  return g_winclean[a >> 18] >> (a >> 12 & 63) & 1;
}

static struct WinFile *NewWinFile(void) {
  struct WinFile *f;
  for (f = g_winfiles; f < g_winfiles + ARRAYLEN(g_winfiles); ++f) {
    if (!f->left) return f;
  }
  return 0;
}

static void WindowFile(i64 virt, i64 end, int fd, i64 offset) {
  i64 a;
  struct WinFile *f, *g;
  int spk = getenv("SPK") ? atoi(getenv("SPK")) : 0;
  if (spk == 1) return;
  if (spk == 3) { struct stat st; VfsFstat(fd, &st); return; }
  if (spk == 4) { int k = VfsFcntl(fd, F_DUPFD_CLOEXEC, kLazyFd); return; }
  if (spk == 2 && ((virt + 65535) & -65536) + 65536 > end) return;
  // (a library is mapped whole, and then its parts over that: no page may be in two of these)
  for (f = g_winfiles; f < g_winfiles + ARRAYLEN(g_winfiles); ++f) {
    if (!f->left || f->end <= virt || f->virt >= end) continue;
    if (f->end > end) {
      if (f->virt < virt && (g = NewWinFile())) {
        *g = *f;
        g->end = virt;
        for (g->left = 0, a = g->virt; a < virt; a += 4096) g->left += IsClean(a);
        f->left -= g->left;
      } else {
        for (a = f->virt; a < virt; a += 4096) WindowWritten(a);
      }
      f->offset += end - f->virt;
      f->virt = end;
    } else {
      f->end = virt;
    }
  }
  if (!(f = NewWinFile())) return;
  f->virt = virt, f->end = end, f->offset = offset;
  f->left = (end - virt + 4095) >> 12;
  if ((f->lazy = GetLazyFile(fd, offset, f->left)) == -1) {
    f->left = 0;
    return;
  }
  for (a = virt; a < end; a += 4096) g_winclean[a >> 18] |= (u64)1 << (a >> 12 & 63);
}

static struct WinFile *TakeClean(i64 virt) {  // page virt is no longer one of them
  struct WinFile *f;
  g_winclean[virt >> 18] &= ~((u64)1 << (virt >> 12 & 63));
  for (f = g_winfiles; !f->left || virt < f->virt || virt >= f->end; ++f) {
    unassert(f + 1 < g_winfiles + ARRAYLEN(g_winfiles));
  }
  --f->left;
  return f;
}
static void WindowWritten(i64 virt) {
  if (IsClean(virt)) PutLazyRef(TakeClean(virt)->lazy, 1);
}

// the next run of pages from *virt on that a fork can do without, whole pages of the host's; false = no more
static bool NextClean(i64 *virt, i64 *end) {
  i64 a, b;
  for (a = *virt; a < g_wintop; a += 65536) {
    for (b = a; b < g_wintop && (IsClean(b) || !(g_winlive[b >> 18] >> (b >> 12 & 63) & 1)) &&
                ((b & 65535) || WindowOwns(b, 4096)); b += 4096) {
    }
    if ((b &= -65536) > a) {
      *virt = a;
      *end = b;
      return true;
    }
  }
  return false;
}

// before a fork, and after it in the parent and the child
void WindowFork(struct System *s, bool before, bool child) {
  i64 a, b;
  bool is2m;
  u8 *mi;
  u64 pt;
  struct WinFile *f;
  for (a = g_winlow; NextClean(&a, &b); a = b) {
    if (!child) {
      madvise(g_winbase + a, b - a, before ? MADV_WIPEONFORK : MADV_KEEPONFORK);
      continue;
    }
    for (; a < b; a += 4096) {
      if (!IsClean(a)) continue;
      SetLive(a, false);
      unassert((mi = FindPteSlot(s, a, false, &is2m)) && !is2m);
      pt = LoadPte(mi);
      f = TakeClean(a);
      StorePte(mi, (pt & ~(PAGE_TA | PAGE_HOST | PAGE_ACC)) | PAGE_RSRV | PAGE_LAZY |
                       (u64)f->lazy << (12 + kLazyPageBits) | (u64)(f->offset + (a - f->virt)));
      s->rss -= 1;
      s->memstat.committed -= 1;
      s->memstat.reserved += 1;
    }
  }
  if (child) g_flat = false;
}

// Page virt (its entry at mi) gets key's protection, and its bytes go to its slot when it can be read
// now, or away from there. *was and *now: the entry before and after. false = it is not mapped, or
// there is no memory
static bool SlotProtect(struct System *s, i64 virt, u8 *mi, u64 key, bool guard, u64 *was, u64 *now) {
  u64 a, pt, pt2;
  bool locked, in, out, ok = false;
  u8 *p = g_winbase + virt;
  const u64 place = PAGE_TA | PAGE_HOST | PAGE_RSRV | PAGE_LAZY;
  SwapRoom();
  locked = SwapLock();
  while ((pt = LoadPte(mi)) & PAGE_V) {
    a = 0;
    pt2 = (pt & ~(PAGE_U | PAGE_RW | PAGE_XD)) | key;
    in = (key & PAGE_U) && !IsAtSlot(virt, pt) && !(pt & (PAGE_MAP | PAGE_MUG | PAGE_SHM));
    out = !(key & PAGE_U) && IsAtSlot(virt, pt);
    if ((in || out) && (pt & PAGE_LOCKS)) {
      WaitForPageToNotBeLocked(s, virt, mi);
      continue;
    }
    if (in) {
      if (!(pt & PAGE_RSRV)) {
        memcpy(p, FindHostPage(pt), 4096);
      } else if (pt & PAGE_LAZY) {
        if ((a = ReadLazyPage(s, mi, pt)) == (u64)-1) break;
        if (!a) continue;
        memcpy(p, FindHostPage(a), 4096);
      } else {
        SlotClear(virt);
      }
      pt2 = (pt2 & ~place) | (uintptr_t)p | PAGE_HOST;
    } else if (out) {
      if (IsZeroPage(p)) {
        pt2 = (pt2 & ~place) | PAGE_RSRV;
      } else {
        if ((a = AllocateAnonymousPage(s)) == (u64)-1) break;
        memcpy(FindHostPage(a), p, 4096);
        pt2 = (pt2 & ~place) | (a & (PAGE_TA | PAGE_HOST));
      }
    }
    if (!CasPte(mi, pt, pt2)) {
      if (a) DropLazyPage(s, a);
      if (in) SlotPoison(virt, true);
      continue;
    }
    if (out || (key & PAGE_RW)) WindowWritten(virt);
    if (in || out) SetLive(virt, in);
    if (in) {
      s->rss += 1;
      if (pt & PAGE_RSRV) {
        s->memstat.reserved -= 1;
        s->memstat.committed += 1;
        if (pt & PAGE_LAZY) PutLazyPage(pt), DropLazyPage(s, a);
      } else {
        DropLazyPage(s, pt);
      }
    } else if (out) {
      s->rss -= 1;
      if (pt2 & PAGE_RSRV) {
        s->memstat.reserved += 1;
        s->memstat.committed -= 1;
      }
      SlotPoison(virt, guard || a);
    } else if (!(key & PAGE_U) && guard) {
      SlotPoison(virt, true);
    }
    *was = pt;
    *now = pt2;
    ok = true;
    break;
  }
  SwapUnlock(locked);
  return ok;
}

// Copies the private memory [from, from + size) to [to, to + size), which was just mapped: one of
// them is flat memory. Under mmap_lock.
bool CopyVirtual(struct System *s, i64 from, i64 to, i64 size) {
  i64 i;
  bool is2m, locked, ok = false;
  u64 a, b, page, x;
  u8 *pa, *pb, *src;
  SwapRoom();
  locked = SwapLock();
  for (i = 0; i < size;) {
    if (!(pa = FindPteSlot(s, from + i, false, &is2m))) goto Done;
    if (is2m) {
      i = ((from + i) & -(i64)0x200000) + 0x200000 - from;
      continue;
    }
    a = LoadPte(pa);
    page = 0;
    if (a & PAGE_LAZY) {  // swapped out
      if ((page = ReadLazyPage(s, pa, a)) == (u64)-1) goto Done;
      if (!page) continue;
      src = FindHostPage(page);
    } else if (a & PAGE_RSRV) {
      i += 4096;
      continue;
    } else {
      src = FindHostPage(a);
    }
    if (!IsZeroPage(src)) {
      if (!(pb = FindPteSlot(s, to + i, true, &is2m))) goto Done;
      while ((b = LoadPte(pb)) & PAGE_RSRV) {
        if ((x = AllocateAnonymousPage(s)) == (u64)-1) goto Done;
        if (CasPte(pb, b, (x & (PAGE_TA | PAGE_HOST)) | (b & ~(PAGE_TA | PAGE_RSRV)))) {
          s->memstat.reserved -= 1;
          s->memstat.committed += 1;
        } else {
          DropLazyPage(s, x);
        }
      }
      memcpy(FindHostPage(b), src, 4096);
    }
    if (page) DropLazyPage(s, page);
    i += 4096;
  }
  ok = true;
Done:
  SwapUnlock(locked);
  return ok;
}
#endif

int ProtectVirtual(struct System *s, i64 virt, i64 size, int prot,
                   bool hostonly) {
  u8 *mi;
  int rc;
  int sysprot;
  u64 pt, pt2, key;
  long i, pagesize;
  i64 a, b, ti, end, level, orig_virt;
  bool executable_code_was_made_non_executable;
  struct ContiguousMemoryRanges ranges;
  MEM_LOGF("protecting virtual [%#" PRIx64 ",%#" PRIx64 ") w/ %s", virt,
           virt + size, DescribeProt(prot));
  orig_virt = virt;
  (void)orig_virt;
  pagesize = FLAG_pagesize;
  if (!IsValidAddrSize(virt, size)) {
    return einval();
  }
  if (!IsFullyMapped(s, virt, size)) {
    LOGF("mprotect(%#" PRIx64 ", %#" PRIx64 ") interval has unmapped pages",
         virt, size);
    return enomem();
  }
  key = SetProtection(prot);
  sysprot = DetermineHostProtection(prot);
  // in linear mode, the guest might try to do something like
  // set a 4096 byte guard page to PROT_NONE at the bottom of
  // its 64kb stack. if the host operating system has a 64 kb
  // page size, then that would be bad. we can't satisfy prot
  // unless the guest takes the page size into consideration.
  if (HasLinearMapping() &&
      (virt - ROUNDDOWN(virt, pagesize) >= 4096 ||
       ROUNDUP(virt + size, pagesize) - (virt + size) >= 4096)) {
    unassert(!hostonly);  // caller should know better
    sysprot = PROT_READ | PROT_WRITE;
  }
  memset(&ranges, 0, sizeof(ranges));
  executable_code_was_made_non_executable = false;
  for (rc = 0, end = virt + size;;) {
    for (pt = s->cr3, level = 39; level >= 12; level -= 9) {
      ti = (virt >> level) & 511;
      mi = GetPageAddress(s, pt, level == 39) + ti * 8;
      pt = LoadPte(mi);
      if (level > 12) {
        if (!(pt & PAGE_V)) {
          goto MemoryDisappeared;
        }
        if (level == 21 && IsReserve2M(pt)) {
          while (IsReserve2M(pt)) {
            if (hostonly) break;
            if (IsWhole2M(virt, end)) {
              if (CasPte(mi, pt, (pt & ~(PAGE_U | PAGE_RW | PAGE_XD)) | key)) break;
              pt = LoadPte(mi);
            } else if ((pt = SplitReserve(s, mi, pt)) == (u64)-1) {
              goto MemoryDisappeared;
            }
          }
          if (IsReserve2M(pt)) {
            virt = (virt & -(i64)0x200000) + 0x200000;
            if (virt >= end) goto FinishedCrawling;
            break;
          }
          if (!(pt & PAGE_V)) goto MemoryDisappeared;
        }
        continue;
      }
      for (;;) {
        if (!(pt & PAGE_V)) {
          goto MemoryDisappeared;
        }
        if (HasLinearMapping() && (pt & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
                                      (PAGE_HOST | PAGE_MAP)) {
          AddPageToRanges(&ranges, virt, end);
        } else if ((pt & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
                   (PAGE_HOST | PAGE_MAP | PAGE_MUG)) {
          u8 *real = FindHostPage(pt);
          while ((uintptr_t)real & (pagesize - 1)) real -= 4096;
          if (Mprotect(real, pagesize, sysprot, "mug")) {
            LOGF("mprotect(pt=%#" PRIx64
                 ", real=%p, size=%#lx, prot=%d) failed: %s",
                 pt, real, pagesize, prot, DescribeHostErrno(errno));
            rc = -1;
          }
        }
        if (!hostonly) {
          for (;;) {
#ifdef BLINK_WINDOW
            if (WindowOwns(virt, 4096)) {
              if (!SlotProtect(s, virt, mi, key, IsGuard(virt, orig_virt, end), &pt, &pt2)) {
                goto MemoryDisappeared;
              }
              break;
            }
#endif
            pt2 = (pt & ~(PAGE_U | PAGE_RW | PAGE_XD)) | key;
            if (CasPte(mi, pt, pt2)) break;
            pt = LoadPte(mi);
            if (!(pt & PAGE_V)) {
              goto MemoryDisappeared;
            }
          }
          // non-exec -> exec: code was written there (a JIT such as V8 writes, then
          // mprotects to PROT_EXEC); blocks decoded and translated before are stale
          if ((pt & PAGE_XD) && !(pt2 & PAGE_XD)) {
            executable_code_was_made_non_executable = true;
          }
          // check for exec -> non-exec
          if (!(pt & PAGE_XD) && (pt2 & PAGE_XD) &&
              (pt & (PAGE_RSRV | PAGE_SHM)) != PAGE_RSRV) {
            executable_code_was_made_non_executable = true;
#ifdef HAVE_JIT
            if (!IsJitDisabled(&s->jit)) {
              ResetJitPage(&s->jit, virt);
            }
#endif
          }
        }
        if ((virt += 4096) >= end) {
          goto FinishedCrawling;
        }
        if (++ti == 512) break;
        pt = LoadPte((mi += 8));
      }
    }
  }
FinishedCrawling:
  if (HasLinearMapping()) {
    for (i = 0; i < ranges.i; ++i) {
      a = ROUNDDOWN(ranges.p[i].a, pagesize);
      b = ranges.p[i].b;
      if (Mprotect(ToHost(a), b - a, sysprot, "linear")) {
        LOGF("failed to %s subrange"
             " [%" PRIx64 ",%" PRIx64 ") within requested range"
             " [%" PRIx64 ",%" PRIx64 "): %s",
             "mprotect", a, b, orig_virt, orig_virt + size,
             DescribeHostErrno(errno));
        rc = -1;
      }
    }
    free(ranges.p);
  }
  if (!hostonly) {
#ifndef DISABLE_JIT
    if (HasLinearMapping() && !IsJitDisabled(&s->jit)) {
      ProtectRwxMemory(s, rc, orig_virt, size, pagesize, prot);
    }
#endif
    InvalidateSystem(s, true, executable_code_was_made_non_executable);
  }
  return rc;
MemoryDisappeared:
  // mprotect() doesn't lock pages, so a race condition can
  // occur if the guest fiendishly munmaps this memory from
  // a different thread. in that case, the main thing we do
  // care about is not crashing. therefore it should not be
  // too concerning that this failure could occur after the
  // address space has been mutated.
  if (HasLinearMapping()) {
    free(ranges.p);
  }
  return enomem();
}

int SyncVirtual(struct System *s, i64 virt, i64 size, int sysflags) {
  int rc;
  u8 *mi;
  u64 pt;
  i64 orig_virt;
  i64 ti, end, level;
  long i, skew, pagesize;
  struct ContiguousMemoryRanges ranges;
  if (!IsValidAddrSize(virt, size)) {
    return einval();
  }
  orig_virt = virt;
  (void)orig_virt;
  pagesize = FLAG_pagesize;
  if (HasLinearMapping() && (skew = virt & (pagesize - 1))) {
    size += skew;
    virt -= skew;
  }
  if (!IsFullyMapped(s, virt, size)) {
    LOGF("mprotect(%#" PRIx64 ", %#" PRIx64 ") interval has unmapped pages",
         virt, size);
    return enomem();
  }
  memset(&ranges, 0, sizeof(ranges));
  for (rc = 0, end = virt + size;;) {
    for (pt = s->cr3, level = 39; level >= 12; level -= 9) {
      ti = (virt >> level) & 511;
      mi = GetPageAddress(s, pt, level == 39) + ti * 8;
      pt = LoadPte(mi);
      if (level > 12) {
        if (!(pt & PAGE_V)) {
          goto MemoryDisappeared;
        }
        if (level == 21 && IsReserve2M(pt)) {  // nothing there to write back
          virt = (virt & -(i64)0x200000) + 0x200000;
          if (virt >= end) goto FinishedCrawling;
          break;
        }
        continue;
      }
      for (;;) {
        if (!(pt & PAGE_V)) {
          goto MemoryDisappeared;
        }
        if (HasLinearMapping() && (pt & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
                                      (PAGE_HOST | PAGE_MAP)) {
          AddPageToRanges(&ranges, virt, end);
        } else if (pt & PAGE_SHM) {
          if (sysflags & MS_SYNC) LiveSync(pt, 1);
        } else if ((pt & (PAGE_HOST | PAGE_MAP | PAGE_MUG)) ==
                   (PAGE_HOST | PAGE_MAP | PAGE_MUG)) {
          u8 *page, *real;
          page = real = FindHostPage(pt);
          while ((uintptr_t)page & (pagesize - 1)) page -= 4096;
          long lilsize = (real - page) + MIN(4096, end - virt);
          if (Msync(page, lilsize, sysflags, "mug")) {
            LOGF("msync(%p [pt=%#" PRIx64
                 "], size=%#lx, flags=%d) failed: %s\n%s",
                 page, pt, pagesize, sysflags, DescribeHostErrno(errno),
                 FormatPml4t(g_machine));
            rc = -1;
          }
        }
        if ((virt += 4096) >= end) {
          goto FinishedCrawling;
        }
        if (++ti == 512) break;
        pt = LoadPte((mi += 8));
      }
    }
  }
FinishedCrawling:
  if (HasLinearMapping()) {
    for (i = 0; i < ranges.i; ++i) {
      if (Msync(ToHost(ranges.p[i].a), ranges.p[i].b - ranges.p[i].a, sysflags,
                "linear")) {
        LOGF("failed to %s subrange"
             " [%" PRIx64 ",%" PRIx64 ") within requested range"
             " [%" PRIx64 ",%" PRIx64 "): %s",
             "msync", ranges.p[i].a, ranges.p[i].b, orig_virt, orig_virt + size,
             DescribeHostErrno(errno));
        rc = -1;
      }
    }
    free(ranges.p);
  }
  return rc;
MemoryDisappeared:
  if (HasLinearMapping()) {
    free(ranges.p);
  }
  return enomem();
}

// @asyncsignalsafe
static i64 FindGuestAddr(struct System *s, uintptr_t hp, u64 pt, long lvl,
                         u64 *out_pte) {
  u8 *mi;
  i64 res;
  u64 pte, i;
  if ((mi = GetPageAddress(s, pt, lvl == 1))) {
    for (i = 0; i < 512; ++i) {
      if ((pte = LoadPte(mi + i * 8)) & PAGE_V) {
        if (lvl == 3 && IsReserve2M(pte)) continue;
        if (lvl == 4) {
          if ((pte & PAGE_HOST) && (uintptr_t)FindHostPage(pte) == hp) {
            if (out_pte) {
              *out_pte = pte;
            }
            return i << 39;
          }
        } else if ((res = FindGuestAddr(s, hp, pte, lvl + 1, out_pte)) != -1) {
          return i << 39 | res >> 9;
        }
      }
    }
  }
  return -1;
}

// Reverse maps real host address to virtual guest address if exists.
// On failure the host address is returned and zero is stored in pte.
// @asyncsignalsafe
i64 ConvertHostToGuestAddress(struct System *s, void *ha, u64 *out_pte) {
  i64 g48;
  uintptr_t base;
  if (out_pte) *out_pte = 0;
  if (s->mode.omode != XED_MODE_LONG &&
      (!(s->cr0 & CR0_PG) || s->mode.genmode == XED_GEN_MODE_REAL)) {
    return (uintptr_t)ha;
  }
  if ((uintptr_t)ha < kNullSize) return (uintptr_t)ha;
  if (HasLinearMapping() && !out_pte) return ToGuest(ha);
  base = (uintptr_t)ha & -4096;
  if ((g48 = FindGuestAddr(s, base, s->cr3, 1, out_pte)) != -1) {
    return ((i64)((u64)g48 << 16) >> 16) | ((uintptr_t)ha & 4095);
  } else {
    return (uintptr_t)ha;
  }
}
