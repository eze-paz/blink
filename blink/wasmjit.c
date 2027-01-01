/*-*- mode:c;indent-tabs-mode:nil;c-basic-offset:2;tab-width:8;coding:utf-8 -*-│
│ vi: set et ft=c ts=2 sts=2 sw=2 fenc=utf-8                               :vi │
╞══════════════════════════════════════════════════════════════════════════════╡
│ Copyright 2022 Justine Alexandra Roberts Tunney                              │
│ Modified for walios: x86-64 -> wasm translator (not part of upstream Blink). │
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
// x86-64 -> wasm translator for blink.wasm (walios).
//
// Hot blocks of the block cache (machine.c BlockDispatch) are queued, and every
// BLINK_JIT_BATCH of them become one wasm module (one function per region: a hot block and
// the warm ones after it), which the host compiles through the walijit imports into reserved slots of blink.wasm's own
// function table. The common instructions (mov, lea, movzx/movsxd, add/sub/and/or/xor/
// cmp/test, push/pop, call/ret/jmp/jcc in 32/64-bit operand size) are translated into
// wasm that works on the Machine struct directly; everything else calls Blink's own
// handler with the decoded arguments as constants. Flags are computed only where
// Blink's flag-liveness crawl (GetNeededFlags) says something may read them.
//
// Guest memory: generated code looks the guest page up in a small per-thread table
// (struct JitTlb) of host page addresses; a miss, a page-crossing access or a fault
// goes through JitLoad/JitStore, which use Blink's normal memory path and refill
// the table. Before such a call the code stores ip/oplen/xedd, so a fault unwinds
// exactly as from the interpreter.
#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "blink/assert.h"
#include "blink/atomic.h"
#include "blink/blockcache.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/live.h"
#include "blink/log.h"
#include "blink/machine.h"
#include "blink/macros.h"
#include "blink/map.h"
#include "blink/modrm.h"
#include "blink/rde.h"
#include "blink/thread.h"
#include "blink/x86.h"

#if defined(BLINK_BLOCKCACHE) && defined(BLINK_WASMJIT)

__attribute__((import_module("walijit"), import_name("reserve"))) int
WalijitReserve(int);
__attribute__((import_module("walijit"), import_name("compile"))) int
WalijitCompile(const u8 *, u32, int, int);
// 1: relaxed_madd is there and is the CPU's fused multiply-add; anything else: it isn't (or the host is old)
__attribute__((import_module("walijit"), import_name("fused"))) int
WalijitFused(void);

#ifdef BLINK_JITSTATS
__attribute__((import_module("walijit"), import_name("stat"))) void WalijitStat(int,
                                                                               i64);
void JitStatFlush(struct BlockCache *bc) {  // kinds: JitStat, 0x1000+op, 0x2000+op
  unsigned i;
  for (i = 0; i < JS_N; ++i) {
    if (bc->st[i]) WalijitStat(i, bc->st[i]), bc->st[i] = 0;
  }
  for (i = 0; i < 1024; ++i) {
    if (bc->sop[i]) WalijitStat(0x1000 + i, bc->sop[i]), bc->sop[i] = 0;
    if (bc->sfop[i]) WalijitStat(0x2000 + i, bc->sfop[i]), bc->sfop[i] = 0;
  }
}
#endif

enum { kSlotList = 0x10000 };  // WalijitCompile: n | this = base is a list of n slots

bool g_jitoff;  // the host has no translator support: stop asking

// ---- byte emitter ----

struct Wbuf {
  u8 *p;
  u32 n, c;
};

// A module is written into four of these and forgotten: a few are kept for the next one, of
// whichever thread, instead of growing new ones each time under malloc's lock.
static struct Wbuf g_wbufs[16];
static pthread_mutex_t_ g_wbufs_lock = PTHREAD_MUTEX_INITIALIZER_;

static void WFree(struct Wbuf *b) {
  int i;
  if (!b->c) return;
  LOCK(&g_wbufs_lock);
  for (i = 0; i < ARRAYLEN(g_wbufs) && g_wbufs[i].c; ++i) {
  }
  if (i < ARRAYLEN(g_wbufs)) g_wbufs[i] = *b;
  UNLOCK(&g_wbufs_lock);
  if (i == ARRAYLEN(g_wbufs)) FreeBig(b->p, b->c);
  b->p = 0, b->n = b->c = 0;
}

static dontinline void WGrow(struct Wbuf *b) {
  int i;
  struct Wbuf old = *b;
  b->p = 0, b->c = 0;
  LOCK(&g_wbufs_lock);
  for (i = 0; i < ARRAYLEN(g_wbufs); ++i) {
    if (g_wbufs[i].c > old.c) {
      b->p = g_wbufs[i].p, b->c = g_wbufs[i].c;
      g_wbufs[i].c = 0;
      break;
    }
  }
  UNLOCK(&g_wbufs_lock);
  if (!b->c) {
    b->c = old.c ? old.c * 2 : 65536;
    unassert((b->p = (u8 *)AllocateBig(b->c, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANONYMOUS_, -1, 0)));
  }
  memcpy(b->p, old.p, old.n);
  WFree(&old);
}

static void WB(struct Wbuf *b, u8 x) {
  if (b->n == b->c) WGrow(b);
  b->p[b->n++] = x;
}

static void WUleb(struct Wbuf *b, u64 v) {
  do {
    u8 c = v & 127;
    v >>= 7;
    if (v) c |= 128;
    WB(b, c);
  } while (v);
}

static void WSleb(struct Wbuf *b, i64 v) {
  for (;;) {
    u8 c = v & 127;
    v >>= 7;  // arithmetic shift
    if ((v == 0 && !(c & 64)) || (v == -1 && (c & 64))) {
      WB(b, c);
      return;
    }
    WB(b, c | 128);
  }
}

static void WBytes(struct Wbuf *b, const void *s, u32 n) {
  const u8 *p = (const u8 *)s;
  while (n--) WB(b, *p++);
}

// ---- wasm vocabulary ----

enum {
  L_M = 0,    // param: struct Machine *
  L_NIP = 1,  // i64: where to go when leaving
  L_X = 2,    // i64 operands / result
  L_Y = 3,
  L_Z = 4,
  L_VA = 5,  // i64: guest address
  L_T = 6,   // i64: scratch
  L_H = 7,   // i32: JitTlb entry
  L_K = 8,   // i32: region block to run next
  L_A = 9,   // i64 scratch for mul/div
  L_B = 10,
  L_C = 11,
  L_D = 12,
  L_SITE = 13,  // i32: struct JitSite * of the exit taken, 0 = to the dispatcher
  L_W0 = 14,    // i32: page windows' host deltas, 0 = none
  L_W1 = 15,
  L_DL = 16,  // i32: host delta for the access being made
  L_FX = 17,  // i64: operands and result of the pending flags
  L_FY = 18,
  L_FZ = 19,
  L_F = 20,  // i32: m->flags
  L_R = 21,  // i64 x 16: the guest's registers
  L_G = 37,   // i32: where blink.wasm's memory starts (BLINK_JITBLOCK)
  L_MB = 38,  // i32: m + base
};

enum {
  T_BLOCK = 0,  // (i32) -> ()
  T_OP = 1,     // (i32 i64 i64 i64 i32) -> (): handler call through walijit_op
  T_LOAD = 2,   // (i32 i64 i32) -> i64
  T_STORE = 3,  // (i32 i64 i32 i64) -> ()
  T_PROBE = 5,  // (i64 i64) -> i32 (4: (i32 i32) -> ())
};

#define kOffIp    offsetof(struct Machine, ip)
#define kOffOplen offsetof(struct Machine, oplen)
#define kOffXedd  offsetof(struct Machine, xedd)
#define kOffAttn  offsetof(struct Machine, attention)

// for a host that adds a loop check to the modules (Penguin converts them for its shared memory): the check sets
// m->attention (m is every generated function's first parameter), so the code goes back to the dispatcher
__attribute__((export_name("walijit_attn"))) int WalijitAttn(void) {
  return kOffAttn;
}
#define kOffFlags offsetof(struct Machine, flags)
#define kOffStash offsetof(struct Machine, stashaddr)
#define kOffRegs  offsetof(struct Machine, weg)
#define kOffXmm(r) (offsetof(struct Machine, xmm) + 16 * (r))
#define kOffMxcsr offsetof(struct Machine, mxcsr)
#define kOffSegBase(i)                                         \
  (offsetof(struct Machine, seg) + (i) * sizeof(struct DescriptorCache) + \
   offsetof(struct DescriptorCache, base))

struct Em {
  struct Wbuf *c;
  struct Wbuf *hints;  // u32 offset, u8 likely
  struct Machine *m;
  struct BlockCache *bc;
  struct JitRegion *rg;
  struct BlockInsn *in;  // instruction being translated
  u64 rde;
  i64 disp;
  u64 uimm0;
  u64 pc;    // its address
  u64 next;  // the next instruction's
  u32 len;
  int depth;      // open wasm blocks/loops/ifs
  int outdepth;   // the block whose end leaves the function
  int loopdepth;  // the region loop
  int selfdepth;  // the current block's own loop, 0 = none
  int basedepth;  // depth of straight-line code in the current block
  int cur;        // region block being translated
  u32 used, written;  // registers (and flags, bit 16) the current block has read / written so far
  u32 loaded;         // those it keeps in locals
  u32 dirty;          // may differ from the Machine's here
  // of each block, known from a first pass over the region. bneed: the registers it uses before it has surely
  // set them, loaded where it starts; buse: all it uses or sets; bset: those it sets
  bool pass2;
  u32 need;  // bneed of the current block so far
  u32 *bneed, *buse, *bset;
  int lz;              // pending flags: K_NONE or how L_FX, L_FY, L_FZ were made
  unsigned lzbits;
  u64 lzpc;
  bool legacy;  // VexMore translates an SSE instruction
  int acc;  // window of the memory access being translated, or -1
  struct {
    int base;      // register, -1 = closed
    unsigned end;  // first instruction (rg->ins) after it
  } win[2];
};

static void Op(struct Em *e, u8 x) {
  WB(e->c, x);
}
static void Get(struct Em *e, u8 l) {
  WB(e->c, 0x20), WB(e->c, l);
}
static void Set(struct Em *e, u8 l) {
  WB(e->c, 0x21), WB(e->c, l);
}
static void I32(struct Em *e, i32 v) {
  WB(e->c, 0x41), WSleb(e->c, v);
}
static void I64(struct Em *e, i64 v) {
  WB(e->c, 0x42), WSleb(e->c, v);
}
static void Mem(struct Em *e, u8 op, u32 align, u32 off) {
  WB(e->c, op), WUleb(e->c, align), WUleb(e->c, off);
}
// Generated modules import these four blink.wasm functions (func indices 0-3) rather
// than blink.wasm's table: V8 keeps every instance that imports a table alive for as
// long as the table lives, so table-importing modules could never be freed.
enum { F_OP, F_LOAD, F_STORE, F_STASH, F_TOUCH, F_JUMP, F_IMPORTS };
static _Thread_local unsigned g_nfun;  // functions of the module being built (next = F_IMPORTS + g_nfun)
// -DBLINK_JITBLOCK: blink.wasm runs in a part ("block") of a memory it shares with other programs, starting
// at a base the host keeps in the module's exported global __blk_G (global 0), and its own modules are
// made for that here, instead of converted by the host (which took ten times as long as V8's compile).
// The base only changes while a call from generated code into blink.wasm runs, so functions keep it, and
// m + base, in locals. A word 65532 bytes before the block is set when the host wants the program to stop
// at its next check (blink.wasm's own loops then see it).
#ifdef BLINK_JITBLOCK
#define kBlockTick (-65532)
__attribute__((export_name("walijit_block"))) int WalijitBlock(void) {
  return 1;
}
#endif
static void GetG(struct Em *e) {  // the base
#ifdef BLINK_JITBLOCK
  if (e->rg) {
    Get(e, L_G);
  } else {
    WB(e->c, 0x23), WB(e->c, 0);  // global.get
  }
#endif
}
static void AddG(struct Em *e) {  // address in blink.wasm's memory -> in the host's
#ifdef BLINK_JITBLOCK
  GetG(e);
  Op(e, 0x6a);
#endif
}
static void GetAt(struct Em *e, void *p) {  // address of a variable
  I32(e, (i32)(uintptr_t)p);
  AddG(e);
}
static void GetM(struct Em *e) {  // m, to read or write its fields
#ifdef BLINK_JITBLOCK
  if (e->rg) {
    Get(e, L_MB);
    return;
  }
#endif
  Get(e, L_M);
  AddG(e);
}
static void Rebase(struct Em *e) {
#ifdef BLINK_JITBLOCK
  WB(e->c, 0x23), WB(e->c, 0);
  WB(e->c, 0x22), WB(e->c, L_G);
  Get(e, L_M), Op(e, 0x6a), Set(e, L_MB);
#endif
}
static void Call(struct Em *e, u32 f) {
  WB(e->c, 0x10), WUleb(e->c, f);
  if (f < F_JUMP) Rebase(e);
}
static void CallOp(struct Em *e, void *fn) {  // args (m rde disp uimm0) already pushed
  I32(e, (i32)(uintptr_t)fn);
  Call(e, F_OP);
}
// -DBLINK_JITSTATS: ++bc->st[k] from generated code
#ifndef BLINK_JITSTATS
#define Stat(e, k) ((void)0)
#else
static void Stat(struct Em *e, int k) {
  GetAt(e, &e->bc->st[k]);
  GetAt(e, &e->bc->st[k]);
  Mem(e, 0x29, 3, 0);
  I64(e, 1);
  Op(e, 0x7c);
  Mem(e, 0x37, 3, 0);
}
#endif
static void If(struct Em *e, u8 blocktype) {
  WB(e->c, 0x04), WB(e->c, blocktype);
  ++e->depth;
}
// The browser is told which way these usually go (a "branch hint" section; one that doesn't know it
// ignores it). Without that, V8 saves every live register on the way to each memory access, for the
// sake of the call on its slow path.
static void Hint(struct Em *e, bool likely) {  // for the if that comes next
  u32 at = e->c->n;
  WBytes(e->hints, &at, sizeof(at));
  WB(e->hints, likely);
}
static void IfUsual(struct Em *e, u8 blocktype) {
  Hint(e, true);
  If(e, blocktype);
}
static void IfRare(struct Em *e, u8 blocktype) {
  Hint(e, false);
  If(e, blocktype);
}
static void Else(struct Em *e) {
  WB(e->c, 0x05);
}
static int Block(struct Em *e) {  // returns the label's depth for Br/BrIf
  WB(e->c, 0x02), WB(e->c, 0x40);
  return ++e->depth;
}
static int Loop(struct Em *e) {
  WB(e->c, 0x03), WB(e->c, 0x40);
  return ++e->depth;
}
static void Br(struct Em *e, int label) {
  WB(e->c, 0x0c), WUleb(e->c, e->depth - label);
}
static void BrIf(struct Em *e, int label) {
  WB(e->c, 0x0d), WUleb(e->c, e->depth - label);
}
static void End(struct Em *e) {
  WB(e->c, 0x0b);
  --e->depth;
}

// ---- guest registers, flags and leaving ----
//
// A block of a region keeps the guest registers it uses, and the flags, in wasm locals. They are
// loaded from the Machine where it starts, and the ones it changes are stored back where it is
// left, so that no local lives longer than its block: V8 has few registers, and a region's whole
// set in them means storing and loading those nobody needs. Only a jump to a later block of the
// region takes along what that one needs. Before a call that may fault or run a handler, the
// changed ones are stored first (WriteBack), and after a handler they are loaded again (Reload).
// Which ones those are is known from a first translation pass whose output is thrown away.

#define R_FLAGS 16  // the flags word's bit in the register masks

static void LoadReg(struct Em *e, unsigned r) {
  e->used |= 1u << r;
  e->need |= 1u << r & ~e->written;
  Get(e, L_R + r);
}
static void MarkWritten(struct Em *e, unsigned r) {
  if (e->depth != e->basedepth) e->need |= 1u << r & ~e->written;  // (set on one path only)
  e->written |= 1u << r;
  e->dirty |= 1u << r;
}
static void SetReg(struct Em *e, unsigned r) {  // stack: i64 -> register r
  Set(e, L_R + r);
  MarkWritten(e, r);
}
static void StoreRegFrom(struct Em *e, unsigned r, u8 local) {
  Get(e, local);
  SetReg(e, r);
}
static void GetF(struct Em *e) {
  e->used |= 1u << R_FLAGS;
  e->need |= 1u << R_FLAGS & ~e->written;
  Get(e, L_F);
}
static void SetF(struct Em *e) {
  Set(e, L_F);
  MarkWritten(e, R_FLAGS);
}
static void WriteBack(struct Em *e, u32 mask) {
  unsigned r;
  for (r = 0; r < 16; ++r) {
    if (mask >> r & 1) GetM(e), Get(e, L_R + r), Mem(e, 0x37, 3, kOffRegs + 8 * r);
  }
  if (mask >> R_FLAGS & 1) GetM(e), Get(e, L_F), Mem(e, 0x36, 2, kOffFlags);
}
static void Reload(struct Em *e, u32 mask) {
  unsigned r;
  for (r = 0; r < 16; ++r) {
    if (mask >> r & 1) GetM(e), Mem(e, 0x29, 3, kOffRegs + 8 * r), Set(e, L_R + r);
  }
  if (mask >> R_FLAGS & 1) GetM(e), Mem(e, 0x28, 2, kOffFlags), Set(e, L_F);
}
static void Mask32(struct Em *e) {  // (V8 drops this where the value is known to be 32 bits, an `and` not)
  Op(e, 0xa7), Op(e, 0xad);  // i32.wrap_i64, i64.extend_i32_u
}

// before a call that may fault or read machine state: the interpreter's view
static void SyncForCall(struct Em *e) {
  WriteBack(e, e->dirty);
  GetM(e);
  I32(e, (i32)(uintptr_t)e->in->xedd);
  Mem(e, 0x36, 2, kOffXedd);
  GetM(e);
  I32(e, e->len);
  Mem(e, 0x3a, 0, kOffOplen);
  GetM(e);
  I64(e, e->next);
  Mem(e, 0x37, 3, kOffIp);
}
static void ClearOplen(struct Em *e) {
  GetM(e);
  I32(e, 0);
  Mem(e, 0x3a, 0, kOffOplen);
}

// ---- guest memory ----


#define kJitRegionLive 0x4a524731u
#define kJitRegionDead 0xdeadbeefu

// Writes to code. The 64-byte lines some thread has decoded code of (blocks, translations) are
// armed: a bit each for the whole process, by a hash of the page. A write to an armed line (V8
// writing machine code, a loader patching code) disarms the page and puts it in g_written; one
// beside them (the next function of a compiler, on the page of the last) costs nothing. Each thread catches up at its
// next dispatch (the writing thread at once, through m->codestale): it forgets the decoded
// blocks of those pages, and the translations there whose bytes are not what they were made from.
// V8 puts new functions next to running ones all the time: those stay (2026-12-25; every write
// used to drop every translation of every thread).
#define kXbits 16
#define kWritten 256
static _Atomic(u64) g_xline[1 << kXbits];
static _Atomic(u32) g_written[kWritten];  // the last buckets written to, by epoch
static _Atomic(int) g_wlock;
_Atomic(unsigned) g_jitepoch;
static u32 JitPageBucket(u64 va) {
  return (u32)(((va >> 12) * 0x9E3779B97F4A7C15ull) >> (64 - kXbits));
}
// the lines of n bytes at va, of the page va is on
static u64 LineMask(u64 va, u64 n) {
  u32 a = (va & 4095) >> 6, b = MIN((va & 4095) + n - 1, 4095) >> 6;
  return ((u64)-1 >> (63 - b)) & ((u64)-1 << a);
}
static void ArmLines(struct BlockCache *bc, u64 va, u64 n) {
  u32 h = JitPageBucket(va);
  u64 x = LineMask(va, n);
  bc->has[h / 64] |= 1ull << (h & 63);
  if (~atomic_load_explicit(g_xline + h, memory_order_relaxed) & x) atomic_fetch_or(g_xline + h, x);
}
// n (at most 15) bytes of code are about to be read
void JitArmCode(struct BlockCache *bc, u64 va, unsigned n) {
  ArmLines(bc, va, n);
  if ((va & 4095) + n > 4096) ArmLines(bc, (va & -4096) + 4096, (va & 4095) + n - 4096);
}
// called by LookupAddress2 for every write to a page mapped executable, before the write: the page
// is announced when it is done, at this thread's next dispatch (else another thread could compare
// the bytes in between)
void JitCodeWritten(struct Machine *m, long long virt, u32 n) {  // n: 0 = maybe up to the page's end
  u32 i, h = JitPageBucket((u64)virt);
  struct OpCache *o = m->opcache;
  if (!(atomic_load_explicit(g_xline + h, memory_order_relaxed) & LineMask(virt, n ? n : 4096))) return;
  for (i = 0; i < o->nwritten; ++i) {
    if (i < ARRAYLEN(o->written) && o->written[i] == h) return;
  }
  if (i < ARRAYLEN(o->written)) o->written[i] = h;
  if (i <= ARRAYLEN(o->written)) o->nwritten = i + 1;  // (one more than there is room for: too many)
  atomic_store_explicit(&m->codestale, true, memory_order_release);
}
void JitAnnounce(struct Machine *m) {
  struct OpCache *o = m->opcache;
  u32 i, e, n = o->nwritten;
  o->nwritten = 0;
  while (atomic_exchange_explicit(&g_wlock, 1, memory_order_acquire)) {
  }
  e = atomic_load_explicit(&g_jitepoch, memory_order_relaxed);
  if (n > ARRAYLEN(o->written)) {
    e += kWritten;  // every thread is too far behind: it looks at everything
  } else {
    for (i = 0; i < n; ++i, ++e) {
      atomic_store(g_xline + o->written[i], 0);
      atomic_store_explicit(g_written + e % kWritten, o->written[i], memory_order_relaxed);
    }
  }
  atomic_store_explicit(&g_jitepoch, e, memory_order_release);
  atomic_store_explicit(&g_wlock, 0, memory_order_release);
}

struct Written {
  bool all;  // any page may have been written to, or unmapped
  u32 n, h[kWritten];
  u64 mask;  // bit (h & 63) of each
};
static bool InWritten(const struct Written *w, u64 va) {
  u32 i, h = JitPageBucket(va);
  if (w->all) return true;
  if (!(w->mask >> (h & 63) & 1)) return false;
  for (i = 0; i < w->n; ++i) {
    if (w->h[i] == h) return true;
  }
  return false;
}
// are the bytes this region was made from, on the pages in w, still there?
static bool RegionChanged(struct Machine *m, struct JitRegion *rg, const struct Written *w) {
  unsigned b, k, n, i;
  const struct XedDecodedInst *x;
  u8 *h, *h2;
  u64 p;
  if (!(rg->pages & w->mask)) return false;
  static int nochk = -1;  // experiment
  if (nochk < 0) nochk = !!getenv("BLINK_AOTNOCHK");
  if (nochk) return false;
  for (b = 0; b < rg->nb; ++b) {
    p = rg->pc[b];
    if (!InWritten(w, p) && ((p & 4095) + 15 <= 4096 || !InWritten(w, p + 14))) continue;
    if (!(h = LookupAddress2(m, p & -4096, PAGE_XD, 0))) return true;
    for (k = rg->start[b]; k < rg->start[b + 1]; ++k, p += n) {
      x = (const struct XedDecodedInst *)rg->ins[k].xedd;
      n = Oplength(x->op.rde);
      i = 4096 - (p & 4095);
      JitArmCode(m->bcache, p, n);  // it may stay: before its bytes are read
      if (memcmp(h + (p & 4095), x->bytes, MIN(i, n))) return true;
      if (n > i) {  // (only a block's one instruction reaches the next page)
        if (!(h2 = LookupAddress2(m, (p & -4096) + 4096, PAGE_XD, 0))) return true;
        if (memcmp(h2, x->bytes + i, n - i)) return true;
      }
    }
  }
  return false;
}

// BLINK_WASMJIT_CHECKSTALE: before a region runs, its instructions' bytes are compared with guest
// memory; a region whose code changed (or is no longer mapped executable) is logged and dropped
bool JitStale(struct Machine *m, struct JitEntry *j) {
  static int on = -1, said;
  struct JitRegion *rg = j->rg;
  unsigned b, k, n, i;
  u64 p;
  u8 *h, *h2, cur[15];
  const struct XedDecodedInst *x;
  if (on < 0) on = !!getenv("BLINK_WASMJIT_CHECKSTALE");
  if (!on || !rg) return false;
  for (b = 0; b < rg->nb; ++b) {
    for (p = rg->pc[b], k = rg->start[b]; k < rg->start[b + 1]; ++k, p += n) {
      x = (const struct XedDecodedInst *)rg->ins[k].xedd;
      n = x->length;
      if (!n || n > 15) break;
      if (!(h = LookupAddress2(m, p & -4096, PAGE_XD, 0))) goto stale;
      i = 4096 - (p & 4095);
      if (i >= n) {
        memcpy(cur, h + (p & 4095), n);
      } else {
        if (!(h2 = LookupAddress2(m, (p & -4096) + 4096, PAGE_XD, 0))) goto stale;
        memcpy(cur, h + (p & 4095), i);
        memcpy(cur + i, h2, n - i);
      }
      if (memcmp(cur, x->bytes, n)) goto stale;
    }
  }
  return false;
stale:
  if (said++ < 40) {
    LOGF("stale translation: region at %#" PRIx64 ", instruction %u at %#" PRIx64
         " was %02x %02x %02x %02x, now %s%02x %02x %02x %02x",
         j->pc, k, p, x->bytes[0], x->bytes[1], x->bytes[2], x->bytes[3],
         LookupAddress2(m, p & -4096, PAGE_XD, 0) ? "" : "(not executable) ", cur[0], cur[1], cur[2], cur[3]);
  }
  return true;
}

__attribute__((export_name("walijit_op"))) void WalijitOp(P, nexgen32e_f f) {
#ifdef BLINK_JITSTATS
  ++m->bcache->sfop[Mopcode(rde) & 1023];
#endif
  f(A);
}
__attribute__((export_name("walijit_stash"))) void WalijitStash(struct Machine *m) {
  CommitStash(m);
}

// SSE2 integer ops with a 66 prefix: x86 op -> wasm SIMD binary op (same lane semantics)
static u32 VBinary(unsigned op) {
  switch (op) {
    case 0x174: return 0x23;  // pcmpeqb  i8x16.eq
    case 0x175: return 0x2d;  // pcmpeqw  i16x8.eq
    case 0x176: return 0x37;  // pcmpeqd  i32x4.eq
    case 0x164: return 0x27;  // pcmpgtb  i8x16.gt_s
    case 0x165: return 0x31;  // pcmpgtw  i16x8.gt_s
    case 0x166: return 0x3b;  // pcmpgtd  i32x4.gt_s
    case 0x1DA: return 0x77;  // pminub   i8x16.min_u
    case 0x1DE: return 0x79;  // pmaxub   i8x16.max_u
    case 0x1EA: return 0x96;  // pminsw   i16x8.min_s
    case 0x1EE: return 0x98;  // pmaxsw   i16x8.max_s
    case 0x1FC: return 0x6e;  // paddb
    case 0x1FD: return 0x8e;  // paddw
    case 0x1FE: return 0xae;  // paddd
    case 0x1D4: return 0xce;  // paddq
    case 0x1F8: return 0x71;  // psubb
    case 0x1F9: return 0x91;  // psubw
    case 0x1FA: return 0xb1;  // psubd
    case 0x1FB: return 0xd1;  // psubq
    case 0x1DC: return 0x70;  // paddusb  i8x16.add_sat_u
    case 0x1DD: return 0x90;  // paddusw
    case 0x1D8: return 0x73;  // psubusb  i8x16.sub_sat_u
    case 0x1D9: return 0x93;  // psubusw
    case 0x1EC: return 0x6f;  // paddsb   i8x16.add_sat_s
    case 0x1ED: return 0x8f;  // paddsw
    case 0x1E8: return 0x72;  // psubsb   i8x16.sub_sat_s
    case 0x1E9: return 0x92;  // psubsw
    case 0x1E0: return 0x7b;  // pavgb    i8x16.avgr_u
    case 0x1E3: return 0x9b;  // pavgw
    case 0x1D5: return 0x95;  // pmullw   i16x8.mul
    default: return 0;
  }
}

// ---- page windows ----
//
// Several accesses of a straight run through one unchanged base register (stack slots, struct
// fields) share one page check: PlanWindow looks ahead, and when they all fall into one page
// that is in the table, its host delta stays in a local (L_W0/L_W1; 0 = no window, then each
// access asks the module's probe function). A handler or slow-path call clears the locals:
// the page may have moved.

struct Eff {      // what one instruction does, for the look-ahead
  int base;       // base register of its memory operand, -1 = none, -2 = not base + constant
  i64 disp;
  u32 size;       // bytes accessed there
  bool write;
  bool rmw;       // read, then written
  u32 wr;         // registers written
  int areg;       // register changed by a constant (adj), after the access
  i64 adj;
};

static bool Effects(const struct XedDecodedInst *x, struct Eff *f) {
  u64 rde = x->op.rde;
  unsigned op = Mopcode(rde), sz = Rexw(rde) ? 8 : Osz(rde) ? 2 : 4, k = ModrmReg(rde), s;
  unsigned rep = Rep(rde), reg = RexrReg(rde), rm = RexbRm(rde);
  bool isreg = IsModrmRegister(rde);
  memset(f, 0, sizeof(*f));
  f->base = -1, f->areg = -1;
  if (Mode(rde) != XED_MODE_LONG || Eamode(rde) != XED_MODE_LONG || Lock(rde)) return false;
#define MEMOP(n, w)                                                                  \
  do {                                                                               \
    if (!isreg) {                                                                    \
      f->size = (n), f->write = (w), f->disp = x->op.disp;                           \
      if (IsRipRelative(rde) || Sego(rde)) f->base = -2;                             \
      else if (!SibExists(rde)) f->base = rm;                                        \
      else f->base = SibHasBase(rde) && !SibHasIndex(rde) ? (int)RexbBase(rde) : -2; \
    } else if (w) {                                                                  \
      f->wr |= 1u << rm;                                                             \
      if ((n) == 1) f->wr |= 1u << (rm & 3);                                         \
    }                                                                                \
  } while (0)
#define WREG(n) (f->wr |= 1u << reg | ((n) == 1 ? 1u << (reg & 3) : 0))
  if (op < 0x040 && (op & 7) < 6 && !rep) {  // alu
    s = (op & 1) ? sz : 1;
    if ((op & 7) < 2) {
      MEMOP(s, (op >> 3) != 7);
      f->rmw = f->write;
    } else if ((op & 7) < 4) {
      MEMOP(s, false);
      if ((op >> 3) != 7) WREG(s);
    } else {
      f->wr |= 1;
    }
    return true;
  }
  if (VBinary(op) || (op >= 0x154 && op <= 0x157) || op == 0x1DB || op == 0x1DF ||
      op == 0x1EB || op == 0x1EF || (op >= 0x160 && op <= 0x162) ||
      (op >= 0x168 && op <= 0x16A) || op == 0x16C || op == 0x16D || op == 0x170 ||
      op == 0x114 || op == 0x115 || op == 0x128 || op == 0x16F) {
    MEMOP(16, false);
    return true;
  }
  if (op >= 0x500) {  // AVX: what Vex() translates
    s = Ymm(rde) ? 32 : 16;
    switch (op) {
      case 0x510: case 0x511:
        MEMOP(rep == 2 ? 8 : rep == 3 ? 4 : s, op == 0x511);
        break;
      case 0x528: case 0x56F: case 0x554 ... 0x557: case 0x5DB: case 0x5DF: case 0x5EB: case 0x5EF:
        MEMOP(s, false);
        break;
      case 0x529: case 0x52B: case 0x57F: case 0x5E7:
        MEMOP(s, true);
        break;
      case 0x577:
        return true;
      case 0x550: case 0x5D7:
        WREG(8);
        return true;
      default:
        if (op > 0x5FE || !VBinary(op - 0x400)) return false;
        MEMOP(s, false);
        break;
    }
    f->wr = 0;
    return true;
  }
  switch (op) {
    case 0x050 ... 0x057:
      f->base = 4, f->disp = -8, f->size = 8, f->write = true, f->areg = 4, f->adj = -8;
      return !Osz(rde);
    case 0x0E8:
      f->base = 4, f->disp = -8, f->size = 8, f->write = true, f->areg = 4, f->adj = -8;
      return true;
    case 0x0C3:
      f->base = 4, f->size = 8, f->areg = 4, f->adj = 8;
      return !rep;
    case 0x058 ... 0x05F:
      f->base = 4, f->size = 8, f->areg = 4, f->adj = 8;
      f->wr = 1u << RexbSrm(rde);
      return !Osz(rde);
    case 0x070 ... 0x07F: case 0x180 ... 0x18F: case 0x0A8: case 0x0A9: case 0x10D: case 0x118 ... 0x11F:
      return true;
    case 0x080: case 0x081: case 0x083:
      if (isreg && op != 0x080 && Rexw(rde) && (k == 0 || k == 5)) {
        f->areg = rm, f->adj = k ? -(i64)x->op.uimm0 : (i64)x->op.uimm0;
        return true;
      }
      MEMOP(op == 0x080 ? 1 : sz, k != 7);
      f->rmw = f->write;
      return true;
    case 0x084: MEMOP(1, false); return true;
    case 0x085: MEMOP(sz, false); return true;
    case 0x088: case 0x0C6: MEMOP(1, true); return true;
    case 0x089: case 0x0C7: MEMOP(sz, true); return true;
    case 0x08A: MEMOP(1, false); WREG(1); return true;
    case 0x08B: case 0x140 ... 0x14F: case 0x1AF: case 0x069: case 0x06B:
      MEMOP(sz, false); WREG(sz); return true;
    case 0x08D:
      if (Rexw(rde) && !isreg && !IsRipRelative(rde) &&
          (SibExists(rde) ? SibHasBase(rde) && !SibHasIndex(rde) && RexbBase(rde) == reg
                          : rm == reg)) {
        f->areg = reg, f->adj = x->op.disp;
      } else {
        WREG(8);
      }
      return true;
    case 0x0B0 ... 0x0BF:
      f->wr = 1u << RexbSrm(rde) | 1u << (RexbSrm(rde) & 3);
      return true;
    case 0x1B6: case 0x1BE: MEMOP(1, false); WREG(8); return true;
    case 0x1B7: case 0x1BF: MEMOP(2, false); WREG(8); return true;
    case 0x063: MEMOP(4, false); WREG(8); return true;
    case 0x190 ... 0x19F: MEMOP(1, true); return true;
    case 0x0FE: case 0x0FF:
      if (k > 1) return false;
      MEMOP(op == 0x0FE ? 1 : sz, true);
      f->rmw = f->write;
      return true;
    case 0x0C1: case 0x0D1: MEMOP(sz, true); f->rmw = f->write; return true;
    case 0x0F6: case 0x0F7:
      if (k > 5 || k == 1) return false;
      MEMOP(op == 0x0F6 ? 1 : sz, k == 2 || k == 3);
      f->rmw = f->write;
      if (k >= 4) f->wr |= 1 | 4;
      return true;
    case 0x110: case 0x111: MEMOP(rep == 2 ? 8 : rep == 3 ? 4 : 16, op == 0x111); break;
    case 0x129: case 0x17F: MEMOP(16, true); break;
    case 0x16E: MEMOP(Rexw(rde) ? 8 : 4, false); return true;
    case 0x17E:
      if (rep == 3) {
        MEMOP(8, false);
      } else {
        MEMOP(Rexw(rde) ? 8 : 4, true);
      }
      return true;
    case 0x1D6: case 0x113: case 0x117: MEMOP(8, true); break;
    case 0x112: case 0x116: MEMOP(8, false); return true;
    case 0x151: case 0x158: case 0x159: case 0x15C ... 0x15F:
      MEMOP(rep == 2 ? 8 : rep == 3 ? 4 : 16, false);
      return true;
    case 0x12A: MEMOP(Rexw(rde) ? 8 : 4, false); return true;
    case 0x12E: case 0x12F: MEMOP(Osz(rde) ? 8 : 4, false); return true;
    case 0x150: case 0x1D7: WREG(8); return true;
    case 0x171: case 0x172: case 0x173: return true;
    default: return false;
  }
  f->wr = 0;  // xmm destinations, not general registers
  return true;
#undef MEMOP
#undef WREG
}

static u32 JitTlbIndex(i64 va) {
  return (u64)va >> 12 & (BLINK_JIT_TLB - 1);
}
// no page: a page that has another entry, and neither does the page after it have this one, so that
// addresses looked up here are never in 0..4095 from it
static i64 NoTag(u32 i) {
  return ((i64)(i ^ BLINK_JIT_TLB / 2) << 12) - 1;
}
// JitTlbIndex(va) * 32: where the page's entry is in bc->tlb. The table's address goes into the
// offset of the loads from it (TlbOff), which costs them nothing.
static void TlbEntry(struct Em *e, u8 va) {
  _Static_assert(BLINK_JIT_TLB <= 1 << 20, "the index is in the address's low half");
  Get(e, va);
  Op(e, 0xa7);  // i32.wrap_i64
  I32(e, 12 - 5), Op(e, 0x76);
  I32(e, (BLINK_JIT_TLB - 1) * sizeof(struct JitTlb));
  Op(e, 0x71);  // i32.and
  AddG(e);
}

static u32 TlbOff(struct Em *e, u32 field) {
  _Static_assert(sizeof(struct JitTlb) == 1 << 5, "TlbEntry shifts by it");
  return (u32)(uintptr_t)e->bc->tlb + field;
}
static u32 TagOff(struct Em *e, bool write) {
  return TlbOff(e, write ? offsetof(struct JitTlb, wtag) : offsetof(struct JitTlb, rtag));
}

// -> i32: the page of entry L_H has all of the size bytes at L_VA
static void InPage(struct Em *e, u32 size, bool write) {
  Get(e, L_H), Mem(e, 0x29, 3, TagOff(e, write));
  Get(e, L_VA), Op(e, 0x7d);               // as JitInPage
  I64(e, (i64)size - 4097), Op(e, 0x5a);  // i64.ge_u
}

// before instruction k of the block (ending at kend): open a window for the accesses through
// its base register from here on, when there are two or more
static void PlanWindow(struct Em *e, unsigned k, unsigned kend) {
  struct Eff f;
  int base, w, n = 0;
  unsigned i, last = k;
  i64 at = 0, lo = 0, hi = 0, a, b;
  bool wr = false;
  for (w = 0; w < 2; ++w) {
    if (e->win[w].base >= 0 && k >= e->win[w].end) e->win[w].base = -1;
  }
  if (!Effects((struct XedDecodedInst *)e->rg->ins[k].xedd, &f) || (base = f.base) < 0) return;
  if (e->win[0].base == base || e->win[1].base == base) return;
  if (e->win[w = 0].base >= 0 && e->win[w = 1].base >= 0) return;
  for (i = k; i < kend; ++i) {
    if (!Effects((struct XedDecodedInst *)e->rg->ins[i].xedd, &f)) break;
    if (f.base == base) {
      a = at + f.disp, b = a + f.size;
      if (n) a = a < lo ? a : lo, b = b > hi ? b : hi;
      if (b - a > 4096) break;
      lo = a, hi = b, wr |= f.write, last = i;
      n += f.rmw ? 2 : 1;  // (it asks twice)
    }
    if (f.wr >> base & 1) break;
    if (f.areg == base) at += f.adj;
  }
  if (n < 2) return;
  e->win[w].base = base;
  e->win[w].end = last + 1;
  LoadReg(e, base);
  if (lo) I64(e, lo), Op(e, 0x7c);
  Set(e, L_VA);
  TlbEntry(e, L_VA);
  Set(e, L_H);
  Get(e, L_H), Mem(e, 0x28, 2, TlbOff(e, offsetof(struct JitTlb, delta))), Set(e, L_W0 + w);
  InPage(e, hi - lo, wr);
  Op(e, 0x45);  // i32.eqz
  IfRare(e, 0x40);
  I32(e, 0), Set(e, L_W0 + w);
  End(e);
}
static void CloseWindows(struct Em *e) {  // at run time: the page table may have changed
  int w;
  for (w = 0; w < 2; ++w) {
    if (e->win[w].base >= 0) I32(e, 0), Set(e, L_W0 + w);
  }
}
static void UseWindow(struct Em *e, int base) {  // for the access at L_VA
  e->acc = base < 0 ? -1 : e->win[0].base == base ? 0 : e->win[1].base == base ? 1 : -1;
}

// -> i32 condition: VA can be reached directly (then HostAddr gives its address)
static void MemCheck(struct Em *e, u32 size, bool write) {
  if (e->acc >= 0) {
    Get(e, L_W0 + e->acc);
    WB(e->c, 0x22), WB(e->c, L_DL);  // local.tee
    Op(e, 0x45);
    IfRare(e, 0x40);
    Get(e, L_VA);
    Get(e, L_VA), I64(e, size - 1), Op(e, 0x7c);
    Call(e, F_IMPORTS + g_nfun + (write ? 2 : 1));
    Set(e, L_DL);
    End(e);
    Get(e, L_DL), I32(e, 0), Op(e, 0x47);  // i32.ne: 0 or 1, callers and it with more
    return;
  }
  TlbEntry(e, L_VA);
  Set(e, L_H);
  InPage(e, size, write);
}

static void HostAddr(struct Em *e, bool write) {  // -> i32 host address of VA
  Get(e, L_VA);
  Op(e, 0xa7);
  if (e->acc >= 0) {
    Get(e, L_DL);
  } else {
    Get(e, L_H);
    Mem(e, 0x28, 2, TlbOff(e, offsetof(struct JitTlb, delta)));
  }
  Op(e, 0x6a);
  AddG(e);
}

static const u8 kLoadOp[4] = {0x31, 0x33, 0x35, 0x29};   // i64.load8_u..i64.load
static const u8 kStoreOp[4] = {0x3c, 0x3d, 0x3e, 0x37};  // i64.store8..i64.store

// x86 programs count on other threads seeing their stores in order, and their loads done in order.
// An x86 host does that for plain accesses; others (ARM) don't, and there the program's aligned
// accesses are atomic ones, as in the interpreter's Load64/Store64 (which needs no such test).
// The host is x86 for sure when 0/0 has its sign bit set: only x86 makes that NaN.
static bool HostReorders(void) {
  static int on = -1;
  if (on < 0) {
    union {
      float f;
      u32 i;
    } u;
    volatile float z = 0;
    const char *v = getenv("BLINK_WASMJIT_ORDER");
    u.f = z / z;
    on = v ? atoi(v) : !(u.i >> 31);
  }
  return on;
}
static const u8 kAtomicLoadOp[4] = {0x14, 0x15, 0x16, 0x11};   // i64.atomic.load8_u..
static const u8 kAtomicStoreOp[4] = {0x1b, 0x1c, 0x1d, 0x18};  // i64.atomic.store8..
bool JitHostReorders(void) {
  return HostReorders();
}
static void AtomicMem(struct Em *e, u8 op, unsigned lg) {
  WB(e->c, 0xfe);
  Mem(e, op, lg, 0);
}

static void FlagsForFault(struct Em *);

static void EmitLoad(struct Em *e, unsigned lg) {  // VA -> i64 (zero-extended)
  MemCheck(e, 1u << lg, false);
  IfUsual(e, 0x7e);
  HostAddr(e, false);
  if (!HostReorders()) {
    Mem(e, kLoadOp[lg], 0, 0);
  } else if (!lg) {
    AtomicMem(e, kAtomicLoadOp[lg], lg);
  } else {
    WB(e->c, 0x22), WB(e->c, L_H);  // local.tee
    I32(e, (1 << lg) - 1), Op(e, 0x71);
    If(e, 0x7e);
    Get(e, L_H), Mem(e, kLoadOp[lg], 0, 0);
    Else(e);
    Get(e, L_H), AtomicMem(e, kAtomicLoadOp[lg], lg);
    End(e);
  }
  Else(e);
  FlagsForFault(e);
  SyncForCall(e);
  Get(e, L_M);
  Get(e, L_VA);
  I32(e, lg);
  Call(e, F_LOAD);
  CloseWindows(e);
  End(e);
}

static void EmitStore(struct Em *e, unsigned lg, u8 val) {  // [VA] = val
  MemCheck(e, 1u << lg, true);
  IfUsual(e, 0x40);
  HostAddr(e, true);
  if (!HostReorders()) {
    Get(e, val), Mem(e, kStoreOp[lg], 0, 0);
  } else if (!lg) {
    Get(e, val), AtomicMem(e, kAtomicStoreOp[lg], lg);
  } else {
    WB(e->c, 0x22), WB(e->c, L_H);
    I32(e, (1 << lg) - 1), Op(e, 0x71);
    If(e, 0x40);
    Get(e, L_H), Get(e, val), Mem(e, kStoreOp[lg], 0, 0);
    Else(e);
    Get(e, L_H), Get(e, val), AtomicMem(e, kAtomicStoreOp[lg], lg);
    End(e);
  }
  Else(e);
  FlagsForFault(e);
  SyncForCall(e);
  Get(e, L_M);
  Get(e, L_VA);
  I32(e, lg);
  Get(e, val);
  Call(e, F_STORE);
  CloseWindows(e);
  End(e);
}

// L_VA = effective address of the modrm memory operand
static void EmitEa(struct Em *e, bool seg) {
  u64 rde = e->rde;
  int base = -1;
  bool any = false;
  if (IsRipRelative(rde)) {
    I64(e, (i64)(e->next + e->disp));
  } else {
    if (!SibExists(rde)) {
      LoadReg(e, base = RexbRm(rde));
      any = true;
    } else {
      if (SibHasBase(rde)) {
        LoadReg(e, base = RexbBase(rde));
        any = true;
      }
      if (SibHasIndex(rde)) {
        base = -1;
        LoadReg(e, Rexx(rde) << 3 | SibIndex(rde));
        if (SibScale(rde)) {
          I64(e, SibScale(rde));
          Op(e, 0x86);  // i64.shl
        }
        if (any) Op(e, 0x7c);
        any = true;
      }
    }
    if (e->disp || !any) {
      I64(e, e->disp);
      if (any) Op(e, 0x7c);
    }
  }
  if (seg && Sego(rde)) {
    base = -1;
    GetM(e);
    Mem(e, 0x29, 3, kOffSegBase(Sego(rde) - 1));
    Op(e, 0x7c);
  }
  Set(e, L_VA);
  UseWindow(e, base);
}

// value of the r/m operand (register or memory), lg 2 or 3, zero-extended
static void ReadEv(struct Em *e, unsigned lg) {
  if (IsModrmRegister(e->rde)) {
    LoadReg(e, RexbRm(e->rde));
    if (lg == 2) Mask32(e);
  } else {
    EmitEa(e, true);
    EmitLoad(e, lg);
  }
}

// write local to the r/m operand; for memory, L_VA must still hold its address
static void StoreWordReg(struct Em *, unsigned, u8);
static void WriteEv(struct Em *e, unsigned lg, u8 val) {
  if (IsModrmRegister(e->rde)) {
    if (lg == 1) {
      StoreWordReg(e, RexbRm(e->rde), val);
    } else {
      StoreRegFrom(e, RexbRm(e->rde), val);
    }
  } else {
    EmitStore(e, lg, val);
  }
}

// ---- flags ----
//
// add/sub/logic/inc/dec don't compute flags: they keep their operands and result in L_FX,
// L_FY, L_FZ (e->lz says what they are), a jcc/setcc/cmovcc compares those directly, and the
// flags word (L_F) is made only where it may be read otherwise: at an exit whose target needs
// it, before a handler, before instructions that keep part of it.

enum { K_NONE, K_ADD, K_SUB, K_LOGIC, K_INC, K_DEC };
#define kAllFlags (CF | ZF | SF | OF | AF | PF)

static int FlagsAt(struct Em *e, u64 pc) {  // flags the code at pc may read (-1: any)
  return GetNeededFlags(e->m, pc, kAllFlags);
}
static bool NeedFlags(struct Em *e) {
  return FlagsAt(e, e->next) != 0;
}

// L_F's arithmetic flags from the kept operands; those not in need are left 0
static void EmitFlags(struct Em *e, int need) {
  int kind = e->lz;
  unsigned bits = e->lzbits;
  bool add = kind == K_ADD || kind == K_INC;
  bool incdec = kind == K_INC || kind == K_DEC;
  GetF(e);
  I32(e, ~((incdec ? 0 : CF) | ZF | SF | OF | AF | 0xFF000000u));
  Op(e, 0x71);
  if (need & ZF) {
    Get(e, L_FZ);
    Op(e, 0x50);  // i64.eqz
    I32(e, FLAGS_ZF);
    Op(e, 0x74);
    Op(e, 0x72);
  }
  if (need & SF) {
    Get(e, L_FZ);
    I64(e, bits - 1);
    Op(e, 0x88);
    Op(e, 0xa7);
    I32(e, FLAGS_SF);
    Op(e, 0x74);
    Op(e, 0x72);
  }
  if (need & PF) {  // lazy parity byte
    Get(e, L_FZ);
    Op(e, 0xa7);
    I32(e, 24);
    Op(e, 0x74);
    Op(e, 0x72);
  }
  if (kind != K_LOGIC) {
    if (!incdec && (need & CF)) {
      if (add) {
        Get(e, L_FZ), Get(e, L_FY);
      } else {
        Get(e, L_FX), Get(e, L_FY);
      }
      Op(e, 0x54);  // i64.lt_u
      Op(e, 0x72);
    }
    if (need & AF) {
      if (add) {
        Get(e, L_FZ), I64(e, 15), Op(e, 0x83);
        Get(e, L_FY), I64(e, 15), Op(e, 0x83);
      } else {
        Get(e, L_FX), I64(e, 15), Op(e, 0x83);
        Get(e, L_FZ), I64(e, 15), Op(e, 0x83);
      }
      Op(e, 0x54);
      I32(e, FLAGS_AF);
      Op(e, 0x74);
      Op(e, 0x72);
    }
    if (need & OF) {
      if (add) {  // (z ^ x) & (z ^ y)
        Get(e, L_FZ), Get(e, L_FX), Op(e, 0x85);
        Get(e, L_FZ), Get(e, L_FY), Op(e, 0x85);
      } else {  // (x ^ y) & (z ^ x)
        Get(e, L_FX), Get(e, L_FY), Op(e, 0x85);
        Get(e, L_FZ), Get(e, L_FX), Op(e, 0x85);
      }
      Op(e, 0x83);
      I64(e, bits - 1);
      Op(e, 0x88);
      Op(e, 0xa7);
      I32(e, 1), Op(e, 0x71);
      I32(e, FLAGS_OF);
      Op(e, 0x74);
      Op(e, 0x72);
    }
  }
  SetF(e);
}

// the flags of X op Y = Z (masked to the operand width) are pending, if read later
static void SetLazy(struct Em *e, int kind, unsigned bits) {
  e->lz = K_NONE;
  if (!NeedFlags(e)) return;
  if (kind != K_LOGIC) Get(e, L_X), Set(e, L_FX), Get(e, L_Y), Set(e, L_FY);
  Get(e, L_Z), Set(e, L_FZ);
  e->lz = kind;
  e->lzbits = bits;
  e->lzpc = e->pc;
}
// make the pending flags real; the code that follows on this path reads those in L_F
static void SettleFlags(struct Em *e) {
  int need;
  if (!e->lz) return;
  if ((need = FlagsAt(e, e->pc))) EmitFlags(e, need);
  e->lz = K_NONE;
}
// on a path that leaves the straight line (slow path that may fault, handler): real there,
// still pending on the other
static void FlagsForFault(struct Em *e) {
  int need;
  if (e->lz && e->lzpc != e->pc && (need = FlagsAt(e, e->pc))) EmitFlags(e, need);
}
// these leave the pending flags alone or replace them all, and call no handler
static bool KeepsLazy(u64 rde) {
  unsigned op = Mopcode(rde), r = ModrmReg(rde);
  if (op < 0x040) return (op & 7) < 6 && (op >> 3) != 2 && (op >> 3) != 3;
  switch (op) {
    case 0x080: case 0x081: case 0x083: return r != 2 && r != 3;
    case 0x084: case 0x085: case 0x0A8: case 0x0A9: case 0x088: case 0x089: case 0x08A:
    case 0x08B: case 0x08D: case 0x0C6: case 0x0C7: case 0x0B0 ... 0x0BF: case 0x1B6:
    case 0x1B7: case 0x1BE: case 0x1BF: case 0x063: case 0x050 ... 0x05F: case 0x070 ... 0x07F:
    case 0x180 ... 0x18F: case 0x140 ... 0x14F: case 0x190 ... 0x19F: case 0x10D: case 0x118 ... 0x11F:
      return true;
    default: return false;
  }
}

// a kept value in the width it is compared in: i64, or i32 (sign-extended if asked)
static void LzGet(struct Em *e, u8 local, bool sgn) {
  Get(e, local);
  if (e->lzbits == 64) return;
  Op(e, 0xa7);
  if (sgn && e->lzbits < 32) Op(e, e->lzbits == 8 ? 0xc0 : 0xc1);  // i32.extend8_s/16_s
}
static void LzCmp(struct Em *e, u8 op64) {
  Op(e, e->lzbits == 64 ? op64 : op64 - 0x0b);  // i64.eq.. -> i32.eq..
}
static void LzZero(struct Em *e) {
  if (e->lzbits == 64) {
    I64(e, 0);
  } else {
    I32(e, 0);
  }
}

// condition cc from the kept operands; false: needs the flags word
static bool LazyCond(struct Em *e, unsigned cc) {
  static const u8 kCmp[8] = {0, 0x54, 0x51, 0x58, 0, 0, 0x53, 0x57};  // lt_u eq le_u . . lt_s le_s
  static const u8 kNot[8] = {0, 0x5a, 0x52, 0x56, 0, 0, 0x59, 0x55};  // ge_u ne gt_u . . ge_s gt_s
  unsigned c = cc >> 1;
  bool neg = cc & 1;
  switch (c) {
    case 2:  // E
      LzGet(e, L_FZ, false), LzZero(e), LzCmp(e, neg ? 0x52 : 0x51);
      return true;
    case 4:  // S
      LzGet(e, L_FZ, true), LzZero(e), LzCmp(e, neg ? 0x59 : 0x53);
      return true;
    case 5:  // P
      return false;
    default:
      break;
  }
  if (e->lz == K_SUB && c) {
    LzGet(e, L_FX, c >= 6), LzGet(e, L_FY, c >= 6), LzCmp(e, neg ? kNot[c] : kCmp[c]);
    return true;
  }
  if (e->lz == K_LOGIC) {  // CF = OF = 0
    if (c < 2) {
      I32(e, neg);
    } else if (c == 3) {
      LzGet(e, L_FZ, false), LzZero(e), LzCmp(e, neg ? 0x52 : 0x51);
    } else {
      LzGet(e, L_FZ, true), LzZero(e), LzCmp(e, neg ? kNot[c] : kCmp[c]);
    }
    return true;
  }
  if (e->lz == K_ADD && c == 1) {
    LzGet(e, L_FZ, false), LzGet(e, L_FY, false), LzCmp(e, neg ? 0x5a : 0x54);
    return true;
  }
  return false;
}

// i32 condition for jcc code cc (0..15) from m->flags
static void EmitCond(struct Em *e, unsigned cc) {
  if (e->lz) {
    if (LazyCond(e, cc)) return;
    EmitFlags(e, FlagsAt(e, e->pc));
    e->lz = K_NONE;
  }
  GetF(e);
  Set(e, L_H);  // reuse the i32 local
  switch (cc >> 1) {
    case 0:  // O
      Get(e, L_H), I32(e, FLAGS_OF), Op(e, 0x76);
      break;
    case 1:  // B
      Get(e, L_H);
      break;
    case 2:  // E
      Get(e, L_H), I32(e, FLAGS_ZF), Op(e, 0x76);
      break;
    case 3:  // BE: CF | ZF
      Get(e, L_H), I32(e, FLAGS_ZF), Op(e, 0x76), Get(e, L_H), Op(e, 0x72);
      break;
    case 4:  // S
      Get(e, L_H), I32(e, FLAGS_SF), Op(e, 0x76);
      break;
    case 5:  // P: even parity of the lazy byte
      Get(e, L_H), I32(e, 24), Op(e, 0x76), Op(e, 0x69), I32(e, 1), Op(e, 0x73);
      break;
    case 6:  // L: SF != OF
      Get(e, L_H), I32(e, FLAGS_SF), Op(e, 0x76);
      Get(e, L_H), I32(e, FLAGS_OF), Op(e, 0x76);
      Op(e, 0x73);
      break;
    case 7:  // LE: ZF | (SF != OF)
      Get(e, L_H), I32(e, FLAGS_SF), Op(e, 0x76);
      Get(e, L_H), I32(e, FLAGS_OF), Op(e, 0x76);
      Op(e, 0x73);
      Get(e, L_H), I32(e, FLAGS_ZF), Op(e, 0x76);
      Op(e, 0x72);
      break;
  }
  I32(e, 1);
  Op(e, 0x71);
  if (cc & 1) {
    I32(e, 1);
    Op(e, 0x73);
  }
}

// ---- instructions ----

static bool IsPlain(u64 rde) {  // 64-bit mode, 32/64-bit operands, no prefixes we skip
  return Mode(rde) == XED_MODE_LONG && Eamode(rde) == XED_MODE_LONG &&
         !Osz(rde) && !Lock(rde);
}

#ifdef BLINK_OLDOPS  // A/B: without the SIMD, bsf/bsr, 8/16-bit forms of 12-05
#define NEWOPS 0
#else
#define NEWOPS 1
#endif

// 64-bit mode, 16-bit operand (66 prefix, no rex.w)
static bool IsPlain16(u64 rde) {
  return NEWOPS && Mode(rde) == XED_MODE_LONG && Eamode(rde) == XED_MODE_LONG &&
         Osz(rde) && !Rexw(rde) && !Lock(rde) && !Rep(rde);
}

static unsigned Lg(u64 rde) {
  return Rexw(rde) ? 3 : 2;
}

// i32: something needs the dispatcher (signal, code or page-table change)
static void AttnCond(struct Em *e) {
  _Static_assert(!(kOffAttn & 3) && offsetof(struct Machine, invalidated) == kOffAttn + 1 &&
                     offsetof(struct Machine, codestale) == kOffAttn + 2 &&
                     offsetof(struct Machine, attnzero) == kOffAttn + 3,
                 "tested as one word");
  GetM(e), Mem(e, 0x28, 2, kOffAttn);
#ifdef BLINK_JITBLOCK
  GetG(e), I32(e, kBlockTick), Op(e, 0x6a), Mem(e, 0x28, 2, 0), Op(e, 0x72);
#endif
}

// BLINK_WASMJIT_<name>=N: tuning, for measurements
static int Knob(int i) {
  static const char *const kName[] = {"BLINK_WASMJIT_BLOCKS", "BLINK_WASMJIT_INSNS",
                                      "BLINK_WASMJIT_DYN", "BLINK_WASMJIT_GROW"};
  static const int kDef[] = {BLINK_REGION, BLINK_REGION_INSNS, BLINK_DYN_PER_JUMP, BLINK_GROW_PER_BYTE};
  static int v[4] = {-1, -1, -1, -1};
  if (v[i] < 0) {
    const char *s = getenv(kName[i]);
    v[i] = s ? atoi(s) : kDef[i];
    if (v[i] > kDef[i] && i < 2) v[i] = kDef[i];
  }
  return v[i];
}

static u32 JitMapSlot(struct JitRegion *rg, u64 pc) {
  return (pc ^ (pc >> 7)) & (rg->nmap - 1);
}

// stopping because of AttnCond: the host's word becomes Blink's own flag, so that the dispatcher returns
// to the loop that answers it (else it would come straight back, a block at a time)
static void TakeTick(struct Em *e) {
#ifdef BLINK_JITBLOCK
  GetG(e), I32(e, kBlockTick), Op(e, 0x6a), Mem(e, 0x28, 2, 0);
  If(e, 0x40);
  GetM(e), I32(e, 1), Mem(e, 0x3a, 0, kOffAttn);
  End(e);
#endif
}

static int RegionIndex(struct JitRegion *rg, u64 pc) {
  unsigned i;
  for (i = 0; i < rg->nb; ++i) {
    if (rg->pc[i] == pc) return i;
  }
  return -1;
}

// a counter for one way out of the region (from: the ret or indirect jump, 0 = fixed target)
static i32 NewSite(struct Em *e, u64 from) {
  unsigned i = e->rg->nsites++;
  if (!e->rg->sites) return 1;  // first pass
  e->rg->sites[i].count = 0;
  e->rg->sites[i].rg = e->rg;
  e->rg->sites[i].from = from;
  return (i32)(uintptr_t)(e->rg->sites + i);
}

// leave the function with L_NIP as the next ip: to the dispatcher (site 0), or on to the
// translated block there, counted by the site
static void Put(struct Em *e) {  // before a jump to another block or out
  WriteBack(e, e->dirty);
}
static void Leave(struct Em *e, i32 site) {
  I32(e, site);
  Set(e, L_SITE);
  Put(e);
  Br(e, e->outdepth);
}

// go to guest pc: within the region if it's one of its blocks (going back only if nothing
// needs the dispatcher: signal, code or page-table change), else out
static void Exit(struct Em *e, u64 pc) {
  int t = RegionIndex(e->rg, pc), need;
  u32 dirty;
  if (e->lz && (need = FlagsAt(e, pc))) EmitFlags(e, need);
  if (t > e->cur) {  // a later block: its wasm block is still open, br lands on its code
    Stat(e, JS_XIN);  // (forward only, so no loop can form without the checks below)
    Put(e);
    if (e->pass2) Reload(e, e->bneed[t] & ~(e->bneed[e->cur] | e->written));  // (it has the rest)
    Br(e, e->loopdepth + 2 * ((int)e->rg->nb - t) - 1);
    return;
  }
  I64(e, pc), Set(e, L_NIP);
  dirty = e->dirty;
  if (t != e->cur || !e->selfdepth) Put(e), e->dirty = 0;  // (once, for both ways on)
  if (t >= 0) {
    AttnCond(e);
    IfRare(e, 0x40);
    Stat(e, JS_XATTN);
    TakeTick(e);
    Leave(e, 0);
    End(e);
    Stat(e, JS_XIN);
    if (t == e->cur && e->selfdepth) {
      Br(e, e->selfdepth);
      e->dirty = dirty;
      return;
    }
    I32(e, t);
    Set(e, L_K);
    Br(e, e->loopdepth);
    e->dirty = dirty;
    return;
  }
  Stat(e, (pc ^ e->pc) & -4096 ? JS_XPAGE : JS_XSAME);
  Leave(e, NewSite(e, 0));
  e->dirty = dirty;
}

// ret and indirect jumps, target in a local: compare with the blocks of the region it was
// seen to go to (rg->dyn, found by the site's counter), else out
static void ExitTo(struct Em *e, u8 target) {
  unsigned i;
  Put(e), e->dirty = 0;
  for (i = 0; i < e->rg->ndyn; ++i) {
    if (e->rg->dyn[i].from != e->pc) continue;
    Get(e, target);
    I64(e, e->rg->dyn[i].to);
    Op(e, 0x51);  // i64.eq
    If(e, 0x40);
    Exit(e, e->rg->dyn[i].to);
    End(e);
  }
  Get(e, target), Set(e, L_NIP);
  if (e->rg->nb > 1) {
    // another block of the region: t = map[slot]; if (t >> 8 == target && !attention) go on there
    Get(e, target);
    Get(e, target), I64(e, 7), Op(e, 0x88), Op(e, 0x85);  // shr_u, xor
    Op(e, 0xa7), I32(e, e->rg->nmap - 1), Op(e, 0x71);
    I32(e, 3), Op(e, 0x74), AddG(e);
    Mem(e, 0x29, 3, (u32)(uintptr_t)e->rg->map);
    WB(e->c, 0x22), WB(e->c, L_D);  // tee
    I64(e, 8), Op(e, 0x88);
    Get(e, L_NIP), Op(e, 0x51);
    If(e, 0x40);
    AttnCond(e), Op(e, 0x45);
    IfUsual(e, 0x40);
    Stat(e, JS_XIN);
    Get(e, L_D), Op(e, 0xa7), I32(e, 255), Op(e, 0x71), Set(e, L_K);
    Br(e, e->loopdepth);
    End(e), End(e);
  }
  Leave(e, NewSite(e, e->pc));
}

static void EmPush(struct Em *e, u8 val) {
  LoadReg(e, 4);
  I64(e, 8);
  Op(e, 0x7d);
  Set(e, L_VA);
  UseWindow(e, 4);
  EmitStore(e, 3, val);
  StoreRegFrom(e, 4, L_VA);
}

static void EmPop(struct Em *e) {  // -> L_T
  LoadReg(e, 4);
  Set(e, L_VA);
  UseWindow(e, 4);
  EmitLoad(e, 3);
  Set(e, L_T);
  Get(e, L_VA);
  I64(e, 8);
  Op(e, 0x7c);
  Set(e, L_VA);
  StoreRegFrom(e, 4, L_VA);
}

static void MaskLg(struct Em *e, unsigned lg) {
  if (lg == 2) Mask32(e);
  if (lg == 1) I64(e, 0xffff), Op(e, 0x83);
  if (lg == 0) I64(e, 0xff), Op(e, 0x83);
}

// byte registers: without REX, 4-7 are ah/ch/dh/bh (not translated)
static bool ByteRegOk(u64 rde, unsigned r) {
  return Rex(rde) || r < 4;
}
static void StoreByteReg(struct Em *e, unsigned r, u8 val) {  // low byte only
  LoadReg(e, r);
  I64(e, ~(i64)0xff);
  Op(e, 0x83);
  Get(e, val);
  I64(e, 0xff);
  Op(e, 0x83);
  Op(e, 0x84);  // i64.or
  SetReg(e, r);
}
static void StoreWordReg(struct Em *e, unsigned r, u8 val) {  // low 16 bits only
  LoadReg(e, r);
  I64(e, ~(i64)0xffff);
  Op(e, 0x83);
  Get(e, val);
  I64(e, 0xffff);
  Op(e, 0x83);
  Op(e, 0x84);
  SetReg(e, r);
}
static void ReadEw(struct Em *e) {
  if (IsModrmRegister(e->rde)) {
    LoadReg(e, RexbRm(e->rde));
    I64(e, 0xffff);
    Op(e, 0x83);
  } else {
    EmitEa(e, true);
    EmitLoad(e, 1);
  }
}
static void ReadEb(struct Em *e) {
  if (IsModrmRegister(e->rde)) {
    LoadReg(e, RexbRm(e->rde));
    I64(e, 0xff);
    Op(e, 0x83);
  } else {
    EmitEa(e, true);
    EmitLoad(e, 0);
  }
}
static void WriteEb(struct Em *e, u8 val) {  // memory: L_VA still holds the address
  if (IsModrmRegister(e->rde)) {
    StoreByteReg(e, RexbRm(e->rde), val);
  } else {
    EmitStore(e, 0, val);
  }
}

enum { DST_EV = -1, DST_GV = -2 };

// Z = X op Y (masked), flags if read later, write back unless cmp/test
static void Alu(struct Em *e, int alu, unsigned lg, int dst) {
  bool write = alu != 7 && alu != 8;  // 7 cmp, 8 test
  int kind;
  bool w32 = lg == 2 && (alu == 0 || alu == 5 || alu == 7);
  Get(e, L_X);
  if (w32) Op(e, 0xa7);
  Get(e, L_Y);
  if (w32) Op(e, 0xa7);
  switch (alu) {
    case 0:
      Op(e, w32 ? 0x6a : 0x7c), kind = K_ADD;
      break;
    case 1:
      Op(e, 0x84), kind = K_LOGIC;
      break;
    case 4:
    case 8:
      Op(e, 0x83), kind = K_LOGIC;
      break;
    case 5:
    case 7:
      Op(e, w32 ? 0x6b : 0x7d), kind = K_SUB;
      break;
    case 6:
      Op(e, 0x85), kind = K_LOGIC;
      break;
    default:
      __builtin_unreachable();
  }
  if (w32) {
    Op(e, 0xad);
  } else if (kind != K_LOGIC) {  // (and, or, xor of values this wide stay this wide)
    MaskLg(e, lg);
  }
  Set(e, L_Z);
  SetLazy(e, kind, 8 << lg);
  if (write) {
    if (dst == DST_EV) {
      if (lg) {
        WriteEv(e, lg, L_Z);
      } else {
        WriteEb(e, L_Z);
      }
    } else if (dst == DST_GV) {
      if (lg == 1) {
        StoreWordReg(e, RexrReg(e->rde), L_Z);
      } else {
        StoreRegFrom(e, RexrReg(e->rde), L_Z);
      }
    } else if (lg) {
      StoreRegFrom(e, dst, L_Z);
    } else {
      StoreByteReg(e, dst, L_Z);
    }
  }
}

static bool IsAluOk(int alu) {
  return alu == 0 || alu == 1 || alu == 4 || alu == 5 || alu == 6 || alu == 7;
}

static void Fallback(struct Em *, bool);

// ---- guarded paths: native when the condition holds, else Blink's handler ----

static bool IsSse(u64 rde) {
  return Mode(rde) == XED_MODE_LONG && Eamode(rde) == XED_MODE_LONG && !Lock(rde);
}

// open an if on the fast-path condition: memory operand on a known page (and 16-byte
// aligned if asked), MXCSR rounding to nearest if asked; sets L_VA/L_H for memory
static void Guard(struct Em *e, unsigned size, bool write, bool align, bool mx) {
  bool any = false;
  if (!IsModrmRegister(e->rde)) {
    EmitEa(e, true);
    MemCheck(e, size, write);
    if (align) {
      Get(e, L_VA), Op(e, 0xa7), I32(e, 15), Op(e, 0x71), Op(e, 0x45), Op(e, 0x71);
    }
    any = true;
  }
  if (mx) {
    GetM(e), Mem(e, 0x28, 2, kOffMxcsr), I32(e, 0x6000), Op(e, 0x71), Op(e, 0x45);
    if (any) Op(e, 0x71);
    any = true;
  }
  if (!any) I32(e, 1);
  IfUsual(e, 0x40);
}
// else: refill the page table for next time, run the handler; close the if
static void GuardElse(struct Em *e, bool write) {
  Else(e);
  if (!IsModrmRegister(e->rde)) {
    Get(e, L_M), Get(e, L_VA), I32(e, write), Call(e, F_TOUCH), Op(e, 0x1a);
  }
  Fallback(e, false);
  End(e);
}

// push the i32 base address of the r/m xmm operand (register file or host memory)
static void XmmRm(struct Em *e, u32 *off, bool write) {
  if (IsModrmRegister(e->rde)) {
    GetM(e);
    *off = kOffXmm(RexbRm(e->rde));
  } else {
    HostAddr(e, write);
    *off = 0;
  }
}
static void XmmReg(struct Em *e, unsigned r, u32 *off) {
  GetM(e);
  *off = kOffXmm(r);
}
// copy n (4, 8 or 16) bytes from r/m to xmm reg (load form) or from reg to r/m
static void XmmCopy(struct Em *e, bool store, unsigned n) {
  u32 so, doff, k;
  unsigned r = RexrReg(e->rde);
  for (k = 0; k < n; k += n >= 8 ? 8 : 4) {
    if (store) {
      XmmRm(e, &doff, true);
      XmmReg(e, r, &so);
    } else {
      XmmReg(e, r, &doff);
      XmmRm(e, &so, false);
    }
    Mem(e, n >= 8 ? 0x29 : 0x28, 0, so + k);
    Mem(e, n >= 8 ? 0x37 : 0x36, 0, doff + k);
  }
}
static void XmmZero(struct Em *e, unsigned r, unsigned from) {  // bytes from..15
  if (from == 4) GetM(e), I32(e, 0), Mem(e, 0x36, 0, kOffXmm(r) + 4);
  if (from <= 8) GetM(e), I64(e, 0), Mem(e, 0x37, 0, kOffXmm(r) + 8);
}

// push an f64 (k 8) or f32 (k 4) from the bits in an i64 local
static void PushF(struct Em *e, u8 local, unsigned k) {
  Get(e, local);
  if (k == 8) {
    Op(e, 0xbf);  // f64.reinterpret_i64
  } else {
    Op(e, 0xa7), Op(e, 0xbe);  // i32.wrap_i64, f32.reinterpret_i32
  }
}

// wasm SIMD (0xfd prefix)
static void VOp(struct Em *e, u32 sub) {
  WB(e->c, 0xfd);
  WUleb(e->c, sub);
}
static void VMem(struct Em *e, u32 sub, u32 off) {  // v128.load 0x00 / v128.store 0x0b
  VOp(e, sub);
  WUleb(e->c, 0);
  WUleb(e->c, off);
}
static void VShuffle(struct Em *e, const u8 lanes[16]) {  // i8x16.shuffle
  VOp(e, 0x0d);
  WBytes(e->c, lanes, 16);
}
static void VZero(struct Em *e) {  // v128.const 0
  static const u8 z[16];
  VOp(e, 0x0c);
  WBytes(e->c, z, 16);
}

// -1: not one of these, else Sse's result
static int SseV(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned r = RexrReg(rde), x = RexbRm(rde), i, t, es, n, src;
  u32 a, b, sub;
  u8 lanes[16];
  bool mem = !IsModrmRegister(rde), hi;
  if (!NEWOPS) return -1;
  if ((sub = VBinary(op))) {  // dst = dst op src
    if (!Osz(rde) || Rep(rde)) return 0;  // mmx forms
    Guard(e, 16, false, true, false);
    XmmReg(e, r, &a);
    XmmReg(e, r, &a), VMem(e, 0x00, a);
    XmmRm(e, &b, false), VMem(e, 0x00, b);
    VOp(e, sub);
    VMem(e, 0x0b, a);
    GuardElse(e, false);
    return 1;
  }
  switch (op) {
    case 0x160: case 0x161: case 0x162: case 0x16C:  // punpckl{bw,wd,dq,qdq}
    case 0x168: case 0x169: case 0x16A: case 0x16D:  // punpckh...
      if (!Osz(rde) || Rep(rde)) return 0;
      es = (op & 3) == 0 ? 1 : (op & 3) == 1 ? 2 : (op & 3) == 2 ? 4 : 8;
      if (op == 0x16C || op == 0x16D) es = 8;
      hi = op == 0x16D || (op >= 0x168 && op <= 0x16A);
      for (t = 0; t < 16 / es; ++t) {
        src = t & 1 ? 16 : 0;
        for (i = 0; i < es; ++i) {
          lanes[t * es + i] = src + ((t >> 1) + (hi ? 8 / es : 0)) * es + i;
        }
      }
      Guard(e, 16, false, true, false);
      XmmReg(e, r, &a);
      XmmReg(e, r, &a), VMem(e, 0x00, a);
      XmmRm(e, &b, false), VMem(e, 0x00, b);
      VShuffle(e, lanes);
      VMem(e, 0x0b, a);
      GuardElse(e, false);
      return 1;
    case 0x170:  // pshufd (66) / pshufhw (f3) / pshuflw (f2) V, W, imm8
      if (Osz(rde) == !!Rep(rde)) return 0;  // pshufw (mmx), or two prefixes
      for (i = 0; i < 16; ++i) lanes[i] = i;
      if (Osz(rde)) {
        for (t = 0; t < 4; ++t) {
          for (i = 0; i < 4; ++i) lanes[t * 4 + i] = ((e->uimm0 >> (2 * t)) & 3) * 4 + i;
        }
      } else {
        n = Rep(rde) == 3 ? 4 : 0;  // f3: high words, f2: low words
        for (t = 0; t < 4; ++t) {
          for (i = 0; i < 2; ++i) {
            lanes[(n + t) * 2 + i] = (n + ((e->uimm0 >> (2 * t)) & 3)) * 2 + i;
          }
        }
      }
      Guard(e, 16, false, true, false);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false), VMem(e, 0x00, b);
      XmmRm(e, &b, false), VMem(e, 0x00, b);
      VShuffle(e, lanes);
      VMem(e, 0x0b, a);
      GuardElse(e, false);
      return 1;
    case 0x171: case 0x172: case 0x173:  // shifts by imm8 (66, register only)
      if (!Osz(rde) || Rep(rde) || mem) return 0;
      n = e->uimm0 & 255;
      t = ModrmReg(rde);
      if (!(t == 2 || t == 6 || (t == 4 && op != 0x173) ||
            (op == 0x173 && (t == 3 || t == 7)))) {
        return 0;
      }
      GetM(e);
      if (op == 0x173 && (t == 3 || t == 7)) {  // psrldq / pslldq: bytes
        for (i = 0; i < 16; ++i) {
          if (t == 3) {
            lanes[i] = i + n < 16 ? i + n : 16;
          } else {
            lanes[i] = i >= n ? i - n : 16;
          }
        }
        GetM(e), VMem(e, 0x00, kOffXmm(x));
        VZero(e);
        VShuffle(e, lanes);
        VMem(e, 0x0b, kOffXmm(x));
        return 1;
      }
      es = op == 0x171 ? 16 : op == 0x172 ? 32 : 64;
      if (t == 2) {
        sub = op == 0x171 ? 0x8d : op == 0x172 ? 0xad : 0xcd;  // shr_u
      } else if (t == 4 && op != 0x173) {
        sub = op == 0x171 ? 0x8c : 0xac;  // shr_s
        if (n >= es) n = es - 1;
      } else if (t == 6) {
        sub = op == 0x171 ? 0x8b : op == 0x172 ? 0xab : 0xcb;  // shl
      } else {
        __builtin_unreachable();
      }
      if (n >= es) {  // everything shifted out
        VZero(e);
      } else {
        GetM(e), VMem(e, 0x00, kOffXmm(x));
        I32(e, n);
        VOp(e, sub);
      }
      VMem(e, 0x0b, kOffXmm(x));
      return 1;
    case 0x1D7:  // pmovmskb Gd, Ux
      if (!Osz(rde) || Rep(rde) || mem) return 0;
      GetM(e), VMem(e, 0x00, kOffXmm(x));
      VOp(e, 0x64);  // i8x16.bitmask
      Op(e, 0xad);   // i64.extend_i32_u
      Set(e, L_Z);
      StoreRegFrom(e, r, L_Z);
      return 1;
    case 0x150:  // movmskps (none) / movmskpd (66) Gd, Ux
      if (Rep(rde) || mem) return 0;
      GetM(e), VMem(e, 0x00, kOffXmm(x));
      VOp(e, Osz(rde) ? 0xc4 : 0xa4);  // i64x2 / i32x4 .bitmask
      Op(e, 0xad);
      Set(e, L_Z);
      StoreRegFrom(e, r, L_Z);
      return 1;
    case 0x116:  // movhps/movhpd V, M64; movlhps V, U (no prefix): dst.hi = src.lo
    case 0x112:  // movlps/movlpd V, M64; movhlps V, U (no prefix): dst.lo = src.hi
      if (Rep(rde)) return -1;
      if (!mem && Osz(rde)) return 0;
      Guard(e, 8, false, false, false);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false);
      Mem(e, 0x29, 0, b + (op == 0x112 && !mem ? 8 : 0));
      Mem(e, 0x37, 0, a + (op == 0x116 ? 8 : 0));
      GuardElse(e, false);
      return 1;
    case 0x117:  // movhps/movhpd M64, V
    case 0x113:  // movlps/movlpd M64, V
      if (Rep(rde) || !mem) return 0;
      Guard(e, 8, true, false, false);
      XmmRm(e, &b, true);
      XmmReg(e, r, &a);
      Mem(e, 0x29, 0, a + (op == 0x117 ? 8 : 0));
      Mem(e, 0x37, 0, b);
      GuardElse(e, true);
      return 1;
    default:
      return -1;
  }
}

// ---- AVX (opcode maps 5 to 7, see avx.c) ----
//
// The moves, logic and integer arithmetic compilers and libc use all the time, and plain float
// arithmetic; the rest is left to the handler. The two halves of a ymm register are independent
// for all of these, so each is done on its own: low ones first.

#define kOffHalf(r, h) \
  ((h) ? offsetof(struct Machine, ymmh) + 16 * (r) : kOffXmm(r))

static void VexReg(struct Em *e, unsigned r, unsigned h) {
  GetM(e), VMem(e, 0x00, kOffHalf(r, h));
}
static void VexRm(struct Em *e, unsigned h) {
  if (IsModrmRegister(e->rde)) {
    VexReg(e, RexbRm(e->rde), h);
  } else {
    HostAddr(e, false), VMem(e, 0x00, h * 16);
  }
}
static void VexZeroHigh(struct Em *e, unsigned r) {
  if (e->legacy) return;
  GetM(e), VZero(e), VMem(e, 0x0b, kOffHalf(r, 1));
}
static void VConst(struct Em *e, u8 byte) {
  u8 b[16];
  memset(b, byte, 16);
  VOp(e, 0x0c);
  WBytes(e->c, b, 16);
}

static bool HasFused(void) {
  static _Atomic(int) has;  // 0: not asked yet
  int v = atomic_load_explicit(&has, memory_order_relaxed);
  if (!v) {
    v = WalijitFused() == 1 ? 1 : -1;
    atomic_store_explicit(&has, v, memory_order_relaxed);
  }
  return v > 0;
}

// vfmadd, vfmsub, vfnmadd, vfnmsub (132, 213, 231), where the host has the CPU's own. Without, and
// for a rounding mode of the program's, it is the handler, which computes them in integers.
static bool VexFma(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned i, h, f, o[3], r = RexrReg(rde), v = Vreg(rde), lo = op & 15, n = Ymm(rde) ? 2 : 1;
  bool scalar = lo & 1, wide = Rexw(rde);
  if (lo < 8 || (Rep(rde) | Osz(rde)) != 1 || !HasFused()) return false;
  f = (op >> 4 & 15) - 9;  // a * b + c; 0: the destination, 1: vvvv, 2: r/m
  o[0] = f == 0 ? 0 : 1, o[1] = f == 1 ? 0 : 2, o[2] = f == 0 ? 1 : f == 1 ? 2 : 0;
  if (scalar) n = 1;
  Guard(e, scalar ? wide ? 8 : 4 : n * 16, false, false, true);
  for (h = 0; h < n; ++h) {
    GetM(e);
    for (i = 0; i < (lo & 2 ? 5 : 3); ++i) {
      if (o[MIN(i, 2)] != 2) {
        VexReg(e, o[MIN(i, 2)] ? v : r, h);
      } else if (scalar && !IsModrmRegister(rde)) {
        HostAddr(e, false), VMem(e, wide ? 0x5d : 0x5c, 0);
      } else {
        VexRm(e, h);
      }
    }
    if (lo & 2) {  // c is subtracted: its sign flipped, unless it is NaN (x86 hands that on as it is)
      VOp(e, wide ? 0x47 : 0x41);  // c == c
      I64(e, wide ? INT64_MIN : (i64)0x8000000080000000), VOp(e, 0x12), VOp(e, 0x4e);
      VOp(e, 0x51);
    }
    VOp(e, (wide ? 0x107 : 0x105) + (lo >= 12));              // relaxed_madd, relaxed_nmadd
    if (scalar) {
      VMem(e, wide ? 0x5b : 0x5a, kOffXmm(r)), WB(e->c, 0);   // v128.storeN_lane 0
    } else {
      VMem(e, 0x0b, kOffHalf(r, h));
    }
  }
  if (n == 1) VexZeroHigh(e, r);
  GuardElse(e, false);
  return true;
}

static void VexStore(struct Em *e, unsigned r, unsigned h) {  // address and value are on the stack
  VMem(e, 0x0b, kOffHalf(r, h));
}
// r takes its bytes from k on from vvvv, as the scalar instructions have it
static void VexMerge(struct Em *e, unsigned r, unsigned v, unsigned k) {
  if (r != v) {
    if (k == 4) GetM(e), GetM(e), Mem(e, 0x28, 0, kOffXmm(v) + 4), Mem(e, 0x36, 0, kOffXmm(r) + 4);
    GetM(e), GetM(e), Mem(e, 0x29, 0, kOffXmm(v) + 8), Mem(e, 0x37, 0, kOffXmm(r) + 8);
  }
  VexZeroHigh(e, r);
}
static bool Sse(struct Em *, unsigned);
static bool SseLegacy(struct Em *, unsigned);

// Instructions of one operand or two whose halves are independent, as a shuffle of their bytes
// (a: vvvv, or the operand itself for the ones with one; b: r/m, 16 on). False: not one of these
static bool VexLanes(struct Em *e, unsigned op, unsigned sel, unsigned h, bool *one, u8 lanes[16]) {
  unsigned i, t, es, n, imm = (e->uimm0 & 255) >> (h * 2);
  bool hi;
  *one = false;
  switch (op) {
    case 0x514: case 0x515:  // vunpckl, vunpckh ps (none), pd (66)
      if (sel > 1) return false;
      es = sel ? 8 : 4, hi = op & 1;
      goto unpack;
    case 0x560: case 0x561: case 0x562: case 0x56C: case 0x568: case 0x569: case 0x56A: case 0x56D:
      if (sel != 1) return false;
      es = op >= 0x56C ? 8 : 1 << (op & 3), hi = op == 0x56D || (op >= 0x568 && op <= 0x56A);
    unpack:
      for (t = 0; t < 16 / es; ++t) {
        for (i = 0; i < es; ++i) lanes[t * es + i] = (t & 1 ? 16 : 0) + ((t >> 1) + (hi ? 8 / es : 0)) * es + i;
      }
      return true;
    case 0x570:  // vpshufd (66), vpshufhw (f3), vpshuflw (f2)
      if (!sel) return false;
      *one = true;
      for (i = 0; i < 16; ++i) lanes[i] = i;
      es = sel == 1 ? 4 : 2, n = sel == 3 ? 4 : 0;
      for (t = 0; t < 4; ++t) {
        for (i = 0; i < es; ++i) lanes[(n + t) * es + i] = (n + (e->uimm0 >> (2 * t) & 3)) * es + i;
      }
      return true;
    case 0x704:  // vpermilps
      if (sel != 1) return false;
      *one = true;
      for (i = 0; i < 16; ++i) lanes[i] = (e->uimm0 >> (i / 4 * 2) & 3) * 4 + i % 4;
      return true;
    case 0x705:  // vpermilpd
      if (sel != 1) return false;
      *one = true;
      for (i = 0; i < 16; ++i) lanes[i] = (imm >> (i / 8) & 1) * 8 + i % 8;
      return true;
    case 0x5C6:  // vshufps (none), vshufpd (66)
      if (sel > 1) return false;
      for (i = 0; i < 16; ++i) {
        lanes[i] = sel ? (i & 8) * 2 + (imm >> (i / 8) & 1) * 8 + i % 8
                       : (i & 8) * 2 + (e->uimm0 >> (i / 4 * 2) & 3) * 4 + i % 4;
      }
      return true;
    case 0x70C: case 0x702: case 0x70D: case 0x70E:  // vblendps, vpblendd, vblendpd, vpblendw
      if (sel != 1) return false;
      es = op == 0x70D ? 8 : op == 0x70E ? 2 : 4;
      n = (e->uimm0 & 255) >> (op == 0x70E ? 0 : h * 16 / es);
      for (i = 0; i < 16; ++i) lanes[i] = (n >> (i / es) & 1) * 16 + i;
      return true;
    case 0x512: case 0x516:  // vmovsldup, vmovshdup (f3), vmovddup (f2, of a register or 32 bytes)
      if (sel != 3 && !(sel == 2 && op == 0x512 && (IsModrmRegister(e->rde) || Ymm(e->rde)))) return false;
      *one = true;
      for (i = 0; i < 16; ++i) lanes[i] = sel == 2 ? i % 8 : i / 8 * 8 + (op == 0x516 ? 4 : 0) + i % 4;
      return true;
    default:
      return false;
  }
}

// a op b with one wasm instruction (flip: b op a); beside VBinary's
static u32 VexBinary(unsigned op, unsigned sel, bool *flip) {
  *flip = false;
  if (op == 0x55D || op == 0x55F) {  // vmin, vmax: a < (>) b ? a : b is pmin (pmax) of b, a
    *flip = true;
    return sel > 1 ? 0 : (sel ? 0xf6 : 0xea) + (op == 0x55F);
  }
  if (sel != 1) return 0;
  switch (op) {
    case 0x563: return 0x65;  // vpacksswb  i8x16.narrow_i16x8_s
    case 0x567: return 0x66;  // vpackuswb
    case 0x56B: return 0x85;  // vpackssdw  i16x8.narrow_i32x4_s
    case 0x62B: return 0x86;  // vpackusdw
    case 0x5F5: return 0xba;  // vpmaddwd   i32x4.dot_i16x8_s
    case 0x629: return 0xd6;  // vpcmpeqq
    case 0x637: return 0xd9;  // vpcmpgtq
    case 0x638: return 0x76;  // vpminsb
    case 0x639: return 0xb6;  // vpminsd
    case 0x63A: return 0x97;  // vpminuw
    case 0x63B: return 0xb7;  // vpminud
    case 0x63C: return 0x78;  // vpmaxsb
    case 0x63D: return 0xb8;  // vpmaxsd
    case 0x63E: return 0x99;  // vpmaxuw
    case 0x63F: return 0xb9;  // vpmaxud
    case 0x640: return 0xb5;  // vpmulld
    default: return 0;
  }
}

// vcmpps, vcmppd, vcmpss, vcmpsd
static bool VexCmp(struct Em *e, unsigned sel) {
  static const struct { u8 op, no; } kCmp[16] = {  // 0 eq, 1 ne, 2 lt, 3 gt, 4 le, 5 ge; no: then inverted
      {0, 0}, {2, 0}, {4, 0}, {9, 1}, {1, 0}, {2, 1}, {4, 1}, {9, 0},   // (9: both are numbers)
      {8, 1}, {5, 1}, {3, 1}, {7, 0}, {8, 0}, {5, 0}, {3, 0}, {7, 1}};  // (8: lt or gt; 7: constants)
  u64 rde = e->rde;
  unsigned i, h, r = RexrReg(rde), v = e->legacy ? r : Vreg(rde), n = Ymm(rde) && !e->legacy ? 2 : 1, p = e->uimm0 & (e->legacy ? 7 : 15), c = kCmp[p].op;
  bool scalar = sel > 1, wide = sel & 1 ? sel == 1 : sel == 2, mem = !IsModrmRegister(rde);
  u32 base = wide ? 0x47 : 0x41;
  if (c == 7) return false;
  if (scalar) n = 1;
  Guard(e, scalar ? wide ? 8 : 4 : n * 16, false, e->legacy && !scalar, false);
  for (h = 0; h < n; ++h) {
    GetM(e);
    for (i = 0; i < (c > 7 ? 2 : 1); ++i) {
      if (c == 9 && i) {
        if (scalar && mem) HostAddr(e, false), VMem(e, wide ? 0x5d : 0x5c, 0);
        else VexRm(e, h);
      } else {
        VexReg(e, v, h);
      }
      if (c == 9 && !i) {
        VexReg(e, v, h);
      } else if (scalar && mem) {
        HostAddr(e, false), VMem(e, wide ? 0x5d : 0x5c, 0);
      } else {
        VexRm(e, h);
      }
      VOp(e, base + (c == 9 ? 0 : c == 8 ? 2 + i : c));
    }
    if (c > 7) VOp(e, c == 9 ? 0x4e : 0x50);
    if (kCmp[p].no) VOp(e, 0x4d);
    if (scalar) {
      VMem(e, wide ? 0x5b : 0x5a, kOffXmm(r)), WB(e->c, 0);
    } else {
      VexStore(e, r, h);
    }
  }
  if (scalar) {
    VexMerge(e, r, v, wide ? 8 : 4);
  } else if (n == 1) {
    VexZeroHigh(e, r);
  }
  GuardElse(e, false);
  return true;
}

// The ones of Vex's that shuffle, compare, convert or blend
static bool VexMore(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned r = RexrReg(rde), v = e->legacy ? r : Vreg(rde), x = RexbRm(rde), sel = Rep(rde) | Osz(rde);
  unsigned h, i, k, n = Ymm(rde) && !e->legacy ? 2 : 1, imm = e->uimm0 & 255;
  bool mem = !IsModrmRegister(rde), one, flip;
  u32 sub, a;
  u8 lanes[16];
  if (VexLanes(e, op, sel, 0, &one, lanes)) {
    Guard(e, n * 16, false, e->legacy, false);
    for (h = 0; h < n; ++h) {
      VexLanes(e, op, sel, h, &one, lanes);
      GetM(e);
      if (one) {
        VexRm(e, h);
      } else {
        VexReg(e, v, h);
      }
      VexRm(e, h), VShuffle(e, lanes);
      VexStore(e, r, h);
    }
    goto done;
  }
  if ((sub = VexBinary(op, sel, &flip))) {
    Guard(e, n * 16, false, e->legacy, op < 0x560);
    for (h = 0; h < n; ++h) {
      GetM(e);
      if (flip) {
        VexRm(e, h), VexReg(e, v, h);
      } else {
        VexReg(e, v, h), VexRm(e, h);
      }
      VOp(e, sub), VexStore(e, r, h);
    }
    goto done;
  }
  switch (op) {
    // the legacy instruction, which has the same operands; the upper half becomes 0
    case 0x52C: case 0x52D: case 0x52E: case 0x52F:  // vcvtsd2si..., vucomisd...
      return Sse(e, op - 0x400);
    case 0x56E: case 0x57E: case 0x5D6:  // vmovd, vmovq
      if (n == 2 || !Sse(e, op - 0x400)) return false;
      if (op == 0x56E || (op == 0x57E && sel == 3)) VexZeroHigh(e, r);
      if (op == 0x5D6 && !mem) VexZeroHigh(e, x);
      return true;
    case 0x52A:  // vcvtsi2sd, vcvtsi2ss
      if (sel < 2 || !Sse(e, op - 0x400)) return false;
      VexMerge(e, r, v, sel == 2 ? 8 : 4);
      return true;
    case 0x510: case 0x511:  // vmovss, vmovsd between registers
      if (sel < 2 || mem) return false;
      k = sel == 2 ? 8 : 4;
      GetM(e), VexReg(e, v, 0), VexReg(e, op == 0x510 ? x : r, 0);
      for (i = 0; i < 16; ++i) lanes[i] = i < k ? 16 + i : i;
      VShuffle(e, lanes), VexStore(e, op == 0x510 ? r : x, 0);
      VexZeroHigh(e, op == 0x510 ? r : x);
      return true;
    case 0x55D: case 0x55F:  // vminss, vminsd, vmaxss, vmaxsd
      if (sel < 2) return false;
      k = sel == 2 ? 8 : 4;
      Guard(e, k, false, false, true);
      GetM(e);
      if (mem) {
        HostAddr(e, false), VMem(e, k == 8 ? 0x5d : 0x5c, 0);
      } else {
        VexReg(e, x, 0);
      }
      VexReg(e, v, 0), VOp(e, (k == 8 ? 0xf6 : 0xea) + (op == 0x55F));
      VMem(e, k == 8 ? 0x5b : 0x5a, kOffXmm(r)), WB(e->c, 0);
      VexMerge(e, r, v, k);
      GuardElse(e, false);
      return true;
    case 0x512: case 0x516:  // vmovlps, vmovhps (and pd) from memory; vmovhlps, vmovlhps
      if (sel == 2 && op == 0x512 && mem) {  // vmovddup m64
        Guard(e, 8, false, false, false);
        GetM(e), HostAddr(e, false), VMem(e, 0x0a, 0), VexStore(e, r, 0);
        goto done;
      }
      if (sel > 1 || (sel && !mem) || n == 2) return false;
      Guard(e, 8, false, false, false);
      GetM(e);
      if (mem) {
        HostAddr(e, false), VexReg(e, v, 0), VMem(e, 0x57, 0), WB(e->c, op == 0x516);  // v128.load64_lane
      } else {
        for (i = 0; i < 16; ++i) lanes[i] = op == 0x516 ? i < 8 ? i : i + 8 : i < 8 ? i + 24 : i;
        VexReg(e, v, 0), VexReg(e, x, 0), VShuffle(e, lanes);
      }
      VexStore(e, r, 0);
      goto done;
    case 0x513: case 0x517:  // vmovlps, vmovhps to memory
      if (sel > 1 || !mem || n == 2) return false;
      return Sse(e, op - 0x400);
    case 0x551:  // vsqrt
      if (sel > 1) {
        if (!Sse(e, op - 0x400)) return false;
        VexMerge(e, r, v, sel == 2 ? 8 : 4);
        return true;
      }
      sub = sel ? 0xef : 0xe3;
      Guard(e, n * 16, false, e->legacy, true);
      goto unary;
    case 0x61C: case 0x61D: case 0x61E:  // vpabsb, w, d
      if (sel != 1) return false;
      sub = op == 0x61C ? 0x60 : op == 0x61D ? 0x80 : 0xa0;
      Guard(e, n * 16, false, e->legacy, false);
      goto unary;
    case 0x708: case 0x709:  // vroundps, vroundpd
      if (sel != 1) return false;
      k = imm & 4 ? 0 : imm & 3;  // nearest, floor, ceil, trunc
      if (op == 0x708) {
        sub = k == 0 ? 0x6a : k == 1 ? 0x68 : k == 2 ? 0x67 : 0x69;
      } else {
        sub = k == 0 ? 0x94 : k == 1 ? 0x75 : k == 2 ? 0x74 : 0x7a;
      }
      Guard(e, n * 16, false, e->legacy, true);
    unary:
      for (h = 0; h < n; ++h) GetM(e), VexRm(e, h), VOp(e, sub), VexStore(e, r, h);
      goto done;
    case 0x55B:  // vcvtdq2ps (none), vcvtps2dq (66), vcvttps2dq (f3)
      if (sel == 2) return false;
      Guard(e, n * 16, false, e->legacy, true);
      for (h = 0; h < n; ++h) {
        GetM(e), VexRm(e, h);
        if (!sel) {
          VOp(e, 0xfa);
        } else {  // what doesn't fit, and NaN, is 0x80000000
          if (sel == 1) VOp(e, 0x6a);
          VOp(e, 0xf8);
          I32(e, INT32_MIN), VOp(e, 0x11);
          VexRm(e, h), I32(e, 0x4f000000), VOp(e, 0x11), VOp(e, 0x43);  // < 2^31
          VOp(e, 0x52);
        }
        VexStore(e, r, h);
      }
      goto done;
    case 0x5E6: case 0x55A:  // vcvtdq2pd (f3); vcvtps2pd (none), vcvtpd2ps (66), vcvtsd2ss (f2), vcvtss2sd (f3)
      if (op == 0x5E6 ? sel != 3 : sel == 1) {
        if (op == 0x5E6) return false;
        Guard(e, n * 16, false, e->legacy, true);
        GetM(e), VexRm(e, 0), VOp(e, 0x5e);  // f32x4.demote_f64x2_zero
        if (n == 2) {
          VexRm(e, 1), VOp(e, 0x5e);
          for (i = 0; i < 16; ++i) lanes[i] = i < 8 ? i : i + 8;
          VShuffle(e, lanes);
        }
        VexStore(e, r, 0), VexZeroHigh(e, r);
        GuardElse(e, false);
        return true;
      }
      if (op == 0x55A && sel) {
        k = sel == 2 ? 8 : 4;
        Guard(e, k, false, false, true);
        GetM(e);
        if (mem) {
          HostAddr(e, false);
        } else {
          GetM(e);
        }
        Mem(e, k == 8 ? 0x2b : 0x2a, 0, mem ? 0 : kOffXmm(x));
        Op(e, k == 8 ? 0xb6 : 0xbb);  // f32.demote_f64, f64.promote_f32
        Mem(e, k == 8 ? 0x38 : 0x39, 0, kOffXmm(r));
        VexMerge(e, r, v, 12 - k);
        GuardElse(e, false);
        return true;
      }
      sub = op == 0x55A ? 0x5f : 0xfe;
      Guard(e, n * 8, false, false, false);
      for (h = n; h--;) {  // (the high half first: the low one may be the source)
        GetM(e);
        if (mem) {
          HostAddr(e, false), VMem(e, 0x5d, h * 8);
        } else {
          for (i = 0; i < 16; ++i) lanes[i] = (i + h * 8) & 15;
          VexReg(e, x, 0), VexReg(e, x, 0), VShuffle(e, lanes);
        }
        VOp(e, sub), VexStore(e, r, h);
      }
      goto done;
    case 0x620 ... 0x625: case 0x630 ... 0x635:  // vpmovsx, vpmovzx
      if (sel != 1) return false;
      a = op & 7;  // bw bd bq wd wq dq
      k = a == 2 ? 8 : a == 1 || a == 4 ? 4 : 2;  // one 16-byte half takes 16 / k bytes
      i = a < 3 ? 0 : a < 5 ? 1 : 2;
      Guard(e, n * 16 / k, false, false, false);
      for (h = n; h--;) {
        GetM(e);
        if (mem) {
          HostAddr(e, false), VMem(e, k == 2 ? 0x5d : k == 4 ? 0x5c : 0x08, h * 16 / k);
        } else if (h) {
          unsigned j;
          for (j = 0; j < 16; ++j) lanes[j] = (j + 16 / k) & 15;
          VexReg(e, x, 0), VexReg(e, x, 0), VShuffle(e, lanes);
        } else {
          VexReg(e, x, 0);
        }
        for (a = k; a > 1; a >>= 1, ++i) VOp(e, (i == 0 ? 0x87 : i == 1 ? 0xa7 : 0xc7) + (op & 0x10 ? 2 : 0));
        i -= k == 2 ? 1 : k == 4 ? 2 : 3;
        VexStore(e, r, h);
      }
      goto done;
    case 0x5F4: case 0x628:  // vpmuludq, vpmuldq: the even lanes
      if (sel != 1) return false;
      for (i = 0; i < 16; ++i) lanes[i] = i < 4 ? i : i < 8 ? i + 4 : i;
      Guard(e, n * 16, false, e->legacy, false);
      for (h = 0; h < n; ++h) {
        GetM(e);
        VexReg(e, v, h), VexReg(e, v, h), VShuffle(e, lanes);
        VexRm(e, h), VexRm(e, h), VShuffle(e, lanes);
        VOp(e, op == 0x5F4 ? 0xde : 0xdc), VexStore(e, r, h);
      }
      goto done;
    case 0x571: case 0x572: case 0x573:  // shifts by imm8: vvvv = r/m shifted
      if (sel != 1 || mem) return false;
      k = ModrmReg(rde);
      if (!(k == 2 || k == 6 || (k == 4 && op != 0x573) || (op == 0x573 && (k == 3 || k == 7)))) return false;
      a = op == 0x571 ? 16 : op == 0x572 ? 32 : 64;
      for (h = 0; h < n; ++h) {
        GetM(e);
        if (op == 0x573 && (k & 1)) {  // bytes
          for (i = 0; i < 16; ++i) lanes[i] = k == 3 ? i + imm < 16 ? i + imm : 16 : i >= imm ? i - imm : 16;
          VexReg(e, x, h), VZero(e), VShuffle(e, lanes);
        } else if (imm >= a && k != 4) {
          VZero(e);
        } else {
          VexReg(e, x, h), I32(e, imm >= a ? a - 1 : imm);
          VOp(e, (a == 16 ? 0x8b : a == 32 ? 0xab : 0xcb) + (k == 6 ? 0 : k == 4 ? 1 : 2));
        }
        VexStore(e, v, h);
      }
      if (n == 1) VexZeroHigh(e, v);
      return true;
    case 0x5D1: case 0x5D2: case 0x5D3: case 0x5E1: case 0x5E2: case 0x5F1: case 0x5F2: case 0x5F3:
      if (sel != 1) return false;  // shifts by the low 64 bits of an xmm register
      a = (op & 3) == 1 ? 16 : (op & 3) == 2 ? 32 : 64;
      Guard(e, 16, false, e->legacy, false);
      if (mem) {
        HostAddr(e, false);
      } else {
        GetM(e);
      }
      Mem(e, 0x29, 0, mem ? 0 : kOffXmm(x)), Set(e, L_Y);
      for (h = 0; h < n; ++h) {
        GetM(e), VexReg(e, v, h);
        if (op >> 4 == 0x5E) {
          Get(e, L_Y), I64(e, a - 1), Get(e, L_Y), I64(e, a), Op(e, 0x54), Op(e, 0x1b), Op(e, 0xa7);
          VOp(e, a == 16 ? 0x8c : 0xac);
        } else {
          Get(e, L_Y), Op(e, 0xa7), VOp(e, (a == 16 ? 0x8b : a == 32 ? 0xab : 0xcb) + (op < 0x5E0 ? 2 : 0));
          I64(e, 0), Get(e, L_Y), I64(e, a), Op(e, 0x54), Op(e, 0xad), Op(e, 0x7d);  // -(count < width)
          VOp(e, 0x12), VOp(e, 0x4e);
        }
        VexStore(e, r, h);
      }
      goto done;
    case 0x74A: case 0x74B: case 0x74C:  // vblendvps, vblendvpd, vpblendvb
      if (sel != 1) return false;
      Guard(e, n * 16, false, e->legacy, false);
      for (h = 0; h < n; ++h) {
        GetM(e), VexRm(e, h), VexReg(e, v, h), VexReg(e, imm >> 4, h);
        I32(e, op == 0x74A ? 31 : op == 0x74B ? 63 : 7), VOp(e, op == 0x74A ? 0xac : op == 0x74B ? 0xcc : 0x6c);
        VOp(e, 0x52), VexStore(e, r, h);
      }
      goto done;
    case 0x70F:  // vpalignr
      if (sel != 1) return false;
      if (imm > 16) return false;
      for (i = 0; i < 16; ++i) lanes[i] = i + imm;  // of r/m, then vvvv
      Guard(e, n * 16, false, e->legacy, false);
      for (h = 0; h < n; ++h) GetM(e), VexRm(e, h), VexReg(e, v, h), VShuffle(e, lanes), VexStore(e, r, h);
      goto done;
    case 0x5C2:
      return VexCmp(e, sel);
    case 0x57C:  // vhaddps (f2), vhaddpd (66)
      if (sel != 1 && sel != 2) return false;
      Guard(e, n * 16, false, e->legacy, true);
      for (h = 0; h < n; ++h) {
        GetM(e);
        for (k = 0; k < 2; ++k) {
          for (i = 0; i < 16; ++i) lanes[i] = sel == 1 ? (i & 8) * 2 + k * 8 + i % 8 : i / 4 * 8 + k * 4 + i % 4;
          VexReg(e, v, h), VexRm(e, h), VShuffle(e, lanes);
        }
        VOp(e, sel == 1 ? 0xf0 : 0xe4), VexStore(e, r, h);
      }
      goto done;
    case 0x61A: case 0x65A:  // vbroadcastf128, vbroadcasti128
      if (sel != 1 || n == 1 || !mem) return false;
      Guard(e, 16, false, e->legacy, false);
      for (h = 0; h < 2; ++h) GetM(e), HostAddr(e, false), VMem(e, 0, 0), VexStore(e, r, h);
      goto done;
    // across the halves: everything is read before anything is written
    case 0x700: case 0x701:  // vpermq, vpermpd
      if (sel != 1 || n == 1) return false;
      Guard(e, 32, false, false, false);
      for (i = 0; i < 4; ++i) {
        k = imm >> (2 * i) & 3;
        GetM(e);
        if (mem) {
          HostAddr(e, false);
        } else {
          GetM(e);
        }
        Mem(e, 0x29, 0, mem ? k * 8 : kOffHalf(x, k >> 1) + (k & 1) * 8);
      }
      for (i = 4; i--;) Mem(e, 0x37, 0, kOffHalf(r, i >> 1) + (i & 1) * 8);
      goto done;
    case 0x706: case 0x746:  // vperm2f128, vperm2i128
      if (sel != 1 || n == 1) return false;
      Guard(e, 32, false, false, false);
      for (h = 0; h < 2; ++h) {
        k = imm >> (4 * h) & 15;
        GetM(e);
        if (k & 8) {
          VZero(e);
        } else if (k & 2) {
          VexRm(e, k & 1);
        } else {
          VexReg(e, v, k & 1);
        }
      }
      VexStore(e, r, 1), VexStore(e, r, 0);
      goto done;
    case 0x616: case 0x636:  // vpermps, vpermd: dwords of r/m chosen by vvvv
      if (sel != 1 || n == 1) return false;
      Guard(e, 32, false, false, false);
      for (h = 0; h < 2; ++h) {
        GetM(e);
        for (i = 0; i < 2; ++i) {  // swizzle gives 0 for an index past 15: each half its own, then or
          VexRm(e, i), VexReg(e, v, h);
          I32(e, 7), VOp(e, 0x11), VOp(e, 0x4e);
          I32(e, 0x04040404), VOp(e, 0x11), VOp(e, 0xb5);
          I32(e, i ? 0xf3f2f1f0 : 0x03020100), VOp(e, 0x11), VOp(e, 0x6e);
          VOp(e, 0x0e);
        }
        VOp(e, 0x50);
      }
      VexStore(e, r, 1), VexStore(e, r, 0);
      goto done;
    case 0x716:  // vpextrd, vpextrq
      if (sel != 1 || n == 2) return false;
      k = Rexw(rde) ? 8 : 4, i = imm & (16 / k - 1);
      Guard(e, k, true, false, false);
      if (mem) {
        HostAddr(e, true), GetM(e), Mem(e, k == 8 ? 0x29 : 0x28, 0, kOffXmm(r) + i * k);
        Mem(e, k == 8 ? 0x37 : 0x36, 0, 0);
      } else {
        GetM(e), Mem(e, k == 8 ? 0x29 : 0x35, 0, kOffXmm(r) + i * k), SetReg(e, x);
      }
      GuardElse(e, true);
      return true;
    case 0x722:  // vpinsrd, vpinsrq
      if (sel != 1 || n == 2) return false;
      k = Rexw(rde) ? 8 : 4, i = imm & (16 / k - 1);
      Guard(e, k, false, false, false);
      GetM(e), VexReg(e, v, 0);
      if (mem) {
        HostAddr(e, false), Mem(e, 0x29 - (k == 4 ? 1 : 0), 0, 0);
      } else {
        LoadReg(e, x);
        if (k == 4) Op(e, 0xa7);
      }
      VOp(e, k == 8 ? 0x1e : 0x1c), WB(e->c, i);  // replace_lane
      VexStore(e, r, 0);
      goto done;
    default:
      return false;
  }
done:
  if (n == 1) VexZeroHigh(e, r);
  GuardElse(e, false);
  return true;
}

// SSE instructions that VexMore has: the destination is the first operand, memory is aligned and
// the upper half stays
static bool SseLegacy(struct Em *e, unsigned op) {
  bool ok;
  unsigned sel = Rep(e->rde) | Osz(e->rde);
  if (!NEWOPS) return false;
  switch (op) {
    case 0x114: case 0x115: case 0x1C6: case 0x1C2: case 0x15A: case 0x15B: case 0x1E6:
    case 0x17C: case 0x163: case 0x167: case 0x16B: case 0x1F4: case 0x1F5:
    case 0x1D1 ... 0x1D3: case 0x1E1: case 0x1E2: case 0x1F1 ... 0x1F3:
    case 0x21C ... 0x21E: case 0x220 ... 0x225: case 0x228: case 0x229: case 0x22B:
    case 0x230 ... 0x235: case 0x237 ... 0x240:
    case 0x308: case 0x309: case 0x30C ... 0x30F: case 0x316: case 0x322:
      break;
    case 0x151:
      if (sel > 1) return false;
      break;
    case 0x112: case 0x116:
      if (sel < 2) return false;
      break;
    default:
      return false;
  }
  e->legacy = true;
  ok = VexMore(e, op + 0x400);
  e->legacy = false;
  return ok;
}

static bool Vex(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned r = RexrReg(rde), v = Vreg(rde), x = RexbRm(rde), sel = Rep(rde) | Osz(rde);
  unsigned h, i, k, j, n = Ymm(rde) ? 2 : 1, imm = e->uimm0 & 255;
  bool mem = !IsModrmRegister(rde), store = false, align = false;
  u32 sub;
  u8 lanes[16];
  if (!NEWOPS || !IsSse(rde)) return false;
  switch (op) {
    case 0x529: case 0x52B: case 0x5E7:  // vmovaps, vmovntps, vmovntdq
      store = true;
      // fallthrough
    case 0x528:
      if (Rep(rde)) return false;
      align = true;
      goto move;
    case 0x57F:  // vmovdqa (66), vmovdqu (f3)
      store = true;
      // fallthrough
    case 0x56F:
      if (sel != 1 && sel != 3) return false;
      align = sel == 1;
      goto move;
    case 0x511:
      store = true;
      // fallthrough
    case 0x510:
      if (!Rep(rde)) goto move;
      if (!mem) return VexMore(e, op);
      k = Rep(rde) == 2 ? 8 : 4;  // vmovsd, vmovss: memory
      Guard(e, k, store, false, false);
      if (store) {
        HostAddr(e, true);
        GetM(e), Mem(e, k == 8 ? 0x29 : 0x28, 0, kOffXmm(r));
        Mem(e, k == 8 ? 0x37 : 0x36, 0, 0);
      } else {
        GetM(e), HostAddr(e, false);
        VMem(e, k == 8 ? 0x5d : 0x5c, 0);  // v128.load64_zero, load32_zero
        VMem(e, 0x0b, kOffXmm(r));
        VexZeroHigh(e, r);
      }
      GuardElse(e, store);
      return true;
    case 0x5F0:  // vlddqu
      if (sel != 2) return false;
    move:
      // (Guard asks for 16-byte alignment only: one that a 32-byte move would fault for on x86 is
      // let through)
      Guard(e, n * 16, store, align, false);
      for (h = 0; h < n; ++h) {
        if (!store) {
          GetM(e), VexRm(e, h), VMem(e, 0x0b, kOffHalf(r, h));
        } else if (mem) {
          HostAddr(e, true), VexReg(e, r, h), VMem(e, 0x0b, h * 16);
        } else {
          GetM(e), VexReg(e, r, h), VMem(e, 0x0b, kOffHalf(x, h));
        }
      }
      if (n == 1 && !(store && mem)) VexZeroHigh(e, store ? x : r);
      GuardElse(e, store);
      return true;
    case 0x577:  // vzeroupper
      if (n == 2) return false;
      for (i = 0; i < 16; ++i) VexZeroHigh(e, i);
      return true;
    case 0x5D7:  // vpmovmskb
    case 0x550:  // vmovmskps, vmovmskpd
      if (mem || Rep(rde) || (op == 0x5D7 && !Osz(rde))) return false;
      sub = op == 0x5D7 ? 0x64 : Osz(rde) ? 0xc4 : 0xa4;
      VexReg(e, x, 0), VOp(e, sub);
      if (n == 2) {
        VexReg(e, x, 1), VOp(e, sub);
        I32(e, op == 0x5D7 ? 16 : Osz(rde) ? 2 : 4), Op(e, 0x74), Op(e, 0x72);
      }
      Op(e, 0xad);
      Set(e, L_Z);
      StoreRegFrom(e, r, L_Z);
      return true;
    case 0x558: case 0x559: case 0x55C: case 0x55E:  // vadd, vmul, vsub, vdiv
      j = op == 0x558 ? 0 : op == 0x55C ? 1 : op == 0x559 ? 2 : 3;
      if (!Rep(rde)) {
        Guard(e, n * 16, false, false, true);
        for (h = 0; h < n; ++h) {
          GetM(e), VexReg(e, v, h), VexRm(e, h);
          VOp(e, (Osz(rde) ? 0xf0 : 0xe4) + j);
          VMem(e, 0x0b, kOffHalf(r, h));
        }
        if (n == 1) VexZeroHigh(e, r);
      } else {
        k = Rep(rde) == 2 ? 8 : 4;
        Guard(e, k, false, false, true);
        GetM(e);
        GetM(e), Mem(e, k == 8 ? 0x2b : 0x2a, 0, kOffXmm(v));
        if (mem) {
          HostAddr(e, false), Mem(e, k == 8 ? 0x2b : 0x2a, 0, 0);
        } else {
          GetM(e), Mem(e, k == 8 ? 0x2b : 0x2a, 0, kOffXmm(x));
        }
        Op(e, (k == 8 ? 0xa0 : 0x92) + j);
        Mem(e, k == 8 ? 0x39 : 0x38, 0, kOffXmm(r));
        if (r != v) {
          if (k == 4) {
            GetM(e), GetM(e), Mem(e, 0x28, 0, kOffXmm(v) + 4), Mem(e, 0x36, 0, kOffXmm(r) + 4);
          }
          GetM(e), GetM(e), Mem(e, 0x29, 0, kOffXmm(v) + 8), Mem(e, 0x37, 0, kOffXmm(r) + 8);
        }
        VexZeroHigh(e, r);
      }
      GuardElse(e, false);
      return true;
    case 0x600:  // vpshufb: a control byte with its high bit set gives 0, as swizzle has it for >= 16
      if (sel != 1) return false;
      Guard(e, n * 16, false, false, false);
      for (h = 0; h < n; ++h) {
        GetM(e), VexReg(e, v, h), VexRm(e, h), VConst(e, 0x8f), VOp(e, 0x4e), VOp(e, 0x0e);
        VMem(e, 0x0b, kOffHalf(r, h));
      }
      if (n == 1) VexZeroHigh(e, r);
      GuardElse(e, false);
      return true;
    case 0x658: case 0x659: case 0x678: case 0x679: case 0x618: case 0x619:
      // vpbroadcastd, q, b, w; vbroadcastss, sd
      if (sel != 1) return false;
      k = op == 0x678 ? 1 : op == 0x679 ? 2 : op == 0x659 || op == 0x619 ? 8 : 4;
      for (i = 0; i < 16; ++i) lanes[i] = i % k;
      Guard(e, k, false, false, false);
      for (h = n; h--;) {  // (the high half first: the low one may be the source)
        GetM(e);
        if (mem) {
          HostAddr(e, false), VMem(e, k == 1 ? 7 : k == 2 ? 8 : k == 4 ? 9 : 10, 0);
        } else {
          VexReg(e, x, 0), VexReg(e, x, 0), VShuffle(e, lanes);
        }
        VMem(e, 0x0b, kOffHalf(r, h));
      }
      if (n == 1) VexZeroHigh(e, r);
      GuardElse(e, false);
      return true;
    case 0x698 ... 0x69F: case 0x6A8 ... 0x6AF: case 0x6B8 ... 0x6BF:
      return VexFma(e, op);
    case 0x719: case 0x739:  // vextractf128, vextracti128
      if (sel != 1 || n == 1) return false;
      Guard(e, 16, true, false, false);
      if (mem) {
        HostAddr(e, true), VexReg(e, r, imm & 1), VMem(e, 0x0b, 0);
      } else {
        GetM(e), VexReg(e, r, imm & 1), VMem(e, 0x0b, kOffXmm(x));
        VexZeroHigh(e, x);
      }
      GuardElse(e, true);
      return true;
    case 0x718: case 0x738:  // vinsertf128, vinserti128
      if (sel != 1 || n == 1) return false;
      Guard(e, 16, false, false, false);
      h = imm & 1;
      GetM(e), VexRm(e, 0), VMem(e, 0x0b, kOffHalf(r, h));
      if (r != v) GetM(e), VexReg(e, v, !h), VMem(e, 0x0b, kOffHalf(r, !h));
      GuardElse(e, false);
      return true;
    default:
      break;
  }
  // dst = vvvv op r/m
  sub = 0;
  switch (op) {
    case 0x554: case 0x5DB: sub = 0x4e; break;  // vandps, vpand
    case 0x555: case 0x5DF: sub = 0x4f; break;  // vandnps, vpandn
    case 0x556: case 0x5EB: sub = 0x50; break;  // vorps, vpor
    case 0x557: case 0x5EF: sub = 0x51; break;  // vxorps, vpxor
    default:
      if (op >= 0x560 && op <= 0x5FE) sub = VBinary(op - 0x400);
      break;
  }
  if (!sub) return VexMore(e, op);
  if (Rep(rde) || (op >= 0x560 && !Osz(rde))) return false;
  Guard(e, n * 16, false, false, false);
  for (h = 0; h < n; ++h) {
    GetM(e);
    if (sub == 0x4f) {  // ~vvvv & r/m
      VexRm(e, h), VexReg(e, v, h);
    } else {
      VexReg(e, v, h), VexRm(e, h);
    }
    VOp(e, sub);
    VMem(e, 0x0b, kOffHalf(r, h));
  }
  if (n == 1) VexZeroHigh(e, r);
  GuardElse(e, false);
  return true;
}

static bool Sse(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned r = RexrReg(rde), sel = Rep(rde) | Osz(rde), k;
  u32 a, b;
  unsigned lanes, j;
  bool mem = !IsModrmRegister(rde);
  int v;
  if (!IsSse(rde)) return false;
  if ((v = SseV(e, op)) >= 0) return v;
  switch (op) {
    case 0x110:  // movups/movupd/movsd/movss V, W
    case 0x111:  // ... W, V
      k = sel <= 1 ? 16 : sel == 2 ? 8 : 4;
      Guard(e, k, op == 0x111, false, false);
      XmmCopy(e, op == 0x111, k);
      if (op == 0x110 && mem && k < 16) XmmZero(e, r, k);
      GuardElse(e, op == 0x111);
      return true;
    case 0x128:  // movaps/movapd V, W
    case 0x129:  // ... W, V
      if (Rep(rde)) return false;
      Guard(e, 16, op == 0x129, true, false);
      XmmCopy(e, op == 0x129, 16);
      GuardElse(e, op == 0x129);
      return true;
    case 0x158:  // add
    case 0x159:  // mul
    case 0x15C:  // sub
    case 0x15E:  // div
      if (Rep(rde) == 2 || Rep(rde) == 3) {  // scalar sd/ss
        k = Rep(rde) == 2 ? 8 : 4;
        Guard(e, k, false, false, true);
        lanes = k;
      } else if (!Rep(rde)) {  // packed pd (66) / ps
        k = Osz(rde) ? 8 : 4;
        Guard(e, 16, false, true, true);
        lanes = 16;
      } else {
        return false;
      }
      for (j = 0; j < lanes; j += k) {
        XmmReg(e, r, &a);  // address for the store
        XmmReg(e, r, &a);
        Mem(e, k == 8 ? 0x2b : 0x2a, 0, a + j);  // f64/f32.load
        XmmRm(e, &b, false);
        Mem(e, k == 8 ? 0x2b : 0x2a, 0, b + j);
        switch (op) {
          case 0x158: Op(e, k == 8 ? 0xa0 : 0x92); break;
          case 0x159: Op(e, k == 8 ? 0xa2 : 0x94); break;
          case 0x15C: Op(e, k == 8 ? 0xa1 : 0x93); break;
          default: Op(e, k == 8 ? 0xa3 : 0x95); break;
        }
        Mem(e, k == 8 ? 0x39 : 0x38, 0, a + j);  // f64/f32.store
      }
      GuardElse(e, false);
      return true;
    case 0x15D:  // min
    case 0x15F:  // max: dst = dst < (>) src ? dst : src, so src if unordered or both 0
      if (Rep(rde) == 2 || Rep(rde) == 3) {
        k = Rep(rde) == 2 ? 8 : 4;
        Guard(e, k, false, false, true);
        lanes = k;
      } else if (!Rep(rde)) {
        k = Osz(rde) ? 8 : 4;
        Guard(e, 16, false, true, true);
        lanes = 16;
      } else {
        return false;
      }
      for (j = 0; j < lanes; j += k) {
        XmmReg(e, r, &a);
        Mem(e, k == 8 ? 0x29 : 0x35, 0, a + j);  // i64.load / i64.load32_u
        Set(e, L_X);
        XmmRm(e, &b, false);
        Mem(e, k == 8 ? 0x29 : 0x35, 0, b + j);
        Set(e, L_Y);
        XmmReg(e, r, &a);
        Get(e, L_X);
        Get(e, L_Y);
        PushF(e, L_X, k);
        PushF(e, L_Y, k);
        if (op == 0x15F) {
          Op(e, k == 8 ? 0x64 : 0x5e);  // f64/f32.gt
        } else {
          Op(e, k == 8 ? 0x63 : 0x5d);  // f64/f32.lt
        }
        Op(e, 0x1b);  // select the bits
        Mem(e, k == 8 ? 0x37 : 0x3e, 0, a + j);
      }
      GuardElse(e, false);
      return true;
    case 0x16F:  // movdqa (66) / movdqu (f3) V, W
    case 0x17F:  // ... W, V
      if (!(Osz(rde) && !Rep(rde)) && !(Rep(rde) == 3 && !Osz(rde))) return false;
      Guard(e, 16, op == 0x17F, Osz(rde), false);
      XmmCopy(e, op == 0x17F, 16);
      GuardElse(e, op == 0x17F);
      return true;
    case 0x154:  // andps/andpd
    case 0x155:  // andnps/andnpd
    case 0x156:  // orps/orpd
    case 0x157:  // xorps/xorpd
    case 0x1DB:  // pand
    case 0x1DF:  // pandn
    case 0x1EB:  // por
    case 0x1EF:  // pxor
      if (Rep(rde) || (op >= 0x1DB && !Osz(rde))) return false;  // mmx forms
      Guard(e, 16, false, true, false);
      for (k = 0; k < 16; k += 8) {
        XmmReg(e, r, &a);
        XmmReg(e, r, &a);
        Mem(e, 0x29, 0, a + k);
        if (op == 0x155 || op == 0x1DF) I64(e, -1), Op(e, 0x85);  // ~dst
        XmmRm(e, &b, false);
        Mem(e, 0x29, 0, b + k);
        switch (op) {
          case 0x156: case 0x1EB: Op(e, 0x84); break;
          case 0x157: case 0x1EF: Op(e, 0x85); break;
          default: Op(e, 0x83); break;
        }
        Mem(e, 0x37, 0, a + k);
      }
      GuardElse(e, false);
      return true;
    case 0x114:  // unpcklpd: dst.hi = src.lo
      if (Rep(rde) || !Osz(rde)) return SseLegacy(e, op);
      Guard(e, 16, false, true, false);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false);
      Mem(e, 0x29, 0, b);
      Mem(e, 0x37, 0, a + 8);
      GuardElse(e, false);
      return true;
    case 0x16E:  // movd/movq xmm, Ed/Eq
      if (Rep(rde) || !Osz(rde)) return false;
      k = Rexw(rde) ? 8 : 4;
      Guard(e, k, false, false, false);
      GetM(e);
      if (mem) {
        HostAddr(e, false);
        Mem(e, k == 8 ? 0x29 : 0x35, 0, 0);  // i64.load / i64.load32_u
      } else {
        LoadReg(e, RexbRm(rde));
        if (k == 4) Mask32(e);
      }
      Mem(e, 0x37, 0, kOffXmm(r));
      XmmZero(e, r, 8);
      GuardElse(e, false);
      return true;
    case 0x17E:
      if (Rep(rde) == 3) {  // movq xmm, xmm/m64
        Guard(e, 8, false, false, false);
        XmmCopy(e, false, 8);
        XmmZero(e, r, 8);
        GuardElse(e, false);
        return true;
      }
      if (Rep(rde) || !Osz(rde)) return false;
      // movd/movq Ed/Eq, xmm
      k = Rexw(rde) ? 8 : 4;
      Guard(e, k, true, false, false);
      if (mem) {
        HostAddr(e, true);
        GetM(e), Mem(e, k == 8 ? 0x29 : 0x28, 0, kOffXmm(r));
        Mem(e, k == 8 ? 0x37 : 0x36, 0, 0);
      } else {
        GetM(e), Mem(e, k == 8 ? 0x29 : 0x35, 0, kOffXmm(r));
        SetReg(e, RexbRm(rde));
      }
      GuardElse(e, true);
      return true;
    case 0x1D6:  // movq xmm/m64, xmm
      if (Rep(rde) || !Osz(rde)) return false;
      Guard(e, 8, true, false, false);
      XmmRm(e, &a, true);
      XmmReg(e, r, &b);
      Mem(e, 0x29, 0, b);
      Mem(e, 0x37, 0, a);
      if (!mem) XmmZero(e, RexbRm(rde), 8);
      GuardElse(e, true);
      return true;
    case 0x12A:  // cvtsi2sd/ss xmm, Ed/Eq
      if (Rep(rde) != 2 && Rep(rde) != 3) return false;
      k = Rexw(rde) ? 8 : 4;
      Guard(e, k, false, false, true);
      XmmReg(e, r, &a);
      if (mem) {
        HostAddr(e, false);
        Mem(e, k == 8 ? 0x29 : 0x34, 0, 0);  // i64.load / i64.load32_s
      } else {
        LoadReg(e, RexbRm(rde));
        if (k == 4) Op(e, 0xa7), Op(e, 0xac);  // sign-extend the low 32
      }
      if (Rep(rde) == 2) {
        Op(e, 0xb9);  // f64.convert_i64_s
        Mem(e, 0x39, 0, a);
      } else {
        Op(e, 0xb4);  // f32.convert_i64_s
        Mem(e, 0x38, 0, a);
      }
      GuardElse(e, false);
      return true;
    case 0x12C: case 0x12D:  // cvttsd2si, cvttss2si; cvtsd2si, cvtss2si Gd/Gq, W
      if (Rep(rde) != 2 && Rep(rde) != 3) return false;
      k = Rep(rde) == 2 ? 8 : 4;
      Guard(e, k, false, false, op == 0x12D);
      XmmRm(e, &b, false);
      Mem(e, k == 8 ? 0x2b : 0x2a, 0, b);
      if (k == 4) Op(e, 0xbb);          // f64.promote_f32
      if (op == 0x12D) Op(e, 0x9e);     // f64.nearest
      Op(e, 0xbd), Set(e, L_X);
      PushF(e, L_X, 8), WB(e->c, 0xfc), WB(e->c, Rexw(rde) ? 6 : 2);  // i64/i32.trunc_sat_f64_s
      if (!Rexw(rde)) Op(e, 0xad);
      I64(e, Rexw(rde) ? INT64_MIN : 0x80000000);  // what doesn't fit, and NaN
      PushF(e, L_X, 8), I64(e, Rexw(rde) ? 0x43e0000000000000 : 0x41e0000000000000), Op(e, 0xbf), Op(e, 0x63);
      Op(e, 0x1b);
      SetReg(e, r);
      GuardElse(e, false);
      return true;
    case 0x151:  // sqrtsd/sqrtss
      if (Rep(rde) != 2 && Rep(rde) != 3) return SseLegacy(e, op);
      k = Rep(rde) == 2 ? 8 : 4;
      Guard(e, k, false, false, true);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false);
      Mem(e, k == 8 ? 0x2b : 0x2a, 0, b);
      Op(e, k == 8 ? 0x9f : 0x91);  // f64/f32.sqrt
      Mem(e, k == 8 ? 0x39 : 0x38, 0, a);
      GuardElse(e, false);
      return true;
    case 0x115:  // unpckhpd: dst.lo = dst.hi, dst.hi = src.hi
      if (Rep(rde) || !Osz(rde)) return SseLegacy(e, op);
      Guard(e, 16, false, true, false);
      XmmReg(e, r, &a);
      XmmReg(e, r, &a);
      Mem(e, 0x29, 0, a + 8);
      Mem(e, 0x37, 0, a);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false);
      Mem(e, 0x29, 0, b + 8);
      Mem(e, 0x37, 0, a + 8);
      GuardElse(e, false);
      return true;
    case 0x12E:  // ucomisd/ucomiss
    case 0x12F:  // comisd/comiss
      if (Rep(rde)) return false;
      k = Osz(rde) ? 8 : 4;
      Guard(e, k, false, false, false);
      // X, Y = the two values' bits
      XmmReg(e, r, &a);
      Mem(e, k == 8 ? 0x29 : 0x35, 0, a);  // i64.load / i64.load32_u
      Set(e, L_X);
      XmmRm(e, &b, false);
      Mem(e, k == 8 ? 0x29 : 0x35, 0, b);
      Set(e, L_Y);
      // L_H = unordered
      PushF(e, L_X, k), PushF(e, L_X, k), Op(e, k == 8 ? 0x62 : 0x5c);
      PushF(e, L_Y, k), PushF(e, L_Y, k), Op(e, k == 8 ? 0x62 : 0x5c);
      Op(e, 0x72);
      Set(e, L_H);
      if (op == 0x12F) {  // comis*: NaN sets MXCSR.IE (may trap): the handler's job
        Get(e, L_H);
        If(e, 0x40);
        Fallback(e, false);
        Else(e);
        GetM(e), GetM(e), Mem(e, 0x28, 2, kOffMxcsr), I32(e, ~1), Op(e, 0x71);
        Mem(e, 0x36, 2, kOffMxcsr);
      }
      GetF(e);
      I32(e, ~(CF | ZF | SF | OF | AF | 0xFF000000u));
      Op(e, 0x71);
      Get(e, L_H);  // ZF = unordered | equal
      PushF(e, L_X, k), PushF(e, L_Y, k), Op(e, k == 8 ? 0x61 : 0x5b);
      Op(e, 0x72);
      I32(e, FLAGS_ZF);
      Op(e, 0x74);
      Op(e, 0x72);
      Get(e, L_H);  // CF = unordered | below
      PushF(e, L_X, k), PushF(e, L_Y, k), Op(e, k == 8 ? 0x63 : 0x5d);
      Op(e, 0x72);
      Op(e, 0x72);
      Get(e, L_H);  // PF = unordered: lazy parity byte 0 (even) when unordered, else 1
      Op(e, 0x45);
      I32(e, 24);
      Op(e, 0x74);
      Op(e, 0x72);
      SetF(e);
      if (op == 0x12F) End(e);
      GuardElse(e, false);
      return true;
    case 0x210: case 0x214: case 0x215:  // pblendvb, blendvps, blendvpd: by xmm0
      if (!Osz(rde) || Rep(rde)) return false;
      Guard(e, 16, false, true, false);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false), VMem(e, 0x00, b);
      GetM(e), VMem(e, 0x00, kOffXmm(r));
      GetM(e), VMem(e, 0x00, kOffXmm(0));
      I32(e, op == 0x214 ? 31 : op == 0x215 ? 63 : 7), VOp(e, op == 0x214 ? 0xac : op == 0x215 ? 0xcc : 0x6c);
      VOp(e, 0x52), VMem(e, 0x0b, a);
      GuardElse(e, false);
      return true;
    case 0x30A: case 0x30B:  // roundss, roundsd
      if (!Osz(rde) || Rep(rde)) return false;
      k = op == 0x30B ? 8 : 4;
      Guard(e, k, false, false, true);
      XmmReg(e, r, &a);
      XmmRm(e, &b, false);
      Mem(e, k == 8 ? 0x2b : 0x2a, 0, b);
      j = e->uimm0 & 4 ? 0 : e->uimm0 & 3;  // nearest, floor, ceil, trunc
      Op(e, (k == 8 ? 0x9b : 0x8d) + (j == 0 ? 3 : j == 1 ? 1 : j == 2 ? 0 : 2));
      Mem(e, k == 8 ? 0x39 : 0x38, 0, a);
      GuardElse(e, false);
      return true;
    default:
      return SseLegacy(e, op);
  }
}

// translate one instruction natively; false = not handled (caller emits a call)
static void Sext32(struct Em *e) {  // i64 -> (i64)(i32)
  Op(e, 0xa7), Op(e, 0xac);
}

// L_X = operand -> L_Z = L_X +/- 1 (masked); flags except CF if read later
static void IncDec(struct Em *e, unsigned lg, bool dec) {
  Get(e, L_X);
  I64(e, 1);
  Op(e, dec ? 0x7d : 0x7c);
  MaskLg(e, lg);
  Set(e, L_Z);
  I64(e, 1);
  Set(e, L_Y);
  SetLazy(e, dec ? K_DEC : K_INC, 8 << lg);
}

// value (zero-extended, lg 2 or 3) on the stack, count in local cnt -> L_Z
static void Rotate(struct Em *e, unsigned lg, bool right, u8 cnt) {
  if (lg == 3) {
    Get(e, cnt);
    Op(e, right ? 0x8a : 0x89);  // i64.rotr / rotl
  } else {
    Op(e, 0xa7);
    Get(e, cnt);
    Op(e, 0xa7);
    Op(e, right ? 0x78 : 0x77);  // i32.rotr / rotl
    Op(e, 0xad);                 // i64.extend_i32_u
  }
  Set(e, L_Z);
}

// ZF, SF and the lazy parity byte of Z, or'd into the i32 flags word on the stack
static void OrZsp(struct Em *e, unsigned bits) {
  Get(e, L_Z), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
  Get(e, L_Z), I64(e, bits - 1), Op(e, 0x88), Op(e, 0xa7), I32(e, FLAGS_SF), Op(e, 0x74), Op(e, 0x72);
  Get(e, L_Z), Op(e, 0xa7), I32(e, 24), Op(e, 0x74), Op(e, 0x72);
}

// flags of shl (4), shr (5), sar (7) as Blink's Shl/Shr/Sar set them: X = operand (masked),
// Y = count (masked, nonzero), Z = result (masked); CF = last bit out, AF = 0,
// OF = msb(z)^cf (shl), bit(bits-1)^bit(bits-2) of z (shr), 0 (sar)
static void EmitShiftFlags(struct Em *e, unsigned alu, unsigned bits, bool dbl) {
  Get(e, L_X);
  if (alu == 4) {
    I64(e, bits), Get(e, L_Y), Op(e, 0x7d), Op(e, 0x88);
  } else {
    if (alu == 7 && bits == 32) Op(e, 0xa7), Op(e, 0xac);
    Get(e, L_Y), I64(e, 1), Op(e, 0x7d), Op(e, alu == 7 ? 0x87 : 0x88);
  }
  I64(e, 1), Op(e, 0x83), Set(e, L_T);
  GetF(e);
  I32(e, ~(CF | ZF | SF | OF | AF | 0xFF000000u)), Op(e, 0x71);
  Get(e, L_T), Op(e, 0xa7), Op(e, 0x72);
  OrZsp(e, bits);
  if (dbl) {  // shld/shrd: of = count == 1 && msb(z) != msb(x)
    Get(e, L_Z), Get(e, L_X), Op(e, 0x85), I64(e, bits - 1), Op(e, 0x88), I64(e, 1), Op(e, 0x83);
    Get(e, L_Y), I64(e, 1), Op(e, 0x51), Op(e, 0xad), Op(e, 0x83);
  } else if (alu == 4) {
    Get(e, L_Z), I64(e, bits - 1), Op(e, 0x88), Get(e, L_T), Op(e, 0x85);
  } else if (alu == 5) {
    Get(e, L_Z), I64(e, 1), Op(e, 0x86), Get(e, L_Z), Op(e, 0x85);
    I64(e, bits - 1), Op(e, 0x88), I64(e, 1), Op(e, 0x83);
  }
  if (alu != 7) Op(e, 0xa7), I32(e, FLAGS_OF), Op(e, 0x74), Op(e, 0x72);
  SetF(e);
}

// adc (sbb = false) / sbb as Blink's Adc/Sbb: X, Y operands (masked) -> Z; A = x +/- cf
static void AdcSbb(struct Em *e, bool sbb, unsigned lg) {
  unsigned bits = 8 << lg;
  Get(e, L_X);
  GetF(e), I32(e, 1), Op(e, 0x71), Op(e, 0xad);
  Op(e, sbb ? 0x7d : 0x7c), MaskLg(e, lg), Set(e, L_A);
  Get(e, L_A), Get(e, L_Y), Op(e, sbb ? 0x7d : 0x7c), MaskLg(e, lg), Set(e, L_Z);
  if (!NeedFlags(e)) return;
  GetF(e);
  I32(e, ~(CF | ZF | SF | OF | AF | 0xFF000000u)), Op(e, 0x71);
  if (sbb) {  // cf = (x < t) | (t < z)
    Get(e, L_X), Get(e, L_A), Op(e, 0x54), Get(e, L_A), Get(e, L_Z), Op(e, 0x54);
  } else {    // cf = (t < x) | (z < y)
    Get(e, L_A), Get(e, L_X), Op(e, 0x54), Get(e, L_Z), Get(e, L_Y), Op(e, 0x54);
  }
  Op(e, 0x72), Op(e, 0x72);
  OrZsp(e, bits);
  if (sbb) {  // af = ((x & 15) < (t & 15)) | ((t & 15) < (z & 15))
    Get(e, L_X), I64(e, 15), Op(e, 0x83), Get(e, L_A), I64(e, 15), Op(e, 0x83), Op(e, 0x54);
    Get(e, L_A), I64(e, 15), Op(e, 0x83), Get(e, L_Z), I64(e, 15), Op(e, 0x83), Op(e, 0x54);
  } else {    // af = ((t & 15) < (x & 15)) | ((z & 15) < (y & 15))
    Get(e, L_A), I64(e, 15), Op(e, 0x83), Get(e, L_X), I64(e, 15), Op(e, 0x83), Op(e, 0x54);
    Get(e, L_Z), I64(e, 15), Op(e, 0x83), Get(e, L_Y), I64(e, 15), Op(e, 0x83), Op(e, 0x54);
  }
  Op(e, 0x72), I32(e, FLAGS_AF), Op(e, 0x74), Op(e, 0x72);
  Get(e, L_Z), Get(e, L_X), Op(e, 0x85);  // of = ((z ^ x) & (sbb ? x ^ y : z ^ y)) >> bits-1
  Get(e, sbb ? L_X : L_Z), Get(e, L_Y), Op(e, 0x85);
  Op(e, 0x83), I64(e, bits - 1), Op(e, 0x88), Op(e, 0xa7), I32(e, FLAGS_OF), Op(e, 0x74), Op(e, 0x72);
  SetF(e);
}

// andn, blsr, blsmsk, blsi, bzhi, shlx, shrx, sarx, rorx (the VEX forms on general registers)
static bool Bmi(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned k = ModrmReg(rde), v = Vreg(rde), lg = Lg(rde), sel = Rep(rde) | Osz(rde), dst = RexrReg(rde);
  if (Mode(rde) != XED_MODE_LONG || Eamode(rde) != XED_MODE_LONG || Lock(rde) || Ymm(rde)) return false;
  if (op == 0x3F0) {  // rorx
    if (sel != 2) return false;
    ReadEv(e, lg);
    I64(e, e->uimm0 & (lg == 3 ? 63 : 31)), Set(e, L_Y);
    Rotate(e, lg, true, L_Y);
    StoreRegFrom(e, dst, L_Z);
    return true;
  }
  if (op == 0x2F7) {  // shlx (66), shrx (f2), sarx (f3); bextr: the handler
    if (!sel) return false;
    ReadEv(e, lg);
    if (sel == 3 && lg == 2) Sext32(e);
    LoadReg(e, v), I64(e, lg == 3 ? 63 : 31), Op(e, 0x83);
    Op(e, sel == 1 ? 0x86 : sel == 2 ? 0x88 : 0x87);
    if (lg == 2) Mask32(e);
    Set(e, L_Z);
    StoreRegFrom(e, dst, L_Z);
    return true;
  }
  if (sel || (op == 0x2F3 && (k < 1 || k > 3))) return false;
  ReadEv(e, lg), Set(e, L_X);
  I64(e, 0), Set(e, L_T);  // CF
  if (op == 0x2F2) {       // andn
    LoadReg(e, v), I64(e, -1), Op(e, 0x85), Get(e, L_X), Op(e, 0x83);
  } else if (op == 0x2F3) {
    dst = v;
    Get(e, L_X);
    if (k == 3) {
      I64(e, 0), Get(e, L_X), Op(e, 0x7d), Op(e, 0x83);
    } else {
      Get(e, L_X), I64(e, 1), Op(e, 0x7d), Op(e, k == 1 ? 0x83 : 0x85);
    }
    if (lg == 2) Mask32(e);
    Get(e, L_X), Op(e, 0x50), Op(e, 0xad);
    if (k == 3) I64(e, 1), Op(e, 0x85);
    Set(e, L_T);
  } else {  // bzhi
    LoadReg(e, v), I64(e, 255), Op(e, 0x83), Set(e, L_Y);
    Get(e, L_Y), I64(e, (8 << lg) - 1), Op(e, 0x56), Op(e, 0xad), Set(e, L_T);  // gt_u
    Get(e, L_X);
    Get(e, L_X), I64(e, -1), Get(e, L_Y), Op(e, 0x86), I64(e, -1), Op(e, 0x85), Op(e, 0x83);
    Get(e, L_T), Op(e, 0xa7), Op(e, 0x1b);
  }
  Set(e, L_Z);
  if (NeedFlags(e)) {
    GetF(e), I32(e, ~(CF | ZF | SF | OF)), Op(e, 0x71);
    Get(e, L_T), Op(e, 0xa7), Op(e, 0x72);
    Get(e, L_Z), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
    Get(e, L_Z), I64(e, (8 << lg) - 1), Op(e, 0x88), Op(e, 0xa7), I32(e, FLAGS_SF), Op(e, 0x74), Op(e, 0x72);
    SetF(e);
  }
  StoreRegFrom(e, dst, L_Z);
  return true;
}

static void Bswap(struct Em *e, unsigned lg, unsigned r) {
  unsigned n = lg == 3 ? 8 : 4, i;
  LoadReg(e, r);
  Set(e, L_X);
  for (i = 0; i < n; ++i) {  // byte i goes to byte n-1-i
    Get(e, L_X);
    if (i) I64(e, 8 * i), Op(e, 0x88);
    I64(e, 0xff), Op(e, 0x83);
    if (n - 1 - i) I64(e, 8 * (n - 1 - i)), Op(e, 0x86);
    if (i) Op(e, 0x84);
  }
  Set(e, L_Z);
  StoreRegFrom(e, r, L_Z);
}

// L_B = high 64 bits of L_X * L_Y (signed or unsigned), from 32-bit partial products
static void MulHi(struct Em *e, bool sgn) {
  Get(e, L_X), Mask32(e), Set(e, L_A);  // a lo
  Get(e, L_Y), Mask32(e), Set(e, L_C);  // b lo
  Get(e, L_A), Get(e, L_C), Op(e, 0x7e), I64(e, 32), Op(e, 0x88), Set(e, L_T);
  Get(e, L_X), I64(e, 32), Op(e, 0x88), Set(e, L_B);  // a hi
  Get(e, L_Y), I64(e, 32), Op(e, 0x88), Set(e, L_D);  // b hi
  Get(e, L_B), Get(e, L_C), Op(e, 0x7e), Get(e, L_T), Op(e, 0x7c), Set(e, L_T);
  Get(e, L_A), Get(e, L_D), Op(e, 0x7e), Get(e, L_T), Mask32(e), Op(e, 0x7c), Set(e, L_A);
  Get(e, L_B), Get(e, L_D), Op(e, 0x7e);
  Get(e, L_T), I64(e, 32), Op(e, 0x88), Op(e, 0x7c);
  Get(e, L_A), I64(e, 32), Op(e, 0x88), Op(e, 0x7c);
  if (sgn) {  // minus (x < 0 ? y : 0) and (y < 0 ? x : 0)
    Get(e, L_Y), I64(e, 0), Get(e, L_X), I64(e, 0), Op(e, 0x53), Op(e, 0x1b), Op(e, 0x7d);
    Get(e, L_X), I64(e, 0), Get(e, L_Y), I64(e, 0), Op(e, 0x53), Op(e, 0x1b), Op(e, 0x7d);
  }
  Set(e, L_B);
}

// F7 /4 mul, /5 imul: rdx:rax = rax * Ev; /6 div, /7 idiv: rax, rdx = rdx:rax / Ev
// (divide errors and 128-bit dividends go to the handler)
static bool MulDiv(struct Em *e, unsigned lg, unsigned k) {
  bool sgn = k & 1;
  ReadEv(e, lg);
  Set(e, L_Y);
  LoadReg(e, 0);
  if (lg == 2) Mask32(e);
  Set(e, L_X);
  if (k < 6) {
    if (lg == 2) {
      Get(e, L_X);
      if (sgn) Sext32(e);
      Get(e, L_Y);
      if (sgn) Sext32(e);
      Op(e, 0x7e);
      Set(e, L_Z);  // the whole product
      Get(e, L_Z), Mask32(e), Set(e, L_A);
      Get(e, L_Z), I64(e, 32), Op(e, 0x88), Mask32(e), Set(e, L_B);
      Get(e, L_Z);  // overflow: the product doesn't fit 32 bits
      if (sgn) {
        Get(e, L_Z), Sext32(e);
      } else {
        Get(e, L_A);
      }
    } else {
      MulHi(e, sgn);
      Get(e, L_X), Get(e, L_Y), Op(e, 0x7e), Set(e, L_A);
      Get(e, L_B);
      if (sgn) {
        Get(e, L_A), I64(e, 63), Op(e, 0x87);
      } else {
        I64(e, 0);
      }
    }
    Op(e, 0x52);  // i64.ne
    Set(e, L_H);
    StoreRegFrom(e, 0, L_A);
    StoreRegFrom(e, 2, L_B);
    if (NeedFlags(e)) {  // CF = OF = overflow; the rest as before
      GetF(e);
      I32(e, ~(CF | OF)), Op(e, 0x71);
      Get(e, L_H), Op(e, 0x72);
      Get(e, L_H), I32(e, FLAGS_OF), Op(e, 0x74), Op(e, 0x72);
      SetF(e);
    }
    return true;
  }
  LoadReg(e, 2);
  if (lg == 2) Mask32(e);
  Set(e, L_A);  // rdx
  if (lg == 2) {
    Get(e, L_A), I64(e, 32), Op(e, 0x86), Get(e, L_X), Op(e, 0x84), Set(e, L_X);
    if (sgn) {
      Get(e, L_Y), Sext32(e), Set(e, L_Y);
      Get(e, L_Y), I64(e, 0), Op(e, 0x52);
      Get(e, L_X), I64(e, INT64_MIN), Op(e, 0x52);
      Op(e, 0x71);
    } else {
      Get(e, L_A), Get(e, L_Y), Op(e, 0x54);  // edx < divisor: quotient fits
    }
  } else if (sgn) {  // rdx = sign of rax, divisor != 0, not MIN / -1
    Get(e, L_A), Get(e, L_X), I64(e, 63), Op(e, 0x87), Op(e, 0x51);
    Get(e, L_Y), I64(e, 0), Op(e, 0x52), Op(e, 0x71);
    Get(e, L_X), I64(e, INT64_MIN), Op(e, 0x52);
    Get(e, L_Y), I64(e, -1), Op(e, 0x52);
    Op(e, 0x72), Op(e, 0x71);
  } else {  // rdx = 0, divisor != 0
    Get(e, L_A), Op(e, 0x50);
    Get(e, L_Y), I64(e, 0), Op(e, 0x52), Op(e, 0x71);
  }
  If(e, 0x7f);
  Get(e, L_X), Get(e, L_Y), Op(e, sgn ? 0x7f : 0x80), Set(e, L_Z);
  Get(e, L_X), Get(e, L_Y), Op(e, sgn ? 0x81 : 0x82), Set(e, L_T);
  if (lg == 2 && sgn) {  // the quotient must fit 32 bits
    Get(e, L_Z), Get(e, L_Z), Sext32(e), Op(e, 0x51);
  } else {
    I32(e, 1);
  }
  Else(e);
  I32(e, 0);
  End(e);
  If(e, 0x40);
  if (lg == 2) {
    Get(e, L_Z), Mask32(e), Set(e, L_Z);
    Get(e, L_T), Mask32(e), Set(e, L_T);
  }
  StoreRegFrom(e, 0, L_Z);
  StoreRegFrom(e, 2, L_T);
  Else(e);
  Fallback(e, false);
  End(e);
  return true;
}

// movs/stos, DF clear: 4/8-byte elements, with rep only counts up to 64 (larger ones go to the
// handler, whose RepFast copies a page at a time), and single bytes (musl's memcpy ends in them)
static bool StringOp(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned lg = !(op & 1) ? 0 : Rexw(rde) ? 3 : 2, n = 1u << lg;
  int out, top;
  if (Mode(rde) != XED_MODE_LONG || Eamode(rde) != XED_MODE_LONG || Osz(rde) ||
      Lock(rde) || Sego(rde) || (!lg && Rep(rde))) {
    return false;
  }
  GetF(e);
  I32(e, 1 << FLAGS_DF), Op(e, 0x71), Op(e, 0x45);
  if (Rep(rde)) {
    LoadReg(e, 1), I64(e, 64), Op(e, 0x58), Op(e, 0x71);  // rcx <= 64
    If(e, 0x40);
  } else {
    IfUsual(e, 0x40);
  }
  if (op >= 0x0AA) {
    LoadReg(e, 0);
    if (lg == 2) Mask32(e);
    Set(e, L_Z);
  }
  out = top = 0;
  if (Rep(rde)) {
    // from the second time round these differ from the Machine's, which a fault there must know
    MarkWritten(e, 1), MarkWritten(e, 7);
    if (op <= 0x0A5) MarkWritten(e, 6);
    out = Block(e);
    top = Loop(e);
    LoadReg(e, 1), Op(e, 0x50), BrIf(e, out);
  }
  if (op <= 0x0A5) {
    LoadReg(e, 6), Set(e, L_VA);
    EmitLoad(e, lg);
    Set(e, L_Z);
  }
  LoadReg(e, 7), Set(e, L_VA);
  EmitStore(e, lg, L_Z);
  // registers advance only after the element is done (a fault restarts it)
  if (op <= 0x0A5) LoadReg(e, 6), I64(e, n), Op(e, 0x7c), Set(e, L_T), StoreRegFrom(e, 6, L_T);
  LoadReg(e, 7), I64(e, n), Op(e, 0x7c), Set(e, L_T), StoreRegFrom(e, 7, L_T);
  if (Rep(rde)) {
    LoadReg(e, 1), I64(e, 1), Op(e, 0x7d), Set(e, L_T), StoreRegFrom(e, 1, L_T);
    Br(e, top);
    End(e);
    End(e);
  }
  Else(e);
  Fallback(e, false);
  End(e);
  return true;
}

// BLINK_WASMJIT_OPS=lo-hi,op,... (hex Mopcode): only these may be translated natively, the
// others call Blink's handler (to find a wrongly translated instruction by bisection)
static bool OpAllowed(unsigned op) {
  static int init;
  static unsigned char ok[1024];
  if (!init) {
    const char *v = getenv("BLINK_WASMJIT_OPS");
    unsigned i, lo, hi;
    char *q;
    if (!v) {
      memset(ok, 1, sizeof(ok));
    } else {
      while (*v) {
        lo = hi = strtoul(v, &q, 16);
        if (*q == '-') hi = strtoul(q + 1, &q, 16);
        for (i = lo; i <= hi && i < 1024; ++i) ok[i] = 1;
        if (*q != ',') break;
        v = q + 1;
      }
    }
    init = 1;
  }
  return ok[op & 1023];
}

static bool Native(struct Em *e, bool *ends) {
  u64 rde = e->rde;
  unsigned lg = Lg(rde), op = Mopcode(rde), alu;
  u64 cnt;
  *ends = false;
  if (!OpAllowed(op)) return false;
  switch (op) {
    case 0x001: case 0x009: case 0x021: case 0x029: case 0x031: case 0x039:
      // alu Ev, Gv
      if (IsPlain16(rde)) {
        ReadEw(e);
        Set(e, L_X);
        LoadReg(e, RexrReg(rde));
        MaskLg(e, 1);
        Set(e, L_Y);
        Alu(e, (Opcode(rde) & 070) >> 3, 1, DST_EV);
        return true;
      }
      if (!IsPlain(rde)) return false;
      alu = (Opcode(rde) & 070) >> 3;
      ReadEv(e, lg);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_Y);
      Alu(e, alu, lg, DST_EV);
      return true;
    case 0x003: case 0x00B: case 0x023: case 0x02B: case 0x033: case 0x03B:
      // alu Gv, Ev
      if (IsPlain16(rde)) {
        ReadEw(e);
        Set(e, L_Y);
        LoadReg(e, RexrReg(rde));
        MaskLg(e, 1);
        Set(e, L_X);
        Alu(e, (Opcode(rde) & 070) >> 3, 1, DST_GV);
        return true;
      }
      if (!IsPlain(rde)) return false;
      alu = (Opcode(rde) & 070) >> 3;
      ReadEv(e, lg);
      Set(e, L_Y);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_X);
      Alu(e, alu, lg, DST_GV);
      return true;
    case 0x011: case 0x019:  // adc/sbb Ev, Gv
    case 0x013: case 0x01B:  // adc/sbb Gv, Ev
      if (!NEWOPS || !IsPlain(rde)) return false;
      ReadEv(e, lg);
      Set(e, (op & 2) ? L_Y : L_X);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, (op & 2) ? L_X : L_Y);
      AdcSbb(e, (op & 8) != 0, lg);
      if (op & 2) {
        StoreRegFrom(e, RexrReg(rde), L_Z);
      } else {
        WriteEv(e, lg, L_Z);
      }
      return true;
    case 0x081: case 0x083:  // alu Ev, imm
      if (IsPlain16(rde) && IsAluOk(ModrmReg(rde))) {
        ReadEw(e);
        Set(e, L_X);
        I64(e, e->uimm0 & 0xffff);
        Set(e, L_Y);
        Alu(e, ModrmReg(rde), 1, DST_EV);
        return true;
      }
      if (NEWOPS && IsPlain(rde) && (ModrmReg(rde) == 2 || ModrmReg(rde) == 3)) {  // adc, sbb
        ReadEv(e, lg);
        Set(e, L_X);
        I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
        Set(e, L_Y);
        AdcSbb(e, ModrmReg(rde) == 3, lg);
        WriteEv(e, lg, L_Z);
        return true;
      }
      if (!IsPlain(rde) || !IsAluOk(alu = ModrmReg(rde))) return false;
      ReadEv(e, lg);
      Set(e, L_X);
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Y);
      Alu(e, alu, lg, DST_EV);
      return true;
    case 0x000: case 0x008: case 0x020: case 0x028: case 0x030: case 0x038:
      // alu Eb, Gb
      if (!NEWOPS || !IsPlain(rde) || !ByteRegOk(rde, RexrReg(rde)) ||
          (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde)))) {
        return false;
      }
      alu = (Opcode(rde) & 070) >> 3;
      ReadEb(e);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      MaskLg(e, 0);
      Set(e, L_Y);
      Alu(e, alu, 0, DST_EV);
      return true;
    case 0x002: case 0x00A: case 0x022: case 0x02A: case 0x032: case 0x03A:
      // alu Gb, Eb
      if (!NEWOPS || !IsPlain(rde) || !ByteRegOk(rde, RexrReg(rde)) ||
          (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde)))) {
        return false;
      }
      alu = (Opcode(rde) & 070) >> 3;
      ReadEb(e);
      Set(e, L_Y);
      LoadReg(e, RexrReg(rde));
      MaskLg(e, 0);
      Set(e, L_X);
      Alu(e, alu, 0, RexrReg(rde));
      return true;
    case 0x1A4: case 0x1A5:  // shld Ev, Gv, imm8 / cl
    case 0x1AC: case 0x1AD:  // shrd
      if (!NEWOPS || !IsPlain(rde)) return false;
      if (op & 1) {
        LoadReg(e, 1), I64(e, lg == 3 ? 63 : 31), Op(e, 0x83), Set(e, L_Y);
        Get(e, L_Y), Op(e, 0x50);  // count 0: the handler (nothing changes)
        If(e, 0x40);
        Fallback(e, false);
        Else(e);
      } else {
        if (!(e->uimm0 & (lg == 3 ? 63 : 31))) return false;
        I64(e, e->uimm0 & (lg == 3 ? 63 : 31)), Set(e, L_Y);
      }
      ReadEv(e, lg);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_A);
      if (lg == 2) {
        if (op & 8) {  // ((y << 32 | x) >> c) & mask
          Get(e, L_A), I64(e, 32), Op(e, 0x86), Get(e, L_X), Op(e, 0x84);
          Get(e, L_Y), Op(e, 0x88), Mask32(e);
        } else {       // (x << 32 | y) << c >> 32
          Get(e, L_X), I64(e, 32), Op(e, 0x86), Get(e, L_A), Op(e, 0x84);
          Get(e, L_Y), Op(e, 0x86), I64(e, 32), Op(e, 0x88);
        }
      } else if (op & 8) {  // x >> c | y << (64 - c)
        Get(e, L_X), Get(e, L_Y), Op(e, 0x88);
        Get(e, L_A), I64(e, 64), Get(e, L_Y), Op(e, 0x7d), Op(e, 0x86), Op(e, 0x84);
      } else {              // x << c | y >> (64 - c)
        Get(e, L_X), Get(e, L_Y), Op(e, 0x86);
        Get(e, L_A), I64(e, 64), Get(e, L_Y), Op(e, 0x7d), Op(e, 0x88), Op(e, 0x84);
      }
      Set(e, L_Z);
      if (NeedFlags(e)) EmitShiftFlags(e, (op & 8) ? 5 : 4, 8 << lg, true);
      WriteEv(e, lg, L_Z);
      if (op & 1) End(e);
      return true;
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB:  // bt/bts/btr/btc Ev, Gv (register Ev)
    case 0x1BA:                                      // bt/bts/btr/btc Ev, imm8
      if (!NEWOPS || !IsPlain(rde)) return false;
      alu = op == 0x1BA ? ModrmReg(rde) : (Opcode(rde) & 070) >> 3;
      if (alu < 4 || (op != 0x1BA && !IsModrmRegister(rde))) return false;
      if (op == 0x1BA) {
        I64(e, e->uimm0 & (lg == 3 ? 63 : 31));
      } else {
        LoadReg(e, RexrReg(rde)), I64(e, lg == 3 ? 63 : 31), Op(e, 0x83);
      }
      Set(e, L_Y);
      ReadEv(e, lg);
      Set(e, L_X);
      GetF(e), I32(e, ~CF), Op(e, 0x71);
      Get(e, L_X), Get(e, L_Y), Op(e, 0x88), Op(e, 0xa7), I32(e, 1), Op(e, 0x71), Op(e, 0x72);
      SetF(e);
      if (alu == 4) return true;
      Get(e, L_X), I64(e, 1), Get(e, L_Y), Op(e, 0x86);
      if (alu == 6) I64(e, -1), Op(e, 0x85);
      Op(e, alu == 5 ? 0x84 : alu == 6 ? 0x83 : 0x85);
      Set(e, L_Z);
      WriteEv(e, lg, L_Z);
      return true;
    case 0x1BC:  // bsf Gv, Ev (as Blink: ZF = !src, dst = src ? index : 0)
    case 0x1BD:  // bsr
      if (!NEWOPS || !IsPlain(rde) || Rep(rde) == 2) return false;
      ReadEv(e, lg);
      if (Rep(rde)) {  // tzcnt, lzcnt: the width for 0; CF = !src, ZF = !dst
        Set(e, L_X);
        Get(e, L_X);
        if (op == 0x1BC) {
          if (lg == 2) I64(e, (i64)1 << 32), Op(e, 0x84);
          Op(e, 0x7a);
        } else {
          Op(e, 0x79);
          if (lg == 2) I64(e, 32), Op(e, 0x7d);
        }
        Set(e, L_Z);
        if (NeedFlags(e)) {
          GetF(e), I32(e, ~(CF | ZF)), Op(e, 0x71);
          Get(e, L_X), Op(e, 0x50), Op(e, 0x72);
          Get(e, L_Z), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
          SetF(e);
        }
        StoreRegFrom(e, RexrReg(rde), L_Z);
        return true;
      }
      Set(e, L_X);
      GetF(e);
      I32(e, ~ZF), Op(e, 0x71);
      Get(e, L_X), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
      SetF(e);
      if (op == 0x1BC) {
        Get(e, L_X), Op(e, 0x7a);  // i64.ctz
      } else {
        I64(e, 63), Get(e, L_X), Op(e, 0x79), Op(e, 0x7d);  // 63 - i64.clz
      }
      I64(e, 0);
      Get(e, L_X), Op(e, 0x50), Op(e, 0x45);  // src != 0
      Op(e, 0x1b);                            // select
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x1B8:  // popcnt Gv, Ev
      if (!IsPlain(rde) || Rep(rde) != 3) return false;
      ReadEv(e, lg);
      Op(e, 0x7b);
      Set(e, L_Z);
      if (NeedFlags(e)) {  // all clear but ZF (parity byte 1: odd, so PF is too)
        GetF(e), I32(e, ~(CF | ZF | SF | OF | 0xFF000000u)), Op(e, 0x71);
        I32(e, 1 << 24), Op(e, 0x72);
        Get(e, L_Z), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
        SetF(e);
      }
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x2F2: case 0x2F3: case 0x2F5: case 0x2F7: case 0x3F0:
      return Bmi(e, op);
    case 0x085:  // test Ev, Gv
      if (IsPlain16(rde)) {
        ReadEw(e);
        Set(e, L_X);
        LoadReg(e, RexrReg(rde));
        MaskLg(e, 1);
        Set(e, L_Y);
        Alu(e, 8, 1, DST_EV);
        return true;
      }
      if (!IsPlain(rde)) return false;
      ReadEv(e, lg);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_Y);
      Alu(e, 8, lg, DST_EV);
      return true;
    case 0x089:  // mov Ev, Gv
      if (IsPlain16(rde)) {
        LoadReg(e, RexrReg(rde));
        Set(e, L_Z);
        if (IsModrmRegister(rde)) {
          StoreWordReg(e, RexbRm(rde), L_Z);
        } else {
          EmitEa(e, true);
          EmitStore(e, 1, L_Z);
        }
        return true;
      }
      if (!IsPlain(rde)) return false;
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      WriteEv(e, lg, L_Z);
      return true;
    case 0x08B:  // mov Gv, Ev
      if (IsPlain16(rde)) {
        ReadEw(e);
        Set(e, L_Z);
        StoreWordReg(e, RexrReg(rde), L_Z);
        return true;
      }
      if (!IsPlain(rde)) return false;
      ReadEv(e, lg);
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x08D:  // lea Gv, M
      if (!IsPlain(rde) || IsModrmRegister(rde)) return false;
      EmitEa(e, false);
      Get(e, L_VA);
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x0C7:  // mov Ev, imm32
      if (!IsPlain(rde) || ModrmReg(rde)) return false;
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Z);
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      WriteEv(e, lg, L_Z);
      return true;
    case 0x0B8 ... 0x0BF:  // mov reg, imm
      if (!IsPlain(rde)) return false;
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Z);
      StoreRegFrom(e, RexbSrm(rde), L_Z);
      return true;
    case 0x1B6:  // movzx Gv, Eb
    case 0x1B7:  // movzx Gv, Ew
      if (!IsPlain(rde)) return false;
      if (IsModrmRegister(rde)) {
        if (op == 0x1B6 && !ByteRegOk(rde, RexbRm(rde))) {  // ah..bh
          LoadReg(e, RexbRm(rde) - 4);
          I64(e, 8);
          Op(e, 0x88);
        } else {
          LoadReg(e, RexbRm(rde));
        }
        I64(e, op == 0x1B6 ? 0xff : 0xffff);
        Op(e, 0x83);
      } else {
        EmitEa(e, true);
        EmitLoad(e, op == 0x1B6 ? 0 : 1);
      }
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x063:  // movsxd Gq, Ed
      if (!IsPlain(rde) || !Rexw(rde)) return false;
      if (IsModrmRegister(rde)) {
        LoadReg(e, RexbRm(rde));
      } else {
        EmitEa(e, true);
        EmitLoad(e, 2);
      }
      Op(e, 0xa7);  // i32.wrap_i64
      Op(e, 0xac);  // i64.extend_i32_s
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x050 ... 0x057:  // push r64
      if (!IsPlain(rde)) return false;
      LoadReg(e, RexbSrm(rde));
      Set(e, L_Z);
      EmPush(e, L_Z);
      return true;
    case 0x058 ... 0x05F:  // pop r64
      if (!IsPlain(rde)) return false;
      EmPop(e);
      StoreRegFrom(e, RexbSrm(rde), L_T);
      return true;
    case 0x070 ... 0x07F:  // jcc rel8
    case 0x180 ... 0x18F:  // jcc rel32
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      EmitCond(e, Opcode(rde) & 15);
      If(e, 0x40);
      Exit(e, e->next + e->disp);
      End(e);
      return true;
    case 0x0E9:  // jmp rel32
    case 0x0EB:  // jmp rel8
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      Exit(e, e->next + e->disp);
      *ends = true;
      return true;
    case 0x0E8:  // call rel32
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      I64(e, e->next);
      Set(e, L_Z);
      EmPush(e, L_Z);
      Exit(e, e->next + e->disp);
      *ends = true;
      return true;
    case 0x0C3:  // ret
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      EmPop(e);
      Stat(e, JS_XRET);
      ExitTo(e, L_T);
      *ends = true;
      return true;
    case 0x005: case 0x00D: case 0x025: case 0x02D: case 0x035: case 0x03D:
      // alu rAX, imm
      if (!IsPlain(rde)) return false;
      alu = (Opcode(rde) & 070) >> 3;
      LoadReg(e, 0);
      if (lg == 2) Mask32(e);
      Set(e, L_X);
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Y);
      Alu(e, alu, lg, 0);
      return true;
    case 0x0A9:  // test rAX, imm
      if (!IsPlain(rde)) return false;
      LoadReg(e, 0);
      if (lg == 2) Mask32(e);
      Set(e, L_X);
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Y);
      Alu(e, 8, lg, 0);
      return true;
    case 0x0A8:  // test al, imm8
    case 0x004: case 0x00C: case 0x024: case 0x02C: case 0x034: case 0x03C:  // alu al, imm8
      if (!IsPlain(rde)) return false;
      LoadReg(e, 0);
      MaskLg(e, 0);
      Set(e, L_X);
      I64(e, e->uimm0 & 0xff);
      Set(e, L_Y);
      Alu(e, op == 0x0A8 ? 8 : (int)(op >> 3 & 7), 0, 0);
      return true;
    case 0x080:  // alu Eb, imm8
      if (!IsPlain(rde) || !IsAluOk(alu = ModrmReg(rde))) return false;
      if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
      ReadEb(e);
      Set(e, L_X);
      I64(e, e->uimm0 & 0xff);
      Set(e, L_Y);
      Alu(e, alu, 0, DST_EV);
      return true;
    case 0x084:  // test Eb, Gb
      if (!IsPlain(rde) || !ByteRegOk(rde, RexrReg(rde)) ||
          (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde)))) {
        return false;
      }
      ReadEb(e);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      MaskLg(e, 0);
      Set(e, L_Y);
      Alu(e, 8, 0, DST_EV);
      return true;
    case 0x0F6:  // test Eb, imm8
    case 0x0F7:  // test Ev, imm32
      if (op == 0x0F7 && IsPlain(rde) && ModrmReg(rde) == 2) {  // not Ev
        ReadEv(e, lg);
        I64(e, -1);
        Op(e, 0x85);
        if (lg == 2) Mask32(e);
        Set(e, L_Z);
        WriteEv(e, lg, L_Z);
        return true;
      }
      if (op == 0x0F7 && IsPlain(rde) && ModrmReg(rde) == 3) {  // neg Ev = 0 - Ev
        ReadEv(e, lg);
        Set(e, L_Y);
        I64(e, 0);
        Set(e, L_X);
        Alu(e, 5, lg, DST_EV);
        return true;
      }
      if (op == 0x0F7 && IsPlain(rde) && ModrmReg(rde) >= 4) {
        return MulDiv(e, lg, ModrmReg(rde));
      }
      if (!IsPlain(rde) || ModrmReg(rde) != 0) return false;
      if (op == 0x0F6) {
        if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
        ReadEb(e);
        lg = 0;
      } else {
        ReadEv(e, lg);
      }
      Set(e, L_X);
      I64(e, lg == 0   ? (i64)(e->uimm0 & 0xff)
             : lg == 2 ? (i64)(u32)e->uimm0
                       : (i64)e->uimm0);
      Set(e, L_Y);
      Alu(e, 8, lg, DST_EV);
      return true;
    case 0x088:  // mov Eb, Gb
      if (!IsPlain(rde) || !ByteRegOk(rde, RexrReg(rde)) ||
          (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde)))) {
        return false;
      }
      LoadReg(e, RexrReg(rde));
      Set(e, L_Z);
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      WriteEb(e, L_Z);
      return true;
    case 0x08A:  // mov Gb, Eb
      if (!IsPlain(rde) || !ByteRegOk(rde, RexrReg(rde)) ||
          (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde)))) {
        return false;
      }
      ReadEb(e);
      Set(e, L_Z);
      StoreByteReg(e, RexrReg(rde), L_Z);
      return true;
    case 0x1BE:  // movsx Gv, Eb
    case 0x1BF:  // movsx Gv, Ew
      if (!IsPlain(rde)) return false;
      if (IsModrmRegister(rde)) {
        if (op == 0x1BE && !ByteRegOk(rde, RexbRm(rde))) return false;
        LoadReg(e, RexbRm(rde));
      } else {
        EmitEa(e, true);
        EmitLoad(e, op == 0x1BE ? 0 : 1);
      }
      Op(e, op == 0x1BE ? 0xc2 : 0xc3);  // i64.extend8_s / extend16_s
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x1AF:  // imul Gv, Ev (flags left to the handler)
    case 0x069:  // imul Gv, Ev, imm32
    case 0x06B:  // imul Gv, Ev, imm8
      if (!IsPlain(rde) || NeedFlags(e)) return false;
      ReadEv(e, lg);
      if (op == 0x1AF) {
        LoadReg(e, RexrReg(rde));
      } else {
        I64(e, (i64)e->uimm0);
      }
      Op(e, 0x7e);  // i64.mul (the low half doesn't depend on signedness)
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x0D0:  // shl/shr/sar Eb, 1
    case 0x0C0:  // shl/shr/sar Eb, imm8
      if (!NEWOPS || !IsPlain(rde)) return false;
      if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
      alu = ModrmReg(rde);
      cnt = op == 0x0D0 ? 1 : e->uimm0 & 31;
      if ((alu != 4 && alu != 5 && alu != 7) || !cnt || cnt > 7) return false;
      ReadEb(e);
      if (alu == 7) Op(e, 0xc2);
      Set(e, L_X);
      I64(e, cnt), Set(e, L_Y);
      Get(e, L_X), Get(e, L_Y), Op(e, alu == 4 ? 0x86 : alu == 5 ? 0x88 : 0x87);
      MaskLg(e, 0);
      Set(e, L_Z);
      if (NeedFlags(e)) EmitShiftFlags(e, alu, 8, false);
      WriteEb(e, L_Z);
      return true;
    case 0x0D1:  // shl/shr/sar/rol/ror Ev, 1
    case 0x0C1:  // shl/shr/sar/rol/ror Ev, imm8 (rotate flags left to the handler)
      if (!IsPlain(rde) || (op == 0x0D1 && !NEWOPS)) return false;
      alu = ModrmReg(rde);
      cnt = op == 0x0D1 ? 1 : e->uimm0;
      if (NeedFlags(e) && (!NEWOPS || alu <= 1)) return false;
      if (alu <= 1) {
        if (!(cnt & (lg == 3 ? 63 : 31))) return false;
        I64(e, cnt & (lg == 3 ? 63 : 31));
        Set(e, L_Y);
        ReadEv(e, lg);
        Rotate(e, lg, alu, L_Y);
        WriteEv(e, lg, L_Z);
        return true;
      }
      if (alu != 4 && alu != 5 && alu != 7) return false;
      if (!(cnt & (lg == 3 ? 63 : 31))) return false;
      ReadEv(e, lg);
      Set(e, L_X);
      Get(e, L_X);
      if (alu == 7 && lg == 2) Op(e, 0xa7), Op(e, 0xac);  // sar: sign-extend first
      I64(e, cnt & (lg == 3 ? 63 : 31));
      Op(e, alu == 4 ? 0x86 : alu == 5 ? 0x88 : 0x87);
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      if (NeedFlags(e)) {
        I64(e, cnt & (lg == 3 ? 63 : 31)), Set(e, L_Y);
        EmitShiftFlags(e, alu, 8 << lg, false);
      }
      WriteEv(e, lg, L_Z);
      return true;
    case 0x0FF:
      switch (ModrmReg(rde)) {
        case 0:  // inc Ev
        case 1:  // dec Ev
          if (!IsPlain(rde)) return false;
          ReadEv(e, lg);
          Set(e, L_X);
          IncDec(e, lg, ModrmReg(rde));
          WriteEv(e, lg, L_Z);
          return true;
        case 2:  // call Eq
        case 4:  // jmp Eq
          if (!IsPlain(rde)) return false;
          ReadEv(e, 3);
          Set(e, L_Y);
          if (ModrmReg(rde) == 2) {
            I64(e, e->next);
            Set(e, L_Z);
            EmPush(e, L_Z);
          }
          Stat(e, JS_XIND);
          ExitTo(e, L_Y);
          *ends = true;
          return true;
        case 6:  // push Eq
          if (!IsPlain(rde)) return false;
          ReadEv(e, 3);
          Set(e, L_Z);
          EmPush(e, L_Z);
          return true;
        default:
          return false;
      }
    case 0x0FE:  // inc/dec Eb
      if (!IsPlain(rde) || ModrmReg(rde) > 1) return false;
      if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
      ReadEb(e);
      Set(e, L_X);
      IncDec(e, 0, ModrmReg(rde));
      WriteEb(e, L_Z);
      return true;
    case 0x0A4: case 0x0A5:  // movs (rep: small counts)
    case 0x0AA: case 0x0AB:  // stos
      return StringOp(e, op);
    case 0x1C8 ... 0x1CF:  // bswap
      if (!IsPlain(rde)) return false;
      Bswap(e, lg, RexbSrm(rde));
      return true;
    case 0x0C9:  // leave
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      LoadReg(e, 5);
      Set(e, L_Z);
      StoreRegFrom(e, 4, L_Z);
      EmPop(e);
      StoreRegFrom(e, 5, L_T);
      return true;
    case 0x090:  // nop (not pause, nor xchg r8, rax)
      return IsSse(rde) && !Rep(rde) && !Rexb(rde);
    case 0x06A: case 0x068:  // push imm
      if (!IsPlain(rde)) return false;
      I64(e, (i64)e->uimm0), Set(e, L_Z);
      EmPush(e, L_Z);
      return true;
    case 0x10D: case 0x118 ... 0x11E:  // hints, as the handler: prefetch, endbr64...
      return IsSse(rde);
    case 0x11F:  // nop Ev (except Blink's debug hints)
      switch (ModrmMod(rde) << 6 | ModrmReg(rde) << 3 | ModrmRm(rde)) {
        case 0105: case 0007: case 0107: case 0207:
          return false;
        default:
          return IsSse(rde);
      }
    case 0x140 ... 0x14F:  // cmovcc Gv, Ev (32-bit: always zero-extends)
      if (!IsPlain(rde)) return false;
      ReadEv(e, lg);
      Set(e, L_Y);
      Get(e, L_Y);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      EmitCond(e, Opcode(rde) & 15);
      Op(e, 0x1b);  // select
      Set(e, L_Z);
      StoreRegFrom(e, RexrReg(rde), L_Z);
      return true;
    case 0x190 ... 0x19F:  // setcc Eb
      if (!IsPlain(rde)) return false;
      if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      EmitCond(e, Opcode(rde) & 15);
      Op(e, 0xad);  // i64.extend_i32_u
      Set(e, L_Z);
      WriteEb(e, L_Z);
      return true;
    case 0x0D3:  // shl/shr/sar Ev, cl (count 0 and rotate flags left to the handler)
      if (!IsPlain(rde)) return false;
      alu = ModrmReg(rde);
      if (alu > 1 && alu != 4 && alu != 5 && alu != 7) return false;
      if (NeedFlags(e) && (!NEWOPS || alu <= 1)) return false;
      LoadReg(e, 1);
      I64(e, lg == 3 ? 63 : 31);
      Op(e, 0x83);
      Set(e, L_Y);
      Get(e, L_Y);
      Op(e, 0x50);  // i64.eqz
      If(e, 0x40);
      Fallback(e, false);
      Else(e);
      ReadEv(e, lg);
      if (alu <= 1) {
        Rotate(e, lg, alu, L_Y);
      } else {
        Set(e, L_X);
        Get(e, L_X);
        if (alu == 7 && lg == 2) Op(e, 0xa7), Op(e, 0xac);
        Get(e, L_Y);
        Op(e, alu == 4 ? 0x86 : alu == 5 ? 0x88 : 0x87);
        if (lg == 2) Mask32(e);
        Set(e, L_Z);
        if (NeedFlags(e)) EmitShiftFlags(e, alu, 8 << lg, false);
      }
      WriteEv(e, lg, L_Z);
      End(e);
      return true;
    case 0x0C6:  // mov Eb, imm8
      if (!IsPlain(rde) || ModrmReg(rde)) return false;
      if (IsModrmRegister(rde) && !ByteRegOk(rde, RexbRm(rde))) return false;
      I64(e, e->uimm0 & 0xff);
      Set(e, L_Z);
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      WriteEb(e, L_Z);
      return true;
    case 0x0B0 ... 0x0B7:  // mov r8, imm8
      if (!IsPlain(rde) || !ByteRegOk(rde, RexbSrm(rde))) return false;
      I64(e, e->uimm0 & 0xff);
      Set(e, L_Z);
      StoreByteReg(e, RexbSrm(rde), L_Z);
      return true;
    case 0x099:  // cdq / cqo
      if (!IsPlain(rde)) return false;
      LoadReg(e, 0);
      if (lg == 2) Op(e, 0xa7), Op(e, 0xac);
      I64(e, 63);
      Op(e, 0x87);  // i64.shr_s
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      StoreRegFrom(e, 2, L_Z);
      return true;
    case 0x098:  // cwde / cdqe
      if (!IsPlain(rde)) return false;
      LoadReg(e, 0);
      if (lg == 3) {
        Op(e, 0xa7), Op(e, 0xac);
      } else {
        Op(e, 0xc3);  // i64.extend16_s
        Mask32(e);
      }
      Set(e, L_Z);
      StoreRegFrom(e, 0, L_Z);
      return true;
    default:
      if (op >= 0x500) return Vex(e, op);
      if (op >= 0x100) return Sse(e, op);
      return false;
  }
}

// call Blink's handler, as the interpreter would. top: in straight-line code (not in one arm
// of an if), so what is known statically afterwards can change
static bool KeepsRegs(unsigned op) {  // handlers that write no general register
  if (op >= 0x500) {
    return op != 0x52C && op != 0x52D && op != 0x550 && op != 0x57E && op != 0x5C5 && op != 0x5D7 &&
           !(op >= 0x714 && op <= 0x717) && !(op >= 0x760 && op <= 0x763);
  }
  return (op >= 0x110 && op <= 0x117) || (op >= 0x128 && op <= 0x12B) || op == 0x12E ||
         op == 0x12F || (op >= 0x151 && op <= 0x16F) || (op >= 0x170 && op <= 0x176) ||
         op == 0x17C || op == 0x17D || op == 0x17F || op == 0x1C2 || op == 0x1C4 || op == 0x1C6 ||
         (op >= 0x1D0 && op <= 0x1D6) || (op >= 0x1D8 && op <= 0x1FE) || op == 0x200 ||
         op == 0x12A || (op >= 0x308 && op <= 0x30f) ||
         (op >= 0x210 && op <= 0x241) ||  // SSE4.1 without an immediate
         (op >= 0x320 && op <= 0x322) || (op >= 0x340 && op <= 0x342);
}
static void Fallback(struct Em *e, bool last) {
  bool top = e->depth == e->basedepth;
  u32 regs;
  if (top) {
    SettleFlags(e);
  } else {
    FlagsForFault(e);
  }
  SyncForCall(e);
  Get(e, L_M);
  I64(e, (i64)e->rde);
  I64(e, e->disp);
  I64(e, (i64)e->uimm0);
  CallOp(e, (void *)e->in->op);
  // if (m->stashaddr) CommitStash(m)
  GetM(e);
  Mem(e, 0x29, 3, kOffStash);
  Op(e, 0x50);
  Op(e, 0x45);
  If(e, 0x40);
  Get(e, L_M);
  Call(e, F_STASH);
  End(e);
  ClearOplen(e);
  if (last) {  // the handler has set m->ip: on to the block there (registers are stored)
    Stat(e, JS_XFB);
    Get(e, L_M);
    WB(e->c, 0x12), WUleb(e->c, F_IMPORTS + g_nfun);  // return_call next
    return;
  }
  // leave unless ip is the next instruction and nothing needs attention
  GetM(e);
  Mem(e, 0x29, 3, kOffIp);
  I64(e, e->next);
  Op(e, 0x52);
  GetM(e);  // (invalidated too: the handler may have taken a lock, and what its last owner unmapped
  Mem(e, 0x28, 2, kOffAttn);  // must be known now)
  Op(e, 0x72);
  IfRare(e, 0x40);
  Stat(e, JS_XFB);
  Op(e, 0x0f);
  End(e);
  regs = KeepsRegs(Mopcode(e->rde)) ? 0 : 0xffff;
  if (GetFlagClobbers(e->rde) || regs) regs |= 1u << R_FLAGS;
  Reload(e, e->loaded & regs);
  if (top) {
    e->dirty = 0;
    e->win[0].base = e->win[1].base = -1;
  } else {
    CloseWindows(e);
  }
}

// ---- regions ----

struct Src {  // a block going into a region
  u64 pc;
  const struct BlockInsn *ins;
  u32 n;
};

static u64 InsnRde(const struct BlockInsn *i) {
  return ((const struct XedDecodedInst *)i->xedd)->op.rde;
}
static bool EndsStraight(u64 rde) {  // control never goes on to the next instruction
  unsigned op = Mopcode(rde);
  return op == 0x0E9 || op == 0x0EB || op == 0x0C3 ||
         (op == 0x0FF && (ModrmReg(rde) == 2 || ModrmReg(rde) == 4));
}

// where a block goes: jcc/jmp/call targets, then the next instruction (after a call: its
// return site); *last = the last instruction's pc
static unsigned Successors(const struct Src *b, u64 *out, u64 *last) {
  unsigned i, n = 0, op;
  u64 p = b->pc, rde = 0;
  for (i = 0; i < b->n; ++i) {
    rde = InsnRde(b->ins + i);
    *last = p;
    p += Oplength(rde);
    op = Mopcode(rde);
    if ((op >= 0x070 && op <= 0x07F) || (op >= 0x180 && op <= 0x18F) || op == 0x0E8 ||
        op == 0x0E9 || op == 0x0EB) {
      out[n++] = p + ((const struct XedDecodedInst *)b->ins[i].xedd)->op.disp;
    }
  }
  if (!EndsStraight(rde) || (Mopcode(rde) == 0x0FF && ModrmReg(rde) == 2)) out[n++] = p;
  return n;
}

static int SrcIndex(const struct Src *s, unsigned nb, u64 pc) {
  unsigned i;
  for (i = 0; i < nb; ++i) {
    if (s[i].pc == pc) return i;
  }
  return -1;
}

// depth-first order from the first block, so that most jumps go forward
struct Order {
  const struct Src *s;
  const struct JitDyn *dyn;
  unsigned nb, ndyn, n;
  u8 seen[BLINK_REGION], post[BLINK_REGION];
};
static void Visit(struct Order *o, unsigned b) {
  u64 out[BLINK_BLOCK_INSNS + 2], last = 0;
  unsigned i, n;
  int t;
  o->seen[b] = 1;
  n = Successors(o->s + b, out, &last);
  for (i = 0; i < n; ++i) {
    if ((t = SrcIndex(o->s, o->nb, out[i])) >= 0 && !o->seen[t]) Visit(o, t);
  }
  for (i = 0; i < o->ndyn; ++i) {
    if (o->dyn[i].from == last && (t = SrcIndex(o->s, o->nb, o->dyn[i].to)) >= 0 &&
        !o->seen[t]) {
      Visit(o, t);
    }
  }
  o->post[o->n++] = b;
}

// a region of these blocks (s[0] is where it was first entered). A block ends where another
// one starts: the jump there stays inside the region.
static struct JitRegion *MakeRegion(struct BlockCache *bc, struct Src *s, unsigned nb,
                                    const struct JitDyn *dyn, unsigned ndyn) {
  static _Thread_local struct Order o;
  struct JitRegion *rg;
  unsigned i, k, total, nmap;
  u64 p;
  for (nmap = 16; nmap < nb * 4; nmap *= 2) {
  }
  for (total = i = 0; i < nb; ++i) {
    for (p = s[i].pc, k = 0; k < s[i].n; ++k) {
      if (k && SrcIndex(s, nb, p) >= 0) break;
      p += Oplength(InsnRde(s[i].ins + k));
    }
    s[i].n = k;
    total += k;
  }
  memset(&o, 0, sizeof(o));
  o.s = s, o.nb = nb, o.dyn = dyn, o.ndyn = ndyn;
  for (i = 0; i < nb; ++i) {
    if (!o.seen[i]) Visit(&o, i);
  }
  if (!(rg = (struct JitRegion *)malloc(sizeof(*rg) + nb * sizeof(u64) + ndyn * sizeof(*dyn) +
                                        total * sizeof(struct BlockInsn) + nmap * sizeof(u64) +
                                        (nb + 1) * sizeof(u32)))) {
    return 0;
  }
  rg->magic = kJitRegionLive;
  rg->nb = nb, rg->ndyn = ndyn, rg->nsites = 0, rg->slot = 0;
  rg->sites = 0;
  rg->old = rg->neu = 0;
  rg->pc = (u64 *)(rg + 1);
  rg->dyn = (struct JitDyn *)(rg->pc + nb);
  rg->ins = (struct BlockInsn *)(rg->dyn + ndyn);
  rg->map = (u64 *)(rg->ins + total);
  rg->start = (u32 *)(rg->map + nmap);
  rg->nmap = nmap;
  rg->pages = 0;
  memset(rg->map, 0, nmap * sizeof(u64));
  memcpy(rg->dyn, dyn, ndyn * sizeof(*dyn));
  for (total = i = 0; i < nb; ++i) {
    // visited last comes first; blocks reached only from outside come after
    const struct Src *b = s + o.post[nb - 1 - i];
    rg->pc[i] = b->pc;
    rg->start[i] = total;
    if (!rg->map[JitMapSlot(rg, b->pc)]) rg->map[JitMapSlot(rg, b->pc)] = b->pc << 8 | i;
    memcpy(rg->ins + total, b->ins, b->n * sizeof(rg->ins[0]));
    total += b->n;
    rg->pages |= 1ull << (JitPageBucket(b->pc) & 63);
    if ((b->pc & 4095) + 15 > 4096) rg->pages |= 1ull << (JitPageBucket(b->pc + 14) & 63);
  }
  rg->start[nb] = total;
  rg->head = s[0].pc;
  rg->next = bc->regions, rg->prev = 0;
  if (bc->regions) bc->regions->prev = rg;
  bc->regions = rg;
  return rg;
}

static void FreeRegion(struct BlockCache *bc, struct JitRegion *rg) {
  if (!rg) return;
  unassert(rg->magic == kJitRegionLive);
  rg->magic = kJitRegionDead;
  if (rg->next) rg->next->prev = rg->prev;
  if (rg->prev) {
    rg->prev->next = rg->next;
  } else {
    bc->regions = rg->next;
  }
  free(rg->sites);
  free(rg);
}

// the blocks of e->rg: loop { block*2nb { br_table k } load0 } code0 ... codeN-1 }, inside a block
// that ends where the function is left
static void RegionBody(struct Em *e) {
  struct JitRegion *rg = e->rg;
  unsigned i, k, n, nb = rg->nb;
  u64 out[BLINK_BLOCK_INSNS + 2], last;
  bool ends, normal;
  struct Src b;
  e->depth = 0, e->lz = K_NONE;
  rg->nsites = 0;
  e->outdepth = Block(e);
  e->loopdepth = Loop(e);
  for (i = 0; i < 2 * nb; ++i) Block(e);
  Get(e, L_K);
  WB(e->c, 0x0e), WUleb(e->c, nb - 1);  // br_table to each block's first label, the default the last's
  for (i = 0; i < nb; ++i) WUleb(e->c, 2 * i);
  for (i = 0; i < nb; ++i) {
    End(e);  // from br_table: its registers are loaded here
    e->cur = i;
    e->next = rg->pc[i];
    if (e->pass2) Reload(e, e->bneed[i]);
    End(e);  // from an earlier block of the region: that has loaded them. Code of block i follows
    e->used = e->written = e->need = 0;
    e->loaded = e->pass2 ? e->buse[i] : 0x1ffff;
    e->dirty = 0;
    e->lz = K_NONE;
    e->win[0].base = e->win[1].base = -1;
    b.pc = rg->pc[i], b.ins = rg->ins + rg->start[i], b.n = rg->start[i + 1] - rg->start[i];
    n = Successors(&b, out, &last);
    e->selfdepth = 0;
    for (k = 0; k < n; ++k) {
      if (out[k] == b.pc && !e->selfdepth) e->selfdepth = Loop(e);
    }
    if (e->selfdepth) e->dirty = e->pass2 ? e->bset[i] : 0x1ffff;
    e->basedepth = e->depth;
    ends = false;
    for (k = rg->start[i]; k < rg->start[i + 1] && !ends; ++k) {
      struct XedDecodedInst *x = (struct XedDecodedInst *)rg->ins[k].xedd;
      e->in = rg->ins + k;
      e->rde = x->op.rde;
      e->disp = x->op.disp;
      e->uimm0 = x->op.uimm0;
      e->len = Oplength(e->rde);
      e->pc = e->next;
      e->next += e->len;
      e->acc = -1;
      if (!KeepsLazy(e->rde)) SettleFlags(e);
      PlanWindow(e, k, rg->start[i + 1]);
      if (!Native(e, &ends)) {
        normal = ClassifyOp(e->rde) == kOpNormal ||
                 (Mopcode(e->rde) >= 0x070 && Mopcode(e->rde) <= 0x07F) ||
                 (Mopcode(e->rde) >= 0x180 && Mopcode(e->rde) <= 0x18F);
        Fallback(e, !normal);
        ends = !normal;
      }
    }
    if (!ends) Exit(e, e->next);  // on to the next instruction
    if (e->selfdepth) End(e);
    if (!e->pass2) {
      e->buse[i] = e->used | e->written, e->bset[i] = e->written;
      e->bneed[i] = e->selfdepth ? e->buse[i] : e->need;
    }
  }
  End(e);  // loop
  End(e);  // out
}

// on to the translated block at guest address `pc` (a local), by a tail call, if it is live and nothing
// needs the dispatcher; else falls through. j: an i32 local to use
static void JumpTo(struct Em *e, u8 pc, u8 j) {
  struct BlockCache *bc = e->bc;
  GetAt(e, &bc->jit), Mem(e, 0x28, 2, 0), AddG(e);
  Get(e, pc), Get(e, pc), I64(e, 13), Op(e, 0x88), Op(e, 0x85);  // shr_u, xor
  Op(e, 0xa7), GetAt(e, &bc->jmask), Mem(e, 0x28, 2, 0), Op(e, 0x71);
  I32(e, sizeof(struct JitEntry)), Op(e, 0x6c), Op(e, 0x6a), Set(e, j);
  // (one test after the other: a compare and a jump each, which are never taken)
  Get(e, j), Mem(e, 0x29, 3, offsetof(struct JitEntry, pc)), Get(e, pc), Op(e, 0x51);
  IfUsual(e, 0x40);
  Get(e, j), Mem(e, 0x28, 2, offsetof(struct JitEntry, gen));
  GetAt(e, &bc->gen), Mem(e, 0x28, 2, 0), Op(e, 0x46);
  IfUsual(e, 0x40);
  Get(e, j), Mem(e, 0x28, 2, offsetof(struct JitEntry, slot)), I32(e, 0), Op(e, 0x4a);
  IfUsual(e, 0x40);
  AttnCond(e), Op(e, 0x45);
  IfUsual(e, 0x40);
  Stat(e, JS_CHAIN);
  GetAt(e, &bc->ek), Get(e, j), Mem(e, 0x28, 2, offsetof(struct JitEntry, k));
  Mem(e, 0x36, 2, 0);
  Get(e, L_M);
  Get(e, j), Mem(e, 0x28, 2, offsetof(struct JitEntry, slot));
  WB(e->c, 0x12), WUleb(e->c, F_JUMP);  // return_call e.j
  End(e), End(e), End(e), End(e);
  TakeTick(e);
}

// c: the function; hs: its entry of the branch hint section
static void TranslateRegion(struct Machine *m, struct BlockCache *bc, struct JitRegion *rg,
                            struct Wbuf *c, struct Wbuf *hs) {
  struct Wbuf body = {0}, hints = {0};
  struct Em e = {&body, &hints, m, bc};
  u32 limit, i, at, need[BLINK_REGION], use[BLINK_REGION], set[BLINK_REGION];
  e.bneed = need, e.buse = use, e.bset = set;
  e.rg = rg;
  free(rg->sites), rg->sites = 0;
  body.n = 0;
  RegionBody(&e);  // first pass: which registers it uses and writes, how many ways out
  rg->sites = (struct JitSite *)calloc(rg->nsites + 1, sizeof(struct JitSite));
  unassert(rg->sites);
  // an exit taken this often is worth translating the region again with its target
  limit = body.n * Knob(3);
  if (limit < BLINK_GROW_MIN) limit = BLINK_GROW_MIN;
  body.n = hints.n = 0;
  e.pass2 = true;
  RegionBody(&e);
  e.c = c;
  WB(c, 8);                 // locals
  WB(c, 6), WB(c, 0x7e);    // next ip, x y z va t
  WB(c, 2), WB(c, 0x7f);    // h k
  WB(c, 4), WB(c, 0x7e);    // a b c d
  WB(c, 4), WB(c, 0x7f);    // site, windows, delta
  WB(c, 3), WB(c, 0x7e);    // flag operands
  WB(c, 1), WB(c, 0x7f);    // flags
  WB(c, 16), WB(c, 0x7e);   // registers
  WB(c, 2), WB(c, 0x7f);    // base, m + base
  Rebase(&e);
  GetAt(&e, &bc->ek), Mem(&e, 0x28, 2, 0), Set(&e, L_K);
  WUleb(hs, hints.n / 5);
  for (i = 0; i < hints.n; i += 5) {
    memcpy(&at, hints.p + i, 4);
    WUleb(hs, c->n + at), WB(hs, 1), WB(hs, hints.p[i + 4]);
  }
  WBytes(c, body.p, body.n);
  GetM(&e), Get(&e, L_NIP), Mem(&e, 0x37, 3, kOffIp);
  Get(&e, L_SITE), Op(&e, 0x45);
  If(&e, 0x40), Op(&e, 0x0f), End(&e);
  // if (++site->count == limit) bc->grow = site; else return_call next(m)
  Get(&e, L_SITE), AddG(&e);
  Get(&e, L_SITE), AddG(&e), Mem(&e, 0x28, 2, offsetof(struct JitSite, count)), I32(&e, 1), Op(&e, 0x6a);
  WB(c, 0x22), WB(c, L_H);
  Mem(&e, 0x36, 2, offsetof(struct JitSite, count));
  Get(&e, L_H), I32(&e, (i32)limit), Op(&e, 0x46);
  If(&e, 0x40);
  GetAt(&e, &bc->grow), Get(&e, L_SITE), Mem(&e, 0x36, 2, 0);
  Op(&e, 0x0f);
  End(&e);
  JumpTo(&e, L_NIP, L_H);
  End(&e);  // function
  WFree(&body), WFree(&hints);
}

// ---- modules ----

static const u8 kModHead[] = {
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,  // magic, version
    // types: (i32)->(), (i32 i64 i64 i64 i32)->(), (i32 i64 i32)->i64,
    // (i32 i64 i32 i64)->()
    0x01, 0x26, 0x06,                                //
    0x60, 0x01, 0x7f, 0x00,                          //
    0x60, 0x05, 0x7f, 0x7e, 0x7e, 0x7e, 0x7f, 0x00,  //
    0x60, 0x03, 0x7f, 0x7e, 0x7f, 0x01, 0x7e,        //
    0x60, 0x04, 0x7f, 0x7e, 0x7f, 0x7e, 0x00,        //
    0x60, 0x02, 0x7f, 0x7f, 0x00,                    // (i32 i32)->()
    0x60, 0x02, 0x7e, 0x7e, 0x01, 0x7f,              // (i64 i64)->i32
    // imports: e.m shared memory (max 65536 pages); functions e.o (walijit_op),
    // e.l (JitLoad), e.s (JitStore), e.c (walijit_stash), e.f (walijit_touch);
    // e.j (m, slot): the host's one table-importing module, return_call_indirect slot
    // (modules don't import the table: V8 then keeps them all, and instantiates slowly)
    0x02, 0x2f, 0x07, 0x01, 0x65, 0x01, 0x6d, 0x02, 0x03, 0x00, 0x80, 0x80,
    0x04, 0x01, 0x65, 0x01, 0x6f, 0x00, 0x01, 0x01, 0x65, 0x01, 0x6c, 0x00,
    0x02, 0x01, 0x65, 0x01, 0x73, 0x00, 0x03, 0x01, 0x65, 0x01, 0x63, 0x00,
    0x00, 0x01, 0x65, 0x01, 0x66, 0x00, 0x02, 0x01, 0x65, 0x01, 0x6a, 0x00,
    0x04,
};

static void Section(struct Wbuf *mod, u8 id, struct Wbuf *body) {
  WB(mod, id);
  WUleb(mod, body->n);
  WBytes(mod, body->p, body->n);
  body->n = 0;
}

// after the regions, each module has: next (m), which runs the translated block at m->ip (a
// tail call through blink.wasm's table) when it is live and nothing needs the dispatcher,
// else returns; and the two window probes
static void EmitNext(struct BlockCache *bc, struct Wbuf *c) {
  struct Em e = {c, 0, 0, bc};
  enum { NX_PC = 1, NX_J = 2 };
  WB(c, 2), WB(c, 1), WB(c, 0x7e), WB(c, 1), WB(c, 0x7f);  // locals: i64 pc, i32 j
  GetM(&e), Mem(&e, 0x29, 3, kOffIp), Set(&e, NX_PC);
  JumpTo(&e, NX_PC, NX_J);
  End(&e);  // function
}
// (first byte's address, last byte's) -> host delta of their page, 0 if not in the table
static void EmitProbe(struct BlockCache *bc, struct Wbuf *c, bool write) {
  struct Em e = {c, 0, 0, bc};
  WB(c, 1), WB(c, 1), WB(c, 0x7f);  // local: i32 entry
  TlbEntry(&e, 0);
  WB(c, 0x22), WB(c, 2);
  Mem(&e, 0x29, 3, TagOff(&e, write));
  Get(&e, 1), Op(&e, 0x7d), I64(&e, -4096), Op(&e, 0x5a);  // (the last byte's page has the first's entry)
  If(&e, 0x7f);
  Get(&e, 2), Mem(&e, 0x28, 2, TlbOff(&e, offsetof(struct JitTlb, delta)));
  Else(&e);
  I32(&e, 0);
  End(&e);
  End(&e);  // function
}

static void AotCompiled(u32, int);

// compile q[0..n) as one module into the table slots slot[0..n); 0 on success
static int BuildModule(struct Machine *m, struct BlockCache *bc, struct JitRegion **q,
                       unsigned n, const i32 *slot) {
  struct Wbuf mod = {0}, sec = {0}, code = {0}, body = {0};
  static const char kHints[] = "\x19metadata.code.branch_hint";
  unsigned i, k;
  int rc;
  char name[12];
  // for finding a module that is translated wrong: BLINK_WASMJIT_MAX=N builds the first N modules of the
  // process only (later ones stay interpreted), BLINK_WASMJIT_SKIP=K leaves module K out; -L logs them
  static _Atomic(int) nmod;
  static int jmax = -2, jskip = -2;
  int k0;
  if (jmax == -2) {
    const char *v = getenv("BLINK_WASMJIT_MAX"), *w = getenv("BLINK_WASMJIT_SKIP");
    jmax = v ? atoi(v) : -1;
    jskip = w ? atoi(w) : -1;
  }
  k0 = atomic_fetch_add(&nmod, 1);
  if ((jmax >= 0 && k0 >= jmax) || k0 == jskip) return -1;
  if (jmax >= 0 || jskip >= 0) LOGF("jit module %d: %u regions, first %#" PRIx64 " (%u blocks), last %#" PRIx64, k0, n,
       q[0]->head, q[0]->nb, q[n - 1]->head);
  g_nfun = n;
  mod.n = sec.n = code.n = 0;
  WBytes(&mod, kModHead, sizeof(kModHead));
  WUleb(&sec, n + 3);  // functions, next, the probes
  for (i = 0; i <= n; ++i) WB(&sec, T_BLOCK);
  WB(&sec, T_PROBE), WB(&sec, T_PROBE);
  Section(&mod, 3, &sec);
#ifdef BLINK_JITBLOCK
  WB(&sec, 3);  // globals the host sets: base, size, table slot of its loop check (these two unused)
  for (i = 0; i < 3; ++i) WB(&sec, 0x7f), WB(&sec, 1), WB(&sec, 0x41), WB(&sec, 0), WB(&sec, 0x0b);
  Section(&mod, 6, &sec);
#endif
#ifdef BLINK_JITBLOCK
  WUleb(&sec, n + 3);
  for (i = 0; i < 3; ++i) {
    WB(&sec, 7), WBytes(&sec, "__blk_", 6), WB(&sec, "GLT"[i]), WB(&sec, 3), WB(&sec, i);
  }
#else
  WUleb(&sec, n);  // exports "0".."n-1"
#endif
  for (i = 0; i < n; ++i) {
    k = snprintf(name, sizeof(name), "%u", i);
    WUleb(&sec, k);
    WBytes(&sec, name, k);
    WB(&sec, 0);
    WUleb(&sec, F_IMPORTS + i);
  }
  Section(&mod, 7, &sec);
  WBytes(&sec, kHints, sizeof(kHints) - 1), WUleb(&sec, n);
  WUleb(&code, n + 3);
  for (i = 0; i < n + 3; ++i) {
    body.n = 0;
    if (i < n) {
      WUleb(&sec, F_IMPORTS + i);
      TranslateRegion(m, bc, q[i], &body, &sec);
    } else if (i == n) {
      EmitNext(bc, &body);
    } else {
      EmitProbe(bc, &body, i == n + 2);
    }
    WUleb(&code, body.n);
    WBytes(&code, body.p, body.n);
  }
  Section(&mod, 0, &sec);
  Section(&mod, 10, &code);
  JITSTAT(bc, JS_MODULES, 1);
  JITSTAT(bc, JS_BYTES, mod.n);
#ifdef BLINK_JITSTATS
  JitStatFlush(bc);
#endif
  AotCompiled(mod.n, 0);
  rc = WalijitCompile(mod.p, mod.n, n | kSlotList, (int)(uintptr_t)slot);
  AotCompiled(0, 1);
  WFree(&mod), WFree(&sec), WFree(&code), WFree(&body);
  return rc;
}

// everything translated is out of date (or the slots are used up): forget it all. Only the
// dispatcher comes here, so no generated code is running.
static void DropRegions(struct Machine *m, struct BlockCache *bc) {
  unsigned i;
  for (i = 0; i < bc->nqueue; ++i) bc->queue[i]->queued = false, bc->queue[i]->pc = -1;
  bc->nqueue = 0;
  bc->ngrown = 0;
  bc->njit = 0;
  while (bc->regions) FreeRegion(bc, bc->regions);
  bc->slotused = 0;
  bc->nfree = 0;
  bc->grow = 0;
  bc->rgen = bc->gen;
  m->xedd = (struct XedDecodedInst *)m->opcache->icache;
}

// one region goes: nothing leads to it any more, and its slot is free
static void DropRegion(struct BlockCache *bc, struct JitRegion *rg) {
  unsigned i;
  i32 *p;
  struct JitEntry *j;
  for (i = 0; i < rg->nb; ++i) {
    j = JitEntryFor(bc, rg->pc[i]);
    if (j->rg != rg || j->queued) continue;
    if (j->pc == rg->pc[i] && j->slot > 0 && j->gen == bc->gen) --bc->njit;
    j->pc = -1;
    j->slot = 0;
    j->rg = 0;
  }
  if (bc->nfree == bc->capfree &&
      (p = (i32 *)realloc(bc->freeslots, (bc->capfree * 2 + 64) * sizeof(*p)))) {
    bc->freeslots = p;
    bc->capfree = bc->capfree * 2 + 64;
  }
  if (bc->nfree < bc->capfree) bc->freeslots[bc->nfree++] = rg->slot;
  FreeRegion(bc, rg);
}

// code was written since this thread last looked (JitCodeWritten). Only the dispatcher comes
// here, so no generated code is running.
dontinline void JitCodeChanged(struct Machine *m, struct BlockCache *bc, bool all) {
  static _Atomic(unsigned) looks, drops, alls;
  struct Written w;
  struct JitRegion *rg, *next;
  struct JitEntry *j;
  struct Block *b;
  unsigned i, n, e, dropped = 0;
  e = atomic_load_explicit(&g_jitepoch, memory_order_acquire);
  w.n = w.mask = 0;
  w.all = all;
  if (!all && e - bc->epoch < kWritten) {
    for (i = bc->epoch; i != e; ++i) {
      n = atomic_load_explicit(g_written + i % kWritten, memory_order_relaxed);
      if (!(bc->has[n / 64] >> (n & 63) & 1)) continue;  // none of this thread's code
      w.h[w.n++] = n;
      w.mask |= 1ull << (w.h[w.n - 1] & 63);
    }
  }
  if (atomic_load(&g_jitepoch) - bc->epoch >= kWritten) w.all = true;  // too far behind
  if (w.all) w.n = 0, w.mask = -1, atomic_fetch_add(&alls, 1);
  bc->epoch = e;
  if (!w.all && !w.n) return;
  for (i = 0, b = bc->b; i <= bc->bmask; ++i, ++b) {
    if (b->gen == bc->gen && b->pc != (u64)-1 &&
        (InWritten(&w, b->pc) || ((b->pc & 4095) + 15 > 4096 && InWritten(&w, b->pc + 14)))) {
      b->pc = -1;
    }
  }
  if (bc->rgen == bc->gen) {
    for (rg = bc->regions; rg; rg = rg->next) {
      if (rg->pages & w.mask) break;
    }
    if (rg) {
      for (n = i = 0; i < bc->nqueue; ++i) {
        j = bc->queue[i];
        if (RegionChanged(m, j->rg, &w)) {
          FreeRegion(bc, j->rg);
          j->queued = false, j->pc = -1, j->slot = 0, j->rg = 0;
          ++dropped;
        } else {
          bc->queue[n++] = j;
        }
      }
      bc->nqueue = n;
      for (n = i = 0; i < bc->ngrown; ++i) {
        rg = bc->grown[i];
        if (RegionChanged(m, rg, &w) || RegionChanged(m, rg->old, &w)) {
          rg->old->neu = 0;
          FreeRegion(bc, rg);
          ++dropped;
        } else {
          bc->grown[n++] = rg;
        }
      }
      bc->ngrown = n;
      for (rg = bc->regions; rg; rg = next) {
        next = rg->next;
        if (rg->slot && RegionChanged(m, rg, &w)) {
          DropRegion(bc, rg);
          ++dropped;
        }
      }
      if (dropped) m->xedd = (struct XedDecodedInst *)m->opcache->icache;  // (it may point into one)
    }
  }
  n = atomic_fetch_add(&looks, 1) + 1;
  atomic_fetch_add(&drops, dropped);
  if (!(n & (n - 1))) {
    LOGF("code written: looked %u times, %u translations dropped, everything looked at %u times", n,
         atomic_load(&drops), atomic_load(&alls));
  }
}

// room for n (at most BLINK_JIT_CHUNK) slots after the ones used
static bool EnsureSlots(struct BlockCache *bc, unsigned n) {
  unsigned c = (bc->slotused + n - 1) / BLINK_JIT_CHUNK;  // (n slots cross into one chunk at most)
  if (bc->slots[c]) return true;
  if (getenv("BLINK_NOWASMJIT")) {  // interpret only (for comparisons)
    g_jitoff = true;
    return false;
  }
  if ((bc->slots[c] = WalijitReserve(BLINK_JIT_CHUNK)) <= 0) {
    bc->slots[c] = 0;
    g_jitoff = true;
    return false;
  }
  return true;
}

static bool IsLive(struct BlockCache *bc, struct JitEntry *j, u64 pc) {
  return j->pc == pc && j->slot > 0 && j->gen == bc->gen;
}

// the region is callable in table slot `slot`: its blocks' entries lead to it, unless they
// already lead to another region (old: the one it replaces)
static void Enter(struct BlockCache *bc, struct JitRegion *rg, int slot, struct JitRegion *old) {
  unsigned i;
  struct JitEntry *j;
  rg->slot = slot;
  for (i = 0; i < rg->nb; ++i) {
    j = JitEntryFor(bc, rg->pc[i]);
    if (j->queued) continue;
    if (j->gen == bc->gen && j->slot > 0 && j->rg != old && rg->pc[i] != rg->head) continue;
    if (j->gen == bc->gen && j->slot > 0 && j->rg != old && old) continue;
    if (!IsLive(bc, j, j->pc)) ++bc->njit;
    j->pc = rg->pc[i];
    j->gen = bc->gen;
    j->slot = slot;
    j->k = i;
    j->rg = rg;
  }
}

// BLINK_WASMJIT_NOPC=lo-hi,pc,...: regions entered at these guest pcs (hex; lo-hi is lo <= pc < hi)
// stay interpreted
static bool IsNoPc(u64 pc) {
  static u64 lo[64], hi[64];
  static int nno = -1;
  int i;
  if (nno < 0) {
    const char *v = getenv("BLINK_WASMJIT_NOPC");
    char *e;
    nno = 0;
    while (v && *v && nno < 64) {
      lo[nno] = strtoull(v, &e, 16);
      if (e == v) break;
      hi[nno] = lo[nno] + 1;
      if (*e == '-') {
        v = e + 1;
        hi[nno] = strtoull(v, &e, 16);
      }
      ++nno;
      v = *e == ',' ? e + 1 : e;
    }
  }
  for (i = 0; i < nno; ++i)
    if (lo[i] <= pc && pc < hi[i]) return true;
  return false;
}

void JitFlushQueue(struct Machine *m, struct BlockCache *bc) {
  unsigned i, n, fresh, nf, s;
  int rc;
  struct JitEntry *j;
  i32 slot[2 * BLINK_JIT_BATCH];
  struct JitRegion *old, *q[2 * BLINK_JIT_BATCH];
  if (bc->rgen != bc->gen) DropRegions(m, bc);
  for (n = i = 0; i < bc->nqueue; ++i) {
    j = bc->queue[i];
    j->queued = false;
    j->pc = -1;  // Enter sets it
    j->slot = 0;
    if (IsNoPc(j->rg->head)) {
      FreeRegion(bc, j->rg);
    } else {
      q[n++] = j->rg;
    }
    j->rg = 0;
  }
  bc->nqueue = 0;
  fresh = n;
  for (i = 0; i < bc->ngrown; ++i) q[n++] = bc->grown[i];
  bc->ngrown = 0;
  if (!n) return;
  nf = MIN(bc->nfree, fresh);  // so many of them in slots of dropped regions
  if (bc->slotused + fresh - nf <= BLINK_JIT_SLOTS && fresh > nf && !EnsureSlots(bc, fresh - nf)) {
    for (i = 0; i < n; ++i) {
      if (q[i]->old) q[i]->old->neu = 0;
      FreeRegion(bc, q[i]);
    }
    return;
  }
  if (bc->slotused + fresh - nf > BLINK_JIT_SLOTS) {
    ++bc->gen;
    DropRegions(m, bc);
    return;
  }
  for (i = 0; i < n; ++i) {
    s = bc->slotused + i - nf;
    slot[i] = i < nf      ? bc->freeslots[bc->nfree - 1 - i]
              : i < fresh ? bc->slots[s / BLINK_JIT_CHUNK] + (i32)(s % BLINK_JIT_CHUNK) : q[i]->old->slot;
  }
  rc = BuildModule(m, bc, q, n, slot);
  m->xedd = (struct XedDecodedInst *)m->opcache->icache;  // (it may point into a region that goes)
  for (i = 0; i < n; ++i) {
    old = q[i]->old;
    q[i]->old = 0;
    if (old) old->neu = 0;
    if (!rc) {
      Enter(bc, q[i], slot[i], old);
      FreeRegion(bc, old);
    } else {
      FreeRegion(bc, q[i]);
    }
  }
  if (!rc) {
    bc->slotused += fresh - nf;
    bc->nfree -= nf;
  } else if (++bc->fails >= 3) {
    g_jitoff = true;
  }
}

struct JitEntry *JitEntryFor(struct BlockCache *bc, u64 pc) {
  return bc->jit + ((pc ^ (pc >> 13)) & bc->jmask);
}

u16 *JitHeatFor(struct BlockCache *bc, u64 pc) {
  return bc->heat + ((pc ^ (pc >> 13)) & (BLINK_JIT_ENTRIES - 1));
}

bool NewJitTable(struct BlockCache *bc) {
  bc->jmask = (getenv("BLINK_AOT") ? BLINK_JIT_ENTRIES : BLINK_JIT_ENTRIES0) - 1;
  return !!(bc->jit = (struct JitEntry *)calloc(bc->jmask + 1, sizeof(struct JitEntry)));
}

// a thread's table grows with what it has translated: most threads translate little. Only the
// dispatcher comes here and nothing is queued, so no one holds an entry.
static void GrowJitTable(struct BlockCache *bc) {
  unsigned i;
  u32 mask = bc->jmask * 4 + 3;
  struct JitEntry *j, *old = bc->jit, *neu;
  if (bc->njit * 2 <= bc->jmask || mask >= BLINK_JIT_ENTRIES) return;
  if (!(neu = (struct JitEntry *)calloc(mask + 1, sizeof(*neu)))) return;
  bc->jit = neu;
  bc->njit = 0;
  for (i = 0; i <= bc->jmask; ++i) {
    if (!IsLive(bc, old + i, old[i].pc)) continue;
    j = neu + ((old[i].pc ^ (old[i].pc >> 13)) & mask);
    *j = old[i];  // (they were apart in the smaller table, so they are in this one)
    ++bc->njit;
  }
  bc->jmask = mask;
  free(old);
}

int JitHot(void) {
  static int hot = -1;  // BLINK_WASMJIT_HOT=N: runs through the interpreter before a block is queued
  if (hot < 0) hot = getenv("BLINK_WASMJIT_HOT") ? atoi(getenv("BLINK_WASMJIT_HOT")) : BLINK_JIT_HOT;
  if (hot < 1) hot = 1;
  if (hot > 65535) hot = 65535;
  return hot;
}

// decode the block at pc for a region; false if it can't be part of one
static bool TakeBlock(struct Machine *m, struct BlockCache *bc, u64 pc, u64 page, struct SrcBlock *b) {
  if ((pc ^ page) & -4096) {  // another page: only if mapped executable now
    u64 pte = FindPageTableEntry(m, pc & -4096);
    if ((pte & (PAGE_V | PAGE_U | PAGE_XD)) != (PAGE_V | PAGE_U)) return false;
  }
  return JitDecodeBlock(m, b, pc, true);
}

// add to s[0..nb) up to `more` blocks reached from s[from..), breadth first, that have been
// run often enough to be worth it (or are translated elsewhere, if `copies`)
static unsigned AddWarm(struct Machine *m, struct BlockCache *bc, struct Src *s, unsigned nb,
                        unsigned from, unsigned more, bool copies, struct SrcBlock *tmp,
                        unsigned ntmp) {
  u64 out[BLINK_BLOCK_INSNS + 2], last;
  unsigned q, k, n, total = 0;
  struct JitEntry *j;
  struct SrcBlock *b;
  for (q = 0; q < nb; ++q) total += s[q].n;
  for (q = from; q < nb; ++q) {
    n = Successors(s + q, out, &last);
    for (k = 0; k < n && more && nb < (unsigned)Knob(0); ++k) {
      if (SrcIndex(s, nb, out[k]) >= 0) continue;
      j = JitEntryFor(bc, out[k]);
      if (IsLive(bc, j, out[k])) {
        if (!copies) continue;
      } else if (*JitHeatFor(bc, out[k]) < (JitHot() + 3) / 4) {
        continue;
      }
      b = tmp + ntmp;
      if (!TakeBlock(m, bc, out[k], s[q].pc, b)) continue;
      if (total + b->n > (unsigned)Knob(1)) return nb;
      total += b->n;
      s[nb].pc = b->pc, s[nb].ins = b->i, s[nb].n = b->n;
      ++nb, ++ntmp, --more;
    }
  }
  return nb;
}

static _Thread_local struct SrcBlock g_tmp[BLINK_REGION_FIRST];  // blocks decoded for a region

void JitQueue(struct Machine *m, struct BlockCache *bc, struct Block *b) {
  struct SrcBlock *tmp = g_tmp;
  struct Src s[BLINK_REGION_FIRST];
  unsigned nb;
  struct JitRegion *rg;
  struct JitEntry *j;
  if (bc->rgen != bc->gen) DropRegions(m, bc);
  if (bc->njit * 2 > bc->jmask && bc->jmask + 1 < BLINK_JIT_ENTRIES) {
    JitFlushQueue(m, bc);
    GrowJitTable(bc);
  }
  j = JitEntryFor(bc, b->pc);
  if (j->queued) JitFlushQueue(m, bc);  // the entry is wanted for another block
  if (!JitDecodeBlock(m, tmp, b->pc, false)) {  // it has a system call
    b->jit = -1;
    return;
  }
  s[0].pc = b->pc, s[0].ins = tmp->i, s[0].n = tmp->n;
  nb = AddWarm(m, bc, s, 1, 0, BLINK_REGION_FIRST - 1, false, tmp, 1);
  if (!(rg = MakeRegion(bc, s, nb, 0, 0))) return;
  j->rg = rg;
  j->pc = b->pc;
  j->gen = bc->gen;
  j->slot = 0;
  j->queued = true;
  b->jit = 1;
  bc->queue[bc->nqueue++] = j;
  if (bc->nqueue == BLINK_JIT_BATCH) JitFlushQueue(m, bc);
}

// generated code took one of its exits (bc->grow) for the limit-th time and m->ip is where it
// goes: translate the region again with a copy of the block there, and of a few warm ones
// after it. The block's own region stays as it is.
void JitGrow(struct Machine *m, struct BlockCache *bc) {
  struct SrcBlock *tmp = g_tmp;
  static _Thread_local struct Src s[BLINK_REGION];
  struct JitDyn dyn[BLINK_REGION_DYN];
  struct JitSite *site = bc->grow;
  struct JitRegion *rg, *old;
  unsigned i, nb, ndyn, here = 0;
  u64 pc = m->ip, from;
  static int nogrow = -1;  // BLINK_WASMJIT_NOGROW: regions stay as first translated
  bc->grow = 0;
  if (nogrow < 0) nogrow = !!getenv("BLINK_WASMJIT_NOGROW");
  if (nogrow || !site || bc->rgen != bc->gen) return;
  old = site->rg;
  unassert(old->magic == kJitRegionLive);
  if (old->neu) {  // grown already, and that is still waiting to be compiled: it is wanted
    JitFlushQueue(m, bc);
    return;
  }
  from = site->from;
  nb = old->nb, ndyn = old->ndyn;
  for (i = 0; i < nb; ++i) {
    s[i].pc = old->pc[i];
    s[i].ins = old->ins + old->start[i];
    s[i].n = old->start[i + 1] - old->start[i];
  }
  for (i = 0; i < nb; ++i) {  // the first block stays the first
    if (s[i].pc == old->head) {
      struct Src t = s[0];
      s[0] = s[i], s[i] = t;
      break;
    }
  }
  memcpy(dyn, old->dyn, ndyn * sizeof(*dyn));
  if (from) {
    for (i = 0; i < ndyn; ++i) here += dyn[i].from == from;
    if (here < (unsigned)Knob(2) && ndyn < BLINK_REGION_DYN) {
      dyn[ndyn].from = from, dyn[ndyn].to = pc, ++ndyn;
    } else if (SrcIndex(s, nb, pc) >= 0) {
      return;
    }
  }
  if (SrcIndex(s, nb, pc) < 0) {
    if (nb >= (unsigned)Knob(0) || old->start[nb] + BLINK_BLOCK_INSNS > (unsigned)Knob(1)) return;
    if (!TakeBlock(m, bc, pc, s[0].pc, tmp)) return;
    s[nb].pc = pc, s[nb].ins = tmp[0].i, s[nb].n = tmp[0].n;
    ++nb;
    nb = AddWarm(m, bc, s, nb, nb - 1, BLINK_GROW_MORE, true, tmp, 1);
  } else if (!from) {
    return;
  }
  if (!(rg = MakeRegion(bc, s, nb, dyn, ndyn))) return;
  // Not compiled at once: a module costs the host a few hundred KB whatever is in it, so it
  // shares one with the next regions. Its old region runs on; if it takes the same exit as
  // often again (or another one often), it is compiled then.
  rg->old = old;
  old->neu = rg;
  site->count = 0;
  bc->grown[bc->ngrown++] = rg;
  JITSTAT(bc, JS_GROWN, 1);
  if (bc->ngrown == BLINK_JIT_BATCH) JitFlushQueue(m, bc);
}

// ---- memory slow path (called from generated code) ----

static void JitTlbFill(struct Machine *m, i64 va, bool write) {
  u8 *h;
  i64 page = va & -4096;
  struct JitTlb *t;
  struct BlockCache *bc = m->bcache;
  static int notlb = -1;  // BLINK_WASMJIT_NOTLB: generated code takes the slow path for every access
  if (notlb < 0) notlb = !!getenv("BLINK_WASMJIT_NOTLB");
  if (!bc || notlb) return;
  m->opcache->wlen = kNoWrite;
  if (!(h = LookupAddress2(m, page, PAGE_U | (write ? PAGE_RW : 0),
                           PAGE_U | (write ? PAGE_RW : 0)))) {
    return;
  }
  t = bc->tlb + JitTlbIndex(page);
#ifdef BLINK_JITSTATS
  if ((write ? t->wtag : t->rtag) == page - 1) JITSTAT(bc, JS_XCALL, 1);
  else if (t->rtag != NoTag(JitTlbIndex(page)) && t->rtag != page - 1) JITSTAT(bc, JS_XLINK, 1);
  else JITSTAT(bc, JS_TLB, 1);
#endif
  if (t->rtag != page - 1) t->wtag = NoTag(JitTlbIndex(page));
  t->rtag = page - 1;
  if (t->delta != (u32)(uintptr_t)h - (u32)page) t->wtag = NoTag(JitTlbIndex(page));  // the page has moved
  t->delta = (u32)(uintptr_t)h - (u32)page;
  // stores into executable pages keep taking the slow path, so JitCodeWritten sees them
  if (write && (FindPageTableEntry(m, page) & PAGE_XD) &&
      t->rtag == page - 1) {  // (else that lookup dropped the table: the page may have moved)
    t->wtag = page - 1;
  }
}

__attribute__((export_name("walijit_load"))) u64 JitLoad(struct Machine *m, i64 va,
                                                          u32 lg) {
  u8 b[8], *p;
  u64 x;
  u32 live;
  if ((live = LiveHit(m, va, 1u << lg, 0))) {
    x = 0;
    LiveIn(&x, live, 1u << lg);
    m->oplen = 0;
    return x;
  }
  p = Load(m, va, 1u << lg, b);
  switch (lg) {
    case 0:
      x = Read8(p);
      break;
    case 1:
      x = Read16(p);
      break;
    case 2:
      x = Read32(p);
      break;
    default:
      x = Read64(p);
      break;
  }
  m->oplen = 0;
  JitTlbFill(m, va, false);
  return x;
}

__attribute__((export_name("walijit_store"))) void JitStore(struct Machine *m, i64 va,
                                                            u32 lg, u64 x) {
  u8 b[8], *q;
  void *p[2];
  u32 live;
  if ((live = LiveHit(m, va, 1u << lg, PAGE_RW))) {
    LiveOut(m, live, &x, 1u << lg);
    m->oplen = 0;
    return;
  }
  q = BeginStore(m, va, 1u << lg, p, b);
  switch (lg) {
    case 0:
      Write8(q, x);
      break;
    case 1:
      Write16(q, x);
      break;
    case 2:
      Write32(q, x);
      break;
    default:
      Write64(q, x);
      break;
  }
  EndStore(m, va, 1u << lg, p, b);
  m->oplen = 0;
  JitTlbFill(m, va, true);
}

// generated code's guarded paths (SSE...) fall back to the handler on a page-table
// miss; this refills the page table afterwards so the next run takes the fast path
__attribute__((export_name("walijit_touch"))) u64 WalijitTouch(struct Machine *m,
                                                                i64 va, u32 write) {
  JitTlbFill(m, va, write);
  return 0;
}

void JitResetTlb(struct BlockCache *bc) {
  unsigned i;
  for (i = 0; i < BLINK_JIT_TLB; ++i) {
    bc->tlb[i].rtag = bc->tlb[i].wtag = NoTag(i);
  }
}

// fork child: a new wasm instance, whose table has none of the generated functions
void ForgetWasmJit(struct Machine *m) {
  unsigned i;
  struct BlockCache *bc;
  // (another thread of the parent's may have held it)
  unassert(!pthread_mutex_init(&g_wbufs_lock, 0));
  if (!(bc = m->bcache)) return;
  ++bc->gen;
  DropRegions(m, bc);
  memset(bc->slots, 0, sizeof(bc->slots));
  memset(bc->jit, 0, (bc->jmask + 1) * sizeof(*bc->jit));
  for (i = 0; i <= bc->bmask; ++i) {
    bc->b[i].jit = 0;
  }
  JitResetTlb(bc);
}

void FreeWasmJit(struct Machine *m) {  // the thread ends
  unsigned i;
  if (!m->bcache) return;
  while (m->bcache->regions) FreeRegion(m->bcache, m->bcache->regions);
  free(m->bcache->jit);
  m->bcache->jit = 0;
  free(m->bcache->freeslots);
  m->bcache->freeslots = 0;
  if (m != g_machine) return;  // (the decoding buffers are this thread's own)
  for (i = 0; i < BLINK_REGION_FIRST; ++i) free(g_tmp[i].i);
  memset(g_tmp, 0, sizeof(g_tmp));
}


// ---- experiment (sw-aot), not for release: BLINK_AOTREC=file: at exit, write the regions this process
// ended up with and every other block it ran, grouped. BLINK_AOT=file: the first time one of them is
// reached, translate all of them that are mapped by then. BLINK_AOTCLK=1: the guest's clocks don't see
// that time; 2: nor the translator's, but they do see the host's compile. BLINK_AOTWHAT: 1 hot, 2 cold.

#include <time.h>
struct AotRec {
  u32 kind, nb, ndyn;
  const u8 *at;
  u32 name;  // of the file its first block is in
  const u32 *names;  // its list's: index -> g_aot.name
};
struct AotName {
  char *path;
  bool known;
  i64 delta;  // address - file offset
};
static struct {
  struct AotName *name;
  u32 nname;
  u64 pages[65536];
  int mode;  // 0 not looked yet, 1 off, 2 record, 4 replay
  struct Machine *m;
  u64 *set;  // pc | 1ull << 63: dealt with
  u32 mask, n, nrec, nblocks, nregs, nmods, later;
  struct AotRec *rec;
  i64 ns, cns;
  int clk, what, batch, coldnb;
  u64 bytes, x86;
} g_aot;
#define AOT_HI (1ull << 63)

static i64 AotNow(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000000000ll + ts.tv_nsec;
}
static void AotCompiled(u32 n, int after) {
  static i64 t;
  if (g_aot.mode != 4) return;
  if (after) g_aot.cns += AotNow() - t;
  else t = AotNow(), g_aot.bytes += n;
}
static u64 *AotFind(u64 pc) {  // its place, or an empty one
  u32 i = (u32)((pc * 0x9E3779B97F4A7C15ull) >> 40);
  while (g_aot.set[i & g_aot.mask] && (g_aot.set[i & g_aot.mask] & ~AOT_HI) != pc) ++i;
  return g_aot.set + (i & g_aot.mask);
}
static int AotKnob(const char *s, int d) {
  return getenv(s) ? atoi(getenv(s)) : d;
}
static void AotInit(struct Machine *m) {
  FILE *f;
  u8 *p, *e;
  long z;
  u32 h[3], i, cap = 0;
  const char *s;
  g_aot.mode = 1;
  g_aot.m = m;
  g_aot.clk = AotKnob("BLINK_AOTCLK", 0), g_aot.what = AotKnob("BLINK_AOTWHAT", 3);
  g_aot.batch = MIN(1024, AotKnob("BLINK_AOTBATCH", 256)), g_aot.coldnb = AotKnob("BLINK_AOTCOLDNB", 64);
  if (!getenv("BLINK_AOT") && !getenv("BLINK_AOTREC")) return;
  g_aot.mask = (1 << 21) - 1;
  g_aot.set = (u64 *)calloc(g_aot.mask + 1, 8);
  if (!g_aot.set) return;
  if (!(s = getenv("BLINK_AOT"))) {
    g_aot.mode = 2;
    return;
  }
  i64 t0 = AotNow();
  char *list = strdup(s), *path, *sp = 0;
  for (path = strtok_r(list, ":", &sp); path; path = strtok_r(0, ":", &sp)) {
    u32 *names, k, nn;
    if (!(f = fopen(path, "rb"))) continue;
    fseek(f, 0, SEEK_END), z = ftell(f), fseek(f, 0, SEEK_SET);
    p = (u8 *)malloc(z);
    z = fread(p, 1, z, f);
    fclose(f);
    e = p + z;
    nn = Read32(p), p += 4;
    names = (u32 *)malloc(nn * 4);
    for (k = 0; k < nn; ++k, p += 4 + Read32(p)) {
      u32 len = Read32(p);
      for (i = 0; i < g_aot.nname; ++i) {
        if (strlen(g_aot.name[i].path) == len && !memcmp(g_aot.name[i].path, p + 4, len)) break;
      }
      if (i == g_aot.nname) {
        g_aot.name = (struct AotName *)realloc(g_aot.name, (i + 1) * sizeof(*g_aot.name));
        memset(g_aot.name + i, 0, sizeof(*g_aot.name));
        g_aot.name[i].path = strndup((char *)p + 4, len);
        ++g_aot.nname;
      }
      names[k] = i;
    }
    while (p + 12 <= e) {
      memcpy(h, p, 12), p += 12;
      if (g_aot.nrec == cap) {
        cap = cap ? cap * 2 : 4096;
        g_aot.rec = (struct AotRec *)realloc(g_aot.rec, cap * sizeof(*g_aot.rec));
      }
      if (g_aot.what >> !h[0] & 1) {
        struct AotRec *r = g_aot.rec + g_aot.nrec++;
        r->kind = h[0], r->nb = h[1], r->ndyn = h[2], r->at = p, r->names = names;
        r->name = names[Read64(p) >> 40 & 0xffff];
      }
      p += h[1] * 8 + h[2] * 16;
    }
  }
  g_aot.mode = 4;
  g_aot.ns += AotNow() - t0;
}

void AotSeen(struct Machine *m, u64 pc) {
  u64 *p;
  if (!g_aot.mode) AotInit(m);
  if (g_aot.mode != 2 || m != g_aot.m) return;
  p = AotFind(pc);
  if (!*p && g_aot.n < g_aot.mask / 2) *p = pc, ++g_aot.n;
}

i64 AotSkew(void) {
  return g_aot.clk == 1 ? g_aot.ns : g_aot.clk == 2 ? g_aot.ns - g_aot.cns : 0;
}

static struct SrcBlock g_atmp[BLINK_REGION];
static u64 AotAt(struct AotRec *, u64);

static void AotFlush(struct Machine *m, struct BlockCache *bc, struct JitRegion **q, struct AotRec **r,
                     unsigned n) {
  static i32 slot[1024];
  unsigned i, k;
  struct JitEntry *j;
  i64 t;
  if (!n) return;
  if (bc->slotused + n > BLINK_JIT_SLOTS || !EnsureSlots(bc, n)) {
    for (i = 0; i < n; ++i) FreeRegion(bc, q[i]);
    return;
  }
  for (i = 0; i < n; ++i) {
    k = bc->slotused + i;
    slot[i] = bc->slots[k / BLINK_JIT_CHUNK] + (i32)(k % BLINK_JIT_CHUNK);
  }
  if (BuildModule(m, bc, q, n, slot)) {
    LOGF("aot module failed");
    for (i = 0; i < n; ++i) FreeRegion(bc, q[i]);
    return;
  }
  ++g_aot.nmods;
  bc->slotused += n;
  for (i = 0; i < n; ++i) {
    struct JitRegion *rg = q[i];
    rg->slot = slot[i];
    for (k = 0; k < rg->nb; ++k) {
      j = JitEntryFor(bc, rg->pc[k]);
      if (j->queued) continue;
      if (IsLive(bc, j, rg->pc[k])) {  // in another region too: which one it led to was written down
        unsigned a;
        for (a = 0; a < r[i]->nb; ++a) {
          u64 ref = Read64(r[i]->at + a * 8);
          if (ref & AOT_HI && AotAt(r[i], ref) == rg->pc[k]) break;
        }
        if (a == r[i]->nb) continue;
      } else if (IsLive(bc, j, j->pc)) {
        ++g_aot.later;  // (two blocks want this entry)
        if (!r[i]->kind) continue;
      } else {
        ++bc->njit;
      }
      j->pc = rg->pc[k], j->gen = bc->gen, j->slot = slot[i], j->k = k, j->rg = rg;
    }
  }
}

// a list's reference -> address, 0 if its file isn't mapped
static u64 AotAt(struct AotRec *r, u64 ref) {
  struct AotName *n = g_aot.name + r->names[ref >> 40 & 0xffff];
  return n->known ? (ref & 0xffffffffffull) + n->delta : 0;
}
static bool AotMapped(struct Machine *m, u64 pc) {
  return (FindPageTableEntry(m, pc & -4096) & (PAGE_V | PAGE_U | PAGE_XD)) == (PAGE_V | PAGE_U);
}

dontinline static void AotBuild(struct Machine *m, struct BlockCache *bc, u32 name) {
  static struct Src s[BLINK_REGION];
  static struct JitRegion *q[1024];
  static struct AotRec *qr[1024];
  struct JitDyn dyn[BLINK_REGION_DYN];
  struct AotRec *r;
  unsigned i, k, nb, nd, n = 0;
  u64 x, head;
  JitFlushQueue(m, bc);
  if (bc->rgen != bc->gen) DropRegions(m, bc);
  for (i = 0; i < g_aot.nrec; ++i) {
    r = g_aot.rec + i;
    if (r->name != name) continue;
    head = AotAt(r, Read64(r->at));
    if (IsLive(bc, JitEntryFor(bc, head), head)) continue;  // another list had it
    for (nb = k = 0; k < r->nb; ++k) {
      if (!(x = AotAt(r, Read64(r->at + k * 8)))) continue;
      if (!AotMapped(m, x) || !JitDecodeBlock(m, g_atmp + nb, x, true)) {
        if (!k) break;
        continue;
      }
      s[nb].pc = x, s[nb].ins = g_atmp[nb].i, s[nb].n = g_atmp[nb].n;
      ++nb;
    }
    if (!nb) continue;
    for (nd = k = 0; k < r->ndyn; ++k) {
      dyn[nd].from = AotAt(r, Read64(r->at + r->nb * 8 + k * 16));
      dyn[nd].to = AotAt(r, Read64(r->at + r->nb * 8 + k * 16 + 8));
      if (dyn[nd].from && dyn[nd].to && SrcIndex(s, nb, dyn[nd].to) >= 0) ++nd;
    }
    if (!(q[n] = MakeRegion(bc, s, nb, dyn, nd))) continue;
    for (k = 0; k < nb; ++k) g_aot.x86 += s[k].n;
    g_aot.nblocks += nb, ++g_aot.nregs;
    qr[n++] = r;
    if (n == (unsigned)g_aot.batch) AotFlush(m, bc, q, qr, n), n = 0;
  }
  AotFlush(m, bc, q, qr, n);
  m->xedd = (struct XedDecodedInst *)m->opcache->icache;
}

bool AotMiss(struct Machine *m, struct BlockCache *bc, u64 pc) {
  u32 i;
  u64 page = pc >> 12;
  struct FileMap *fm;
  if (!g_aot.mode) AotInit(m);
  if (g_aot.mode != 4 || m != g_aot.m || m->system->isfork) return false;
  for (i = page * 0x9E3779B1u >> 16; g_aot.pages[i & 65535]; ++i) {
    if (g_aot.pages[i & 65535] == page) return false;
  }
  g_aot.pages[i & 65535] = page;
  i64 t0 = AotNow();
  if ((fm = GetFileMap(m->system, pc)) && fm->offset >= 0) {
    for (i = 0; i < g_aot.nname; ++i) {
      if (g_aot.name[i].known || strcmp(g_aot.name[i].path, fm->path)) continue;
      g_aot.name[i].known = true, g_aot.name[i].delta = fm->virt - fm->offset;
      AotBuild(m, bc, i);
      break;
    }
  }
  g_aot.ns += AotNow() - t0;
  return IsLive(bc, JitEntryFor(bc, pc), pc);
}

// address -> reference; its file's name goes into g_aot.name
static bool AotRef(struct Machine *m, u64 x, u64 *ref) {
  u32 i;
  static struct FileMap *fm;
  if (!fm || x < (u64)fm->virt || x >= (u64)(fm->virt + fm->size) || GetFileMap(m->system, x) != fm)
    fm = GetFileMap(m->system, x);
  if (!fm || fm->offset < 0) return false;
  for (i = 0; i < g_aot.nname; ++i) {
    if (!strcmp(g_aot.name[i].path, fm->path)) break;
  }
  if (i == g_aot.nname) {
    g_aot.name = (struct AotName *)realloc(g_aot.name, (i + 1) * sizeof(*g_aot.name));
    g_aot.name[i].path = fm->path;
    ++g_aot.nname;
  }
  *ref = (u64)i << 40 | (x - fm->virt + fm->offset);
  return true;
}
static void AotPut(FILE *f, struct Machine *m, u32 kind, const u64 *pc, u32 nb, const struct JitDyn *d, u32 nd) {
  u32 i, n, h[3];
  u64 o[BLINK_REGION], y[BLINK_REGION_DYN * 2];
  for (n = i = 0; i < nb; ++i) {
    if (AotRef(m, pc[i] & ~AOT_HI, o + n)) o[n++] |= pc[i] & AOT_HI;
    else if (!i) return;
  }
  for (h[2] = i = 0; i < nd; ++i) {
    if (AotRef(m, d[i].from, y + h[2] * 2) && AotRef(m, d[i].to, y + h[2] * 2 + 1)) ++h[2];
  }
  h[0] = kind, h[1] = n;
  fwrite(h, 1, 12, f), fwrite(o, 8, n, f), fwrite(y, 16, h[2], f);
}

static int AotCmp(const void *a, const void *b) {
  u64 x = *(const u64 *)a, y = *(const u64 *)b;
  return x < y ? -1 : x > y;
}

void AotExit(struct Machine *m) {
  FILE *f;
  u32 i, k, n, nr = 0, nc = 0, cb = 0;
  u64 *v, x, out[BLINK_BLOCK_INSNS + 2], last;
  struct BlockCache *bc = m->bcache;
  struct JitRegion *rg;
  static struct Src s[BLINK_REGION];
  if (m != g_aot.m || !bc || m->system->isfork) return;
  if (g_aot.mode == 4) {
    fprintf(stderr, "aot: %u regions %u blocks %u instructions in %u modules, %.1f MB wasm, %u entries wanted twice; "
            "ms: all %d, host's compile %d\n", g_aot.nregs, g_aot.nblocks, (u32)g_aot.x86, g_aot.nmods,
            g_aot.bytes / 1e6, g_aot.later, (int)(g_aot.ns / 1000000), (int)(g_aot.cns / 1000000));
    return;
  }
  if (g_aot.mode != 2 || !(f = fopen(getenv("BLINK_AOTREC"), "wb"))) return;
  for (struct Dll *e = dll_first(m->system->filemaps); e; e = dll_next(m->system->filemaps, e)) {
    struct FileMap *fm = FILEMAP_CONTAINER(e);
    for (i = 0; i < g_aot.nname && strcmp(g_aot.name[i].path, fm->path); ++i) {
    }
    if (i < g_aot.nname) continue;
    g_aot.name = (struct AotName *)realloc(g_aot.name, (i + 1) * sizeof(*g_aot.name));
    g_aot.name[g_aot.nname++].path = fm->path;
  }
  fwrite(&g_aot.nname, 1, 4, f);
  for (i = 0; i < g_aot.nname; ++i) {
    k = strlen(g_aot.name[i].path);
    fwrite(&k, 1, 4, f), fwrite(g_aot.name[i].path, 1, k, f);
  }
  n = g_aot.n;
  v = (u64 *)malloc((n + 1) * 8);
  for (i = k = 0; i <= g_aot.mask; ++i) {
    if (g_aot.set[i]) v[k++] = g_aot.set[i];
  }
  qsort(v, n, 8, AotCmp);
  for (rg = bc->regions; rg; rg = rg->next) {
    if (rg->slot <= 0) continue;
    u64 o[BLINK_REGION];
    // its head first
    for (k = 0; k < rg->nb; ++k) {
      if (rg->pc[k] == rg->head) break;
    }
    for (i = 0; i < rg->nb; ++i) {
      x = rg->pc[!i ? k : i == k ? 0 : i];
      *AotFind(x) = x | AOT_HI;
      o[i] = JitEntryFor(bc, x)->rg == rg ? x | AOT_HI : x;
    }
    AotPut(f, m, 1, o, rg->nb, rg->dyn, rg->ndyn);
    ++nr;
  }
  for (i = 0; i < n; ++i) {  // the rest: from the lowest address on, whatever is reached from there
    unsigned nb = 0, q, c, ins = 0, j;
    if (*AotFind(v[i]) & AOT_HI) continue;
    *AotFind(v[i]) |= AOT_HI;
    if (!AotMapped(m, v[i]) || !JitDecodeBlock(m, g_atmp, v[i], true)) continue;
    s[0].pc = v[i], s[0].ins = g_atmp[0].i, s[0].n = g_atmp[0].n, nb = 1, ins = s[0].n;
    for (q = 0; q < nb; ++q) {
      c = Successors(s + q, out, &last);
      for (j = 0; j < c && nb < (unsigned)g_aot.coldnb; ++j) {
        if (*AotFind(out[j]) != out[j]) continue;  // never run, or has its region
        if (!AotMapped(m, out[j])) continue;
        if (!JitDecodeBlock(m, g_atmp + nb, out[j], true)) continue;
        if (ins + g_atmp[nb].n > BLINK_REGION_INSNS) break;
        *AotFind(out[j]) |= AOT_HI;
        s[nb].pc = out[j], s[nb].ins = g_atmp[nb].i, s[nb].n = g_atmp[nb].n;
        ins += s[nb].n, ++nb;
      }
    }
    u64 o[BLINK_REGION];
    for (j = 0; j < nb; ++j) o[j] = s[j].pc | AOT_HI;
    AotPut(f, m, 0, o, nb, 0, 0);
    ++nc, cb += nb;
  }
  fclose(f);
  fprintf(stderr, "aot: recorded %u blocks seen, %u hot regions, %u cold regions of %u blocks\n", n, nr, nc, cb);
}

#endif /* BLINK_BLOCKCACHE && BLINK_WASMJIT */
