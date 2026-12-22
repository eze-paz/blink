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
// BLINK_JIT_BATCH of them become one wasm module (one function per block), which the
// host compiles through the walijit imports into reserved slots of blink.wasm's own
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

#include "blink/assert.h"
#include "blink/atomic.h"
#include "blink/blockcache.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/log.h"
#include "blink/machine.h"
#include "blink/macros.h"
#include "blink/modrm.h"
#include "blink/rde.h"
#include "blink/x86.h"

#if defined(BLINK_BLOCKCACHE) && defined(BLINK_WASMJIT)

__attribute__((import_module("walijit"), import_name("reserve"))) int
WalijitReserve(int);
__attribute__((import_module("walijit"), import_name("compile"))) int
WalijitCompile(const u8 *, u32, int, int);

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

bool g_jitoff;  // the host has no translator support: stop asking

// ---- byte emitter ----

struct Wbuf {
  u8 *p;
  u32 n, c;
};

static void WB(struct Wbuf *b, u8 x) {
  if (b->n == b->c) {
    b->c = b->c ? b->c * 2 : 4096;
    unassert((b->p = (u8 *)realloc(b->p, b->c)));
  }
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
  L_IP0 = 1,  // i64: m->ip at entry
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
};

enum {
  T_BLOCK = 0,  // (i32) -> ()
  T_OP = 1,     // (i32 i64 i64 i64 i32) -> (): handler call through walijit_op
  T_LOAD = 2,   // (i32 i64 i32) -> i64
  T_STORE = 3,  // (i32 i64 i32 i64) -> ()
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
#define kOffSp    (kOffRegs + 8 * 4)
#define kOffXmm(r) (offsetof(struct Machine, xmm) + 16 * (r))
#define kOffMxcsr offsetof(struct Machine, mxcsr)
#define kOffInval \
  (offsetof(struct Machine, opcache) + offsetof(struct OpCache, invalidated))
#define kOffSegBase(i)                                         \
  (offsetof(struct Machine, seg) + (i) * sizeof(struct DescriptorCache) + \
   offsetof(struct DescriptorCache, base))

struct Em {
  struct Wbuf *c;
  struct Machine *m;
  struct BlockCache *bc;
  struct JitEntry *j;
  struct BlockInsn *in;  // instruction being translated
  u64 rde;
  i64 disp;
  u64 uimm0;
  u64 next;  // offset of the next instruction from the region entry
  u32 len;
  int depth;      // open wasm blocks/loops/ifs
  int loopdepth;  // depth inside the region loop
  int cur;        // region block being translated
  struct JitRegion *rg;
};

// the module being built: pc -> its function, so exits to it are direct calls
struct JitLink {
  u32 mask;
  u64 *pc;
  i32 *ix;
};
static _Thread_local struct JitLink g_link;
static u32 LinkHash(u64 pc) {
  return (u32)((pc * 0x9E3779B97F4A7C15ull) >> 32);
}
static bool LinkBuild(struct JitEntry **q, unsigned n) {
  u32 cap = 64, h;
  unsigned i;
  while (cap < 2 * n) cap <<= 1;
  if (cap > g_link.mask + 1 || !g_link.pc) {
    free(g_link.pc), free(g_link.ix);
    g_link.pc = (u64 *)malloc(cap * sizeof(u64));
    g_link.ix = (i32 *)malloc(cap * sizeof(i32));
    if (!g_link.pc || !g_link.ix) {
      free(g_link.pc), free(g_link.ix);
      g_link.pc = 0, g_link.ix = 0, g_link.mask = 0;
      return false;
    }
    g_link.mask = cap - 1;
  }
  for (h = 0; h <= g_link.mask; ++h) g_link.pc[h] = (u64)-1;
  for (i = 0; i < n; ++i) {
    for (h = LinkHash(q[i]->pc) & g_link.mask; g_link.pc[h] != (u64)-1;
         h = (h + 1) & g_link.mask) {
    }
    g_link.pc[h] = q[i]->pc;
    g_link.ix[h] = i;
  }
  return true;
}
static int LinkIndex(u64 pc) {
  static int nolink = -1;  // BLINK_WASMJIT_NOLINK: no direct calls between regions
  u32 h;
  if (nolink < 0) nolink = !!getenv("BLINK_WASMJIT_NOLINK");
  if (nolink || !g_link.pc) return -1;
  for (h = LinkHash(pc) & g_link.mask; g_link.pc[h] != (u64)-1;
       h = (h + 1) & g_link.mask) {
    if (g_link.pc[h] == pc) return g_link.ix[h];
  }
  return -1;
}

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
static void Call(struct Em *e, u32 f) {
  WB(e->c, 0x10), WUleb(e->c, f);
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
  I32(e, (i32)(uintptr_t)&e->bc->st[k]);
  I32(e, (i32)(uintptr_t)&e->bc->st[k]);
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

// push m->field address base (the struct pointer) for a store
static void LoadReg(struct Em *e, unsigned r) {
  Get(e, L_M);
  Mem(e, 0x29, 3, kOffRegs + 8 * r);
}
static void StoreRegFrom(struct Em *e, unsigned r, u8 local) {
  Get(e, L_M);
  Get(e, local);
  Mem(e, 0x37, 3, kOffRegs + 8 * r);
}
static void Mask32(struct Em *e) {
  I64(e, 0xffffffff);
  Op(e, 0x83);  // i64.and
}
// stack: i64 -> m->ip = IP0 + v
static void StoreIpRel(struct Em *e, i64 rel) {
  Get(e, L_M);
  Get(e, L_IP0);
  I64(e, rel);
  Op(e, 0x7c);
  Mem(e, 0x37, 3, kOffIp);
}

// before a call that may fault or read machine state: the interpreter's view
static void SyncForCall(struct Em *e) {
  Get(e, L_M);
  I32(e, (i32)(uintptr_t)e->in->xedd);
  Mem(e, 0x36, 2, kOffXedd);
  Get(e, L_M);
  I32(e, e->len);
  Mem(e, 0x3a, 0, kOffOplen);
  StoreIpRel(e, e->next);
}
static void ClearOplen(struct Em *e) {
  Get(e, L_M);
  I32(e, 0);
  Mem(e, 0x3a, 0, kOffOplen);
}

// ---- guest memory ----

u64 JitLoad(struct Machine *, i64, u32);
void JitStore(struct Machine *, i64, u32, u64);

#define kJitShadow ((uintptr_t)0x5a3c96e1u)
#define kJitGuard 64  // bytes of 0xc3 before and after each region
#define kJitRegionLive 0x4a524731u
#define kJitRegionDead 0xdeadbeefu
// free a region, checking it was a live one: a double free or a stray pointer is logged
// with what is there and stops (musl's own check only says "free")
static void FreeRegion(struct BlockCache *bc, struct JitRegion *rg, const char *who, long ji) {
  const u32 *w = (const u32 *)rg;
  const u8 *g;
  int k;
  static int nofree = -1;  // BLINK_WASMJIT_NOFREE: regions are never freed (is one used after it was?)
  if (!rg) return;
  if (nofree < 0) nofree = !!getenv("BLINK_WASMJIT_NOFREE");
  if (nofree) return;
  if (ji >= 0 && (bc->jit[ji].rgx ^ kJitShadow) != (uintptr_t)rg) {
    LOGF("FreeRegion %s: entry %ld holds region %p, its shadow says %p", who, ji, (void *)rg,
         (void *)(bc->jit[ji].rgx ^ kJitShadow));
  }
  g = (const u8 *)rg - kJitGuard;
  for (k = 0; k < kJitGuard; ++k) {
    if (g[k] != 0xc3) {
      LOGF("FreeRegion %s: guard before region %p overwritten at -%d: %02x%02x%02x%02x %02x%02x%02x%02x",
           who, (void *)rg, kJitGuard - k, g[k], g[k + 1], g[k + 2], g[k + 3], g[k + 4], g[k + 5], g[k + 6], g[k + 7]);
      break;
    }
  }
  if (rg->magic == kJitRegionLive) {
    g = (const u8 *)rg + sizeof(*rg) + rg->start[rg->nb] * sizeof(rg->ins[0]);
    for (k = 0; k < kJitGuard; ++k) {
      if (g[k] != 0xc3) {
        LOGF("FreeRegion %s: guard after region %p overwritten at +%d", who, (void *)rg, k);
        break;
      }
    }
  }
  if (rg->magic != kJitRegionLive) {
    LOGF("FreeRegion %s: entry %ld region %p magic %#x (%s), words %08x %08x %08x %08x %08x %08x %08x %08x",
         who, ji, (void *)rg, rg->magic, rg->magic == kJitRegionDead ? "freed before" : "not a region",
         w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    if (ji >= 0) {
      struct JitEntry *j = bc->jit + ji;
      LOGF("FreeRegion entry: pc %#" PRIx64 " gen %u jgen %u slot %d queued %d (bc gen %u jgen %u nqueue %u)",
           j->pc, j->gen, j->jgen, j->slot, j->queued, bc->gen, bc->jgen, bc->nqueue);
    }
    abort();
  }
  rg->magic = kJitRegionDead;
  free((u8 *)rg - kJitGuard);
}

static int JitStep(void) {
  static int t = -1;
  if (t < 0) t = !!getenv("BLINK_WASMJIT_STEP");
  return t;
}
static int JitTrace(void) {
  static int t = -1;
  if (t < 0) t = !!getenv("BLINK_WASMJIT_TRACE");
  return t;
}
// BLINK_WASMJIT_TRACE: at each call from generated code, Blink's own state must be as it
// was: the first difference logs the regions entered last and stops
static void JitCheck(struct Machine *m, const char *where) {
  static _Thread_local struct System *sys;
  static _Thread_local u64 cr3;
  struct BlockCache *bc = m->bcache;
  unsigned i;
  if (!JitTrace() || !bc) return;
  if (!sys) {
    sys = m->system, cr3 = sys->cr3;
    return;
  }
  if (m->system == sys && sys->cr3 == cr3) return;
  LOGF("JitCheck at %s: system %p (was %p) cr3 %#" PRIx64 " (was %#" PRIx64 "), ip %#" PRIx64,
       where, (void *)m->system, (void *)sys, m->system == sys ? sys->cr3 : 0, cr3, m->ip);
  for (i = 0; i < 64; ++i) {
    LOGF("JitCheck ring -%u: %#" PRIx64, 64 - i, bc->ring[(bc->ringi + i) & 63]);
  }
  abort();
}

// Guest pages that hold translated code, for the whole process (every thread's translations):
// a write to one of them (V8 writing machine code, a loader patching code) drops every
// translation of every thread: g_jitepoch goes up, and each thread resets its caches at its
// next dispatch (the writing thread at once, through opcache->invalidated)
#define kXpages 4096
static _Atomic(u64) g_xpage[kXpages];
static _Atomic(unsigned) g_xcount, g_xfull;
_Atomic(unsigned) g_jitepoch;
static void XpageAdd(u64 page) {
  u64 k = (page >> 12) + 1, v;
  unsigned h = (unsigned)((k * 0x9E3779B97F4A7C15ull) >> 52), i;
  for (i = 0; i < 64; ++i) {
    _Atomic(u64) *s = g_xpage + ((h + i) & (kXpages - 1));
    v = atomic_load_explicit(s, memory_order_relaxed);
    if (v == k) return;
    if (!v) {
      u64 z = 0;
      if (atomic_compare_exchange_strong(s, &z, k)) {
        atomic_fetch_add(&g_xcount, 1);
        return;
      }
      if (z == k) return;
    }
  }
  atomic_store(&g_xfull, 1);  // too many: any write to executable memory drops translations
}
static bool XpageHas(u64 page) {
  u64 k = (page >> 12) + 1, v;
  unsigned h = (unsigned)((k * 0x9E3779B97F4A7C15ull) >> 52), i;
  for (i = 0; i < 64; ++i) {
    v = atomic_load_explicit(g_xpage + ((h + i) & (kXpages - 1)), memory_order_relaxed);
    if (v == k) return true;
    if (!v) return false;
  }
  return false;
}
// called by LookupAddress2 for every write to a page mapped executable
void JitCodeWritten(struct Machine *m, long long virt) {
  static _Atomic(unsigned) said;
  unsigned i;
  if (!atomic_load_explicit(&g_xcount, memory_order_relaxed) && !atomic_load(&g_xfull)) return;
  if (!atomic_load(&g_xfull) && !XpageHas((u64)virt & -4096)) return;
  for (i = 0; i < kXpages; ++i) atomic_store_explicit(g_xpage + i, 0, memory_order_relaxed);
  atomic_store(&g_xcount, 0);
  atomic_store(&g_xfull, 0);
  atomic_fetch_add(&g_jitepoch, 1);
  atomic_store_explicit(&m->opcache->invalidated, true, memory_order_release);
  if (atomic_fetch_add(&said, 1) < 20) {
    LOGF("translated code page %#llx written at ip %#" PRIx64 ": every translation dropped",
         (unsigned long long)virt & -4096, m->ip);
  }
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
  JitCheck(m, "op");
#ifdef BLINK_JITSTATS
  ++m->bcache->sfop[Mopcode(rde) & 1023];
#endif
  f(A);
}
__attribute__((export_name("walijit_stash"))) void WalijitStash(struct Machine *m) {
  CommitStash(m);
}

#ifdef BLINK_WINDOW
extern u8 *g_winbase;
extern i64 g_winlim;
#define WIN() (g_winbase != 0)
// -> i32: VA in the memory window (plain host access at g_winbase + VA, no checks)
static inline void WinHit(struct Em *e) {
  Get(e, L_VA);
  I64(e, -(i64)kWindowLow);
  Op(e, 0x7c);  // i64.add
  I32(e, (i32)(uintptr_t)&g_winlim);
  Mem(e, 0x29, 3, 0);
  Op(e, 0x54);  // i64.lt_u
}
#else
#define WIN() 0
#define g_winbase ((u8 *)0)
static inline void WinHit(struct Em *e) {
}
#endif

static void TlbEntry(struct Em *e) {  // L_H = &bc->tlb[(VA >> 12) & mask]
  I32(e, (i32)(uintptr_t)e->bc->tlb);
  Get(e, L_VA);
  I64(e, 12);
  Op(e, 0x88);  // i64.shr_u
  Op(e, 0xa7);  // i32.wrap_i64
  I32(e, BLINK_JIT_TLB - 1);
  Op(e, 0x71);  // i32.and
  I32(e, 4);
  Op(e, 0x74);  // i32.shl (16-byte entries)
  Op(e, 0x6a);  // i32.add
  Set(e, L_H);
}

static void TlbHit(struct Em *e, u32 size, bool write) {  // -> i32 condition
  Get(e, L_H);
  Mem(e, 0x29, 3, offsetof(struct JitTlb, page));
  Get(e, L_VA);
  I64(e, -4096);
  Op(e, 0x83);  // i64.and
  Op(e, 0x51);  // i64.eq
  Get(e, L_VA);
  Op(e, 0xa7);
  I32(e, 4095);
  Op(e, 0x71);
  I32(e, 4096 - size);
  Op(e, 0x4d);  // i32.le_u
  Op(e, 0x71);  // i32.and
  if (write) {
    Get(e, L_H);
    Mem(e, 0x28, 2, offsetof(struct JitTlb, wr));
    I32(e, 0);
    Op(e, 0x47);  // i32.ne
    Op(e, 0x71);
  }
}

static void TlbEntry(struct Em *);
static void TlbHit(struct Em *, u32, bool);
// -> i32 condition: VA can be reached directly (then HostAddr gives its address)
static void MemCheck(struct Em *e, u32 size, bool write) {
  if (WIN()) {
    WinHit(e);
  } else {
    TlbEntry(e);
    TlbHit(e, size, write);
  }
}

static void HostAddr(struct Em *e, bool write) {  // -> i32 host address of VA
  if (WIN()) {
    Get(e, L_VA);
    Op(e, 0xa7);  // i32.wrap_i64
    I32(e, (i32)(uintptr_t)g_winbase);
    Op(e, 0x6a);  // i32.add
    return;
  }
  Get(e, L_H);
  Mem(e, 0x28, 2,
      write ? offsetof(struct JitTlb, wr) : offsetof(struct JitTlb, rd));
  Get(e, L_VA);
  Op(e, 0xa7);
  I32(e, 4095);
  Op(e, 0x71);
  Op(e, 0x6a);
}

static const u8 kLoadOp[4] = {0x31, 0x33, 0x35, 0x29};   // i64.load8_u..i64.load
static const u8 kStoreOp[4] = {0x3c, 0x3d, 0x3e, 0x37};  // i64.store8..i64.store

static void EmitLoad(struct Em *e, unsigned lg) {  // VA -> i64 (zero-extended)
  MemCheck(e, 1u << lg, false);
  If(e, 0x7e);
  HostAddr(e, false);
  Mem(e, kLoadOp[lg], 0, 0);
  Else(e);
  SyncForCall(e);
  Get(e, L_M);
  Get(e, L_VA);
  I32(e, lg);
  Call(e, F_LOAD);
  End(e);
}

static void EmitStore(struct Em *e, unsigned lg, u8 val) {  // [VA] = val
  MemCheck(e, 1u << lg, true);
  If(e, 0x40);
  HostAddr(e, true);
  Get(e, val);
  Mem(e, kStoreOp[lg], 0, 0);
  Else(e);
  SyncForCall(e);
  Get(e, L_M);
  Get(e, L_VA);
  I32(e, lg);
  Get(e, val);
  Call(e, F_STORE);
  End(e);
}

// L_VA = effective address of the modrm memory operand
static void EmitEa(struct Em *e, bool seg) {
  u64 rde = e->rde;
  if (IsRipRelative(rde)) {
    Get(e, L_IP0);
    I64(e, (i64)e->next + e->disp);
    Op(e, 0x7c);
  } else {
    I64(e, e->disp);
    if (!SibExists(rde)) {
      LoadReg(e, RexbRm(rde));
      Op(e, 0x7c);
    } else {
      if (SibHasBase(rde)) {
        LoadReg(e, RexbBase(rde));
        Op(e, 0x7c);
      }
      if (SibHasIndex(rde)) {
        LoadReg(e, Rexx(rde) << 3 | SibIndex(rde));
        if (SibScale(rde)) {
          I64(e, SibScale(rde));
          Op(e, 0x86);  // i64.shl
        }
        Op(e, 0x7c);
      }
    }
  }
  if (seg && Sego(rde)) {
    Get(e, L_M);
    Mem(e, 0x29, 3, kOffSegBase(Sego(rde) - 1));
    Op(e, 0x7c);
  }
  Set(e, L_VA);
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
static void WriteEv(struct Em *e, unsigned lg, u8 val) {
  if (IsModrmRegister(e->rde)) {
    StoreRegFrom(e, RexbRm(e->rde), val);
  } else {
    EmitStore(e, lg, val);
  }
}

// ---- flags ----

enum { K_ADD, K_SUB, K_LOGIC, K_INC, K_DEC };

static bool NeedFlags(struct Em *e) {
  int need = GetNeededFlags(e->m, e->j->pc + e->next, CF | ZF | SF | OF | AF | PF);
  return need != 0;
}

// m->flags from X, Y, Z (masked to the operand width); inc/dec leave CF alone
static void EmitFlags(struct Em *e, int kind, unsigned bits) {
  bool add = kind == K_ADD || kind == K_INC;
  bool incdec = kind == K_INC || kind == K_DEC;
  Get(e, L_M);
  Get(e, L_M);
  Mem(e, 0x28, 2, kOffFlags);
  I32(e, ~((incdec ? 0 : CF) | ZF | SF | OF | AF | 0xFF000000u));
  Op(e, 0x71);
  Get(e, L_Z);  // ZF
  Op(e, 0x50);  // i64.eqz
  I32(e, FLAGS_ZF);
  Op(e, 0x74);
  Op(e, 0x72);
  Get(e, L_Z);  // SF
  I64(e, bits - 1);
  Op(e, 0x88);
  Op(e, 0xa7);
  I32(e, FLAGS_SF);
  Op(e, 0x74);
  Op(e, 0x72);
  Get(e, L_Z);  // lazy parity byte
  Op(e, 0xa7);
  I32(e, 24);
  Op(e, 0x74);
  Op(e, 0x72);
  if (kind != K_LOGIC) {
    if (!incdec) {  // CF
      if (add) {
        Get(e, L_Z), Get(e, L_Y);
      } else {
        Get(e, L_X), Get(e, L_Z);
      }
      Op(e, 0x54);  // i64.lt_u
      Op(e, 0x72);
    }
    // AF
    if (add) {
      Get(e, L_Z), I64(e, 15), Op(e, 0x83);
      Get(e, L_Y), I64(e, 15), Op(e, 0x83);
    } else {
      Get(e, L_X), I64(e, 15), Op(e, 0x83);
      Get(e, L_Z), I64(e, 15), Op(e, 0x83);
    }
    Op(e, 0x54);
    I32(e, FLAGS_AF);
    Op(e, 0x74);
    Op(e, 0x72);
    // OF
    if (add) {  // (z ^ x) & (z ^ y)
      Get(e, L_Z), Get(e, L_X), Op(e, 0x85);
      Get(e, L_Z), Get(e, L_Y), Op(e, 0x85);
    } else {  // (x ^ y) & (z ^ x)
      Get(e, L_X), Get(e, L_Y), Op(e, 0x85);
      Get(e, L_Z), Get(e, L_X), Op(e, 0x85);
    }
    Op(e, 0x83);
    I64(e, bits - 1);
    Op(e, 0x88);
    Op(e, 0xa7);
    I32(e, FLAGS_OF);
    Op(e, 0x74);
    Op(e, 0x72);
  }
  Mem(e, 0x36, 2, kOffFlags);
}

// i32 condition for jcc code cc (0..15) from m->flags
static void EmitCond(struct Em *e, unsigned cc) {
  Get(e, L_M);
  Mem(e, 0x28, 2, kOffFlags);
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
  Get(e, L_M), Mem(e, 0x2d, 0, kOffAttn);
  Get(e, L_M), Mem(e, 0x2d, 0, kOffInval), Op(e, 0x72);
  Get(e, L_M), Mem(e, 0x2d, 0, offsetof(struct Machine, invalidated)), Op(e, 0x72);
}

// leave with m->ip set: tail-call the module's next function, which goes straight on to the
// translated block at m->ip when there is one (else back to the dispatcher)
static void Chain(struct Em *e) {
#ifdef BLINK_JITCHAIN
  Get(e, L_M);
  WB(e->c, 0x12), WUleb(e->c, F_IMPORTS + g_nfun);  // return_call next
#else
  Op(e, 0x0f);
#endif
}

static int RegionIndex(struct Em *e, u64 pc) {
  unsigned i;
  for (i = 0; i < e->rg->nb; ++i) {
    if (e->rg->pc[i] == pc) return i;
  }
  return -1;
}

// go to IP0 + rel: within the region if it's one of its blocks (and nothing needs
// the dispatcher: signal, code or page-table change), else m->ip = it; return
static void Exit(struct Em *e, i64 rel) {
  int t = RegionIndex(e, e->j->pc + rel);
  if (t > e->cur) {  // a later block: its wasm block is still open, br lands on its code
    Stat(e, JS_XIN);  // (forward only, so no loop can form without the checks below)
    WB(e->c, 0x0c), WUleb(e->c, e->depth - (e->loopdepth + (int)e->rg->nb - t));
    return;
  }
  if (t < 0 && (t = LinkIndex(e->j->pc + rel)) >= 0) {  // tail call: no dispatcher
    AttnCond(e);
    If(e, 0x40);
    StoreIpRel(e, rel);
    Op(e, 0x0f);
    End(e);
    Stat(e, JS_XLINK);
    StoreIpRel(e, rel);  // its IP0
    Get(e, L_M);
    WB(e->c, 0x12), WUleb(e->c, F_IMPORTS + t);  // return_call
    return;
  }
  if (t >= 0) {
    AttnCond(e);
    If(e, 0x40);
    Stat(e, JS_XATTN);
    StoreIpRel(e, rel);
    Op(e, 0x0f);
    End(e);
    Stat(e, JS_XIN);
    I32(e, t);
    Set(e, L_K);
    WB(e->c, 0x0c), WUleb(e->c, e->depth - e->loopdepth);  // br to the loop
    return;
  }
  Stat(e, ((e->j->pc + rel) ^ e->j->pc) & -4096 ? JS_XPAGE : JS_XSAME);
  StoreIpRel(e, rel);
  Chain(e);
}

// ret: if L_T is the return site of a call made in this region, jump there
static void RetInRegion(struct Em *e) {
  struct JitRegion *rg = e->rg;
  unsigned i, k, last;
  u64 p, rde;
  for (i = 0; i < rg->nb; ++i) {
    p = rg->pc[i];
    last = 0;
    for (k = rg->start[i]; k < rg->start[i + 1]; ++k) {
      rde = ((struct XedDecodedInst *)rg->ins[k].xedd)->op.rde;
      p += Oplength(rde);
      last = Mopcode(rde);
    }
    if (last != 0x0E8 || RegionIndex(e, p) < 0) continue;
    Get(e, L_T);
    Get(e, L_IP0);
    I64(e, p - rg->pc[0]);
    Op(e, 0x7c);
    Op(e, 0x51);  // i64.eq
    If(e, 0x40);
    Exit(e, p - rg->pc[0]);
    End(e);
  }
}

// call rel32 as a wasm call of the target's function (return address already pushed):
// its ret returns here; go on at the return address if that's where the guest went,
// else back to the dispatcher (longjmp, signal, ...). Depth-limited.
#define BLINK_JIT_DEPTH 256
static bool DirectCall(struct Em *e, i64 rel) {
  int f;
  u32 d = (u32)(uintptr_t)&e->bc->jdepth;
  if (RegionIndex(e, e->j->pc + rel) >= 0 || (f = LinkIndex(e->j->pc + rel)) < 0) {
    return false;
  }
  I32(e, d), Mem(e, 0x28, 2, 0), I32(e, BLINK_JIT_DEPTH), Op(e, 0x49);  // i32.lt_u
  AttnCond(e), Op(e, 0x45), Op(e, 0x71);
  If(e, 0x40);
  Stat(e, JS_XCALL);
  I32(e, d), I32(e, d), Mem(e, 0x28, 2, 0), I32(e, 1), Op(e, 0x6a), Mem(e, 0x36, 2, 0);
  StoreIpRel(e, rel);
  Get(e, L_M);
  Call(e, F_IMPORTS + f);
  I32(e, d), I32(e, d), Mem(e, 0x28, 2, 0), I32(e, 1), Op(e, 0x6b), Mem(e, 0x36, 2, 0);
  Get(e, L_M), Mem(e, 0x29, 3, kOffIp);
  Get(e, L_IP0), I64(e, e->next), Op(e, 0x7c);
  Op(e, 0x51);
  If(e, 0x40);
  Exit(e, e->next);
  End(e);
  Op(e, 0x0f);  // somewhere else: m->ip is set
  Else(e);
  Exit(e, rel);
  End(e);
  return true;
}

static void EmPush(struct Em *e, u8 val) {
  Get(e, L_M);
  Mem(e, 0x29, 3, kOffSp);
  I64(e, 8);
  Op(e, 0x7d);
  Set(e, L_VA);
  EmitStore(e, 3, val);
  StoreRegFrom(e, 4, L_VA);
}

static void EmPop(struct Em *e) {  // -> L_T
  Get(e, L_M);
  Mem(e, 0x29, 3, kOffSp);
  Set(e, L_VA);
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
  Get(e, L_M);
  LoadReg(e, r);
  I64(e, ~(i64)0xff);
  Op(e, 0x83);
  Get(e, val);
  I64(e, 0xff);
  Op(e, 0x83);
  Op(e, 0x84);  // i64.or
  Mem(e, 0x37, 3, kOffRegs + 8 * r);
}
static void StoreWordReg(struct Em *e, unsigned r, u8 val) {  // low 16 bits only
  Get(e, L_M);
  LoadReg(e, r);
  I64(e, ~(i64)0xffff);
  Op(e, 0x83);
  Get(e, val);
  I64(e, 0xffff);
  Op(e, 0x83);
  Op(e, 0x84);
  Mem(e, 0x37, 3, kOffRegs + 8 * r);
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
  Get(e, L_X);
  Get(e, L_Y);
  switch (alu) {
    case 0:
      Op(e, 0x7c), kind = K_ADD;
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
      Op(e, 0x7d), kind = K_SUB;
      break;
    case 6:
      Op(e, 0x85), kind = K_LOGIC;
      break;
    default:
      __builtin_unreachable();
  }
  MaskLg(e, lg);
  Set(e, L_Z);
  if (NeedFlags(e)) EmitFlags(e, kind, 8 << lg);
  if (write) {
    if (dst == DST_EV) {
      if (lg) {
        WriteEv(e, lg, L_Z);
      } else {
        WriteEb(e, L_Z);
      }
    } else if (dst == DST_GV) {
      StoreRegFrom(e, RexrReg(e->rde), L_Z);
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
    Get(e, L_M), Mem(e, 0x28, 2, kOffMxcsr), I32(e, 0x6000), Op(e, 0x71), Op(e, 0x45);
    if (any) Op(e, 0x71);
    any = true;
  }
  if (!any) I32(e, 1);
  If(e, 0x40);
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
    Get(e, L_M);
    *off = kOffXmm(RexbRm(e->rde));
  } else {
    HostAddr(e, write);
    *off = 0;
  }
}
static void XmmReg(struct Em *e, unsigned r, u32 *off) {
  Get(e, L_M);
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
  if (from == 4) Get(e, L_M), I32(e, 0), Mem(e, 0x36, 0, kOffXmm(r) + 4);
  if (from <= 8) Get(e, L_M), I64(e, 0), Mem(e, 0x37, 0, kOffXmm(r) + 8);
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
      Get(e, L_M);
      if (op == 0x173 && (t == 3 || t == 7)) {  // psrldq / pslldq: bytes
        for (i = 0; i < 16; ++i) {
          if (t == 3) {
            lanes[i] = i + n < 16 ? i + n : 16;
          } else {
            lanes[i] = i >= n ? i - n : 16;
          }
        }
        Get(e, L_M), VMem(e, 0x00, kOffXmm(x));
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
        Get(e, L_M), VMem(e, 0x00, kOffXmm(x));
        I32(e, n);
        VOp(e, sub);
      }
      VMem(e, 0x0b, kOffXmm(x));
      return 1;
    case 0x1D7:  // pmovmskb Gd, Ux
      if (!Osz(rde) || Rep(rde) || mem) return 0;
      Get(e, L_M), VMem(e, 0x00, kOffXmm(x));
      VOp(e, 0x64);  // i8x16.bitmask
      Op(e, 0xad);   // i64.extend_i32_u
      Set(e, L_Z);
      StoreRegFrom(e, r, L_Z);
      return 1;
    case 0x150:  // movmskps (none) / movmskpd (66) Gd, Ux
      if (Rep(rde) || mem) return 0;
      Get(e, L_M), VMem(e, 0x00, kOffXmm(x));
      VOp(e, Osz(rde) ? 0xc4 : 0xa4);  // i64x2 / i32x4 .bitmask
      Op(e, 0xad);
      Set(e, L_Z);
      StoreRegFrom(e, r, L_Z);
      return 1;
    case 0x116:  // movhps/movhpd V, M64; movlhps V, U (no prefix): dst.hi = src.lo
    case 0x112:  // movlps/movlpd V, M64; movhlps V, U (no prefix): dst.lo = src.hi
      if (Rep(rde) || (!mem && Osz(rde))) return 0;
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
      if (Rep(rde) || !Osz(rde)) return false;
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
      Get(e, L_M);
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
        Get(e, L_M), Mem(e, k == 8 ? 0x29 : 0x28, 0, kOffXmm(r));
        Mem(e, k == 8 ? 0x37 : 0x36, 0, 0);
      } else {
        Get(e, L_M);
        Get(e, L_M), Mem(e, k == 8 ? 0x29 : 0x35, 0, kOffXmm(r));
        Mem(e, 0x37, 3, kOffRegs + 8 * RexbRm(rde));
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
    case 0x151:  // sqrtsd/sqrtss (scalar only)
      if (Rep(rde) != 2 && Rep(rde) != 3) return false;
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
      if (Rep(rde) || !Osz(rde)) return false;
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
        Get(e, L_M), Get(e, L_M), Mem(e, 0x28, 2, kOffMxcsr), I32(e, ~1), Op(e, 0x71);
        Mem(e, 0x36, 2, kOffMxcsr);
      }
      Get(e, L_M);
      Get(e, L_M);
      Mem(e, 0x28, 2, kOffFlags);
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
      Mem(e, 0x36, 2, kOffFlags);
      if (op == 0x12F) End(e);
      GuardElse(e, false);
      return true;

    default:
      return false;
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
  if (NeedFlags(e)) {
    I64(e, 1);
    Set(e, L_Y);
    EmitFlags(e, dec ? K_DEC : K_INC, 8 << lg);
  }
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
  Get(e, L_M);
  Get(e, L_M), Mem(e, 0x28, 2, kOffFlags);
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
  Mem(e, 0x36, 2, kOffFlags);
}

// adc (sbb = false) / sbb as Blink's Adc/Sbb: X, Y operands (masked) -> Z; A = x +/- cf
static void AdcSbb(struct Em *e, bool sbb, unsigned lg) {
  unsigned bits = 8 << lg;
  Get(e, L_X);
  Get(e, L_M), Mem(e, 0x28, 2, kOffFlags), I32(e, 1), Op(e, 0x71), Op(e, 0xad);
  Op(e, sbb ? 0x7d : 0x7c), MaskLg(e, lg), Set(e, L_A);
  Get(e, L_A), Get(e, L_Y), Op(e, sbb ? 0x7d : 0x7c), MaskLg(e, lg), Set(e, L_Z);
  if (!NeedFlags(e)) return;
  Get(e, L_M);
  Get(e, L_M), Mem(e, 0x28, 2, kOffFlags);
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
  Mem(e, 0x36, 2, kOffFlags);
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
      Get(e, L_M);
      Get(e, L_M), Mem(e, 0x28, 2, kOffFlags);
      I32(e, ~(CF | OF)), Op(e, 0x71);
      Get(e, L_H), Op(e, 0x72);
      Get(e, L_H), I32(e, FLAGS_OF), Op(e, 0x74), Op(e, 0x72);
      Mem(e, 0x36, 2, kOffFlags);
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

// movs/stos with 4/8-byte elements, DF clear; with rep, only counts up to 64 (larger
// ones go to the handler, whose RepFast copies a page at a time)
static bool StringOp(struct Em *e, unsigned op) {
  u64 rde = e->rde;
  unsigned lg = Rexw(rde) ? 3 : 2, n = 1u << lg;
  int out, top;
  if (Mode(rde) != XED_MODE_LONG || Eamode(rde) != XED_MODE_LONG || Osz(rde) ||
      Lock(rde) || Sego(rde)) {
    return false;
  }
  Get(e, L_M), Mem(e, 0x28, 2, kOffFlags);
  I32(e, 1 << FLAGS_DF), Op(e, 0x71), Op(e, 0x45);
  if (Rep(rde)) LoadReg(e, 1), I64(e, 64), Op(e, 0x58), Op(e, 0x71);  // rcx <= 64
  If(e, 0x40);
  if (op == 0x0AB) {
    LoadReg(e, 0);
    if (lg == 2) Mask32(e);
    Set(e, L_Z);
  }
  out = top = 0;
  if (Rep(rde)) {
    out = Block(e);
    top = Loop(e);
    LoadReg(e, 1), Op(e, 0x50), BrIf(e, out);
  }
  if (op == 0x0A5) {
    LoadReg(e, 6), Set(e, L_VA);
    EmitLoad(e, lg);
    Set(e, L_Z);
  }
  LoadReg(e, 7), Set(e, L_VA);
  EmitStore(e, lg, L_Z);
  // registers advance only after the element is done (a fault restarts it)
  if (op == 0x0A5) LoadReg(e, 6), I64(e, n), Op(e, 0x7c), Set(e, L_T), StoreRegFrom(e, 6, L_T);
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
      Get(e, L_M);  // CF = the bit; the rest of the flags stay
      Get(e, L_M), Mem(e, 0x28, 2, kOffFlags), I32(e, ~CF), Op(e, 0x71);
      Get(e, L_X), Get(e, L_Y), Op(e, 0x88), Op(e, 0xa7), I32(e, 1), Op(e, 0x71), Op(e, 0x72);
      Mem(e, 0x36, 2, kOffFlags);
      if (alu == 4) return true;
      Get(e, L_X), I64(e, 1), Get(e, L_Y), Op(e, 0x86);
      if (alu == 6) I64(e, -1), Op(e, 0x85);
      Op(e, alu == 5 ? 0x84 : alu == 6 ? 0x83 : 0x85);
      Set(e, L_Z);
      WriteEv(e, lg, L_Z);
      return true;
    case 0x1BC:  // bsf Gv, Ev (as Blink: ZF = !src, dst = src ? index : 0)
    case 0x1BD:  // bsr
      if (!NEWOPS || !IsPlain(rde) || Rep(rde)) return false;  // f3: tzcnt/lzcnt
      ReadEv(e, lg);
      Set(e, L_X);
      Get(e, L_M);
      Get(e, L_M), Mem(e, 0x28, 2, kOffFlags);
      I32(e, ~ZF), Op(e, 0x71);
      Get(e, L_X), Op(e, 0x50), I32(e, FLAGS_ZF), Op(e, 0x74), Op(e, 0x72);
      Mem(e, 0x36, 2, kOffFlags);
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
        if (op == 0x1B6 && !Rex(rde) && RexbRm(rde) >= 4) return false;  // ah..bh
        LoadReg(e, RexbRm(rde));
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
      Exit(e, (i64)e->next + e->disp);
      End(e);
      return true;
    case 0x0E9:  // jmp rel32
    case 0x0EB:  // jmp rel8
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      Exit(e, (i64)e->next + e->disp);
      *ends = true;
      return true;
    case 0x0E8:  // call rel32
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      Get(e, L_IP0);
      I64(e, e->next);
      Op(e, 0x7c);
      Set(e, L_Z);
      EmPush(e, L_Z);
      if (!DirectCall(e, (i64)e->next + e->disp)) Exit(e, (i64)e->next + e->disp);
      *ends = true;
      return true;
    case 0x0C3:  // ret
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      EmPop(e);
      RetInRegion(e);
      Stat(e, JS_XRET);
      Get(e, L_M);
      Get(e, L_T);
      Mem(e, 0x37, 3, kOffIp);
#ifdef BLINK_JITCHAIN
      I32(e, (i32)(uintptr_t)&e->bc->jdepth), Mem(e, 0x28, 2, 0);
      If(e, 0x40);
      Op(e, 0x0f);  // inside a direct call: back to the caller
      End(e);
#endif
      Chain(e);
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
    case 0x03C:  // cmp al, imm8
      if (!IsPlain(rde)) return false;
      LoadReg(e, 0);
      MaskLg(e, 0);
      Set(e, L_X);
      I64(e, e->uimm0 & 0xff);
      Set(e, L_Y);
      Alu(e, op == 0x0A8 ? 8 : 7, 0, 0);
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
            Get(e, L_IP0);
            I64(e, e->next);
            Op(e, 0x7c);
            Set(e, L_Z);
            EmPush(e, L_Z);
          }
          Stat(e, JS_XIND);
          Get(e, L_M);
          Get(e, L_Y);
          Mem(e, 0x37, 3, kOffIp);
          Chain(e);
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
    case 0x0A5:  // movs (rep: small counts)
    case 0x0AB:  // stos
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
    case 0x11E:  // hint nop (endbr64...)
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
      if (op >= 0x100) return Sse(e, op);
      return false;
  }
}

// call Blink's handler, as the interpreter would
static void Fallback(struct Em *e, bool last) {
  SyncForCall(e);
  Get(e, L_M);
  I64(e, (i64)e->rde);
  I64(e, e->disp);
  I64(e, (i64)e->uimm0);
  CallOp(e, (void *)e->in->op);
  // if (m->stashaddr) CommitStash(m)
  Get(e, L_M);
  Mem(e, 0x29, 3, kOffStash);
  Op(e, 0x50);
  Op(e, 0x45);
  If(e, 0x40);
  Get(e, L_M);
  Call(e, F_STASH);
  End(e);
  ClearOplen(e);
  if (!last) {
    // leave unless ip is the next instruction and nothing needs attention
    Get(e, L_M);
    Mem(e, 0x29, 3, kOffIp);
    Get(e, L_IP0);
    I64(e, e->next);
    Op(e, 0x7c);
    Op(e, 0x52);
    Get(e, L_M);
    Mem(e, 0x2d, 0, kOffAttn);
    Op(e, 0x72);
    Get(e, L_M);
    Mem(e, 0x2d, 0, kOffInval);
    Op(e, 0x72);
    If(e, 0x40);
    Stat(e, JS_XFB);
    Op(e, 0x0f);
    End(e);
  }
}

// one function per region: loop { block*nb { br_table k } code0 ... codeN-1 }
static void TranslateRegion(struct Machine *m, struct BlockCache *bc,
                            struct JitEntry *j, struct Wbuf *c) {
  unsigned i, k, nb;
  bool ends, called;
  struct JitRegion *rg = j->rg;
  struct Em e = {c, m, bc, j};
  e.rg = rg;
  nb = rg->nb;
  WB(c, 3);  // locals: 6 x i64, 2 x i32, 4 x i64
  WB(c, 6), WB(c, 0x7e);
  WB(c, 2), WB(c, 0x7f);
  WB(c, 4), WB(c, 0x7e);
  Get(&e, L_M);
  Mem(&e, 0x29, 3, kOffIp);
  Set(&e, L_IP0);
  if (JitTrace()) {  // bc->ring[bc->ringi++ & 63] = entry pc
    u32 ri = (u32)(uintptr_t)&bc->ringi;
    I32(&e, (i32)(uintptr_t)bc->ring), I32(&e, ri), Mem(&e, 0x28, 2, 0), I32(&e, 63), Op(&e, 0x71);
    I32(&e, 3), Op(&e, 0x74), Op(&e, 0x6a), I64(&e, (i64)j->pc), Mem(&e, 0x37, 3, 0);
    I32(&e, ri), I32(&e, ri), Mem(&e, 0x28, 2, 0), I32(&e, 1), Op(&e, 0x6a), Mem(&e, 0x36, 2, 0);
  }
  WB(c, 0x03), WB(c, 0x40);  // loop
  e.loopdepth = ++e.depth;
  for (i = 0; i < nb; ++i) WB(c, 0x02), WB(c, 0x40), ++e.depth;
  Get(&e, L_K);
  WB(c, 0x0e), WUleb(c, nb - 1);  // br_table 0..nb-2, default nb-1
  for (i = 0; i + 1 < nb; ++i) WUleb(c, i);
  WUleb(c, nb - 1);
  for (i = 0; i < nb; ++i) {
    End(&e);  // code of block i follows
    e.cur = i;
    e.next = rg->pc[i] - rg->pc[0];
    ends = called = false;
    for (k = rg->start[i]; k < rg->start[i + 1] && !ends; ++k) {
      struct XedDecodedInst *x = (struct XedDecodedInst *)rg->ins[k].xedd;
      e.in = rg->ins + k;
      e.rde = x->op.rde;
      e.disp = x->op.disp;
      e.uimm0 = x->op.uimm0;
      e.len = Oplength(e.rde);
      e.next += e.len;
      if ((called = !Native(&e, &ends))) {
        // BLINK_WASMJIT_STEP: back to the dispatcher after each handler call
        Fallback(&e, JitStep() || k + 1 == rg->start[i + 1]);
        if (JitStep()) break;
      }
    }
    if (!ends) {
      if (called) {
        Stat(&e, JS_XFB);
        Op(&e, 0x0f);  // the handler has set m->ip
      } else {
        Exit(&e, e.next);  // fall through to the next instruction
      }
    }
  }
  End(&e);  // loop
  End(&e);  // function
}

// ---- modules ----

static const u8 kModHead[] = {
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,  // magic, version
    // types: (i32)->(), (i32 i64 i64 i64 i32)->(), (i32 i64 i32)->i64,
    // (i32 i64 i32 i64)->()
    0x01, 0x20, 0x05,                                //
    0x60, 0x01, 0x7f, 0x00,                          //
    0x60, 0x05, 0x7f, 0x7e, 0x7e, 0x7e, 0x7f, 0x00,  //
    0x60, 0x03, 0x7f, 0x7e, 0x7f, 0x01, 0x7e,        //
    0x60, 0x04, 0x7f, 0x7e, 0x7f, 0x7e, 0x00,        //
    0x60, 0x02, 0x7f, 0x7f, 0x00,                    // (i32 i32)->()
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

#ifdef BLINK_JITCHAIN
// the module's last function: run the translated block at m->ip (a tail call through
// blink.wasm's table) when it is live and nothing needs the dispatcher, else return
static void EmitNext(struct BlockCache *bc, struct Wbuf *c) {
  struct Em e = {c, 0, bc, 0};
  enum { NX_PC = 1, NX_J = 2 };
  WB(c, 2), WB(c, 1), WB(c, 0x7e), WB(c, 1), WB(c, 0x7f);  // locals: i64 pc, i32 j
  Get(&e, L_M), Mem(&e, 0x29, 3, kOffIp), Set(&e, NX_PC);
  I32(&e, (i32)(uintptr_t)bc->jit);
  Get(&e, NX_PC), Get(&e, NX_PC), I64(&e, 13), Op(&e, 0x88), Op(&e, 0x85);  // shr_u, xor
  Op(&e, 0xa7), I32(&e, BLINK_JIT_ENTRIES - 1), Op(&e, 0x71);
  I32(&e, sizeof(struct JitEntry)), Op(&e, 0x6c), Op(&e, 0x6a), Set(&e, NX_J);
  Get(&e, NX_J), Mem(&e, 0x29, 3, offsetof(struct JitEntry, pc)), Get(&e, NX_PC), Op(&e, 0x51);
  Get(&e, NX_J), Mem(&e, 0x28, 2, offsetof(struct JitEntry, gen));
  I32(&e, (i32)(uintptr_t)&bc->gen), Mem(&e, 0x28, 2, 0), Op(&e, 0x46), Op(&e, 0x71);
  Get(&e, NX_J), Mem(&e, 0x28, 2, offsetof(struct JitEntry, jgen));
  I32(&e, (i32)(uintptr_t)&bc->jgen), Mem(&e, 0x28, 2, 0), Op(&e, 0x46), Op(&e, 0x71);
  Get(&e, NX_J), Mem(&e, 0x28, 2, offsetof(struct JitEntry, slot)), I32(&e, 0), Op(&e, 0x4a);
  Op(&e, 0x71);  // slot > 0
  AttnCond(&e), Op(&e, 0x45), Op(&e, 0x71);
  If(&e, 0x40);
  Stat(&e, JS_CHAIN);
  Get(&e, L_M);
  Get(&e, NX_J), Mem(&e, 0x28, 2, offsetof(struct JitEntry, slot));
  WB(c, 0x12), WUleb(c, F_JUMP);  // return_call e.j
  End(&e);
  End(&e);  // function
}
#endif

static bool IsLiveQueued(struct BlockCache *bc, struct JitEntry *j) {
  return j->queued && j->gen == bc->gen && j->pc != (u64)-1;
}

// compile q[0..n) as one module into table slots base..base+n; 0 on success
static int BuildModule(struct Machine *m, struct BlockCache *bc, struct JitEntry **q,
                       unsigned n, int base) {
  static _Thread_local struct Wbuf mod, sec, code, body;
  unsigned i, k;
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
  LOGF("jit module %d: %u blocks, first pc %#" PRIx64 ", last pc %#" PRIx64, k0, n, q[0]->pc,
       q[n - 1]->pc);
  {  // BLINK_WASMJIT_DUMP=K: every block of module K (-1: of every module)
    static int jdump = -2;
    unsigned r, b;
    if (jdump == -2) jdump = getenv("BLINK_WASMJIT_DUMP") ? atoi(getenv("BLINK_WASMJIT_DUMP")) : -3;
    if (k0 == jdump || jdump == -1) {
      for (r = 0; r < n; ++r) {
        for (b = 0; b < q[r]->rg->nb; ++b) {
          LOGF("jit module %d region %u (entry %#" PRIx64 ") block %u pc %#" PRIx64 " insns %u", k0, r,
               q[r]->pc, b, q[r]->rg->pc[b], q[r]->rg->start[b + 1] - q[r]->rg->start[b]);
        }
      }
    }
  }
  if (!LinkBuild(q, n)) return -1;
  g_nfun = n;
  mod.n = sec.n = code.n = 0;
  WBytes(&mod, kModHead, sizeof(kModHead));
#ifdef BLINK_JITCHAIN
  WUleb(&sec, n + 1);  // functions (+ next)
  for (i = 0; i <= n; ++i) WB(&sec, T_BLOCK);
#else
  WUleb(&sec, n);  // functions
  for (i = 0; i < n; ++i) WB(&sec, T_BLOCK);
#endif
  Section(&mod, 3, &sec);
  WUleb(&sec, n);  // exports "0".."n-1"
  for (i = 0; i < n; ++i) {
    k = snprintf(name, sizeof(name), "%u", i);
    WUleb(&sec, k);
    WBytes(&sec, name, k);
    WB(&sec, 0);
    WUleb(&sec, F_IMPORTS + i);
  }
  Section(&mod, 7, &sec);
#ifdef BLINK_JITCHAIN
  WUleb(&code, n + 1);
#else
  WUleb(&code, n);
#endif
  for (i = 0; i < n; ++i) {
    body.n = 0;
    TranslateRegion(m, bc, q[i], &body);
    WUleb(&code, body.n);
    WBytes(&code, body.p, body.n);
  }
#ifdef BLINK_JITCHAIN
  body.n = 0;
  EmitNext(bc, &body);
  WUleb(&code, body.n);
  WBytes(&code, body.p, body.n);
#endif
  Section(&mod, 10, &code);
  for (i = 0; i <= g_link.mask; ++i) g_link.pc[i] = (u64)-1;  // no links outside a build
  return WalijitCompile(mod.p, mod.n, n, base);
}

static bool EnsureSlots(struct Machine *m, struct BlockCache *bc, unsigned n) {
  if (!bc->slotbase) {
    if (getenv("BLINK_NOWASMJIT")) {  // interpret only (for comparisons)
      g_jitoff = true;
      return false;
    }
    if ((bc->slotbase = WalijitReserve(BLINK_JIT_SLOTS)) <= 0) {
      bc->slotbase = 0;
      g_jitoff = true;
      return false;
    }
  }
  if (bc->slotused + n > BLINK_JIT_SLOTS) {  // recycle every slot
    struct JitRegion *rg;
    ++bc->jgen;
    bc->slotused = 0;
    while ((rg = bc->dead)) {
      bc->dead = rg->dead;
      FreeRegion(bc, rg, "graveyard", -1);
    }
  }
  return true;
}

// everything live, again, as one module: exits between them become direct calls
static void Relink(struct Machine *m, struct BlockCache *bc) {
  unsigned i, n = 0;
  int base, rc;
  struct JitEntry *j, **q;
  if (!(q = (struct JitEntry **)malloc(BLINK_JIT_ENTRIES * sizeof(*q)))) return;
  for (i = 0; i < BLINK_JIT_ENTRIES; ++i) {
    j = bc->jit + i;
    if (j->slot > 0 && j->rg && !j->queued && j->pc != (u64)-1 && j->gen == bc->gen &&
        j->jgen == bc->jgen) {
      q[n++] = j;
    }
  }
  bc->nextlink = bc->ntrans + (n > 256 ? n : 256);
  if (n >= 64 && n <= BLINK_JIT_SLOTS && EnsureSlots(m, bc, n)) {
    base = bc->slotbase + bc->slotused;
    if (!(rc = BuildModule(m, bc, q, n, base))) {
      for (i = 0; i < n; ++i) q[i]->slot = base + i, q[i]->jgen = bc->jgen;
      bc->slotused += n;
    } else {
      for (i = 0; i < n; ++i) q[i]->pc = -1;  // their slots may have been recycled
    }
  }
  free(q);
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
  unsigned i, n;
  int base, rc;
  struct JitEntry *q[BLINK_JIT_BATCH];
  static int nocompile = -1;  // BLINK_WASMJIT_NOCOMPILE: queue regions, never build them
  if (nocompile < 0) nocompile = !!getenv("BLINK_WASMJIT_NOCOMPILE");
  if (nocompile) {
    for (i = 0; i < bc->nqueue; ++i) bc->queue[i]->queued = false, bc->queue[i]->pc = -1;
    bc->nqueue = 0;
    return;
  }
  for (n = i = 0; i < bc->nqueue; ++i) {
    if (IsLiveQueued(bc, bc->queue[i]) && IsNoPc(bc->queue[i]->pc)) {
      bc->queue[i]->queued = false;
      bc->queue[i]->pc = -1;
    } else if (IsLiveQueued(bc, bc->queue[i])) {
      q[n++] = bc->queue[i];
    } else {
      bc->queue[i]->queued = false;
    }
  }
  bc->nqueue = 0;
  if (!n) return;
  if (!EnsureSlots(m, bc, n)) {
    for (i = 0; i < n; ++i) q[i]->queued = false, q[i]->pc = -1;
    return;
  }
  base = bc->slotbase + bc->slotused;
  rc = BuildModule(m, bc, q, n, base);
  for (i = 0; i < n; ++i) {
    q[i]->queued = false;
    if (!rc) {
      q[i]->slot = base + i;
      q[i]->jgen = bc->jgen;
    } else {
      q[i]->pc = -1;
    }
  }
  if (!rc) {
    bc->slotused += n;
    bc->ntrans += n;
    if (!bc->nextlink) bc->nextlink = 256;
    if (bc->ntrans >= bc->nextlink) Relink(m, bc);
  } else if (++bc->fails >= 3) {
    g_jitoff = true;
  }
}

struct JitEntry *JitEntryFor(struct BlockCache *bc, u64 pc) {
  return bc->jit + ((pc ^ (pc >> 13)) & (BLINK_JIT_ENTRIES - 1));
}



// static successors of a block: jcc/jmp/call targets and the fall-through
static unsigned Successors(struct Block *b, u64 *out) {
  unsigned i, n = 0, op;
  u64 p = b->pc, rde;
  struct XedDecodedInst *x;
  for (i = 0; i < b->n; ++i) {
    x = (struct XedDecodedInst *)b->i[i].xedd;
    rde = x->op.rde;
    p += Oplength(rde);
    op = Mopcode(rde);
    if ((op >= 0x070 && op <= 0x07F) || (op >= 0x180 && op <= 0x18F) ||
        op == 0x0E8 || op == 0x0E9 || op == 0x0EB) {
      out[n++] = p + x->op.disp;
    }
    if (i + 1 == b->n && op != 0x0E9 && op != 0x0EB && op != 0x0C3 &&
        !(op == 0x0FF && (ModrmReg(rde) == 2 || ModrmReg(rde) == 4))) {
      out[n++] = p;
    }
  }
  return n;
}

void QuarantineCheck(const char *);
void JitQueue(struct Machine *m, struct BlockCache *bc, struct Block *b) {
  static _Thread_local struct Block tmp[BLINK_REGION];
  static _Thread_local unsigned nq;
  if (!(++nq & 63)) QuarantineCheck("JitQueue");
  static int mainonly = -1;  // BLINK_WASMJIT_MAINONLY: only the process's first thread translates
  if (mainonly < 0) mainonly = !!getenv("BLINK_WASMJIT_MAINONLY");
  if (mainonly && m->tid != m->system->pid) {
    b->jit = -1;
    return;
  }
  struct Block *bl[BLINK_REGION];
  u64 succ[BLINK_BLOCK_INSNS + 1];
  unsigned nb, q, i, k, ns, total;
  struct JitRegion *rg;
  struct JitEntry *j = JitEntryFor(bc, b->pc);
  bool inqueue = j->queued;
  bl[0] = b, nb = 1, total = b->n;
  for (q = 0; q < nb && nb < BLINK_REGION; ++q) {
    ns = Successors(bl[q], succ);
    for (k = 0; k < ns && nb < BLINK_REGION; ++k) {
      if ((succ[k] ^ b->pc) & -4096) {  // another page: only if mapped executable now
        u64 pte = FindPageTableEntry(m, succ[k] & -4096);
        if ((pte & (PAGE_V | PAGE_U | PAGE_XD)) != (PAGE_V | PAGE_U)) continue;
      }
      for (i = 0; i < nb; ++i) {
        if (bl[i]->pc == succ[k]) break;
      }
      if (i < nb) continue;
      if (!JitDecodeBlock(m, bc, tmp + nb, succ[k])) continue;
      if (total + tmp[nb].n > BLINK_REGION_INSNS) continue;
      total += tmp[nb].n;
      bl[nb] = tmp + nb;
      ++nb;
    }
  }
  {
    u8 *mem = (u8 *)malloc(kJitGuard * 2 + sizeof(*rg) + total * sizeof(rg->ins[0]));
    if (!mem) return;
    memset(mem, 0xc3, kJitGuard);
    memset(mem + kJitGuard + sizeof(*rg) + total * sizeof(rg->ins[0]), 0xc3, kJitGuard);
    rg = (struct JitRegion *)(mem + kJitGuard);
  }
  rg->magic = kJitRegionLive;
  rg->nb = nb;
  for (total = i = 0; i < nb; ++i) {
    rg->pc[i] = bl[i]->pc;
    rg->start[i] = total;
    memcpy(rg->ins + total, bl[i]->i, bl[i]->n * sizeof(rg->ins[0]));
    total += bl[i]->n;
  }
  rg->start[nb] = total;
  rg->dead = 0;
  for (i = 0; i < nb; ++i) XpageAdd(bl[i]->pc & -4096);
  if (j->rg && j->slot > 0) {  // its code may still be called directly: keep it
    j->rg->dead = bc->dead;
    bc->dead = j->rg;
  } else {
    FreeRegion(bc, j->rg, "requeue", (long)(j - bc->jit));
  }
  j->rg = rg;
  j->rgx = (uintptr_t)rg ^ kJitShadow;
  j->pc = b->pc;
  j->gen = bc->gen;
  j->slot = 0;
  j->queued = true;
  b->jit = 1;
  if (!inqueue) {
    if (bc->nqueue >= BLINK_JIT_BATCH) {  // the queue would overrun into the TLB and entries
      LOGF("JitQueue: queue full (%u) at pc %#" PRIx64, bc->nqueue, b->pc);
      abort();
    }
    bc->queue[bc->nqueue++] = j;
    if (bc->nqueue == BLINK_JIT_BATCH) JitFlushQueue(m, bc);
  }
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
  if (!(h = LookupAddress2(m, page, PAGE_U | (write ? PAGE_RW : 0),
                           PAGE_U | (write ? PAGE_RW : 0)))) {
    return;
  }
  t = bc->tlb + ((page >> 12) & (BLINK_JIT_TLB - 1));
  if (t->page != page) {
    t->page = page;
    t->wr = 0;
  }
  t->rd = (u32)(uintptr_t)h;
  // stores into executable pages keep taking the slow path, so JitCodeWritten sees them
  if (write && (FindPageTableEntry(m, page) & PAGE_XD)) t->wr = (u32)(uintptr_t)h;
}

__attribute__((export_name("walijit_load"))) u64 JitLoad(struct Machine *m, i64 va,
                                                          u32 lg) {
  JitCheck(m, "load");
  u8 b[8], *p;
  u64 x;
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
  JitCheck(m, "store");
  u8 b[8], *q;
  void *p[2];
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
  JitCheck(m, "touch");
  JitTlbFill(m, va, write);
  return 0;
}

void JitResetTlb(struct BlockCache *bc) {
  unsigned i;
  for (i = 0; i < BLINK_JIT_TLB; ++i) {
    bc->tlb[i].page = -1;
    bc->tlb[i].rd = 0;
    bc->tlb[i].wr = 0;
  }
}

// fork child: a new wasm instance, whose table has none of the generated functions
void ForgetWasmJit(struct Machine *m) {
  unsigned i;
  struct BlockCache *bc;
  if (!(bc = m->bcache)) return;
  bc->slotbase = 0;
  bc->slotused = 0;
  bc->nqueue = 0;
  ++bc->jgen;
  for (i = 0; i < BLINK_JIT_ENTRIES; ++i) {
    bc->jit[i].pc = -1;
    bc->jit[i].slot = 0;
    bc->jit[i].queued = false;
  }
  for (i = 0; i < BLINK_BLOCKS; ++i) {
    bc->b[i].jit = 0;
    bc->b[i].hits = 0;
  }
  JitResetTlb(bc);
}

#endif /* BLINK_BLOCKCACHE && BLINK_WASMJIT */
