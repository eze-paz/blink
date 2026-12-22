#ifndef BLINK_BLOCKCACHE_H_
#define BLINK_BLOCKCACHE_H_
// Block cache and wasm translator state (walios; see machine.c BlockDispatch and
// wasmjit.c). Modified for walios: not part of upstream Blink.
#include "blink/machine.h"
#include "blink/types.h"

#ifndef BLINK_BLOCK_INSNS
#define BLINK_BLOCK_INSNS 32
#endif
#ifndef BLINK_BLOCKS
#define BLINK_BLOCKS 4096
#endif
#ifndef BLINK_JIT_HOT
#define BLINK_JIT_HOT 1000  // a block run this often is queued for translation (32: 14,700 modules for one page, slower than not translating)
#endif
#ifndef BLINK_JIT_ENTRIES
#define BLINK_JIT_ENTRIES 65536  // translated blocks kept per thread (power of 2)
#endif
#ifndef BLINK_JIT_SLOTS
#define BLINK_JIT_SLOTS 65536  // function-table slots per thread; full = flush all
#endif
#ifndef BLINK_JIT_BATCH
#define BLINK_JIT_BATCH 32  // blocks per generated module
#endif
#ifndef BLINK_REGION
#define BLINK_REGION 1  // blocks translated together (entry + successors)
#endif
#ifndef BLINK_REGION_INSNS
#define BLINK_REGION_INSNS 512
#endif
#ifndef BLINK_JIT_TLB
#define BLINK_JIT_TLB 512  // guest page -> host page, for generated code
#endif

struct BlockInsn {
  u64 xedd[kInstructionBytes / 8];
  nexgen32e_f op;
};

struct Block {
  u64 pc;
  u32 gen;
  u32 n;
  i32 jit;  // 0 not yet; 1 queued or translated; -1 never
  u32 hits;
  struct BlockInsn i[BLINK_BLOCK_INSNS];
};

// The blocks one generated function covers: the entry block and the successors on its
// page (jump targets, fall-throughs) found when it was queued; jumps between them stay
// inside the function. Owns the decoded instructions fallback calls point m->xedd at.
struct JitRegion {
  u32 magic;  // kJitRegionLive while allocated (checked before free)
  u32 nb;
  struct JitRegion *dead;  // next in BlockCache::dead
  u32 start[BLINK_REGION + 1];  // block i is ins[start[i] .. start[i+1])
  u64 pc[BLINK_REGION];
  struct BlockInsn ins[];
};

// A translated region, keyed by its entry pc apart from the block cache (whose slots
// get rebuilt often).
struct JitEntry {
  u64 pc;
  u32 gen;   // block-cache generation it was made in
  u32 jgen;  // translator generation (bumped when the slots are recycled)
  i32 slot;  // function-table slot; 0 = not callable (queued, or dead)
  bool queued;
  struct JitRegion *rg;
  uintptr_t rgx;  // rg ^ kJitShadow, to tell a bad entry from an overwritten region
};

struct JitTlb {  // read by generated code: keep the layout in step with wasmjit.c
  i64 page;      // guest page, or -1
  u32 rd;        // host page for reads, 0 if not known readable
  u32 wr;        // host page for writes, 0 if not known writable
};

struct BlockCache {
  u32 gen;  // first member: ResetInstructionCache bumps it
  struct Block b[BLINK_BLOCKS];
#ifdef BLINK_WASMJIT
  u32 jgen;
  i32 slotbase;  // first of BLINK_JIT_SLOTS reserved table slots, 0 = none yet
  u32 slotused;
  u32 nqueue;
  u32 fails;
  u32 ntrans;    // translations so far (relink trigger)
  u32 nextlink;  // relink everything live into one module when ntrans reaches this
  u32 epoch;     // g_jitepoch last seen: a write to translated code drops every translation
  u32 jdepth;    // direct guest calls nested in generated code (wasm stack guard)
  struct JitEntry *queue[BLINK_JIT_BATCH];
  struct JitTlb tlb[BLINK_JIT_TLB];
  struct JitEntry jit[BLINK_JIT_ENTRIES];
  u16 heat[BLINK_JIT_ENTRIES];  // runs through the interpreter, by pc (JitEntryFor's index)
  // regions replaced while their generated code could still run: other functions of its
  // module (and the relinked module) call it directly, and its handler calls point
  // m->xedd into the region. Freed when the slots are recycled (jgen), when no such
  // code can be reached any more.
  struct JitRegion *dead;
  u64 ring[64];  // BLINK_WASMJIT_TRACE: entry pcs of the last regions generated code entered
  u32 ringi;
#endif
#ifdef BLINK_JITSTATS
  // -DBLINK_JITSTATS: counts reported to the host (walijit.stat) every 2^20 dispatches
  u64 st[24];       // see enum JitStat
  u32 sop[1024];    // interpreted instructions by Mopcode
  u32 sfop[1024];   // handler calls from generated code by Mopcode
#endif
};

#ifdef BLINK_JITSTATS
enum JitStat {
  JS_DISPATCH, JS_JITRUN, JS_BLOCKRUN, JS_INSNS, JS_ICACHE, JS_TLB, JS_BUILD,
  // how generated code ends a run (counted by the code itself)
  JS_XPAGE,   // static jump/call/fall-through to another page
  JS_XSAME,   // ... to the same page, but not a block of the region
  JS_XRET,    // ret
  JS_XIND,    // indirect jmp/call
  JS_XFB,     // after a handler (it moved ip, needs attention, or ended the region)
  JS_XIN,     // (not an exit) jumps between blocks of the region
  JS_XATTN,   // in-region jump abandoned: attention/invalidation
  JS_XLINK,   // (not an exit) tail calls to another function of the module
  JS_XCALL,
  JS_CHAIN,   // exits that went straight on to a translated block (walijit_next)   // (not an exit) guest calls made as direct wasm calls
  JS_N
};
void JitStatFlush(struct BlockCache *);
#define JITSTAT(bc, k, v) ((bc)->st[k] += (v))
#else
#define JITSTAT(bc, k, v) ((void)0)
#endif

#ifdef BLINK_WASMJIT
extern bool g_jitoff;
struct JitEntry *JitEntryFor(struct BlockCache *, u64);
void JitQueue(struct Machine *, struct BlockCache *, struct Block *);
void JitFlushQueue(struct Machine *, struct BlockCache *);
void JitResetTlb(struct BlockCache *);
bool JitDecodeBlock(struct Machine *, struct BlockCache *, struct Block *, u64);
bool JitStale(struct Machine *, struct JitEntry *);
extern _Atomic(unsigned) g_jitepoch;
void JitCodeWritten(struct Machine *, long long);
#endif

#endif /* BLINK_BLOCKCACHE_H_ */
