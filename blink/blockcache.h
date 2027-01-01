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
#define BLINK_BLOCKS 65536  // most decoded blocks kept per thread (power of 2)
#endif
#ifndef BLINK_BLOCKS0
#define BLINK_BLOCKS0 1024  // ... and what the table starts with (it grows by 4): most threads run little code
#endif
#ifndef BLINK_JIT_HOT
#define BLINK_JIT_HOT 2000  // a block run this often is queued for translation (1000: a page 0.7 s of 14 sooner, for 290 MB more; 32: 14,700 modules for one page, slower than not translating)
#endif
#ifndef BLINK_JIT_ENTRIES
#define BLINK_JIT_ENTRIES 65536  // most translated blocks kept per thread (power of 2)
#endif
#ifndef BLINK_JIT_ENTRIES0
#define BLINK_JIT_ENTRIES0 1024  // ... and what the table starts with (it grows by 4)
#endif
#ifndef BLINK_JIT_SLOTS
#define BLINK_JIT_SLOTS 65536  // function-table slots per thread; full = flush all
#endif
#ifndef BLINK_JIT_CHUNK
#define BLINK_JIT_CHUNK 1024  // slots are taken from the host this many at a time
#endif
#ifndef BLINK_JIT_BATCH
#define BLINK_JIT_BATCH 32  // blocks per generated module
#endif
#ifndef BLINK_REGION
#define BLINK_REGION 255  // most blocks a region can grow to (at most 255)
#endif
#ifndef BLINK_REGION_FIRST
#define BLINK_REGION_FIRST 16  // ... and start with
#endif
#ifndef BLINK_REGION_INSNS
#define BLINK_REGION_INSNS 4096
#endif
#ifndef BLINK_GROW_PER_BYTE
#define BLINK_GROW_PER_BYTE 32  // times one exit is taken, per byte of the region's code, before it grows there
#endif
#ifndef BLINK_GROW_MIN
#define BLINK_GROW_MIN 16384
#endif
#ifndef BLINK_GROW_MORE
#define BLINK_GROW_MORE 4  // warm blocks taken along with an exit's target
#endif
#ifndef BLINK_REGION_DYN
#define BLINK_REGION_DYN 64  // known targets of rets and indirect jumps in a region
#endif
#ifndef BLINK_DYN_PER_JUMP
#define BLINK_DYN_PER_JUMP 8
#endif
#ifndef BLINK_JIT_TLB
// guest page -> host page, for generated code. By the page number's low bits alone: that takes three
// instructions less at every access than mixing in higher ones, and the size keeps a program's stack,
// heap and libraries from evicting each other as well as that did
#define BLINK_JIT_TLB 4096
#endif

struct BlockInsn {  // decoded, with its handler
  u64 xedd[kInstructionBytes / 8];
  nexgen32e_f op;
};

struct FastInsn {  // an instruction of a block, as FastRun (fastint.c) reads it
  u8 k;             // what it is; 0: one for its handler
  u8 r, base, sx;   // operands
  u8 len;
  u8 seg;           // 1 + segment register, if any
  u8 cc;            // condition; if FastFull: index in Block::s of the handler's form
  union {
    struct {
      i32 disp, imm;
    };
    u64 imm64;
  };
};

struct Block {
  u64 pc;
  u32 gen;
  u32 n;
  i32 jit;  // 0 not yet; 1 queued or translated; -1 never
  u32 cap;              // bytes there are at f
  struct FastInsn *f;   // [n] (its own memory: most blocks are far shorter than BLINK_BLOCK_INSNS)
  struct BlockInsn *s;  // those a handler may be needed for (FastFull), after them
};

struct SrcBlock {  // decoded for the translator
  u64 pc;
  u32 n, cap;
  struct BlockInsn *i;
};

struct JitRegion;

struct JitSite {  // one way out of a region
  u32 count;      // times taken (generated code counts)
  struct JitRegion *rg;
  u64 from;  // the ret or indirect jump, 0 = a fixed target
};

struct JitDyn {  // a ret or indirect jump and a block of the region it goes to
  u64 from, to;
};

// The blocks one generated function covers. It starts as a hot block and the warm ones after
// it, on any pages, and grows: an exit taken often enough brings in a copy of the block it
// goes to (JitGrow). Owns the decoded instructions fallback calls point m->xedd at.
struct JitRegion {
  u32 magic;  // kJitRegionLive while allocated
  u32 nb, ndyn, nsites;
  i32 slot;   // function-table slot
  u32 mod;
  u64 head;   // the block it was made for
  struct JitRegion *next, *prev;  // in BlockCache::regions
  struct JitRegion *old;  // the region it replaces once compiled, or 0
  struct JitRegion *neu;  // the region waiting to replace this one, or 0
  struct JitSite *sites;
  u64 *pc;                // [nb]
  struct JitDyn *dyn;     // [ndyn]
  struct BlockInsn *ins;  // block i is ins[start[i] .. start[i+1])
  u32 *start;             // [nb + 1]
  u64 pages;              // which pages its code is on: bit (JitPageBucket & 63) of each
  u32 nmap;               // power of two
  u64 *map;               // [nmap] pc << 8 | block, by JitMapSlot: for rets and indirect jumps
};

// How to run the translated code at pc, apart from the block cache (whose slots get rebuilt
// often): every block of a region can be entered.
struct JitEntry {
  u64 pc;
  u32 gen;   // block-cache generation it was made in
  i32 slot;  // function-table slot; 0 = not callable (queued, or dead)
  u32 k;     // block of the region
  bool queued;
  struct JitRegion *rg;
  u32 mod;  // (experiment) the module it is in
};

struct JitTlb {  // read by generated code: keep the layout in step with wasmjit.c
  _Alignas(32) i64 rtag;  // guest page known readable, less 1, or NoTag
  i64 wtag;               // the same page if known writable, or NoTag
  u32 delta;              // host address - guest address in it
};
// the n bytes at va are in the page of this tag: 0..4096-n from its start, in one subtraction and one
// unsigned compare
#define JitInPage(tag, va, n) ((u64)(tag) - (u64)(va) >= (u64)(i64)((i64)(n) - 4097))

struct BlockCache {
  u32 gen;  // first member: ResetInstructionCache bumps it
  struct Block *b;  // [bmask + 1], by BlockSlot
  u32 bmask;
  // memory for the blocks' instructions: pieces of chunks mapped for this thread, not malloc's (one
  // lock for all threads, held while it maps more, and each decodes tens of thousands of blocks); by size, those free again
  struct BlockChunk {
    struct BlockChunk *next;
    u64 size;
  } *chunks;
  u8 *room;
  u32 roomleft, chunksize;
  void *freed[(BLINK_BLOCK_INSNS * (sizeof(struct FastInsn) + sizeof(struct BlockInsn)) + 63) / 64 + 1];
  u32 evicted;      // blocks that made room for another since the table last grew
#ifdef BLINK_WASMJIT
  i32 enter, ent, hopn;
  i32 stub;      // (experiment) slot of a function that only goes on
  u32 nmods;
  u32 rgen;      // generation the regions were made in
  u32 ek;        // which block of the region about to be called to start at
  struct JitSite *grow;  // set by generated code: this exit has been taken often (JitGrow)
  struct JitRegion *regions;
  i32 slots[BLINK_JIT_SLOTS / BLINK_JIT_CHUNK];  // first slot of each chunk taken, 0 = not yet
  u32 slotused;
  u32 nqueue;
  u32 fails;
  u64 has[1024];  // the pages this thread ever decoded code of: a bit each, by JitPageBucket
  u32 epoch;     // g_jitepoch last seen: writes to decoded code since are looked at (JitCodeChanged)
  u32 nfree, capfree;
  i32 *freeslots;  // slots of regions dropped since, for new ones
  struct JitEntry *queue[BLINK_JIT_BATCH];
  struct JitTlb tlb[BLINK_JIT_TLB];
  struct JitEntry *jit;  // [jmask + 1], zeroed: an entry with slot 0 is not callable
  u32 jmask;
  u32 njit;              // entries in use
  u32 ngrown;
  struct JitRegion *grown[BLINK_JIT_BATCH];  // made anew by JitGrow, not compiled yet
  u16 heat[BLINK_JIT_ENTRIES];  // runs through the interpreter, by pc (JitHeatFor)
#endif
#ifdef BLINK_JITSTATS
  // -DBLINK_JITSTATS: counts reported to the host (walijit.stat) every 2^20 dispatches
  u64 st[48];       // see enum JitStat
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
  JS_XCALL,   // (unused)
  JS_CHAIN,   // exits that went straight on to a translated block (walijit_next)   // (not an exit) guest calls made as direct wasm calls
  JS_MODULES, // modules built
  JS_GROWN,   // ... for a region that grew
  JS_BYTES,   // their size
  JX_INS,     // guest instructions translated code ran
  JX_LAND,    // times a region's br_table was gone through (function entries + jumps back)
  JX_LANDLD,  // registers loaded there
  JX_BACK,    // jumps back in a region, static
  JX_BACKLD,  // registers loaded for them
  JX_BACKST,  // ... and stored before
  JX_SELF,    // a block's jump to itself
  JX_DYNIN,   // ret / indirect to a block of the region through the map
  JX_FWDLD,   // registers loaded before jumps forward
  JX_FWDST,
  JX_OUTST,   // registers stored before leaving (incl. jumps back and dynamic ones)
  JX_SAMEMOD, // region to region, in the same module
  JX_STATIC,  // region exits with a fixed target
  JS_N
};
void JitStatFlush(struct BlockCache *);
#define JITSTAT(bc, k, v) ((bc)->st[k] += (v))
#else
#define JITSTAT(bc, k, v) ((void)0)
#endif

static inline struct Block *BlockSlot(struct BlockCache *bc, u64 pc) {
  return bc->b + ((pc ^ (pc >> 12)) & bc->bmask);
}
void FreeBlockCache(struct Machine *);

#ifdef BLINK_WASMJIT
extern bool g_jitoff;
struct JitEntry *JitEntryFor(struct BlockCache *, u64);
u16 *JitHeatFor(struct BlockCache *, u64);
bool NewJitTable(struct BlockCache *);
int JitHot(void);
u32 RegP(void);
void JitQueue(struct Machine *, struct BlockCache *, struct Block *);
void JitGrow(struct Machine *, struct BlockCache *);
void FreeWasmJit(struct Machine *);
void JitFlushQueue(struct Machine *, struct BlockCache *);
void JitResetTlb(struct BlockCache *);
bool JitDecodeBlock(struct Machine *, struct SrcBlock *, u64, bool);
bool JitStale(struct Machine *, struct JitEntry *);
extern _Atomic(unsigned) g_jitepoch;
void JitCodeWritten(struct Machine *, long long, u32);
void JitCodeChanged(struct Machine *, struct BlockCache *, bool);
void JitArmCode(struct BlockCache *, u64, unsigned);
void JitAnnounce(struct Machine *);
bool JitHostReorders(void);
u64 JitLoad(struct Machine *, i64, u32);
void JitStore(struct Machine *, i64, u32, u64);
u64 WalijitTouch(struct Machine *, i64, u32);
bool FastFull(const struct FastInsn *);
void FastClassify(const struct XedDecodedInst *, struct FastInsn *);
int FastRun(struct Machine *, struct BlockCache *, struct Block **, unsigned);
int FastOn(void);
#endif

#endif /* BLINK_BLOCKCACHE_H_ */
