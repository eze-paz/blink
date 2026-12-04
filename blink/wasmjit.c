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
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "blink/assert.h"
#include "blink/blockcache.h"
#include "blink/endian.h"
#include "blink/flags.h"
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
#define kOffFlags offsetof(struct Machine, flags)
#define kOffStash offsetof(struct Machine, stashaddr)
#define kOffRegs  offsetof(struct Machine, weg)
#define kOffSp    (kOffRegs + 8 * 4)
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
  u64 next;  // offset of the next instruction from the block entry
  u32 len;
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
enum { F_OP, F_LOAD, F_STORE, F_STASH, F_IMPORTS };
static void Call(struct Em *e, u32 f) {
  WB(e->c, 0x10), WUleb(e->c, f);
}
static void CallOp(struct Em *e, void *fn) {  // args (m rde disp uimm0) already pushed
  I32(e, (i32)(uintptr_t)fn);
  Call(e, F_OP);
}
static void If(struct Em *e, u8 blocktype) {
  WB(e->c, 0x04), WB(e->c, blocktype);
}
static void Else(struct Em *e) {
  WB(e->c, 0x05);
}
static void End(struct Em *e) {
  WB(e->c, 0x0b);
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

__attribute__((export_name("walijit_op"))) void WalijitOp(P, nexgen32e_f f) {
#ifdef BLINK_JITSTATS
  ++m->bcache->sfop[Mopcode(rde) & 1023];
#endif
  f(A);
}
__attribute__((export_name("walijit_stash"))) void WalijitStash(struct Machine *m) {
  CommitStash(m);
}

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

static void HostAddr(struct Em *e, bool write) {  // -> i32 host address of VA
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
  TlbEntry(e);
  TlbHit(e, 1u << lg, false);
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
  TlbEntry(e);
  TlbHit(e, 1u << lg, true);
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

enum { K_ADD, K_SUB, K_LOGIC };

static bool NeedFlags(struct Em *e) {
  int need = GetNeededFlags(e->m, e->j->pc + e->next, CF | ZF | SF | OF | AF | PF);
  return need != 0;
}

// m->flags from X, Y, Z (masked to the operand width)
static void EmitFlags(struct Em *e, int kind, unsigned bits) {
  Get(e, L_M);
  Get(e, L_M);
  Mem(e, 0x28, 2, kOffFlags);
  I32(e, ~(CF | ZF | SF | OF | AF | 0xFF000000u));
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
    // CF
    if (kind == K_ADD) {
      Get(e, L_Z), Get(e, L_Y);
    } else {
      Get(e, L_X), Get(e, L_Z);
    }
    Op(e, 0x54);  // i64.lt_u
    Op(e, 0x72);
    // AF
    if (kind == K_ADD) {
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
    if (kind == K_ADD) {  // (z ^ x) & (z ^ y)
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

static unsigned Lg(u64 rde) {
  return Rexw(rde) ? 3 : 2;
}

static void Exit(struct Em *e, i64 rel) {  // m->ip = IP0 + rel; return
  StoreIpRel(e, rel);
  Op(e, 0x0f);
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

// Z = X op Y (masked), flags if read later, write back unless cmp/test
static void Alu(struct Em *e, int alu, unsigned lg, bool to_ev) {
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
  if (lg == 2) Mask32(e);
  Set(e, L_Z);
  if (NeedFlags(e)) EmitFlags(e, kind, lg == 3 ? 64 : 32);
  if (write) {
    if (to_ev) {
      WriteEv(e, lg, L_Z);
    } else {
      StoreRegFrom(e, RexrReg(e->rde), L_Z);
    }
  }
}

static bool IsAluOk(int alu) {
  return alu == 0 || alu == 1 || alu == 4 || alu == 5 || alu == 6 || alu == 7;
}

// translate one instruction natively; false = not handled (caller emits a call)
static bool Native(struct Em *e, bool *ends) {
  u64 rde = e->rde;
  unsigned lg = Lg(rde), op = Mopcode(rde), alu;
  *ends = false;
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
      Alu(e, alu, lg, true);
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
      Alu(e, alu, lg, false);
      return true;
    case 0x081: case 0x083:  // alu Ev, imm
      if (!IsPlain(rde) || !IsAluOk(alu = ModrmReg(rde))) return false;
      ReadEv(e, lg);
      Set(e, L_X);
      I64(e, lg == 2 ? (i64)(u32)e->uimm0 : (i64)e->uimm0);
      Set(e, L_Y);
      Alu(e, alu, lg, true);
      return true;
    case 0x085:  // test Ev, Gv
      if (!IsPlain(rde)) return false;
      ReadEv(e, lg);
      Set(e, L_X);
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_Y);
      Alu(e, 8, lg, true);
      return true;
    case 0x089:  // mov Ev, Gv
      if (!IsPlain(rde)) return false;
      LoadReg(e, RexrReg(rde));
      if (lg == 2) Mask32(e);
      Set(e, L_Z);
      if (!IsModrmRegister(rde)) EmitEa(e, true);
      WriteEv(e, lg, L_Z);
      return true;
    case 0x08B:  // mov Gv, Ev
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
      Exit(e, (i64)e->next + e->disp);
      *ends = true;
      return true;
    case 0x0C3:  // ret
      if (Mode(rde) != XED_MODE_LONG || Osz(rde)) return false;
      EmPop(e);
      Get(e, L_M);
      Get(e, L_T);
      Mem(e, 0x37, 3, kOffIp);
      Op(e, 0x0f);
      *ends = true;
      return true;
    default:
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
    Op(e, 0x0f);
    End(e);
  }
}

static void TranslateBlock(struct Machine *m, struct BlockCache *bc,
                           struct JitEntry *j, struct Wbuf *c) {
  unsigned i;
  bool ends = false, called = false;
  struct Em e = {c, m, bc, j};
  WB(c, 2);  // locals: 6 x i64, 1 x i32
  WB(c, 6), WB(c, 0x7e);
  WB(c, 1), WB(c, 0x7f);
  Get(&e, L_M);
  Mem(&e, 0x29, 3, kOffIp);
  Set(&e, L_IP0);
  for (e.next = i = 0; i < j->n && !ends; ++i) {
    struct XedDecodedInst *x = (struct XedDecodedInst *)j->ins[i].xedd;
    e.in = j->ins + i;
    e.rde = x->op.rde;
    e.disp = x->op.disp;
    e.uimm0 = x->op.uimm0;
    e.len = Oplength(e.rde);
    e.next += e.len;
    if ((called = !Native(&e, &ends))) Fallback(&e, i + 1 == j->n);
  }
  if (!ends && !called) {  // after a handler call, m->ip is already right
    StoreIpRel(&e, e.next);
  }
  End(&e);
}

// ---- modules ----

static const u8 kModHead[] = {
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,  // magic, version
    // types: (i32)->(), (i32 i64 i64 i64 i32)->(), (i32 i64 i32)->i64,
    // (i32 i64 i32 i64)->()
    0x01, 0x1b, 0x04,                                //
    0x60, 0x01, 0x7f, 0x00,                          //
    0x60, 0x05, 0x7f, 0x7e, 0x7e, 0x7e, 0x7f, 0x00,  //
    0x60, 0x03, 0x7f, 0x7e, 0x7f, 0x01, 0x7e,        //
    0x60, 0x04, 0x7f, 0x7e, 0x7f, 0x7e, 0x00,        //
    // imports: e.m shared memory (max 65536 pages); functions e.o (walijit_op),
    // e.l (JitLoad), e.s (JitStore), e.c (walijit_stash)
    0x02, 0x23, 0x05, 0x01, 0x65, 0x01, 0x6d, 0x02, 0x03, 0x00, 0x80, 0x80,
    0x04, 0x01, 0x65, 0x01, 0x6f, 0x00, 0x01, 0x01, 0x65, 0x01, 0x6c, 0x00,
    0x02, 0x01, 0x65, 0x01, 0x73, 0x00, 0x03, 0x01, 0x65, 0x01, 0x63, 0x00,
    0x00,
};

static void Section(struct Wbuf *mod, u8 id, struct Wbuf *body) {
  WB(mod, id);
  WUleb(mod, body->n);
  WBytes(mod, body->p, body->n);
  body->n = 0;
}

static bool IsLiveQueued(struct BlockCache *bc, struct JitEntry *j) {
  return j->queued && j->gen == bc->gen && j->pc != (u64)-1;
}

void JitFlushQueue(struct Machine *m, struct BlockCache *bc) {
  static _Thread_local struct Wbuf mod, sec, code, body;
  unsigned i, k, n;
  int base, rc;
  char name[12];
  struct JitEntry *q[BLINK_JIT_BATCH];
  for (n = i = 0; i < bc->nqueue; ++i) {
    if (IsLiveQueued(bc, bc->queue[i])) {
      q[n++] = bc->queue[i];
    } else {
      bc->queue[i]->queued = false;
    }
  }
  bc->nqueue = 0;
  if (!n) return;
  if (!bc->slotbase) {
    if ((bc->slotbase = WalijitReserve(BLINK_JIT_SLOTS)) <= 0) {
      bc->slotbase = 0;
      g_jitoff = true;
      for (i = 0; i < n; ++i) q[i]->queued = false, q[i]->pc = -1;
      return;
    }
  }
  if (bc->slotused + n > BLINK_JIT_SLOTS) {  // recycle every slot
    ++bc->jgen;
    bc->slotused = 0;
  }
  mod.n = sec.n = code.n = 0;
  WBytes(&mod, kModHead, sizeof(kModHead));
  WUleb(&sec, n);  // functions
  for (i = 0; i < n; ++i) WB(&sec, T_BLOCK);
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
  WUleb(&code, n);
  for (i = 0; i < n; ++i) {
    body.n = 0;
    TranslateBlock(m, bc, q[i], &body);
    WUleb(&code, body.n);
    WBytes(&code, body.p, body.n);
  }
  Section(&mod, 10, &code);
  base = bc->slotbase + bc->slotused;
  rc = WalijitCompile(mod.p, mod.n, n, base);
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
  } else if (++bc->fails >= 3) {
    g_jitoff = true;
  }
}

struct JitEntry *JitEntryFor(struct BlockCache *bc, u64 pc) {
  return bc->jit + ((pc ^ (pc >> 13)) & (BLINK_JIT_ENTRIES - 1));
}

void JitQueue(struct Machine *m, struct BlockCache *bc, struct Block *b) {
  struct BlockInsn *ins;
  struct JitEntry *j = JitEntryFor(bc, b->pc);
  bool inqueue = j->queued;
  if (!(ins = (struct BlockInsn *)realloc(j->ins, b->n * sizeof(*ins)))) return;
  j->ins = ins;
  memcpy(ins, b->i, b->n * sizeof(*ins));
  j->n = b->n;
  j->pc = b->pc;
  j->gen = bc->gen;
  j->slot = 0;
  j->queued = true;
  b->jit = 1;
  if (!inqueue) {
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
  if (!bc) return;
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
  if (write) t->wr = (u32)(uintptr_t)h;
}

__attribute__((export_name("walijit_load"))) u64 JitLoad(struct Machine *m, i64 va,
                                                          u32 lg) {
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
