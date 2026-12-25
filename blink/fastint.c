// Fast interpreter for the block cache (walios; not part of upstream Blink).
//
// Most of a program's code runs too few times to be worth translating (wasmjit.c), and going
// through Blink's handlers costs an indirect call, operand decoding and a page walk per
// instruction. FastClassify picks the common instructions when a block is built (their
// operands go in a FastInsn); FastRun runs them in one loop, from block to
// block, with the translator's page table for memory. Anything else is left to BlockDispatch:
// FastRun returns its index, before any effect of it. What an instruction does here is what
// wasmjit.c generates for it.
//
// BLINK_FASTINT=0: off.
#include <stdlib.h>
#include <string.h>

#include "blink/atomic.h"
#include "blink/blockcache.h"
#include "blink/flags.h"
#include "blink/machine.h"
#include "blink/modrm.h"
#include "blink/rde.h"
#include "blink/x86.h"

#if defined(BLINK_BLOCKCACHE) && defined(BLINK_WASMJIT)

typedef u64 __attribute__((__may_alias__)) a64;
typedef u32 __attribute__((__may_alias__)) a32;
typedef u16 __attribute__((__may_alias__)) a16;

#define kArith (CF | ZF | SF | OF | AF | 0xFF000000u)

enum { B_NONE = 16, B_RIP = 17, B_SEG = 0x20, SX_NONE = 0xff };

// the forms of the two-operand instructions, 32 and 64 bits
#define FORMS(X, n)                                                             \
  X(n, RR, 2) X(n, RM, 2) X(n, MR, 2) X(n, RI, 2) X(n, MI, 2) X(n, RR, 3)       \
      X(n, RM, 3) X(n, MR, 3) X(n, RI, 3) X(n, MI, 3)
#define ENUM(n, f, lg) K_##n##_##f##lg,
// those there also is a form for that leaves the flags alone (FastFinish)
#define NOFLAGS(X)                                                              \
  X(ADD, RM) X(SUB, RR) X(SUB, RM) X(AND, RR) X(AND, RI) X(AND, RM) X(OR, RR)   \
  X(OR, RI) X(OR, RM) X(XOR, RR) X(XOR, RI)
#define ENUM_N(n, f) K_##n##_##f##2N, K_##n##_##f##3N,
// compare and jump if (not) equal, in one
#define PAIRS(X)                                                                \
  X(TEST, RR, 0) X(TEST, RR, 2) X(TEST, RR, 3) X(TEST, RI, 0) X(TEST, MI, 0)    \
  X(CMP, RR, 2) X(CMP, RR, 3) X(CMP, RI, 0) X(CMP, RI, 2) X(CMP, RI, 3)         \
  X(CMP, MI, 0) X(CMP, MI, 2) X(CMP, MI, 3) X(CMP, RM, 2) X(CMP, RM, 3)
#define ENUM_J(n, f, lg) K_##n##_##f##lg##J,

enum Kind {
  K_SLOW,
  FORMS(ENUM, ADD) FORMS(ENUM, OR) FORMS(ENUM, AND) FORMS(ENUM, SUB)
  FORMS(ENUM, XOR) FORMS(ENUM, CMP) FORMS(ENUM, TEST)
  K_CMP_RR0, K_CMP_RM0, K_CMP_MR0, K_CMP_RI0, K_CMP_MI0,
  K_TEST_RR0, K_TEST_RM0, K_TEST_MR0, K_TEST_RI0, K_TEST_MI0,
  K_MOV_RR2, K_MOV_RR3, K_LD0, K_LD2, K_LD3, K_ST0, K_ST1, K_ST2, K_ST3,
  K_MOV_RI2, K_MOV_RI3, K_STI0, K_STI2, K_STI3, K_MOVB_RR, K_MOVB_RI,
  K_ZXB_R, K_ZXW_R, K_ZXB_M, K_ZXW_M, K_SXD_R, K_SXD_M,
  K_SXB_R2, K_SXB_R3, K_SXW_R2, K_SXW_R3, K_SXB_M2, K_SXB_M3, K_SXW_M2, K_SXW_M3,
  K_LEA2, K_LEA3, K_PUSH, K_POP, K_PUSH_M, K_LEAVE,
  K_CALL, K_JMP, K_RET, K_CALL_R, K_CALL_M, K_JMP_R, K_JMP_M,
  K_INC_R2, K_INC_R3, K_DEC_R2, K_DEC_R3, K_INC_M2, K_INC_M3, K_DEC_M2, K_DEC_M3,
  K_NEG2, K_NEG3, K_NOT2, K_NOT3,
  K_SHL2, K_SHL3, K_SHR2, K_SHR3, K_SAR2, K_SAR3,
  K_CMOV_R2, K_CMOV_R3, K_CMOV_M2, K_CMOV_M3, K_SETCC, K_SETCC_M,
  K_CDQ, K_CQO, K_CWDE, K_CDQE, K_NOP,
  K_X_LD, K_X_LDA, K_X_ST, K_X_STA, K_X_RR, K_X_XOR,
  NOFLAGS(ENUM_N) K_SHL2N, K_SHL3N, K_SHR2N, K_SHR3N, K_SAR2N, K_SAR3N,
  PAIRS(ENUM_J)
  K_JCC,  // + condition
  K_JCC_END = K_JCC + 15,
  K_COUNT
};
_Static_assert(K_COUNT <= 256, "FastInsn::k is a byte");

// ---- which instructions ----

int FastOn(void) {
  static int on = -1;
  if (on < 0) on = !getenv("BLINK_FASTINT") || atoi(getenv("BLINK_FASTINT"));
  return on;
}


static u8 AluKind(int alu, unsigned form, unsigned lg) {  // form: RR RM MR RI MI
  unsigned n = form + (lg == 3 ? 5 : 0);
  switch (alu) {
    case 0: return K_ADD_RR2 + n;
    case 1: return K_OR_RR2 + n;
    case 4: return K_AND_RR2 + n;
    case 5: return K_SUB_RR2 + n;
    case 6: return K_XOR_RR2 + n;
    case 7: return K_CMP_RR2 + n;
    case 8: return K_TEST_RR2 + n;
    default: return K_SLOW;  // adc, sbb
  }
}
enum { RR, RM, MR, RI, MI };

static void MemOperand(struct FastInsn *e, u64 rde) {
  e->sx = SX_NONE;
  if (IsRipRelative(rde)) {
    e->base = B_RIP;
  } else if (!SibExists(rde)) {
    e->base = RexbRm(rde);
  } else {
    e->base = SibHasBase(rde) ? RexbBase(rde) : B_NONE;
    if (SibHasIndex(rde)) {
      e->sx = (Rexx(rde) << 3 | SibIndex(rde)) << 2 | SibScale(rde);
    }
  }
  if (Sego(rde)) e->base |= B_SEG, e->seg = Sego(rde);
}

static void Classify(const struct XedDecodedInst *x, struct FastInsn *e) {
  u64 rde = x->op.rde;
  unsigned op = Mopcode(rde), lg = Rexw(rde) ? 3 : 2, r, rm, w = lg - 2, cnt, sub;
  bool reg, okr, okm;
  e->k = K_SLOW;
  if (Mode(rde) != XED_MODE_LONG || Eamode(rde) != XED_MODE_LONG || Lock(rde)) return;
  reg = IsModrmRegister(rde);
  r = RexrReg(rde), rm = RexbRm(rde);
  okr = Rex(rde) || r < 4;            // not ah, ch, dh, bh
  okm = !reg || Rex(rde) || rm < 4;
  e->r = r;
  if (reg) {
    e->base = rm, e->sx = SX_NONE;
  } else {
    MemOperand(e, rde);
  }
  switch (op) {  // the ones whose prefixes mean something else
    case 0x110: case 0x111: case 0x128: case 0x129: case 0x16F: case 0x17F:
      if (op < 0x120 ? Rep(rde) != 0 : op < 0x130 ? Rep(rde) != 0 : !(Osz(rde) && !Rep(rde)) && !(Rep(rde) == 3 && !Osz(rde))) return;
      if (reg) {
        if (op == 0x111 || op == 0x129 || op == 0x17F) e->base = r, e->r = rm;
        e->k = K_X_RR;
      } else {
        bool aligned = (op & ~1u) == 0x128 || (op >= 0x16F && Osz(rde));
        bool store = op == 0x111 || op == 0x129 || op == 0x17F;
        e->k = store ? (aligned ? K_X_STA : K_X_ST) : (aligned ? K_X_LDA : K_X_LD);
      }
      return;
    case 0x157: case 0x1EF:  // xorps, pxor
      if (reg && !Rep(rde) && (op == 0x157 || Osz(rde))) e->k = K_X_XOR;
      return;
    case 0x11E:
      e->k = K_NOP;
      return;
    case 0x11F:  // (but Blink's debug hints)
      switch (ModrmMod(rde) << 6 | ModrmReg(rde) << 3 | ModrmRm(rde)) {
        case 0105: case 0007: case 0107: case 0207:
          return;
        default:
          e->k = K_NOP;
          return;
      }
    default:
      break;
  }
  if (Osz(rde)) {
    if (op == 0x089 && !reg && !Rexw(rde) && !Rep(rde)) e->k = K_ST1;
    return;
  }
  switch (op) {
    case 0x001: case 0x009: case 0x021: case 0x029: case 0x031: case 0x039:
      e->k = AluKind((op & 070) >> 3, reg ? RR : MR, lg);
      return;
    case 0x003: case 0x00B: case 0x023: case 0x02B: case 0x033: case 0x03B:
      if (reg) e->base = r, e->r = rm;  // RR: base op= r
      e->k = AluKind((op & 070) >> 3, reg ? RR : RM, lg);
      return;
    case 0x081: case 0x083:
      e->k = AluKind(ModrmReg(rde), reg ? RI : MI, lg);
      return;
    case 0x005: case 0x00D: case 0x025: case 0x02D: case 0x035: case 0x03D:
      e->base = 0;
      e->k = AluKind((op & 070) >> 3, RI, lg);
      return;
    case 0x085:
      e->k = AluKind(8, reg ? RR : MR, lg);
      return;
    case 0x0A9:
      e->base = 0;
      e->k = AluKind(8, RI, lg);
      return;
    case 0x038: case 0x084:
      if (okr && okm) e->k = (op == 0x038 ? K_CMP_RR0 : K_TEST_RR0) + (reg ? RR : MR);
      return;
    case 0x03A:
      if (!okr || !okm) return;
      if (reg) e->base = r, e->r = rm;
      e->k = K_CMP_RR0 + (reg ? RR : RM);
      return;
    case 0x080:
      if (okm && ModrmReg(rde) == 7) e->k = K_CMP_RR0 + (reg ? RI : MI);
      return;
    case 0x03C: case 0x0A8:
      e->base = 0;
      e->k = (op == 0x03C ? K_CMP_RR0 : K_TEST_RR0) + RI;
      return;
    case 0x0F6:
      if (okm && !ModrmReg(rde)) e->k = K_TEST_RR0 + (reg ? RI : MI);
      return;
    case 0x0F7:
      sub = ModrmReg(rde);
      if (!sub) {
        e->k = AluKind(8, reg ? RI : MI, lg);
      } else if (reg && (sub == 2 || sub == 3)) {
        e->k = (sub == 2 ? K_NOT2 : K_NEG2) + w;
      }
      return;
    case 0x088:
      if (!okr || !okm) return;
      e->k = reg ? K_MOVB_RR : K_ST0;  // base = r
      return;
    case 0x08A:
      if (!okr || !okm) return;
      if (reg) e->base = r, e->r = rm;
      e->k = reg ? K_MOVB_RR : K_LD0;
      return;
    case 0x089:
      e->k = reg ? K_MOV_RR2 + w : K_ST2 + w;
      return;
    case 0x08B:
      if (reg) e->base = r, e->r = rm;
      e->k = reg ? K_MOV_RR2 + w : K_LD2 + w;
      return;
    case 0x08D:
      if (reg) return;
      e->base &= ~B_SEG;
      e->k = K_LEA2 + w;
      return;
    case 0x0C6:
      if (!ModrmReg(rde) && okm) e->k = reg ? K_MOVB_RI : K_STI0;
      return;
    case 0x0C7:
      if (!ModrmReg(rde)) e->k = (reg ? K_MOV_RI2 : K_STI2) + w;
      return;
    case 0x0B0 ... 0x0B7:
      if (!Rex(rde) && RexbSrm(rde) >= 4) return;
      e->base = RexbSrm(rde);
      e->k = K_MOVB_RI;
      return;
    case 0x0B8 ... 0x0BF:
      e->base = RexbSrm(rde);
      e->k = K_MOV_RI2 + w;
      return;
    case 0x1B6:
      if (okm) e->k = reg ? K_ZXB_R : K_ZXB_M;
      return;
    case 0x1B7:
      e->k = reg ? K_ZXW_R : K_ZXW_M;
      return;
    case 0x1BE:
      if (okm) e->k = (reg ? K_SXB_R2 : K_SXB_M2) + w;
      return;
    case 0x1BF:
      e->k = (reg ? K_SXW_R2 : K_SXW_M2) + w;
      return;
    case 0x063:
      if (Rexw(rde)) e->k = reg ? K_SXD_R : K_SXD_M;
      return;
    case 0x050 ... 0x057:
      e->r = RexbSrm(rde);
      e->k = K_PUSH;
      return;
    case 0x058 ... 0x05F:
      e->r = RexbSrm(rde);
      e->k = K_POP;
      return;
    case 0x070 ... 0x07F:
    case 0x180 ... 0x18F:
      e->k = K_JCC + (op & 15);
      return;
    case 0x0E9: case 0x0EB:
      e->k = K_JMP;
      return;
    case 0x0E8:
      e->k = K_CALL;
      return;
    case 0x0C3:
      e->k = K_RET;
      return;
    case 0x0C9:
      e->k = K_LEAVE;
      return;
    case 0x0D1: case 0x0C1:
      sub = ModrmReg(rde);
      cnt = (op == 0x0D1 ? 1 : x->op.uimm0) & (lg == 3 ? 63 : 31);
      if (!reg || !cnt) return;
      e->r = cnt;
      if (sub == 4) e->k = K_SHL2 + w;
      if (sub == 5) e->k = K_SHR2 + w;
      if (sub == 7) e->k = K_SAR2 + w;
      return;
    case 0x0FF:
      switch (ModrmReg(rde)) {
        case 0:
          e->k = (reg ? K_INC_R2 : K_INC_M2) + w;
          return;
        case 1:
          e->k = (reg ? K_DEC_R2 : K_DEC_M2) + w;
          return;
        case 2:
          e->k = reg ? K_CALL_R : K_CALL_M;
          return;
        case 4:
          e->k = reg ? K_JMP_R : K_JMP_M;
          return;
        case 6:
          if (reg) e->r = rm;
          e->k = reg ? K_PUSH : K_PUSH_M;
          return;
        default:
          return;
      }
    case 0x140 ... 0x14F:
      e->k = (reg ? K_CMOV_R2 : K_CMOV_M2) + w;
      return;
    case 0x190 ... 0x19F:
      if (!okm) return;
      e->k = reg ? K_SETCC : K_SETCC_M;
      return;
    case 0x098:
      e->k = lg == 3 ? K_CDQE : K_CWDE;
      return;
    case 0x099:
      e->k = lg == 3 ? K_CQO : K_CDQ;
      return;
    default:
      return;
  }
}

// may FastRun leave it to the handler?
bool FastFull(const struct FastInsn *e) {
  return e->k == K_SLOW || e->k == K_X_LD || e->k == K_X_LDA || e->k == K_X_ST || e->k == K_X_STA;
}

void FastClassify(const struct XedDecodedInst *x, struct FastInsn *e) {
  memset(e, 0, sizeof(*e));
  if (!FastOn()) return;
  Classify(x, e);
  if (!e->k) return;
  e->len = Oplength(x->op.rde);
  e->cc = Opcode(x->op.rde) & 15;
  if (e->k == K_MOV_RI2 || e->k == K_MOV_RI3) {
    e->imm64 = x->op.uimm0;
  } else {
    e->disp = x->op.disp;
    e->imm = x->op.uimm0;
    if (e->disp != x->op.disp || (u64)(i64)e->imm != x->op.uimm0) e->k = K_SLOW;
  }
}

// e's work without its flags, if there is a form for that
static void DropFlags(struct FastInsn *e) {
  u8 r;
  switch (e->k) {
#define DROP(n, f)                                                              \
  case K_##n##_##f##2: e->k = K_##n##_##f##2N; return;                          \
  case K_##n##_##f##3: e->k = K_##n##_##f##3N; return;
    NOFLAGS(DROP)
#undef DROP
#define DROP(k_) case k_: e->k = k_##N; return;
    DROP(K_SHL2) DROP(K_SHL3) DROP(K_SHR2) DROP(K_SHR3) DROP(K_SAR2) DROP(K_SAR3)
#undef DROP
    case K_ADD_RR2: case K_ADD_RR3:
      r = e->base;
      e->sx = e->r << 2;
      e->disp = 0;
      break;
    case K_ADD_RI2: case K_ADD_RI3:
      r = e->base;
      e->sx = SX_NONE;
      e->disp = e->imm;
      break;
    case K_SUB_RI2: case K_SUB_RI3:
      if (e->imm == INT32_MIN) return;
      r = e->base;
      e->sx = SX_NONE;
      e->disp = -e->imm;
      break;
    case K_INC_R2: case K_INC_R3: case K_DEC_R2: case K_DEC_R3:
      r = e->base;
      e->sx = SX_NONE;
      e->disp = e->k <= K_INC_R3 ? 1 : -1;
      break;
    default:
      return;
  }
  e->k = e->k == K_ADD_RR2 || e->k == K_ADD_RI2 || e->k == K_SUB_RI2 || e->k == K_INC_R2 ||
                 e->k == K_DEC_R2
             ? K_LEA2
             : K_LEA3;
  e->r = r;
}

// Looks at a whole block: flags that are set again before anything can read them needn't be
// computed, and a comparison runs with the jump after it.
void FastFinish(struct FastInsn *f, unsigned n) {
  unsigned i;
  bool cf = true, rest = true;  // wanted by what follows
  struct FastInsn *e;
  for (i = n; i--;) {
    e = f + i;
    if (e->k >= K_INC_R2 && e->k <= K_DEC_M3) {  // (they leave CF)
      if (!rest) DropFlags(e);
      rest = false;
    } else if ((e->k >= K_ADD_RR2 && e->k <= K_TEST_MI0) || e->k == K_NEG2 || e->k == K_NEG3 ||
               (e->k >= K_SHL2 && e->k <= K_SAR3)) {
      if (!rest && !cf) DropFlags(e);
      rest = cf = false;
    } else if (e->k == K_SLOW || e->k >= K_JCC || (e->k >= K_CMOV_R2 && e->k <= K_SETCC_M)) {
      rest = cf = true;
    }
    if (i + 1 < n && (e[1].k == K_JCC + 4 || e[1].k == K_JCC + 5)) {
      switch (e->k) {
#define PAIR(n_, f_, lg) case K_##n_##_##f_##lg: e->k = K_##n_##_##f_##lg##J; break;
        PAIRS(PAIR)
#undef PAIR
        default: break;
      }
    }
  }
}

// ---- running them ----

#define REG(i)   (((a64 *)m->beg)[i])
#define LIKELY(x)   __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

static inline struct JitTlb *Tlb(struct BlockCache *bc, u64 va) {
  return bc->tlb + ((va >> 12 ^ va >> (12 + BLINK_JIT_TLB_MIX)) & (BLINK_JIT_TLB - 1));
}

static dontinline u64 LoadMiss(struct Machine *m, struct FastInsn *e, u64 ip, u64 va, u32 lg) {
  m->ip = ip;  // as the interpreter has them, for a fault
  m->xedd = (struct XedDecodedInst *)m->opcache->icache;  // (some instruction)
  m->oplen = e->len;
  return JitLoad(m, va, lg);
}
static dontinline void StoreMiss(struct Machine *m, struct FastInsn *e, u64 ip, u64 va, u32 lg,
                                 u64 x) {
  m->ip = ip;
  m->xedd = (struct XedDecodedInst *)m->opcache->icache;  // (some instruction)
  m->oplen = e->len;
  JitStore(m, va, lg, x);
}

// (a program's aligned accesses are ordered ones where the host would reorder: see HostReorders)
static inline u64 HostLoad(const u8 *p, u32 lg, bool order) {
  if (order && !((uintptr_t)p & ((1u << lg) - 1))) {
    switch (lg) {
      case 0: return atomic_load_explicit((const _Atomic(u8) *)p, memory_order_acquire);
      case 1: return atomic_load_explicit((const _Atomic(u16) *)p, memory_order_acquire);
      case 2: return atomic_load_explicit((const _Atomic(u32) *)p, memory_order_acquire);
      default: return atomic_load_explicit((const _Atomic(u64) *)p, memory_order_acquire);
    }
  }
  switch (lg) {
    case 0: return *p;
    case 1: { u16 x; memcpy(&x, p, 2); return x; }
    case 2: { u32 x; memcpy(&x, p, 4); return x; }
    default: { u64 x; memcpy(&x, p, 8); return x; }
  }
}
static inline void HostStore(u8 *p, u32 lg, bool order, u64 v) {
  if (order && !((uintptr_t)p & ((1u << lg) - 1))) {
    switch (lg) {
      case 0: atomic_store_explicit((_Atomic(u8) *)p, v, memory_order_release); return;
      case 1: atomic_store_explicit((_Atomic(u16) *)p, v, memory_order_release); return;
      case 2: atomic_store_explicit((_Atomic(u32) *)p, v, memory_order_release); return;
      default: atomic_store_explicit((_Atomic(u64) *)p, v, memory_order_release); return;
    }
  }
  switch (lg) {
    case 0: *p = v; return;
    case 1: { u16 x = v; memcpy(p, &x, 2); return; }
    case 2: { u32 x = v; memcpy(p, &x, 4); return; }
    default: memcpy(p, &v, 8); return;
  }
}

static inline u32 Zsp(u64 z, u32 lg) {
  return (u32)!z << FLAGS_ZF | (u32)(z >> ((8u << lg) - 1)) << FLAGS_SF | (u32)z << FLAGS_LP;
}
static inline u32 FlAdd(u32 f, u64 x, u64 y, u64 z, u32 lg) {
  return (f & ~kArith) | Zsp(z, lg) | (z < y) | (u32)((z & 15) < (y & 15)) << FLAGS_AF |
         (u32)(((z ^ x) & (z ^ y)) >> ((8u << lg) - 1) & 1) << FLAGS_OF;
}
static inline u32 FlSub(u32 f, u64 x, u64 y, u64 z, u32 lg) {
  return (f & ~kArith) | Zsp(z, lg) | (x < y) | (u32)((x & 15) < (z & 15)) << FLAGS_AF |
         (u32)(((x ^ y) & (z ^ x)) >> ((8u << lg) - 1) & 1) << FLAGS_OF;
}
static inline u32 FlLogic(u32 f, u64 z, u32 lg) {
  return (f & ~kArith) | Zsp(z, lg);
}
static inline bool Cond(u32 f, unsigned cc) {
  bool c;
  switch (cc >> 1) {
    case 0: c = f >> FLAGS_OF & 1; break;
    case 1: c = f & 1; break;
    case 2: c = f >> FLAGS_ZF & 1; break;
    case 3: c = (f >> FLAGS_ZF | f) & 1; break;
    case 4: c = f >> FLAGS_SF & 1; break;
    case 5: c = ~__builtin_popcount(f >> FLAGS_LP) & 1; break;
    case 6: c = (f >> FLAGS_SF ^ f >> FLAGS_OF) & 1; break;
    default: c = ((f >> FLAGS_SF ^ f >> FLAGS_OF) | f >> FLAGS_ZF) & 1; break;
  }
  return c ^ (cc & 1);
}

static inline u64 Mask(u64 x, u32 lg) {
  return lg == 3 ? x : lg == 2 ? (u32)x : lg == 1 ? (u16)x : (u8)x;
}

// Runs from instruction i of *pb. Returns the index (in *pb) of one it doesn't know, with
// m->ip there; or -1: m->ip is elsewhere, or something wants the dispatcher's attention;
// or -2: m->ip is at a block that is translated, or not decoded yet, and nothing else is up.
int FastRun(struct Machine *m, struct BlockCache *bc, struct Block **pb, unsigned i) {
  static int sorder = -1;
  struct Block *b = *pb;
  struct FastInsn *e = b->f + i, *end = b->f + b->n;
  struct JitTlb *t;
  struct JitEntry *j;
  u64 ip, va, x, y, z;
  u32 h, f;
  u16 *heat;
  bool order;
  const unsigned hot = JitHot();
  if (sorder < 0) sorder = JitHostReorders();
  order = sorder;
  if (UNLIKELY(atomic_load_explicit(&m->invalidated, memory_order_acquire))) {
    atomic_exchange(&m->invalidated, false);  // before the reset (see memory.c)
    ResetTlb(m);
  }
  ip = m->ip;

#define EA()                                                                    \
  do {                                                                          \
    unsigned b_ = e->base & 31;                                                 \
    va = (i64)e->disp;                                                           \
    if (LIKELY(b_ < 16)) va += REG(b_);                                         \
    else if (b_ == B_RIP) va += ip;                                             \
    if (e->sx != SX_NONE) va += REG(e->sx >> 2) << (e->sx & 3);                 \
    if (UNLIKELY(e->base & B_SEG)) va += m->seg[e->seg - 1].base;     \
  } while (0)
#define LOAD(dst, lg)                                                           \
  do {                                                                          \
    t = Tlb(bc, va);                                                            \
    if (LIKELY((u64)t->rtag == ((va + (1u << (lg)) - 1) & -4096))) {            \
      dst = HostLoad((u8 *)(uintptr_t)((u32)va + t->delta), lg, order);         \
    } else {                                                                    \
      dst = LoadMiss(m, e, ip, va, lg);                                         \
    }                                                                           \
  } while (0)
// (a page with code is never in the table for writing: what a store may stop is looked at below)
#define STORE(lg, v, after)                                                     \
  do {                                                                          \
    t = Tlb(bc, va);                                                            \
    if (LIKELY((u64)t->wtag == ((va + (1u << (lg)) - 1) & -4096))) {            \
      HostStore((u8 *)(uintptr_t)((u32)va + t->delta), lg, order, v);           \
      after;                                                                    \
    } else {                                                                    \
      StoreMiss(m, e, ip, va, lg, v);                                           \
      after;                                                                    \
      if (atomic_load_explicit(&m->opcache->invalidated, memory_order_acquire)) goto leave; \
    }                                                                           \
  } while (0)
#define PUSH(v, after)                                                          \
  do {                                                                          \
    va = REG(4) - 8;                                                            \
    STORE(3, v, REG(4) = va; after);                                            \
  } while (0)
#define SETB(r_, v) (REG(r_) = (REG(r_) & ~(u64)0xff) | ((v) & 0xff))
#define NEXT                                                                    \
  {                                                                             \
    ++e;                                                                        \
    continue;                                                                   \
  }

#define F_ADD(lg)  z = Mask(x + y, lg), f = FlAdd(m->flags, x, y, z, lg)
#define F_SUB(lg)  z = Mask(x - y, lg), f = FlSub(m->flags, x, y, z, lg)
#define F_CMP(lg)  F_SUB(lg)
#define F_OR(lg)   z = x | y, f = FlLogic(m->flags, z, lg)
#define F_AND(lg)  z = x & y, f = FlLogic(m->flags, z, lg)
#define F_TEST(lg) F_AND(lg)
#define F_XOR(lg)  z = x ^ y, f = FlLogic(m->flags, z, lg)

#define GET_RR(lg) x = Mask(REG(e->base), lg), y = Mask(REG(e->r), lg)
#define GET_RI(lg) x = Mask(REG(e->base), lg), y = Mask((u64)(i64)e->imm, lg)
#define GET_RM(lg) EA(); LOAD(y, lg); x = Mask(REG(e->r), lg)
#define GET_MR(lg) EA(); LOAD(x, lg); y = Mask(REG(e->r), lg)
#define GET_MI(lg) EA(); LOAD(x, lg); y = Mask((u64)(i64)e->imm, lg)
#define PUT_RR(lg) m->flags = f, REG(e->base) = z
#define PUT_RI(lg) PUT_RR(lg)
#define PUT_RM(lg) m->flags = f, REG(e->r) = z
#define PUT_MR(lg) STORE(lg, z, m->flags = f)
#define PUT_MI(lg) PUT_MR(lg)
#define WR(n, form, lg)                                                         \
  case K_##n##_##form##lg:                                                      \
    GET_##form(lg);                                                             \
    F_##n(lg);                                                                  \
    PUT_##form(lg);                                                             \
    NEXT;
#define RD(n, form, lg)                                                         \
  case K_##n##_##form##lg:                                                      \
    GET_##form(lg);                                                             \
    F_##n(lg);                                                                  \
    m->flags = f;                                                               \
    NEXT;

  for (;;) {
    if (UNLIKELY(e == end)) goto next_block;
    if (e->k == K_SLOW) {
      m->ip = ip;
      *pb = b;
      return e - b->f;
    }
    ip += e->len;
    switch (e->k) {
      FORMS(WR, ADD)
      FORMS(WR, OR)
      FORMS(WR, AND)
      FORMS(WR, SUB)
      FORMS(WR, XOR)
      FORMS(RD, CMP)
      FORMS(RD, TEST)
#define PUT_NRR(lg) REG(e->base) = z
#define PUT_NRI(lg) REG(e->base) = z
#define PUT_NRM(lg) REG(e->r) = z
#define V_ADD x + y
#define V_SUB x - y
#define V_AND x & y
#define V_OR  x | y
#define V_XOR x ^ y
#define NOFLAG(n, form)                                                         \
  case K_##n##_##form##2N: GET_##form(2); z = (u32)(V_##n); PUT_N##form(2); NEXT; \
  case K_##n##_##form##3N: GET_##form(3); z = V_##n; PUT_N##form(3); NEXT;
      NOFLAGS(NOFLAG)
#define PAIR(n, form, lg)                                                       \
  case K_##n##_##form##lg##J:                                                   \
    GET_##form(lg);                                                             \
    F_##n(lg);                                                                  \
    m->flags = f;                                                               \
    ++e;                                                                        \
    ip += e->len;                                                               \
    if (!z ^ (e->cc & 1)) {                                                     \
      ip += (i64)e->disp;                                                       \
      goto next_block;                                                          \
    }                                                                           \
    NEXT;
      PAIRS(PAIR)
      RD(CMP, RR, 0) RD(CMP, RM, 0) RD(CMP, MR, 0) RD(CMP, RI, 0) RD(CMP, MI, 0)
      RD(TEST, RR, 0) RD(TEST, RM, 0) RD(TEST, MR, 0) RD(TEST, RI, 0) RD(TEST, MI, 0)
      case K_MOV_RR2: REG(e->base) = (u32)REG(e->r); NEXT;
      case K_MOV_RR3: REG(e->base) = REG(e->r); NEXT;
      case K_LD0: EA(); LOAD(x, 0); SETB(e->r, x); NEXT;
      case K_LD2: EA(); LOAD(x, 2); REG(e->r) = x; NEXT;
      case K_LD3: EA(); LOAD(x, 3); REG(e->r) = x; NEXT;
      case K_ST0: EA(); STORE(0, REG(e->r), ); NEXT;
      case K_ST1: EA(); STORE(1, REG(e->r), ); NEXT;
      case K_ST2: EA(); STORE(2, REG(e->r), ); NEXT;
      case K_ST3: EA(); STORE(3, REG(e->r), ); NEXT;
      case K_MOV_RI2: REG(e->base) = (u32)e->imm64; NEXT;
      case K_MOV_RI3: REG(e->base) = e->imm64; NEXT;
      case K_STI0: EA(); STORE(0, (u64)(i64)e->imm, ); NEXT;
      case K_STI2: EA(); STORE(2, (u64)(i64)e->imm, ); NEXT;
      case K_STI3: EA(); STORE(3, (u64)(i64)e->imm, ); NEXT;
      case K_MOVB_RR: SETB(e->base, REG(e->r)); NEXT;
      case K_MOVB_RI: SETB(e->base, (u64)(i64)e->imm); NEXT;
      case K_ZXB_R: REG(e->r) = (u8)REG(e->base); NEXT;
      case K_ZXW_R: REG(e->r) = (u16)REG(e->base); NEXT;
      case K_ZXB_M: EA(); LOAD(x, 0); REG(e->r) = x; NEXT;
      case K_ZXW_M: EA(); LOAD(x, 1); REG(e->r) = x; NEXT;
      case K_SXD_R: REG(e->r) = (i64)(i32)REG(e->base); NEXT;
      case K_SXD_M: EA(); LOAD(x, 2); REG(e->r) = (i64)(i32)x; NEXT;
      case K_SXB_R2: REG(e->r) = (u32)(i8)REG(e->base); NEXT;
      case K_SXB_R3: REG(e->r) = (i64)(i8)REG(e->base); NEXT;
      case K_SXW_R2: REG(e->r) = (u32)(i16)REG(e->base); NEXT;
      case K_SXW_R3: REG(e->r) = (i64)(i16)REG(e->base); NEXT;
      case K_SXB_M2: EA(); LOAD(x, 0); REG(e->r) = (u32)(i8)x; NEXT;
      case K_SXB_M3: EA(); LOAD(x, 0); REG(e->r) = (i64)(i8)x; NEXT;
      case K_SXW_M2: EA(); LOAD(x, 1); REG(e->r) = (u32)(i16)x; NEXT;
      case K_SXW_M3: EA(); LOAD(x, 1); REG(e->r) = (i64)(i16)x; NEXT;
      case K_LEA2: EA(); REG(e->r) = (u32)va; NEXT;
      case K_LEA3: EA(); REG(e->r) = va; NEXT;
      case K_PUSH: x = REG(e->r); PUSH(x, ); NEXT;
      case K_PUSH_M: EA(); LOAD(x, 3); PUSH(x, ); NEXT;
      case K_POP: va = REG(4); LOAD(x, 3); REG(4) = va + 8; REG(e->r) = x; NEXT;
      case K_LEAVE: va = REG(5); LOAD(x, 3); REG(4) = va + 8; REG(5) = x; NEXT;
      case K_CALL: PUSH(ip, ip += (i64)e->disp); goto next_block;
      case K_JMP: ip += (i64)e->disp; goto next_block;
      case K_RET: va = REG(4); LOAD(x, 3); REG(4) = va + 8; ip = x; goto next_block;
      case K_CALL_R: x = REG(e->base); PUSH(ip, ip = x); goto next_block;
      case K_CALL_M: EA(); LOAD(x, 3); PUSH(ip, ip = x); goto next_block;
      case K_JMP_R: ip = REG(e->base); goto next_block;
      case K_JMP_M: EA(); LOAD(x, 3); ip = x; goto next_block;
#define INCDEC(R, M, F, op_, lg)                                                \
  case R:                                                                       \
    x = Mask(REG(e->base), lg), y = 1, z = Mask(x op_ 1, lg);                   \
    m->flags = (F(m->flags, x, y, z, lg) & ~CF) | (m->flags & CF);              \
    REG(e->base) = z;                                                           \
    NEXT;                                                                       \
  case M:                                                                       \
    EA();                                                                       \
    LOAD(x, lg);                                                                \
    y = 1, z = Mask(x op_ 1, lg);                                               \
    f = (F(m->flags, x, y, z, lg) & ~CF) | (m->flags & CF);                     \
    STORE(lg, z, m->flags = f);                                                 \
    NEXT;
      INCDEC(K_INC_R2, K_INC_M2, FlAdd, +, 2)
      INCDEC(K_INC_R3, K_INC_M3, FlAdd, +, 3)
      INCDEC(K_DEC_R2, K_DEC_M2, FlSub, -, 2)
      INCDEC(K_DEC_R3, K_DEC_M3, FlSub, -, 3)
      case K_NEG2: x = 0, y = (u32)REG(e->base); F_SUB(2); PUT_RR(2); NEXT;
      case K_NEG3: x = 0, y = REG(e->base); F_SUB(3); PUT_RR(3); NEXT;
      case K_NOT2: REG(e->base) = (u32)~REG(e->base); NEXT;
      case K_NOT3: REG(e->base) = ~REG(e->base); NEXT;
#define SHIFT(K, lg, Z, C, O)                                                   \
  case K:                                                                       \
    x = Mask(REG(e->base), lg), y = e->r;                                       \
    z = Mask(Z, lg);                                                            \
    h = (C) & 1;                                                                \
    m->flags = (m->flags & ~kArith) | Zsp(z, lg) | h | (u32)((O) & 1) << FLAGS_OF; \
    REG(e->base) = z;                                                           \
    NEXT;
      SHIFT(K_SHL2, 2, x << y, x >> (32 - y), (z >> 31) ^ h)
      SHIFT(K_SHL3, 3, x << y, x >> (64 - y), (z >> 63) ^ h)
      SHIFT(K_SHR2, 2, x >> y, x >> (y - 1), (z << 1 ^ z) >> 31)
      SHIFT(K_SHR3, 3, x >> y, x >> (y - 1), (z << 1 ^ z) >> 63)
      SHIFT(K_SAR2, 2, (u64)((i64)(i32)x >> y), (u64)((i64)(i32)x >> (y - 1)), 0)
      SHIFT(K_SAR3, 3, (u64)((i64)x >> y), (u64)((i64)x >> (y - 1)), 0)
#define SHIFTN(K, lg, Z)                                                        \
  case K: x = Mask(REG(e->base), lg), y = e->r; REG(e->base) = Mask(Z, lg); NEXT;
      SHIFTN(K_SHL2N, 2, x << y)
      SHIFTN(K_SHL3N, 3, x << y)
      SHIFTN(K_SHR2N, 2, x >> y)
      SHIFTN(K_SHR3N, 3, x >> y)
      SHIFTN(K_SAR2N, 2, (u64)((i64)(i32)x >> y))
      SHIFTN(K_SAR3N, 3, (u64)((i64)x >> y))
#define CC() Cond(m->flags, e->cc)
      case K_CMOV_R2: REG(e->r) = (u32)(CC() ? REG(e->base) : REG(e->r)); NEXT;
      case K_CMOV_R3: if (CC()) REG(e->r) = REG(e->base); NEXT;
      case K_CMOV_M2: EA(); LOAD(x, 2); REG(e->r) = CC() ? x : (u32)REG(e->r); NEXT;
      case K_CMOV_M3: EA(); LOAD(x, 3); if (CC()) REG(e->r) = x; NEXT;
      case K_SETCC: x = CC(); SETB(e->base, x); NEXT;
      case K_SETCC_M: EA(); STORE(0, CC(), ); NEXT;
      case K_CDQ: REG(2) = (u32)((i32)REG(0) >> 31); NEXT;
      case K_CQO: REG(2) = (i64)REG(0) >> 63; NEXT;
      case K_CWDE: REG(0) = (u32)(i16)REG(0); NEXT;
      case K_CDQE: REG(0) = (i64)(i32)REG(0); NEXT;
      case K_NOP: NEXT;
      case K_X_RR: {
        a64 *d = (a64 *)m->xmm[e->r], *s = (a64 *)m->xmm[e->base];
        x = s[0], y = s[1];
        d[0] = x, d[1] = y;
        NEXT;
      }
      case K_X_XOR: {
        a64 *d = (a64 *)m->xmm[e->r], *s = (a64 *)m->xmm[e->base];
        x = s[0], y = s[1];
        d[0] ^= x, d[1] ^= y;
        NEXT;
      }
      case K_X_LD:
      case K_X_LDA: {
        a64 *d = (a64 *)m->xmm[e->r];
        EA();
        t = Tlb(bc, va);
        if (UNLIKELY((u64)t->rtag != ((va + 15) & -4096)) || (e->k == K_X_LDA && (va & 15))) goto miss_r;
        memcpy(&x, (u8 *)(uintptr_t)((u32)va + t->delta), 8);
        memcpy(&y, (u8 *)(uintptr_t)((u32)va + t->delta) + 8, 8);
        d[0] = x, d[1] = y;
        NEXT;
      }
      case K_X_ST:
      case K_X_STA: {
        a64 *s = (a64 *)m->xmm[e->r];
        EA();
        t = Tlb(bc, va);
        if (UNLIKELY((u64)t->wtag != ((va + 15) & -4096)) || (e->k == K_X_STA && (va & 15))) goto miss_w;
        x = s[0], y = s[1];
        memcpy((u8 *)(uintptr_t)((u32)va + t->delta), &x, 8);
        memcpy((u8 *)(uintptr_t)((u32)va + t->delta) + 8, &y, 8);
        NEXT;
      }
#define JCC(cc)                                                                 \
  case K_JCC + cc:                                                              \
    if (Cond(m->flags, cc)) {                                                   \
      ip += (i64)e->disp;                                                        \
      goto next_block;                                                          \
    }                                                                           \
    NEXT;
      JCC(0) JCC(1) JCC(2) JCC(3) JCC(4) JCC(5) JCC(6) JCC(7)
      JCC(8) JCC(9) JCC(10) JCC(11) JCC(12) JCC(13) JCC(14) JCC(15)
      default:
        __builtin_unreachable();
    }
  miss_r:  // the handler does this one; the table has the page next time
    ip -= e->len;
    m->ip = ip;
    if ((va & 4095) <= 4080) WalijitTouch(m, va, false);
    *pb = b;
    return e - b->f;
  miss_w:
    ip -= e->len;
    m->ip = ip;
    if ((va & 4095) <= 4080) WalijitTouch(m, va, true);
    *pb = b;
    return e - b->f;
  next_block:
    m->ip = ip;
    if (UNLIKELY(atomic_load_explicit(&m->attention, memory_order_acquire) ||
                 atomic_load_explicit(&m->invalidated, memory_order_acquire) ||
                 atomic_load_explicit(&m->opcache->invalidated, memory_order_acquire) ||
                 bc->epoch != atomic_load_explicit(&g_jitepoch, memory_order_relaxed))) {
      return -1;
    }
    b = BlockSlot(bc, ip);
    if (b->pc != ip || b->gen != bc->gen) return -2;
    if (b->jit) {  // queued once: translated by now?
      j = bc->jit + ((ip ^ (ip >> 13)) & bc->jmask);
      if (j->pc == ip && j->slot > 0 && j->gen == bc->gen) return -2;
    }
    if (b->jit >= 0) {
      heat = bc->heat + ((ip ^ (ip >> 13)) & (BLINK_JIT_ENTRIES - 1));
      if (*heat + 1u >= hot) return -1;  // the dispatcher counts this run, and queues it
      ++*heat;
    }
    e = b->f, end = e + b->n;
    continue;
  leave:
    m->ip = ip;
    return -1;
  }
}

#endif /* BLINK_BLOCKCACHE && BLINK_WASMJIT */
