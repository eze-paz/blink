/*-*- mode:c;indent-tabs-mode:nil;c-basic-offset:2;tab-width:8;coding:utf-8 -*-│
│ vi: set et ft=c ts=2 sts=2 sw=2 fenc=utf-8                               :vi │
╚─────────────────────────────────────────────────────────────────────────────*/
#include <float.h>
#include <math.h>
#include <string.h>

#include "blink/bitscan.h"
#include "blink/builtin.h"
#include "blink/bus.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/fround.h"
#include "blink/machine.h"
#include "blink/macros.h"
#include "blink/modrm.h"
#include "blink/pun.h"
#include "blink/rde.h"
#include "blink/tsan.h"
#include "blink/x86.h"

/**
 * @fileoverview AVX, AVX2, FMA3 and F16C (walios).
 *
 * The decoder moves VEX encodings to the opcode maps 5, 6 and 7 (VEX map 1, 2
 * and 3), so nothing that looks for a legacy opcode sees them, except for the
 * general register ones (BMI1, BMI2), which stay in maps 2 and 3. All of maps
 * 5 to 7 comes here.
 *
 * The low half of a ymm register is m->xmm[i], the high half m->ymmh[i]. Legacy
 * SSE instructions leave the high half alone; every VEX one that writes a
 * register sets it, to zero when the operation is 128 bits wide.
 *
 * What AVX only widened runs the SSE handler once per 128-bit lane (Bridge).
 */

#ifndef DISABLE_BMI2

typedef u8 v32qu __attribute__((__vector_size__(32), __aligned__(16)));
typedef i8 v32qi_ __attribute__((__vector_size__(32), __aligned__(16)));
typedef u16 v16hu __attribute__((__vector_size__(32), __aligned__(16)));
typedef i16 v16hi_ __attribute__((__vector_size__(32), __aligned__(16)));
typedef u32 v8su __attribute__((__vector_size__(32), __aligned__(16)));
typedef i32 v8si_ __attribute__((__vector_size__(32), __aligned__(16)));
typedef u64 v4du __attribute__((__vector_size__(32), __aligned__(16)));
typedef i64 v4di_ __attribute__((__vector_size__(32), __aligned__(16)));

union Vec {
  u8 b[32];
  u16 w[16];
  u32 d[8];
  u64 q[4];
  float f[8];
  double g[4];
  v32qu B;
  v32qi_ SB;
  v16hu W;
  v16hi_ SW;
  v8su D;
  v8si_ SD;
  v4du Q;
  v4di_ SQ;
};

static inline void GetVec(struct Machine *m, int i, union Vec *v) {
  memcpy(v->b, m->xmm[i], 16);
  memcpy(v->b + 16, m->ymmh[i], 16);
}

static inline void PutVec(struct Machine *m, int i, const union Vec *v, int n) {
  memcpy(m->xmm[i], v->b, 16);
  if (n == 32) {
    memcpy(m->ymmh[i], v->b + 16, 16);
  } else {
    memset(m->ymmh[i], 0, 16);
  }
}

static inline void CopyN(u8 *d, const u8 *s, int n) {
  switch (n) {
    case 1: *d = *s; break;
    case 2: memcpy(d, s, 2); break;
    case 4: memcpy(d, s, 4); break;
    case 8: memcpy(d, s, 8); break;
    case 16: memcpy(d, s, 16); break;
    default: memcpy(d, s, 32); break;
  }
}

// the r/m operand: a whole register, or n bytes of memory and zeros
static inline void LoadRm(P, union Vec *y, int n) {
  if (IsModrmRegister(rde)) {
    GetVec(m, RexbRm(rde), y);
  } else {
    u8 *p = ComputeReserveAddressRead(A, n);
    if (n != 32) memset(y, 0, 32);
    IGNORE_RACES_START();
    CopyN(y->b, p, n);
    IGNORE_RACES_END();
  }
}

static void StoreMem(P, const u8 *s, int n) {
  u8 *p = ComputeReserveAddressWrite(A, n);
  IGNORE_RACES_START();
  CopyN(p, s, n);
  IGNORE_RACES_END();
}

static void CheckAligned(P, int n) {
  i64 v;
  if (!IsModrmRegister(rde) && ((v = ComputeAddress(A)) & (n - 1))) {
    ThrowSegmentationFault(m, v);
  }
}

////////////////////////////////////////////////////////////////////////////////
// the SSE handlers

#define kKeepRde                                                               \
  ((u64)3 << 51 | (u64)0xff << 40 | (u64)0xf << 53 | (u64)3 << 57 | 3u << 28 | \
   3u << 26 | 3u << 24 | 7u << 12 | 1u << 5)

static inline u64 LegacyMap(u64 rde) {
  return (u64)(Opmap(rde) - XED_VEX_MAP) << 48;
}

// one lane: d = d op y, or d = op y. Nothing in here can fault: both operands
// are registers, xmm0 and xmm1, borrowed for the time of the call.
static void Bridge(struct Machine *m, u64 rde, int reg, int rm, u64 uimm0,
                   u8 d[16], const u8 y[16]) {
  u8 save[2][16];
  nexgen32e_f f;
#ifndef DISABLE_JIT
  void *jb = m->path.jb;
  m->path.jb = 0;  // the handler mustn't add to the path what it does here
#endif
  rde = (rde & kKeepRde) | LegacyMap(rde) | 3u << 22 | rm << 7 | reg;
  f = GetOp(Mopcode(rde));
  memcpy(save, m->xmm, 32);
  memcpy(m->xmm[0], d, 16);
  memcpy(m->xmm[1], y, 16);
  f(m, rde, 0, uimm0);
  memcpy(d, m->xmm[0], 16);
  memcpy(m->xmm, save, 32);
#ifndef DISABLE_JIT
  m->path.jb = (struct JitBlock *)jb;
#endif
}

static void Lanes(struct Machine *m, u64 rde, u64 uimm0, union Vec *x,
                  const union Vec *y, int n) {
  int i;
  for (i = 0; i < n; i += 16) {
    Bridge(m, rde, 0, 1, uimm0, x->b + i, y->b + i);
  }
}

// the SSE instruction itself, with its own operands (general registers, memory)
static void Legacy(P) {
  nexgen32e_f f;
#ifndef DISABLE_JIT
  void *jb;
  if (!IsModrmRegister(rde)) ComputeReserveAddressRead(A, 1);  // may fault
  jb = m->path.jb;
  m->path.jb = 0;
#endif
  rde = (rde & ~((u64)7 << 48 | (u64)15 << 60 | (u64)1 << 30)) | LegacyMap(rde);
  f = GetOp(Mopcode(rde));
  f(A);
#ifndef DISABLE_JIT
  m->path.jb = (struct JitBlock *)jb;
#endif
}

////////////////////////////////////////////////////////////////////////////////
// fused multiply-add

static int SignOf(double e) {
  return (e > 0) - (e < 0);
}

static bool Upward(int err, bool neg, int rc) {  // is the result to be moved?
  return rc == 1 ? err < 0 : rc == 2 ? err > 0 : neg ? err > 0 : err < 0;
}

// a * b + c, or with either sign flipped. x86 returns the first NaN of a, b, c.
static u32 FmaS(u32 a, u32 b, u32 c, u32 negab, u32 negc, int rc) {
  int err;
  double p, s, t, e, C;
  union FloatPun x, y, z, r;
  if ((a & 0x7fffffff) > 0x7f800000) return a | 0x00400000;
  if ((b & 0x7fffffff) > 0x7f800000) return b | 0x00400000;
  if ((c & 0x7fffffff) > 0x7f800000) return c | 0x00400000;
  x.i = a ^ negab;
  y.i = b;
  z.i = c ^ negc;
  r.f = fmaf(x.f, y.f, z.f);
  if ((r.i & 0x7fffffff) > 0x7f800000) return 0xffc00000;
  if (!rc || isinf(x.f) || isinf(y.f) || isinf(z.f)) return r.i;
  p = (double)x.f * y.f;  // exact
  C = z.f;
  if (isinf(r.f)) {
    if (rc == 3 || (rc == 1 && r.f > 0) || (rc == 2 && r.f < 0)) {
      r.f = copysignf(FLT_MAX, r.f);
    }
    return r.i;
  }
  s = p + C;
  t = s - p;
  e = (p - (s - t)) + (C - t);  // p + c == s + e
  t = s - (double)r.f;
  err = t ? SignOf(t) : SignOf(e);
  if (!err) {
    if (!r.f && !(p == 0 && C == 0 && signbit(p) == signbit(C))) {
      r.f = rc == 1 ? -0.f : 0.f;
    }
  } else if (Upward(err, !!signbit(r.f), rc)) {
    r.f = nextafterf(r.f, rc == 1 ? -INFINITY : rc == 2 ? INFINITY : 0.f);
  }
  return r.i;
}

static int Clz128(unsigned __int128 x) {
  return x >> 64 ? 63 - bsr((u64)(x >> 64)) : 127 - bsr((u64)x);
}

// x >> n, with a last bit that says whether anything but zeros went over the edge
static unsigned __int128 ShiftJam(unsigned __int128 x, int n) {
  if (!n) return x;
  if (n > 127) return !!x;
  return x >> n | !!(x << (128 - n));
}

// In integers: exact in every rounding mode and for subnormals, which the C
// library's isn't in wasm.
static u64 FmaD(u64 a, u64 b, u64 c, u64 negab, u64 negc, int rc) {
  bool neg, negp;
  int ea, eb, ec, ep, e, n;
  u64 ma, mb, mc, r, inf = (u64)0x7ff << 52, frac = ((u64)1 << 52) - 1;
  unsigned __int128 p, q, rem, half;
  if ((a << 1) > inf << 1) return a | 0x0008000000000000;
  if ((b << 1) > inf << 1) return b | 0x0008000000000000;
  if ((c << 1) > inf << 1) return c | 0x0008000000000000;
  a ^= negab;
  c ^= negc;
  negp = (a ^ b) >> 63;
  neg = c >> 63;
  if ((a & inf) == inf || (b & inf) == inf) {
    if (!(a << 1) || !(b << 1) || ((c << 1) == inf << 1 && neg != negp)) {
      return 0xfff8000000000000;  // 0 * inf, inf - inf
    }
    return (u64)negp << 63 | inf;
  }
  if ((c & inf) == inf) return c;
  ea = a >> 52 & 0x7ff, eb = b >> 52 & 0x7ff, ec = c >> 52 & 0x7ff;
  ma = (a & frac) | (u64)!!ea << 52;
  mb = (b & frac) | (u64)!!eb << 52;
  mc = (c & frac) | (u64)!!ec << 52;
  if (!ma || !mb) {
    if (mc) return c;
    return (u64)(neg == negp ? neg : rc == 1) << 63;
  }
  // both as a 128-bit integer with its highest bit at 125, times 2^e
  p = (unsigned __int128)ma * mb;
  ep = (ea ? ea : 1) + (eb ? eb : 1) - 2 * 1075;
  n = Clz128(p) - 2;
  p <<= n, ep -= n;
  q = mc;
  e = ep;
  if (mc) {
    ec = (ec ? ec : 1) - 1075;
    n = Clz128(q) - 2;
    q <<= n, ec -= n;
    if (ec > ep) {
      p = ShiftJam(p, ec - ep);
      e = ec;
    } else {
      q = ShiftJam(q, ep - ec);
    }
  }
  if (neg == negp || !mc) {
    p += q;
    neg = negp;
  } else if (p > q) {
    p -= q;
    neg = negp;
  } else if (p < q) {
    p = q - p;
  } else {
    return (u64)(rc == 1) << 63;
  }
  n = Clz128(p);
  p <<= n;
  e += 127 - n + 1023;  // the biased exponent
  if (e < 2047) {
    if (e <= 0) p = ShiftJam(p, 1 - e), e = 1;
    r = ((u64)(e - 1) << 52) + (u64)(p >> 75);
    half = (unsigned __int128)1 << 74;
    rem = p & (half * 2 - 1);
    switch (rc) {
      case 0: r += rem > half || (rem == half && (r & 1)); break;
      case 1: r += neg && rem; break;
      case 2: r += !neg && rem; break;
      default: break;
    }
  } else {
    r = rc == 3 || (rc == 1 && !neg) || (rc == 2 && neg) ? inf - 1 : inf;
  }
  return (u64)neg << 63 | r;
}

static void OpFma(P, int n) {
  bool sub, scalar;
  union Vec d, v, y, *a, *b, *c;
  int i, k, r = RexrReg(rde), op = Opcode(rde) & 15, rc = MxcsrRc(m);
  scalar = op >= 8 && (op & 1);
  k = scalar ? 1 : Rexw(rde) ? n / 8 : n / 4;
  LoadRm(A, &y, !scalar ? n : Rexw(rde) ? 8 : 4);
  GetVec(m, r, &d);
  GetVec(m, Vreg(rde), &v);
  switch (Opcode(rde) >> 4) {
    case 9: a = &d, b = &y, c = &v; break;   // 132
    case 10: a = &v, b = &d, c = &y; break;  // 213
    default: a = &v, b = &y, c = &d; break;  // 231
  }
  for (i = 0; i < k; ++i) {
    if (op < 8) {
      sub = (op == 6) ^ (i & 1);  // 6: addsub, 7: subadd
    } else {
      sub = !!(op & 2);
    }
    if (Rexw(rde)) {
      d.q[i] = FmaD(a->q[i], b->q[i], c->q[i], (u64)(op >= 12) << 63,
                    (u64)sub << 63, rc);
    } else {
      d.d[i] = FmaS(a->d[i], b->d[i], c->d[i], (u32)(op >= 12) << 31,
                    (u32)sub << 31, rc);
    }
  }
  PutVec(m, r, &d, scalar ? 16 : n);
}

////////////////////////////////////////////////////////////////////////////////
// half precision

static u32 HalfToFloat(u32 h) {
  int e;
  u32 s = (h & 0x8000) << 16, a = h & 0x7fff;
  if (a > 0x7c00) return s | 0x7fc00000 | (a & 0x3ff) << 13;
  if (a == 0x7c00) return s | 0x7f800000;
  if (a >= 0x400) return s | ((a << 13) + (112u << 23));
  if (!a) return s;
  for (e = 113; !(a & 0x400); --e) a <<= 1;
  return s | e << 23 | (a & 0x3ff) << 13;
}

static u32 FloatToHalf(u32 f, int rc) {
  bool neg = f >> 31;
  int e, shift;
  u32 s = f >> 16 & 0x8000, a = f & 0x7fffffff, sig, res, rem, half;
  if (a > 0x7f800000) return s | 0x7e00 | (a >> 13 & 0x3ff);
  if (a == 0x7f800000) return s | 0x7c00;
  e = (int)(a >> 23) - 112;
  sig = a >> 23 ? (a & 0x7fffff) | 0x800000 : a & 0x7fffff;
  if (e >= 31) {  // too large for any half
    if (rc == 3 || (rc == 1 && !neg) || (rc == 2 && neg)) return s | 0x7bff;
    return s | 0x7c00;
  }
  if (e <= 0) {
    shift = MIN(14 - e, 31);
    res = sig >> shift;
  } else {
    shift = 13;
    res = ((u32)(e - 1) << 10) + (sig >> 13);
  }
  rem = sig & ((1u << shift) - 1);
  half = 1u << (shift - 1);
  switch (rc) {
    case 0: res += rem > half || (rem == half && (res & 1)); break;
    case 1: res += neg && rem; break;
    case 2: res += !neg && rem; break;
    default: break;
  }
  return s | res;
}

////////////////////////////////////////////////////////////////////////////////

static void SetFlagsVptest(struct Machine *m, bool zf, bool cf) {
  m->flags = SetFlag(m->flags, FLAGS_ZF, zf);
  m->flags = SetFlag(m->flags, FLAGS_CF, cf);
  m->flags = SetFlag(m->flags, FLAGS_SF, false);
  m->flags = SetFlag(m->flags, FLAGS_OF, false);
  m->flags = SetFlag(m->flags, FLAGS_AF, false);
  m->flags = SetFlag(m->flags, FLAGS_PF, false);
}

// the 32 predicates of vcmp: which of less, equal, greater, unordered are true
// (16 to 31 differ in what they signal only)
static const u8 kPredicate[16] = {2, 1, 3, 8, 13, 14, 12, 7,
                                  10, 9, 11, 0, 5, 6, 4, 15};
#define RELATION(x, y) ((x) < (y) ? 1 : (x) == (y) ? 2 : (x) > (y) ? 4 : 8)

static void OpVcmp(P, int n) {
  int i, k, pred = kPredicate[uimm0 & 15];
  union Vec x, y;
  bool dbl = Osz(rde) || Rep(rde) == 2;
  k = Rep(rde) ? 1 : dbl ? n / 8 : n / 4;
  LoadRm(A, &y, !Rep(rde) ? n : dbl ? 8 : 4);
  GetVec(m, Vreg(rde), &x);
  for (i = 0; i < k; ++i) {
    if (dbl) {
      x.q[i] = pred & RELATION(x.g[i], y.g[i]) ? ~(u64)0 : 0;
    } else {
      x.d[i] = pred & RELATION(x.f[i], y.f[i]) ? ~(u32)0 : 0;
    }
  }
  PutVec(m, RexrReg(rde), &x, Rep(rde) ? 16 : n);
}

// vmaskmovps/pd, vpmaskmovd/q: an element that is masked out isn't touched, so
// it can't fault either
static void OpMaskmov(P, int n, int size, bool store) {
  int i;
  u8 *p;
  i64 v;
  union Vec x, k;
  if (IsModrmRegister(rde)) OpUdImpl(m);
  v = ComputeAddress(A);
  GetVec(m, Vreg(rde), &k);
  if (store) {
    GetVec(m, RexrReg(rde), &x);
  } else {
    memset(&x, 0, sizeof(x));
  }
  for (i = 0; i < n; i += size) {
    if (!(k.b[i + size - 1] & 0x80)) continue;
    p = ReserveAddress(m, v + i, size, store);
    IGNORE_RACES_START();
    if (store) {
      CopyN(p, x.b + i, size);
    } else {
      CopyN(x.b + i, p, size);
    }
    IGNORE_RACES_END();
    if (m->stashaddr) CommitStash(m);
  }
  if (!store) PutVec(m, RexrReg(rde), &x, n);
}

// The index register takes the place of the general one in the sib byte. An
// element is done once its mask is cleared, so a fault can be resumed.
static void OpGather(P, int n) {
  i64 v, at;
  union Vec x, k, idx;
  int i, count, size = Rexw(rde) ? 8 : 4, isize = Opcode(rde) & 1 ? 8 : 4;
  int r = RexrReg(rde), kr = Vreg(rde);
  if (IsModrmRegister(rde) || !SibExists(rde)) OpUdImpl(m);
  GetVec(m, r, &x);
  GetVec(m, kr, &k);
  GetVec(m, Rexx(rde) << 3 | SibIndex(rde), &idx);
  v = ComputeAddress(m, (rde & ~((u64)7 << 35 | 1u << 17)) | (u64)4 << 35, disp,
                     uimm0);
  count = n / MAX(size, isize);
  for (i = 0; i < count; ++i) {
    if (k.b[i * size + size - 1] & 0x80) {
      at = isize == 8 ? (i64)idx.q[i] : (i64)(i32)idx.d[i];
      IGNORE_RACES_START();
      CopyN(x.b + i * size,
            ReserveAddress(m, v + (i64)((u64)at << SibScale(rde)), size, false),
            size);
      IGNORE_RACES_END();
      m->stashaddr = 0;
    }
    memset(k.b + i * size, 0, size);
    PutVec(m, r, &x, 32);
    PutVec(m, kr, &k, 32);
  }
  i = count * size;
  memset(x.b + i, 0, 32 - i);
  memset(&k, 0, sizeof(k));
  PutVec(m, r, &x, 32);
  PutVec(m, kr, &k, 32);
}

static void OpPmovx(P, int n) {
  int i, from, to;
  i64 s;
  union Vec y, r;
  bool sx = (Opcode(rde) & 0xf0) == 0x20;
  static const u8 kFrom[6] = {1, 1, 1, 2, 2, 4}, kTo[6] = {2, 4, 8, 4, 8, 8};
  from = kFrom[Opcode(rde) & 15];
  to = kTo[Opcode(rde) & 15];
  LoadRm(A, &y, n / to * from);
  for (i = 0; i < n / to; ++i) {
    switch (from) {
      case 1: s = sx ? (i8)y.b[i] : y.b[i]; break;
      case 2: s = sx ? (i16)y.w[i] : y.w[i]; break;
      default: s = sx ? (i64)(i32)y.d[i] : (i64)y.d[i]; break;
    }
    switch (to) {
      case 2: r.w[i] = s; break;
      case 4: r.d[i] = s; break;
      default: r.q[i] = s; break;
    }
  }
  PutVec(m, RexrReg(rde), &r, n);
}

static u64 SignMask(const union Vec *y, int n, int size) {
  int i;
  u64 r = 0;
  for (i = 0; i < n / size; ++i) {
    r |= (u64)(y->b[i * size + size - 1] >> 7) << i;
  }
  return r;
}

static u32 ByteMask(const union Vec *y, int n) {  // vpmovmskb: hot in strlen
  int i;
  u32 r = 0;
  for (i = 0; i < n / 8; ++i) {
    r |= (u32)(((y->q[i] & 0x8080808080808080) * 0x0002040810204081) >> 56)
         << (i * 8);
  }
  return r;
}

#define K(OP, PP) ((OP) << 2 | (PP))
#define NP        0  // the prefixes
#define O6        1
#define F2        2
#define F3        3

// VEX.0F
static void OpVex1(P, int n) {
  int i, r = RexrReg(rde), v = Vreg(rde), op = Opcode(rde);
  int pp = Osz(rde) ? O6 : Rep(rde);
  union Vec x, y, z;
  switch (K(op, pp)) {
    case K(0x28, NP):  // vmovaps
    case K(0x28, O6):
    case K(0x6F, O6):  // vmovdqa
      CheckAligned(A, n);
      // fallthrough
    case K(0x10, NP):  // vmovups
    case K(0x10, O6):
    case K(0x6F, F3):  // vmovdqu
    case K(0xF0, F2):  // vlddqu
      LoadRm(A, &y, n);
      PutVec(m, r, &y, n);
      return;
    case K(0x29, NP):  // vmovaps
    case K(0x29, O6):
    case K(0x7F, O6):  // vmovdqa
    case K(0x2B, NP):  // vmovntps
    case K(0x2B, O6):
    case K(0xE7, O6):  // vmovntdq
      CheckAligned(A, n);
      // fallthrough
    case K(0x11, NP):  // vmovups
    case K(0x11, O6):
    case K(0x7F, F3):  // vmovdqu
      GetVec(m, r, &x);
      if (IsModrmRegister(rde)) {
        PutVec(m, RexbRm(rde), &x, n);
      } else {
        StoreMem(A, x.b, n);
      }
      return;
    case K(0x10, F2):  // vmovsd
    case K(0x10, F3):  // vmovss
      i = pp == F2 ? 8 : 4;
      LoadRm(A, &y, i);
      if (IsModrmRegister(rde)) {
        GetVec(m, v, &x);
        CopyN(x.b, y.b, i);
        PutVec(m, r, &x, 16);
      } else {
        PutVec(m, r, &y, 16);
      }
      return;
    case K(0x11, F2):  // vmovsd
    case K(0x11, F3):  // vmovss
      i = pp == F2 ? 8 : 4;
      GetVec(m, r, &y);
      if (IsModrmRegister(rde)) {
        GetVec(m, v, &x);
        CopyN(x.b, y.b, i);
        PutVec(m, RexbRm(rde), &x, 16);
      } else {
        StoreMem(A, y.b, i);
      }
      return;
    case K(0x12, NP):  // vmovlps, vmovhlps
    case K(0x12, O6):  // vmovlpd
      LoadRm(A, &y, 8);
      GetVec(m, v, &x);
      x.q[0] = y.q[IsModrmRegister(rde) ? 1 : 0];
      PutVec(m, r, &x, 16);
      return;
    case K(0x16, NP):  // vmovhps, vmovlhps
    case K(0x16, O6):  // vmovhpd
      LoadRm(A, &y, 8);
      GetVec(m, v, &x);
      x.q[1] = y.q[0];
      PutVec(m, r, &x, 16);
      return;
    case K(0x12, F2):  // vmovddup
      LoadRm(A, &y, n == 16 ? 8 : 32);
      y.q[1] = y.q[0];
      y.q[3] = y.q[2];
      PutVec(m, r, &y, n);
      return;
    case K(0x12, F3):  // vmovsldup
      LoadRm(A, &y, n);
      for (i = 0; i < 8; i += 2) y.d[i + 1] = y.d[i];
      PutVec(m, r, &y, n);
      return;
    case K(0x16, F3):  // vmovshdup
      LoadRm(A, &y, n);
      for (i = 0; i < 8; i += 2) y.d[i] = y.d[i + 1];
      PutVec(m, r, &y, n);
      return;
    case K(0x13, NP):  // vmovlps
    case K(0x13, O6):
      StoreMem(A, m->xmm[r], 8);
      return;
    case K(0x17, NP):  // vmovhps
    case K(0x17, O6):
      StoreMem(A, m->xmm[r] + 8, 8);
      return;

    case K(0x54, NP):  // vandps
    case K(0x54, O6):
    case K(0xDB, O6):  // vpand
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      x.Q &= y.Q;
      PutVec(m, r, &x, n);
      return;
    case K(0x55, NP):  // vandnps
    case K(0x55, O6):
    case K(0xDF, O6):  // vpandn
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      x.Q = ~x.Q & y.Q;
      PutVec(m, r, &x, n);
      return;
    case K(0x56, NP):  // vorps
    case K(0x56, O6):
    case K(0xEB, O6):  // vpor
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      x.Q |= y.Q;
      PutVec(m, r, &x, n);
      return;
    case K(0x57, NP):  // vxorps
    case K(0x57, O6):
    case K(0xEF, O6):  // vpxor
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      x.Q ^= y.Q;
      PutVec(m, r, &x, n);
      return;

#define SIMPLE(OP, EXPR)        \
  case K(OP, O6):               \
    LoadRm(A, &y, n);           \
    GetVec(m, v, &x);           \
    EXPR;                       \
    PutVec(m, r, &x, n);        \
    return
      SIMPLE(0x64, x.SB = x.SB > y.SB);          // vpcmpgtb
      SIMPLE(0x65, x.SW = x.SW > y.SW);          // vpcmpgtw
      SIMPLE(0x66, x.SD = x.SD > y.SD);          // vpcmpgtd
      SIMPLE(0x74, x.SB = x.B == y.B);           // vpcmpeqb
      SIMPLE(0x75, x.SW = x.W == y.W);           // vpcmpeqw
      SIMPLE(0x76, x.SD = x.D == y.D);           // vpcmpeqd
      SIMPLE(0xD4, x.Q += y.Q);                  // vpaddq
      SIMPLE(0xD5, x.W *= y.W);                  // vpmullw
      SIMPLE(0xF8, x.B -= y.B);                  // vpsubb
      SIMPLE(0xF9, x.W -= y.W);                  // vpsubw
      SIMPLE(0xFA, x.D -= y.D);                  // vpsubd
      SIMPLE(0xFB, x.Q -= y.Q);                  // vpsubq
      SIMPLE(0xFC, x.B += y.B);                  // vpaddb
      SIMPLE(0xFD, x.W += y.W);                  // vpaddw
      SIMPLE(0xFE, x.D += y.D);                  // vpaddd
      SIMPLE(0xF4, x.Q = (x.Q & 0xffffffff) * (y.Q & 0xffffffff));  // vpmuludq
      SIMPLE(0xDA, for (i = 0; i < 32; ++i) x.b[i] = MIN(x.b[i], y.b[i]));
      SIMPLE(0xDE, for (i = 0; i < 32; ++i) x.b[i] = MAX(x.b[i], y.b[i]));

    case K(0x5A, NP):  // vcvtps2pd
    case K(0xE6, F3):  // vcvtdq2pd
      LoadRm(A, &y, n / 2);
      memcpy(z.b, y.b, 16);
      memcpy(z.b + 16, y.b + 8, 8);
      memset(z.b + 24, 0, 8);
      Lanes(m, rde, 0, &x, &z, n);
      PutVec(m, r, &x, n);
      return;
    case K(0x5A, O6):  // vcvtpd2ps
    case K(0xE6, O6):  // vcvttpd2dq
    case K(0xE6, F2):  // vcvtpd2dq
      LoadRm(A, &y, n);
      memset(&x, 0, sizeof(x));
      Lanes(m, rde, 0, &x, &y, n);
      x.q[1] = n == 32 ? x.q[2] : 0;
      PutVec(m, r, &x, 16);
      return;

    case K(0x51, NP):  // vsqrtps
    case K(0x51, O6):
    case K(0x52, NP):  // vrsqrtps
    case K(0x53, NP):  // vrcpps
    case K(0x5B, NP):  // vcvtdq2ps
    case K(0x5B, O6):  // vcvtps2dq
    case K(0x5B, F3):  // vcvttps2dq
    case K(0x70, O6):  // vpshufd
    case K(0x70, F2):  // vpshuflw
    case K(0x70, F3):  // vpshufhw
      LoadRm(A, &y, n);
      x = y;
      Lanes(m, rde, uimm0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;

    case K(0x51, F2):  // vsqrtsd
    case K(0x51, F3):
    case K(0x52, F3):  // vrsqrtss
    case K(0x53, F3):  // vrcpss
    case K(0x58, F2):  // vaddsd
    case K(0x58, F3):
    case K(0x59, F2):  // vmulsd
    case K(0x59, F3):
    case K(0x5A, F2):  // vcvtsd2ss
    case K(0x5A, F3):  // vcvtss2sd
    case K(0x5C, F2):  // vsubsd
    case K(0x5C, F3):
    case K(0x5D, F2):  // vminsd
    case K(0x5D, F3):
    case K(0x5E, F2):  // vdivsd
    case K(0x5E, F3):
    case K(0x5F, F2):  // vmaxsd
    case K(0x5F, F3):
      LoadRm(A, &y, pp == F2 ? 8 : 4);
      GetVec(m, v, &x);
      Bridge(m, rde, 0, 1, 0, x.b, y.b);
      PutVec(m, r, &x, 16);
      return;

    case K(0x14, NP):  // vunpcklps
    case K(0x14, O6):
    case K(0x15, NP):  // vunpckhps
    case K(0x15, O6):
    case K(0x58, NP):  // vaddps
    case K(0x58, O6):
    case K(0x59, NP):  // vmulps
    case K(0x59, O6):
    case K(0x5C, NP):  // vsubps
    case K(0x5C, O6):
    case K(0x5D, NP):  // vminps
    case K(0x5D, O6):
    case K(0x5E, NP):  // vdivps
    case K(0x5E, O6):
    case K(0x5F, NP):  // vmaxps
    case K(0x5F, O6):
    case K(0x60, O6):  // vpunpcklbw
    case K(0x61, O6):
    case K(0x62, O6):
    case K(0x63, O6):  // vpacksswb
    case K(0x67, O6):  // vpackuswb
    case K(0x68, O6):  // vpunpckhbw
    case K(0x69, O6):
    case K(0x6A, O6):
    case K(0x6B, O6):  // vpackssdw
    case K(0x6C, O6):  // vpunpcklqdq
    case K(0x6D, O6):
    case K(0x7C, O6):  // vhaddpd
    case K(0x7C, F2):
    case K(0x7D, O6):  // vhsubpd
    case K(0x7D, F2):
    case K(0xC6, NP):  // vshufps
    case K(0xD0, O6):  // vaddsubpd
    case K(0xD0, F2):
    case K(0xD8, O6):  // vpsubusb
    case K(0xD9, O6):
    case K(0xDC, O6):  // vpaddusb
    case K(0xDD, O6):
    case K(0xE0, O6):  // vpavgb
    case K(0xE3, O6):
    case K(0xE4, O6):  // vpmulhuw
    case K(0xE5, O6):
    case K(0xE8, O6):  // vpsubsb
    case K(0xE9, O6):
    case K(0xEA, O6):  // vpminsw
    case K(0xEC, O6):  // vpaddsb
    case K(0xED, O6):
    case K(0xEE, O6):  // vpmaxsw
    case K(0xF5, O6):  // vpmaddwd
    case K(0xF6, O6):  // vpsadbw
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      Lanes(m, rde, uimm0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case K(0xC6, O6):  // vshufpd: two bits of the immediate per lane
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      Bridge(m, rde, 0, 1, uimm0 & 3, x.b, y.b);
      Bridge(m, rde, 0, 1, uimm0 >> 2 & 3, x.b + 16, y.b + 16);
      PutVec(m, r, &x, n);
      return;
    case K(0xC2, NP):  // vcmpps
    case K(0xC2, O6):
    case K(0xC2, F2):
    case K(0xC2, F3):
      OpVcmp(A, n);
      return;

    case K(0xD1, O6):  // vpsrlw: the count is 128 bits wide, and for both lanes
    case K(0xD2, O6):
    case K(0xD3, O6):
    case K(0xE1, O6):  // vpsraw
    case K(0xE2, O6):
    case K(0xF1, O6):  // vpsllw
    case K(0xF2, O6):
    case K(0xF3, O6):
      LoadRm(A, &y, 16);
      GetVec(m, v, &x);
      memcpy(y.b + 16, y.b, 16);
      Lanes(m, rde, 0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case K(0x71, O6):  // shifts by an immediate, to vvvv
    case K(0x72, O6):
    case K(0x73, O6):
      if (!IsModrmRegister(rde)) break;
      GetVec(m, RexbRm(rde), &x);
      for (i = 0; i < n; i += 16) {
        Bridge(m, rde, ModrmReg(rde), 0, uimm0, x.b + i, x.b + i);
      }
      PutVec(m, v, &x, n);
      return;

    case K(0x6E, O6):  // vmovd, vmovq
      memset(&x, 0, sizeof(x));
      i = Rexw(rde) ? 8 : 4;
      IGNORE_RACES_START();
      CopyN(x.b, GetModrmRegisterWordPointerRead(A, i), i);
      IGNORE_RACES_END();
      PutVec(m, r, &x, 16);
      return;
    case K(0x7E, O6):  // vmovd, vmovq
      if (IsModrmRegister(rde)) {
        Put64(RegRexbRm(m, rde),
              Rexw(rde) ? Get64(m->xmm[r]) : Get32(m->xmm[r]));
      } else {
        StoreMem(A, m->xmm[r], Rexw(rde) ? 8 : 4);
      }
      return;
    case K(0x7E, F3):  // vmovq
      LoadRm(A, &y, 8);
      y.q[1] = 0;
      PutVec(m, r, &y, 16);
      return;
    case K(0xD6, O6):  // vmovq
      if (IsModrmRegister(rde)) {
        GetVec(m, r, &x);
        x.q[1] = 0;
        PutVec(m, RexbRm(rde), &x, 16);
      } else {
        StoreMem(A, m->xmm[r], 8);
      }
      return;
    case K(0xC4, O6):  // vpinsrw
      GetVec(m, v, &x);
      IGNORE_RACES_START();
      x.w[uimm0 & 7] = Read16(GetModrmRegisterWordPointerRead2(A));
      IGNORE_RACES_END();
      PutVec(m, r, &x, 16);
      return;
    case K(0x50, NP):  // vmovmskps
    case K(0x50, O6):
      GetVec(m, RexbRm(rde), &y);
      Put64(RegRexrReg(m, rde), SignMask(&y, n, pp == O6 ? 8 : 4));
      return;
    case K(0xD7, O6):  // vpmovmskb
      GetVec(m, RexbRm(rde), &y);
      Put64(RegRexrReg(m, rde), ByteMask(&y, n));
      return;

    case K(0x2A, F2):  // vcvtsi2sd
    case K(0x2A, F3):  // vcvtsi2ss
      if (!IsModrmRegister(rde)) ComputeReserveAddressRead(A, Rexw(rde) ? 8 : 4);
      GetVec(m, v, &x);
      PutVec(m, r, &x, 16);
      Legacy(A);
      return;
    case K(0x2C, F2):  // vcvttsd2si
    case K(0x2C, F3):
    case K(0x2D, F2):  // vcvtsd2si
    case K(0x2D, F3):
    case K(0x2E, NP):  // vucomiss
    case K(0x2E, O6):
    case K(0x2F, NP):  // vcomiss
    case K(0x2F, O6):
    case K(0xC5, O6):  // vpextrw
    case K(0xF7, O6):  // vmaskmovdqu
      Legacy(A);
      return;
    case K(0xAE, NP):  // vldmxcsr, vstmxcsr
      if (IsModrmRegister(rde) || (ModrmReg(rde) & 6) != 2) break;
      Legacy(A);
      return;
    case K(0x77, NP):  // vzeroupper, vzeroall
      memset(m->ymmh, 0, sizeof(m->ymmh));
      if (n == 32) memset(m->xmm, 0, sizeof(m->xmm));
      return;
    default:
      break;
  }
  OpUdImpl(m);
}

static void Broadcast(P, int n, int size) {
  int i;
  union Vec y;
  LoadRm(A, &y, size);
  for (i = size; i < 32; i += size) CopyN(y.b + i, y.b, size);
  PutVec(m, RexrReg(rde), &y, n);
}

// VEX.0F38
static void OpVex2(P, int n) {
  int i, r = RexrReg(rde), v = Vreg(rde), op = Opcode(rde);
  union Vec x, y, z;
  if (!Osz(rde)) {
    OpUdImpl(m);
    return;
  }
  switch (op) {
    case 0x00:  // vpshufb
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 32; ++i) {
        z.b[i] = y.b[i] & 0x80 ? 0 : x.b[(i & 16) + (y.b[i] & 15)];
      }
      PutVec(m, r, &z, n);
      return;
    case 0x01 ... 0x0B:  // vphaddw ... vpmulhrsw
    case 0x28:           // vpmuldq
    case 0x29:           // vpcmpeqq
    case 0x2B:           // vpackusdw
    case 0x37:           // vpcmpgtq
    case 0x38 ... 0x3F:  // vpmins, vpmaxs
    case 0x40:           // vpmulld
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      Lanes(m, rde, 0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case 0x1C ... 0x1E:  // vpabs
    case 0x41:           // vphminposuw
      LoadRm(A, &y, n);
      x = y;
      Lanes(m, rde, 0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case 0x0C:  // vpermilps
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 8; ++i) z.d[i] = x.d[(i & 4) + (y.d[i] & 3)];
      PutVec(m, r, &z, n);
      return;
    case 0x0D:  // vpermilpd
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 4; ++i) z.q[i] = x.q[(i & 2) + (y.q[i] >> 1 & 1)];
      PutVec(m, r, &z, n);
      return;
    case 0x0E:  // vtestps
    case 0x0F:  // vtestpd
      LoadRm(A, &y, n);
      GetVec(m, r, &x);
      z.Q = x.Q & y.Q;
      y.Q = ~x.Q & y.Q;
      i = op == 0x0F ? 8 : 4;
      SetFlagsVptest(m, !SignMask(&z, n, i), !SignMask(&y, n, i));
      return;
    case 0x17:  // vptest
      LoadRm(A, &y, n);
      GetVec(m, r, &x);
      z.Q = x.Q & y.Q;
      y.Q = ~x.Q & y.Q;
      if (n == 16) z.q[2] = z.q[3] = y.q[2] = y.q[3] = 0;
      SetFlagsVptest(m, !(z.q[0] | z.q[1] | z.q[2] | z.q[3]),
                     !(y.q[0] | y.q[1] | y.q[2] | y.q[3]));
      return;
    case 0x13:  // vcvtph2ps
      LoadRm(A, &y, n / 2);
      for (i = 0; i < 8; ++i) x.d[i] = HalfToFloat(y.w[i]);
      PutVec(m, r, &x, n);
      return;
    case 0x16:  // vpermps
    case 0x36:  // vpermd
      if (n != 32) break;
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 8; ++i) z.d[i] = y.d[x.d[i] & 7];
      PutVec(m, r, &z, n);
      return;
    case 0x18:  // vbroadcastss
    case 0x58:  // vpbroadcastd
      Broadcast(A, n, 4);
      return;
    case 0x19:  // vbroadcastsd
    case 0x59:  // vpbroadcastq
      Broadcast(A, n, 8);
      return;
    case 0x1A:  // vbroadcastf128
    case 0x5A:  // vbroadcasti128
      if (IsModrmRegister(rde) || n != 32) break;
      Broadcast(A, n, 16);
      return;
    case 0x78:  // vpbroadcastb
      Broadcast(A, n, 1);
      return;
    case 0x79:  // vpbroadcastw
      Broadcast(A, n, 2);
      return;
    case 0x20 ... 0x25:  // vpmovsx
    case 0x30 ... 0x35:  // vpmovzx
      OpPmovx(A, n);
      return;
    case 0x2A:  // vmovntdqa
      CheckAligned(A, n);
      LoadRm(A, &y, n);
      PutVec(m, r, &y, n);
      return;
    case 0x2C:  // vmaskmovps
    case 0x2E:
      OpMaskmov(A, n, 4, op == 0x2E);
      return;
    case 0x2D:  // vmaskmovpd
    case 0x2F:
      OpMaskmov(A, n, 8, op == 0x2F);
      return;
    case 0x8C:  // vpmaskmovd, vpmaskmovq
    case 0x8E:
      OpMaskmov(A, n, Rexw(rde) ? 8 : 4, op == 0x8E);
      return;
    case 0x45:  // vpsrlvd, vpsrlvq
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      if (Rexw(rde)) {
        for (i = 0; i < 4; ++i) x.q[i] = y.q[i] < 64 ? x.q[i] >> y.q[i] : 0;
      } else {
        for (i = 0; i < 8; ++i) x.d[i] = y.d[i] < 32 ? x.d[i] >> y.d[i] : 0;
      }
      PutVec(m, r, &x, n);
      return;
    case 0x46:  // vpsravd
      if (Rexw(rde)) break;
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 8; ++i) x.d[i] = (i32)x.d[i] >> MIN(y.d[i], 31);
      PutVec(m, r, &x, n);
      return;
    case 0x47:  // vpsllvd, vpsllvq
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      if (Rexw(rde)) {
        for (i = 0; i < 4; ++i) x.q[i] = y.q[i] < 64 ? x.q[i] << y.q[i] : 0;
      } else {
        for (i = 0; i < 8; ++i) x.d[i] = y.d[i] < 32 ? x.d[i] << y.d[i] : 0;
      }
      PutVec(m, r, &x, n);
      return;
    case 0x90 ... 0x93:
      OpGather(A, n);
      return;
    case 0x96 ... 0x9F:
    case 0xA6 ... 0xAF:
    case 0xB6 ... 0xBF:
      OpFma(A, n);
      return;
    default:
      break;
  }
  OpUdImpl(m);
}

// VEX.0F3A
static void OpVex3(P, int n) {
  int i, k, r = RexrReg(rde), v = Vreg(rde), op = Opcode(rde);
  union Vec x, y, z;
  uimm0 &= 255;
  if (!Osz(rde)) {
    OpUdImpl(m);
    return;
  }
  switch (op) {
    case 0x00:  // vpermq
    case 0x01:  // vpermpd
      if (n != 32) break;
      LoadRm(A, &y, n);
      for (i = 0; i < 4; ++i) z.q[i] = y.q[uimm0 >> (i * 2) & 3];
      PutVec(m, r, &z, n);
      return;
    case 0x02:  // vpblendd
    case 0x0C:  // vblendps
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 8; ++i) {
        if (uimm0 >> i & 1) x.d[i] = y.d[i];
      }
      PutVec(m, r, &x, n);
      return;
    case 0x0D:  // vblendpd
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 4; ++i) {
        if (uimm0 >> i & 1) x.q[i] = y.q[i];
      }
      PutVec(m, r, &x, n);
      return;
    case 0x04:  // vpermilps
      LoadRm(A, &y, n);
      for (i = 0; i < 8; ++i) {
        z.d[i] = y.d[(i & 4) + (uimm0 >> ((i & 3) * 2) & 3)];
      }
      PutVec(m, r, &z, n);
      return;
    case 0x05:  // vpermilpd
      LoadRm(A, &y, n);
      for (i = 0; i < 4; ++i) z.q[i] = y.q[(i & 2) + (uimm0 >> i & 1)];
      PutVec(m, r, &z, n);
      return;
    case 0x06:  // vperm2f128
    case 0x46:  // vperm2i128
      if (n != 32) break;
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      for (i = 0; i < 2; ++i, uimm0 >>= 4) {
        if (uimm0 & 8) {
          memset(z.b + i * 16, 0, 16);
        } else {
          memcpy(z.b + i * 16, (uimm0 & 2 ? y.b : x.b) + (uimm0 & 1) * 16, 16);
        }
      }
      PutVec(m, r, &z, n);
      return;
    case 0x18:  // vinsertf128
    case 0x38:  // vinserti128
      if (n != 32) break;
      LoadRm(A, &y, 16);
      GetVec(m, v, &x);
      memcpy(x.b + (uimm0 & 1) * 16, y.b, 16);
      PutVec(m, r, &x, n);
      return;
    case 0x19:  // vextractf128
    case 0x39:  // vextracti128
      if (n != 32) break;
      GetVec(m, r, &x);
      if (uimm0 & 1) memcpy(x.b, x.b + 16, 16);
      if (IsModrmRegister(rde)) {
        PutVec(m, RexbRm(rde), &x, 16);
      } else {
        StoreMem(A, x.b, 16);
      }
      return;
    case 0x1D:  // vcvtps2ph
      GetVec(m, r, &x);
      memset(&z, 0, sizeof(z));
      k = uimm0 & 4 ? MxcsrRc(m) : uimm0 & 3;
      for (i = 0; i < n / 4; ++i) z.w[i] = FloatToHalf(x.d[i], k);
      if (IsModrmRegister(rde)) {
        PutVec(m, RexbRm(rde), &z, 16);
      } else {
        StoreMem(A, z.b, n / 2);
      }
      return;
    case 0x08:  // vroundps
    case 0x09:  // vroundpd
      LoadRm(A, &y, n);
      x = y;
      Lanes(m, rde, uimm0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case 0x0A:  // vroundss
    case 0x0B:  // vroundsd
      LoadRm(A, &y, op == 0x0A ? 4 : 8);
      GetVec(m, v, &x);
      Bridge(m, rde, 0, 1, uimm0, x.b, y.b);
      PutVec(m, r, &x, 16);
      return;
    case 0x0E:  // vpblendw
    case 0x0F:  // vpalignr
    case 0x40:  // vdpps
    case 0x41:  // vdppd
    case 0x44:  // vpclmulqdq
      if ((op == 0x41 || op == 0x44) && n != 16) break;
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      Lanes(m, rde, uimm0, &x, &y, n);
      PutVec(m, r, &x, n);
      return;
    case 0x42:  // vmpsadbw: three bits of the immediate per lane
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      Bridge(m, rde, 0, 1, uimm0 & 7, x.b, y.b);
      Bridge(m, rde, 0, 1, uimm0 >> 3 & 7, x.b + 16, y.b + 16);
      PutVec(m, r, &x, n);
      return;
    case 0x4A:  // vblendvps
    case 0x4B:  // vblendvpd
    case 0x4C:  // vpblendvb
      LoadRm(A, &y, n);
      GetVec(m, v, &x);
      GetVec(m, uimm0 >> 4, &z);
      switch (op) {
        case 0x4A: z.SD >>= 31; break;
        case 0x4B: z.SQ >>= 63; break;
        default: z.SB >>= 7; break;
      }
      x.Q = (x.Q & ~z.Q) | (y.Q & z.Q);
      PutVec(m, r, &x, n);
      return;
    case 0x14:  // vpextrb
    case 0x15:  // vpextrw
    case 0x16:  // vpextrd, vpextrq
    case 0x17:  // vextractps
      Legacy(A);
      return;
    case 0x20:  // vpinsrb
      GetVec(m, v, &x);
      IGNORE_RACES_START();
      x.b[uimm0 & 15] = *GetModrmRegisterWordPointerRead(A, 1);
      IGNORE_RACES_END();
      PutVec(m, r, &x, 16);
      return;
    case 0x21:  // vinsertps
      LoadRm(A, &y, 4);
      GetVec(m, v, &x);
      if (!IsModrmRegister(rde)) uimm0 &= 63;
      Bridge(m, rde, 0, 1, uimm0, x.b, y.b);
      PutVec(m, r, &x, 16);
      return;
    case 0x22:  // vpinsrd, vpinsrq
      GetVec(m, v, &x);
      IGNORE_RACES_START();
      if (Rexw(rde)) {
        x.q[uimm0 & 1] = Read64(GetModrmRegisterWordPointerRead8(A));
      } else {
        x.d[uimm0 & 3] = Read32(GetModrmRegisterWordPointerRead4(A));
      }
      IGNORE_RACES_END();
      PutVec(m, r, &x, 16);
      return;
    case 0x60:  // vpcmpestrm
    case 0x62:  // vpcmpistrm
      Legacy(A);
      memset(m->ymmh[0], 0, 16);
      return;
    case 0x61:  // vpcmpestri
    case 0x63:  // vpcmpistri
      Legacy(A);
      return;
    default:
      break;
  }
  OpUdImpl(m);
}

void OpAvx(P) {
  int n = Ymm(rde) ? 32 : 16;
  switch (Opmap(rde) - XED_VEX_MAP) {
    case 1:
      OpVex1(A, n);
      break;
    case 2:
      OpVex2(A, n);
      break;
    default:
      OpVex3(A, n);
      break;
  }
}

////////////////////////////////////////////////////////////////////////////////
// xsave, xrstor, xgetbv: state components x87 (1), sse (2) and avx (4)

#define kXcr0 7

void OpXgetbv(P) {
  if (Get32(m->cx)) {
    ThrowProtectionFault(m);
  }
  Put64(m->ax, kXcr0);
  Put64(m->dx, 0);
}

void OpXsave(P) {
  i64 v = ComputeAddress(A);
  u8 legacy[512], old[512], b[8];
  u64 bits = Get32(m->ax) & kXcr0;
  if (v & 63) ThrowProtectionFault(m);
  CopyFromUser(m, old, v, 512);
  OpFxsave(A);
  CopyFromUser(m, legacy, v, 512);
  // only the parts asked for: x87 is bytes 0-23 and 32-159, sse 160-415
  if (!(bits & 1)) {
    memcpy(legacy, old, 24);
    memcpy(legacy + 32, old + 32, 128);
  }
  if (!(bits & 2)) memcpy(legacy + 160, old + 160, 256);
  if (!(bits & 6)) memcpy(legacy + 24, old + 24, 8);  // mxcsr
  memcpy(legacy + 416, old + 416, 96);
  CopyToUser(m, v, legacy, 512);
  CopyFromUser(m, b, v + 512, 8);
  Write64(b, (Read64(b) & ~bits) | bits);
  CopyToUser(m, v + 512, b, 8);
  if (bits & 4) CopyToUser(m, v + 576, m->ymmh, 256);
  SetWriteAddr(m, v, 832);
}

void OpXrstor(P) {
  i64 v = ComputeAddress(A);
  u8 b[8], xmm[16][16];
  u32 mxcsr = m->mxcsr;
  struct MachineFpu fpu = m->fpu;
  u64 have, bits = Get32(m->ax) & kXcr0;
  if (v & 63) ThrowProtectionFault(m);
  CopyFromUser(m, b, v + 512, 8);
  have = Read64(b);
  memcpy(xmm, m->xmm, 256);
  OpFxrstor(A);
  if (!(bits & 6)) m->mxcsr = mxcsr;
  if (!(bits & 1)) {
    m->fpu = fpu;
  } else if (!(have & 1)) {  // the initial state
    ResetFpu(m);
  }
  if (!(bits & 2)) {
    memcpy(m->xmm, xmm, 256);
  } else if (!(have & 2)) {
    memset(m->xmm, 0, 256);
  }
  if (bits & 4) {
    if (have & 4) {
      CopyFromUser(m, m->ymmh, v + 576, 256);
    } else {
      memset(m->ymmh, 0, 256);
    }
  }
  SetReadAddr(m, v, 832);
}

////////////////////////////////////////////////////////////////////////////////
// BMI1

static void SetBmiFlags(P, u64 z, bool cf) {
  m->flags = SetFlag(m->flags, FLAGS_ZF, !z);
  m->flags = SetFlag(m->flags, FLAGS_SF, z >> (Rexw(rde) ? 63 : 31) & 1);
  m->flags = SetFlag(m->flags, FLAGS_CF, cf);
  m->flags = SetFlag(m->flags, FLAGS_OF, false);
}

static u64 BmiSource(P) {
  return Rexw(rde) ? Load64(GetModrmRegisterWordPointerRead8(A))
                   : Load32(GetModrmRegisterWordPointerRead4(A));
}

static u64 BmiSize(u64 rde, u64 x) {
  return Rexw(rde) ? x : (u32)x;
}

void OpAndn(P) {
  u64 z = BmiSize(rde, ~Get64(RegVreg(m, rde)) & BmiSource(A));
  Put64(RegRexrReg(m, rde), z);
  SetBmiFlags(A, z, false);
}

void OpBls(P) {  // blsr, blsmsk, blsi: to vvvv
  u64 z, x = BmiSource(A);
  switch (ModrmReg(rde)) {
    case 1:
      z = x & (x - 1);
      break;
    case 2:
      z = BmiSize(rde, x ^ (x - 1));
      break;
    case 3:
      z = BmiSize(rde, x & -x);
      break;
    default:
      OpUdImpl(m);
      return;
  }
  Put64(RegVreg(m, rde), z);
  SetBmiFlags(A, z, ModrmReg(rde) == 3 ? !!x : !x);
}

void OpBextr(P) {
  u64 x = BmiSource(A);
  u32 c = Get32(RegVreg(m, rde));
  int at = c & 255, len = c >> 8 & 255;
  x = at < 64 ? x >> at : 0;
  if (len < 64) x &= ((u64)1 << len) - 1;
  Put64(RegRexrReg(m, rde), x);
  m->flags = SetFlag(m->flags, FLAGS_ZF, !x);
  m->flags = SetFlag(m->flags, FLAGS_CF, false);
  m->flags = SetFlag(m->flags, FLAGS_OF, false);
}

#endif /* DISABLE_BMI2 */
