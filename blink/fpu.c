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
#include "blink/fpu.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "blink/builtin.h"
#include "blink/case.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/ldbl.h"
#include "blink/machine.h"
#include "blink/macros.h"
#include "blink/modrm.h"
#include "blink/pun.h"
#include "blink/rde.h"

#define FPUREG 0
#define MEMORY 1

#define DISP(x, y, z) ((7 & (x)) << 4 | (y) << 3 | (u32)(z))

static i16 FpuGetMemoryShort(struct Machine *m) {
  u8 b[2];
  return Read16(Load(m, m->fpu.dp, 2, b));
}

static void FpuSetMemoryShort(struct Machine *m, i16 i) {
  void *p[2];
  u8 b[2];
  Write16(BeginStore(m, m->fpu.dp, 2, p, b), i);
  EndStore(m, m->fpu.dp, 2, p, b);
}

static void OpFstcw(struct Machine *m) {
  FpuSetMemoryShort(m, m->fpu.cw);
}

static void OpFldcw(struct Machine *m) {
  m->fpu.cw = FpuGetMemoryShort(m);
}

#ifndef DISABLE_X87

#if X87_EXTENDED
#define L(f) f##l
#else
#define L(f) f
#endif

#if LDBL_MANT_DIG == 113
typedef unsigned __int128 u128;

// Rounds a binary128 result to what x87 keeps: a 64-bit significand (or 53/24
// under the precision-control field), using the rounding-control field. x87
// and binary128 share the exponent range, and binary128's subnormal scale is
// x87's shifted by 49 bits, so this is plain rounding of the low bits.
static fpu_t FpuNarrow(struct Machine *m, fpu_t x) {
  u128 v, sign, mask, rem, half;
  int drop;
  bool up;
  memcpy(&v, &x, 16);
  if (((v >> 112) & 0x7fff) == 0x7fff) return x;  // inf, nan
  drop = 49;
  if (((v >> 112) & 0x7fff) != 0) {
    switch ((m->fpu.cw & kFpuCwPc) >> 8) {
      case 0:
        drop += 40;  // 24-bit significand
        break;
      case 2:
        drop += 11;  // 53-bit significand
        break;
      default:
        break;
    }
  }
  sign = v >> 127 << 127;
  v &= ~sign;
  mask = ((u128)1 << drop) - 1;
  half = (u128)1 << (drop - 1);
  rem = v & mask;
  if (!rem) return x;
  v &= ~mask;
  switch ((m->fpu.cw & kFpuCwRc) >> 10) {
    case 0:
      up = rem > half || (rem == half && ((v >> drop) & 1));
      break;
    case 1:
      up = !!sign;  // toward -inf
      break;
    case 2:
      up = !sign;  // toward +inf
      break;
    default:
      up = false;
      break;
  }
  if (up) v += mask + 1;  // a carry into the exponent is the next binade / inf
  v |= sign;
  memcpy(&x, &v, 16);
  return x;
}

// musl's binary128 expl/log2l/log1pl are double-precision placeholders, so the
// two x87 transcendental primitives are computed here in binary128 (about 110
// good bits), which leaves the final rounding to 64 bits as the only error.
static const fpu_t kLn2 = 0.693147180559945309417232121458176568L;
static const fpu_t kLog2e = 1.442695040888963407359924681001892137L;

static fpu_t Expm1Kernel(fpu_t t) {
  int n, k = 0;
  fpu_t term, sum;
  while (fabsl(t) > 0x1p-8L) t *= 0.5L, ++k;
  for (term = sum = t, n = 2; n < 40; ++n) {
    term *= t / n;
    sum += term;
    if (fabsl(term) <= 0x1p-120L * fabsl(sum)) break;
  }
  while (k--) sum = sum * (sum + 2);  // expm1(2t) = expm1(t) * (expm1(t) + 2)
  return sum;
}

// 2 * atanh(s) / ln 2, i.e. log2((1 + s) / (1 - s)), for |s| <= ~0.18
static fpu_t Log2Series(fpu_t s) {
  int n;
  fpu_t s2, term, sum;
  for (s2 = s * s, term = sum = s, n = 3; n < 99; n += 2) {
    term *= s2;
    sum += term / n;
    if (fabsl(term) <= 0x1p-120L * fabsl(sum)) break;
  }
  return 2 * kLog2e * sum;
}

static fpu_t Log2Kernel(fpu_t x) {  // x > 0, finite
  int e;
  fpu_t f = frexpl(x, &e);  // [0.5, 1)
  if (f < 0.70710678118654752440084436210484903928L) f *= 2, --e;
  return e + Log2Series((f - 1) / (f + 1));
}

static fpu_t f2xm1(fpu_t x) {
  if (!isfinite(x)) return expm1l(x);  // -inf -> -1, +inf, nan
  if (!x) return x;
  if (fabsl(x) > 20000) return x > 0 ? INFINITY : -1;
  return Expm1Kernel(x * kLn2);
}

static fpu_t fyl2x(fpu_t x, fpu_t y) {
  if (!(x > 0) || isinf(x) || isnan(y)) return y * log2l(x);
  if (isinf(y)) return x == 1 ? y * 0 : y * (x > 1 ? 1 : -1);
  return y * Log2Kernel(x);
}

static fpu_t fyl2xp1(fpu_t x, fpu_t y) {
  if (isnan(x) || isnan(y) || isinf(x) || isinf(y) || !(x > -1)) {
    return y * log2l(x + 1);
  }
  if (fabsl(x) > 0.3L) return y * Log2Kernel(x + 1);
  return y * Log2Series(x / (2 + x));
}

#else

static fpu_t FpuNarrow(struct Machine *m, fpu_t x) {
  return x;  // the host format is the register format
}

static fpu_t f2xm1(fpu_t x) {
  return L(exp2)(x) - 1;
}

static fpu_t fyl2x(fpu_t x, fpu_t y) {
  return y * L(log2)(x);
}

static fpu_t fyl2xp1(fpu_t x, fpu_t y) {
  return y * L(log2)(x + 1);
}

#endif

static i16 FpuToI16(fpu_t x) {  // x86 integer indefinite when out of range
  return x > -32769.0L && x < 32768.0L ? (i16)x : INT16_MIN;
}

static i32 FpuToI32(fpu_t x) {
  return x > -2147483649.0L && x < 2147483648.0L ? (i32)x : INT32_MIN;
}

static i64 FpuToI64(fpu_t x) {
  return x >= -0x1p63L && x < 0x1p63L ? (i64)x : INT64_MIN;
}

static void OnFpuStackOverflow(struct Machine *m) {
  m->fpu.sw |= kFpuSwIe | kFpuSwC1 | kFpuSwSf;
}

static fpu_t OnFpuStackUnderflow(struct Machine *m) {
  m->fpu.sw |= kFpuSwIe | kFpuSwSf;
  m->fpu.sw &= ~kFpuSwC1;
  return -NAN;
}

static fpu_t St(struct Machine *m, int i) {
  if (FpuGetTag(m, i) == kFpuTagEmpty) OnFpuStackUnderflow(m);
  return *FpuSt(m, i);
}

static fpu_t St0(struct Machine *m) {
  return St(m, 0);
}

static fpu_t St1(struct Machine *m) {
  return St(m, 1);
}

static fpu_t StRm(struct Machine *m, u64 rde) {
  return St(m, ModrmRm(rde));
}

static void FpuClearRoundup(struct Machine *m) {
  m->fpu.sw &= ~kFpuSwC1;
}

static void FpuClearOutOfRangeIndicator(struct Machine *m) {
  m->fpu.sw &= ~kFpuSwC2;
}

static void FpuSetSt0(struct Machine *m, fpu_t x) {
  *FpuSt(m, 0) = FpuNarrow(m, x);
}

static void FpuSetStRm(struct Machine *m, u64 rde, fpu_t x) {
  *FpuSt(m, ModrmRm(rde)) = FpuNarrow(m, x);
}

static void FpuSetStPop(struct Machine *m, int i, fpu_t x) {
  *FpuSt(m, i) = FpuNarrow(m, x);
  FpuPop(m);
}

static void FpuSetStRmPop(struct Machine *m, u64 rde, fpu_t x) {
  FpuSetStPop(m, ModrmRm(rde), x);
}

static i32 FpuGetMemoryInt(struct Machine *m) {
  u8 b[4];
  return Read32(Load(m, m->fpu.dp, 4, b));
}

static i64 FpuGetMemoryLong(struct Machine *m) {
  u8 b[8];
  return Read64(Load(m, m->fpu.dp, 8, b));
}

static float FpuGetMemoryFloat(struct Machine *m) {
  union FloatPun u;
  u.i = FpuGetMemoryInt(m);
  return u.f;
}

static double FpuGetMemoryDouble(struct Machine *m) {
  union DoublePun u;
  u.i = FpuGetMemoryLong(m);
  return u.f;
}

static void FpuSetMemoryInt(struct Machine *m, i32 i) {
  void *p[2];
  u8 b[4];
  Write32(BeginStore(m, m->fpu.dp, 4, p, b), i);
  EndStore(m, m->fpu.dp, 4, p, b);
}

static void FpuSetMemoryLong(struct Machine *m, i64 i) {
  void *p[2];
  u8 b[8];
  Write64(BeginStore(m, m->fpu.dp, 8, p, b), i);
  EndStore(m, m->fpu.dp, 8, p, b);
}

static void FpuSetMemoryFloat(struct Machine *m, float f) {
  union FloatPun u = {f};
  FpuSetMemoryInt(m, u.i);
}

static void FpuSetMemoryDouble(struct Machine *m, double f) {
  union DoublePun u = {f};
  FpuSetMemoryLong(m, u.i);
}

static fpu_t FpuGetMemoryLdbl(struct Machine *m) {
  u8 b[10];
  return DeserializeLdbl(Load(m, m->fpu.dp, 10, b));
}

static void FpuSetMemoryLdbl(struct Machine *m, fpu_t f) {
  void *p[2];
  u8 b[10], t[10];
  SerializeLdbl(b, f);
  memcpy(BeginStore(m, m->fpu.dp, 10, p, t), b, 10);
  EndStore(m, m->fpu.dp, 10, p, t);
}

static fpu_t fscale(fpu_t significand, fpu_t exponent) {
  if (isunordered(significand, exponent)) return NAN;
  exponent = L(trunc)(exponent);  // fscale truncates ST(1) toward zero
  return L(ldexp)(significand, exponent > 70000   ? 70000
                               : exponent < -70000 ? -70000
                                                   : (int)exponent);
}

// FPREM (truncating) and FPREM1 (round to nearest): the exact remainder plus
// the low three quotient bits in C0/C3/C1. fmod is exact, and reducing modulo
// 8|y| first leaves three exact subtractions (4|y|, 2|y|, |y|) for those bits.
static fpu_t x87remainder(struct Machine *m, fpu_t x, fpu_t y, bool nearest) {
  int q, k;
  fpu_t ay, t, r;
  u32 sw = m->fpu.sw & ~(kFpuSwC0 | kFpuSwC1 | kFpuSwC2 | kFpuSwC3);
  if (isnan(x) || isnan(y) || isinf(x) || !y) {
    m->fpu.sw = sw;
    if (isnan(x) || isnan(y)) return isnan(x) ? x : y;
    m->fpu.sw |= kFpuSwIe;
    return -NAN;
  }
  if (isinf(y) || !x) {
    m->fpu.sw = sw;
    return x;
  }
  ay = L(fabs)(y);
  t = L(fabs)(L(fmod)(x, isinf(ay * 8) ? ay : ay * 8));  // [0, 8|y|)
  for (q = 0, k = 4; k; k >>= 1) {
    if (t >= ay * k) t -= ay * k, q += k;  // exact (Sterbenz): t < 2 * k * ay
  }
  if (nearest && (t > ay / 2 || (t == ay / 2 && (q & 1)))) t -= ay, ++q;
  r = L(copysign)(1, x) * t;
  if (!r) r = L(copysign)(0, x);
  if (q & 1) sw |= kFpuSwC1;
  if (q & 2) sw |= kFpuSwC3;
  if (q & 4) sw |= kFpuSwC0;
  m->fpu.sw = sw;
  return r;
}

// IEEE arithmetic already gives x87's results for infinities, zeros and
// signed overflow; what is left is the invalid case (inf-inf, 0*inf, 0/0,
// inf/inf), where x87 raises IE and returns the "real indefinite" -NaN, and
// NaN operands, which propagate.
static fpu_t FpuResult(struct Machine *m, fpu_t x, fpu_t y, fpu_t r) {
  if (isunordered(x, y)) return isnan(x) ? x : y;
  if (isnan(r)) {
    m->fpu.sw |= kFpuSwIe;
    return -NAN;
  }
  return r;
}

static fpu_t FpuAdd(struct Machine *m, fpu_t x, fpu_t y) {
  return FpuResult(m, x, y, x + y);
}

static fpu_t FpuSub(struct Machine *m, fpu_t x, fpu_t y) {
  return FpuResult(m, x, y, x - y);
}

static fpu_t FpuMul(struct Machine *m, fpu_t x, fpu_t y) {
  return FpuResult(m, x, y, x * y);
}

static fpu_t FpuDiv(struct Machine *m, fpu_t x, fpu_t y) {
  if (!y && x && !isnan(x) && !isinf(x)) m->fpu.sw |= kFpuSwZe;
  return FpuResult(m, x, y, x / y);
}

static fpu_t FpuRound(struct Machine *m, fpu_t x) {
  switch ((m->fpu.cw & kFpuCwRc) >> 10) {
    case 0:
      return L(rint)(x);
    case 1:
      return L(floor)(x);
    case 2:
      return L(ceil)(x);
    case 3:
      return L(trunc)(x);
    default:
      __builtin_unreachable();
  }
}

static void FpuCompare(struct Machine *m, fpu_t y) {
  fpu_t x = St0(m);
  m->fpu.sw &= ~(kFpuSwC0 | kFpuSwC1 | kFpuSwC2 | kFpuSwC3);
  if (!isunordered(x, y)) {
    if (x < y) m->fpu.sw |= kFpuSwC0;
    if (x == y) m->fpu.sw |= kFpuSwC3;
  } else {
    m->fpu.sw |= kFpuSwC0 | kFpuSwC2 | kFpuSwC3 | kFpuSwIe;
  }
}

static void OpFxam(struct Machine *m) {
  fpu_t x;
  x = *FpuSt(m, 0);
  m->fpu.sw &= ~(kFpuSwC0 | kFpuSwC1 | kFpuSwC2 | kFpuSwC3);
  if (signbit(x)) m->fpu.sw |= kFpuSwC1;
  if (FpuGetTag(m, 0) == kFpuTagEmpty) {
    m->fpu.sw |= kFpuSwC0 | kFpuSwC3;
  } else {
    switch (fpclassify(x)) {
      case FP_NAN:
        m->fpu.sw |= kFpuSwC0;
        break;
      case FP_INFINITE:
        m->fpu.sw |= kFpuSwC0 | kFpuSwC2;
        break;
      case FP_ZERO:
        m->fpu.sw |= kFpuSwC3;
        break;
      case FP_SUBNORMAL:
        m->fpu.sw |= kFpuSwC2 | kFpuSwC3;
        break;
      case FP_NORMAL:
        m->fpu.sw |= kFpuSwC2;
        break;
      default:
        __builtin_unreachable();
    }
  }
}

static void OpFtst(struct Machine *m) {
  FpuCompare(m, 0);
}

static void OpFcmovb(struct Machine *m, u64 rde) {
  if (GetFlag(m->flags, FLAGS_CF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmove(struct Machine *m, u64 rde) {
  if (GetFlag(m->flags, FLAGS_ZF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovbe(struct Machine *m, u64 rde) {
  if (GetFlag(m->flags, FLAGS_CF) || GetFlag(m->flags, FLAGS_ZF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovu(struct Machine *m, u64 rde) {
  if (GetFlag(m->flags, FLAGS_PF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovnb(struct Machine *m, u64 rde) {
  if (!GetFlag(m->flags, FLAGS_CF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovne(struct Machine *m, u64 rde) {
  if (!GetFlag(m->flags, FLAGS_ZF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovnbe(struct Machine *m, u64 rde) {
  if (!(GetFlag(m->flags, FLAGS_CF) || GetFlag(m->flags, FLAGS_ZF))) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFcmovnu(struct Machine *m, u64 rde) {
  if (!GetFlag(m->flags, FLAGS_PF)) {
    FpuSetSt0(m, StRm(m, rde));
  }
}

static void OpFchs(struct Machine *m) {
  FpuSetSt0(m, -St0(m));
}

static void OpFabs(struct Machine *m) {
  FpuSetSt0(m, L(fabs)(St0(m)));
}

static void OpF2xm1(struct Machine *m) {
  FpuSetSt0(m, f2xm1(St0(m)));
}

static void OpFyl2x(struct Machine *m) {
  FpuSetStPop(m, 1, fyl2x(St0(m), St1(m)));
}

static void OpFyl2xp1(struct Machine *m) {
  FpuSetStPop(m, 1, fyl2xp1(St0(m), St1(m)));
}

static void OpFcos(struct Machine *m) {
  FpuClearOutOfRangeIndicator(m);
  FpuSetSt0(m, L(cos)(St0(m)));
}

static void OpFsin(struct Machine *m) {
  FpuClearOutOfRangeIndicator(m);
  FpuSetSt0(m, L(sin)(St0(m)));
}

static void OpFptan(struct Machine *m) {
  FpuClearOutOfRangeIndicator(m);
  FpuSetSt0(m, L(tan)(St0(m)));
  FpuPush(m, 1);
}

static void OpFsincos(struct Machine *m) {
  fpu_t tsin, tcos;
  FpuClearOutOfRangeIndicator(m);
  tsin = L(sin)(St0(m));
  tcos = L(cos)(St0(m));
  FpuSetSt0(m, tsin);
  FpuPush(m, tcos);
}

static void OpFpatan(struct Machine *m) {
  FpuClearRoundup(m);
  FpuSetStPop(m, 1, L(atan2)(St1(m), St0(m)));
}

static void OpFcom(struct Machine *m, u64 rde) {
  FpuCompare(m, StRm(m, rde));
}

static void OpFcomp(struct Machine *m, u64 rde) {
  FpuCompare(m, StRm(m, rde));
  FpuPop(m);
}

static void OpFaddStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuAdd(m, St0(m), StRm(m, rde)));
}

static void OpFmulStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuMul(m, St0(m), StRm(m, rde)));
}

static void OpFsubStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuSub(m, St0(m), StRm(m, rde)));
}

static void OpFsubrStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuSub(m, StRm(m, rde), St0(m)));
}

static void OpFdivStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuDiv(m, St0(m), StRm(m, rde)));
}

static void OpFdivrStEst(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuDiv(m, StRm(m, rde), St0(m)));
}

static void OpFaddEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuAdd(m, StRm(m, rde), St0(m)));
}

static void OpFmulEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuMul(m, StRm(m, rde), St0(m)));
}

static void OpFsubEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuSub(m, St0(m), StRm(m, rde)));
}

static void OpFsubrEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuSub(m, StRm(m, rde), St0(m)));
}

// DC F0+i (reg 6) is FDIVR ST(i),ST(0): ST(i) = ST(0) / ST(i)    [Intel SDM]
static void OpFdivEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuDiv(m, St0(m), StRm(m, rde)));
}

// DC F8+i (reg 7) is FDIV ST(i),ST(0): ST(i) = ST(i) / ST(0)
static void OpFdivrEstSt(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, FpuDiv(m, StRm(m, rde), St0(m)));
}

static void OpFaddp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuAdd(m, St0(m), StRm(m, rde)));
}

static void OpFmulp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuMul(m, St0(m), StRm(m, rde)));
}

static void OpFcompp(struct Machine *m, u64 rde) {
  OpFcomp(m, rde);
  FpuPop(m);
}

static void OpFsubp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuSub(m, St0(m), StRm(m, rde)));
}

static void OpFsubrp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuSub(m, StRm(m, rde), St0(m)));  // ST(i), not ST(1)
}

static void OpFdivp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuDiv(m, St0(m), StRm(m, rde)));
}

static void OpFdivrp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, FpuDiv(m, StRm(m, rde), St0(m)));
}

static void OpFadds(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuAdd(m, St0(m), FpuGetMemoryFloat(m)));
}

static void OpFmuls(struct Machine *m, u64 rde) {
  FpuSetSt0(m, FpuMul(m, St0(m), FpuGetMemoryFloat(m)));
}

static void OpFcoms(struct Machine *m) {
  FpuCompare(m, FpuGetMemoryFloat(m));
}

static void OpFcomps(struct Machine *m) {
  OpFcoms(m);
  FpuPop(m);
}

static void OpFsubs(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, St0(m), FpuGetMemoryFloat(m)));
}

static void OpFsubrs(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, FpuGetMemoryFloat(m), St0(m)));
}

static void OpFdivs(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, St0(m), FpuGetMemoryFloat(m)));
}

static void OpFdivrs(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, FpuGetMemoryFloat(m), St0(m)));
}

static void OpFaddl(struct Machine *m) {
  FpuSetSt0(m, FpuAdd(m, St0(m), FpuGetMemoryDouble(m)));
}

static void OpFmull(struct Machine *m) {
  FpuSetSt0(m, FpuMul(m, St0(m), FpuGetMemoryDouble(m)));
}

static void OpFcoml(struct Machine *m) {
  FpuCompare(m, FpuGetMemoryDouble(m));
}

static void OpFcompl(struct Machine *m) {
  FpuCompare(m, FpuGetMemoryDouble(m));
  FpuPop(m);
}

static void OpFsubl(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, St0(m), FpuGetMemoryDouble(m)));
}

static void OpFsubrl(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, FpuGetMemoryDouble(m), St0(m)));
}

static void OpFdivl(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, St0(m), FpuGetMemoryDouble(m)));
}

static void OpFdivrl(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, FpuGetMemoryDouble(m), St0(m)));
}

static void OpFiaddl(struct Machine *m) {
  FpuSetSt0(m, FpuAdd(m, St0(m), FpuGetMemoryInt(m)));
}

static void OpFimull(struct Machine *m) {
  FpuSetSt0(m, FpuMul(m, St0(m), FpuGetMemoryInt(m)));
}

static void OpFicoml(struct Machine *m) {
  FpuCompare(m, FpuGetMemoryInt(m));
}

static void OpFicompl(struct Machine *m) {
  OpFicoml(m);
  FpuPop(m);
}

static void OpFisubl(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, St0(m), FpuGetMemoryInt(m)));
}

static void OpFisubrl(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, FpuGetMemoryInt(m), St0(m)));
}

static void OpFidivl(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, St0(m), FpuGetMemoryInt(m)));
}

static void OpFidivrl(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, FpuGetMemoryInt(m), St0(m)));
}

static void OpFiadds(struct Machine *m) {
  FpuSetSt0(m, FpuAdd(m, St0(m), FpuGetMemoryShort(m)));
}

static void OpFimuls(struct Machine *m) {
  FpuSetSt0(m, FpuMul(m, St0(m), FpuGetMemoryShort(m)));
}

static void OpFicoms(struct Machine *m) {
  FpuCompare(m, FpuGetMemoryShort(m));
}

static void OpFicomps(struct Machine *m) {
  OpFicoms(m);
  FpuPop(m);
}

static void OpFisubs(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, St0(m), FpuGetMemoryShort(m)));
}

static void OpFisubrs(struct Machine *m) {
  FpuSetSt0(m, FpuSub(m, FpuGetMemoryShort(m), St0(m)));
}

static void OpFidivs(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, St0(m), FpuGetMemoryShort(m)));
}

static void OpFidivrs(struct Machine *m) {
  FpuSetSt0(m, FpuDiv(m, FpuGetMemoryShort(m), St0(m)));
}

static void OpFsqrt(struct Machine *m) {
  FpuClearRoundup(m);
  FpuSetSt0(m, L(sqrt)(St0(m)));
}

static void OpFrndint(struct Machine *m) {
  FpuSetSt0(m, FpuRound(m, St0(m)));
}

static void OpFscale(struct Machine *m) {
  FpuClearRoundup(m);
  FpuSetSt0(m, fscale(St0(m), St1(m)));
}

static void OpFprem(struct Machine *m) {
  FpuSetSt0(m, x87remainder(m, St0(m), St1(m), false));
}

static void OpFprem1(struct Machine *m) {
  FpuSetSt0(m, x87remainder(m, St0(m), St1(m), true));
}

static void OpFdecstp(struct Machine *m) {
  m->fpu.sw = (m->fpu.sw & ~kFpuSwSp) | ((m->fpu.sw - (1 << 11)) & kFpuSwSp);
}

static void OpFincstp(struct Machine *m) {
  m->fpu.sw = (m->fpu.sw & ~kFpuSwSp) | ((m->fpu.sw + (1 << 11)) & kFpuSwSp);
}

static void OpFxtract(struct Machine *m) {
  fpu_t x = St0(m);
  FpuSetSt0(m, L(logb)(x));
  FpuPush(m, L(ldexp)(x, -L(ilogb)(x)));
}

static void OpFld(struct Machine *m, u64 rde) {
  FpuPush(m, StRm(m, rde));
}

static void OpFlds(struct Machine *m) {
  FpuPush(m, FpuGetMemoryFloat(m));
}

static void OpFsts(struct Machine *m) {
  FpuSetMemoryFloat(m, St0(m));
}

static void OpFstps(struct Machine *m) {
  OpFsts(m);
  FpuPop(m);
}

static void OpFstpt(struct Machine *m) {
  FpuSetMemoryLdbl(m, FpuPop(m));
}

static void OpFstl(struct Machine *m) {
  FpuSetMemoryDouble(m, St0(m));
}

static void OpFstpl(struct Machine *m) {
  OpFstl(m);
  FpuPop(m);
}

static void OpFst(struct Machine *m, u64 rde) {
  FpuSetStRm(m, rde, St0(m));
}

static void OpFstp(struct Machine *m, u64 rde) {
  FpuSetStRmPop(m, rde, St0(m));
}

static void OpFxch(struct Machine *m, u64 rde) {
  fpu_t t = StRm(m, rde);
  FpuSetStRm(m, rde, St0(m));
  FpuSetSt0(m, t);
}

static void OpFldt(struct Machine *m) {
  FpuPush(m, FpuGetMemoryLdbl(m));
}

static void OpFldl(struct Machine *m) {
  FpuPush(m, FpuGetMemoryDouble(m));
}

static fpu_t Fld1(void) {
  return 1;
}

static fpu_t Fldl2t(void) {
  return 0xd.49a784bcd1b8afep-2L; /* log₂10 */
}

static fpu_t Fldl2e(void) {
  return 0xb.8aa3b295c17f0bcp-3L; /* log₂𝑒 */
}

static fpu_t Fldpi(void) {
  return 0x1.921fb54442d1846ap+1L; /* π */
}

static fpu_t Fldlg2(void) {
  return 0x9.a209a84fbcff799p-5L; /* log₁₀2 */
}

static fpu_t Fldln2(void) {
  return 0xb.17217f7d1cf79acp-4L; /* logₑ2 */
}

static fpu_t Fldz(void) {
  return 0;
}

static void OpFldConstant(struct Machine *m, u64 rde) {
  fpu_t x;
  switch (ModrmRm(rde)) {
    CASE(0, x = Fld1());
    CASE(1, x = Fldl2t());
    CASE(2, x = Fldl2e());
    CASE(3, x = Fldpi());
    CASE(4, x = Fldlg2());
    CASE(5, x = Fldln2());
    CASE(6, x = Fldz());
    default:
      OpUdImpl(m);
  }
  FpuPush(m, x);
}

static void OpFilds(struct Machine *m) {
  FpuPush(m, FpuGetMemoryShort(m));
}

static void OpFildl(struct Machine *m) {
  FpuPush(m, FpuGetMemoryInt(m));
}

static void OpFildll(struct Machine *m) {
  FpuPush(m, FpuGetMemoryLong(m));
}

static void OpFisttpl(struct Machine *m) {
  FpuSetMemoryInt(m, FpuToI32(FpuPop(m)));
}

static void OpFisttpll(struct Machine *m) {
  FpuSetMemoryLong(m, FpuToI64(FpuPop(m)));
}

static void OpFisttps(struct Machine *m) {
  FpuSetMemoryShort(m, FpuToI16(FpuPop(m)));
}

static void OpFists(struct Machine *m) {
  FpuSetMemoryShort(m, FpuToI16(FpuRound(m, St0(m))));
}

static void OpFistl(struct Machine *m) {
  FpuSetMemoryInt(m, FpuToI32(FpuRound(m, St0(m))));
}

static void OpFistll(struct Machine *m) {
  FpuSetMemoryLong(m, FpuToI64(FpuRound(m, St0(m))));
}

static void OpFistpl(struct Machine *m) {
  OpFistl(m);
  FpuPop(m);
}

static void OpFistpll(struct Machine *m) {
  OpFistll(m);
  FpuPop(m);
}

static void OpFistps(struct Machine *m) {
  OpFists(m);
  FpuPop(m);
}

static void OpFcomi(struct Machine *m, u64 rde) {
  fpu_t x, y;
  x = St0(m);
  y = StRm(m, rde);
  if (!isunordered(x, y)) {
    m->flags = SetFlag(m->flags, FLAGS_ZF, x == y);
    m->flags = SetFlag(m->flags, FLAGS_CF, x < y);
    m->flags = SetFlag(m->flags, FLAGS_PF, false);
  } else {
    m->fpu.sw |= kFpuSwIe;
    m->flags = SetFlag(m->flags, FLAGS_ZF, true);
    m->flags = SetFlag(m->flags, FLAGS_CF, true);
    m->flags = SetFlag(m->flags, FLAGS_PF, true);
  }
}

static void OpFucom(struct Machine *m, u64 rde) {
  FpuCompare(m, StRm(m, rde));
}

static void OpFucomp(struct Machine *m, u64 rde) {
  FpuCompare(m, StRm(m, rde));
  FpuPop(m);
}

static void OpFcomip(struct Machine *m, u64 rde) {
  OpFcomi(m, rde);
  FpuPop(m);
}

static void OpFucomi(struct Machine *m, u64 rde) {
  OpFcomi(m, rde);
}

static void OpFucomip(struct Machine *m, u64 rde) {
  OpFcomip(m, rde);
}

static void OpFfree(struct Machine *m, u64 rde) {
  FpuSetTag(m, ModrmRm(rde), kFpuTagEmpty);
}

static void OpFfreep(struct Machine *m, u64 rde) {
  if (ModrmRm(rde)) OpFfree(m, rde);
  FpuPop(m);
}

static void OpFstswMw(struct Machine *m) {
  FpuSetMemoryShort(m, m->fpu.sw);
}

static void OpFstswAx(struct Machine *m) {
  Write16(m->ax, m->fpu.sw);
}

static void SetFpuEnv(struct Machine *m, u8 p[28]) {
  Write16(p + 0, m->fpu.cw);
  Write16(p + 4, m->fpu.sw);
  Write16(p + 8, m->fpu.tw);
  Write64(p + 12, m->fpu.ip);
  Write16(p + 18, m->fpu.op);
  Write64(p + 20, m->fpu.dp);
}

static void GetFpuEnv(struct Machine *m, u8 p[28]) {
  m->fpu.cw = Read16(p + 0);
  m->fpu.sw = Read16(p + 4);
  m->fpu.tw = Read16(p + 8);
}

static void OpFstenv(struct Machine *m) {
  void *p[2];
  u8 b[28];
  SetFpuEnv(m, BeginStore(m, m->fpu.dp, sizeof(b), p, b));
  EndStore(m, m->fpu.dp, sizeof(b), p, b);
}

static void OpFldenv(struct Machine *m) {
  u8 b[28];
  GetFpuEnv(m, Load(m, m->fpu.dp, sizeof(b), b));
}

static void OpFsave(struct Machine *m) {
  int i;
  void *p[2];
  u8 *a, b[108], t[16];
  a = BeginStore(m, m->fpu.dp, sizeof(b), p, b);
  SetFpuEnv(m, a);
  memset(t, 0, sizeof(t));
  for (i = 0; i < 8; ++i) {
    SerializeLdbl(a + 28 + i * 10, *FpuSt(m, i));
  }
  EndStore(m, m->fpu.dp, sizeof(b), p, b);
  OpFinit(m);
}

static void OpFrstor(struct Machine *m) {
  int i;
  u8 *a, b[108];
  a = Load(m, m->fpu.dp, sizeof(b), b);
  GetFpuEnv(m, a);
  for (i = 0; i < 8; ++i) {
    *FpuSt(m, i) = DeserializeLdbl(a + 28 + i * 10);
  }
}

static void OpFnclex(struct Machine *m) {
  m->fpu.sw &= ~(kFpuSwIe | kFpuSwDe | kFpuSwZe | kFpuSwOe | kFpuSwUe |
                 kFpuSwPe | kFpuSwEs | kFpuSwSf | kFpuSwBf);
}

static void OpFnop(struct Machine *m) {
  /* do nothing */
}

void OpFinit(struct Machine *m) {
  m->fpu.cw = 0x037f;
  m->fpu.sw = 0;
  m->fpu.tw = -1;
}

void OpFwait(P) {
  int sw, cw;
  sw = m->fpu.sw;
  cw = m->fpu.cw;
  if (((sw & kFpuSwIe) && !(cw & kFpuCwIm)) ||
      ((sw & kFpuSwDe) && !(cw & kFpuCwDm)) ||
      ((sw & kFpuSwZe) && !(cw & kFpuCwZm)) ||
      ((sw & kFpuSwOe) && !(cw & kFpuCwOm)) ||
      ((sw & kFpuSwUe) && !(cw & kFpuCwUm)) ||
      ((sw & kFpuSwPe) && !(cw & kFpuCwPm)) ||
      ((sw & kFpuSwSf) && !(cw & kFpuCwIm))) {
    HaltMachine(m, kMachineFpuException);
  }
}

int FpuGetTag(struct Machine *m, unsigned i) {
  unsigned t;
  t = m->fpu.tw;
  i += (m->fpu.sw & kFpuSwSp) >> 11;
  i &= 7;
  i *= 2;
  t &= 3 << i;
  t >>= i;
  return t;
}

void FpuSetTag(struct Machine *m, unsigned i, unsigned t) {
  i += (m->fpu.sw & kFpuSwSp) >> 11;
  t &= 3;
  i &= 7;
  i *= 2;
  m->fpu.tw &= ~(3 << i);
  m->fpu.tw |= t << i;
}

void FpuPush(struct Machine *m, fpu_t x) {
  if (FpuGetTag(m, -1) != kFpuTagEmpty) OnFpuStackOverflow(m);
  m->fpu.sw = (m->fpu.sw & ~kFpuSwSp) | ((m->fpu.sw - (1 << 11)) & kFpuSwSp);
  *FpuSt(m, 0) = FpuNarrow(m, x);
  FpuSetTag(m, 0, kFpuTagValid);
}

fpu_t FpuPop(struct Machine *m) {
  fpu_t x;
  if (FpuGetTag(m, 0) != kFpuTagEmpty) {
    x = *FpuSt(m, 0);
    FpuSetTag(m, 0, kFpuTagEmpty);
  } else {
    x = OnFpuStackUnderflow(m);
  }
  m->fpu.sw = (m->fpu.sw & ~kFpuSwSp) | ((m->fpu.sw + (1 << 11)) & kFpuSwSp);
  return x;
}

void OpFpu(P) {
  unsigned op;
  bool ismemory;
  op = Opcode(rde) & 7;
  ismemory = ModrmMod(rde) != 3;
  m->fpu.ip = MaskAddress(m->mode.omode, m->ip - Oplength(rde));
  m->fpu.op = op << 8 | ModrmMod(rde) << 6 | ModrmReg(rde) << 3 | ModrmRm(rde);
  m->fpu.dp = ismemory ? ComputeAddress(A) : 0;
  switch (DISP(op, ismemory, ModrmReg(rde))) {
    CASE(DISP(0xD8, FPUREG, 0), OpFaddStEst(m, rde));
    CASE(DISP(0xD8, FPUREG, 1), OpFmulStEst(m, rde));
    CASE(DISP(0xD8, FPUREG, 2), OpFcom(m, rde));
    CASE(DISP(0xD8, FPUREG, 3), OpFcomp(m, rde));
    CASE(DISP(0xD8, FPUREG, 4), OpFsubStEst(m, rde));
    CASE(DISP(0xD8, FPUREG, 5), OpFsubrStEst(m, rde));
    CASE(DISP(0xD8, FPUREG, 6), OpFdivStEst(m, rde));
    CASE(DISP(0xD8, FPUREG, 7), OpFdivrStEst(m, rde));
    CASE(DISP(0xD8, MEMORY, 0), OpFadds(m, rde));
    CASE(DISP(0xD8, MEMORY, 1), OpFmuls(m, rde));
    CASE(DISP(0xD8, MEMORY, 2), OpFcoms(m));
    CASE(DISP(0xD8, MEMORY, 3), OpFcomps(m));
    CASE(DISP(0xD8, MEMORY, 4), OpFsubs(m));
    CASE(DISP(0xD8, MEMORY, 5), OpFsubrs(m));
    CASE(DISP(0xD8, MEMORY, 6), OpFdivs(m));
    CASE(DISP(0xD8, MEMORY, 7), OpFdivrs(m));
    CASE(DISP(0xD9, FPUREG, 0), OpFld(m, rde));
    CASE(DISP(0xD9, FPUREG, 1), OpFxch(m, rde));
    CASE(DISP(0xD9, FPUREG, 2), OpFnop(m));
    CASE(DISP(0xD9, FPUREG, 3), OpFstp(m, rde));
    CASE(DISP(0xD9, FPUREG, 5), OpFldConstant(m, rde));
    CASE(DISP(0xD9, MEMORY, 0), OpFlds(m));
    CASE(DISP(0xD9, MEMORY, 2), OpFsts(m));
    CASE(DISP(0xD9, MEMORY, 3), OpFstps(m));
    CASE(DISP(0xD9, MEMORY, 4), OpFldenv(m));
    CASE(DISP(0xD9, MEMORY, 5), OpFldcw(m));
    CASE(DISP(0xD9, MEMORY, 6), OpFstenv(m));
    CASE(DISP(0xD9, MEMORY, 7), OpFstcw(m));
    CASE(DISP(0xDA, FPUREG, 0), OpFcmovb(m, rde));
    CASE(DISP(0xDA, FPUREG, 1), OpFcmove(m, rde));
    CASE(DISP(0xDA, FPUREG, 2), OpFcmovbe(m, rde));
    CASE(DISP(0xDA, FPUREG, 3), OpFcmovu(m, rde));
    CASE(DISP(0xDA, MEMORY, 0), OpFiaddl(m));
    CASE(DISP(0xDA, MEMORY, 1), OpFimull(m));
    CASE(DISP(0xDA, MEMORY, 2), OpFicoml(m));
    CASE(DISP(0xDA, MEMORY, 3), OpFicompl(m));
    CASE(DISP(0xDA, MEMORY, 4), OpFisubl(m));
    CASE(DISP(0xDA, MEMORY, 5), OpFisubrl(m));
    CASE(DISP(0xDA, MEMORY, 6), OpFidivl(m));
    CASE(DISP(0xDA, MEMORY, 7), OpFidivrl(m));
    CASE(DISP(0xDB, FPUREG, 0), OpFcmovnb(m, rde));
    CASE(DISP(0xDB, FPUREG, 1), OpFcmovne(m, rde));
    CASE(DISP(0xDB, FPUREG, 2), OpFcmovnbe(m, rde));
    CASE(DISP(0xDB, FPUREG, 3), OpFcmovnu(m, rde));
    CASE(DISP(0xDB, FPUREG, 5), OpFucomi(m, rde));
    CASE(DISP(0xDB, FPUREG, 6), OpFcomi(m, rde));
    CASE(DISP(0xDB, MEMORY, 0), OpFildl(m));
    CASE(DISP(0xDB, MEMORY, 1), OpFisttpl(m));
    CASE(DISP(0xDB, MEMORY, 2), OpFistl(m));
    CASE(DISP(0xDB, MEMORY, 3), OpFistpl(m));
    CASE(DISP(0xDB, MEMORY, 5), OpFldt(m));
    CASE(DISP(0xDB, MEMORY, 7), OpFstpt(m));
    CASE(DISP(0xDC, FPUREG, 0), OpFaddEstSt(m, rde));
    CASE(DISP(0xDC, FPUREG, 1), OpFmulEstSt(m, rde));
    CASE(DISP(0xDC, FPUREG, 2), OpFcom(m, rde));
    CASE(DISP(0xDC, FPUREG, 3), OpFcomp(m, rde));
    CASE(DISP(0xDC, FPUREG, 4), OpFsubEstSt(m, rde));
    CASE(DISP(0xDC, FPUREG, 5), OpFsubrEstSt(m, rde));
    CASE(DISP(0xDC, FPUREG, 6), OpFdivEstSt(m, rde));
    CASE(DISP(0xDC, FPUREG, 7), OpFdivrEstSt(m, rde));
    CASE(DISP(0xDC, MEMORY, 0), OpFaddl(m));
    CASE(DISP(0xDC, MEMORY, 1), OpFmull(m));
    CASE(DISP(0xDC, MEMORY, 2), OpFcoml(m));
    CASE(DISP(0xDC, MEMORY, 3), OpFcompl(m));
    CASE(DISP(0xDC, MEMORY, 4), OpFsubl(m));
    CASE(DISP(0xDC, MEMORY, 5), OpFsubrl(m));
    CASE(DISP(0xDC, MEMORY, 6), OpFdivl(m));
    CASE(DISP(0xDC, MEMORY, 7), OpFdivrl(m));
    CASE(DISP(0xDD, FPUREG, 0), OpFfree(m, rde));
    CASE(DISP(0xDD, FPUREG, 1), OpFxch(m, rde));
    CASE(DISP(0xDD, FPUREG, 2), OpFst(m, rde));
    CASE(DISP(0xDD, FPUREG, 3), OpFstp(m, rde));
    CASE(DISP(0xDD, FPUREG, 4), OpFucom(m, rde));
    CASE(DISP(0xDD, FPUREG, 5), OpFucomp(m, rde));
    CASE(DISP(0xDD, MEMORY, 0), OpFldl(m));
    CASE(DISP(0xDD, MEMORY, 1), OpFisttpll(m));
    CASE(DISP(0xDD, MEMORY, 2), OpFstl(m));
    CASE(DISP(0xDD, MEMORY, 3), OpFstpl(m));
    CASE(DISP(0xDD, MEMORY, 4), OpFrstor(m));
    CASE(DISP(0xDD, MEMORY, 6), OpFsave(m));
    CASE(DISP(0xDD, MEMORY, 7), OpFstswMw(m));
    CASE(DISP(0xDE, FPUREG, 0), OpFaddp(m, rde));
    CASE(DISP(0xDE, FPUREG, 1), OpFmulp(m, rde));
    CASE(DISP(0xDE, FPUREG, 2), OpFcomp(m, rde));
    CASE(DISP(0xDE, FPUREG, 3), OpFcompp(m, rde));
    CASE(DISP(0xDE, FPUREG, 4), OpFsubp(m, rde));
    CASE(DISP(0xDE, FPUREG, 5), OpFsubrp(m, rde));
    CASE(DISP(0xDE, FPUREG, 6), OpFdivp(m, rde));
    CASE(DISP(0xDE, FPUREG, 7), OpFdivrp(m, rde));
    CASE(DISP(0xDE, MEMORY, 0), OpFiadds(m));
    CASE(DISP(0xDE, MEMORY, 1), OpFimuls(m));
    CASE(DISP(0xDE, MEMORY, 2), OpFicoms(m));
    CASE(DISP(0xDE, MEMORY, 3), OpFicomps(m));
    CASE(DISP(0xDE, MEMORY, 4), OpFisubs(m));
    CASE(DISP(0xDE, MEMORY, 5), OpFisubrs(m));
    CASE(DISP(0xDE, MEMORY, 6), OpFidivs(m));
    CASE(DISP(0xDE, MEMORY, 7), OpFidivrs(m));
    CASE(DISP(0xDF, FPUREG, 0), OpFfreep(m, rde));
    CASE(DISP(0xDF, FPUREG, 1), OpFxch(m, rde));
    CASE(DISP(0xDF, FPUREG, 2), OpFstp(m, rde));
    CASE(DISP(0xDF, FPUREG, 3), OpFstp(m, rde));
    CASE(DISP(0xDF, FPUREG, 4), OpFstswAx(m));
    CASE(DISP(0xDF, FPUREG, 5), OpFucomip(m, rde));
    CASE(DISP(0xDF, FPUREG, 6), OpFcomip(m, rde));
    CASE(DISP(0xDF, MEMORY, 0), OpFilds(m));
    CASE(DISP(0xDF, MEMORY, 1), OpFisttps(m));
    CASE(DISP(0xDF, MEMORY, 2), OpFists(m));
    CASE(DISP(0xDF, MEMORY, 3), OpFistps(m));
    CASE(DISP(0xDF, MEMORY, 5), OpFildll(m));
    CASE(DISP(0xDF, MEMORY, 7), OpFistpll(m));
    case DISP(0xD9, FPUREG, 4):
      switch (ModrmRm(rde)) {
        CASE(0, OpFchs(m));
        CASE(1, OpFabs(m));
        CASE(4, OpFtst(m));
        CASE(5, OpFxam(m));
        default:
          OpUdImpl(m);
      }
      break;
    case DISP(0xD9, FPUREG, 6):
      switch (ModrmRm(rde)) {
        CASE(0, OpF2xm1(m));
        CASE(1, OpFyl2x(m));
        CASE(2, OpFptan(m));
        CASE(3, OpFpatan(m));
        CASE(4, OpFxtract(m));
        CASE(5, OpFprem1(m));
        CASE(6, OpFdecstp(m));
        CASE(7, OpFincstp(m));
        default:
          __builtin_unreachable();
      }
      break;
    case DISP(0xD9, FPUREG, 7):
      switch (ModrmRm(rde)) {
        CASE(0, OpFprem(m));
        CASE(1, OpFyl2xp1(m));
        CASE(2, OpFsqrt(m));
        CASE(3, OpFsincos(m));
        CASE(4, OpFrndint(m));
        CASE(5, OpFscale(m));
        CASE(6, OpFsin(m));
        CASE(7, OpFcos(m));
        default:
          __builtin_unreachable();
      }
      break;
    case DISP(0xDb, FPUREG, 4):
      switch (ModrmRm(rde)) {
        CASE(2, OpFnclex(m));
        CASE(3, OpFinit(m));
        default:
          OpUdImpl(m);
      }
      break;
    default:
      OpUdImpl(m);
  }
}

#else /* DISABLE_X87 */

void(OpFpu)(P) {
  unsigned op;
  bool ismemory;
  op = Opcode(rde) & 7;
  ismemory = ModrmMod(rde) != 3;
  m->fpu.dp = ismemory ? ComputeAddress(A) : 0;
  switch (DISP(op, ismemory, ModrmReg(rde))) {
    CASE(DISP(0xD9, MEMORY, 5), OpFldcw(m));
    CASE(DISP(0xD9, MEMORY, 7), OpFstcw(m));
    default:
      OpUdImpl(m);
  }
}

#endif /* DISABLE_X87 */
