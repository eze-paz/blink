/*-*- mode:c;indent-tabs-mode:nil;c-basic-offset:2;tab-width:8;coding:utf-8 -*-│
│ vi: set et ft=c ts=2 sts=2 sw=2 fenc=utf-8                               :vi │
╞══════════════════════════════════════════════════════════════════════════════╡
│ Copyright 2023 Justine Alexandra Roberts Tunney                              │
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
#include <math.h>
#include <string.h>

#include "blink/bitscan.h"
#include "blink/builtin.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/fround.h"
#include "blink/machine.h"
#include "blink/modrm.h"
#include "blink/pun.h"
#include "blink/rde.h"
#include "blink/sse4.h"
#include "blink/tsan.h"

/**
 * @fileoverview SSE4.1 and SSE4.2 (walios).
 *
 * Everything here is the 66 0F 38 xx and 66 0F 3A xx encodings; crc32 is in
 * crc32.c and popcnt in popcount.c. The operands are copied before anything is
 * written, since the destination may also be the source.
 */

static void SetSse4Flags(struct Machine *m, bool cf, bool zf, bool sf,
                         bool of) {
  m->flags = SetFlag(m->flags, FLAGS_CF, cf);
  m->flags = SetFlag(m->flags, FLAGS_ZF, zf);
  m->flags = SetFlag(m->flags, FLAGS_SF, sf);
  m->flags = SetFlag(m->flags, FLAGS_OF, of);
  m->flags = SetFlag(m->flags, FLAGS_AF, false);
  m->flags = SetFlag(m->flags, FLAGS_PF, false);
}

////////////////////////////////////////////////////////////////////////////////
// 66 0F 38 xx

// pmovsx / pmovzx: the memory operand is only as wide as what gets extended
static void Pmovx(P) {
  int i, n;
  u8 *p, s[8] = {0}, r[16];
  bool sx = (Opcode(rde) & 0xf0) == 0x20;
  switch (Opcode(rde) & 15) {
    case 0:  // bw
    case 3:  // wd
    case 5:  // dq
      p = GetModrmRegisterXmmPointerRead8(A);
      n = 8;
      break;
    case 1:  // bd
    case 4:  // wq
      p = GetModrmRegisterXmmPointerRead4(A);
      n = 4;
      break;
    default:  // bq
      p = IsModrmRegister(rde) ? XmmRexbRm(m, rde)
                               : ComputeReserveAddressRead(A, 2);
      n = 2;
      break;
  }
  IGNORE_RACES_START();
  memcpy(s, p, n);
  IGNORE_RACES_END();
  switch (Opcode(rde) & 15) {
    case 0:
      for (i = 0; i < 8; ++i) Put16(r + i * 2, sx ? (u16)(i8)s[i] : s[i]);
      break;
    case 1:
      for (i = 0; i < 4; ++i) Put32(r + i * 4, sx ? (u32)(i8)s[i] : s[i]);
      break;
    case 2:
      for (i = 0; i < 2; ++i) Put64(r + i * 8, sx ? (u64)(i8)s[i] : s[i]);
      break;
    case 3:
      for (i = 0; i < 4; ++i)
        Put32(r + i * 4, sx ? (u32)(i16)Get16(s + i * 2) : Get16(s + i * 2));
      break;
    case 4:
      for (i = 0; i < 2; ++i)
        Put64(r + i * 8, sx ? (u64)(i16)Get16(s + i * 2) : Get16(s + i * 2));
      break;
    default:
      for (i = 0; i < 2; ++i)
        Put64(r + i * 8, sx ? (u64)(i32)Get32(s + i * 4) : Get32(s + i * 4));
      break;
  }
  memcpy(XmmRexrReg(m, rde), r, 16);
}

#define LANES(N, W, EXPR)                     \
  for (i = 0; i < N; ++i) {                   \
    Put##W(r + i * (W / 8), EXPR);            \
  }                                           \
  break
#define X8  x[i]
#define Y8  y[i]
#define X16 Get16(x + i * 2)
#define Y16 Get16(y + i * 2)
#define X32 Get32(x + i * 4)
#define Y32 Get32(y + i * 4)
#define X64 Get64(x + i * 8)
#define Y64 Get64(y + i * 8)

static u16 Packusdw(i32 x) {
  return x < 0 ? 0 : x > 0xffff ? 0xffff : x;
}

void OpSse41(P) {
  int i, k;
  u8 *d, x[16], y[16], r[16];
  if (!Osz(rde)) {
    OpUdImpl(m);
    return;
  }
  switch (Opcode(rde)) {
    case 0x20 ... 0x25:
    case 0x30 ... 0x35:
      Pmovx(A);
      return;
    default:
      break;
  }
  d = XmmRexrReg(m, rde);
  IGNORE_RACES_START();
  memcpy(y, GetXmmAddress(A), 16);
  IGNORE_RACES_END();
  memcpy(x, d, 16);
  switch (Opcode(rde)) {
    case 0x10:  // pblendvb
      LANES(16, 8, m->xmm[0][i] & 0x80 ? Y8 : X8);
    case 0x14:  // blendvps
      LANES(4, 32, m->xmm[0][i * 4 + 3] & 0x80 ? Y32 : X32);
    case 0x15:  // blendvpd
      LANES(2, 64, m->xmm[0][i * 8 + 7] & 0x80 ? Y64 : X64);
    case 0x17:  // ptest
      SetSse4Flags(m,
                   !((Get64(y) & ~Get64(x)) | (Get64(y + 8) & ~Get64(x + 8))),
                   !((Get64(y) & Get64(x)) | (Get64(y + 8) & Get64(x + 8))),
                   false, false);
      return;
    case 0x28:  // pmuldq
      LANES(2, 64, (i64)(i32)Get32(x + i * 8) * (i32)Get32(y + i * 8));
    case 0x29:  // pcmpeqq
      LANES(2, 64, X64 == Y64 ? ~(u64)0 : 0);
    case 0x2B:  // packusdw
      for (i = 0; i < 4; ++i) {
        Put16(r + i * 2, Packusdw(X32));
        Put16(r + 8 + i * 2, Packusdw(Y32));
      }
      break;
    case 0x37:  // pcmpgtq
      LANES(2, 64, (i64)X64 > (i64)Y64 ? ~(u64)0 : 0);
    case 0x38:  // pminsb
      LANES(16, 8, (i8)X8 < (i8)Y8 ? X8 : Y8);
    case 0x39:  // pminsd
      LANES(4, 32, (i32)X32 < (i32)Y32 ? X32 : Y32);
    case 0x3A:  // pminuw
      LANES(8, 16, X16 < Y16 ? X16 : Y16);
    case 0x3B:  // pminud
      LANES(4, 32, X32 < Y32 ? X32 : Y32);
    case 0x3C:  // pmaxsb
      LANES(16, 8, (i8)X8 > (i8)Y8 ? X8 : Y8);
    case 0x3D:  // pmaxsd
      LANES(4, 32, (i32)X32 > (i32)Y32 ? X32 : Y32);
    case 0x3E:  // pmaxuw
      LANES(8, 16, X16 > Y16 ? X16 : Y16);
    case 0x3F:  // pmaxud
      LANES(4, 32, X32 > Y32 ? X32 : Y32);
    case 0x41:  // phminposuw
      for (k = 0, i = 1; i < 8; ++i) {
        if (Get16(y + i * 2) < Get16(y + k * 2)) k = i;
      }
      memset(r, 0, 16);
      Put16(r, Get16(y + k * 2));
      Put16(r + 2, k);
      break;
    default:
      OpUdImpl(m);
      return;
  }
  memcpy(d, r, 16);
}

////////////////////////////////////////////////////////////////////////////////
// 66 0F 3A xx ib

// bits 0-1: rounding mode, bit 2: use the one in MXCSR instead
static int RoundMode(struct Machine *m, u64 imm) {
  return imm & 4 ? MxcsrRc(m) : imm & 3;
}

static u32 RoundS(u32 x, int rc) {
  union FloatPun u;
  if ((x & 0x7fffffff) > 0x7f800000) return x | 0x00400000;  // quiet the NaN
  u.i = x;
  switch (rc) {
    case 0: u.f = rintf(u.f); break;
    case 1: u.f = floorf(u.f); break;
    case 2: u.f = ceilf(u.f); break;
    default: u.f = truncf(u.f); break;
  }
  return u.i;
}

static u64 RoundD(u64 x, int rc) {
  union DoublePun u;
  if ((x & 0x7fffffffffffffff) > 0x7ff0000000000000) {
    return x | 0x0008000000000000;
  }
  u.i = x;
  switch (rc) {
    case 0: u.f = rint(u.f); break;
    case 1: u.f = floor(u.f); break;
    case 2: u.f = ceil(u.f); break;
    default: u.f = trunc(u.f); break;
  }
  return u.i;
}

// x86 keeps the first operand's NaN; the host may keep either (or, in wasm, neither)
static float DotS(int op, float x, float y, int rc) {
  union FloatPun u;
  u.f = x;
  if ((u.i & 0x7fffffff) <= 0x7f800000) {
    u.f = y;
    if ((u.i & 0x7fffffff) <= 0x7f800000) {
      u.f = rc ? FroundS(op, x, y, rc) : op == kFroundAdd ? x + y : x * y;
      if ((u.i & 0x7fffffff) > 0x7f800000) u.i = 0xffc00000;  // made here
      return u.f;
    }
  }
  u.i |= 0x00400000;
  return u.f;
}

static double DotD(int op, double x, double y, int rc) {
  union DoublePun u;
  u.f = x;
  if ((u.i & 0x7fffffffffffffff) <= 0x7ff0000000000000) {
    u.f = y;
    if ((u.i & 0x7fffffffffffffff) <= 0x7ff0000000000000) {
      u.f = rc ? FroundD(op, x, y, rc) : op == kFroundAdd ? x + y : x * y;
      if ((u.i & 0x7fffffffffffffff) > 0x7ff0000000000000) {
        u.i = 0xfff8000000000000;
      }
      return u.f;
    }
  }
  u.i |= 0x0008000000000000;
  return u.f;
}

static void Dpps(struct Machine *m, u8 r[16], const u8 x[16], const u8 y[16],
                 u64 imm) {
  int i, rc = MxcsrRc(m);
  union FloatPun a, b, t[4];
  for (i = 0; i < 4; ++i) {
    t[i].i = 0;
    if (imm & (16 << i)) {
      a.i = Get32(x + i * 4);
      b.i = Get32(y + i * 4);
      t[i].f = DotS(kFroundMul, a.f, b.f, rc);
    }
  }
  t[0].f = DotS(kFroundAdd, t[0].f, t[1].f, rc);
  t[2].f = DotS(kFroundAdd, t[2].f, t[3].f, rc);
  t[0].f = DotS(kFroundAdd, t[0].f, t[2].f, rc);
  for (i = 0; i < 4; ++i) Put32(r + i * 4, imm & (1 << i) ? t[0].i : 0);
}

static void Dppd(struct Machine *m, u8 r[16], const u8 x[16], const u8 y[16],
                 u64 imm) {
  int i, rc = MxcsrRc(m);
  union DoublePun a, b, t[2];
  for (i = 0; i < 2; ++i) {
    t[i].i = 0;
    if (imm & (16 << i)) {
      a.i = Get64(x + i * 8);
      b.i = Get64(y + i * 8);
      t[i].f = DotD(kFroundMul, a.f, b.f, rc);
    }
  }
  t[0].f = DotD(kFroundAdd, t[0].f, t[1].f, rc);
  for (i = 0; i < 2; ++i) Put64(r + i * 8, imm & (1 << i) ? t[0].i : 0);
}

static void Mpsadbw(u8 r[16], const u8 x[16], const u8 y[16], u64 imm) {
  int i, k, s, d;
  x += (imm >> 2 & 1) * 4;
  y += (imm & 3) * 4;
  for (i = 0; i < 8; ++i) {
    for (s = k = 0; k < 4; ++k) {
      d = x[i + k] - y[k];
      s += d < 0 ? -d : d;
    }
    Put16(r + i * 2, s);
  }
}

// pextrb, pextrw, pextrd/q, extractps: a register gets the value zero extended,
// memory only as many bytes as the element has
static void Pextr(P) {
  u64 v;
  u8 *p, *x = XmmRexrReg(m, rde);
  int n;
  switch (Opcode(rde)) {
    case 0x14:
      n = 1;
      v = x[uimm0 & 15];
      break;
    case 0x15:
      n = 2;
      v = Get16(x + (uimm0 & 7) * 2);
      break;
    default:
      if (Opcode(rde) == 0x16 && Rexw(rde)) {
        n = 8;
        v = Get64(x + (uimm0 & 1) * 8);
      } else {
        n = 4;
        v = Get32(x + (uimm0 & 3) * 4);
      }
      break;
  }
  if (IsModrmRegister(rde)) {
    Put64(RegRexbRm(m, rde), v);
  } else {
    p = ComputeReserveAddressWrite(A, n);
    IGNORE_RACES_START();
    switch (n) {
      case 1: *p = v; break;
      case 2: Write16(p, v); break;
      case 4: Write32(p, v); break;
      default: Write64(p, v); break;
    }
    IGNORE_RACES_END();
  }
}

// pinsrb, pinsrd/q, insertps
static void Pinsr(P) {
  int i;
  u32 v;
  u8 *p, *x = XmmRexrReg(m, rde);
  IGNORE_RACES_START();
  switch (Opcode(rde)) {
    case 0x20:
      x[uimm0 & 15] = *GetModrmRegisterWordPointerRead(A, 1);
      break;
    case 0x21:
      if (IsModrmRegister(rde)) {
        v = Get32(XmmRexbRm(m, rde) + (uimm0 >> 6 & 3) * 4);
      } else {
        v = Read32(ComputeReserveAddressRead4(A));
      }
      Put32(x + (uimm0 >> 4 & 3) * 4, v);
      for (i = 0; i < 4; ++i) {
        if (uimm0 & (1 << i)) Put32(x + i * 4, 0);
      }
      break;
    default:
      p = GetModrmRegisterWordPointerRead(A, Rexw(rde) ? 8 : 4);
      if (Rexw(rde)) {
        Put64(x + (uimm0 & 1) * 8, Read64(p));
      } else {
        Put32(x + (uimm0 & 3) * 4, Read32(p));
      }
      break;
  }
  IGNORE_RACES_END();
}

static i32 StrElement(const u8 *p, int i, int fmt) {
  switch (fmt) {
    case 0: return p[i];
    case 1: return Get16(p + i * 2);
    case 2: return (i8)p[i];
    default: return (i16)Get16(p + i * 2);
  }
}

static int StrImplicitLength(const u8 *p, int n, int fmt) {
  int i;
  for (i = 0; i < n; ++i) {
    if (!StrElement(p, i, fmt)) break;
  }
  return i;
}

static int StrExplicitLength(const u8 *reg, int n, bool rexw) {
  i64 x = rexw ? (i64)Get64(reg) : (i32)Get32(reg);
  if (x < -n || x > n) return n;
  return x < 0 ? -x : x;
}

// pcmpestrm, pcmpestri, pcmpistrm, pcmpistri. x is the first operand (the set,
// the ranges, or the needle), y the second (the text); bit j of the result is
// about y[j].
static void Pcmpstr(P) {
  u32 res = 0;
  i32 a[16], b[16];
  u8 x[16], y[16], r[16];
  int i, j, n, la, lb, fmt = uimm0 & 3;
  bool hit;
  IGNORE_RACES_START();
  memcpy(y, GetModrmRegisterXmmPointerRead16(A), 16);  // no alignment needed
  IGNORE_RACES_END();
  memcpy(x, XmmRexrReg(m, rde), 16);
  n = fmt & 1 ? 8 : 16;
  if (Opcode(rde) & 2) {
    la = StrImplicitLength(x, n, fmt);
    lb = StrImplicitLength(y, n, fmt);
  } else {
    la = StrExplicitLength(m->ax, n, Rexw(rde));
    lb = StrExplicitLength(m->dx, n, Rexw(rde));
  }
  for (i = 0; i < n; ++i) {
    a[i] = StrElement(x, i, fmt);
    b[i] = StrElement(y, i, fmt);
  }
  switch (uimm0 >> 2 & 3) {
    case 0:  // equal any
      for (j = 0; j < lb; ++j) {
        for (i = 0; i < la; ++i) {
          if (a[i] == b[j]) {
            res |= 1u << j;
            break;
          }
        }
      }
      break;
    case 1:  // ranges
      for (j = 0; j < lb; ++j) {
        for (i = 0; i + 1 < la; i += 2) {
          if (a[i] <= b[j] && b[j] <= a[i + 1]) {
            res |= 1u << j;
            break;
          }
        }
      }
      break;
    case 2:  // equal each
      for (j = 0; j < n; ++j) {
        hit = j < la && j < lb ? a[j] == b[j] : j >= la && j >= lb;
        res |= (u32)hit << j;
      }
      break;
    default:  // equal ordered
      for (j = 0; j < n; ++j) {
        hit = true;
        for (i = 0; hit && i < la && i + j < n; ++i) {
          hit = i + j < lb && a[i] == b[i + j];
        }
        res |= (u32)hit << j;
      }
      break;
  }
  switch (uimm0 >> 4 & 3) {
    case 1:
      res ^= (1u << n) - 1;
      break;
    case 3:
      res ^= (1u << lb) - 1;
      break;
    default:
      break;
  }
  if (Opcode(rde) & 1) {
    if (!res) {
      i = n;
    } else if (uimm0 & 64) {
      i = bsr(res);
    } else {
      i = bsf(res);
    }
    Put64(m->cx, i);
  } else {
    memset(r, 0, 16);
    if (!(uimm0 & 64)) {
      Put16(r, res);
    } else {
      for (i = 0; i < n; ++i) {
        if (!(res >> i & 1)) continue;
        if (n == 8) {
          Put16(r + i * 2, 0xffff);
        } else {
          r[i] = 0xff;
        }
      }
    }
    memcpy(m->xmm[0], r, 16);
  }
  SetSse4Flags(m, !!res, lb < n, la < n, res & 1);
}

void OpSse4Imm(P) {
  int i, rc;
  u8 *d, x[16], y[16], r[16];
  if (!Osz(rde)) {
    OpUdImpl(m);
    return;
  }
  d = XmmRexrReg(m, rde);
  switch (Opcode(rde)) {
    case 0x0A:  // roundss
      rc = RoundMode(m, uimm0);
      Put32(d, RoundS(Read32(GetModrmRegisterXmmPointerRead4(A)), rc));
      return;
    case 0x0B:  // roundsd
      rc = RoundMode(m, uimm0);
      Put64(d, RoundD(Read64(GetModrmRegisterXmmPointerRead8(A)), rc));
      return;
    case 0x14:  // pextrb
    case 0x15:  // pextrw
    case 0x16:  // pextrd, pextrq
    case 0x17:  // extractps
      Pextr(A);
      return;
    case 0x20:  // pinsrb
    case 0x21:  // insertps
    case 0x22:  // pinsrd, pinsrq
      Pinsr(A);
      return;
    case 0x60:  // pcmpestrm
    case 0x61:  // pcmpestri
    case 0x62:  // pcmpistrm
    case 0x63:  // pcmpistri
      Pcmpstr(A);
      return;
    default:
      break;
  }
  IGNORE_RACES_START();
  memcpy(y, GetXmmAddress(A), 16);
  IGNORE_RACES_END();
  memcpy(x, d, 16);
  switch (Opcode(rde)) {
    case 0x08:  // roundps
      rc = RoundMode(m, uimm0);
      LANES(4, 32, RoundS(Y32, rc));
    case 0x09:  // roundpd
      rc = RoundMode(m, uimm0);
      LANES(2, 64, RoundD(Y64, rc));
    case 0x0C:  // blendps
      LANES(4, 32, uimm0 >> i & 1 ? Y32 : X32);
    case 0x0D:  // blendpd
      LANES(2, 64, uimm0 >> i & 1 ? Y64 : X64);
    case 0x0E:  // pblendw
      LANES(8, 16, uimm0 >> i & 1 ? Y16 : X16);
    case 0x40:  // dpps
      Dpps(m, r, x, y, uimm0);
      break;
    case 0x41:  // dppd
      Dppd(m, r, x, y, uimm0);
      break;
    case 0x42:  // mpsadbw
      Mpsadbw(r, x, y, uimm0);
      break;
    default:
      OpUdImpl(m);
      return;
  }
  memcpy(d, r, 16);
}
