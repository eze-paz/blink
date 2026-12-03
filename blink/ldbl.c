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
#include "blink/ldbl.h"

#include "blink/endian.h"
#include "blink/macros.h"
#include "blink/pun.h"

#include <string.h>

#if LDBL_MANT_DIG == 64

// host long double is the x87 format: the first 10 bytes are the image
u8 *SerializeLdbl(u8 b[10], fpu_t f) {
  memcpy(b, &f, 10);
  return b;
}

fpu_t DeserializeLdbl(const u8 b[10]) {
  fpu_t f = 0;
  memcpy(&f, b, 10);
  return f;
}

#elif LDBL_MANT_DIG == 113

// IEEE binary128 and x87 extended share the exponent (15 bits, bias 16383)
// and the subnormal scale lines up: the x87 significand (explicit integer bit
// + 63 fraction bits) is the binary128 one shifted right by 49 bits.

typedef unsigned __int128 u128;

static u128 Bits(fpu_t f) {
  u128 v;
  memcpy(&v, &f, 16);
  return v;
}

u8 *SerializeLdbl(u8 b[10], fpu_t f) {
  u128 v = Bits(f);
  unsigned se = v >> 112;  // sign and exponent
  unsigned e = se & 0x7fff;
  u64 frac = (u64)((v & (((u128)1 << 112) - 1)) >> 49);
  u64 mant = frac | (u64)(e != 0) << 63;  // explicit integer bit
  if (e == 0x7fff && (v & (((u128)1 << 112) - 1)) && !frac) {
    mant |= 1ull << 62;  // NaN whose payload sat in the dropped bits
  }
  Write64(b, mant);
  Write16(b + 8, se);
  return b;
}

fpu_t DeserializeLdbl(const u8 b[10]) {
  fpu_t f;
  u128 v;
  u64 mant = Read64(b);
  unsigned se = Read16(b + 8);
  unsigned e = se & 0x7fff;
  if (!e) {
    // denormal (or pseudo-denormal, whose integer bit carries into e=1)
    v = (u128)mant << 49;
  } else if (e != 0x7fff && !(mant >> 63)) {
    v = (u128)0x7fff << 112 | (u128)1 << 111;  // unnormal: invalid, a NaN
  } else {
    v = (u128)e << 112 | (u128)(mant & 0x7fffffffffffffff) << 49;
  }
  v |= (u128)(se >> 15) << 127;
  memcpy(&f, &v, 16);
  return f;
}

#else

u8 *SerializeLdbl(u8 b[10], fpu_t f) {
  int e;
  union DoublePun u = {f};
  e = (u.i >> 52) & 0x7ff;
  if (!e) {
    e = 0;
  } else if (e == 0x7ff) {
    e = 0x7fff;
  } else {
    e -= 0x3ff;
    e += 0x3fff;
  }
  Write16(b + 8, e | u.i >> 63 << 15);
  Write64(b, (u.i & 0x000fffffffffffff) << 11 | (u64) !!u.f << 63);
  return b;
}

fpu_t DeserializeLdbl(const u8 b[10]) {
  union DoublePun u;
  u.i = (u64)(MAX(-1023, MIN(1024, ((Read16(b + 8) & 0x7fff) - 0x3fff))) + 1023)
            << 52 |
        ((Read64(b) & 0x7fffffffffffffff) + (1 << (11 - 1))) >> 11 |
        (u64)(b[9] >> 7) << 63;
  return u.f;
}

#endif
