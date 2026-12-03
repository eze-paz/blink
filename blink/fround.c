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
#include "blink/fround.h"

#include <math.h>

// SSE arithmetic honoring MXCSR.RC for the directed modes. The host computes
// round-to-nearest (wasm has no other mode), so the result is moved one ulp
// when the exact error points the other way. The error is exact: TwoSum for
// add/sub, fma for mul/div/sqrt, and float operands are widened to double.

static int Sign(double e) {
  return (e > 0) - (e < 0);
}

// sign of (exact result - r). Operands are scaled to [0.5, 1) by frexp and r by
// the matching power of two (exact: r is a scaled copy of the true result), so
// the fma residual is exact even when r is subnormal or underflowed to zero.
static int ErrSignD(int op, double x, double y, double r) {
  int ex, ey, k;
  double b, e, mx, my, rm;
  switch (op) {
    case kFroundAdd:
    case kFroundSub:
      if (op == kFroundSub) y = -y;
      b = r - x;
      return Sign((x - (r - b)) + (y - b));  // TwoSum: x + y == r + e exactly
    case kFroundMul:
      if (!x || !y) return 0;
      mx = frexp(x, &ex);
      my = frexp(y, &ey);
      rm = ldexp(r, -(ex + ey));
      return Sign(fma(mx, my, -rm));
    case kFroundDiv:
      if (!x || !y) return 0;
      mx = frexp(x, &ex);
      my = frexp(y, &ey);
      rm = ldexp(r, -(ex - ey));
      e = fma(-rm, my, mx);  // mx - rm*my, same sign as (exact - r) * y
      return signbit(y) ? -Sign(e) : Sign(e);
    default:  // sqrt
      if (!x || x < 0) return 0;
      mx = frexp(x, &ex);
      if (ex & 1) mx *= 2, --ex;  // x = mx * 2^ex, ex even, mx in [0.5, 2)
      k = ex / 2;
      rm = ldexp(r, -k);
      return Sign(fma(-rm, rm, mx));
  }
}

static double Nudge(double r, int err, int rc) {
  if (!err) return r;
  switch (rc) {
    case 1:  // toward -inf
      return err < 0 ? nextafter(r, -INFINITY) : r;
    case 2:  // toward +inf
      return err > 0 ? nextafter(r, INFINITY) : r;
    default:  // toward zero
      return (err < 0 && r > 0) || (err > 0 && r < 0) ? nextafter(r, 0) : r;
  }
}

static double Overflowed(double r, int rc) {  // nearest gave +-inf
  if (rc == 3 || (rc == 1 && r > 0) || (rc == 2 && r < 0)) {
    return copysign(DBL_MAX, r);
  }
  return r;
}

double FroundD(int op, double x, double y, int rc) {
  double r;
  switch (op) {
    case kFroundAdd:
      r = x + y;
      break;
    case kFroundSub:
      r = x - y;
      break;
    case kFroundMul:
      r = x * y;
      break;
    case kFroundDiv:
      r = x / y;
      break;
    default:
      r = sqrt(x);
      break;
  }
  if (!rc || isnan(r)) return r;
  if (isinf(r)) {
    if (isinf(x) || (op != kFroundSqrt && isinf(y)) ||
        (op == kFroundDiv && !y)) {
      return r;  // exact infinity
    }
    return Overflowed(r, rc);
  }
  if (!r && (op == kFroundAdd || op == kFroundSub)) {
    // an exact zero sum is +0 except toward -inf, where it's -0 unless both
    // operands are +0 (IEEE 754 6.3); an inexact one was nudged below anyway
    double Y = op == kFroundSub ? -y : y;
    if (x + Y == 0 && !(x == 0 && Y == 0 && signbit(x) == signbit(Y))) {
      return rc == 1 ? -0. : 0.;
    }
  }
  return Nudge(r, ErrSignD(op, x, y, r), rc);
}

float FroundS(int op, float x, float y, int rc) {
  float r;
  double d, e, t, b, X = x, Y = y;
  int err;
  switch (op) {
    case kFroundAdd:
      r = x + y;
      break;
    case kFroundSub:
      r = x - y;
      break;
    case kFroundMul:
      r = x * y;
      break;
    case kFroundDiv:
      r = x / y;
      break;
    default:
      r = sqrtf(x);
      break;
  }
  if (!rc || isnan(r)) return r;
  if (isinf(r)) {
    if (isinf(x) || (op != kFroundSqrt && isinf(y)) ||
        (op == kFroundDiv && !y)) {
      return r;
    }
    if (rc == 3 || (rc == 1 && r > 0) || (rc == 2 && r < 0)) {
      return copysignf(FLT_MAX, r);
    }
    return r;
  }
  switch (op) {
    case kFroundAdd:
    case kFroundSub:
      if (op == kFroundSub) Y = -Y;
      d = X + Y;
      b = d - X;
      e = (X - (d - b)) + (Y - b);  // X + Y == d + e
      t = d - (double)r;            // exact: d and r are within a float ulp
      err = t ? (t > 0 ? 1 : -1) : (e > 0) - (e < 0);
      break;
    case kFroundMul:
      d = X * Y;  // exact: 24 + 24 bits
      err = (d > r) - (d < r);
      break;
    case kFroundDiv:
      e = fma(-(double)r, Y, X);  // exact: 48-bit product
      if (signbit(Y)) e = -e;
      err = (e > 0) - (e < 0);
      break;
    default:
      e = fma(-(double)r, r, X);
      err = (e > 0) - (e < 0);
      break;
  }
  if (!err && !r && (op == kFroundAdd || op == kFroundSub) &&
      !(X == 0 && Y == 0 && signbit(X) == signbit(Y))) {
    return rc == 1 ? -0.f : 0.f;  // exact cancellation: see FroundD
  }
  if (!err) return r;
  switch (rc) {
    case 1:
      return err < 0 ? nextafterf(r, -INFINITY) : r;
    case 2:
      return err > 0 ? nextafterf(r, INFINITY) : r;
    default:
      return (err < 0 && r > 0) || (err > 0 && r < 0) ? nextafterf(r, 0) : r;
  }
}
