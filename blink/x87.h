#ifndef BLINK_X87_H_
#define BLINK_X87_H_
#include <float.h>

// x87 register type. Real x87 keeps a 64-bit significand; a host long double
// that is the x87 format itself (x86) or IEEE binary128 (wasm32, aarch64 Linux)
// holds that exactly, and fpu.c rounds every result to 64 bits. Hosts whose long
// double is just double (macOS arm64, MSVC) fall back to double precision.
#if LDBL_MANT_DIG == 64 || LDBL_MANT_DIG == 113
#define X87_EXTENDED 1
typedef long double fpu_t;
#else
#define X87_EXTENDED 0
typedef double fpu_t;
#endif

#endif /* BLINK_X87_H_ */
