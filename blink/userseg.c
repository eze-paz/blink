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
#include "blink/bus.h"
#include "blink/endian.h"
#include "blink/flags.h"
#include "blink/machine.h"
#include "blink/modrm.h"
#include "blink/rde.h"
#include "blink/x86.h"

// Segment registers as a 64-bit Linux program sees them. The segments are flat, so apart
// from fs and gs a selector is only a value that is loaded and read back; what matters is
// that reading one works, that a wrong one faults, and that iretq returns. (Wine reads cs
// and ss on every Windows system call, and goes back with iretq.) The descriptor tables of
// metal.c are for bare metal programs.

static bool IsNullSelector(u16 sel) {
  return !(sel & -4);
}

// can this be loaded into ds, es, fs or gs? the null selector, and what Linux has in its
// descriptor table for programs: 32-bit code, data, 64-bit code, and the cpu number
static bool IsUserSelector(u16 sel) {
  return IsNullSelector(sel) || (sel & -4) == 0x20 || (sel & -4) == 0x28 ||
         (sel & -4) == 0x30 || (sel & -4) == 0x78;
}

static _Noreturn void ThrowSelectorFault(struct Machine *m, u16 sel) {
  m->segverr = sel & -4;
  HaltMachine(m, 13);  // #GP: SIGSEGV, SI_KERNEL
}

// mov %sreg,r/m: a register is written with the operand size, memory always as 16 bits
void UserMovEvqpSw(P) {
  u16 sel;
  if (ModrmReg(rde) > 5) OpUdImpl(m);
  sel = m->seg[ModrmReg(rde)].sel;
  if (IsModrmRegister(rde)) {
    WriteRegister(rde, GetModrmRegisterWordPointerWriteOszRexw(A), sel);
  } else {
    Store16(GetModrmRegisterWordPointerWrite2(A), sel);
  }
}

// mov r/m16,%sreg
void UserMovSwEvqp(P) {
  u16 sel;
  unsigned sr = ModrmReg(rde);
  if (sr > 5 || sr == SREG_CS) OpUdImpl(m);
  sel = Load16(GetModrmRegisterWordPointerRead2(A));
  if (sr == SREG_SS ? sel != USER_DS_LINUX : !IsUserSelector(sel)) {
    ThrowSelectorFault(m, sel);
  }
  m->seg[sr].sel = sel;
  m->seg[sr].base = 0;
}

// iret: rip, cs, flags, rsp and ss from the stack. Nothing changes if any of it is wrong.
void UserIret(P) {
  int i, n;
  u8 b[8], *r;
  void *p[2];
  u64 sp, w[5];
  n = Rexw(rde) ? 8 : Osz(rde) ? 2 : 4;
  sp = Get64(m->sp);
  for (i = 0; i < 5; ++i) {
    r = AccessRam(m, sp + i * n, n, p, b, true);
    w[i] = n == 8 ? Load64(r) : n == 4 ? Load32(r) : Load16(r);
  }
  if ((u16)w[1] != USER_CS_LINUX) ThrowSelectorFault(m, w[1]);
  if ((u16)w[4] != USER_DS_LINUX) ThrowSelectorFault(m, w[4]);
  if ((i64)w[0] < -0x800000000000 || (i64)w[0] >= 0x800000000000) {
    ThrowSelectorFault(m, 0);
  }
  if (n == 2) w[2] = (m->flags & ~(u64)0xffff) | (u16)w[2];
  ImportFlags(m, w[2]);
  m->cs.sel = w[1];
  m->ss.sel = w[4];
  Put64(m->sp, w[3]);
  m->ip = w[0];
}
