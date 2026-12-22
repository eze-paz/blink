#ifndef BLINK_TUNABLES_H_
#define BLINK_TUNABLES_H_
#include <stdint.h>

#include "blink/builtin.h"

#define BLINK_MAJOR 1
#define BLINK_MINOR 1
#define BLINK_PATCH 0

#define LINUX_MAJOR 4
#define LINUX_MINOR 5
#define LINUX_PATCH 0

#define MKVERSION_(x, y, z) #x "." #y "." #z
#define MKVERSION(x, y, z)  MKVERSION_(x, y, z)
#define LINUX_VERSION       MKVERSION(LINUX_MAJOR, LINUX_MINOR, LINUX_PATCH)
#define BLINK_VERSION       MKVERSION(BLINK_MAJOR, BLINK_MINOR, BLINK_PATCH)

#if CAN_64BIT && defined(__APPLE__)
#define kSkew 0x088800000000
#else
#define kSkew 0x000000000000
#endif

#ifdef BLINK_WINDOW
// guest [0, kWindowSize) sits at one host block (g_winbase): generated code reaches it
// with one compare and no page lookup, so the program, its libraries, brk, stack and
// the first mmaps are all packed into it. Above it the usual page tables still work.
#define kWindowSize    0x40000000
#define kWindowLow     0x10000  // below this, generated code takes the checked path (null)
#define kAslrMask      0x00ff0000
#define kImageStart    0x08000000
#define kAutomapStart  0x20000000
#define kAutomapEnd    0x40000000
#define kDynInterpAddr 0x04000000
#define kStackTop      0x20000000
#else
#define kAslrMask      0x03ffff000000  // 16mb before pointers get nasty
#define kImageStart    0x110001000000
#define kAutomapStart  0x200000000000
#define kAutomapEnd    0x400000000000
#define kDynInterpAddr 0x454000000000
#define kStackTop      0x500000000000
#endif

#define kRealSize  (16 * 1024 * 1024)  // size of ram for real mode
#define kStackSize (8 * 1024 * 1024)   // size of stack for user mode
#define kNullSize  (2 * 1024 * 1024)   // minimum user mode image address

#define kMinBlinkFd   123  // fds owned by the vm start here
#define kPollingMs    50   // busy loop for futex(), poll(), etc.
#define kBusCount     256  // # load balanced semaphores in virtual bus
#define kBusRegion    128  // 16 is sufficient for 8-byte loads/stores
#define kFutexMax     100
#define kRedzoneSize  128
#define kSmcQueueSize 32
#define kMaxMapSize   (UINT64_C(64) * 1024 * 1024 * 1024)  // PartitionAlloc reserves its pools in one map each
#define kMaxResident  (UINT64_C(8) * 1024 * 1024 * 1024)
#define kMaxVirtual   (kMaxResident * 32)  // 256 GB: Chromium reserves V8's cage, PartitionAlloc's pools and Oilpan's 4 GB cage (as 8 GB)
#define kMaxAncillary 1000
#define kMaxShebang   512
#define kMaxSigDepth  8

#define kStraceArgMax 256
#define kStraceBufMax 32

#endif /* BLINK_TUNABLES_H_ */
