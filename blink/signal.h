#ifndef BLINK_SIGNAL_H_
#define BLINK_SIGNAL_H_
#include "blink/machine.h"

bool IsSignalSerious(int);
bool IsSignalQueueable(int);
void SigRestore(struct Machine *);
bool IsSignalIgnoredByDefault(int);
void OnSignal(int, siginfo_t *, void *);
void EnqueueSignal(struct Machine *, int);
void TakeRemoteSignals(struct Machine *);
#ifdef __wasm__
// The walios kernel, for another process's tgkill() of a thread: where its signal bits are (null:
// it ends). The main thread needs none: a signal to it is one to its process.
__attribute__((import_module("wali"), import_name("SYS_thread_reg"))) long long WaliThreadReg(
    int, _Atomic(u64) *, _Atomic(bool) *);
#endif
void DeliverSignal(struct Machine *, int, int);
void TerminateSignal(struct Machine *, int, int);
int ConsumeSignal(struct Machine *, int *, bool *);
void DeliverSignalToUser(struct Machine *, int, int);

#endif /* BLINK_SIGNAL_H_ */
