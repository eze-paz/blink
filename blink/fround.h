#ifndef BLINK_FROUND_H_
#define BLINK_FROUND_H_
#include <float.h>

#define kFroundAdd  0
#define kFroundSub  1
#define kFroundMul  2
#define kFroundDiv  3
#define kFroundSqrt 4

// rc is MXCSR.RC: 0 nearest (plain host arithmetic), 1 down, 2 up, 3 zero
double FroundD(int, double, double, int);
float FroundS(int, float, float, int);

#define MxcsrRc(m) (((m)->mxcsr >> 13) & 3)

#endif /* BLINK_FROUND_H_ */
