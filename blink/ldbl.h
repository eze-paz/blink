#ifndef BLINK_LDBL_H_
#define BLINK_LDBL_H_
#include "blink/types.h"
#include "blink/x87.h"

fpu_t DeserializeLdbl(const u8[10]);
u8 *SerializeLdbl(u8[10], fpu_t);

#endif /* BLINK_LDBL_H_ */
