/* Portable Q8 block arithmetic, independent of vector ISA.
 * Exact signed integer dot product per block; binary64 scale/accumulation
 * in input block order, with FP contraction and fast math disabled by build.
 * This is not an exact superaccumulator and does not claim order independence.
 */
#ifndef CREATOR_PORTABLE_Q8_H
#define CREATOR_PORTABLE_Q8_H
#include <stdint.h>
#include <stddef.h>
static inline int32_t creator_q8_integer_dot(const int8_t *x, const int8_t *y) {
    int32_t sum=0;
    for (int i=0;i<32;i++) sum+=(int32_t)x[i]*(int32_t)y[i];
    return sum;
}
static inline double creator_q8_accumulate(double total, int32_t dot, float dx, float dy) {
    const double scale=(double)dx*(double)dy;
    const double term=(double)dot*scale;
    return total+term;
}
#endif
