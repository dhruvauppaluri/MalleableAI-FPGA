/* Exhaustive proof that floor(x / 127) == (x * 4328785937) >> 39 for every
 * 32-bit x. 4328785937 = ceil(2^39 / 127). Used by rtl/controller/v2_scaled_ops.sv
 * for the quantisation step, floor((maximum + 126) / 127).
 *
 *   cc -O2 -o recip127 sim/exhaustive_recip127.c && ./recip127
 */
#include <stdio.h>
#include <stdint.h>

int main(void) {
    const unsigned __int128 M = 4328785937ULL;
    uint64_t bad = 0, first = 0;
    for (uint64_t x = 0; x < (1ULL << 32); x++) {
        uint64_t q = (uint64_t)(((unsigned __int128)x * M) >> 39);
        if (q != x / 127) {
            if (!bad) first = x;
            bad++;
        }
    }
    printf("checked all 2^32 inputs, mismatches=%llu first=%llu\n",
           (unsigned long long)bad, (unsigned long long)first);
    return bad != 0;
}
