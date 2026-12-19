// Optional host acceleration for the exact INT8/INT32 reference.
#include <cstdint>
#ifdef __ARM_FEATURE_DOTPROD
#include <arm_neon.h>
#endif
extern "C" void qwen_dot(const int8_t* weights, const int8_t* x, int32_t* out,
                         int rows, int columns) {
    for (int i = 0; i < rows; ++i, weights += columns) {
        int j = 0;
        int32_t sum = 0;
#ifdef __ARM_FEATURE_DOTPROD
        int32x4_t accum = vdupq_n_s32(0);
        for (; j + 16 <= columns; j += 16)
            accum = vdotq_s32(accum, vld1q_s8(weights + j), vld1q_s8(x + j));
        sum = vaddvq_s32(accum);
#endif
        for (; j < columns; ++j) sum += weights[j] * x[j];
        out[i] = sum;
    }
}
extern "C" void qwen_restore(const int32_t* dot, const int64_t* scale,
                             int64_t step, int64_t* out, int rows) {
    for (int i = 0; i < rows; ++i) {
        __int128 p = static_cast<__int128>(dot[i]) * scale[i] * step;
        auto rounded = ((p < 0 ? -p : p) + (1 << 29)) >> 30;
        out[i] = p < 0 ? -rounded : rounded;
    }
}
