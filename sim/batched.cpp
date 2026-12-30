// Integer steps of the scaled decoder for many positions at once (host only; see sim/batched_reference.py).
// Every function gives what compiler/scaled_integer.py, kv8.py and two_stage_head.py give, and returns
// nonzero when a result leaves signed 32 bits.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

using i64 = int64_t;
using i128 = __int128;

template <class F> static void each(i64 n, F f) {
#ifdef __APPLE__
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &f,
                     [](void* p, size_t i) { (*static_cast<F*>(p))(static_cast<i64>(i)); });
#else
    for (i64 i = 0; i < n; ++i) f(i);
#endif
}
static i64 nearest(i64 value, i64 divisor) {          // half away from zero
    i64 size = ((value < 0 ? -value : value) + divisor / 2) / divisor;
    return value < 0 ? -size : size;
}
static bool wide(i64 value) { return value < INT32_MIN || value > INT32_MAX; }
static int bits(i64 value) { return value ? 64 - __builtin_clzll(static_cast<uint64_t>(value)) : 0; }

// Values to one or two signed bytes with a step a row; the bytes are written as floats.
extern "C" void pack_rows(const int32_t* value, i64 rows, i64 width, int parts, float* out, i64* steps) {
    each(rows, [=](i64 n) {
        std::vector<i64> left(value + n * width, value + (n + 1) * width);
        for (int part = 0; part < parts; ++part) {
            i64 peak = 0;
            for (i64 v : left) peak = std::max(peak, v < 0 ? -v : v);
            i64 step = std::max<i64>(1, (peak + 126) / 127);
            steps[part * rows + n] = step;
            float* to = out + (part * rows + n) * width;
            for (i64 j = 0; j < width; ++j) {
                i64 byte = nearest(left[j], step);
                to[j] = static_cast<float>(byte);
                left[j] -= byte * step;
            }
        }
    });
}

// dots: [block][part * rows + row][output], exact sums over parts of the columns.
extern "C" int restore_rows(const float* dots, int blocks, int parts, i64 rows, i64 width, const i64* scales,
                            const i64* steps, int32_t* out) {
    std::atomic<int> bad{0};
    each(rows, [&, dots](i64 n) {
        for (i64 j = 0; j < width; ++j) {
            i64 total = 0;
            for (int part = 0; part < parts; ++part) {
                i64 row = part * rows + n, dot = 0;
                for (int b = 0; b < blocks; ++b) dot += static_cast<i64>(dots[(b * parts * rows + row) * width + j]);
                i128 p = static_cast<i128>(dot) * scales[j] * steps[row];
                i128 size = ((p < 0 ? -p : p) + (1 << 29)) >> 30;
                total += static_cast<i64>(p < 0 ? -size : size);
            }
            if (wide(total)) bad = 1;
            out[n * width + j] = static_cast<int32_t>(total);
        }
    });
    return bad;
}

extern "C" int norm_rows(const int32_t* value, i64 rows, i64 width, const int32_t* gains, i64 epsilon, int32_t* out) {
    std::atomic<int> bad{0};
    each(rows, [&, value](i64 n) {
        const int32_t* x = value + n * width;
        unsigned __int128 sum = 0;
        for (i64 j = 0; j < width; ++j) sum += static_cast<uint64_t>(static_cast<i64>(x[j]) * x[j]);
        uint64_t mean = static_cast<uint64_t>(sum / static_cast<uint64_t>(width)) + epsilon;
        uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<double>(mean)));
        while (static_cast<unsigned __int128>(root) * root > mean) --root;
        while (static_cast<unsigned __int128>(root + 1) * (root + 1) <= mean) ++root;
        i64 divisor = std::max<i64>(1, static_cast<i64>(root));
        for (i64 j = 0; j < width; ++j) {
            i64 r = nearest(static_cast<i64>(x[j]) * gains[j], divisor);
            if (wide(r)) bad = 1;
            out[n * width + j] = static_cast<int32_t>(r);
        }
    });
    return bad;
}

extern "C" int rope_rows(int32_t* value, i64 rows, i64 heads, i64 hd, const i64* cosine, const i64* sine,
                         const i64* positions) {
    std::atomic<int> bad{0};
    each(rows, [&, value](i64 n) {
        const i64 *c = cosine + positions[n] * (hd / 2), *s = sine + positions[n] * (hd / 2);
        for (i64 h = 0; h < heads; ++h) {
            int32_t* x = value + (n * heads + h) * hd;
            for (i64 j = 0; j < hd / 2; ++j) {
                i64 a = x[2 * j], b = x[2 * j + 1];
                i64 p = nearest(a * c[j] - b * s[j], 1 << 30), q = nearest(b * c[j] + a * s[j], 1 << 30);
                if (wide(p) || wide(q)) bad = 1;
                x[2 * j] = static_cast<int32_t>(p);
                x[2 * j + 1] = static_cast<int32_t>(q);
            }
        }
    });
    return bad;
}

extern "C" int swiglu_rows(const int32_t* gate, const int32_t* up, i64 rows, i64 width, const i64* table, int32_t* out) {
    std::atomic<int> bad{0};
    const i64 one = 1 << 30, q = 1 << 16;
    each(rows, [&, gate, up](i64 n) {
        for (i64 k = n * width; k < (n + 1) * width; ++k) {
            i64 g = gate[k], e = table[std::min<i64>(4096, nearest(g < 0 ? -g : g, q / 256))];
            i64 sigmoid = (one * q + (one + e) / 2) / (one + e);
            if (g < 0) sigmoid = q - sigmoid;
            i64 r = nearest(nearest(g * sigmoid, q) * up[k], q);
            if (wide(r)) bad = 1;
            out[k] = static_cast<int32_t>(r);
        }
    });
    return bad;
}

// Keys or values of new positions into the cache [sequence][head][position][channel].
extern "C" void store_rows(const int32_t* words, i64 rows, i64 heads, i64 hd, const i64* shifts, const i64* sequences,
                           const i64* positions, i64 room, int8_t* cache) {
    each(rows, [=](i64 n) {
        for (i64 h = 0; h < heads; ++h) {
            int8_t* to = cache + ((sequences[n] * heads + h) * room + positions[n]) * hd;
            for (i64 j = 0; j < hd; ++j) {
                i64 x = words[(n * heads + h) * hd + j], e = shifts[h * hd + j];
                i64 size = std::min<i64>(((x < 0 ? -x : x) + ((i64{1} << e) >> 1)) >> e, 127);
                to[j] = static_cast<int8_t>(x < 0 ? -size : size);
            }
        }
    });
}

// Every query reads positions 0 to its own of its sequence.
extern "C" int attend_rows(const int32_t* query, i64 rows, i64 heads, i64 kv_heads, i64 hd, const i64* key_shifts,
                           const i64* value_shifts, const i64* sequences, const i64* positions, i64 room,
                           const int8_t* keys, const int8_t* values, const i64* coarse, const i64* fine, i64 factor,
                           int32_t* out) {
    std::atomic<int> bad{0};
    each(rows * heads, [&, query](i64 item) {
        i64 n = item / heads, h = item % heads, kv = h * kv_heads / heads, count = positions[n] + 1;
        const int32_t* q = query + item * hd;
        std::vector<i64> aligned(hd);
        i64 all = 0;
        for (i64 j = 0; j < hd; ++j) {
            aligned[j] = static_cast<i64>(q[j]) * (i64{1} << key_shifts[kv * hd + j]);
            all |= aligned[j] ^ (aligned[j] >> 63);
        }
        int drop = std::max(0, bits(all) - 16);
        std::vector<int32_t> near(hd);
        for (i64 j = 0; j < hd; ++j) near[j] = static_cast<int32_t>((aligned[j] + ((i64{1} << drop) >> 1)) >> drop);
        const int8_t *k = keys + (sequences[n] * kv_heads + kv) * room * hd;
        const int8_t *v = values + (sequences[n] * kv_heads + kv) * room * hd;
        std::vector<int32_t> scores(count);            // at most 2^16 * 127 * 128 < 2^31
        int32_t peak = INT32_MIN;
        for (i64 p = 0; p < count; ++p) {
            int32_t sum = 0;
            for (i64 j = 0; j < hd; ++j) sum += near[j] * k[p * hd + j];
            scores[p] = sum;
            peak = std::max(peak, sum);
        }
        std::vector<i64> sums(hd, 0);
        i64 total = 0;
        for (i64 p = 0; p < count; ++p) {
            i64 index = ((static_cast<i64>(peak) - scores[p]) * factor) >> (44 - drop);
            if (index >= 4096) continue;
            int32_t weight = static_cast<int32_t>((coarse[index >> 6] * fine[index & 63] + (1 << 15)) >> 16);
            if (!weight) continue;
            total += weight;
            for (i64 j = 0; j < hd; ++j) sums[j] += weight * static_cast<int32_t>(v[p * hd + j]);
        }
        int top = bits(total) - 1;
        i64 inverse = (i64{1} << (top + 16)) / total;
        for (i64 j = 0; j < hd; ++j) {
            i64 down = 32 - value_shifts[kv * hd + j];
            i64 r = ((sums[j] >> (top - 16)) * inverse + ((i64{1} << down) >> 1)) >> down;
            if (wide(r)) bad = 1;
            out[item * hd + j] = static_cast<int32_t>(r);
        }
    });
    return bad;
}

// The same with a cache of Q16 words (ScaledIntegerDecoder.attention).
extern "C" int attend_wide(const int32_t* query, i64 rows, i64 heads, i64 kv_heads, i64 hd, const i64* sequences,
                           const i64* positions, i64 room, const int32_t* keys, const int32_t* values,
                           const i64* exponential, i64 scale, int32_t* out) {
    std::atomic<int> bad{0};
    each(rows * heads, [&, query](i64 item) {
        i64 n = item / heads, h = item % heads, kv = h * kv_heads / heads, count = positions[n] + 1;
        const int32_t* q = query + item * hd;
        const int32_t *k = keys + (sequences[n] * kv_heads + kv) * room * hd;
        const int32_t *v = values + (sequences[n] * kv_heads + kv) * room * hd;
        std::vector<i64> scores(count);
        i64 peak = INT64_MIN;
        for (i64 p = 0; p < count; ++p) {
            i128 sum = 0;
            for (i64 j = 0; j < hd; ++j) sum += static_cast<i64>(q[j]) * k[p * hd + j];
            i128 near = ((sum < 0 ? -sum : sum) + (1 << 15)) >> 16;
            i128 scaled = (near * scale + (1 << 29)) >> 30;
            scores[p] = static_cast<i64>(sum < 0 ? -scaled : scaled);
            peak = std::max(peak, scores[p]);
        }
        std::vector<i128> sums(hd, 0);
        i64 total = 0;
        for (i64 p = 0; p < count; ++p) {
            i64 weight = exponential[std::min<i64>(4096, nearest(peak - scores[p], 256))];
            total += weight;
            for (i64 j = 0; j < hd; ++j) sums[j] += weight * static_cast<i64>(v[p * hd + j]);
        }
        for (i64 j = 0; j < hd; ++j) {
            i128 size = ((sums[j] < 0 ? -sums[j] : sums[j]) + total / 2) / total;
            i64 r = static_cast<i64>(sums[j] < 0 ? -size : size);
            if (wide(r)) bad = 1;
            out[item * hd + j] = static_cast<int32_t>(r);
        }
    });
    return bad;
}

// The two-stage pick, the largest logit, and the log of the summed exponentials of logits / 2^16.
extern "C" void pick_rows(const int32_t* logits, const float* quick, i64 rows, i64 vocab, i64 group, const i64* order,
                          i64* picked, i64* largest, double* total) {
    each(rows, [=](i64 n) {
        const int32_t* value = logits + n * vocab;
        i64 best = std::max_element(value, value + vocab) - value;
        largest[n] = best;
        double sum = 0;
        for (i64 t = 0; t < vocab; ++t) sum += std::exp((static_cast<double>(value[t]) - value[best]) / 65536.0);
        total[n] = value[best] / 65536.0 + std::log(sum);
        if (!quick) { picked[n] = best; return; }
        const float* score = quick + n * vocab;
        i64 peak = INT64_MIN, winner = -1;
        for (i64 first = 0; first < vocab; first += group) {
            i64 a = -1, b = -1, sa = INT64_MIN, sb = INT64_MIN;
            for (i64 p = first; p < first + group; ++p) {
                i64 s = static_cast<i64>(score[order[p]]);
                if (s > sa) { b = a; sb = sa; a = p; sa = s; }
                else if (s > sb) { b = p; sb = s; }
            }
            peak = std::max(peak, sa);
            for (auto [p, s] : {std::pair<i64, i64>{a, sa}, {b, sb}})
                if ((4 * s >= peak || s == peak) && (winner < 0 || value[order[p]] > value[winner])) winner = order[p];
        }
        picked[n] = winner;
    });
}
