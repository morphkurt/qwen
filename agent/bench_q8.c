// bench_q8.c -- correctness + throughput microbenchmark for the Qwen4 int8
// matmul kernel q8_dot. Qwen4 MoE inference is memory-bound on streaming the
// int8 expert/attention weights, so this measures weight-streaming GB/s (a fixed
// cache-resident activation vector dotted against a large streamed weight
// buffer) and derives an implied tokens/sec from the ~3B active params/token.
//
// Build (host with AVX-512-VNNI):
//   cc -O3 -march=native -std=c11 -o bench_q8 agent/bench_q8.c -lm   (or: make bench)
//
// The kernels below are copied verbatim from agent/qwen4.h q8_dot so this file is
// self-contained; the agent binary uses the qwen4.h version.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define Q4_GROUP 32

// scalar f16 -> f32
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else { exp = 127 - 15 + 1; while (!(mant & 0x400)) { mant <<= 1; exp--; }
               mant &= 0x3ff; f = sign | (exp << 23) | (mant << 13); }
    } else if (exp == 0x1f) {
        f = sign | 0x7f800000 | (mant << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}
static inline float h2f(uint16_t h) { return f16_to_f32(h); }

static float q8_dot_scalar(const int8_t *w, const uint16_t *ws, const int8_t *xq, const float *xs, int ng) {
    float r = 0.0f;
    for (int g = 0; g < ng; g++) {
        int s = 0;
        for (int i = 0; i < 32; i++) s += (int)w[g * 32 + i] * (int)xq[g * 32 + i];
        r += (float)s * xs[g] * h2f(ws[g]);
    }
    return r;
}

#if defined(__x86_64__) && defined(__AVX512VNNI__)
static float q8_dot_vnni(const int8_t *w, const uint16_t *ws, const int8_t *xq, const float *xs, int ng) {
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i flip = _mm512_set1_epi8((char)0x80);
    float r = 0.0f;
    int g = 0;
    for (; g + 1 < ng; g += 2) {
        __m512i wv = _mm512_loadu_si512((const void *)(w  + g * 32));
        __m512i xv = _mm512_loadu_si512((const void *)(xq + g * 32));
        __m512i wu = _mm512_xor_si512(wv, flip);
        __m512i d  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);
        __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, xv);
        d = _mm512_sub_epi32(d, _mm512_slli_epi32(sx, 7));
        __m256i lo = _mm512_castsi512_si256(d);
        __m256i hi = _mm512_extracti64x4_epi64(d, 1);
        __m128i l  = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
        __m128i h  = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        l = _mm_hadd_epi32(l, l); l = _mm_hadd_epi32(l, l);
        h = _mm_hadd_epi32(h, h); h = _mm_hadd_epi32(h, h);
        r += (float)_mm_cvtsi128_si32(l) * xs[g]     * h2f(ws[g]);
        r += (float)_mm_cvtsi128_si32(h) * xs[g + 1] * h2f(ws[g + 1]);
    }
    for (; g < ng; g++) {
        int s = 0;
        for (int i = 0; i < 32; i++) s += (int)w[g * 32 + i] * (int)xq[g * 32 + i];
        r += (float)s * xs[g] * h2f(ws[g]);
    }
    return r;
}
#endif

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// f32 -> f16 (round to nearest), for building plausible scales
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t  exp  = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00);
    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}

int main(int argc, char **argv) {
    // Weight buffer size in GiB (streamed from DRAM); activation vector length.
    double gib = (argc > 1) ? atof(argv[1]) : 2.0;
    int row_groups = (argc > 2) ? atoi(argv[2]) : 128;   // 128 groups = 4096-wide rows
    double active_gb_per_tok = (argc > 3) ? atof(argv[3]) : 3.2; // Qwen4-35B-A3B int8 + scales

    int row_len   = row_groups * Q4_GROUP;               // elements per row
    size_t total  = (size_t)(gib * (1u << 30));
    size_t nrows  = total / (size_t)row_len;
    if (nrows < 1) nrows = 1;
    size_t welems = nrows * (size_t)row_len;
    size_t wgroups = welems / Q4_GROUP;

    printf("weight buffer: %.2f GiB (%zu rows x %d wide), scales: %.2f MiB\n",
           welems / (double)(1u<<30), nrows, row_len, wgroups * 2 / (double)(1u<<20));

    int8_t   *W  = aligned_alloc(64, welems);
    uint16_t *WS = aligned_alloc(64, wgroups * sizeof(uint16_t));
    int8_t   *XQ = aligned_alloc(64, row_len);                 // one activation row, cache-resident
    float    *XS = aligned_alloc(64, row_groups * sizeof(float));
    if (!W || !WS || !XQ || !XS) { fprintf(stderr, "alloc failed\n"); return 1; }

    srand(1234);
    for (size_t i = 0; i < welems; i++)  W[i]  = (int8_t)((rand() & 0xff) - 128);
    for (size_t i = 0; i < wgroups; i++) WS[i] = f32_to_f16(0.01f + (rand() % 100) * 0.0003f);
    for (int i = 0; i < row_len; i++)    XQ[i] = (int8_t)((rand() & 0xff) - 128);
    for (int i = 0; i < row_groups; i++) XS[i] = 0.02f;

    // --- correctness: VNNI vs scalar on the first few rows ---
#if defined(__x86_64__) && defined(__AVX512VNNI__)
    double maxrel = 0.0;
    for (size_t r = 0; r < (nrows < 64 ? nrows : 64); r++) {
        float a = q8_dot_scalar(W + r*row_len, WS + r*row_groups, XQ, XS, row_groups);
        float b = q8_dot_vnni  (W + r*row_len, WS + r*row_groups, XQ, XS, row_groups);
        double rel = fabs(a - b) / (fabs(a) + 1e-6);
        if (rel > maxrel) maxrel = rel;
    }
    printf("correctness: max relative error VNNI vs scalar = %.3e  %s\n",
           maxrel, maxrel < 1e-5 ? "[OK]" : "[MISMATCH]");
#else
    printf("correctness: (no AVX-512-VNNI at compile time; scalar only)\n");
#endif

    // --- timing helper ---
    #define BENCH(name, fn)                                                       \
        do {                                                                      \
            volatile float sink = 0;                                              \
            /* warm one pass */                                                   \
            for (size_t r = 0; r < nrows; r++)                                    \
                sink += fn(W + r*row_len, WS + r*row_groups, XQ, XS, row_groups); \
            int reps = 3; double best = 1e30;                                     \
            for (int rep = 0; rep < reps; rep++) {                                \
                double t0 = now_s();                                              \
                for (size_t r = 0; r < nrows; r++)                                \
                    sink += fn(W + r*row_len, WS + r*row_groups, XQ, XS, row_groups);\
                double dt = now_s() - t0; if (dt < best) best = dt;               \
            }                                                                     \
            double wbytes = (double)welems + (double)wgroups * 2.0; /* w + scales */\
            double gbs  = wbytes / best / 1e9;                                    \
            double gmac = (double)welems / best / 1e9;                            \
            printf("%-8s %7.3f s/pass  %7.2f GB/s  %7.2f GMAC/s  => ~%.1f tok/s\n",\
                   name, best, gbs, gmac, gbs / active_gb_per_tok);               \
            (void)sink;                                                           \
        } while (0)

    printf("\nstreaming %zu rows (1 thread):\n", nrows);
    BENCH("scalar", q8_dot_scalar);
#if defined(__x86_64__) && defined(__AVX512VNNI__)
    BENCH("vnni", q8_dot_vnni);
#endif
    printf("\n(tok/s is a single-thread, in-RAM ceiling for ~%.1f GB active/token;\n"
           " real throughput scales with cores and is capped by DRAM bandwidth.)\n",
           active_gb_per_tok);

    free(W); free(WS); free(XQ); free(XS);
    return 0;
}
