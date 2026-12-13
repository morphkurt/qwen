// Qwen3-ASR speech recognition on the CPU, in plain C.
//
// Pipeline:  16 kHz mono audio -> log-mel (Whisper features) -> Conv2d stem ->
//            24-layer non-causal audio encoder -> multimodal projector ->
//            audio embeddings spliced into a Qwen3 decoder that writes text.
//
// The decoder is the same transformer as ../qwen3/qwen3.c (f16 weights, SIMD dot
// products, a thread pool, a KV cache). Only the input changes: instead of looking
// an embedding up for every token, the positions marked <|audio_token|> are filled
// with the encoder's output. Reads the .bin written by qwen3-asr/export.py.
//
// M-RoPE note: the decoder's rope_scaling has mrope_section [24,20,20], but for
// speech-only input the temporal/height/width position ids are equal, so M-RoPE
// collapses to ordinary 1-D RoPE and the qwen3 rope() is used unchanged.

#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

#include "qwen3_asr.h"

#define MODEL_MAGIC   0x71336173   // "q3as"
#define MODEL_VERSION 1
#define HAS_QK_NORM   2
#define A_Q_BIAS   1
#define A_K_BIAS   2
#define A_V_BIAS   4
#define A_OUT_BIAS 8

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// ----------------------------------------------------------------------------- f16

static float f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f;
    memcpy(&f, &h, 2);
    return (float)f;
#else
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    int exponent = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ff;
    uint32_t bits;
    if (exponent == 0 && mantissa == 0) bits = sign;
    else if (exponent == 0) {
        exponent = 1;
        while (!(mantissa & 0x400)) { mantissa <<= 1; exponent--; }
        bits = sign | (uint32_t)(exponent + 112) << 23 | (mantissa & 0x3ff) << 13;
    } else if (exponent == 31) bits = sign | 0xffu << 23 | mantissa << 13;
    else bits = sign | (uint32_t)(exponent + 112) << 23 | mantissa << 13;
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

static float dot_f16(const uint16_t *w, const float *x, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    for (; i + 16 <= n; i += 16) {
        const float16_t *wi = (const float16_t *)(w + i);
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),      vcvt_f32_f16(vld1_f16(wi)));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4),  vcvt_f32_f16(vld1_f16(wi + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(x + i + 8),  vcvt_f32_f16(vld1_f16(wi + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(x + i + 12), vcvt_f32_f16(vld1_f16(wi + 12)));
    }
    sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i))), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8))), a1);
    }
    __m256 a = _mm256_add_ps(a0, a1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
#endif
    for (; i < n; i++) sum += f16_to_f32(w[i]) * x[i];
    return sum;
}

// dot product of two f32 vectors
static float dot_f32(const float *a, const float *b, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i),     vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(s0, s1));
#elif defined(__AVX2__)
    __m256 s = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

// ----------------------------------------------------------------------------- thread pool

#define MAX_THREADS 64
typedef void (*Task)(int thread, int n_threads);

static struct {
    int n;
    Task task;
    _Atomic unsigned generation;
    _Atomic int running, sleeping;
    pthread_mutex_t lock;
    pthread_cond_t wake;
} pool = { .n = 1, .lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER };

static void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

static void prefer_performance_cores(void) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    unsigned seen = 0;
    prefer_performance_cores();
    for (;;) {
        for (long spins = 0; atomic_load(&pool.generation) == seen; spins++) {
            if (spins < 200000) { cpu_relax(); continue; }
            pthread_mutex_lock(&pool.lock);
            atomic_fetch_add(&pool.sleeping, 1);
            while (atomic_load(&pool.generation) == seen) pthread_cond_wait(&pool.wake, &pool.lock);
            atomic_fetch_sub(&pool.sleeping, 1);
            pthread_mutex_unlock(&pool.lock);
        }
        seen = atomic_load(&pool.generation);
        pool.task(id, pool.n);
        atomic_fetch_sub(&pool.running, 1);
    }
    return NULL;
}

static void parallel(Task task) {
    if (pool.n == 1) { task(0, 1); return; }
    pool.task = task;
    atomic_store(&pool.running, pool.n - 1);
    atomic_fetch_add(&pool.generation, 1);
    if (atomic_load(&pool.sleeping) > 0) {
        pthread_mutex_lock(&pool.lock);
        pthread_cond_broadcast(&pool.wake);
        pthread_mutex_unlock(&pool.lock);
    }
    task(0, pool.n);
    while (atomic_load(&pool.running) > 0) cpu_relax();
}

static int performance_core_count(void) {
#if defined(__APPLE__)
    int n = 0;
    size_t size = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, NULL, 0) == 0 && n > 0) return n;
#endif
    long n_online = sysconf(_SC_NPROCESSORS_ONLN);
    return n_online > 0 ? (int)n_online : 1;
}

static void start_threads(int n) {
    pool.n = n < 1 ? 1 : n > MAX_THREADS ? MAX_THREADS : n;
    prefer_performance_cores();
    for (int i = 1; i < pool.n; i++) {
        pthread_t t;
        pthread_create(&t, NULL, worker, (void *)(intptr_t)i);
    }
}

// out (d) = W (d, n) @ x (n), rows split across the threads
static struct { float *out; const float *x; const uint16_t *w; int n, d; } mm;
static void matmul_rows(int thread, int n_threads) {
    int first = (int)((long)mm.d * thread / n_threads), last = (int)((long)mm.d * (thread + 1) / n_threads);
    for (int i = first; i < last; i++) mm.out[i] = dot_f16(mm.w + (size_t)i * mm.n, mm.x, mm.n);
}
static void matmul(float *out, const float *x, const uint16_t *w, int n, int d) {
    mm.out = out; mm.x = x; mm.w = w; mm.n = n; mm.d = d;
    if ((size_t)n * d < 65536) matmul_rows(0, 1);
    else parallel(matmul_rows);
}

// Batched linear:  out (T, d) = x (T, n) @ W^T  (+ bias),  W is (d, n) f16.
// Output rows (= weight rows) are split across threads; each weight row is decoded to
// f32 once and reused across all T tokens, so W streams from RAM a single time instead
// of once per token. This is the encoder's throughput win over per-token GEMVs.
static struct { float *out; const float *x; const uint16_t *w; const uint16_t *b; int T, n, d; } gm;
static void gemm_task(int thread, int n_threads) {
    int first = (int)((long)gm.d * thread / n_threads), last = (int)((long)gm.d * (thread + 1) / n_threads);
    float *wrow = malloc((size_t)gm.n * sizeof(float));
    for (int i = first; i < last; i++) {
        const uint16_t *wi = gm.w + (size_t)i * gm.n;
        for (int j = 0; j < gm.n; j++) wrow[j] = f16_to_f32(wi[j]);
        float bias = gm.b ? f16_to_f32(gm.b[i]) : 0.0f;
        for (int t = 0; t < gm.T; t++)
            gm.out[(size_t)t * gm.d + i] = bias + dot_f32(wrow, gm.x + (size_t)t * gm.n, gm.n);
    }
    free(wrow);
}
static void gemm(float *out, const float *x, const uint16_t *w, const uint16_t *b, int T, int n, int d) {
    gm.out = out; gm.x = x; gm.w = w; gm.b = b; gm.T = T; gm.n = n; gm.d = d;
    parallel(gemm_task);
}

// dot product of an int8 weight row with an f32 vector (returns the raw sum; caller scales)
static float dot_i8(const int8_t *w, const float *x, int n) {
    int i = 0;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(w + i));
        a0 = vfmaq_f32(a0, vld1q_f32(x + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))));
        a1 = vfmaq_f32(a1, vld1q_f32(x + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))));
    }
    sum = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(w + i))));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), wf, acc);
    }
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    sum = _mm_cvtss_f32(_mm_add_ss(h, _mm_movehdup_ps(h)));
#endif
    for (; i < n; i++) sum += x[i] * w[i];
    return sum;
}

// int8 GEMV:  out (d) = diag(s) * (Wq8 (d, n) @ x (n))
static struct { float *out; const float *x; const int8_t *w; const float *s; int n, d; } mq;
static void matmul_q8_rows(int thread, int n_threads) {
    int first = (int)((long)mq.d * thread / n_threads), last = (int)((long)mq.d * (thread + 1) / n_threads);
    for (int i = first; i < last; i++)
        mq.out[i] = mq.s[i] * dot_i8(mq.w + (size_t)i * mq.n, mq.x, mq.n);
}
static void matmul_q8(float *out, const float *x, const int8_t *w, const float *s, int n, int d) {
    mq.out = out; mq.x = x; mq.w = w; mq.s = s; mq.n = n; mq.d = d;
    if ((size_t)n * d < 65536) matmul_q8_rows(0, 1);
    else parallel(matmul_q8_rows);
}

// int8 batched GEMM:  out (T, d) = X (T, n) @ Wq8^T, each row scaled by s[i]. Each int8
// weight row (half the bytes of f16) is reused across all T tokens.
static struct { float *out; const float *x; const int8_t *w; const float *s; int T, n, d; } gq;
static void gemm_q8_task(int thread, int n_threads) {
    int first = (int)((long)gq.d * thread / n_threads), last = (int)((long)gq.d * (thread + 1) / n_threads);
    for (int i = first; i < last; i++) {
        const int8_t *wi = gq.w + (size_t)i * gq.n;
        float sc = gq.s[i];
        for (int t = 0; t < gq.T; t++)
            gq.out[(size_t)t * gq.d + i] = sc * dot_i8(wi, gq.x + (size_t)t * gq.n, gq.n);
    }
}
static void gemm_q8(float *out, const float *x, const int8_t *w, const float *s, int T, int n, int d) {
    gq.out = out; gq.x = x; gq.w = w; gq.s = s; gq.T = T; gq.n = n; gq.d = d;
    parallel(gemm_q8_task);
}

// ----------------------------------------------------------------------------- model

typedef struct {
    int dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq, head_dim;
    int flags;
    float rope_theta, eps;
    int mrope[3];
    // audio encoder
    int n_mels, a_dim, a_layers, a_heads, a_ffn, ds_hid, conv_out_in, out_dim;
    int n_fft, hop, sample_rate, chunk_sec, freq_bins;
    int aflags;
    int audio_start, audio_end, audio_token, bos, eos;
} Config;

typedef struct {               // decoder (f16), every per-layer tensor back to back
    const uint16_t *embed, *attn_norm, *wq, *wk, *wv, *q_norm, *k_norm, *wo, *ffn_norm;
    const uint16_t *w_gate, *w_up, *w_down, *final_norm, *lm_head;
} Decoder;

// Per-row symmetric int8 weights (weight-only quant): q holds int8 rows, s the per-row
// scale = max|row| / 127. Dequant dot = s[i] * sum_j(x[j] * q[i][j]). Halves the bytes
// streamed per token, which is the decode (generation) bottleneck.
typedef struct { int8_t *q; float *s; } Q8;
typedef struct { Q8 wq, wk, wv, wo, w_gate, w_up, w_down, lm_head; } DecoderQ8;

typedef struct {               // audio encoder (f16)
    const uint16_t *conv1_w, *conv1_b, *conv2_w, *conv2_b, *conv3_w, *conv3_b;
    float *conv1_wf, *conv1_bf, *conv2_wf, *conv2_bf, *conv3_wf, *conv3_bf; // dequantized once
    const uint16_t *conv_out_w;
    const uint16_t *sa_ln_w, *sa_ln_b;   // (layers, a_dim)
    const uint16_t *aq_w, *aq_b, *ak_w, *ak_b, *av_w, *av_b, *ao_w, *ao_b;
    const uint16_t *fln_w, *fln_b;       // final_layer_norm (layers, a_dim)
    const uint16_t *fc1_w, *fc1_b, *fc2_w, *fc2_b;
    const uint16_t *lnpost_w, *lnpost_b;
    const uint16_t *proj1_w, *proj1_b, *proj2_w, *proj2_b;
} Encoder;

typedef struct {
    float *x, *xn, *q, *k, *v, *attn_out, *gate, *up, *logits;
    float *scores;
    float *key_cache, *value_cache;
    int context;
} State;

typedef struct { Config config; Decoder dec; Encoder enc; State state;
                 const float *mel_fb; const float *window;
                 DecoderQ8 q8; int quantized; } Model;

static const uint16_t *take(const uint16_t **cursor, size_t n) {
    const uint16_t *t = *cursor; *cursor += n; return t;
}

static const uint8_t *map_file(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st; fstat(fd, &st);
    *size = (size_t)st.st_size;
    void *data = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED) die("mmap failed");
    madvise(data, *size, MADV_WILLNEED);
    return data;
}

// returns a pointer to the tokenizer, which follows the weights
static const uint8_t *load_model(Model *m, const uint8_t *file, size_t file_size) {
    Config *c = &m->config;
    uint32_t header[2];
    memcpy(header, file, 8);
    if (header[0] != MODEL_MAGIC || header[1] != MODEL_VERSION) die("not a qwen3-asr v1 .bin file");
    const uint8_t *h = file + 8;
    int32_t t[8]; memcpy(t, h, sizeof t); h += sizeof t;
    c->dim = t[0]; c->hidden_dim = t[1]; c->n_layers = t[2]; c->n_heads = t[3];
    c->n_kv_heads = t[4]; c->vocab_size = t[5]; c->max_seq = t[6]; c->head_dim = t[7];
    memcpy(&c->flags, h, 4); h += 4;
    memcpy(&c->rope_theta, h, 4); h += 4;
    memcpy(&c->eps, h, 4); h += 4;
    memcpy(c->mrope, h, 12); h += 12;
    int32_t a[8]; memcpy(a, h, sizeof a); h += sizeof a;
    c->n_mels = a[0]; c->a_dim = a[1]; c->a_layers = a[2]; c->a_heads = a[3];
    c->a_ffn = a[4]; c->ds_hid = a[5]; c->conv_out_in = a[6]; c->out_dim = a[7];
    int32_t f[5]; memcpy(f, h, sizeof f); h += sizeof f;
    c->n_fft = f[0]; c->hop = f[1]; c->sample_rate = f[2]; c->chunk_sec = f[3]; c->freq_bins = f[4];
    memcpy(&c->aflags, h, 4); h += 4;
    int32_t s[5]; memcpy(s, h, sizeof s); h += sizeof s;
    c->audio_start = s[0]; c->audio_end = s[1]; c->audio_token = s[2]; c->bos = s[3]; c->eos = s[4];
    if (c->flags != HAS_QK_NORM) die("unexpected decoder flags");
    if (c->out_dim != c->dim) die("projector out_dim must equal decoder dim");

    int n_freq = c->n_fft / 2 + 1;
    m->mel_fb = (const float *)h; h += (size_t)c->n_mels * n_freq * sizeof(float);
    m->window = (const float *)h; h += (size_t)c->n_fft * sizeof(float);

    size_t L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    const uint16_t *p = (const uint16_t *)h;
    Decoder *w = &m->dec;
    w->embed      = take(&p, V * D);
    w->attn_norm  = take(&p, L * D);
    w->wq         = take(&p, L * QD * D);
    w->wk         = take(&p, L * KVD * D);
    w->wv         = take(&p, L * KVD * D);
    w->q_norm     = take(&p, L * c->head_dim);
    w->k_norm     = take(&p, L * c->head_dim);
    w->wo         = take(&p, L * D * QD);
    w->ffn_norm   = take(&p, L * D);
    w->w_gate     = take(&p, L * H * D);
    w->w_up       = take(&p, L * H * D);
    w->w_down     = take(&p, L * D * H);
    w->final_norm = take(&p, D);
    w->lm_head    = take(&p, V * D);

    // audio encoder
    size_t AL = c->a_layers, AD = c->a_dim, FF = c->a_ffn, DH = c->ds_hid;
    size_t COI = c->conv_out_in, OD = c->out_dim, af = c->aflags;
    Encoder *e = &m->enc;
    e->conv1_w = take(&p, DH * 1 * 9);  e->conv1_b = take(&p, DH);
    e->conv2_w = take(&p, DH * DH * 9); e->conv2_b = take(&p, DH);
    e->conv3_w = take(&p, DH * DH * 9); e->conv3_b = take(&p, DH);
    e->conv_out_w = take(&p, AD * COI);
    e->sa_ln_w = take(&p, AL * AD); e->sa_ln_b = take(&p, AL * AD);
    e->aq_w = take(&p, AL * AD * AD); if (af & A_Q_BIAS)   e->aq_b = take(&p, AL * AD);
    e->ak_w = take(&p, AL * AD * AD); if (af & A_K_BIAS)   e->ak_b = take(&p, AL * AD);
    e->av_w = take(&p, AL * AD * AD); if (af & A_V_BIAS)   e->av_b = take(&p, AL * AD);
    e->ao_w = take(&p, AL * AD * AD); if (af & A_OUT_BIAS) e->ao_b = take(&p, AL * AD);
    e->fln_w = take(&p, AL * AD); e->fln_b = take(&p, AL * AD);
    e->fc1_w = take(&p, AL * FF * AD); e->fc1_b = take(&p, AL * FF);
    e->fc2_w = take(&p, AL * AD * FF); e->fc2_b = take(&p, AL * AD);
    e->lnpost_w = take(&p, AD); e->lnpost_b = take(&p, AD);
    e->proj1_w = take(&p, AD * AD); e->proj1_b = take(&p, AD);
    e->proj2_w = take(&p, OD * AD); e->proj2_b = take(&p, OD);
    if ((const uint8_t *)p > file + file_size) die("model file is truncated");
    return (const uint8_t *)p;
}

// Dequantize the (small, ~16 MB) conv weights to f32 once so conv2d's hot loop is
// pure FMA with no per-element f16 decode.
static float *to_f32(const uint16_t *src, size_t n) {
    float *d = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) d[i] = f16_to_f32(src[i]);
    return d;
}
static void dequant_conv(Model *m) {
    Config *c = &m->config;
    Encoder *e = &m->enc;
    size_t DH = c->ds_hid;
    e->conv1_wf = to_f32(e->conv1_w, DH * 1 * 9);  e->conv1_bf = to_f32(e->conv1_b, DH);
    e->conv2_wf = to_f32(e->conv2_w, DH * DH * 9); e->conv2_bf = to_f32(e->conv2_b, DH);
    e->conv3_wf = to_f32(e->conv3_w, DH * DH * 9); e->conv3_bf = to_f32(e->conv3_b, DH);
}

// Per-row symmetric int8 quantization of an (rows x n) f16 weight block.
static Q8 quant_rows(const uint16_t *w, size_t rows, int n) {
    Q8 r;
    r.q = malloc(rows * (size_t)n);
    r.s = malloc(rows * sizeof(float));
    for (size_t i = 0; i < rows; i++) {
        const uint16_t *wi = w + i * n;
        float m = 0.0f;
        for (int j = 0; j < n; j++) { float a = fabsf(f16_to_f32(wi[j])); if (a > m) m = a; }
        float scale = m > 0.0f ? m / 127.0f : 1.0f;
        r.s[i] = scale;
        float inv = 1.0f / scale;
        for (int j = 0; j < n; j++) {
            int v = (int)lrintf(f16_to_f32(wi[j]) * inv);
            r.q[i * n + j] = (int8_t)(v < -127 ? -127 : v > 127 ? 127 : v);
        }
    }
    return r;
}

// Quantize the decoder's matmul weights (the memory-bound part) to int8. Norms, biases,
// embeddings and the whole audio encoder stay f16.
static void quantize_decoder(Model *m) {
    Config *c = &m->config;
    Decoder *w = &m->dec;
    size_t L = c->n_layers, D = c->dim, H = c->hidden_dim, V = c->vocab_size;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    m->q8.wq     = quant_rows(w->wq,     L * QD,  D);
    m->q8.wk     = quant_rows(w->wk,     L * KVD, D);
    m->q8.wv     = quant_rows(w->wv,     L * KVD, D);
    m->q8.wo     = quant_rows(w->wo,     L * D,   QD);
    m->q8.w_gate = quant_rows(w->w_gate, L * H,   D);
    m->q8.w_up   = quant_rows(w->w_up,   L * H,   D);
    m->q8.w_down = quant_rows(w->w_down, L * D,   H);
    m->q8.lm_head = quant_rows(w->lm_head, V, D);
    m->quantized = 1;
}

// Decoder matmul dispatch: int8 when quantized, else f16.
static void matmul_dec(Model *m, float *out, const float *x, int n, int d,
                       const uint16_t *wf, const int8_t *q, const float *s) {
    if (m->quantized) matmul_q8(out, x, q, s, n, d);
    else matmul(out, x, wf, n, d);
}
static void gemm_dec(Model *m, float *out, const float *x, int T, int n, int d,
                     const uint16_t *wf, const int8_t *q, const float *s) {
    if (m->quantized) gemm_q8(out, x, q, s, T, n, d);
    else gemm(out, x, wf, NULL, T, n, d);
}

static void alloc_state(Model *m, int context) {
    Config *c = &m->config;
    State *s = &m->state;
    size_t QD = (size_t)c->n_heads * c->head_dim, KVD = (size_t)c->n_kv_heads * c->head_dim;
    size_t cache = (size_t)c->n_layers * context * KVD;
    s->context = context;
    s->x = calloc(c->dim, sizeof(float));
    s->xn = calloc(c->dim, sizeof(float));
    s->q = calloc(QD, sizeof(float));
    s->k = calloc(KVD, sizeof(float));
    s->v = calloc(KVD, sizeof(float));
    s->attn_out = calloc(QD, sizeof(float));
    s->gate = calloc(c->hidden_dim, sizeof(float));
    s->up = calloc(c->hidden_dim, sizeof(float));
    s->logits = calloc(c->vocab_size, sizeof(float));
    s->scores = calloc((size_t)MAX_THREADS * context, sizeof(float));
    s->key_cache = calloc(cache, sizeof(float));
    s->value_cache = calloc(cache, sizeof(float));
    if (!s->key_cache || !s->value_cache) die("out of memory for the KV cache (lower -c)");
}

// ----------------------------------------------------------------------------- shared math

static void rmsnorm(float *out, const float *x, const uint16_t *weight, int n, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < n; i++) sum_sq += x[i] * x[i];
    float scale = 1.0f / sqrtf(sum_sq / n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * f16_to_f32(weight[i]);
}

// LayerNorm with f16 weight + bias (used throughout the audio encoder)
static void layernorm(float *out, const float *x, const uint16_t *w, const uint16_t *b, int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float scale = 1.0f / sqrtf(var / n + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] - mean) * scale * f16_to_f32(w[i]) + f16_to_f32(b[i]);
}

static void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static float silu(float x) { return x / (1.0f + expf(-x)); }
// exact GELU (erf), matching PyTorch F.gelu default
static float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678f)); }

static void rope(float *head, int head_dim, int pos, float theta) {
    int half = head_dim / 2;
    for (int i = 0; i < half; i++) {
        float angle = pos / powf(theta, 2.0f * i / head_dim);
        float c = cosf(angle), s = sinf(angle);
        float a = head[i], b = head[i + half];
        head[i]        = a * c - b * s;
        head[i + half] = a * s + b * c;
    }
}

// ----------------------------------------------------------------------------- mel frontend
//
// Whisper features: reflect-pad n_fft/2 each side (center=True), hann window,
// n_fft-point DFT per hop, power spectrum, mel filterbank, log10 with Whisper's
// clamp-and-scale. A direct DFT is used (n_fft=400 is not a power of two); it is
// cheap for offline transcription. Returns the number of mel frames; mel is
// filled column-major-free as mel[frame*n_mels + bin].

static struct { const Model *m; const float *pcm; int n; int n_frames; float *mel;
                float *cos_t; float *sin_t; } mf;

static void mel_frames(int thread, int n_threads) {
    const Config *c = &mf.m->config;
    int n_fft = c->n_fft, hop = c->hop, n_mels = c->n_mels, n_freq = n_fft / 2 + 1;
    int pad = n_fft / 2;
    float *frame = malloc(n_fft * sizeof(float));
    float *power = malloc(n_freq * sizeof(float));
    int first = (long)mf.n_frames * thread / n_threads, last = (long)mf.n_frames * (thread + 1) / n_threads;
    for (int t = first; t < last; t++) {
        int start = t * hop - pad;                 // center=True
        for (int i = 0; i < n_fft; i++) {
            int idx = start + i;
            float sample;
            if (idx < 0) sample = mf.pcm[-idx];                     // reflect
            else if (idx >= mf.n) sample = mf.pcm[2 * mf.n - 2 - idx];
            else sample = mf.pcm[idx];
            frame[i] = sample * mf.m->window[i];
        }
        for (int k = 0; k < n_freq; k++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = mf.cos_t + (size_t)k * n_fft, *stb = mf.sin_t + (size_t)k * n_fft;
            for (int i = 0; i < n_fft; i++) { re += frame[i] * ct[i]; im += frame[i] * stb[i]; }
            power[k] = re * re + im * im;
        }
        float *out = mf.mel + (size_t)t * n_mels;
        for (int b = 0; b < n_mels; b++) {
            const float *fb = mf.m->mel_fb + (size_t)b * n_freq;
            float s = 0.0f;
            for (int k = 0; k < n_freq; k++) s += fb[k] * power[k];
            out[b] = log10f(s < 1e-10f ? 1e-10f : s);
        }
    }
    free(frame); free(power);
}

// Returns a malloc'd mel buffer of shape (n_frames, n_mels) and sets *n_frames.
static float *compute_mel(Model *m, const float *pcm, int n, int *n_frames) {
    Config *c = &m->config;
    int n_fft = c->n_fft, hop = c->hop, n_freq = n_fft / 2 + 1;
    int frames = n / hop;                          // Whisper drops the final column
    if (frames < 1) frames = 1;
    float *cos_t = malloc((size_t)n_freq * n_fft * sizeof(float));
    float *sin_t = malloc((size_t)n_freq * n_fft * sizeof(float));
    for (int k = 0; k < n_freq; k++)
        for (int i = 0; i < n_fft; i++) {
            float ang = -2.0f * (float)M_PI * k * i / n_fft;
            cos_t[(size_t)k * n_fft + i] = cosf(ang);
            sin_t[(size_t)k * n_fft + i] = sinf(ang);
        }
    float *mel = malloc((size_t)frames * c->n_mels * sizeof(float));
    mf.m = m; mf.pcm = pcm; mf.n = n; mf.n_frames = frames; mf.mel = mel;
    mf.cos_t = cos_t; mf.sin_t = sin_t;
    parallel(mel_frames);
    // Whisper global scaling: clamp to (max - 8), then (x + 4) / 4
    float mx = mel[0];
    for (size_t i = 1; i < (size_t)frames * c->n_mels; i++) if (mel[i] > mx) mx = mel[i];
    for (size_t i = 0; i < (size_t)frames * c->n_mels; i++) {
        float v = mel[i] < mx - 8.0f ? mx - 8.0f : mel[i];
        mel[i] = (v + 4.0f) / 4.0f;
    }
    free(cos_t); free(sin_t);
    *n_frames = frames;
    return mel;
}

// ----------------------------------------------------------------------------- audio encoder
//
// Conv2d stem over the (1 x n_mels x T) mel "image": three k=3,s=2,p=1 convs with
// GELU, giving (ds_hid x freq_bins x T'). Each output time step is flattened
// (channel-major, freq inner) to conv_out_in and projected to a_dim. Sinusoidal
// positions are added, 24 pre-norm non-causal layers run, ln_post is applied, and
// the multimodal projector maps a_dim -> dim. Writes n_out audio embeddings of
// size dim into *out (caller frees). The conv time length after s=2,p=1,k=3 is
// (L - 1) / 2 + 1 per stage.

static int conv_len(int L) { return (L - 1) / 2 + 1; }

// one Conv2d(k3,s2,p1): in (Cin, Hin, Win) -> out (Cout, Hout, Wout), + bias, gelu optional.
// Weights are pre-dequantized to f32 (see dequant_conv) so the hot loop is pure FMA, and the
// output channels are split across the thread pool — this is the encoder's heaviest kernel.
static struct { float *out; const float *in, *w, *b; int Cin, Hin, Win, Cout, Hout, Wout, gelu; } cv;
static void conv2d_task(int thread, int n_threads) {
    int first = (int)((long)cv.Cout * thread / n_threads), last = (int)((long)cv.Cout * (thread + 1) / n_threads);
    for (int co = first; co < last; co++) {
        const float *wc = cv.w + (size_t)co * cv.Cin * 9;
        for (int oh = 0; oh < cv.Hout; oh++)
            for (int ow = 0; ow < cv.Wout; ow++) {
                float acc = cv.b[co];
                int ih0 = oh * 2 - 1, iw0 = ow * 2 - 1;
                for (int ci = 0; ci < cv.Cin; ci++) {
                    const float *wk = wc + (size_t)ci * 9;
                    const float *inc = cv.in + (size_t)ci * cv.Hin * cv.Win;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = ih0 + kh;
                        if (ih < 0 || ih >= cv.Hin) continue;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = iw0 + kw;
                            if (iw < 0 || iw >= cv.Win) continue;
                            acc += wk[kh * 3 + kw] * inc[(size_t)ih * cv.Win + iw];
                        }
                    }
                }
                float *o = cv.out + ((size_t)co * cv.Hout + oh) * cv.Wout + ow;
                *o = cv.gelu ? gelu(acc) : acc;
            }
    }
}
static void conv2d(float *out, const float *in, const float *w, const float *b,
                   int Cin, int Hin, int Win, int Cout, int apply_gelu) {
    cv.out = out; cv.in = in; cv.w = w; cv.b = b;
    cv.Cin = Cin; cv.Hin = Hin; cv.Win = Win; cv.Cout = Cout;
    cv.Hout = conv_len(Hin); cv.Wout = conv_len(Win); cv.gelu = apply_gelu;
    parallel(conv2d_task);
}

// encoder self-attention over all T frames for one layer (non-causal, full)
static struct { const Model *m; int layer, T; const float *q, *k, *v; float *out; } ea;
static void enc_attn_heads(int thread, int n_threads) {
    const Config *c = &ea.m->config;
    int H = c->a_heads, HD = c->a_dim / H, T = ea.T;
    float scale = 1.0f / sqrtf((float)HD);
    float *scores = malloc(T * sizeof(float));
    int total = H * T;
    int first = (long)total * thread / n_threads, last = (long)total * (thread + 1) / n_threads;
    for (int idx = first; idx < last; idx++) {
        int h = idx / T, i = idx % T;             // query position i, head h
        const float *qh = ea.q + (size_t)i * c->a_dim + h * HD;
        for (int j = 0; j < T; j++) {
            const float *kh = ea.k + (size_t)j * c->a_dim + h * HD;
            float d = 0.0f;
            for (int x = 0; x < HD; x++) d += qh[x] * kh[x];
            scores[j] = d * scale;
        }
        softmax(scores, T);
        float *oh = ea.out + (size_t)i * c->a_dim + h * HD;
        for (int x = 0; x < HD; x++) oh[x] = 0.0f;
        for (int j = 0; j < T; j++) {
            const float *vh = ea.v + (size_t)j * c->a_dim + h * HD;
            for (int x = 0; x < HD; x++) oh[x] += scores[j] * vh[x];
        }
    }
    free(scores);
}

static float *run_encoder(Model *m, const float *mel, int n_frames, int *n_out) {
    Config *c = &m->config;
    Encoder *e = &m->enc;
    int AD = c->a_dim, DH = c->ds_hid;

    // mel is (n_frames, n_mels); the conv "image" is (1 x n_mels x n_frames)
    int H0 = c->n_mels, W0 = n_frames;
    float *img = malloc((size_t)H0 * W0 * sizeof(float));
    for (int f = 0; f < W0; f++)
        for (int b = 0; b < H0; b++) img[(size_t)b * W0 + f] = mel[(size_t)f * H0 + b];

    int H1 = conv_len(H0), W1 = conv_len(W0);
    float *c1 = malloc((size_t)DH * H1 * W1 * sizeof(float));
    conv2d(c1, img, e->conv1_wf, e->conv1_bf, 1, H0, W0, DH, 1);
    free(img);
    int H2 = conv_len(H1), W2 = conv_len(W1);
    float *c2 = malloc((size_t)DH * H2 * W2 * sizeof(float));
    conv2d(c2, c1, e->conv2_wf, e->conv2_bf, DH, H1, W1, DH, 1);
    free(c1);
    int H3 = conv_len(H2), W3 = conv_len(W2);
    float *c3 = malloc((size_t)DH * H3 * W3 * sizeof(float));
    conv2d(c3, c2, e->conv3_wf, e->conv3_bf, DH, H2, W2, DH, 1);
    free(c2);

    int T = W3;                                   // encoder sequence length
    if ((size_t)DH * H3 != (size_t)c->conv_out_in) die("conv_out_in mismatch (check freq_bins)");

    // flatten each time step (channel-major, freq inner) into a (T, conv_out_in)
    // matrix, then project all tokens to a_dim in one batched GEMM
    int COI = c->conv_out_in;
    float *flat = malloc((size_t)T * COI * sizeof(float));
    for (int t = 0; t < T; t++)
        for (int ch = 0; ch < DH; ch++)
            for (int fq = 0; fq < H3; fq++)
                flat[(size_t)t * COI + ch * H3 + fq] = c3[(((size_t)ch * H3) + fq) * W3 + t];
    float *hid = malloc((size_t)T * AD * sizeof(float));
    gemm(hid, flat, e->conv_out_w, NULL, T, COI, AD);
    free(c3); free(flat);

    // add Whisper sinusoidal positional embedding
    int half = AD / 2;
    float log_inc = logf(10000.0f) / (half - 1);
    for (int t = 0; t < T; t++) {
        float *ht = hid + (size_t)t * AD;
        for (int i = 0; i < half; i++) {
            float scaled = t * expf(-log_inc * i);
            ht[i]        += sinf(scaled);
            ht[i + half] += cosf(scaled);
        }
    }

    // encoder layers (pre-norm, non-causal)
    float *norm = malloc((size_t)T * AD * sizeof(float));
    float *q = malloc((size_t)T * AD * sizeof(float));
    float *k = malloc((size_t)T * AD * sizeof(float));
    float *v = malloc((size_t)T * AD * sizeof(float));
    float *ao = malloc((size_t)T * AD * sizeof(float));
    float *tmp = malloc((size_t)T * AD * sizeof(float));
    float *ff = malloc((size_t)T * c->a_ffn * sizeof(float));
    int FF = c->a_ffn;
    for (int l = 0; l < c->a_layers; l++) {
        const uint16_t *qb = (c->aflags & A_Q_BIAS)   ? e->aq_b + (size_t)l * AD : NULL;
        const uint16_t *kb = (c->aflags & A_K_BIAS)   ? e->ak_b + (size_t)l * AD : NULL;
        const uint16_t *vb = (c->aflags & A_V_BIAS)   ? e->av_b + (size_t)l * AD : NULL;
        const uint16_t *ob = (c->aflags & A_OUT_BIAS) ? e->ao_b + (size_t)l * AD : NULL;
        for (int t = 0; t < T; t++)
            layernorm(norm + (size_t)t * AD, hid + (size_t)t * AD,
                      e->sa_ln_w + (size_t)l * AD, e->sa_ln_b + (size_t)l * AD, AD, 1e-5f);
        gemm(q, norm, e->aq_w + (size_t)l * AD * AD, qb, T, AD, AD);
        gemm(k, norm, e->ak_w + (size_t)l * AD * AD, kb, T, AD, AD);
        gemm(v, norm, e->av_w + (size_t)l * AD * AD, vb, T, AD, AD);
        ea.m = m; ea.layer = l; ea.T = T; ea.q = q; ea.k = k; ea.v = v; ea.out = ao;
        parallel(enc_attn_heads);
        gemm(tmp, ao, e->ao_w + (size_t)l * AD * AD, ob, T, AD, AD);
        for (size_t i = 0; i < (size_t)T * AD; i++) hid[i] += tmp[i];
        // feed forward (pre-norm with final_layer_norm, fc1 -> gelu -> fc2)
        for (int t = 0; t < T; t++)
            layernorm(norm + (size_t)t * AD, hid + (size_t)t * AD,
                      e->fln_w + (size_t)l * AD, e->fln_b + (size_t)l * AD, AD, 1e-5f);
        gemm(ff, norm, e->fc1_w + (size_t)l * FF * AD, e->fc1_b + (size_t)l * FF, T, AD, FF);
        for (size_t i = 0; i < (size_t)T * FF; i++) ff[i] = gelu(ff[i]);
        gemm(tmp, ff, e->fc2_w + (size_t)l * AD * FF, e->fc2_b + (size_t)l * AD, T, FF, AD);
        for (size_t i = 0; i < (size_t)T * AD; i++) hid[i] += tmp[i];
    }
    for (int t = 0; t < T; t++)
        layernorm(hid + (size_t)t * AD, hid + (size_t)t * AD, e->lnpost_w, e->lnpost_b, AD, 1e-5f);

    // multimodal projector: proj1 -> gelu -> proj2  (a_dim -> dim), batched
    float *p1 = malloc((size_t)T * AD * sizeof(float));
    gemm(p1, hid, e->proj1_w, e->proj1_b, T, AD, AD);
    for (size_t i = 0; i < (size_t)T * AD; i++) p1[i] = gelu(p1[i]);
    float *out = malloc((size_t)T * c->dim * sizeof(float));
    gemm(out, p1, e->proj2_w, e->proj2_b, T, AD, c->dim);
    free(norm); free(q); free(k); free(v); free(ao); free(tmp); free(ff); free(p1);
    *n_out = T;
    return out;
}

// ----------------------------------------------------------------------------- decoder forward
//
// Identical to qwen3's forward, except the embedding for a position may be supplied
// directly (audio_emb != NULL) instead of looked up from the token id.

static struct { Model *m; int layer, pos; } att;
static void attention_heads(int thread, int n_threads) {
    Config *c = &att.m->config;
    State *s = &att.m->state;
    int HD = c->head_dim, NH = c->n_heads, KVD = c->n_kv_heads * HD, pos = att.pos;
    int heads_per_kv = NH / c->n_kv_heads;
    const float *keys   = s->key_cache   + (size_t)att.layer * s->context * KVD;
    const float *values = s->value_cache + (size_t)att.layer * s->context * KVD;
    float *scores = s->scores + (size_t)thread * s->context;
    float scale = 1.0f / sqrtf((float)HD);
    for (int h = NH * thread / n_threads; h < NH * (thread + 1) / n_threads; h++) {
        const float *q = s->q + h * HD;
        int kv = h / heads_per_kv;
        for (int t = 0; t <= pos; t++) {
            const float *kk = keys + (size_t)t * KVD + kv * HD;
            float d = 0.0f;
            for (int i = 0; i < HD; i++) d += q[i] * kk[i];
            scores[t] = d * scale;
        }
        softmax(scores, pos + 1);
        float *out = s->attn_out + h * HD;
        memset(out, 0, HD * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *vv = values + (size_t)t * KVD + kv * HD;
            for (int i = 0; i < HD; i++) out[i] += scores[t] * vv[i];
        }
    }
}

static void attention(Model *m, int layer, int pos) {
    Config *c = &m->config;
    Decoder *w = &m->dec;
    State *s = &m->state;
    int D = c->dim, HD = c->head_dim, QD = c->n_heads * HD, KVD = c->n_kv_heads * HD;
    matmul_dec(m, s->q, s->xn, D, QD,  w->wq + (size_t)layer * QD * D,
               m->q8.wq.q + (size_t)layer * QD * D, m->q8.wq.s + (size_t)layer * QD);
    matmul_dec(m, s->k, s->xn, D, KVD, w->wk + (size_t)layer * KVD * D,
               m->q8.wk.q + (size_t)layer * KVD * D, m->q8.wk.s + (size_t)layer * KVD);
    matmul_dec(m, s->v, s->xn, D, KVD, w->wv + (size_t)layer * KVD * D,
               m->q8.wv.q + (size_t)layer * KVD * D, m->q8.wv.s + (size_t)layer * KVD);
    for (int h = 0; h < c->n_heads; h++) {
        rmsnorm(s->q + h * HD, s->q + h * HD, w->q_norm + (size_t)layer * HD, HD, c->eps);
        rope(s->q + h * HD, HD, pos, c->rope_theta);
    }
    for (int h = 0; h < c->n_kv_heads; h++) {
        rmsnorm(s->k + h * HD, s->k + h * HD, w->k_norm + (size_t)layer * HD, HD, c->eps);
        rope(s->k + h * HD, HD, pos, c->rope_theta);
    }
    size_t at = ((size_t)layer * s->context + pos) * KVD;
    memcpy(s->key_cache + at, s->k, KVD * sizeof(float));
    memcpy(s->value_cache + at, s->v, KVD * sizeof(float));
    att.m = m; att.layer = layer; att.pos = pos;
    parallel(attention_heads);
    matmul_dec(m, s->xn, s->attn_out, QD, D, w->wo + (size_t)layer * D * QD,
               m->q8.wo.q + (size_t)layer * D * QD, m->q8.wo.s + (size_t)layer * D);
}

static void feed_forward(Model *m, int layer) {
    Config *c = &m->config;
    Decoder *w = &m->dec;
    State *s = &m->state;
    int D = c->dim, H = c->hidden_dim;
    matmul_dec(m, s->gate, s->xn, D, H, w->w_gate + (size_t)layer * H * D,
               m->q8.w_gate.q + (size_t)layer * H * D, m->q8.w_gate.s + (size_t)layer * H);
    matmul_dec(m, s->up,   s->xn, D, H, w->w_up   + (size_t)layer * H * D,
               m->q8.w_up.q + (size_t)layer * H * D, m->q8.w_up.s + (size_t)layer * H);
    for (int i = 0; i < H; i++) s->gate[i] = silu(s->gate[i]) * s->up[i];
    matmul_dec(m, s->xn, s->gate, H, D, w->w_down + (size_t)layer * D * H,
               m->q8.w_down.q + (size_t)layer * D * H, m->q8.w_down.s + (size_t)layer * D);
}

static float *forward(Model *m, int token, const float *audio_emb, int pos) {
    Config *c = &m->config;
    Decoder *w = &m->dec;
    State *s = &m->state;
    int D = c->dim;
    if (audio_emb) memcpy(s->x, audio_emb, D * sizeof(float));
    else for (int i = 0; i < D; i++) s->x[i] = f16_to_f32(w->embed[(size_t)token * D + i]);
    for (int l = 0; l < c->n_layers; l++) {
        rmsnorm(s->xn, s->x, w->attn_norm + (size_t)l * D, D, c->eps);
        attention(m, l, pos);
        for (int i = 0; i < D; i++) s->x[i] += s->xn[i];
        rmsnorm(s->xn, s->x, w->ffn_norm + (size_t)l * D, D, c->eps);
        feed_forward(m, l);
        for (int i = 0; i < D; i++) s->x[i] += s->xn[i];
    }
    rmsnorm(s->x, s->x, w->final_norm, D, c->eps);
    matmul_dec(m, s->logits, s->x, D, c->vocab_size, w->lm_head, m->q8.lm_head.q, m->q8.lm_head.s);
    return s->logits;
}

// Batched prefill: push P input embeddings (emb, row-major P x dim) through every layer
// at positions pos0..pos0+P-1, populating the KV cache. The projections are batched GEMMs,
// so each decoder weight streams from RAM once for the whole block instead of once per
// token. Attention stays causal per query via the cache. Only the last token's logits are
// produced (enough to start generation). Numerically identical to calling forward() P times.
static struct { Model *m; int layer, P, pos0; const float *q; float *out; } dba;
static void prefill_attn(int thread, int n_threads) {
    Config *c = &dba.m->config;
    State *s = &dba.m->state;
    int HD = c->head_dim, NH = c->n_heads, KVD = c->n_kv_heads * HD, QD = NH * HD;
    int hpkv = NH / c->n_kv_heads;
    const float *keys   = s->key_cache   + (size_t)dba.layer * s->context * KVD;
    const float *values = s->value_cache + (size_t)dba.layer * s->context * KVD;
    float scale = 1.0f / sqrtf((float)HD);
    float *scores = malloc((size_t)(dba.pos0 + dba.P) * sizeof(float));
    int total = dba.P * NH;
    int first = (int)((long)total * thread / n_threads), last = (int)((long)total * (thread + 1) / n_threads);
    for (int idx = first; idx < last; idx++) {
        int t = idx / NH, h = idx % NH, pos = dba.pos0 + t, kv = h / hpkv;
        const float *qh = dba.q + (size_t)t * QD + h * HD;
        for (int u = 0; u <= pos; u++) {
            const float *kk = keys + (size_t)u * KVD + kv * HD;
            float d = 0.0f;
            for (int i = 0; i < HD; i++) d += qh[i] * kk[i];
            scores[u] = d * scale;
        }
        softmax(scores, pos + 1);
        float *oh = dba.out + (size_t)t * QD + h * HD;
        for (int i = 0; i < HD; i++) oh[i] = 0.0f;
        for (int u = 0; u <= pos; u++) {
            const float *vv = values + (size_t)u * KVD + kv * HD;
            for (int i = 0; i < HD; i++) oh[i] += scores[u] * vv[i];
        }
    }
    free(scores);
}

static float *prefill(Model *m, const float *emb, int P, int pos0) {
    Config *c = &m->config;
    Decoder *w = &m->dec;
    State *s = &m->state;
    int D = c->dim, HD = c->head_dim, QD = c->n_heads * HD, KVD = c->n_kv_heads * HD, H = c->hidden_dim;
    float *hid = malloc((size_t)P * D * sizeof(float));
    memcpy(hid, emb, (size_t)P * D * sizeof(float));
    float *xn = malloc((size_t)P * D * sizeof(float));
    float *q  = malloc((size_t)P * QD * sizeof(float));
    float *k  = malloc((size_t)P * KVD * sizeof(float));
    float *v  = malloc((size_t)P * KVD * sizeof(float));
    float *ao = malloc((size_t)P * QD * sizeof(float));
    float *gate = malloc((size_t)P * H * sizeof(float));
    float *up   = malloc((size_t)P * H * sizeof(float));
    for (int l = 0; l < c->n_layers; l++) {
        for (int t = 0; t < P; t++)
            rmsnorm(xn + (size_t)t * D, hid + (size_t)t * D, w->attn_norm + (size_t)l * D, D, c->eps);
        gemm_dec(m, q, xn, P, D, QD,  w->wq + (size_t)l * QD * D,
                 m->q8.wq.q + (size_t)l * QD * D, m->q8.wq.s + (size_t)l * QD);
        gemm_dec(m, k, xn, P, D, KVD, w->wk + (size_t)l * KVD * D,
                 m->q8.wk.q + (size_t)l * KVD * D, m->q8.wk.s + (size_t)l * KVD);
        gemm_dec(m, v, xn, P, D, KVD, w->wv + (size_t)l * KVD * D,
                 m->q8.wv.q + (size_t)l * KVD * D, m->q8.wv.s + (size_t)l * KVD);
        for (int t = 0; t < P; t++) {
            for (int h = 0; h < c->n_heads; h++) {
                float *qh = q + (size_t)t * QD + h * HD;
                rmsnorm(qh, qh, w->q_norm + (size_t)l * HD, HD, c->eps);
                rope(qh, HD, pos0 + t, c->rope_theta);
            }
            for (int h = 0; h < c->n_kv_heads; h++) {
                float *kh = k + (size_t)t * KVD + h * HD;
                rmsnorm(kh, kh, w->k_norm + (size_t)l * HD, HD, c->eps);
                rope(kh, HD, pos0 + t, c->rope_theta);
            }
            size_t at = ((size_t)l * s->context + pos0 + t) * KVD;
            memcpy(s->key_cache + at,   k + (size_t)t * KVD, KVD * sizeof(float));
            memcpy(s->value_cache + at, v + (size_t)t * KVD, KVD * sizeof(float));
        }
        dba.m = m; dba.layer = l; dba.P = P; dba.pos0 = pos0; dba.q = q; dba.out = ao;
        parallel(prefill_attn);
        gemm_dec(m, xn, ao, P, QD, D, w->wo + (size_t)l * D * QD,
                 m->q8.wo.q + (size_t)l * D * QD, m->q8.wo.s + (size_t)l * D);
        for (size_t i = 0; i < (size_t)P * D; i++) hid[i] += xn[i];
        for (int t = 0; t < P; t++)
            rmsnorm(xn + (size_t)t * D, hid + (size_t)t * D, w->ffn_norm + (size_t)l * D, D, c->eps);
        gemm_dec(m, gate, xn, P, D, H, w->w_gate + (size_t)l * H * D,
                 m->q8.w_gate.q + (size_t)l * H * D, m->q8.w_gate.s + (size_t)l * H);
        gemm_dec(m, up,   xn, P, D, H, w->w_up   + (size_t)l * H * D,
                 m->q8.w_up.q + (size_t)l * H * D, m->q8.w_up.s + (size_t)l * H);
        for (size_t i = 0; i < (size_t)P * H; i++) gate[i] = silu(gate[i]) * up[i];
        gemm_dec(m, xn, gate, P, H, D, w->w_down + (size_t)l * D * H,
                 m->q8.w_down.q + (size_t)l * D * H, m->q8.w_down.s + (size_t)l * D);
        for (size_t i = 0; i < (size_t)P * D; i++) hid[i] += xn[i];
    }
    float *lastrow = hid + (size_t)(P - 1) * D;
    rmsnorm(lastrow, lastrow, w->final_norm, D, c->eps);
    matmul_dec(m, s->logits, lastrow, D, c->vocab_size, w->lm_head, m->q8.lm_head.q, m->q8.lm_head.s);
    free(hid); free(xn); free(q); free(k); free(v); free(ao); free(gate); free(up);
    return s->logits;
}

// ----------------------------------------------------------------------------- tokenizer
// (byte-level BPE, identical to ../qwen3/qwen3.c)

typedef struct { const char *bytes; int len; } Piece;
typedef struct { uint64_t pair; int rank; } Merge;
typedef struct {
    Piece *pieces; int vocab_size; int *by_bytes;
    Merge *merges; int n_merges; int first_special; int im_end, end_of_text, asr_text;
} Tokenizer;

static const Tokenizer *sort_ctx;
static int compare_bytes(const char *a, int alen, const char *b, int blen) {
    int r = memcmp(a, b, alen < blen ? alen : blen);
    return r ? r : alen - blen;
}
static int compare_ids(const void *a, const void *b) {
    const Piece *x = &sort_ctx->pieces[*(const int *)a], *y = &sort_ctx->pieces[*(const int *)b];
    return compare_bytes(x->bytes, x->len, y->bytes, y->len);
}
static int compare_merges(const void *a, const void *b) {
    uint64_t x = ((const Merge *)a)->pair, y = ((const Merge *)b)->pair;
    return (x > y) - (x < y);
}
static int token_id(const Tokenizer *t, const char *bytes, int len) {
    int lo = 0, hi = t->vocab_size - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, id = t->by_bytes[mid];
        int r = compare_bytes(t->pieces[id].bytes, t->pieces[id].len, bytes, len);
        if (r == 0) return id;
        if (r < 0) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}
static uint64_t pair_key(int left, int right) { return (uint64_t)(uint32_t)left << 32 | (uint32_t)right; }
static int merge_rank(const Tokenizer *t, int left, int right) {
    Merge key = { pair_key(left, right), 0 };
    Merge *m = bsearch(&key, t->merges, t->n_merges, sizeof(Merge), compare_merges);
    return m ? m->rank : -1;
}
static int32_t read_i32(const uint8_t **p) { int32_t v; memcpy(&v, *p, 4); *p += 4; return v; }

static void load_tokenizer(Tokenizer *t, const uint8_t *p) {
    t->vocab_size = read_i32(&p);
    t->pieces = malloc(t->vocab_size * sizeof(Piece));
    t->by_bytes = malloc(t->vocab_size * sizeof(int));
    for (int i = 0; i < t->vocab_size; i++) {
        t->pieces[i].len = read_i32(&p);
        t->pieces[i].bytes = (const char *)p;
        p += t->pieces[i].len;
        t->by_bytes[i] = i;
    }
    sort_ctx = t;
    qsort(t->by_bytes, t->vocab_size, sizeof(int), compare_ids);
    t->n_merges = read_i32(&p);
    t->merges = malloc(t->n_merges * sizeof(Merge));
    for (int i = 0; i < t->n_merges; i++) {
        int left = read_i32(&p), right = read_i32(&p);
        t->merges[i] = (Merge){ pair_key(left, right), i };
    }
    qsort(t->merges, t->n_merges, sizeof(Merge), compare_merges);
    t->first_special = 151643;
    t->im_end = token_id(t, "<|im_end|>", 10);
    t->end_of_text = token_id(t, "<|endoftext|>", 13);
    t->asr_text = token_id(t, "<asr_text>", 10);   // marks start of the transcript
}

static int bpe(const Tokenizer *t, const char *text, int len, int *out) {
    int n = 0;
    for (int i = 0; i < len; i++) out[n++] = token_id(t, text + i, 1);
    for (;;) {
        int best = -1, best_rank = INT32_MAX;
        for (int i = 0; i + 1 < n; i++) {
            int r = merge_rank(t, out[i], out[i + 1]);
            if (r >= 0 && r < best_rank) { best = i; best_rank = r; }
        }
        if (best < 0) return n;
        const Piece *a = &t->pieces[out[best]], *b = &t->pieces[out[best + 1]];
        char joined[1024];
        if (a->len + b->len > (int)sizeof joined) return n;
        memcpy(joined, a->bytes, a->len);
        memcpy(joined + a->len, b->bytes, b->len);
        out[best] = token_id(t, joined, a->len + b->len);
        memmove(out + best + 1, out + best + 2, (n - best - 2) * sizeof(int));
        n--;
    }
}

static int is_letter(unsigned char c)  { return ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') || c >= 0x80; }
static int is_digit(unsigned char c)   { return c >= '0' && c <= '9'; }
static int is_newline(unsigned char c) { return c == '\n' || c == '\r'; }
static int is_space(unsigned char c)   { return c == ' ' || c == '\t' || c == '\v' || c == '\f' || is_newline(c); }
static int is_symbol(unsigned char c)  { return !is_space(c) && !is_letter(c) && !is_digit(c); }

static int chunk_length(const unsigned char *s, int n) {
    if (s[0] == '\'' && n > 1) {
        char a = s[1] | 0x20, b = n > 2 ? s[2] | 0x20 : 0;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    }
    int i = 0;
    if (is_letter(s[0]) || (!is_newline(s[0]) && !is_digit(s[0]) && n > 1 && is_letter(s[1]))) {
        i = is_letter(s[0]) ? 0 : 1;
        while (i < n && is_letter(s[i])) i++;
        return i;
    }
    if (is_digit(s[0])) return 1;
    i = s[0] == ' ';
    if (i < n && is_symbol(s[i])) {
        while (i < n && is_symbol(s[i])) i++;
        while (i < n && is_newline(s[i])) i++;
        return i;
    }
    int spaces = 0, last_newline = -1;
    while (spaces < n && is_space(s[spaces])) {
        if (is_newline(s[spaces])) last_newline = spaces;
        spaces++;
    }
    if (last_newline >= 0) return last_newline + 1;
    if (spaces == n || spaces == 1) return spaces;
    return spaces - 1;
}

static int special_token_at(const Tokenizer *t, const char *s, int n, int *len) {
    if (s[0] != '<') return -1;
    for (int l = 2; l <= 24 && l <= n; l++) {
        if (s[l - 1] != '>') continue;
        int id = token_id(t, s, l);
        if (id >= t->first_special) { *len = l; return id; }
    }
    return -1;
}

static int encode(const Tokenizer *t, const char *text, int *out, int max_tokens) {
    int n = 0, len = (int)strlen(text), i = 0, special_len;
    while (i < len) {
        int id = special_token_at(t, text + i, len - i, &special_len);
        if (id >= 0) { if (n == max_tokens) return -1; out[n++] = id; i += special_len; continue; }
        int end = i + 1;
        while (end < len && special_token_at(t, text + end, len - end, &special_len) < 0) end++;
        while (i < end) {
            int chunk = chunk_length((const unsigned char *)text + i, end - i);
            if (n + chunk > max_tokens) return -1;
            n += bpe(t, text + i, chunk, out + n);
            i += chunk;
        }
    }
    return n;
}

// ----------------------------------------------------------------------------- WAV input
//
// Reads a mono or multi-channel 16-bit or 32-bit-float PCM WAV. Resampling is the
// caller's job (the ffmpeg filter uses aresample); here we require 16 kHz and
// downmix to mono. Returns malloc'd float samples in [-1, 1], sets *n.

static float *read_wav(const char *path, int want_rate, int *n) {
    size_t sz; const uint8_t *f = map_file(path, &sz);
    if (sz < 44 || memcmp(f, "RIFF", 4) || memcmp(f + 8, "WAVE", 4)) die("not a WAV file");
    int fmt = 0, channels = 1, rate = 0, bits = 0;
    const uint8_t *p = f + 12;
    const uint8_t *data = NULL; size_t data_len = 0;
    while (p + 8 <= f + sz) {
        uint32_t id; memcpy(&id, p, 4);
        uint32_t len; memcpy(&len, p + 4, 4);
        const uint8_t *body = p + 8;
        if (!memcmp(p, "fmt ", 4)) {
            memcpy(&fmt, body, 2); memcpy(&channels, body + 2, 2);
            memcpy(&rate, body + 4, 4); memcpy(&bits, body + 14, 2);
        } else if (!memcmp(p, "data", 4)) { data = body; data_len = len; }
        p = body + len + (len & 1);
    }
    if (!data) die("WAV has no data chunk");
    if (rate != want_rate) fprintf(stderr, "warning: WAV is %d Hz, expected %d Hz\n", rate, want_rate);
    int bytes = bits / 8, frames = (int)(data_len / (bytes * channels));
    float *out = malloc(frames * sizeof(float));
    for (int i = 0; i < frames; i++) {
        float acc = 0.0f;
        for (int ch = 0; ch < channels; ch++) {
            const uint8_t *s = data + ((size_t)i * channels + ch) * bytes;
            if (fmt == 3 && bits == 32) { float v; memcpy(&v, s, 4); acc += v; }
            else if (bits == 16) { int16_t v; memcpy(&v, s, 2); acc += v / 32768.0f; }
            else if (bits == 32) { int32_t v; memcpy(&v, s, 4); acc += v / 2147483648.0f; }
            else die("unsupported WAV bit depth");
        }
        out[i] = acc / channels;
    }
    *n = frames;
    return out;
}

// ----------------------------------------------------------------------------- transcription

static int sample_greedy(const float *logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    return best;
}

// Build the prompt, prefill (audio embeddings at the audio-token slots), decode.
// The transcript is appended NUL-terminated to out (bounded by out_size); the
// language/header tokens go to stderr. Returns the transcript length.
static int transcribe(Model *m, const Tokenizer *t, const float *audio_emb, int n_audio,
                      int max_tokens, char *out, int out_size) {
    Config *c = &m->config;
    State *s = &m->state;
    // chat template:
    //   <|im_start|>system\n<|im_end|>\n
    //   <|im_start|>user\n<|audio_start|> [audio_pad]*n <|audio_end|><|im_end|>\n
    //   <|im_start|>assistant\n
    const char *prefix = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>";
    const char *suffix = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";

    int D = c->dim;
    int *pre = malloc(c->max_seq * sizeof(int));
    int *suf = malloc(c->max_seq * sizeof(int));
    int n_pre = encode(t, prefix, pre, c->max_seq);
    int n_suf = encode(t, suffix, suf, c->max_seq);

    // Assemble one embedding matrix for the whole prompt (text lookups + spliced audio
    // embeddings) and run it through the decoder in a single batched prefill.
    int P = n_pre + n_audio + n_suf;
    if (P > s->context) P = s->context;
    float *emb = malloc((size_t)P * D * sizeof(float));
    int p = 0;
    for (int i = 0; i < n_pre && p < P; i++, p++)
        for (int j = 0; j < D; j++) emb[(size_t)p * D + j] = f16_to_f32(m->dec.embed[(size_t)pre[i] * D + j]);
    for (int i = 0; i < n_audio && p < P; i++, p++)
        memcpy(emb + (size_t)p * D, audio_emb + (size_t)i * D, D * sizeof(float));
    for (int i = 0; i < n_suf && p < P; i++, p++)
        for (int j = 0; j < D; j++) emb[(size_t)p * D + j] = f16_to_f32(m->dec.embed[(size_t)suf[i] * D + j]);
    float *logits = prefill(m, emb, p, 0);
    int pos = p;
    free(pre); free(suf); free(emb);

    // Output format is:  language <LANG><asr_text><transcript>
    // Collect the transcript into out; route the language header to stderr.
    int len = 0;
    int in_text = (t->asr_text < 0);   // if the marker is absent, keep everything
    for (int i = 0; i < max_tokens && pos < s->context; i++) {
        int tok = sample_greedy(logits, c->vocab_size);
        if (tok == t->im_end || tok == t->end_of_text) break;
        if (tok == t->asr_text) in_text = 1;
        else if (in_text) {
            const Piece *pc = &t->pieces[tok];
            if (len + pc->len < out_size) { memcpy(out + len, pc->bytes, pc->len); len += pc->len; }
        } else {
            fwrite(t->pieces[tok].bytes, 1, t->pieces[tok].len, stderr);
            fflush(stderr);
        }
        logits = forward(m, tok, NULL, pos++);
    }
    if (out_size > 0) out[len < out_size ? len : out_size - 1] = '\0';
    return len;
}

// ----------------------------------------------------------------------------- public API
//
// Implements qwen3_asr.h so the engine can be linked into the ffmpeg filter. The
// model is mmap'd and lives for the process, so qwen3asr_free only releases the
// handle; a single instance per process is the intended use.

struct Qwen3Asr { Model model; Tokenizer tok; };

Qwen3Asr *qwen3asr_load(const char *model_path, int context, int n_threads) {
    if (pool.n <= 1) start_threads(n_threads > 0 ? n_threads : performance_core_count());
    Qwen3Asr *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    size_t file_size;
    const uint8_t *file = map_file(model_path, &file_size);
    load_tokenizer(&h->tok, load_model(&h->model, file, file_size));
    dequant_conv(&h->model);
    if (getenv("QWEN3ASR_Q8")) quantize_decoder(&h->model);
    alloc_state(&h->model, context > 0 ? context : 4096);
    Config *c = &h->model.config;
    fprintf(stderr, "qwen3-asr: decoder %d layers dim %d%s | encoder %d layers dim %d | %d threads\n",
            c->n_layers, c->dim, h->model.quantized ? " (int8)" : "", c->a_layers, c->a_dim, pool.n);
    return h;
}

int qwen3asr_sample_rate(const Qwen3Asr *h) { return h->model.config.sample_rate; }

int qwen3asr_transcribe(Qwen3Asr *h, const float *pcm, int n_samples,
                        int max_tokens, char *out, int out_size) {
    if (!h || !pcm || n_samples < 1) return -1;
    int verbose = getenv("QWEN3ASR_VERBOSE") != NULL;
    double t0 = now();
    int n_frames, n_audio;
    float *mel = compute_mel(&h->model, pcm, n_samples, &n_frames);
    float *audio_emb = run_encoder(&h->model, mel, n_frames, &n_audio);
    if (verbose)
        fprintf(stderr, "encoder: %d mel frames -> %d audio tokens (%.2f s)\n",
                n_frames, n_audio, now() - t0);
    double t1 = now();
    int len = transcribe(&h->model, &h->tok, audio_emb, n_audio,
                         max_tokens > 0 ? max_tokens : 448, out, out_size);
    if (verbose)
        fprintf(stderr, "\ndecode (prefill+generate): %.2f s | inference total: %.2f s\n",
                now() - t1, now() - t0);
    free(mel); free(audio_emb);
    return len;
}

void qwen3asr_free(Qwen3Asr *h) { free(h); }

// ----------------------------------------------------------------------------- CLI

#ifndef QWEN3ASR_NO_MAIN
static void usage(const char *program) {
    fprintf(stderr,
        "usage: %s <model.bin> <audio.wav> [options]\n"
        "  -n <tokens>   longest transcription (default 448)\n"
        "  -c <tokens>   context length (default 4096)\n"
        "  THREADS=<n>   environment variable: number of threads\n"
        "  QWEN3ASR_VERBOSE=1  print encoder timing\n", program);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 3 || argv[1][0] == '-') usage(argv[0]);
    const char *model_path = argv[1], *audio_path = argv[2];
    int context = 4096, max_tokens = 448;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) context = atoi(argv[++i]);
        else usage(argv[0]);
    }
    int threads = getenv("THREADS") ? atoi(getenv("THREADS")) : 0;
    Qwen3Asr *asr = qwen3asr_load(model_path, context, threads);
    if (!asr) die("failed to load model");

    int n_pcm, rate = qwen3asr_sample_rate(asr);
    float *pcm = read_wav(audio_path, rate, &n_pcm);
    fprintf(stderr, "audio: %d samples (%.1f s)\n", n_pcm, (float)n_pcm / rate);

    int cap = 1 << 16;
    char *out = malloc(cap);
    qwen3asr_transcribe(asr, pcm, n_pcm, max_tokens, out, cap);
    printf("%s\n", out);

    free(pcm); free(out); qwen3asr_free(asr);
    return 0;
}
#endif
