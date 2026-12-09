// Qwen4 MoE (Qwen4-35B-A3B) inference on the CPU.
// Reads the .q4 files written by export.py: int8 weights with one f16 scale per 32 values,
// small tensors in float32, memory-mapped.
//
// One token, one layer:
//   the residual is 4 parallel streams of `dim` values (hyper-connections)
//   [one layer only] streams += PLE(streams, hashed 2- and 3-gram embeddings)
//   x = mix(streams) -> Gated DeltaNet (3 of 4 layers) or indexed full attention -> add to streams
//   x = mix(streams) -> mixture of experts (8 of 256 + a shared expert)         -> add to streams
// logits = lm_head(mix(streams))
//
// Compared with ../qwen3/qwen3.c, the new parts are the hyper-connection mixer, Gated
// DeltaNet, the attention indexer, the mixture of experts and the n-gram embeddings (PLE).

#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define FILE_MAGIC 0x4F4D3451    // "Q4MO"
#define GROUP      32            // values per int8 scale

static void die(const char *msg) { fprintf(stderr, "error: %s\n", msg); exit(1); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// ----------------------------------------------------------------------------- thread pool
//
// parallel(task) runs task(i, n) on n threads (i = 0 on the caller) and waits for all of them.
// Idle workers spin for a short time, because a token needs hundreds of dispatches and a
// wake-up from sleep costs tens of microseconds; after that they sleep on a condition variable.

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

// ----------------------------------------------------------------------------- tensors and dot products

enum { F32 = 0, Q8 = 1, I64 = 2 };

typedef struct {
    int dtype;
    int64_t rows, cols;        // 2-D view: rows = product of all but the last dimension
    const void *data;
    const uint16_t *scales;    // Q8 only: one f16 scale per GROUP values
} Tensor;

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
    if (exponent == 0 && mantissa == 0) {
        bits = sign;
    } else if (exponent == 0) {
        exponent = 1;
        while (!(mantissa & 0x400)) { mantissa <<= 1; exponent--; }
        bits = sign | (uint32_t)(exponent + 112) << 23 | (mantissa & 0x3ff) << 13;
    } else if (exponent == 31) {
        bits = sign | 0xffu << 23 | mantissa << 13;
    } else {
        bits = sign | (uint32_t)(exponent + 112) << 23 | mantissa << 13;
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

// Q8 weights are multiplied by Q8 activations: the input vector is quantized once to int8
// groups of 32 with an f32 scale, and each group product is an integer dot product.
typedef struct { int8_t *values; float *scales; } QuantizedVector;

static void quantize(QuantizedVector *out, const float *x, int n) {
    for (int g = 0; g < n / GROUP; g++) {
        const float *xg = x + g * GROUP;
        float max_abs = 0.0f;
        for (int i = 0; i < GROUP; i++) if (fabsf(xg[i]) > max_abs) max_abs = fabsf(xg[i]);
        float scale = max_abs / 127.0f, inverse = scale > 0 ? 1.0f / scale : 0.0f;
        out->scales[g] = scale;
        for (int i = 0; i < GROUP; i++) out->values[g * GROUP + i] = (int8_t)lrintf(xg[i] * inverse);
    }
}

static float dot_q8(const int8_t *w, const uint16_t *w_scales, const QuantizedVector *x, int n_groups) {
    const int8_t *xq = x->values;
    const float *xs = x->scales;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int g = 0;
    for (; g + 1 < n_groups; g += 2) {
        const int8_t *wg = w + g * GROUP, *xg = xq + g * GROUP;
        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wg), vld1q_s8(xg));
        s0 = vdotq_s32(s0, vld1q_s8(wg + 16), vld1q_s8(xg + 16));
        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wg + 32), vld1q_s8(xg + 32));
        s1 = vdotq_s32(s1, vld1q_s8(wg + 48), vld1q_s8(xg + 48));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(s0), xs[g] * f16_to_f32(w_scales[g]));
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(s1), xs[g + 1] * f16_to_f32(w_scales[g + 1]));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; g < n_groups; g++) {
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + g * GROUP), vld1q_s8(xq + g * GROUP));
        s = vdotq_s32(s, vld1q_s8(w + g * GROUP + 16), vld1q_s8(xq + g * GROUP + 16));
        sum += (float)vaddvq_s32(s) * xs[g] * f16_to_f32(w_scales[g]);
    }
    return sum;
#elif defined(__x86_64__) && defined(__AVX512VNNI__)
    // AVX-512-VNNI: 2 groups (64 int8) per iteration.
    // vpdpbusd needs u8 * s8; our weights are s8, so offset by +128 (xor 0x80 on
    // the byte) and correct with -128 * sum(x):  w·x = (w+128)·x - 128·sum(x).
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i flip = _mm512_set1_epi8((char)0x80);
    float sum = 0.0f;
    int g = 0;
    for (; g + 1 < n_groups; g += 2) {
        __m512i wv = _mm512_loadu_si512((const void *)(w  + g * GROUP));
        __m512i xv = _mm512_loadu_si512((const void *)(xq + g * GROUP));
        __m512i wu = _mm512_xor_si512(wv, flip);                            // w + 128 (unsigned)
        __m512i d  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);   // sum (w+128)*x per lane
        __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, xv); // sum x per lane
        d = _mm512_sub_epi32(d, _mm512_slli_epi32(sx, 7));                 // - 128*sum x
        // lanes 0..7 -> group g, lanes 8..15 -> group g+1
        __m256i lo = _mm512_castsi512_si256(d);
        __m256i hi = _mm512_extracti64x4_epi64(d, 1);
        __m128i l  = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
        __m128i h  = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        l = _mm_hadd_epi32(l, l); l = _mm_hadd_epi32(l, l);
        h = _mm_hadd_epi32(h, h); h = _mm_hadd_epi32(h, h);
        sum += (float)_mm_cvtsi128_si32(l) * xs[g]     * f16_to_f32(w_scales[g]);
        sum += (float)_mm_cvtsi128_si32(h) * xs[g + 1] * f16_to_f32(w_scales[g + 1]);
    }
    for (; g < n_groups; g++) {
        int s = 0;
        for (int i = 0; i < GROUP; i++) s += (int)w[g * GROUP + i] * (int)xq[g * GROUP + i];
        sum += (float)s * xs[g] * f16_to_f32(w_scales[g]);
    }
    return sum;
#else
    float sum = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        int s = 0;
        for (int i = 0; i < GROUP; i++) s += (int)w[g * GROUP + i] * (int)xq[g * GROUP + i];
        sum += (float)s * xs[g] * f16_to_f32(w_scales[g]);
    }
    return sum;
#endif
}

static float dot_f32(const float *w, const float *x, int n) {
    float sum = 0.0f;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    for (; i + 8 <= n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;
}

static void dequantize_row(const Tensor *t, int64_t row, float *out) {
    int64_t n = t->cols;
    if (t->dtype == F32) { memcpy(out, (const float *)t->data + row * n, n * sizeof(float)); return; }
    const int8_t *w = (const int8_t *)t->data + row * n;
    const uint16_t *scales = t->scales + row * n / GROUP;
    for (int64_t i = 0; i < n; i++) out[i] = (float)w[i] * f16_to_f32(scales[i / GROUP]);
}

// ----------------------------------------------------------------------------- batched mat-vec
//
// Most mat-vecs in this model are small (a 512-row expert, a 4-row inject gate). Running each
// one on the thread pool would cost more in dispatch than in work, so they are queued and
// run together: all rows of all queued jobs are split evenly across the threads.

#define MAX_JOBS   64
#define N_SLOTS    24            // quantized input vectors live in numbered slots

static QuantizedVector slot[N_SLOTS];

typedef struct {
    const Tensor *w;
    int64_t first_row;
    int rows;
    const float *x;            // input when w is F32
    const QuantizedVector *xq; // input when w is Q8
    float *out;
} Job;

static struct { Job job[MAX_JOBS]; int first_row[MAX_JOBS + 1]; int n, total_rows; } queue;

static void run_rows(int first, int last) {
    int j = 0;
    while (queue.first_row[j + 1] <= first) j++;
    for (int r = first; r < last; r++) {
        while (queue.first_row[j + 1] <= r) j++;
        const Job *b = &queue.job[j];
        int64_t row = b->first_row + (r - queue.first_row[j]), n = b->w->cols;
        b->out[r - queue.first_row[j]] = b->w->dtype == Q8
            ? dot_q8((const int8_t *)b->w->data + row * n, b->w->scales + row * n / GROUP, b->xq, (int)(n / GROUP))
            : dot_f32((const float *)b->w->data + row * n, b->x, (int)n);
    }
}

static void run_rows_part(int thread, int n_threads) {
    int total = queue.total_rows;
    run_rows((int)((long)total * thread / n_threads), (int)((long)total * (thread + 1) / n_threads));
}

static void run_matvecs(void) {
    queue.first_row[0] = 0;
    for (int j = 0; j < queue.n; j++) queue.first_row[j + 1] = queue.first_row[j] + queue.job[j].rows;
    queue.total_rows = queue.first_row[queue.n];
    if (queue.total_rows < 64) run_rows(0, queue.total_rows);
    else parallel(run_rows_part);
    queue.n = 0;
}

// queue out = w[first_row : first_row + rows] @ x; x must already be quantized in slot s
static void matvec(const Tensor *w, int64_t first_row, int rows, const float *x, int s, float *out) {
    if (queue.n == MAX_JOBS) run_matvecs();
    queue.job[queue.n++] = (Job){ w, first_row, rows, x, &slot[s], out };
}

static void quantize_to(int s, const float *x, int n) { quantize(&slot[s], x, n); }

// ----------------------------------------------------------------------------- model

typedef struct {
    int dim, n_layers, vocab_size, eos;
    char layer_types[256];               // 'L' linear attention, 'F' full attention
    float eps;
    // full attention
    int n_heads, n_kv_heads, head_dim, rotary_dim;
    float rope_theta;
    int index_heads, index_dim, index_budget, index_group;
    // linear attention (Gated DeltaNet)
    int lin_key_heads, lin_value_heads, lin_key_dim, lin_value_dim, lin_conv, gate_sigmoid;
    // mixture of experts
    int n_experts, top_k, expert_dim, shared_dim, normalize_top_k;
    // hyper-connections
    int n_streams, mix_rank;
    // per-layer n-gram embeddings
    int ngram, heads_per_ngram, ple_dim, ple_conv, ple_layer;
} Config;

typedef struct { Tensor norm, mix_down, mix_up, inject; } Mixer;

typedef struct {
    char type;
    Mixer attn_mixer, mlp_mixer;
    // Gated DeltaNet
    Tensor A_log, conv, dt_bias, in_a, in_b, in_qkv, in_z, out_norm, out_proj;
    // full attention and its indexer
    Tensor wq, wk, wv, wo, q_norm, k_norm, index_qk, index_q_norm, index_k_norm;
    // experts
    Tensor router, experts_gate_up, experts_down, shared_gate, shared_up, shared_down, shared_gate_weight;
} Layer;

typedef struct {
    Tensor conv, key, value, conv_norm, key_norm, query_norm;
    Tensor multipliers, head_offsets, head_sizes, table;
} PLE;

typedef struct {
    float *streams;            // (n_streams * dim) the residual
    float *normed;             // normalized streams
    float *x;                  // mixer output: the input of a block (dim)
    float *y;                  // block output (dim)
    float *mix_low, *mix_gate, *inject;
    // Gated DeltaNet
    float *qkv, *z, *beta_gate, *conv_out, *attn_out;
    float **conv_state;        // per layer: (lin_conv - 1) past inputs of the conv
    float **delta_state;       // per layer: value_heads * key_dim * value_dim
    // full attention
    float *q, *index_qk, *scores, *group_scores;
    int *selected;
    float **key_cache, **value_cache;     // per layer: context * kv_heads * head_dim
    float **group_keys;                   // per layer: one compressed index key per group
    float **group_sum;                    // per layer: running sum for the current group
    // experts
    float *router, *gate_up, *hidden, *expert_out, *shared;
    // PLE
    int history[4];                       // previous tokens, most recent first
    float *ple_embedding, *ple_key, *ple_value, *ple_gated, *ple_gated_normed, *ple_ring;
    int ple_ring_pos;
    float *logits;
    int context;
} State;

typedef struct {
    Config c;
    Tensor embed, lm_head;
    Mixer final_mixer;
    Layer *layers;
    PLE ple;
    State s;
} Model;

// ----------------------------------------------------------------------------- small helpers

static float sigmoid(float x)  { return 1.0f / (1.0f + expf(-x)); }
static float silu(float x)     { return x / (1.0f + expf(-x)); }
static float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static const float *f32(const Tensor *t) { return (const float *)t->data; }

// out = rmsnorm(x) * (1 + weight), applied to each group of `size` values separately
static void rmsnorm(float *out, const float *x, const float *weight, int n, int size, float eps) {
    for (int g = 0; g < n; g += size) {
        double sum_sq = 0;
        for (int i = 0; i < size; i++) sum_sq += (double)x[g + i] * x[g + i];
        float scale = 1.0f / sqrtf((float)(sum_sq / size) + eps);
        for (int i = 0; i < size; i++) out[g + i] = x[g + i] * scale * (1.0f + weight[g + i]);
    }
}

// rotates the first rotary_dim values; element i pairs with element i + rotary_dim/2
static void rope(float *v, int pos, int rotary_dim, float theta) {
    int half = rotary_dim / 2;
    for (int i = 0; i < half; i++) {
        double angle = (double)pos / pow((double)theta, (double)(2 * i) / rotary_dim);
        float c = (float)cos(angle), s = (float)sin(angle);
        float a = v[i], b = v[i + half];
        v[i]        = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

// ----------------------------------------------------------------------------- hyper-connections
//
// The residual is n_streams copies of the hidden state. Before a block, a learned gate mixes
// the streams into one input vector. After the block, its output is added to every stream
// with a per-stream weight.

static void mix_streams(Model *m, const Mixer *mx, int want_inject) {
    Config *c = &m->c;
    State *s = &m->s;
    int D = c->dim, NS = c->n_streams, all = NS * D;
    rmsnorm(s->normed, s->streams, f32(&mx->norm), all, D, c->eps);
    quantize_to(0, s->normed, all);
    matvec(&mx->mix_down, 0, c->mix_rank, s->normed, 0, s->mix_low);
    if (want_inject) matvec(&mx->inject, 0, NS, s->normed, 0, s->inject);
    run_matvecs();
    for (int i = 0; i < c->mix_rank; i++) s->mix_low[i] = silu(s->mix_low[i] / NS);
    quantize_to(1, s->mix_low, c->mix_rank);
    matvec(&mx->mix_up, 0, all, s->mix_low, 1, s->mix_gate);
    run_matvecs();
    for (int i = 0; i < D; i++) {
        float sum = 0;
        for (int h = 0; h < NS; h++) sum += sigmoid(s->mix_gate[h * D + i]) * s->normed[h * D + i];
        s->x[i] = sum / NS;
    }
    if (want_inject) for (int h = 0; h < NS; h++) s->inject[h] = 2.0f * sigmoid(s->inject[h] / NS);
}

static void add_to_streams(Model *m, const float *y) {
    State *s = &m->s;
    for (int h = 0; h < m->c.n_streams; h++) {
        float *stream = s->streams + (size_t)h * m->c.dim;
        for (int i = 0; i < m->c.dim; i++) stream[i] += s->inject[h] * y[i];
    }
}

// ----------------------------------------------------------------------------- Gated DeltaNet
//
// A linear-attention layer with a fixed-size state per head instead of a KV cache. For each
// value head, with key k, value v and query q (L2-normalized):
//   S     = S * decay                 (decay = exp(g) from the input; forgets old content)
//   S    += k (beta * (v - S^T k))^T  (delta rule: write the error of the current prediction)
//   out   = S^T q

static struct { Model *m; const Layer *L; int layer; const float *q, *k, *v; } delta_job;

static void delta_heads(int thread, int n_threads) {
    Model *m = delta_job.m;
    Config *c = &m->c;
    State *s = &m->s;
    const Layer *L = delta_job.L;
    int KD = c->lin_key_dim, VD = c->lin_value_dim, VH = c->lin_value_heads;
    int values_per_key = VH / c->lin_key_heads;
    for (int h = VH * thread / n_threads; h < VH * (thread + 1) / n_threads; h++) {
        float beta = sigmoid(s->beta_gate[h]);
        float g = -expf(f32(&L->A_log)[h]) * softplus(s->beta_gate[VH + h] + f32(&L->dt_bias)[h]);
        float decay = expf(g);
        const float *q = delta_job.q + (h / values_per_key) * KD;
        const float *k = delta_job.k + (h / values_per_key) * KD;
        const float *v = delta_job.v + h * VD;
        float *S = s->delta_state[delta_job.layer] + (size_t)h * KD * VD;   // S[key][value]
        float *out = s->attn_out + h * VD;

        float error[512];
        for (int j = 0; j < VD; j++) error[j] = 0.0f;
        for (int i = 0; i < KD; i++) {
            float *row = S + (size_t)i * VD;
            for (int j = 0; j < VD; j++) { row[j] *= decay; error[j] += row[j] * k[i]; }
        }
        for (int j = 0; j < VD; j++) { error[j] = (v[j] - error[j]) * beta; out[j] = 0.0f; }
        for (int i = 0; i < KD; i++) {
            float *row = S + (size_t)i * VD;
            for (int j = 0; j < VD; j++) { row[j] += k[i] * error[j]; out[j] += row[j] * q[i]; }
        }

        // RMSNorm (plain weight), then gate with z
        double sum_sq = 0;
        for (int j = 0; j < VD; j++) sum_sq += (double)out[j] * out[j];
        float scale = 1.0f / sqrtf((float)(sum_sq / VD) + c->eps);
        const float *z = s->z + h * VD, *weight = f32(&L->out_norm);
        for (int j = 0; j < VD; j++) {
            float gate = c->gate_sigmoid ? sigmoid(z[j]) : silu(z[j]);
            out[j] = out[j] * scale * weight[j] * gate;
        }
    }
}

static void gated_deltanet(Model *m, const Layer *L, int layer) {
    Config *c = &m->c;
    State *s = &m->s;
    int key_dim = c->lin_key_heads * c->lin_key_dim, value_dim = c->lin_value_heads * c->lin_value_dim;
    int conv_dim = 2 * key_dim + value_dim, K = c->lin_conv;
    quantize_to(0, s->x, c->dim);
    matvec(&L->in_qkv, 0, conv_dim, s->x, 0, s->qkv);
    matvec(&L->in_z, 0, value_dim, s->x, 0, s->z);
    matvec(&L->in_b, 0, c->lin_value_heads, s->x, 0, s->beta_gate);
    matvec(&L->in_a, 0, c->lin_value_heads, s->x, 0, s->beta_gate + c->lin_value_heads);
    run_matvecs();

    // causal depthwise conv over the last K inputs, then silu
    const float *w = f32(&L->conv);                       // (conv_dim, K)
    float *past = s->conv_state[layer];                   // (K - 1) rows of conv_dim, oldest first
    for (int ch = 0; ch < conv_dim; ch++) {
        float sum = w[ch * K + K - 1] * s->qkv[ch];
        for (int t = 0; t < K - 1; t++) sum += w[ch * K + t] * past[t * conv_dim + ch];
        s->conv_out[ch] = silu(sum);
    }
    memmove(past, past + conv_dim, (size_t)(K - 2) * conv_dim * sizeof(float));
    memcpy(past + (size_t)(K - 2) * conv_dim, s->qkv, conv_dim * sizeof(float));

    float *q = s->conv_out, *k = q + key_dim, *v = k + key_dim;
    int KD = c->lin_key_dim;
    for (int h = 0; h < c->lin_key_heads; h++) {
        float *qh = q + h * KD, *kh = k + h * KD;
        double qq = 0, kk = 0;
        for (int i = 0; i < KD; i++) { qq += (double)qh[i] * qh[i]; kk += (double)kh[i] * kh[i]; }
        float q_scale = 1.0f / sqrtf((float)qq + 1e-6f) / sqrtf((float)KD), k_scale = 1.0f / sqrtf((float)kk + 1e-6f);
        for (int i = 0; i < KD; i++) { qh[i] *= q_scale; kh[i] *= k_scale; }
    }
    delta_job.m = m; delta_job.L = L; delta_job.layer = layer;
    delta_job.q = q; delta_job.k = k; delta_job.v = v;
    parallel(delta_heads);

    quantize_to(1, s->attn_out, value_dim);
    matvec(&L->out_proj, 0, c->dim, s->attn_out, 1, s->y);
    run_matvecs();
}

// ----------------------------------------------------------------------------- full attention with an indexer
//
// Past tokens are grouped by index_group (4). Each complete group gets one compressed key.
// While there are at most index_budget / index_group groups, attention sees every token.
// After that, the indexer scores the groups against this token's index queries and attention
// sees only the best groups plus the current, incomplete group.

static struct { Model *m; int layer, n_selected; } attn_job;

static void attention_heads(int thread, int n_threads) {
    Model *m = attn_job.m;
    Config *c = &m->c;
    State *s = &m->s;
    int HD = c->head_dim, NH = c->n_heads, KVD = c->n_kv_heads * HD, n = attn_job.n_selected;
    int heads_per_kv = NH / c->n_kv_heads;
    float scale = 1.0f / sqrtf((float)HD);
    float *scores = s->scores + (size_t)thread * (s->context + 8);
    const float *keys = s->key_cache[attn_job.layer], *values = s->value_cache[attn_job.layer];
    for (int h = NH * thread / n_threads; h < NH * (thread + 1) / n_threads; h++) {
        const float *q = s->q + (size_t)h * 2 * HD, *gate = q + HD;
        int kv = h / heads_per_kv;
        float max = -1e30f;
        for (int i = 0; i < n; i++) {
            scores[i] = dot_f32(q, keys + (size_t)s->selected[i] * KVD + kv * HD, HD) * scale;
            if (scores[i] > max) max = scores[i];
        }
        float sum = 0;
        for (int i = 0; i < n; i++) { scores[i] = expf(scores[i] - max); sum += scores[i]; }
        float *out = s->attn_out + (size_t)h * HD;
        for (int j = 0; j < HD; j++) out[j] = 0;
        for (int i = 0; i < n; i++) {
            const float *v = values + (size_t)s->selected[i] * KVD + kv * HD;
            float a = scores[i] / sum;
            for (int j = 0; j < HD; j++) out[j] += a * v[j];
        }
        for (int j = 0; j < HD; j++) out[j] *= sigmoid(gate[j]);
    }
}

// the value of the k-th largest score (k counted from 0)
static float kth_largest(float *x, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        float pivot = x[(lo + hi) / 2];
        int a = lo, b = hi;
        while (a <= b) {
            while (x[a] > pivot) a++;
            while (x[b] < pivot) b--;
            if (a <= b) { float t = x[a]; x[a] = x[b]; x[b] = t; a++; b--; }
        }
        if (k <= b) hi = b; else if (k >= a) lo = a; else break;
    }
    return x[k];
}

static int select_tokens(Model *m, int layer, const float *index_q, int pos) {
    Config *c = &m->c;
    State *s = &m->s;
    int ID = c->index_dim, G = c->index_group, complete = (pos + 1) / G, budget = c->index_budget / G;
    int n = 0;
    if (complete <= budget) {
        for (int t = 0; t < complete * G; t++) s->selected[n++] = t;
    } else {
        for (int g = 0; g < complete; g++) {
            const float *key = s->group_keys[layer] + (size_t)g * ID;
            float score = 0;
            for (int h = 0; h < c->index_heads; h++) {
                float d = dot_f32(index_q + h * ID, key, ID);
                if (d > 0) score += d;
            }
            s->group_scores[g] = score / sqrtf((float)ID);
        }
        // keep the `budget` best groups; on equal scores the earlier group wins
        float *copy = s->group_scores + complete;
        memcpy(copy, s->group_scores, complete * sizeof(float));
        float threshold = kth_largest(copy, complete, budget - 1);
        int equal_left = budget;
        for (int g = 0; g < complete; g++) equal_left -= s->group_scores[g] > threshold;
        for (int g = 0; g < complete; g++) {
            float score = s->group_scores[g];
            if (score > threshold || (score == threshold && equal_left-- > 0))
                for (int r = 0; r < G; r++) s->selected[n++] = g * G + r;
        }
    }
    for (int t = complete * G; t <= pos; t++) s->selected[n++] = t;
    return n;
}

static void full_attention(Model *m, const Layer *L, int layer, int pos) {
    Config *c = &m->c;
    State *s = &m->s;
    int HD = c->head_dim, NH = c->n_heads, KVD = c->n_kv_heads * HD;
    int IH = c->index_heads, ID = c->index_dim, G = c->index_group;
    float *k = s->key_cache[layer] + (size_t)pos * KVD, *v = s->value_cache[layer] + (size_t)pos * KVD;
    quantize_to(0, s->x, c->dim);
    matvec(&L->wq, 0, NH * HD * 2, s->x, 0, s->q);              // per head: [query, output gate]
    matvec(&L->wk, 0, KVD, s->x, 0, k);
    matvec(&L->wv, 0, KVD, s->x, 0, v);
    matvec(&L->index_qk, 0, (IH + 1) * ID, s->x, 0, s->index_qk);   // IH index queries + 1 key
    run_matvecs();

    for (int h = 0; h < NH; h++) {
        float *q = s->q + (size_t)h * 2 * HD;
        rmsnorm(q, q, f32(&L->q_norm), HD, HD, c->eps);
        rope(q, pos, c->rotary_dim, c->rope_theta);
    }
    for (int h = 0; h < c->n_kv_heads; h++) {
        rmsnorm(k + h * HD, k + h * HD, f32(&L->k_norm), HD, HD, c->eps);
        rope(k + h * HD, pos, c->rotary_dim, c->rope_theta);
    }

    float *index_q = s->index_qk, *index_k = s->index_qk + IH * ID;
    for (int h = 0; h < IH; h++) {
        rmsnorm(index_q + h * ID, index_q + h * ID, f32(&L->index_q_norm), ID, ID, c->eps);
        rope(index_q + h * ID, pos, c->rotary_dim, c->rope_theta);
    }
    float *sum = s->group_sum[layer];
    if (pos % G == 0) memset(sum, 0, ID * sizeof(float));
    for (int i = 0; i < ID; i++) sum[i] += index_k[i];
    if ((pos + 1) % G == 0) {                                    // this token completes a group
        int g = pos / G;
        float *key = s->group_keys[layer] + (size_t)g * ID;
        for (int i = 0; i < ID; i++) key[i] = sum[i] / G;
        rmsnorm(key, key, f32(&L->index_k_norm), ID, ID, c->eps);
        rope(key, g * G, c->rotary_dim, c->rope_theta);
    }

    attn_job.m = m; attn_job.layer = layer;
    attn_job.n_selected = select_tokens(m, layer, index_q, pos);
    parallel(attention_heads);
    quantize_to(1, s->attn_out, NH * HD);
    matvec(&L->wo, 0, c->dim, s->attn_out, 1, s->y);
    run_matvecs();
}

// ----------------------------------------------------------------------------- mixture of experts
//
// A router scores all experts (softmax), the top_k run as SwiGLU MLPs, and their outputs are
// summed with the renormalized router weights. A shared expert, gated by a sigmoid, always runs.

static void mixture_of_experts(Model *m, const Layer *L) {
    Config *c = &m->c;
    State *s = &m->s;
    int D = c->dim, E = c->n_experts, K = c->top_k, MI = c->expert_dim, SI = c->shared_dim;
    float shared_gate;
    quantize_to(0, s->x, D);
    matvec(&L->router, 0, E, s->x, 0, s->router);
    matvec(&L->shared_gate_weight, 0, 1, s->x, 0, &shared_gate);
    matvec(&L->shared_gate, 0, SI, s->x, 0, s->shared);
    matvec(&L->shared_up, 0, SI, s->x, 0, s->shared + SI);
    run_matvecs();

    float max = -1e30f, sum = 0;
    for (int e = 0; e < E; e++) if (s->router[e] > max) max = s->router[e];
    for (int e = 0; e < E; e++) { s->router[e] = expf(s->router[e] - max); sum += s->router[e]; }
    int chosen[64];
    float weight[64], weight_sum = 0;
    for (int k = 0; k < K; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < k; j++) taken |= chosen[j] == e;
            if (!taken && (best < 0 || s->router[e] > s->router[best])) best = e;
        }
        chosen[k] = best;
        weight[k] = s->router[best] / sum;
        weight_sum += weight[k];
    }
    if (c->normalize_top_k) for (int k = 0; k < K; k++) weight[k] /= weight_sum;

    for (int k = 0; k < K; k++)   // gate and up rows of each expert: [gate (MI), up (MI)]
        matvec(&L->experts_gate_up, (int64_t)chosen[k] * 2 * MI, 2 * MI, s->x, 0, s->gate_up + (size_t)k * 2 * MI);
    run_matvecs();
    for (int k = 0; k < K; k++) {
        float *gu = s->gate_up + (size_t)k * 2 * MI, *hidden = s->hidden + (size_t)k * MI;
        for (int i = 0; i < MI; i++) hidden[i] = silu(gu[i]) * gu[MI + i];
        quantize_to(2 + k, hidden, MI);
        matvec(&L->experts_down, (int64_t)chosen[k] * D, D, hidden, 2 + k, s->expert_out + (size_t)k * D);
    }
    for (int i = 0; i < SI; i++) s->shared[i] = silu(s->shared[i]) * s->shared[SI + i];
    quantize_to(2 + K, s->shared, SI);
    matvec(&L->shared_down, 0, D, s->shared, 2 + K, s->expert_out + (size_t)K * D);
    run_matvecs();

    float shared_weight = sigmoid(shared_gate);
    for (int i = 0; i < D; i++) {
        float y = shared_weight * s->expert_out[(size_t)K * D + i];
        for (int k = 0; k < K; k++) y += weight[k] * s->expert_out[(size_t)k * D + i];
        s->y[i] = y;
    }
}

// ----------------------------------------------------------------------------- PLE: n-gram embeddings
//
// The current token and the 1 or 2 tokens before it are hashed into a large embedding table
// (heads_per_ngram hashes for 2-grams and for 3-grams). The concatenated embeddings give one
// value and, for each stream, a key; the key, matched against the stream, gates how much of the
// value is added. A dilated causal conv over past gated values adds local context.
// History before the start of the text, or before an end-of-text token, counts as eos.

static void add_ngram_embeddings(Model *m, int token) {
    Config *c = &m->c;
    State *s = &m->s;
    PLE *p = &m->ple;
    int D = c->dim, NS = c->n_streams, all = NS * D, N = c->ngram, per = c->heads_per_ngram;
    int head_dim = c->ple_dim / ((N - 1) * per), eos = c->eos;

    int64_t recent[8];                                    // recent[i] = token i steps back
    recent[0] = token;
    for (int back = 1; back < N; back++) {
        int crosses_eos = 0;
        for (int j = 1; j <= back; j++) crosses_eos |= s->history[j] == eos;
        recent[back] = crosses_eos ? eos : s->history[back];
    }
    const int64_t *mult = p->multipliers.data, *offset = p->head_offsets.data, *size = p->head_sizes.data;
    for (int n = 2; n <= N; n++) {
        uint64_t hash = (uint64_t)recent[0] * (uint64_t)mult[0];
        for (int i = 1; i < n; i++) hash ^= (uint64_t)recent[i] * (uint64_t)mult[i];
        for (int j = 0; j < per; j++) {
            int head = (n - 2) * per + j;
            int64_t row = (int64_t)(hash % (uint64_t)size[head]) + offset[head];
            dequantize_row(&p->table, row, s->ple_embedding + (size_t)head * head_dim);
        }
    }
    for (int back = N - 1; back >= 2; back--) s->history[back] = s->history[back - 1];
    s->history[1] = token;

    quantize_to(0, s->ple_embedding, c->ple_dim);
    matvec(&p->key, 0, all, s->ple_embedding, 0, s->ple_key);
    matvec(&p->value, 0, D, s->ple_embedding, 0, s->ple_value);
    run_matvecs();
    rmsnorm(s->ple_key, s->ple_key, f32(&p->key_norm), all, D, c->eps);
    rmsnorm(s->normed, s->streams, f32(&p->query_norm), all, D, c->eps);
    for (int h = 0; h < NS; h++) {
        float g = dot_f32(s->ple_key + h * D, s->normed + h * D, D) * (1.0f / sqrtf((float)D));
        g = (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
        float gate = sigmoid(g);
        for (int i = 0; i < D; i++) s->ple_gated[h * D + i] = gate * s->ple_value[i];
    }
    rmsnorm(s->ple_gated_normed, s->ple_gated, f32(&p->conv_norm), all, D, c->eps);

    // causal conv with kernel ple_conv and dilation N; the ring holds the last (K - 1) * N inputs
    int K = c->ple_conv, ring_len = (K - 1) * N;
    const float *w = f32(&p->conv);                       // (all, K)
    for (int ch = 0; ch < all; ch++) {
        float sum = w[ch * K + K - 1] * s->ple_gated_normed[ch];
        for (int t = 0; t < K - 1; t++) {
            int steps_back = (K - 1 - t) * N;
            int at = (s->ple_ring_pos - steps_back + ring_len) % ring_len;
            sum += w[ch * K + t] * s->ple_ring[(size_t)at * all + ch];
        }
        s->streams[ch] += s->ple_gated[ch] + silu(sum);
    }
    memcpy(s->ple_ring + (size_t)s->ple_ring_pos * all, s->ple_gated_normed, all * sizeof(float));
    s->ple_ring_pos = (s->ple_ring_pos + 1) % ring_len;
}

// ----------------------------------------------------------------------------- forward pass

static void reset_state(Model *m) {
    Config *c = &m->c;
    State *s = &m->s;
    int conv_dim = 2 * c->lin_key_heads * c->lin_key_dim + c->lin_value_heads * c->lin_value_dim;
    for (int l = 0; l < c->n_layers; l++) {
        if (m->layers[l].type != 'L') continue;
        memset(s->conv_state[l], 0, (size_t)(c->lin_conv - 1) * conv_dim * sizeof(float));
        memset(s->delta_state[l], 0, (size_t)c->lin_value_heads * c->lin_key_dim * c->lin_value_dim * sizeof(float));
    }
    for (int i = 0; i < 4; i++) s->history[i] = c->eos;
    if (c->ple_layer >= 0) {
        memset(s->ple_ring, 0, (size_t)(c->ple_conv - 1) * c->ngram * c->n_streams * c->dim * sizeof(float));
        s->ple_ring_pos = 0;
    }
}

static float *forward(Model *m, int token, int pos) {
    Config *c = &m->c;
    State *s = &m->s;
    if (pos == 0) reset_state(m);
    dequantize_row(&m->embed, token, s->y);
    for (int h = 0; h < c->n_streams; h++) memcpy(s->streams + (size_t)h * c->dim, s->y, c->dim * sizeof(float));
    for (int l = 0; l < c->n_layers; l++) {
        const Layer *L = &m->layers[l];
        if (l == c->ple_layer) add_ngram_embeddings(m, token);
        mix_streams(m, &L->attn_mixer, 1);
        if (L->type == 'L') gated_deltanet(m, L, l);
        else full_attention(m, L, l, pos);
        add_to_streams(m, s->y);
        mix_streams(m, &L->mlp_mixer, 1);
        mixture_of_experts(m, L);
        add_to_streams(m, s->y);
    }
    mix_streams(m, &m->final_mixer, 0);
    quantize_to(0, s->x, c->dim);
    matvec(&m->lm_head, 0, c->vocab_size, s->x, 0, s->logits);
    run_matvecs();
    return s->logits;
}

// ----------------------------------------------------------------------------- loading
//
// File layout (little-endian), see export.py:
//   u32 magic, u32 version, u64 index_offset, u64 index_length
//   index: u32 config_length, config text ("key value" lines), u32 n_tensors,
//          per tensor: u16 name_length, name, u8 dtype, u8 ndim, i64 shape[ndim],
//                      u64 data_offset, u64 scale_offset
//          u64 tokenizer_offset, u64 tokenizer_length

typedef struct { char name[160]; Tensor t; } NamedTensor;
static NamedTensor *tensors;
static int n_tensors;

static Tensor find(const char *format, int layer) {
    char name[160];
    snprintf(name, sizeof name, format, layer);
    for (int i = 0; i < n_tensors; i++) if (!strcmp(tensors[i].name, name)) return tensors[i].t;
    fprintf(stderr, "error: the model file has no tensor %s\n", name);
    exit(1);
}

static int config_int(const char *text, const char *key) {
    char pattern[64];
    snprintf(pattern, sizeof pattern, "\n%s ", key);
    const char *at = strstr(text, pattern);
    if (!at) { fprintf(stderr, "error: the model config has no %s\n", key); exit(1); }
    return atoi(at + strlen(pattern));
}

static float config_float(const char *text, const char *key, float fallback) {
    char pattern[64];
    snprintf(pattern, sizeof pattern, "\n%s ", key);
    const char *at = strstr(text, pattern);
    return at ? (float)atof(at + strlen(pattern)) : fallback;
}

static void read_config(Config *c, const char *text) {
    c->dim = config_int(text, "hidden");
    c->n_layers = config_int(text, "layers");
    c->vocab_size = config_int(text, "vocab");
    c->eos = config_int(text, "eos");
    c->n_heads = config_int(text, "heads");
    c->n_kv_heads = config_int(text, "kv_heads");
    c->head_dim = config_int(text, "head_dim");
    c->index_heads = config_int(text, "idx_heads");
    c->index_dim = config_int(text, "idx_dim");
    c->index_budget = config_int(text, "idx_budget");
    c->index_group = config_int(text, "idx_ratio");
    c->lin_key_heads = config_int(text, "lin_k_heads");
    c->lin_value_heads = config_int(text, "lin_v_heads");
    c->lin_key_dim = config_int(text, "lin_k_dim");
    c->lin_value_dim = config_int(text, "lin_v_dim");
    c->lin_conv = config_int(text, "lin_conv");
    c->gate_sigmoid = config_int(text, "gate_sigmoid");
    c->n_experts = config_int(text, "experts");
    c->top_k = config_int(text, "topk");
    c->expert_dim = config_int(text, "moe_inter");
    c->shared_dim = config_int(text, "shared_inter");
    c->normalize_top_k = config_int(text, "norm_topk");
    c->n_streams = config_int(text, "hc_count");
    c->mix_rank = config_int(text, "hc_lowrank");
    c->ngram = config_int(text, "ngram");
    c->heads_per_ngram = config_int(text, "ngram_heads_per");
    c->ple_dim = config_int(text, "ple_dim");
    c->ple_conv = config_int(text, "ple_conv");
    c->ple_layer = config_int(text, "ple_layer");
    c->rope_theta = config_float(text, "rope_theta", 1e7f);
    c->rotary_dim = (int)(c->head_dim * config_float(text, "rotary_factor", 0.25f));
    c->eps = config_float(text, "eps", 1e-6f);
    const char *types = strstr(text, "\nlayer_types ");
    if (!types || sscanf(types + 13, "%255s", c->layer_types) != 1) die("the model config has no layer_types");
    if (c->lin_value_dim > 512) die("linear attention value heads are too large");
    if (c->top_k + 3 > N_SLOTS || c->top_k > 64) die("too many experts per token");
}

static Mixer find_mixer(const char *prefix, int layer) {
    char f[160];
    Mixer mx = {0};
    snprintf(f, sizeof f, "%s.hc_norm.weight", prefix);                  mx.norm = find(f, layer);
    snprintf(f, sizeof f, "%s.input_mix_weight_down.weight", prefix);    mx.mix_down = find(f, layer);
    snprintf(f, sizeof f, "%s.input_mix_weight_up.weight", prefix);      mx.mix_up = find(f, layer);
    if (strstr(prefix, "layers.")) {
        snprintf(f, sizeof f, "%s.block_inject_weight.weight", prefix);  mx.inject = find(f, layer);
    }
    return mx;
}

static void find_weights(Model *m) {
    Config *c = &m->c;
    m->embed = find("embed_tokens.weight", 0);
    m->lm_head = find("lm_head.weight", 0);
    m->final_mixer = find_mixer("hyper_connection_mixer", 0);
    m->layers = calloc(c->n_layers, sizeof(Layer));
    for (int l = 0; l < c->n_layers; l++) {
        Layer *L = &m->layers[l];
        L->type = c->layer_types[l];
        L->attn_mixer = find_mixer("layers.%d.attn_hyper_connection", l);
        L->mlp_mixer = find_mixer("layers.%d.mlp_hyper_connection", l);
        if (L->type == 'L') {
            L->A_log    = find("layers.%d.linear_attn.A_log", l);
            L->conv     = find("layers.%d.linear_attn.conv1d.weight", l);
            L->dt_bias  = find("layers.%d.linear_attn.dt_bias", l);
            L->in_a     = find("layers.%d.linear_attn.in_proj_a.weight", l);
            L->in_b     = find("layers.%d.linear_attn.in_proj_b.weight", l);
            L->in_qkv   = find("layers.%d.linear_attn.in_proj_qkv.weight", l);
            L->in_z     = find("layers.%d.linear_attn.in_proj_z.weight", l);
            L->out_norm = find("layers.%d.linear_attn.norm.weight", l);
            L->out_proj = find("layers.%d.linear_attn.out_proj.weight", l);
        } else {
            L->wq           = find("layers.%d.self_attn.q_proj.weight", l);
            L->wk           = find("layers.%d.self_attn.k_proj.weight", l);
            L->wv           = find("layers.%d.self_attn.v_proj.weight", l);
            L->wo           = find("layers.%d.self_attn.o_proj.weight", l);
            L->q_norm       = find("layers.%d.self_attn.q_norm.weight", l);
            L->k_norm       = find("layers.%d.self_attn.k_norm.weight", l);
            L->index_qk     = find("layers.%d.self_attn.indexer.index_qk_proj.weight", l);
            L->index_q_norm = find("layers.%d.self_attn.indexer.q_layernorm.weight", l);
            L->index_k_norm = find("layers.%d.self_attn.indexer.k_layernorm.weight", l);
        }
        L->router             = find("layers.%d.mlp.gate.weight", l);
        L->experts_gate_up    = find("layers.%d.mlp.experts.gate_up_proj", l);
        L->experts_down       = find("layers.%d.mlp.experts.down_proj", l);
        L->shared_gate        = find("layers.%d.mlp.shared_expert.gate_proj.weight", l);
        L->shared_up          = find("layers.%d.mlp.shared_expert.up_proj.weight", l);
        L->shared_down        = find("layers.%d.mlp.shared_expert.down_proj.weight", l);
        L->shared_gate_weight = find("layers.%d.mlp.shared_expert_gate.weight", l);
    }
    if (c->ple_layer >= 0) {
        PLE *p = &m->ple;
        int l = c->ple_layer;
        p->conv         = find("layers.%d.ple.conv1d.weight", l);
        p->key          = find("layers.%d.ple.key_proj.weight", l);
        p->value        = find("layers.%d.ple.value_proj.weight", l);
        p->conv_norm    = find("layers.%d.ple.norm_conv.weight", l);
        p->key_norm     = find("layers.%d.ple.norm_key.weight", l);
        p->query_norm   = find("layers.%d.ple.norm_query.weight", l);
        p->multipliers  = find("layers.%d.ple.ple_embedding.layer_multipliers", l);
        p->head_offsets = find("layers.%d.ple.ple_embedding.ngram_heads_offsets", l);
        p->head_sizes   = find("layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", l);
        p->table        = find("layers.%d.ple.ple_embedding.ngram_embedding.weight", l);
    }
}

static void *zeros(size_t n) {
    void *p = calloc(n, sizeof(float));
    if (!p) die("out of memory (lower -c)");
    return p;
}

static void alloc_state(Model *m, int context) {
    Config *c = &m->c;
    State *s = &m->s;
    int D = c->dim, all = c->n_streams * D;
    int key_dim = c->lin_key_heads * c->lin_key_dim, value_dim = c->lin_value_heads * c->lin_value_dim;
    int conv_dim = 2 * key_dim + value_dim, attn_dim = c->n_heads * c->head_dim;
    s->context = context;
    s->streams = zeros(all); s->normed = zeros(all); s->x = zeros(D); s->y = zeros(D);
    s->mix_low = zeros(c->mix_rank); s->mix_gate = zeros(all); s->inject = zeros(c->n_streams);
    s->qkv = zeros(conv_dim); s->z = zeros(value_dim); s->beta_gate = zeros(2 * c->lin_value_heads);
    s->conv_out = zeros(conv_dim);
    s->attn_out = zeros(value_dim > attn_dim ? value_dim : attn_dim);
    s->q = zeros(2 * attn_dim); s->index_qk = zeros((c->index_heads + 1) * c->index_dim);
    s->scores = zeros((size_t)(context + 8) * MAX_THREADS);
    s->group_scores = zeros(2 * (context / c->index_group) + 16);
    s->selected = calloc((size_t)context + 64, sizeof(int));
    s->router = zeros(c->n_experts); s->gate_up = zeros((size_t)c->top_k * 2 * c->expert_dim);
    s->hidden = zeros((size_t)c->top_k * c->expert_dim); s->expert_out = zeros((size_t)(c->top_k + 1) * D);
    s->shared = zeros(2 * c->shared_dim); s->logits = zeros(c->vocab_size);
    s->conv_state = calloc(c->n_layers, sizeof(float *)); s->delta_state = calloc(c->n_layers, sizeof(float *));
    s->key_cache = calloc(c->n_layers, sizeof(float *)); s->value_cache = calloc(c->n_layers, sizeof(float *));
    s->group_keys = calloc(c->n_layers, sizeof(float *)); s->group_sum = calloc(c->n_layers, sizeof(float *));
    for (int l = 0; l < c->n_layers; l++) {
        if (m->layers[l].type == 'L') {
            s->conv_state[l] = zeros((size_t)(c->lin_conv - 1) * conv_dim);
            s->delta_state[l] = zeros((size_t)c->lin_value_heads * c->lin_key_dim * c->lin_value_dim);
        } else {
            size_t kv = (size_t)context * c->n_kv_heads * c->head_dim;
            s->key_cache[l] = zeros(kv); s->value_cache[l] = zeros(kv);
            s->group_keys[l] = zeros((size_t)(context / c->index_group + 1) * c->index_dim);
            s->group_sum[l] = zeros(c->index_dim);
        }
    }
    if (c->ple_layer >= 0) {
        s->ple_embedding = zeros(c->ple_dim); s->ple_key = zeros(all); s->ple_value = zeros(D);
        s->ple_gated = zeros(all); s->ple_gated_normed = zeros(all);
        s->ple_ring = zeros((size_t)(c->ple_conv - 1) * c->ngram * all);
    }
    int largest = c->vocab_size;
    int sizes[] = { all, conv_dim, 2 * attn_dim, c->ple_dim };
    for (int i = 0; i < 4; i++) if (sizes[i] > largest) largest = sizes[i];
    for (int i = 0; i < N_SLOTS; i++) {
        slot[i].values = calloc(largest, 1);
        slot[i].scales = zeros(largest / GROUP + 1);
    }
    reset_state(m);
}

static uint64_t read_u64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t read_u32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static uint16_t read_u16(const uint8_t **p) { uint16_t v; memcpy(&v, *p, 2); *p += 2; return v; }

// returns a pointer to the tokenizer
static const uint8_t *load_model(Model *m, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    const uint8_t *file = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (file == MAP_FAILED) die("mmap failed");
    uint32_t magic;
    memcpy(&magic, file, 4);
    if (magic != FILE_MAGIC) die("not a .q4 file");

    const uint8_t *p = file + 8;
    p = file + read_u64(&p);
    uint32_t config_length = read_u32(&p);
    char *config = malloc(config_length + 2);
    config[0] = '\n';
    memcpy(config + 1, p, config_length);
    config[config_length + 1] = 0;
    p += config_length;
    read_config(&m->c, config);
    free(config);

    n_tensors = (int)read_u32(&p);
    tensors = calloc(n_tensors, sizeof(NamedTensor));
    for (int i = 0; i < n_tensors; i++) {
        int name_length = read_u16(&p);
        if (name_length >= (int)sizeof tensors[i].name) die("tensor name is too long");
        memcpy(tensors[i].name, p, name_length);
        p += name_length;
        Tensor *t = &tensors[i].t;
        t->dtype = p[0];
        int ndim = p[1];
        p += 2;
        t->rows = 1;
        t->cols = 1;
        for (int d = 0; d < ndim; d++) {
            int64_t size = (int64_t)read_u64(&p);
            if (d + 1 < ndim) t->rows *= size; else t->cols = size;
        }
        uint64_t data_offset = read_u64(&p), scale_offset = read_u64(&p);
        t->data = file + data_offset;
        t->scales = scale_offset ? (const uint16_t *)(file + scale_offset) : NULL;

        // start reading everything except the 22 GB n-gram table, which is read row by row
        if (!strstr(tensors[i].name, "ngram_embedding")) {
            size_t page = (size_t)getpagesize();
            uintptr_t start = (uintptr_t)t->data & ~(page - 1);
            size_t bytes = (size_t)(t->rows * t->cols) * (t->dtype == Q8 ? 1 : t->dtype == I64 ? 8 : 4);
            madvise((void *)start, bytes + ((uintptr_t)t->data - start), MADV_WILLNEED);
        }
    }
    find_weights(m);
    return file + read_u64(&p);
}

// ----------------------------------------------------------------------------- tokenizer
//
// Byte-level BPE, as in ../qwen3. Qwen4 adds two things: a chunk that is already a whole
// token is used as is (ignore_merges), and the special tokens start at an id stored in the file.

typedef struct { const char *bytes; int len; } Piece;
typedef struct { uint64_t pair; int rank; } Merge;

typedef struct {
    Piece *pieces;
    int vocab_size;
    int *by_bytes;
    Merge *merges;
    int n_merges;
    int first_special, ignore_merges;
    int im_end, end_of_text;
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
    read_i32(&p);                                         // bos (unused)
    t->im_end = read_i32(&p);
    t->first_special = read_i32(&p);
    t->ignore_merges = read_i32(&p);
    t->end_of_text = read_i32(&p);
}

static int bpe(const Tokenizer *t, const char *text, int len, int *out) {
    if (t->ignore_merges) {
        int whole = token_id(t, text, len);
        if (whole >= 0 && whole < t->first_special) { out[0] = whole; return 1; }
    }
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

// Pre-tokenizer: a hand-written version of Qwen's split regex
//   's|'t|'re|'ve|'m|'ll|'d | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// Bytes >= 0x80 (any non-ASCII UTF-8) count as letters.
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

// returns the number of tokens, or -1 if they do not fit in max_tokens
static int encode(const Tokenizer *t, const char *text, int *out, int max_tokens) {
    int n = 0, len = (int)strlen(text), i = 0, special_len;
    while (i < len) {
        int id = special_token_at(t, text + i, len - i, &special_len);
        if (id >= 0) {
            if (n == max_tokens) return -1;
            out[n++] = id;
            i += special_len;
            continue;
        }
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

// ----------------------------------------------------------------------------- generation

typedef struct {
    float temperature;
    int max_reply_tokens;
    int show_stats;
    const char *effort;            // xhigh, high, low or off
} Options;

static int sample(float *logits, int n, float temperature) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    if (temperature == 0.0f) return best;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { logits[i] = expf((logits[i] - logits[best]) / temperature); sum += logits[i]; }
    float r = sum * (float)rand() / ((float)RAND_MAX + 1.0f), cumulative = 0.0f;
    for (int i = 0; i < n; i++) {
        cumulative += logits[i];
        if (r < cumulative) return i;
    }
    return n - 1;
}

// Feed text into the model starting at *pos, then print the reply until an end token.
// Returns 0 if the text does not fit in the context.
static int generate(Model *m, const Tokenizer *t, int *pos, const char *text, const Options *o) {
    int context = m->s.context;
    int *tokens = malloc(context * sizeof(int));
    int n_prompt = encode(t, text, tokens, context - *pos - 1);
    if (n_prompt <= 0) { free(tokens); return 0; }

    double start = now();
    float *logits = NULL;
    for (int i = 0; i < n_prompt; i++) logits = forward(m, tokens[i], (*pos)++);
    double prompt_done = now();

    int n_reply = 0;
    while (n_reply < o->max_reply_tokens && *pos < context) {
        int token = sample(logits, m->c.vocab_size, o->temperature);
        if (token == t->im_end || token == t->end_of_text) break;
        fwrite(t->pieces[token].bytes, 1, t->pieces[token].len, stdout);
        fflush(stdout);
        n_reply++;
        logits = forward(m, token, (*pos)++);
    }
    if (o->show_stats) {
        double end = now();
        fprintf(stderr, "\n[prompt: %d tokens, %.1f tok/s | reply: %d tokens, %.1f tok/s]",
                n_prompt, n_prompt / (prompt_done - start), n_reply, n_reply / (end - prompt_done));
    }
    free(tokens);
    return 1;
}

// The reasoning effort goes in its own system turn. Every assistant turn opens a <think> block;
// with effort "off" it is closed at once.
static void format_turn(char *out, size_t size, int first, const char *message, const Options *o) {
    char system[256] = "";
    if (first)
        snprintf(system, sizeof system,
                 "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n"
                 "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n", o->effort);
    snprintf(out, size, "%s<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
             system, message, strcmp(o->effort, "off") ? "<think>" : "<think></think>");
}

static void chat(Model *m, const Tokenizer *t, const Options *o) {
    char line[16384], turn[16384 + 512];
    int pos = 0;
    printf("Chat ready. Ctrl+D to quit.\n\n");
    for (;;) {
        printf("You: ");
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        line[strcspn(line, "\n")] = 0;
        if (!line[0]) continue;

        format_turn(turn, sizeof turn, pos == 0, line, o);
        printf("Assistant: ");
        if (!generate(m, t, &pos, turn, o)) {
            printf("[context is full, starting a new conversation]\n");
            pos = 0;
            format_turn(turn, sizeof turn, 1, line, o);
            if (!generate(m, t, &pos, turn, o)) printf("[message is too long for the context; raise -c]");
        }
        int end_turn[2] = { t->im_end, token_id(t, "\n", 1) };
        for (int i = 0; i < 2 && pos < m->s.context; i++) forward(m, end_turn[i], pos++);
        printf("\n\n");
    }
}

// ----------------------------------------------------------------------------- main

static void usage(const char *program) {
    fprintf(stderr,
        "usage: %s <model.q4> [options] [\"prompt\"]\n"
        "  without a prompt, start a chat\n"
        "  -n <tokens>    longest reply (default 4096)\n"
        "  -t <temp>      sampling temperature, 0 = always the most likely token (default 0.7)\n"
        "  -c <tokens>    context length, including the chat history (default 8192)\n"
        "  --effort <e>   reasoning effort: xhigh, high (default), low, off\n"
        "  --raw          continue the prompt as plain text instead of answering it\n"
        "  --stats        print the speed after each reply\n"
        "  THREADS=<n>    environment variable: number of threads\n", program);
    exit(1);
}

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] == '-') usage(argv[0]);
    Options o = { .temperature = 0.7f, .max_reply_tokens = 4096, .effort = "high" };
    const char *prompt = NULL;
    int context = 8192, raw = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) o.max_reply_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) o.temperature = atof(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) context = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) o.effort = argv[++i];
        else if (!strcmp(argv[i], "--raw")) raw = 1;
        else if (!strcmp(argv[i], "--stats")) o.show_stats = 1;
        else if (argv[i][0] == '-') usage(argv[0]);
        else prompt = argv[i];
    }
    if (strcmp(o.effort, "xhigh") && strcmp(o.effort, "high") && strcmp(o.effort, "low") && strcmp(o.effort, "off"))
        die("--effort must be xhigh, high, low or off");
    srand((unsigned)time(NULL));
    start_threads(getenv("THREADS") ? atoi(getenv("THREADS")) : performance_core_count());

    static Model model;
    static Tokenizer tokenizer;
    load_tokenizer(&tokenizer, load_model(&model, argv[1]));
    alloc_state(&model, context);
    Config *c = &model.c;
    int n_linear = 0;
    for (int l = 0; l < c->n_layers; l++) n_linear += c->layer_types[l] == 'L';
    fprintf(stderr, "qwen4: %d layers (%d Gated DeltaNet), dim %d, %d experts (top %d), %d streams, "
                    "%d threads, context %d\n",
            c->n_layers, n_linear, c->dim, c->n_experts, c->top_k, c->n_streams, pool.n, context);

    if (!prompt) {
        chat(&model, &tokenizer, &o);
        return 0;
    }
    char *text = malloc(strlen(prompt) + 512);
    if (raw) {
        strcpy(text, prompt);
        printf("%s", prompt);
    } else {
        format_turn(text, strlen(prompt) + 512, 1, prompt, &o);
    }
    int pos = 0;
    if (!generate(&model, &tokenizer, &pos, text, &o)) die("prompt is too long for the context; raise -c");
    printf("\n");
    return 0;
}
