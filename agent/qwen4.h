// qwen4.h -- Qwen4 MoE (Qwen4-35B-A3B family) forward pass for qwen.c
//
// Included by qwen.c after the thread pool and math helpers. Model files come
// from export_qwen4.py (".q4": int8 weights with f16 scales per 32 values,
// small tensors in float32, memory-mapped).
//
// Per token, per layer:
//   residual state H = hc_count (4) parallel streams of hidden_size
//   [layer ple_layer] H += PLE(H, hashed 2/3-gram embeddings)
//   x = mix(H) -> linear attention (Gated DeltaNet) or indexed full attention -> inject into H
//   x = mix(H) -> MoE (top-k of N experts + gated shared expert)          -> inject into H
// logits = lm_head(mix(H))
//
// The full-attention layers use the QSA indexer: past tokens are grouped by 4,
// each group gets a compressed key, and once there are more than
// budget/4 complete groups only the top-scoring groups (plus the current
// partial group) are attended to.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define Q4_GROUP 32
enum { QT_F32 = 0, QT_Q8 = 1, QT_I64 = 2 };

typedef struct {
    int dtype, ndim;
    int64_t shape[4];
    const void *data;           // float* / int8_t* / int64_t*
    const uint16_t *scales;     // Q8 only: f16, one per 32 values
    int64_t rows, cols;         // 2-D view: rows = prod(shape[:-1])
} QT;

typedef struct {
    QT hc_norm, mix_down, mix_up, inject;
} Q4HC;

typedef struct {
    char type;                  // 'L' linear attention, 'F' full (indexed) attention
    Q4HC ahc, mhc;
    // linear attention
    QT A_log, conv, dt_bias, in_a, in_b, in_qkv, in_z, lnorm, out_proj;
    // full attention
    QT wq, wk, wv, wo, q_norm, k_norm, idx_qk, idx_qn, idx_kn;
    // moe
    QT router, gate_up, down, sh_gate, sh_up, sh_down, sh_gate_w;
} Q4Layer;

typedef struct {
    int D, NL, NH, NKV, HDIM, VOCAB, E, TOPK, MI, SI, norm_topk;
    int LKH, LVH, LKD, LVD, LCONV;
    int HC, LR;
    int IH, IDIM, IBUDGET, IRATIO;
    int NGRAM, NG_PER, PLE_DIM, PLE_CONV, PLE_LAYER;
    int EOS, gate_sigmoid;
    float theta, rot_factor, eps;
    char layer_types[256];
    int ROT;                    // rotary dims per head
    int seq_len;
    // weights
    QT embed, lm_head;
    Q4HC final_hc;
    Q4Layer *L;
    // PLE
    QT p_conv, p_key, p_val, p_nconv, p_nkey, p_nquery, p_mult, p_off, p_vs, p_table;
    // mmap
    void *map; size_t map_len;
} Q4Model;

typedef struct {
    float *H, *hn, *mixed, *lr, *u, *inj, *y;
    float *qkv, *z, *ab, *conv_out, *o;          // linear attn scratch
    float *q, *kv, *iqk, *att, *gsc;              // full attn scratch
    int   *sel;
    float *router, *gu, *eh, *eo, *sh;            // moe scratch
    float *logits;
    // per-layer state
    float **conv_state;      // [NL] -> (LCONV-1) * conv_dim
    float **S;               // [NL] -> LVH * LKD * LVD
    float **kcache, **vcache;// [NL] -> seq * NKV * HDIM
    float **ikc;             // [NL] -> (seq/ratio+1) * IDIM compressed indexer keys
    float **iksum;           // [NL] -> IDIM running sum of the current group
    // PLE
    int   hist[4];
    float *ple_emb, *ple_key, *ple_val, *ple_gv, *ple_gvn, *ple_ring;  // ring: (PLE_CONV-1)*ngram rows of HC*D
    int   ple_ring_pos;
    // activation quantization buffers
    int8_t *xq; float *xs;
} Q4State;

static Q4Model g_q4m;
static Q4State g_q4s;
static int     g_q4 = 0;    // 1 when the loaded model is a Qwen4 .q4 file

// ---------------------------------------------------------------------------
// f16 helper (hardware convert on arm64)
// ---------------------------------------------------------------------------
static inline float h2f(uint16_t h) {
#if defined(__aarch64__)
    __fp16 v; memcpy(&v, &h, 2); return (float)v;
#else
    return f16_to_f32(h);
#endif
}

// ---------------------------------------------------------------------------
// Activation quantization: x (n floats) -> int8 groups of 32 + f32 scale
// ---------------------------------------------------------------------------
static void q4_quant_x(const float *x, int n, int8_t *q, float *s) {
    for (int g = 0; g < n / Q4_GROUP; g++) {
        const float *xg = x + g * Q4_GROUP;
        float amax = 0.0f;
        for (int i = 0; i < Q4_GROUP; i++) { float a = fabsf(xg[i]); if (a > amax) amax = a; }
        float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
        s[g] = d;
        for (int i = 0; i < Q4_GROUP; i++) q[g * Q4_GROUP + i] = (int8_t)lrintf(xg[i] * id);
    }
}

static inline float q8_dot(const int8_t *w, const uint16_t *ws, const int8_t *xq, const float *xs, int ng) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int g = 0;
    for (; g + 1 < ng; g += 2) {
        const int8_t *w0 = w + g * 32, *x0 = xq + g * 32;
        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0), vld1q_s8(x0));
        s0 = vdotq_s32(s0, vld1q_s8(w0 + 16), vld1q_s8(x0 + 16));
        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0 + 32), vld1q_s8(x0 + 32));
        s1 = vdotq_s32(s1, vld1q_s8(w0 + 48), vld1q_s8(x0 + 48));
        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(s0), xs[g] * h2f(ws[g]));
        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(s1), xs[g + 1] * h2f(ws[g + 1]));
    }
    float r = vaddvq_f32(vaddq_f32(a0, a1));
    for (; g < ng; g++) {
        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + g * 32), vld1q_s8(xq + g * 32));
        s0 = vdotq_s32(s0, vld1q_s8(w + g * 32 + 16), vld1q_s8(xq + g * 32 + 16));
        r += (float)vaddvq_s32(s0) * xs[g] * h2f(ws[g]);
    }
    return r;
#elif defined(__x86_64__) && defined(__AVX512VNNI__)
    // AVX-512-VNNI: 2 groups (64 int8) per iteration.
    // dpbusd needs u8 * s8; our weights are s8, so offset by +128 (xor 0x80 on
    // the byte) and correct with -128 * sum(x):  w·x = (w+128)·x - 128·sum(x).
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i flip = _mm512_set1_epi8((char)0x80);
    float r = 0.0f;
    int g = 0;
    for (; g + 1 < ng; g += 2) {
        __m512i wv = _mm512_loadu_si512((const void *)(w  + g * 32));
        __m512i xv = _mm512_loadu_si512((const void *)(xq + g * 32));
        __m512i wu = _mm512_xor_si512(wv, flip);                          // w + 128 (unsigned)
        __m512i d  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv); // sum (w+128)*x per lane
        __m512i sx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), ones, xv); // sum x per lane
        d = _mm512_sub_epi32(d, _mm512_slli_epi32(sx, 7));               // - 128*sum x
        // lanes 0..7 -> group g, lanes 8..15 -> group g+1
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
#else
    float r = 0.0f;
    for (int g = 0; g < ng; g++) {
        int s = 0;
        for (int i = 0; i < 32; i++) s += (int)w[g * 32 + i] * (int)xq[g * 32 + i];
        r += (float)s * xs[g] * h2f(ws[g]);
    }
    return r;
#endif
}

static inline float f32_dot(const float *w, const float *x, int n) {
    float r = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    r = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < n; i++) r += w[i] * x[i];
#else
    for (int i = 0; i < n; i++) r += w[i] * x[i];
#endif
    return r;
}

static void qt_row(const QT *t, int64_t row, float *out) {   // dequantize one row
    int64_t c = t->cols;
    if (t->dtype == QT_F32) { memcpy(out, (const float *)t->data + row * c, c * sizeof(float)); return; }
    const int8_t *w = (const int8_t *)t->data + row * c;
    const uint16_t *s = t->scales + row * c / Q4_GROUP;
    for (int64_t i = 0; i < c; i++) out[i] = (float)w[i] * h2f(s[i / Q4_GROUP]);
}

// ---------------------------------------------------------------------------
// Batched mat-vec jobs: several (W rows, x, out) blocks split across threads
// ---------------------------------------------------------------------------
typedef struct {
    const QT *W; int64_t row0; int rows;
    const float *x;               // float input (F32 weights)
    const int8_t *xq; const float *xs;   // quantized input (Q8 weights)
    float *out;
} QJob;

#define Q4_MAXJOBS 64
static QJob g_qj[Q4_MAXJOBS];
static int  g_nqj = 0, g_qj_total = 0;
static int  g_qj_start[Q4_MAXJOBS + 1];

static void qjob_rows(int r0, int r1) {
    int j = 0;
    while (j < g_nqj && g_qj_start[j + 1] <= r0) j++;
    for (int r = r0; r < r1; r++) {
        while (g_qj_start[j + 1] <= r) j++;
        QJob *b = &g_qj[j];
        int64_t row = b->row0 + (r - g_qj_start[j]);
        int64_t n = b->W->cols;
        float v;
        if (b->W->dtype == QT_Q8)
            v = q8_dot((const int8_t *)b->W->data + row * n, b->W->scales + row * n / Q4_GROUP,
                       b->xq, b->xs, (int)(n / Q4_GROUP));
        else
            v = f32_dot((const float *)b->W->data + row * n, b->x, (int)n);
        b->out[r - g_qj_start[j]] = v;
    }
}

static void qjob_part(int t) {
    int nt = g_nthreads, tot = g_qj_total;
    int r0 = (int)((long)tot * t / nt), r1 = (int)((long)tot * (t + 1) / nt);
    if (r1 > r0) qjob_rows(r0, r1);
}

static void qjobs_run(void) {
    g_qj_start[0] = 0;
    for (int j = 0; j < g_nqj; j++) g_qj_start[j + 1] = g_qj_start[j] + g_qj[j].rows;
    g_qj_total = g_qj_start[g_nqj];
    if (g_nthreads == 1 || g_qj_total < 64) qjob_rows(0, g_qj_total);
    else run_parallel(qjob_part);
    g_nqj = 0;
}

// queue y = W[row0 : row0+rows] @ x ; xq/xs must hold x quantized when W is Q8
static void qjob_add(const QT *W, int64_t row0, int rows, const float *x,
                     const int8_t *xq, const float *xs, float *out) {
    if (g_nqj == Q4_MAXJOBS) qjobs_run();
    QJob *b = &g_qj[g_nqj++];
    b->W = W; b->row0 = row0; b->rows = rows; b->x = x; b->xq = xq; b->xs = xs; b->out = out;
}

// quantized-activation slots: each slot holds one input vector for a batch of jobs
#define Q4_XSLOTS 24
static int8_t *g_xq[Q4_XSLOTS];
static float  *g_xs[Q4_XSLOTS];

static void q4_qx(int slot, const float *x, int n) { q4_quant_x(x, n, g_xq[slot], g_xs[slot]); }
static void qmv(const QT *W, int64_t row0, int rows, const float *x, int slot, float *out) {
    qjob_add(W, row0, rows, x, g_xq[slot], g_xs[slot], out);
}

// ---------------------------------------------------------------------------
// Small math helpers
// ---------------------------------------------------------------------------
static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float q4_silu(float x) { return x / (1.0f + expf(-x)); }
static inline float q4_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// y = rmsnorm(x) * (1 + w), applied independently to each group of size g
static void q4_rms1p(float *y, const float *x, const float *w, int n, int g, float eps) {
    for (int o = 0; o < n; o += g) {
        double ss = 0; for (int i = 0; i < g; i++) ss += (double)x[o + i] * x[o + i];
        float r = 1.0f / sqrtf((float)(ss / g) + eps);
        for (int i = 0; i < g; i++) y[o + i] = x[o + i] * r * (1.0f + w[o + i]);
    }
}

static void q4_rope(float *v, int pos, int rot, float theta) {
    int half = rot / 2;
    for (int i = 0; i < half; i++) {
        double f = (double)pos / pow((double)theta, (double)(2 * i) / rot);
        float c = (float)cos(f), s = (float)sin(f);
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

// ---------------------------------------------------------------------------
// Hyper-connection mixer: H (HC x D) -> mixed (D) [+ inject weights (HC)]
// ---------------------------------------------------------------------------
static void q4_hc_mix(Q4Model *m, Q4State *s, Q4HC *hc, int want_inject) {
    int D = m->D, HC = m->HC, HCD = HC * D, LR = m->LR;
    q4_rms1p(s->hn, s->H, (const float *)hc->hc_norm.data, HCD, D, m->eps);
    q4_qx(0, s->hn, HCD);
    qmv(&hc->mix_down, 0, LR, s->hn, 0, s->lr);
    if (want_inject) qmv(&hc->inject, 0, HC, s->hn, 0, s->inj);
    qjobs_run();
    for (int i = 0; i < LR; i++) s->lr[i] = q4_silu(s->lr[i] / HC);
    q4_qx(1, s->lr, LR);
    qmv(&hc->mix_up, 0, HCD, s->lr, 1, s->u);
    qjobs_run();
    for (int i = 0; i < D; i++) {
        float acc = 0;
        for (int h = 0; h < HC; h++) acc += q4_sigmoid(s->u[h * D + i]) * s->hn[h * D + i];
        s->mixed[i] = acc / HC;
    }
    if (want_inject) for (int h = 0; h < HC; h++) s->inj[h] = 2.0f * q4_sigmoid(s->inj[h] / HC);
}

static void q4_inject(Q4Model *m, Q4State *s, const float *y) {
    int D = m->D;
    for (int h = 0; h < m->HC; h++) {
        float w = s->inj[h]; float *Hh = s->H + (size_t)h * D;
        for (int i = 0; i < D; i++) Hh[i] += w * y[i];
    }
}

static struct { Q4Model *m; Q4State *s; Q4Layer *L; int l; const float *q, *k, *v; } g_lin;
static void q4_lin_part(int t) {
    Q4Model *m = g_lin.m; Q4State *s = g_lin.s; Q4Layer *L = g_lin.L; int l = g_lin.l;
    const float *q = g_lin.q, *k = g_lin.k, *v = g_lin.v;
    int KH = m->LKH, VH = m->LVH, KD = m->LKD, VD = m->LVD;
    const float *A_log = (const float *)L->A_log.data, *dtb = (const float *)L->dt_bias.data;
    const float *nw = (const float *)L->lnorm.data;
    int rep = VH / KH;
    int h0 = VH * t / g_nthreads, h1 = VH * (t + 1) / g_nthreads;
    for (int h = h0; h < h1; h++) {
        float beta = q4_sigmoid(s->ab[h]);
        float g = -expf(A_log[h]) * q4_softplus(s->ab[VH + h] + dtb[h]);
        float decay = expf(g);
        const float *qh = q + (h / rep) * KD, *kh = k + (h / rep) * KD;
        const float *vh = v + h * VD;
        float *S = s->S[l] + (size_t)h * KD * VD;     // S[i][j], i over key dim
        float *o = s->o + h * VD;
        float mem[512];
        for (int j = 0; j < VD; j++) mem[j] = 0.0f;
        for (int i = 0; i < KD; i++) {
            float *Si = S + (size_t)i * VD, ki = kh[i];
            for (int j = 0; j < VD; j++) { Si[j] *= decay; mem[j] += Si[j] * ki; }
        }
        for (int j = 0; j < VD; j++) { mem[j] = (vh[j] - mem[j]) * beta; o[j] = 0.0f; }
        for (int i = 0; i < KD; i++) {
            float *Si = S + (size_t)i * VD, ki = kh[i], qi = qh[i];
            for (int j = 0; j < VD; j++) { Si[j] += ki * mem[j]; o[j] += Si[j] * qi; }
        }
        // gated rmsnorm (plain weight) * act(z)
        double ss = 0; for (int j = 0; j < VD; j++) ss += (double)o[j] * o[j];
        float r = 1.0f / sqrtf((float)(ss / VD) + m->eps);
        const float *zh = s->z + h * VD;
        for (int j = 0; j < VD; j++) {
            float gz = m->gate_sigmoid ? q4_sigmoid(zh[j]) : q4_silu(zh[j]);
            o[j] = o[j] * r * nw[j] * gz;
        }
    }
}

// ---------------------------------------------------------------------------
// Linear attention: Gated DeltaNet, one token
// ---------------------------------------------------------------------------
static void q4_linear_attn(Q4Model *m, Q4State *s, Q4Layer *L, int l, const float *x, float *out) {
    int KH = m->LKH, VH = m->LVH, KD = m->LKD, VD = m->LVD, K = m->LCONV;
    int key_dim = KH * KD, val_dim = VH * VD, cdim = 2 * key_dim + val_dim;
    q4_qx(0, x, m->D);
    qmv(&L->in_qkv, 0, cdim, x, 0, s->qkv);
    qmv(&L->in_z, 0, val_dim, x, 0, s->z);
    qmv(&L->in_b, 0, VH, x, 0, s->ab);
    qmv(&L->in_a, 0, VH, x, 0, s->ab + VH);
    qjobs_run();

    // causal depthwise conv over the last K inputs, then silu
    const float *cw = (const float *)L->conv.data;   // (cdim, K)
    float *st = s->conv_state[l];                    // (K-1) rows of cdim, oldest first
    for (int c = 0; c < cdim; c++) {
        float acc = cw[c * K + (K - 1)] * s->qkv[c];
        for (int k = 0; k < K - 1; k++) acc += cw[c * K + k] * st[k * cdim + c];
        s->conv_out[c] = q4_silu(acc);
    }
    memmove(st, st + cdim, (size_t)(K - 2) * cdim * sizeof(float));
    memcpy(st + (size_t)(K - 2) * cdim, s->qkv, cdim * sizeof(float));

    float *q = s->conv_out, *k = s->conv_out + key_dim, *v = s->conv_out + 2 * key_dim;
    for (int h = 0; h < KH; h++) {
        float *qh = q + h * KD, *kh = k + h * KD;
        double sq = 0, sk = 0;
        for (int i = 0; i < KD; i++) { sq += (double)qh[i] * qh[i]; sk += (double)kh[i] * kh[i]; }
        float rq = 1.0f / sqrtf((float)sq + 1e-6f) / sqrtf((float)KD), rk = 1.0f / sqrtf((float)sk + 1e-6f);
        for (int i = 0; i < KD; i++) { qh[i] *= rq; kh[i] *= rk; }
    }
    g_lin.m = m; g_lin.s = s; g_lin.L = L; g_lin.l = l; g_lin.q = q; g_lin.k = k; g_lin.v = v;
    run_parallel(q4_lin_part);
    q4_qx(1, s->o, val_dim);
    qmv(&L->out_proj, 0, m->D, s->o, 1, out);
    qjobs_run();
}

static struct { Q4Model *m; Q4State *s; int l, nsel; } g_att;
static void q4_att_part(int t) {
    Q4Model *m = g_att.m; Q4State *s = g_att.s; int l = g_att.l, nsel = g_att.nsel;
    int NH = m->NH, NKV = m->NKV, HD = m->HDIM, KVD = NKV * HD;
    int rep = NH / NKV;
    float scale = 1.0f / sqrtf((float)HD);
    int h0 = NH * t / g_nthreads, h1 = NH * (t + 1) / g_nthreads;
    float *att = s->att + (size_t)t * (m->seq_len + 8);
    for (int h = h0; h < h1; h++) {
        const float *qh = s->q + (size_t)h * 2 * HD, *gate = qh + HD;
        int kvh = h / rep;
        float mx = -1e30f;
        for (int i = 0; i < nsel; i++) {
            const float *kt = s->kcache[l] + (size_t)s->sel[i] * KVD + kvh * HD;
            float a = f32_dot(qh, kt, HD) * scale;
            att[i] = a; if (a > mx) mx = a;
        }
        float den = 0;
        for (int i = 0; i < nsel; i++) { att[i] = expf(att[i] - mx); den += att[i]; }
        float *oh = s->o + (size_t)h * HD;
        for (int j = 0; j < HD; j++) oh[j] = 0;
        for (int i = 0; i < nsel; i++) {
            const float *vt = s->vcache[l] + (size_t)s->sel[i] * KVD + kvh * HD;
            float a = att[i] / den;
            for (int j = 0; j < HD; j++) oh[j] += a * vt[j];
        }
        for (int j = 0; j < HD; j++) oh[j] *= q4_sigmoid(gate[j]);
    }
}

// ---------------------------------------------------------------------------
// Full attention with QSA indexer, one token
// ---------------------------------------------------------------------------
static void q4_full_attn(Q4Model *m, Q4State *s, Q4Layer *L, int l, const float *x, int pos, float *out) {
    int NH = m->NH, NKV = m->NKV, HD = m->HDIM, IH = m->IH, ID = m->IDIM, R = m->IRATIO;
    int KVD = NKV * HD;
    float *kc = s->kcache[l] + (size_t)pos * KVD, *vc = s->vcache[l] + (size_t)pos * KVD;
    q4_qx(0, x, m->D);
    qmv(&L->wq, 0, NH * HD * 2, x, 0, s->q);
    qmv(&L->wk, 0, KVD, x, 0, kc);
    qmv(&L->wv, 0, KVD, x, 0, vc);
    qmv(&L->idx_qk, 0, (IH + 1) * ID, x, 0, s->iqk);
    qjobs_run();

    const float *qn = (const float *)L->q_norm.data, *kn = (const float *)L->k_norm.data;
    for (int h = 0; h < NH; h++) {               // q_proj rows per head: [query(HD), gate(HD)]
        float *qh = s->q + (size_t)h * 2 * HD;
        q4_rms1p(qh, qh, qn, HD, HD, m->eps);
        q4_rope(qh, pos, m->ROT, m->theta);
    }
    for (int h = 0; h < NKV; h++) {
        q4_rms1p(kc + h * HD, kc + h * HD, kn, HD, HD, m->eps);
        q4_rope(kc + h * HD, pos, m->ROT, m->theta);
    }

    // ---- indexer: compressed group keys and token selection
    const float *iqn = (const float *)L->idx_qn.data, *ikn = (const float *)L->idx_kn.data;
    float *iq = s->iqk, *ik = s->iqk + IH * ID;
    for (int h = 0; h < IH; h++) {
        q4_rms1p(iq + h * ID, iq + h * ID, iqn, ID, ID, m->eps);
        q4_rope(iq + h * ID, pos, m->ROT, m->theta);
    }
    float *sum = s->iksum[l];
    if (pos % R == 0) memset(sum, 0, ID * sizeof(float));
    for (int i = 0; i < ID; i++) sum[i] += ik[i];
    int ncomplete = (pos + 1) / R;
    if ((pos + 1) % R == 0) {
        int g = pos / R;
        float *kg = s->ikc[l] + (size_t)g * ID;
        for (int i = 0; i < ID; i++) kg[i] = sum[i] / R;
        q4_rms1p(kg, kg, ikn, ID, ID, m->eps);
        q4_rope(kg, g * R, m->ROT, m->theta);
    }
    int nsel = 0, gbudget = m->IBUDGET / R;
    if (ncomplete <= gbudget) {
        for (int t = 0; t < ncomplete * R; t++) s->sel[nsel++] = t;
    } else {
        float isc = 1.0f / sqrtf((float)ID);
        for (int g = 0; g < ncomplete; g++) {
            const float *kg = s->ikc[l] + (size_t)g * ID;
            float sc = 0;
            for (int h = 0; h < IH; h++) { float d = f32_dot(iq + h * ID, kg, ID); if (d > 0) sc += d; }
            s->gsc[g] = sc * isc;
        }
        // top gbudget groups; ties go to the earliest group (= reference with deterministic=True).
        // Find the gbudget-th largest score with quickselect on a copy, then take every group
        // above it plus the earliest groups equal to it.
        float *tmp = s->gsc + ncomplete;     // scratch (gsc has room for 2x groups)
        memcpy(tmp, s->gsc, ncomplete * sizeof(float));
        int lo = 0, hi = ncomplete - 1, kth = gbudget - 1;   // index in descending order
        while (lo < hi) {
            float piv = tmp[(lo + hi) / 2];
            int a = lo, b = hi;
            while (a <= b) {
                while (tmp[a] > piv) a++;
                while (tmp[b] < piv) b--;
                if (a <= b) { float t = tmp[a]; tmp[a] = tmp[b]; tmp[b] = t; a++; b--; }
            }
            if (kth <= b) hi = b; else if (kth >= a) lo = a; else break;
        }
        float thr = tmp[kth];
        int above = 0;
        for (int g = 0; g < ncomplete; g++) above += s->gsc[g] > thr;
        int eq_left = gbudget - above;
        for (int g = 0; g < ncomplete; g++) {
            int take = s->gsc[g] > thr || (s->gsc[g] == thr && eq_left-- > 0);
            if (take) for (int r = 0; r < R; r++) s->sel[nsel++] = g * R + r;
        }
    }
    for (int t = ncomplete * R; t <= pos; t++) s->sel[nsel++] = t;   // current partial group

    // ---- attention over selected tokens (heads split across threads)
    g_att.m = m; g_att.s = s; g_att.l = l; g_att.nsel = nsel;
    run_parallel(q4_att_part);
    q4_qx(1, s->o, NH * HD);
    qmv(&L->wo, 0, m->D, s->o, 1, out);
    qjobs_run();
}

// ---------------------------------------------------------------------------
// MoE: softmax router, top-k experts (renormalized) + sigmoid-gated shared expert
// ---------------------------------------------------------------------------
static void q4_moe(Q4Model *m, Q4State *s, Q4Layer *L, const float *x, float *out) {
    int D = m->D, E = m->E, K = m->TOPK, MI = m->MI, SI = m->SI;
    q4_qx(0, x, D);
    qmv(&L->router, 0, E, x, 0, s->router);
    float shg;
    qmv(&L->sh_gate_w, 0, 1, x, 0, &shg);
    qmv(&L->sh_gate, 0, SI, x, 0, s->sh);          // shared expert needs only x: same batch
    qmv(&L->sh_up, 0, SI, x, 0, s->sh + SI);
    qjobs_run();
    float mx = -1e30f;
    for (int e = 0; e < E; e++) if (s->router[e] > mx) mx = s->router[e];
    float den = 0;
    for (int e = 0; e < E; e++) { s->router[e] = expf(s->router[e] - mx); den += s->router[e]; }
    int sel[64]; float wsel[64], wsum = 0;
    for (int k = 0; k < K; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int used = 0; for (int j = 0; j < k; j++) if (sel[j] == e) used = 1;
            if (!used && (best < 0 || s->router[e] > s->router[best])) best = e;
        }
        sel[k] = best; wsel[k] = s->router[best] / den; wsum += wsel[k];
    }
    if (m->norm_topk) for (int k = 0; k < K; k++) wsel[k] /= wsum;

    // gate+up for all selected experts in one batch
    for (int k = 0; k < K; k++)
        qmv(&L->gate_up, (int64_t)sel[k] * 2 * MI, 2 * MI, x, 0, s->gu + (size_t)k * 2 * MI);
    qjobs_run();
    for (int k = 0; k < K; k++) {
        float *gu = s->gu + (size_t)k * 2 * MI, *eh = s->eh + (size_t)k * MI;
        for (int i = 0; i < MI; i++) eh[i] = q4_silu(gu[i]) * gu[MI + i];
        q4_qx(2 + k, eh, MI);
        qmv(&L->down, (int64_t)sel[k] * D, D, eh, 2 + k, s->eo + (size_t)k * D);
    }
    for (int i = 0; i < SI; i++) s->sh[i] = q4_silu(s->sh[i]) * s->sh[SI + i];
    q4_qx(2 + K, s->sh, SI);
    qmv(&L->sh_down, 0, D, s->sh, 2 + K, s->eo + (size_t)K * D);
    qjobs_run();
    float sg = q4_sigmoid(shg);
    for (int i = 0; i < D; i++) {
        float acc = sg * s->eo[(size_t)K * D + i];
        for (int k = 0; k < K; k++) acc += wsel[k] * s->eo[(size_t)k * D + i];
        out[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// PLE: hashed n-gram embeddings injected into every residual stream
// ---------------------------------------------------------------------------
static void q4_ple(Q4Model *m, Q4State *s, int token) {
    int D = m->D, HC = m->HC, HCD = HC * D, N = m->NGRAM, PER = m->NG_PER, PD = m->PLE_DIM;
    int NGH = (N - 1) * PER, hd = PD / NGH, eos = m->EOS;
    // token history: hist[0] = current, hist[s] = s tokens back; eos stops the n-gram
    int64_t sh[8];
    sh[0] = token;
    for (int k = 1; k < N; k++) {
        int stop = 0;
        for (int j = 1; j < k; j++) if (s->hist[j] == eos) stop = 1;   // eos between
        sh[k] = (stop || s->hist[k] == eos) ? eos : s->hist[k];
    }
    const int64_t *mult = (const int64_t *)m->p_mult.data;
    const int64_t *offs = (const int64_t *)m->p_off.data, *vsz = (const int64_t *)m->p_vs.data;
    for (int n = 2; n <= N; n++) {
        uint64_t mix = (uint64_t)sh[0] * (uint64_t)mult[0];
        for (int p = 1; p < n; p++) mix ^= (uint64_t)sh[p] * (uint64_t)mult[p];
        for (int j = 0; j < PER; j++) {
            int hi = (n - 2) * PER + j;
            int64_t id = (int64_t)(mix % (uint64_t)vsz[hi]) + offs[hi];
            qt_row(&m->p_table, id, s->ple_emb + (size_t)hi * hd);
        }
    }
    for (int k = N - 1; k >= 1; k--) s->hist[k] = (k == 1) ? token : s->hist[k - 1];

    q4_qx(0, s->ple_emb, PD);
    qmv(&m->p_key, 0, HCD, s->ple_emb, 0, s->ple_key);
    qmv(&m->p_val, 0, D, s->ple_emb, 0, s->ple_val);
    qjobs_run();
    q4_rms1p(s->ple_key, s->ple_key, (const float *)m->p_nkey.data, HCD, D, m->eps);
    q4_rms1p(s->hn, s->H, (const float *)m->p_nquery.data, HCD, D, m->eps);
    float isd = 1.0f / sqrtf((float)D);
    for (int h = 0; h < HC; h++) {
        float g = f32_dot(s->ple_key + h * D, s->hn + h * D, D) * isd;
        float a = fabsf(g); if (a < 1e-6f) a = 1e-6f;
        g = (g > 0 ? 1.0f : (g < 0 ? -1.0f : 0.0f)) * sqrtf(a);
        float sg = q4_sigmoid(g);
        for (int i = 0; i < D; i++) s->ple_gv[h * D + i] = sg * s->ple_val[i];
    }
    q4_rms1p(s->ple_gvn, s->ple_gv, (const float *)m->p_nconv.data, HCD, D, m->eps);
    // dilated causal depthwise conv (kernel PLE_CONV, dilation N) over gvn history
    int K = m->PLE_CONV, dil = N, rlen = (K - 1) * dil;
    const float *cw = (const float *)m->p_conv.data;    // (HCD, K)
    for (int c = 0; c < HCD; c++) {
        float acc = cw[c * K + K - 1] * s->ple_gvn[c];
        for (int k = 0; k < K - 1; k++) {
            int back = (K - 1 - k) * dil;                  // steps into the past
            int slot = (s->ple_ring_pos - back + rlen * 4) % rlen;
            acc += cw[c * K + k] * s->ple_ring[(size_t)slot * HCD + c];
        }
        s->H[c] += s->ple_gv[c] + q4_silu(acc);
    }
    memcpy(s->ple_ring + (size_t)s->ple_ring_pos * HCD, s->ple_gvn, HCD * sizeof(float));
    s->ple_ring_pos = (s->ple_ring_pos + 1) % rlen;
}

// ---------------------------------------------------------------------------
// One token
// ---------------------------------------------------------------------------
static void q4_reset(Q4Model *m, Q4State *s) {
    int key_dim = m->LKH * m->LKD, cdim = 2 * key_dim + m->LVH * m->LVD;
    for (int l = 0; l < m->NL; l++) {
        if (m->L[l].type == 'L') {
            memset(s->conv_state[l], 0, (size_t)(m->LCONV - 1) * cdim * sizeof(float));
            memset(s->S[l], 0, (size_t)m->LVH * m->LKD * m->LVD * sizeof(float));
        }
    }
    for (int k = 0; k < 4; k++) s->hist[k] = m->EOS;
    if (m->PLE_LAYER >= 0) {
        memset(s->ple_ring, 0, (size_t)(m->PLE_CONV - 1) * m->NGRAM * m->HC * m->D * sizeof(float));
        s->ple_ring_pos = 0;
    }
}

static float *q4_forward(int token, int pos) {
    Q4Model *m = &g_q4m; Q4State *s = &g_q4s;
    int D = m->D;
    if (pos == 0) q4_reset(m, s);
    qt_row(&m->embed, token, s->y);
    for (int h = 0; h < m->HC; h++) memcpy(s->H + (size_t)h * D, s->y, D * sizeof(float));
    for (int l = 0; l < m->NL; l++) {
        Q4Layer *L = &m->L[l];
        if (l == m->PLE_LAYER) q4_ple(m, s, token);
        q4_hc_mix(m, s, &L->ahc, 1);
        if (L->type == 'L') q4_linear_attn(m, s, L, l, s->mixed, s->y);
        else                q4_full_attn(m, s, L, l, s->mixed, pos, s->y);
        q4_inject(m, s, s->y);
        q4_hc_mix(m, s, &L->mhc, 1);
        q4_moe(m, s, L, s->mixed, s->y);
        q4_inject(m, s, s->y);
    }
    q4_hc_mix(m, s, &m->final_hc, 0);
    q4_qx(0, s->mixed, D);
    qmv(&m->lm_head, 0, m->VOCAB, s->mixed, 0, s->logits);
    qjobs_run();
    return s->logits;
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
typedef struct { char *name; QT t; } Q4Entry;
static Q4Entry *g_q4e; static int g_q4ne;

static const QT *q4_find(const char *name, int required) {
    for (int i = 0; i < g_q4ne; i++) if (!strcmp(g_q4e[i].name, name)) return &g_q4e[i].t;
    if (required) { fprintf(stderr, "q4: missing tensor %s\n", name); exit(1); }
    return NULL;
}
static QT q4_get(const char *fmt, int l) {
    char nm[256]; snprintf(nm, sizeof nm, fmt, l);
    return *q4_find(nm, 1);
}

static int q4_is_file(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return 0;
    uint32_t mg = 0; size_t r = fread(&mg, 4, 1, f); fclose(f);
    return r == 1 && mg == 0x4F4D3451u;
}

static int read_tokenizer(FILE *f, Tokenizer *tok, int extended);

static int q4_load(const char *path, Tokenizer *tok, int ctx) {
    Q4Model *m = &g_q4m;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat sb; fstat(fd, &sb);
    m->map_len = (size_t)sb.st_size;
    m->map = mmap(NULL, m->map_len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { perror("mmap"); return -1; }
    const uint8_t *b = (const uint8_t *)m->map;
    uint64_t ioff; memcpy(&ioff, b + 8, 8);
    const uint8_t *p = b + ioff;
    uint32_t clen; memcpy(&clen, p, 4); p += 4;
    char *conf = malloc(clen + 2); conf[0] = '\n'; memcpy(conf + 1, p, clen); conf[clen + 1] = 0; p += clen;

    // parse "key value" lines
    #define Q4I(key, dst) do { char *_k = strstr(conf, key " "); if (!_k) { fprintf(stderr, "q4: config lacks %s\n", key); return -1; } dst = atoi(_k + strlen(key) + 1); } while (0)
    #define Q4F(key, dst) do { char *_k = strstr(conf, key " "); if (_k) dst = (float)atof(_k + strlen(key) + 1); } while (0)
    Q4I("\nhidden", m->D); Q4I("\nlayers", m->NL); Q4I("\nheads", m->NH); Q4I("\nkv_heads", m->NKV);
    Q4I("\nhead_dim", m->HDIM); Q4I("\nvocab", m->VOCAB); Q4I("\nexperts", m->E); Q4I("\ntopk", m->TOPK);
    Q4I("\nmoe_inter", m->MI); Q4I("\nshared_inter", m->SI); Q4I("\nnorm_topk", m->norm_topk);
    Q4I("\nlin_k_heads", m->LKH); Q4I("\nlin_v_heads", m->LVH); Q4I("\nlin_k_dim", m->LKD);
    Q4I("\nlin_v_dim", m->LVD); Q4I("\nlin_conv", m->LCONV); Q4I("\nhc_count", m->HC); Q4I("\nhc_lowrank", m->LR);
    Q4I("\nidx_heads", m->IH); Q4I("\nidx_dim", m->IDIM); Q4I("\nidx_budget", m->IBUDGET); Q4I("\nidx_ratio", m->IRATIO);
    Q4I("\nngram", m->NGRAM); Q4I("\nngram_heads_per", m->NG_PER); Q4I("\nple_dim", m->PLE_DIM);
    Q4I("\nple_conv", m->PLE_CONV); Q4I("\nple_layer", m->PLE_LAYER); Q4I("\neos", m->EOS);
    Q4I("\ngate_sigmoid", m->gate_sigmoid);
    m->theta = 1e7f; m->rot_factor = 0.25f; m->eps = 1e-6f;
    Q4F("\nrope_theta", m->theta); Q4F("\nrotary_factor", m->rot_factor); Q4F("\neps", m->eps);
    { char *_k = strstr(conf, "\nlayer_types ");
      if (!_k || sscanf(_k + 13, "%255s", m->layer_types) != 1) { fprintf(stderr, "q4: no layer_types\n"); return -1; } }
    #undef Q4I
    #undef Q4F
    free(conf);
    m->ROT = (int)(m->HDIM * m->rot_factor);
    if (m->LVD > 512) { fprintf(stderr, "q4: linear v head dim too large\n"); return -1; }

    uint32_t nt; memcpy(&nt, p, 4); p += 4;
    g_q4e = calloc(nt, sizeof(Q4Entry)); g_q4ne = (int)nt;
    for (uint32_t i = 0; i < nt; i++) {
        uint16_t nl; memcpy(&nl, p, 2); p += 2;
        g_q4e[i].name = malloc(nl + 1); memcpy(g_q4e[i].name, p, nl); g_q4e[i].name[nl] = 0; p += nl;
        QT *t = &g_q4e[i].t;
        t->dtype = p[0]; t->ndim = p[1]; p += 2;
        t->rows = 1;
        for (int d = 0; d < t->ndim; d++) { memcpy(&t->shape[d], p, 8); p += 8; }
        t->cols = t->ndim ? t->shape[t->ndim - 1] : 1;
        for (int d = 0; d + 1 < t->ndim; d++) t->rows *= t->shape[d];
        uint64_t doff, soff; memcpy(&doff, p, 8); memcpy(&soff, p + 8, 8); p += 16;
        t->data = b + doff;
        t->scales = soff ? (const uint16_t *)(b + soff) : NULL;
    }
    uint64_t tok_off, tok_len; memcpy(&tok_off, p, 8); memcpy(&tok_len, p + 8, 8);

    // tensors
    m->embed = *q4_find("embed_tokens.weight", 1);
    m->lm_head = *q4_find("lm_head.weight", 1);
    m->final_hc.hc_norm = *q4_find("hyper_connection_mixer.hc_norm.weight", 1);
    m->final_hc.mix_down = *q4_find("hyper_connection_mixer.input_mix_weight_down.weight", 1);
    m->final_hc.mix_up = *q4_find("hyper_connection_mixer.input_mix_weight_up.weight", 1);
    m->L = calloc(m->NL, sizeof(Q4Layer));
    for (int l = 0; l < m->NL; l++) {
        Q4Layer *L = &m->L[l];
        L->type = m->layer_types[l];
        const char *hcn[2] = {"attn", "mlp"};
        for (int h = 0; h < 2; h++) {
            Q4HC *hc = h ? &L->mhc : &L->ahc; char f[160];
            snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.hc_norm.weight", hcn[h]); hc->hc_norm = q4_get(f, l);
            snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.input_mix_weight_down.weight", hcn[h]); hc->mix_down = q4_get(f, l);
            snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.input_mix_weight_up.weight", hcn[h]); hc->mix_up = q4_get(f, l);
            snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.block_inject_weight.weight", hcn[h]); hc->inject = q4_get(f, l);
        }
        if (L->type == 'L') {
            L->A_log = q4_get("layers.%d.linear_attn.A_log", l);
            L->conv = q4_get("layers.%d.linear_attn.conv1d.weight", l);
            L->dt_bias = q4_get("layers.%d.linear_attn.dt_bias", l);
            L->in_a = q4_get("layers.%d.linear_attn.in_proj_a.weight", l);
            L->in_b = q4_get("layers.%d.linear_attn.in_proj_b.weight", l);
            L->in_qkv = q4_get("layers.%d.linear_attn.in_proj_qkv.weight", l);
            L->in_z = q4_get("layers.%d.linear_attn.in_proj_z.weight", l);
            L->lnorm = q4_get("layers.%d.linear_attn.norm.weight", l);
            L->out_proj = q4_get("layers.%d.linear_attn.out_proj.weight", l);
        } else {
            L->wq = q4_get("layers.%d.self_attn.q_proj.weight", l);
            L->wk = q4_get("layers.%d.self_attn.k_proj.weight", l);
            L->wv = q4_get("layers.%d.self_attn.v_proj.weight", l);
            L->wo = q4_get("layers.%d.self_attn.o_proj.weight", l);
            L->q_norm = q4_get("layers.%d.self_attn.q_norm.weight", l);
            L->k_norm = q4_get("layers.%d.self_attn.k_norm.weight", l);
            L->idx_qk = q4_get("layers.%d.self_attn.indexer.index_qk_proj.weight", l);
            L->idx_qn = q4_get("layers.%d.self_attn.indexer.q_layernorm.weight", l);
            L->idx_kn = q4_get("layers.%d.self_attn.indexer.k_layernorm.weight", l);
        }
        L->router = q4_get("layers.%d.mlp.gate.weight", l);
        L->gate_up = q4_get("layers.%d.mlp.experts.gate_up_proj", l);
        L->down = q4_get("layers.%d.mlp.experts.down_proj", l);
        L->sh_gate = q4_get("layers.%d.mlp.shared_expert.gate_proj.weight", l);
        L->sh_up = q4_get("layers.%d.mlp.shared_expert.up_proj.weight", l);
        L->sh_down = q4_get("layers.%d.mlp.shared_expert.down_proj.weight", l);
        L->sh_gate_w = q4_get("layers.%d.mlp.shared_expert_gate.weight", l);
    }
    if (m->PLE_LAYER >= 0) {
        int l = m->PLE_LAYER;
        m->p_conv = q4_get("layers.%d.ple.conv1d.weight", l);
        m->p_key = q4_get("layers.%d.ple.key_proj.weight", l);
        m->p_val = q4_get("layers.%d.ple.value_proj.weight", l);
        m->p_nconv = q4_get("layers.%d.ple.norm_conv.weight", l);
        m->p_nkey = q4_get("layers.%d.ple.norm_key.weight", l);
        m->p_nquery = q4_get("layers.%d.ple.norm_query.weight", l);
        m->p_mult = q4_get("layers.%d.ple.ple_embedding.layer_multipliers", l);
        m->p_off = q4_get("layers.%d.ple.ple_embedding.ngram_heads_offsets", l);
        m->p_vs = q4_get("layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", l);
        m->p_table = q4_get("layers.%d.ple.ple_embedding.ngram_embedding.weight", l);
    }
    // ask the OS to start reading the dense weights (everything but the n-gram table)
    for (int i = 0; i < g_q4ne; i++) {
        QT *t = &g_q4e[i].t;
        if (strstr(g_q4e[i].name, "ngram_embedding")) continue;
        size_t pg = (size_t)getpagesize();
        uintptr_t a = (uintptr_t)t->data & ~(pg - 1);
        size_t len = (size_t)(t->rows * t->cols) * (t->dtype == QT_Q8 ? 1 : 4) + ((uintptr_t)t->data - a);
        madvise((void *)a, len, MADV_WILLNEED);
    }

    // tokenizer
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseeko(f, (off_t)tok_off, SEEK_SET);
    int rc = read_tokenizer(f, tok, 1);
    fclose(f);
    if (rc) return rc;
    (void)tok_len;

    // state
    Q4State *s = &g_q4s;
    int D = m->D, HCD = m->HC * D, key_dim = m->LKH * m->LKD, val_dim = m->LVH * m->LVD;
    int cdim = 2 * key_dim + val_dim;
    m->seq_len = ctx;
    int big = cdim > HCD ? cdim : HCD;
    if (m->NH * m->HDIM * 2 > big) big = m->NH * m->HDIM * 2;
    s->H = calloc(HCD, 4); s->hn = calloc(HCD, 4); s->mixed = calloc(D, 4); s->lr = calloc(m->LR, 4);
    s->u = calloc(HCD, 4); s->inj = calloc(m->HC, 4); s->y = calloc(D, 4);
    s->qkv = calloc(cdim, 4); s->z = calloc(val_dim, 4); s->ab = calloc(2 * m->LVH, 4);
    s->conv_out = calloc(cdim, 4);
    s->o = calloc(val_dim > m->NH * m->HDIM ? val_dim : m->NH * m->HDIM, 4);
    s->q = calloc(m->NH * m->HDIM * 2, 4); s->iqk = calloc((m->IH + 1) * m->IDIM, 4);
    s->att = calloc((size_t)(ctx + 8) * MAX_THREADS, 4); s->gsc = calloc(2 * (ctx / m->IRATIO) + 16, 4);
    s->sel = calloc((size_t)ctx * 3 + 64, sizeof(int));
    s->router = calloc(m->E, 4); s->gu = calloc((size_t)m->TOPK * 2 * m->MI, 4);
    s->eh = calloc((size_t)m->TOPK * m->MI, 4); s->eo = calloc((size_t)(m->TOPK + 1) * D, 4);
    s->sh = calloc(2 * m->SI, 4); s->logits = calloc(m->VOCAB, 4);
    s->conv_state = calloc(m->NL, sizeof(float *)); s->S = calloc(m->NL, sizeof(float *));
    s->kcache = calloc(m->NL, sizeof(float *)); s->vcache = calloc(m->NL, sizeof(float *));
    s->ikc = calloc(m->NL, sizeof(float *)); s->iksum = calloc(m->NL, sizeof(float *));
    size_t kvbytes = 0;
    for (int l = 0; l < m->NL; l++) {
        if (m->L[l].type == 'L') {
            s->conv_state[l] = calloc((size_t)(m->LCONV - 1) * cdim, 4);
            s->S[l] = calloc((size_t)m->LVH * m->LKD * m->LVD, 4);
        } else {
            size_t kv = (size_t)ctx * m->NKV * m->HDIM;
            s->kcache[l] = calloc(kv, 4); s->vcache[l] = calloc(kv, 4);
            s->ikc[l] = calloc((size_t)(ctx / m->IRATIO + 1) * m->IDIM, 4);
            s->iksum[l] = calloc(m->IDIM, 4);
            kvbytes += kv * 8;
            if (!s->kcache[l] || !s->vcache[l]) { fprintf(stderr, "OOM for KV cache\n"); return -1; }
        }
    }
    if (m->PLE_LAYER >= 0) {
        s->ple_emb = calloc(m->PLE_DIM, 4); s->ple_key = calloc(HCD, 4); s->ple_val = calloc(D, 4);
        s->ple_gv = calloc(HCD, 4); s->ple_gvn = calloc(HCD, 4);
        s->ple_ring = calloc((size_t)(m->PLE_CONV - 1) * m->NGRAM * HCD, 4);
    }
    int maxn = big > m->VOCAB ? big : m->VOCAB;
    if (m->PLE_DIM > maxn) maxn = m->PLE_DIM;
    for (int i = 0; i < Q4_XSLOTS; i++) {
        g_xq[i] = calloc(maxn, 1); g_xs[i] = calloc(maxn / Q4_GROUP + 1, 4);
    }
    if (m->TOPK + 3 > Q4_XSLOTS) { fprintf(stderr, "q4: too many experts per token\n"); return -1; }
    q4_reset(m, s);
    double gb = (double)m->map_len / 1e9;
    int nlin = 0;
    for (int l = 0; l < m->NL; l++) nlin += m->layer_types[l] == 'L';
    printf("qwen4: %d layers (%d linear-attn), hidden %d, %d experts top-%d, hc %d, vocab %d, file %.1f GB\n",
           m->NL, nlin, D, m->E, m->TOPK, m->HC, m->VOCAB, gb);
    printf("KV cache: %.2f GB for %d tokens\n", kvbytes / 1e9, ctx);
    return 0;
}
