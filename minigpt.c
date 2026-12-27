/*
 * ============================================================================
 *  minigpt.c — A Mini GPT Language Model from Scratch in Pure C
 * ============================================================================
 *
 *  A complete character-level transformer (GPT-2 style) with:
 *    - Learned token + position embeddings
 *    - Multi-head causal self-attention
 *    - Pre-norm (LayerNorm before attention/FFN)
 *    - GELU feed-forward network
 *    - Manual backpropagation (no autograd)
 *    - AdamW optimizer
 *
 *  Zero external dependencies. Just the C standard library + math.h.
 *
 *  Build:  gcc -O2 -o minigpt minigpt.c -lm
 *  Train:  ./minigpt train input.txt [steps] [learning_rate]
 *  Generate: ./minigpt generate checkpoint.bin [prompt] [length] [temperature]
 *
 *  Architecture (tuned for 8GB RAM + Pentium):
 *    Embedding dim:  64       Heads:    4
 *    Layers:         4        FFN dim:  256
 *    Context length: 128      Vocab:    256 (raw bytes)
 *    Total params:   ~241K
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <errno.h>
#ifndef _WIN32
#include <sys/stat.h>
#endif

/* ========================================================================== */
/*  Configuration                                                             */
/* ========================================================================== */

#define EMBED_DIM     64
#define NUM_HEADS     4
#define HEAD_DIM      (EMBED_DIM / NUM_HEADS)   /* 16 */
#define NUM_LAYERS    4
#define CTX_LEN       128
#define VOCAB_SIZE    256
#define FF_DIM        (4 * EMBED_DIM)           /* 256 */

#if EMBED_DIM % NUM_HEADS != 0
#error "EMBED_DIM must be divisible by NUM_HEADS"
#endif

/* Training defaults */
#define DEFAULT_LR        3e-4f
#define DEFAULT_STEPS     5000
#define GRAD_ACCUM_STEPS  4
#define WEIGHT_DECAY      0.01f
#define BETA1             0.9f
#define BETA2             0.999f
#define ADAM_EPS           1e-8f
#define GEN_INTERVAL      500
#define PRINT_INTERVAL    50
#define SAVE_INTERVAL     1000
#ifndef VAL_INTERVAL
#define VAL_INTERVAL      500
#endif
#ifndef VAL_WINDOWS
#define VAL_WINDOWS       8
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================== */
/*  Random Number Generator (xorshift64*)                                     */
/* ========================================================================== */

static uint64_t rng_state;

static void rng_seed(uint64_t seed) { rng_state = seed ? seed : 42; }

static uint64_t rng_next(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1DULL;
}

static float rand_float(void) {
    return (float)((rng_next() >> 11) * (1.0 / 9007199254740992.0));
}

static float rand_normal(void) {
    float u1 = rand_float() + 1e-12f;
    float u2 = rand_float();
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static int rand_int(int n) { return (int)(rand_float() * n); }

/* ========================================================================== */
/*  Utilities                                                                 */
/* ========================================================================== */

static void *malloc_check(size_t bytes) {
    void *p = calloc(1, bytes);
    if (!p) { fprintf(stderr, "FATAL: alloc %zu bytes failed\n", bytes); exit(1); }
    return p;
}

/* ========================================================================== */
/*  Parameter Layout — all weights in one flat array                          */
/* ========================================================================== */

typedef struct {
    int token_emb;                    /* (V, D)          */
    int pos_emb;                      /* (T, D)          */
    int ln1_g[NUM_LAYERS];            /* (D,) per layer   */
    int ln1_b[NUM_LAYERS];
    int qkv_w[NUM_LAYERS];           /* (D, 3D)          */
    int qkv_b[NUM_LAYERS];           /* (3D,)            */
    int out_w[NUM_LAYERS];           /* (D, D)           */
    int out_b[NUM_LAYERS];           /* (D,)             */
    int ln2_g[NUM_LAYERS];
    int ln2_b[NUM_LAYERS];
    int ffu_w[NUM_LAYERS];           /* (D, FF)          */
    int ffu_b[NUM_LAYERS];           /* (FF,)            */
    int ffd_w[NUM_LAYERS];           /* (FF, D)          */
    int ffd_b[NUM_LAYERS];           /* (D,)             */
    int fln_g;                        /* final LN gamma   */
    int fln_b;                        /* final LN beta    */
    int lmh_w;                        /* (D, V) lm head   */
    int total;
} ParamLayout;

static ParamLayout compute_layout(void) {
    ParamLayout p; int o = 0;
    p.token_emb = o; o += VOCAB_SIZE * EMBED_DIM;
    p.pos_emb   = o; o += CTX_LEN * EMBED_DIM;
    for (int l = 0; l < NUM_LAYERS; l++) {
        p.ln1_g[l] = o; o += EMBED_DIM;
        p.ln1_b[l] = o; o += EMBED_DIM;
        p.qkv_w[l] = o; o += EMBED_DIM * 3 * EMBED_DIM;
        p.qkv_b[l] = o; o += 3 * EMBED_DIM;
        p.out_w[l] = o; o += EMBED_DIM * EMBED_DIM;
        p.out_b[l] = o; o += EMBED_DIM;
        p.ln2_g[l] = o; o += EMBED_DIM;
        p.ln2_b[l] = o; o += EMBED_DIM;
        p.ffu_w[l] = o; o += EMBED_DIM * FF_DIM;
        p.ffu_b[l] = o; o += FF_DIM;
        p.ffd_w[l] = o; o += FF_DIM * EMBED_DIM;
        p.ffd_b[l] = o; o += EMBED_DIM;
    }
    p.fln_g = o; o += EMBED_DIM;
    p.fln_b = o; o += EMBED_DIM;
    p.lmh_w = o; o += EMBED_DIM * VOCAB_SIZE;
    p.total = o;
    return p;
}

/* ========================================================================== */
/*  Activation Cache — stored during forward for use in backward              */
/* ========================================================================== */

typedef struct {
    float *embedded;       /* (T, D)                    */
    float *ln1_out;        /* (L, T, D)                 */
    float *ln1_mean;       /* (L, T)                    */
    float *ln1_rstd;       /* (L, T)                    */
    float *qkv;            /* (L, T, 3D)                */
    float *attn_w;         /* (L, H, T, T) post-softmax */
    float *attn_ctx;       /* (L, T, D) concat heads    */
    float *res1;           /* (L, T, D)                 */
    float *ln2_out;        /* (L, T, D)                 */
    float *ln2_mean;       /* (L, T)                    */
    float *ln2_rstd;       /* (L, T)                    */
    float *ff_pre;         /* (L, T, FF)  pre-GELU      */
    float *ff_post;        /* (L, T, FF) post-GELU      */
    float *res2;           /* (L, T, D)                 */
    float *fln_out;        /* (T, D)                    */
    float *fln_mean;       /* (T,)                      */
    float *fln_rstd;       /* (T,)                      */
    float *logits;         /* (T, V)                    */
    float *probs;          /* (T, V)                    */
} ActCache;

static ActCache alloc_act(void) {
    ActCache a;
    int L=NUM_LAYERS, T=CTX_LEN, D=EMBED_DIM, H=NUM_HEADS, V=VOCAB_SIZE, F=FF_DIM;
    a.embedded = malloc_check(T*D*sizeof(float));
    a.ln1_out  = malloc_check(L*T*D*sizeof(float));
    a.ln1_mean = malloc_check(L*T*sizeof(float));
    a.ln1_rstd = malloc_check(L*T*sizeof(float));
    a.qkv      = malloc_check(L*T*3*D*sizeof(float));
    a.attn_w   = malloc_check(L*H*T*T*sizeof(float));
    a.attn_ctx = malloc_check(L*T*D*sizeof(float));
    a.res1     = malloc_check(L*T*D*sizeof(float));
    a.ln2_out  = malloc_check(L*T*D*sizeof(float));
    a.ln2_mean = malloc_check(L*T*sizeof(float));
    a.ln2_rstd = malloc_check(L*T*sizeof(float));
    a.ff_pre   = malloc_check(L*T*F*sizeof(float));
    a.ff_post  = malloc_check(L*T*F*sizeof(float));
    a.res2     = malloc_check(L*T*D*sizeof(float));
    a.fln_out  = malloc_check(T*D*sizeof(float));
    a.fln_mean = malloc_check(T*sizeof(float));
    a.fln_rstd = malloc_check(T*sizeof(float));
    a.logits   = malloc_check(T*V*sizeof(float));
    a.probs    = malloc_check(T*V*sizeof(float));
    return a;
}

static void free_act(ActCache *a) {
    free(a->embedded); free(a->ln1_out); free(a->ln1_mean); free(a->ln1_rstd);
    free(a->qkv); free(a->attn_w); free(a->attn_ctx); free(a->res1);
    free(a->ln2_out); free(a->ln2_mean); free(a->ln2_rstd);
    free(a->ff_pre); free(a->ff_post); free(a->res2);
    free(a->fln_out); free(a->fln_mean); free(a->fln_rstd);
    free(a->logits); free(a->probs);
}

/* Backward scratch buffers (reused every step) */
typedef struct {
    float *b0;  /* (T*V)   — d_logits, then reused for LN backward out  */
    float *b1;  /* (T*D)   — main gradient (d_residual)                  */
    float *b2;  /* (T*D)   — temp                                       */
    float *b3;  /* (T*FF)  — d_qkv / d_ff  (FF >= 3D always)            */
    float *b4;  /* (T*T)   — per-head attention scratch                  */
} Scratch;

static Scratch alloc_scratch(void) {
    Scratch s;
    int T=CTX_LEN, D=EMBED_DIM, V=VOCAB_SIZE, F=FF_DIM;
    s.b0 = malloc_check(T*V*sizeof(float));
    s.b1 = malloc_check(T*D*sizeof(float));
    s.b2 = malloc_check(T*D*sizeof(float));
    s.b3 = malloc_check(T*F*sizeof(float));  /* FF > 3D */
    s.b4 = malloc_check(T*T*sizeof(float));
    return s;
}

static void free_scratch(Scratch *s) {
    free(s->b0); free(s->b1); free(s->b2); free(s->b3); free(s->b4);
}

/* ========================================================================== */
/*  Forward-Pass Primitives                                                   */
/* ========================================================================== */

/*
 * Layer Normalization (forward)
 *   out[t][d] = gamma[d] * (inp[t][d] - mean[t]) * rstd[t] + beta[d]
 */
static void layernorm_fwd(float *out, float *mean, float *rstd,
                           const float *inp, const float *gamma,
                           const float *beta, int T, int D) {
    for (int t = 0; t < T; t++) {
        float m = 0.0f;
        for (int d = 0; d < D; d++) m += inp[t*D+d];
        m /= D;
        float v = 0.0f;
        for (int d = 0; d < D; d++) { float x = inp[t*D+d]-m; v += x*x; }
        v /= D;
        float rs = 1.0f / sqrtf(v + 1e-5f);
        mean[t] = m; rstd[t] = rs;
        for (int d = 0; d < D; d++)
            out[t*D+d] = gamma[d] * (inp[t*D+d] - m) * rs + beta[d];
    }
}

/*
 * Matrix Multiply (forward):  out(M,N) = inp(M,K) @ w(K,N) + bias(N)
 */
static void matmul_fwd(float * restrict out, const float * restrict inp,
                        const float * restrict w, const float * restrict bias,
                        int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        float *out_row = out + i * N;
        for (int j = 0; j < N; j++)
            out_row[j] = bias ? bias[j] : 0.0f;
        for (int k = 0; k < K; k++) {
            float a = inp[i*K+k];
            const float *w_row = w + k*N;
            for (int j = 0; j < N; j++)
                out_row[j] += a * w_row[j];
        }
    }
}

/*
 * Multi-Head Causal Self-Attention (forward)
 *   qkv(T,3D) → context(T,D), attn_weights(H,T,T)
 */
static void attention_fwd(float *ctx, float *aw,
                           const float *qkv, int T, int D, int H) {
    int hd = D / H;
    float scale = 1.0f / sqrtf((float)hd);
    for (int h = 0; h < H; h++) {
        for (int t1 = 0; t1 < T; t1++) {
            /* Compute scores Q·K^T */
            float max_val = -1e30f;
            for (int t2 = 0; t2 < T; t2++) {
                if (t2 > t1) {
                    aw[h*T*T + t1*T + t2] = -1e9f;
                } else {
                    float s = 0.0f;
                    for (int k = 0; k < hd; k++)
                        s += qkv[t1*3*D + h*hd + k]         /* Q */
                           * qkv[t2*3*D + D + h*hd + k];    /* K */
                    s *= scale;
                    aw[h*T*T + t1*T + t2] = s;
                }
                if (aw[h*T*T + t1*T + t2] > max_val)
                    max_val = aw[h*T*T + t1*T + t2];
            }
            /* Softmax */
            float sum = 0.0f;
            for (int t2 = 0; t2 < T; t2++) {
                aw[h*T*T + t1*T + t2] = expf(aw[h*T*T + t1*T + t2] - max_val);
                sum += aw[h*T*T + t1*T + t2];
            }
            for (int t2 = 0; t2 < T; t2++)
                aw[h*T*T + t1*T + t2] /= sum;

            /* Weighted sum of V */
            for (int k = 0; k < hd; k++) {
                float val = 0.0f;
                for (int t2 = 0; t2 < T; t2++)
                    val += aw[h*T*T + t1*T + t2]
                         * qkv[t2*3*D + 2*D + h*hd + k];   /* V */
                ctx[t1*D + h*hd + k] = val;
            }
        }
    }
}

/* GELU approximation (tanh-based, matches PyTorch/GPT-2) */
static float gelu_scalar(float x) {
    float c = 0.7978845608f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x*x*x)));
}

static float gelu_deriv(float x) {
    float c = 0.7978845608f;
    float inner = c * (x + 0.044715f * x*x*x);
    float th = tanhf(inner);
    return 0.5f*(1.0f + th) + 0.5f*x*(1.0f - th*th)*c*(1.0f + 3.0f*0.044715f*x*x);
}

/* ========================================================================== */
/*  Backward-Pass Primitives                                                  */
/* ========================================================================== */

/*
 * Layer Normalization (backward)
 *   Accumulates into d_gamma and d_beta.  Writes d_inp.
 */
static void layernorm_bwd(float *d_inp, float *d_gamma, float *d_beta,
                           const float *d_out, const float *inp,
                           const float *mean, const float *rstd,
                           const float *gamma, int T, int D) {
    for (int t = 0; t < T; t++) {
        float m = mean[t], rs = rstd[t];
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int d = 0; d < D; d++) {
            float xh = (inp[t*D+d] - m) * rs;
            float dg = d_out[t*D+d] * gamma[d];
            sum1 += dg;
            sum2 += dg * xh;
        }
        for (int d = 0; d < D; d++) {
            float xh = (inp[t*D+d] - m) * rs;
            d_gamma[d] += d_out[t*D+d] * xh;
            d_beta[d]  += d_out[t*D+d];
            float dg = d_out[t*D+d] * gamma[d];
            d_inp[t*D+d] = rs * (dg - sum1/D - xh*sum2/D);
        }
    }
}

/*
 * Matrix Multiply (backward):  out = inp @ w + bias
 *   d_inp(M,K)  = d_out(M,N) @ w(K,N)^T        [written]
 *   d_w(K,N)   += inp(M,K)^T @ d_out(M,N)      [accumulated]
 *   d_bias(N)  += sum_m d_out(m,N)              [accumulated]
 */
static void matmul_bwd(const float *d_out, const float *inp, const float *w,
                        float *d_inp, float *d_w, float *d_bias,
                        int M, int K, int N) {
    if (d_inp) {
        for (int i = 0; i < M; i++)
            for (int k = 0; k < K; k++) {
                float v = 0.0f;
                for (int j = 0; j < N; j++)
                    v += d_out[i*N+j] * w[k*N+j];
                d_inp[i*K+k] = v;
            }
    }
    if (d_w) {
        for (int k = 0; k < K; k++)
            for (int j = 0; j < N; j++) {
                float v = 0.0f;
                for (int i = 0; i < M; i++)
                    v += inp[i*K+k] * d_out[i*N+j];
                d_w[k*N+j] += v;
            }
    }
    if (d_bias) {
        for (int j = 0; j < N; j++) {
            float v = 0.0f;
            for (int i = 0; i < M; i++) v += d_out[i*N+j];
            d_bias[j] += v;
        }
    }
}

/*
 * Multi-Head Causal Self-Attention (backward)
 *   Given d_context(T,D), compute d_qkv(T,3D).
 */
static void attention_bwd(float *d_qkv, const float *d_ctx,
                           const float *qkv, const float *aw,
                           float *tmp, /* (T,T) scratch */
                           int T, int D, int H) {
    int hd = D / H;
    float scale = 1.0f / sqrtf((float)hd);
    memset(d_qkv, 0, (size_t)T * 3 * D * sizeof(float));

    for (int h = 0; h < H; h++) {
        /* 1. d_attn_weights  and  d_V */
        for (int t1 = 0; t1 < T; t1++) {
            for (int t2 = 0; t2 < T; t2++) {
                float daw = 0.0f;
                for (int k = 0; k < hd; k++) {
                    float dc = d_ctx[t1*D + h*hd + k];
                    float vv = qkv[t2*3*D + 2*D + h*hd + k];
                    daw += dc * vv;
                    d_qkv[t2*3*D + 2*D + h*hd + k] +=
                        aw[h*T*T + t1*T + t2] * dc;        /* d_V */
                }
                tmp[t1*T + t2] = daw;
            }
        }
        /* 2. Softmax backward */
        for (int t1 = 0; t1 < T; t1++) {
            float dot = 0.0f;
            for (int t2 = 0; t2 < T; t2++)
                dot += tmp[t1*T+t2] * aw[h*T*T + t1*T + t2];
            for (int t2 = 0; t2 < T; t2++)
                tmp[t1*T+t2] = aw[h*T*T + t1*T + t2] * (tmp[t1*T+t2] - dot);
        }
        /* 3. Score backward → d_Q, d_K */
        for (int t1 = 0; t1 < T; t1++) {
            for (int t2 = 0; t2 < T; t2++) {
                float ds = tmp[t1*T+t2] * scale;
                if (ds == 0.0f) continue;
                for (int k = 0; k < hd; k++) {
                    d_qkv[t1*3*D + h*hd + k]     += ds * qkv[t2*3*D + D + h*hd + k]; /* d_Q */
                    d_qkv[t2*3*D + D + h*hd + k]  += ds * qkv[t1*3*D + h*hd + k];     /* d_K */
                }
            }
        }
    }
}

/* ========================================================================== */
/*  Model                                                                     */
/* ========================================================================== */

typedef struct {
    ParamLayout lay;
    float *params;      /* all weights                  */
    float *grads;       /* all gradients                */
    float *adam_m;      /* Adam first moment            */
    float *adam_v;      /* Adam second moment           */
    ActCache act;
    Scratch scr;
} Model;

static void init_model(Model *m) {
    m->lay = compute_layout();
    int n = m->lay.total;

    m->params = malloc_check((size_t)n * sizeof(float));
    m->grads  = malloc_check((size_t)n * sizeof(float));
    m->adam_m = malloc_check((size_t)n * sizeof(float));
    m->adam_v = malloc_check((size_t)n * sizeof(float));
    m->act    = alloc_act();
    m->scr    = alloc_scratch();

    ParamLayout *L = &m->lay;
    float *p = m->params;

    /* Token embeddings ~ N(0, 0.02) */
    for (int i = 0; i < VOCAB_SIZE*EMBED_DIM; i++)
        p[L->token_emb + i] = rand_normal() * 0.02f;
    /* Position embeddings ~ N(0, 0.02) */
    for (int i = 0; i < CTX_LEN*EMBED_DIM; i++)
        p[L->pos_emb + i] = rand_normal() * 0.02f;

    float res_scale = 1.0f / sqrtf(2.0f * NUM_LAYERS);

    for (int l = 0; l < NUM_LAYERS; l++) {
        /* LN gammas = 1 (betas = 0 from calloc) */
        for (int d = 0; d < EMBED_DIM; d++) p[L->ln1_g[l]+d] = 1.0f;
        for (int d = 0; d < EMBED_DIM; d++) p[L->ln2_g[l]+d] = 1.0f;

        /* QKV projection — Xavier */
        { float s = sqrtf(2.0f / (EMBED_DIM + 3.0f*EMBED_DIM));
          for (int i = 0; i < EMBED_DIM*3*EMBED_DIM; i++)
              p[L->qkv_w[l]+i] = rand_normal() * s; }

        /* Attention output projection — Xavier × residual scale */
        { float s = sqrtf(2.0f / (2.0f*EMBED_DIM)) * res_scale;
          for (int i = 0; i < EMBED_DIM*EMBED_DIM; i++)
              p[L->out_w[l]+i] = rand_normal() * s; }

        /* FF up — Xavier */
        { float s = sqrtf(2.0f / (EMBED_DIM + (float)FF_DIM));
          for (int i = 0; i < EMBED_DIM*FF_DIM; i++)
              p[L->ffu_w[l]+i] = rand_normal() * s; }

        /* FF down — Xavier × residual scale */
        { float s = sqrtf(2.0f / (FF_DIM + (float)EMBED_DIM)) * res_scale;
          for (int i = 0; i < FF_DIM*EMBED_DIM; i++)
              p[L->ffd_w[l]+i] = rand_normal() * s; }
    }
    /* Final LN gamma = 1 */
    for (int d = 0; d < EMBED_DIM; d++) p[L->fln_g+d] = 1.0f;
    /* LM head ~ N(0, 0.02) */
    for (int i = 0; i < EMBED_DIM*VOCAB_SIZE; i++)
        p[L->lmh_w+i] = rand_normal() * 0.02f;
}

static void free_model(Model *m) {
    free(m->params); free(m->grads); free(m->adam_m); free(m->adam_v);
    free_act(&m->act); free_scratch(&m->scr);
}

/* ========================================================================== */
/*  Full Forward Pass                                                         */
/* ========================================================================== */

static float model_forward(Model *m, const int *inp, const int *tgt) {
    float *P = m->params;
    ParamLayout *L = &m->lay;
    ActCache *a = &m->act;
    int T = CTX_LEN, D = EMBED_DIM, H = NUM_HEADS, V = VOCAB_SIZE, F = FF_DIM;

    /* 1. Token + Position Embedding */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++)
            a->embedded[t*D+d] = P[L->token_emb + inp[t]*D + d]
                                + P[L->pos_emb  + t*D + d];

    /* 2. Transformer layers */
    for (int l = 0; l < NUM_LAYERS; l++) {
        float *x = (l == 0) ? a->embedded : a->res2 + (l-1)*T*D;

        /* LN1 */
        layernorm_fwd(a->ln1_out + l*T*D, a->ln1_mean + l*T, a->ln1_rstd + l*T,
                      x, P + L->ln1_g[l], P + L->ln1_b[l], T, D);
        /* QKV projection */
        matmul_fwd(a->qkv + l*T*3*D, a->ln1_out + l*T*D,
                   P + L->qkv_w[l], P + L->qkv_b[l], T, D, 3*D);
        /* Multi-head attention */
        attention_fwd(a->attn_ctx + l*T*D, a->attn_w + l*H*T*T,
                      a->qkv + l*T*3*D, T, D, H);
        /* Output projection + residual */
        matmul_fwd(a->res1 + l*T*D, a->attn_ctx + l*T*D,
                   P + L->out_w[l], P + L->out_b[l], T, D, D);
        for (int i = 0; i < T*D; i++)
            a->res1[l*T*D + i] += x[i];

        /* LN2 */
        layernorm_fwd(a->ln2_out + l*T*D, a->ln2_mean + l*T, a->ln2_rstd + l*T,
                      a->res1 + l*T*D, P + L->ln2_g[l], P + L->ln2_b[l], T, D);
        /* FF up */
        matmul_fwd(a->ff_pre + l*T*F, a->ln2_out + l*T*D,
                   P + L->ffu_w[l], P + L->ffu_b[l], T, D, F);
        /* GELU */
        for (int i = 0; i < T*F; i++)
            a->ff_post[l*T*F + i] = gelu_scalar(a->ff_pre[l*T*F + i]);
        /* FF down + residual */
        matmul_fwd(a->res2 + l*T*D, a->ff_post + l*T*F,
                   P + L->ffd_w[l], P + L->ffd_b[l], T, F, D);
        for (int i = 0; i < T*D; i++)
            a->res2[l*T*D + i] += a->res1[l*T*D + i];
    }

    /* 3. Final LayerNorm */
    float *last_res = a->res2 + (NUM_LAYERS-1)*T*D;
    layernorm_fwd(a->fln_out, a->fln_mean, a->fln_rstd,
                  last_res, P + L->fln_g, P + L->fln_b, T, D);

    /* 4. LM head (no bias) → logits */
    matmul_fwd(a->logits, a->fln_out, P + L->lmh_w, NULL, T, D, V);

    /* 5. Softmax → probs */
    for (int t = 0; t < T; t++) {
        float mx = -1e30f;
        for (int c = 0; c < V; c++)
            if (a->logits[t*V+c] > mx) mx = a->logits[t*V+c];
        float s = 0.0f;
        for (int c = 0; c < V; c++) {
            a->probs[t*V+c] = expf(a->logits[t*V+c] - mx);
            s += a->probs[t*V+c];
        }
        for (int c = 0; c < V; c++) a->probs[t*V+c] /= s;
    }

    /* 6. Cross-entropy loss */
    if (!tgt) return 0.0f;
    float loss = 0.0f;
    for (int t = 0; t < T; t++)
        loss -= logf(a->probs[t*V + tgt[t]] + 1e-10f);
    return loss / T;
}

/* ========================================================================== */
/*  Full Backward Pass                                                        */
/* ========================================================================== */

static void model_backward(Model *m, const int *inp, const int *tgt) {
    float *P = m->params, *G = m->grads;
    ParamLayout *L = &m->lay;
    ActCache *a = &m->act;
    Scratch *s = &m->scr;
    int T = CTX_LEN, D = EMBED_DIM, H = NUM_HEADS, V = VOCAB_SIZE, F = FF_DIM;

    /*
     * Gradient naming:
     *   b0 = (T*V) initially d_logits, then reused for LN backward
     *   b1 = (T*D) main gradient flowing backward (d_residual)
     *   b2 = (T*D) temp
     *   b3 = (T*F) d_ff / d_qkv  (F >= 3D)
     *   b4 = (T*T) per-head attention scratch
     */

    /* d_logits = probs - one_hot(target), averaged over T */
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < V; c++)
            s->b0[t*V+c] = a->probs[t*V+c] / T;
        s->b0[t*V + tgt[t]] -= 1.0f / T;
    }

    /* Backward through LM head: logits = fln_out @ lmh_w */
    matmul_bwd(s->b0, a->fln_out, P + L->lmh_w,
               s->b2, G + L->lmh_w, NULL, T, D, V);
    /* b2 = d_fln_out */

    /* Backward through final LN */
    float *last_res = a->res2 + (NUM_LAYERS-1)*T*D;
    layernorm_bwd(s->b1, G + L->fln_g, G + L->fln_b,
                  s->b2, last_res, a->fln_mean, a->fln_rstd,
                  P + L->fln_g, T, D);
    /* b1 = d_residual (w.r.t. last layer output) */

    /* Backward through transformer layers (reverse order) */
    for (int l = NUM_LAYERS - 1; l >= 0; l--) {
        float *x = (l == 0) ? a->embedded : a->res2 + (l-1)*T*D;

        /* ---- FFN backward ---- */
        /* ff_down: res2 partially = ff_post @ ffd_w + ffd_b (then +res1) */
        matmul_bwd(s->b1, a->ff_post + l*T*F, P + L->ffd_w[l],
                   s->b3, G + L->ffd_w[l], G + L->ffd_b[l], T, F, D);
        /* b3 = d_ff_post */

        /* GELU backward */
        for (int i = 0; i < T*F; i++)
            s->b3[i] *= gelu_deriv(a->ff_pre[l*T*F + i]);
        /* b3 = d_ff_pre */

        /* ff_up: ff_pre = ln2_out @ ffu_w + ffu_b */
        matmul_bwd(s->b3, a->ln2_out + l*T*D, P + L->ffu_w[l],
                   s->b2, G + L->ffu_w[l], G + L->ffu_b[l], T, D, F);
        /* b2 = d_ln2_out */

        /* LN2 backward → d goes into b0 (reusing the large buffer) */
        layernorm_bwd(s->b0, G + L->ln2_g[l], G + L->ln2_b[l],
                      s->b2, a->res1 + l*T*D, a->ln2_mean + l*T,
                      a->ln2_rstd + l*T, P + L->ln2_g[l], T, D);
        /* b0[0..T*D-1] = d_from_ln2 */

        /* Accumulate skip:  d_res1 = d_res2 (b1) + d_from_ln2 (b0) */
        for (int i = 0; i < T*D; i++) s->b1[i] += s->b0[i];

        /* ---- Attention backward ---- */
        /* Output projection: res1 partially = attn_ctx @ out_w + out_b */
        matmul_bwd(s->b1, a->attn_ctx + l*T*D, P + L->out_w[l],
                   s->b2, G + L->out_w[l], G + L->out_b[l], T, D, D);
        /* b2 = d_context */

        /* Multi-head attention backward */
        attention_bwd(s->b3, s->b2, a->qkv + l*T*3*D,
                      a->attn_w + l*H*T*T, s->b4, T, D, H);
        /* b3 = d_qkv */

        /* QKV projection: qkv = ln1_out @ qkv_w + qkv_b */
        matmul_bwd(s->b3, a->ln1_out + l*T*D, P + L->qkv_w[l],
                   s->b2, G + L->qkv_w[l], G + L->qkv_b[l], T, D, 3*D);
        /* b2 = d_ln1_out */

        /* LN1 backward → d into b0 */
        layernorm_bwd(s->b0, G + L->ln1_g[l], G + L->ln1_b[l],
                      s->b2, x, a->ln1_mean + l*T,
                      a->ln1_rstd + l*T, P + L->ln1_g[l], T, D);

        /* Accumulate skip:  d_x = d_res1 (b1) + d_from_ln1 (b0) */
        for (int i = 0; i < T*D; i++) s->b1[i] += s->b0[i];
        /* b1 = gradient w.r.t. this layer's input */
    }

    /* Embedding backward */
    for (int t = 0; t < T; t++)
        for (int d = 0; d < D; d++) {
            G[L->token_emb + inp[t]*D + d] += s->b1[t*D+d];
            G[L->pos_emb   + t*D + d]      += s->b1[t*D+d];
        }
}

/* ========================================================================== */
/*  AdamW Optimizer                                                           */
/* ========================================================================== */

static void adamw_step(Model *m, float lr, uint64_t step) {
    int n = m->lay.total;
    float bc1 = 1.0f - powf(BETA1, (float)step);
    float bc2 = 1.0f - powf(BETA2, (float)step);

    for (int i = 0; i < n; i++) {
        float g = m->grads[i] / GRAD_ACCUM_STEPS; /* average over accumulation */
        m->adam_m[i] = BETA1 * m->adam_m[i] + (1.0f - BETA1) * g;
        m->adam_v[i] = BETA2 * m->adam_v[i] + (1.0f - BETA2) * g * g;
        float mh = m->adam_m[i] / bc1;
        float vh = m->adam_v[i] / bc2;
        m->params[i] -= lr * (mh / (sqrtf(vh) + ADAM_EPS) + WEIGHT_DECAY * m->params[i]);
    }
}

/* ========================================================================== */
/*  Data Loading                                                              */
/* ========================================================================== */

static char *load_text(const char *path, int *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc_check((size_t)(sz + 1));
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = '\0';
    fclose(f);
    *out_len = (int)rd;
    return buf;
}

/*
 * Mean loss over VAL_WINDOWS evenly spaced fixed windows in the validation
 * slice.  Forward-only and does not touch the training RNG.
 */
static float eval_validation(Model *m, const char *text, int val_start,
                             int val_len) {
    int inp[CTX_LEN], tgt[CTX_LEN];
    int span = val_len - (CTX_LEN + 1);
    float total = 0.0f;
    for (int w = 0; w < VAL_WINDOWS; w++) {
        int offset = (VAL_WINDOWS > 1 && span > 0)
                   ? (int)((long long)w * span / (VAL_WINDOWS - 1))
                   : 0;
        int start = val_start + offset;
        for (int t = 0; t < CTX_LEN; t++) {
            inp[t] = (unsigned char)text[start + t];
            tgt[t] = (unsigned char)text[start + t + 1];
        }
        total += model_forward(m, inp, tgt);
    }
    return total / (float)VAL_WINDOWS;
}

/* ========================================================================== */
/*  Text Generation                                                           */
/* ========================================================================== */

/* Fill tokens with the prompt, keeping only the last CTX_LEN bytes. */
static int prompt_to_tokens(const char *prompt, int *tokens) {
    int full_len = (int)strlen(prompt);
    int plen = full_len;
    const char *src = prompt;
    if (plen > CTX_LEN) {
        src += plen - CTX_LEN;
        plen = CTX_LEN;
    }
    for (int i = 0; i < plen; i++)
        tokens[i] = (unsigned char)src[i];
    return plen;
}

/* Pick the next byte: greedy argmax for temp <= 0, otherwise sampling. */
static int sample_next(const float *logits, float temp) {
    if (temp <= 0.0f) {
        int best = 0;
        for (int c = 1; c < VOCAB_SIZE; c++)
            if (logits[c] > logits[best]) best = c;
        return best;
    }

    float scaled[VOCAB_SIZE];
    float probs[VOCAB_SIZE];
    float mx = -1e30f;
    for (int c = 0; c < VOCAB_SIZE; c++) {
        scaled[c] = logits[c] / temp;
        if (scaled[c] > mx) mx = scaled[c];
    }
    float sm = 0.0f;
    for (int c = 0; c < VOCAB_SIZE; c++) {
        probs[c] = expf(scaled[c] - mx);
        sm += probs[c];
    }
    for (int c = 0; c < VOCAB_SIZE; c++) probs[c] /= sm;

    float r = rand_float(), cum = 0.0f;
    int next = VOCAB_SIZE - 1;
    for (int c = 0; c < VOCAB_SIZE; c++) {
        cum += probs[c];
        if (r < cum) { next = c; break; }
    }
    return next;
}

static void generate(Model *m, const char *prompt, int max_tok, float temp) {
    int tokens[CTX_LEN];
    memset(tokens, 0, sizeof(tokens));

    int cur = prompt_to_tokens(prompt, tokens);
    if (cur == 0) { tokens[0] = '\n'; cur = 1; }

    printf("%s", prompt);

    for (int i = 0; i < max_tok; i++) {
        model_forward(m, tokens, NULL);

        /* Use logits at the last real position for the next byte */
        const float *logits = m->act.logits + (cur - 1) * VOCAB_SIZE;
        int next = sample_next(logits, temp);

        putchar(next);
        fflush(stdout);

        /* Append or shift */
        if (cur < CTX_LEN) {
            tokens[cur++] = next;
        } else {
            for (int j = 0; j < CTX_LEN - 1; j++) tokens[j] = tokens[j+1];
            tokens[CTX_LEN - 1] = next;
        }
    }
    printf("\n");
}

/* ========================================================================== */
/*  Checkpoint Save / Load                                                    */
/* ========================================================================== */

#define CKPT_MAGIC   0x4D475054  /* "MGPT" */
#define CKPT_VERSION 2

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

/* True if both paths refer to the same existing file. */
static int same_file(const char *a, const char *b) {
    if (strcmp(a, b) == 0) return 1;
#ifdef _WIN32
    char *fa = _fullpath(NULL, a, 0);
    char *fb = _fullpath(NULL, b, 0);
    int same = (fa && fb && _stricmp(fa, fb) == 0);
    free(fa); free(fb);
    return same;
#else
    struct stat sa, sb;
    return stat(a, &sa) == 0 && stat(b, &sb) == 0 &&
           sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
#endif
}

static int read_exact(FILE *f, void *p, size_t size, size_t n) {
    return fread(p, size, n, f) == n;
}

static int write_exact(FILE *f, const void *p, size_t size, size_t n) {
    return fwrite(p, size, n, f) == n;
}

/* Replace dst with src via rename; Windows rename cannot overwrite. */
static int replace_file(const char *src, const char *dst) {
#ifdef _WIN32
    if (rename(src, dst) == 0) return 1;
    remove(dst);
#endif
    if (rename(src, dst) == 0) return 1;
    perror("rename");
    remove(src);
    return 0;
}

/*
 * Version 2 format (native binary):
 *   int magic, int version, int hp[6], int nparams, uint64_t step,
 *   float params[nparams], float adam_m[nparams], float adam_v[nparams]
 * Version 1 (legacy, weights-only):
 *   int magic, int hp[6], int nparams, float params[nparams]
 */
static int save_ckpt(const Model *m, const char *path, uint64_t step) {
    size_t path_len = strlen(path);
    char *tmp = malloc_check(path_len + 5); /* "<path>.tmp" */
    snprintf(tmp, path_len + 5, "%s.tmp", path);

    FILE *f = fopen(tmp, "wb");
    if (!f) {
        fprintf(stderr, "save_ckpt: cannot open %s: %s\n", tmp, strerror(errno));
        free(tmp);
        return 0;
    }

    int magic = CKPT_MAGIC;
    int version = CKPT_VERSION;
    int hp[6] = {VOCAB_SIZE, CTX_LEN, EMBED_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM};
    int np = m->lay.total;
    size_t n = (size_t)np;
    int ok = write_exact(f, &magic, sizeof(magic), 1) &&
             write_exact(f, &version, sizeof(version), 1) &&
             write_exact(f, hp, sizeof(hp[0]), 6) &&
             write_exact(f, &np, sizeof(np), 1) &&
             write_exact(f, &step, sizeof(step), 1) &&
             write_exact(f, m->params, sizeof(float), n) &&
             write_exact(f, m->adam_m, sizeof(float), n) &&
             write_exact(f, m->adam_v, sizeof(float), n);
    if (fclose(f) != 0) ok = 0;

    if (!ok) {
        fprintf(stderr, "save_ckpt: write failed for %s\n", tmp);
        remove(tmp);
        free(tmp);
        return 0;
    }
    if (!replace_file(tmp, path)) {
        fprintf(stderr, "save_ckpt: could not replace %s\n", path);
        free(tmp);
        return 0;
    }
    double kb = (double)(9*sizeof(int) + sizeof(uint64_t) +
                         3*n*sizeof(float)) / 1024.0;
    printf("  [checkpoint] %s  (step %llu, %d params, %.2f KB)\n", path,
           (unsigned long long)step, np, kb);
    free(tmp);
    return 1;
}

static int load_ckpt(Model *m, const char *path, uint64_t *step_out,
                     int *legacy_out) {
    if (step_out) *step_out = 0;
    if (legacy_out) *legacy_out = 0;

    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 0; }

    int magic;
    if (!read_exact(f, &magic, sizeof(magic), 1) || magic != CKPT_MAGIC) {
        fprintf(stderr, "Bad or truncated checkpoint: %s\n", path);
        fclose(f); return 0;
    }

    int first, version;
    if (!read_exact(f, &first, sizeof(first), 1)) {
        fprintf(stderr, "Truncated checkpoint header: %s\n", path);
        fclose(f); return 0;
    }
    int hp[6];
    if (first == CKPT_VERSION) {
        version = CKPT_VERSION;
        if (!read_exact(f, hp, sizeof(hp[0]), 6)) {
            fprintf(stderr, "Truncated checkpoint header: %s\n", path);
            fclose(f); return 0;
        }
    } else if (first == VOCAB_SIZE) {
        version = 1;
        hp[0] = first;
        if (!read_exact(f, &hp[1], sizeof(hp[0]), 5)) {
            fprintf(stderr, "Truncated checkpoint header: %s\n", path);
            fclose(f); return 0;
        }
    } else {
        fprintf(stderr, "Unsupported checkpoint version/architecture: %s\n",
                path);
        fclose(f); return 0;
    }

    if (hp[0]!=VOCAB_SIZE || hp[1]!=CTX_LEN || hp[2]!=EMBED_DIM ||
        hp[3]!=NUM_HEADS  || hp[4]!=NUM_LAYERS || hp[5]!=FF_DIM) {
        fprintf(stderr, "Checkpoint arch mismatch\n"); fclose(f); return 0;
    }

    int np;
    if (!read_exact(f, &np, sizeof(np), 1)) {
        fprintf(stderr, "Truncated checkpoint: missing parameter count\n");
        fclose(f); return 0;
    }
    if (np != m->lay.total) {
        fprintf(stderr, "Checkpoint parameter count mismatch: got %d, expected %d\n",
                np, m->lay.total);
        fclose(f); return 0;
    }

    uint64_t step = 0;
    if (version == CKPT_VERSION && !read_exact(f, &step, sizeof(step), 1)) {
        fprintf(stderr, "Truncated checkpoint: missing step count\n");
        fclose(f); return 0;
    }

    size_t n = (size_t)np;
    if (!read_exact(f, m->params, sizeof(float), n)) {
        fprintf(stderr, "Truncated checkpoint data: %s\n", path);
        fclose(f); return 0;
    }
    if (version == CKPT_VERSION) {
        if (!read_exact(f, m->adam_m, sizeof(float), n) ||
            !read_exact(f, m->adam_v, sizeof(float), n)) {
            fprintf(stderr, "Truncated checkpoint optimizer state: %s\n", path);
            fclose(f); return 0;
        }
    } else {
        /* Legacy weights-only checkpoint: start Adam from zero. */
        memset(m->adam_m, 0, n * sizeof(float));
        memset(m->adam_v, 0, n * sizeof(float));
    }
    fclose(f);

    if (version == 1) {
        if (legacy_out) *legacy_out = 1;
        printf("  Loaded legacy weights-only checkpoint: %s\n", path);
    } else {
        if (step_out) *step_out = step;
        printf("  Loaded checkpoint: %s (step %llu)\n", path,
               (unsigned long long)step);
    }
    return 1;
}

/* ========================================================================== */
/*  Main                                                                      */
/* ========================================================================== */

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);

    if (argc < 2) {
        printf("\n");
        printf("  ============================================\n");
        printf("   Mini GPT  -  From Scratch in Pure C\n");
        printf("  ============================================\n\n");
        printf("  Usage:\n");
        printf("    minigpt train <input.txt> [steps] [lr] [--resume file] [--out file] [--force]\n");
        printf("    minigpt generate <checkpoint.bin> [prompt] [length] [temp]\n\n");
        printf("  Architecture:\n");
        printf("    Embed dim: %d   Heads: %d   Layers: %d\n", EMBED_DIM, NUM_HEADS, NUM_LAYERS);
        printf("    Context:  %d   Vocab: %d   FFN: %d\n", CTX_LEN, VOCAB_SIZE, FF_DIM);
        printf("\n");
        return 0;
    }

    rng_seed((uint64_t)time(NULL));

    /* ------------------------------------------------------------------ */
    /*  TRAIN                                                             */
    /* ------------------------------------------------------------------ */
    if (strcmp(argv[1], "train") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: minigpt train <input.txt> [steps] [lr]"
                            " [--resume file] [--out file] [--force]\n");
            return 1;
        }

        const char *input_path = argv[2];
        const char *resume_path = NULL;
        const char *out_path = "checkpoint.bin";
        int steps = DEFAULT_STEPS;
        float lr = DEFAULT_LR;
        int force = 0;
        int positional = 0;
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--resume") == 0) {
                if (++i >= argc) {
                    fprintf(stderr, "Missing file after --resume\n");
                    return 1;
                }
                resume_path = argv[i];
            } else if (strcmp(argv[i], "--out") == 0) {
                if (++i >= argc) {
                    fprintf(stderr, "Missing file after --out\n");
                    return 1;
                }
                out_path = argv[i];
            } else if (strcmp(argv[i], "--force") == 0) {
                force = 1;
            } else if (argv[i][0] == '-' && argv[i][1] == '-') {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                return 1;
            } else if (positional == 0) {
                steps = atoi(argv[i]); positional++;
            } else if (positional == 1) {
                lr = (float)atof(argv[i]); positional++;
            } else {
                fprintf(stderr, "Too many arguments: %s\n", argv[i]);
                return 1;
            }
        }
        if (steps <= 0) {
            fprintf(stderr, "steps must be positive\n");
            return 1;
        }

        /* Load data: first 90% trains, last 10% validates. */
        int text_len = 0;
        char *text = load_text(input_path, &text_len);
        if (!text) return 1;
        int train_len = (int)((long long)text_len * 9 / 10);
        int val_len = text_len - train_len;
        if (train_len < CTX_LEN + 1 || val_len < CTX_LEN + 1) {
            fprintf(stderr, "Text too short for train/validation split:"
                            " need >= %d chars in each split, got %d train"
                            " and %d validation (total %d)\n",
                    CTX_LEN + 1, train_len, val_len, text_len);
            free(text); return 1;
        }

        /* Never overwrite an existing output unless it is the resumed file. */
        if (!force && file_exists(out_path) &&
            !(resume_path && same_file(out_path, resume_path))) {
            fprintf(stderr, "Refusing to overwrite existing output file '%s'"
                            " (use --force or a different --out)\n", out_path);
            free(text);
            return 1;
        }

        /* Init model */
        Model m;
        init_model(&m);

        uint64_t start_step = 0;
        int legacy = 0;
        if (resume_path) {
            if (!load_ckpt(&m, resume_path, &start_step, &legacy)) {
                free_model(&m); free(text); return 1;
            }
            if (legacy) {
                fprintf(stderr, "WARNING: %s is a weights-only checkpoint;"
                                " Adam state starts at zero and step count at 0."
                                " It predates the validation split and may have"
                                " trained on the held-out 10%%.\n",
                        resume_path);
            }
        }

        printf("\n");
        printf("  ============================================\n");
        printf("   Mini GPT  -  Training\n");
        printf("  ============================================\n");
        printf("  Data:       %s (%d chars: %d train / %d val)\n",
               input_path, text_len, train_len, val_len);
        if (resume_path)
            printf("  Resume:     %s (step %llu)\n", resume_path,
                   (unsigned long long)start_step);
        printf("  Out:        %s\n", out_path);
        printf("  Steps:      %d additional (through step %llu)\n", steps,
               (unsigned long long)(start_step + (uint64_t)steps));
        printf("  LR:         %.1e\n", lr);
        printf("  Grad accum: %d\n", GRAD_ACCUM_STEPS);
        printf("  Parameters: %d  (%.2f KB)\n", m.lay.total,
               (float)(m.lay.total*4)/1024.0f);
        printf("  ============================================\n\n");

        float avg_loss = 0.0f;
        clock_t t0 = clock();
        int save_failed = 0;

        for (int i = 1; i <= steps; i++) {
            uint64_t gstep = start_step + (uint64_t)i;
            memset(m.grads, 0, (size_t)m.lay.total * sizeof(float));
            float batch_loss = 0.0f;

            for (int ga = 0; ga < GRAD_ACCUM_STEPS; ga++) {
                /* Sample random subsequence of length CTX_LEN + 1 */
                int start = rand_int(train_len - CTX_LEN);
                int inp_tok[CTX_LEN], tgt_tok[CTX_LEN];
                for (int t = 0; t < CTX_LEN; t++) {
                    inp_tok[t] = (unsigned char)text[start + t];
                    tgt_tok[t] = (unsigned char)text[start + t + 1];
                }

                float loss = model_forward(&m, inp_tok, tgt_tok);
                batch_loss += loss / GRAD_ACCUM_STEPS;
                model_backward(&m, inp_tok, tgt_tok);
            }

            adamw_step(&m, lr, gstep);

            avg_loss = (i == 1) ? batch_loss : 0.95f*avg_loss + 0.05f*batch_loss;

            if (i == 1 || gstep % PRINT_INTERVAL == 0) {
                double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
                printf("  step %5llu/%llu | loss %.4f | avg %.4f | %.1fs\n",
                       (unsigned long long)gstep,
                       (unsigned long long)(start_step + (uint64_t)steps),
                       batch_loss, avg_loss, elapsed);
            }

            if (gstep % VAL_INTERVAL == 0) {
                float val_loss = eval_validation(&m, text, train_len, val_len);
                printf("  step %5llu | val loss %.4f (fixed %d windows, last 10%%)\n",
                       (unsigned long long)gstep, val_loss, VAL_WINDOWS);
            }

            if (gstep % GEN_INTERVAL == 0) {
                printf("\n  --- sample (step %llu) ---\n  ",
                       (unsigned long long)gstep);
                generate(&m, " ", 200, 0.8f);
                printf("  ---\n\n");
            }

            if (gstep % SAVE_INTERVAL == 0 || i == steps) {
                if (!save_ckpt(&m, out_path, gstep)) {
                    save_failed = 1;
                    break;
                }
            }
        }

        double total_sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
        if (!save_failed) {
            printf("\n  Done! Total time: %.1f seconds\n", total_sec);
            printf("  Final avg loss: %.4f\n\n", avg_loss);
        }

        free(text);
        free_model(&m);
        if (save_failed) return 1;

    /* ------------------------------------------------------------------ */
    /*  GENERATE                                                          */
    /* ------------------------------------------------------------------ */
    } else if (strcmp(argv[1], "generate") == 0) {
        if (argc < 3) {
            fprintf(stderr, "Usage: minigpt generate <checkpoint.bin>"
                            " [prompt] [length] [temperature]\n");
            return 1;
        }

        Model m;
        init_model(&m);
        if (!load_ckpt(&m, argv[2], NULL, NULL)) { free_model(&m); return 1; }

        const char *prompt = (argc > 3) ? argv[3] : "\n";
        int length         = (argc > 4) ? atoi(argv[4]) : 500;
        float temp         = (argc > 5) ? (float)atof(argv[5]) : 0.8f;

        printf("\n  Generating %d characters (temp=%.2f)...\n\n", length, temp);
        generate(&m, prompt, length, temp);
        printf("\n");

        free_model(&m);

    } else {
        fprintf(stderr, "Unknown command: %s\n", argv[1]);
        return 1;
    }

    return 0;
}
