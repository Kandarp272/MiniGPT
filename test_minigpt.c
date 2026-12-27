/*
 * test_minigpt.c — numerical gradient checks and regression tests.
 *
 * Includes minigpt.c in this translation unit (with main renamed) so the
 * static forward/backward primitives can be tested directly against central
 * finite differences.  Build/run with `make test`.
 */
#define main minigpt_cli_main
#include "minigpt.c"
#undef main

static int test_failures = 0;

#define T_CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        test_failures++; \
    } \
} while (0)

static float det_uniform(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return (float)((int)((*state >> 8) & 0xFFFFu) - 32768) / 32768.0f;
}

static int grad_mismatch(double analytic, double numeric, double atol,
                         double rtol) {
    return fabs(analytic - numeric) > atol + rtol * fabs(numeric);
}

/* ------------------------------------------------------------------------- */
/*  Component gradient checks                                                */
/* ------------------------------------------------------------------------- */

enum { MM_M = 3, MM_K = 4, MM_N = 5 };

static double mm_loss(const float *inp, const float *w, const float *bias,
                      const float *dout, int M, int K, int N) {
    float out[MM_M * MM_N];
    matmul_fwd(out, inp, w, bias, M, K, N);
    double sum = 0.0;
    for (int i = 0; i < M*N; i++) sum += (double)dout[i] * out[i];
    return sum;
}

/* Covers the FFN up/down projections and the LM output head matmuls. */
static void test_matmul_grad(void) {
    float inp[MM_M*MM_K], w[MM_K*MM_N], bias[MM_N], dout[MM_M*MM_N];
    float d_inp[MM_M*MM_K], d_w[MM_K*MM_N], d_bias[MM_N], out[MM_M*MM_N];
    uint32_t st = 7;
    for (int i = 0; i < MM_M*MM_K; i++) inp[i] = det_uniform(&st);
    for (int i = 0; i < MM_K*MM_N; i++) w[i] = det_uniform(&st);
    for (int i = 0; i < MM_N; i++) bias[i] = det_uniform(&st);
    for (int i = 0; i < MM_M*MM_N; i++) dout[i] = det_uniform(&st);

    matmul_fwd(out, inp, w, bias, MM_M, MM_K, MM_N);
    memset(d_w, 0, sizeof(d_w));
    memset(d_bias, 0, sizeof(d_bias));
    matmul_bwd(dout, inp, w, d_inp, d_w, d_bias, MM_M, MM_K, MM_N);

    const float eps = 1e-2f;
    int bad = 0;
    for (int i = 0; i < MM_M*MM_K; i++) {
        float old = inp[i];
        inp[i] = old + eps; double lp = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        inp[i] = old - eps; double lm = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        inp[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_inp[i], num, 1e-4, 1e-3)) bad++;
    }
    for (int i = 0; i < MM_K*MM_N; i++) {
        float old = w[i];
        w[i] = old + eps; double lp = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        w[i] = old - eps; double lm = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        w[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_w[i], num, 1e-4, 1e-3)) bad++;
    }
    for (int i = 0; i < MM_N; i++) {
        float old = bias[i];
        bias[i] = old + eps; double lp = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        bias[i] = old - eps; double lm = mm_loss(inp, w, bias, dout, MM_M, MM_K, MM_N);
        bias[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_bias[i], num, 1e-4, 1e-3)) bad++;
    }
    T_CHECK(bad == 0, "matmul (bias) gradient mismatches: %d", bad);

    /* Same check with no bias (the LM head uses bias == NULL). */
    float d_inp2[MM_M*MM_K], d_w2[MM_K*MM_N];
    memset(d_w2, 0, sizeof(d_w2));
    matmul_bwd(dout, inp, w, d_inp2, d_w2, NULL, MM_M, MM_K, MM_N);
    bad = 0;
    for (int i = 0; i < MM_M*MM_K; i++) {
        float old = inp[i];
        inp[i] = old + eps; double lp = mm_loss(inp, w, NULL, dout, MM_M, MM_K, MM_N);
        inp[i] = old - eps; double lm = mm_loss(inp, w, NULL, dout, MM_M, MM_K, MM_N);
        inp[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_inp2[i], num, 1e-4, 1e-3)) bad++;
    }
    for (int i = 0; i < MM_K*MM_N; i++) {
        float old = w[i];
        w[i] = old + eps; double lp = mm_loss(inp, w, NULL, dout, MM_M, MM_K, MM_N);
        w[i] = old - eps; double lm = mm_loss(inp, w, NULL, dout, MM_M, MM_K, MM_N);
        w[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_w2[i], num, 1e-4, 1e-3)) bad++;
    }
    T_CHECK(bad == 0, "matmul (no bias) gradient mismatches: %d", bad);
}

static void test_gelu_grad(void) {
    const float xs[] = {-4.0f, -2.0f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 2.0f, 4.0f};
    const float eps = 1e-2f;
    int bad = 0;
    for (size_t i = 0; i < sizeof(xs)/sizeof(xs[0]); i++) {
        float x = xs[i];
        double num = ((double)gelu_scalar(x + eps) -
                      (double)gelu_scalar(x - eps)) / (2.0 * eps);
        double ana = gelu_deriv(x);
        if (grad_mismatch(ana, num, 1e-3, 5e-3)) bad++;
    }
    T_CHECK(bad == 0, "GELU derivative mismatches: %d", bad);
}

enum { LN_T = 4, LN_D = 7 };

static double ln_loss(const float *inp, const float *gamma, const float *beta,
                      const float *dout, int T, int D) {
    float out[LN_T*LN_D], mean[LN_T], rstd[LN_T];
    layernorm_fwd(out, mean, rstd, inp, gamma, beta, T, D);
    double sum = 0.0;
    for (int i = 0; i < T*D; i++) sum += (double)dout[i] * out[i];
    return sum;
}

static void test_layernorm_grad(void) {
    float inp[LN_T*LN_D], gamma[LN_D], beta[LN_D], dout[LN_T*LN_D];
    float out[LN_T*LN_D], mean[LN_T], rstd[LN_T];
    float d_inp[LN_T*LN_D], d_gamma[LN_D], d_beta[LN_D];
    uint32_t st = 19;
    for (int i = 0; i < LN_T*LN_D; i++) inp[i] = det_uniform(&st);
    for (int i = 0; i < LN_D; i++) { gamma[i] = det_uniform(&st); beta[i] = det_uniform(&st); }
    for (int i = 0; i < LN_T*LN_D; i++) dout[i] = det_uniform(&st);

    layernorm_fwd(out, mean, rstd, inp, gamma, beta, LN_T, LN_D);
    memset(d_gamma, 0, sizeof(d_gamma));
    memset(d_beta, 0, sizeof(d_beta));
    layernorm_bwd(d_inp, d_gamma, d_beta, dout, inp, mean, rstd,
                  gamma, LN_T, LN_D);

    const float eps = 1e-2f;
    int bad = 0;
    for (int i = 0; i < LN_T*LN_D; i++) {
        float old = inp[i];
        inp[i] = old + eps; double lp = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        inp[i] = old - eps; double lm = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        inp[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_inp[i], num, 2e-4, 5e-3)) bad++;
    }
    for (int i = 0; i < LN_D; i++) {
        float old = gamma[i];
        gamma[i] = old + eps; double lp = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        gamma[i] = old - eps; double lm = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        gamma[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_gamma[i], num, 2e-4, 5e-3)) bad++;
    }
    for (int i = 0; i < LN_D; i++) {
        float old = beta[i];
        beta[i] = old + eps; double lp = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        beta[i] = old - eps; double lm = ln_loss(inp, gamma, beta, dout, LN_T, LN_D);
        beta[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_beta[i], num, 2e-4, 5e-3)) bad++;
    }
    T_CHECK(bad == 0, "LayerNorm gradient mismatches: %d", bad);
}

enum { ATT_T = 5, ATT_D = 8, ATT_H = 2 };

static double att_loss(const float *qkv, const float *dctx,
                       int T, int D, int H) {
    float ctx[ATT_T*ATT_D], aw[ATT_H*ATT_T*ATT_T];
    attention_fwd(ctx, aw, qkv, T, D, H);
    double sum = 0.0;
    for (int i = 0; i < T*D; i++) sum += (double)dctx[i] * ctx[i];
    return sum;
}

static void test_attention_grad(void) {
    float qkv[ATT_T*3*ATT_D], dctx[ATT_T*ATT_D];
    float ctx[ATT_T*ATT_D], aw[ATT_H*ATT_T*ATT_T], tmp[ATT_T*ATT_T];
    float d_qkv[ATT_T*3*ATT_D];
    uint32_t st = 31;
    for (int i = 0; i < ATT_T*3*ATT_D; i++) qkv[i] = det_uniform(&st);
    for (int i = 0; i < ATT_T*ATT_D; i++) dctx[i] = det_uniform(&st);

    attention_fwd(ctx, aw, qkv, ATT_T, ATT_D, ATT_H);
    attention_bwd(d_qkv, dctx, qkv, aw, tmp, ATT_T, ATT_D, ATT_H);

    const float eps = 1e-2f;
    int bad = 0;
    for (int i = 0; i < ATT_T*3*ATT_D; i++) {
        float old = qkv[i];
        qkv[i] = old + eps;
        double lp = att_loss(qkv, dctx, ATT_T, ATT_D, ATT_H);
        qkv[i] = old - eps;
        double lm = att_loss(qkv, dctx, ATT_T, ATT_D, ATT_H);
        qkv[i] = old;
        double num = (lp - lm) / (2.0 * eps);
        if (grad_mismatch(d_qkv[i], num, 3e-4, 1e-2)) bad++;
    }
    T_CHECK(bad == 0, "attention gradient mismatches: %d", bad);
}

/* ------------------------------------------------------------------------- */
/*  Full-model sampled gradient check                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
    char label[48];
    int start;
    int count;
} GradGroup;

static int argmax_abs_grad(const float *g, int start, int count) {
    int best = start;
    float best_val = fabsf(g[start]);
    for (int i = 1; i < count; i++) {
        float v = fabsf(g[start + i]);
        if (v > best_val) { best_val = v; best = start + i; }
    }
    return best;
}

static void add_group(GradGroup *groups, int *ng, const char *label,
                      int start, int count) {
    snprintf(groups[*ng].label, sizeof(groups[*ng].label), "%s", label);
    groups[*ng].start = start;
    groups[*ng].count = count;
    (*ng)++;
}

static void test_full_model_grad(void) {
    Model m;
    rng_seed(0xC0FFEE123456789ULL);
    init_model(&m);

    int inp[CTX_LEN], tgt[CTX_LEN];
    for (int t = 0; t < CTX_LEN; t++) {
        inp[t] = (t * 37 + 11) & 255;
        tgt[t] = (t * 53 + 7) & 255;
    }
    memset(m.grads, 0, (size_t)m.lay.total * sizeof(float));
    model_forward(&m, inp, tgt);
    model_backward(&m, inp, tgt);

    ParamLayout *L = &m.lay;
    GradGroup groups[64];
    int ng = 0;
    add_group(groups, &ng, "token embeddings", L->token_emb, VOCAB_SIZE*EMBED_DIM);
    add_group(groups, &ng, "position embeddings", L->pos_emb, CTX_LEN*EMBED_DIM);

    int layers[2] = {0, NUM_LAYERS - 1};
    for (int li = 0; li < 2; li++) {
        int l = layers[li];
        char label[48];
#define ADD_LAYER_GROUP(field, name, count_expr) do { \
            snprintf(label, sizeof(label), "layer %d %s", l, name); \
            add_group(groups, &ng, label, L->field[l], count_expr); \
        } while (0)
        ADD_LAYER_GROUP(ln1_g, "ln1_g", EMBED_DIM);
        ADD_LAYER_GROUP(ln1_b, "ln1_b", EMBED_DIM);
        ADD_LAYER_GROUP(qkv_w, "qkv_w", EMBED_DIM*3*EMBED_DIM);
        ADD_LAYER_GROUP(qkv_b, "qkv_b", 3*EMBED_DIM);
        ADD_LAYER_GROUP(out_w, "out_w", EMBED_DIM*EMBED_DIM);
        ADD_LAYER_GROUP(out_b, "out_b", EMBED_DIM);
        ADD_LAYER_GROUP(ln2_g, "ln2_g", EMBED_DIM);
        ADD_LAYER_GROUP(ln2_b, "ln2_b", EMBED_DIM);
        ADD_LAYER_GROUP(ffu_w, "ffu_w", EMBED_DIM*FF_DIM);
        ADD_LAYER_GROUP(ffu_b, "ffu_b", FF_DIM);
        ADD_LAYER_GROUP(ffd_w, "ffd_w", FF_DIM*EMBED_DIM);
        ADD_LAYER_GROUP(ffd_b, "ffd_b", EMBED_DIM);
#undef ADD_LAYER_GROUP
    }
    add_group(groups, &ng, "final ln gamma", L->fln_g, EMBED_DIM);
    add_group(groups, &ng, "final ln beta", L->fln_b, EMBED_DIM);
    add_group(groups, &ng, "LM head (output head)", L->lmh_w, EMBED_DIM*VOCAB_SIZE);

    const float eps = 1e-2f;
    int bad = 0;
    for (int gi = 0; gi < ng; gi++) {
        int idx = argmax_abs_grad(m.grads, groups[gi].start, groups[gi].count);
        double ana = (double)m.grads[idx];
        float old = m.params[idx];
        m.params[idx] = old + eps;
        double lp = model_forward(&m, inp, tgt);
        m.params[idx] = old - eps;
        double lm = model_forward(&m, inp, tgt);
        m.params[idx] = old;
        double num = (lp - lm) / (2.0 * eps);
        double err = fabs(ana - num);
        double tol = 3e-4 + 3e-2 * fabs(num);
        if (err > tol) {
            if (bad < 5)
                fprintf(stderr, "  grad mismatch %s: idx %d analytic %.7g "
                                "numeric %.7g err %.3g\n",
                        groups[gi].label, idx, ana, num, err);
            bad++;
        }
    }
    T_CHECK(bad == 0, "full-model sampled gradient mismatches: %d/%d groups",
            bad, ng);
    free_model(&m);
}

/* ------------------------------------------------------------------------- */
/*  Behavior / state regression tests                                        */
/* ------------------------------------------------------------------------- */

static void test_prompt_last128(void) {
    char prompt[257];
    int tokens[CTX_LEN];
    for (int i = 0; i < 200; i++) prompt[i] = (char)('A' + (i % 26));
    prompt[200] = '\0';
    memset(tokens, 0, sizeof(tokens));
    int n = prompt_to_tokens(prompt, tokens);
    T_CHECK(n == CTX_LEN, "long prompt token count %d", n);
    int start = 200 - CTX_LEN;
    int bad = 0;
    for (int i = 0; i < CTX_LEN; i++)
        if (tokens[i] != (unsigned char)prompt[start + i]) bad++;
    T_CHECK(bad == 0, "long prompt did not keep the last 128 bytes (%d bad)", bad);

    n = prompt_to_tokens("hello", tokens);
    T_CHECK(n == 5 && tokens[0] == 'h' && tokens[4] == 'o',
            "short prompt handling wrong");
    n = prompt_to_tokens("", tokens);
    T_CHECK(n == 0, "empty prompt token count %d", n);
}

static void test_greedy_temp(void) {
    float logits[VOCAB_SIZE];
    for (int c = 0; c < VOCAB_SIZE; c++)
        logits[c] = -10.0f + 0.001f * (float)c;
    logits[200] = 7.5f;
    rng_seed(12345);
    uint64_t before = rng_state;
    int a = sample_next(logits, 0.0f);
    int b = sample_next(logits, -2.0f);
    T_CHECK(a == 200 && b == 200,
            "temperature <= 0 did not pick argmax 200 (got %d, %d)", a, b);
    T_CHECK(rng_state == before, "greedy sampling consumed the RNG");
}

static void test_validation_rng(void) {
    Model m;
    rng_seed(1);
    init_model(&m);
    char text[1400];
    for (int i = 0; i < 1400; i++) text[i] = (char)('a' + ((i * 7) % 26));

    rng_seed(999);
    uint64_t before = rng_state;
    float v1 = eval_validation(&m, text, 1260, 140);
    uint64_t after1 = rng_state;
    float v2 = eval_validation(&m, text, 1260, 140);
    uint64_t after2 = rng_state;
    T_CHECK(after1 == before && after2 == before,
            "eval_validation consumed training RNG");
    T_CHECK(isfinite(v1) && v1 == v2,
            "validation loss not finite/deterministic: %.8g %.8g", v1, v2);
    free_model(&m);
}

static void test_checkpoint_roundtrip(void) {
    const char *path = "test_minigpt_tmp_v2.bin";
    const char *lpath = "test_minigpt_tmp_v1.bin";
    remove(path);
    remove(lpath);

    Model m1;
    rng_seed(42);
    init_model(&m1);
    int n = m1.lay.total;
    for (int i = 0; i < n; i++) {
        m1.params[i] = (float)((i % 97) - 48) * 0.0125f;
        m1.adam_m[i] = (float)((i % 89) - 44) * 0.001f;
        m1.adam_v[i] = (float)((i % 83) + 1) * 0.00001f;
    }
    T_CHECK(save_ckpt(&m1, path, 12345) == 1, "save_ckpt v2 failed");

    Model m2;
    rng_seed(43);
    init_model(&m2);
    uint64_t step = 0;
    int legacy = 0;
    T_CHECK(load_ckpt(&m2, path, &step, &legacy) == 1, "load_ckpt v2 failed");
    T_CHECK(step == 12345 && legacy == 0, "v2 metadata wrong: step=%llu legacy=%d",
            (unsigned long long)step, legacy);
    T_CHECK(memcmp(m1.params, m2.params, (size_t)n * sizeof(float)) == 0,
            "weights changed after v2 roundtrip");
    T_CHECK(memcmp(m1.adam_m, m2.adam_m, (size_t)n * sizeof(float)) == 0,
            "Adam m changed after v2 roundtrip");
    T_CHECK(memcmp(m1.adam_v, m2.adam_v, (size_t)n * sizeof(float)) == 0,
            "Adam v changed after v2 roundtrip");

    /* Build a legacy v1 weights-only file by hand. */
    FILE *f = fopen(lpath, "wb");
    T_CHECK(f != NULL, "could not create legacy test checkpoint");
    if (f) {
        int magic = 0x4D475054;
        int hp[6] = {VOCAB_SIZE, CTX_LEN, EMBED_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM};
        int np = n;
        int wok = fwrite(&magic, sizeof(magic), 1, f) == 1 &&
                  fwrite(hp, sizeof(hp[0]), 6, f) == 6 &&
                  fwrite(&np, sizeof(np), 1, f) == 1 &&
                  fwrite(m1.params, sizeof(float), (size_t)n, f) == (size_t)n;
        if (fclose(f) != 0) wok = 0;
        T_CHECK(wok, "could not write legacy test checkpoint");
        for (int i = 0; i < n; i++) { m2.adam_m[i] = 3.0f; m2.adam_v[i] = 4.0f; }
        step = 777;
        legacy = 0;
        T_CHECK(load_ckpt(&m2, lpath, &step, &legacy) == 1,
                "legacy load_ckpt failed");
        T_CHECK(legacy == 1 && step == 0,
                "legacy metadata wrong: step=%llu legacy=%d",
                (unsigned long long)step, legacy);
        T_CHECK(memcmp(m1.params, m2.params, (size_t)n * sizeof(float)) == 0,
                "legacy weights changed");
        int nonzero = 0;
        for (int i = 0; i < n; i++)
            if (m2.adam_m[i] != 0.0f || m2.adam_v[i] != 0.0f) nonzero++;
        T_CHECK(nonzero == 0, "legacy load did not zero Adam state (%d nonzero)",
                nonzero);
    }

    remove(path);
    remove(lpath);
    free_model(&m1);
    free_model(&m2);
}

static void test_adam_resume_step(void) {
    const char *path = "test_minigpt_tmp_adam.bin";
    remove(path);

    Model a;
    rng_seed(5);
    init_model(&a);
    int n = a.lay.total;
    for (int i = 0; i < n; i++) {
        a.params[i] = (float)((i % 71) - 35) * 0.01f;
        a.adam_m[i] = (float)((i % 67) - 33) * 0.002f;
        a.adam_v[i] = (float)((i % 61) + 1) * 0.0001f;
        a.grads[i] = (float)((i % 53) - 26) * 0.003f;
    }
    T_CHECK(save_ckpt(&a, path, 20) == 1, "save step-20 checkpoint failed");

    Model b;
    rng_seed(6);
    init_model(&b);
    uint64_t step = 0;
    int legacy = 0;
    T_CHECK(load_ckpt(&b, path, &step, &legacy) == 1 &&
            step == 20 && legacy == 0, "resume load failed or wrong step");
    memcpy(b.grads, a.grads, (size_t)n * sizeof(float));

    float *expect_p = malloc_check((size_t)n * sizeof(float));
    float *expect_m = malloc_check((size_t)n * sizeof(float));
    float *expect_v = malloc_check((size_t)n * sizeof(float));
    float lr = 1e-3f;
    uint64_t gstep = step + 1; /* resumed training continues at step 21 */
    float bc1 = 1.0f - powf(BETA1, (float)gstep);
    float bc2 = 1.0f - powf(BETA2, (float)gstep);
    for (int i = 0; i < n; i++) {
        float p = b.params[i], m = b.adam_m[i], v = b.adam_v[i];
        float g = b.grads[i] / GRAD_ACCUM_STEPS;
        float mm = BETA1 * m + (1.0f - BETA1) * g;
        float vv = BETA2 * v + (1.0f - BETA2) * g * g;
        float mh = mm / bc1, vh = vv / bc2;
        expect_m[i] = mm;
        expect_v[i] = vv;
        expect_p[i] = p - lr * (mh / (sqrtf(vh) + ADAM_EPS) + WEIGHT_DECAY * p);
    }
    adamw_step(&b, lr, gstep);

    int bad = 0;
    for (int i = 0; i < n; i++) {
        if (b.params[i] != expect_p[i] || b.adam_m[i] != expect_m[i] ||
            b.adam_v[i] != expect_v[i]) bad++;
    }
    T_CHECK(bad == 0, "adamw_step at resumed global step differed for %d params",
            bad);

    free(expect_p);
    free(expect_m);
    free(expect_v);
    remove(path);
    free_model(&a);
    free_model(&b);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("MiniGPT test suite\n");

    struct { const char *name; void (*fn)(void); } tests[] = {
        {"matmul forward/backward (FFN + output head linear layers)",
         test_matmul_grad},
        {"GELU derivative (FFN activation)", test_gelu_grad},
        {"LayerNorm forward/backward", test_layernorm_grad},
        {"causal attention forward/backward", test_attention_grad},
        {"full-model sampled gradients (embeddings, attention, FFN, LayerNorm, output head)",
         test_full_model_grad},
        {"long prompt keeps last 128 bytes", test_prompt_last128},
        {"temperature <= 0 picks highest-logit byte", test_greedy_temp},
        {"validation does not consume training RNG", test_validation_rng},
        {"v2 checkpoint roundtrip and legacy weights-only load",
         test_checkpoint_roundtrip},
        {"AdamW resumes m/v and global step 21 correctly", test_adam_resume_step},
    };
    int total = (int)(sizeof(tests) / sizeof(tests[0]));
    int passed = 0;
    for (int i = 0; i < total; i++) {
        int before = test_failures;
        tests[i].fn();
        if (test_failures == before) {
            printf("  PASS  %s\n", tests[i].name);
            passed++;
        } else {
            printf("  FAIL  %s\n", tests[i].name);
        }
    }
    printf("\n%d/%d tests passed (%d failures)\n", passed, total, test_failures);
    if (test_failures != 0 || passed != total) {
        fprintf(stderr, "TESTS FAILED\n");
        return 1;
    }
    printf("All tests passed.\n");
    return 0;
}
