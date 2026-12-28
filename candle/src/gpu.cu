// CUDA kernels for gpu.rs. Contiguous tensors, channels last. Each kernel has f32 (_f) and f16 (_h).
#include <cuda_fp16.h>
typedef __half half_t;
__device__ __forceinline__ float ld(const float* p) { return *p; }
__device__ __forceinline__ float ld(const half_t* p) { return __half2float(*p); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }
__device__ __forceinline__ void st(half_t* p, float v) { *p = __float2half(v); }

// kind: 0 identity, 1 SwooshL, 2 SwooshR.
__device__ __forceinline__ float act(float x, int kind) {
    if (kind == 0) return x;
    float y = x - (kind == 1 ? 4.f : 1.f);
    float s = fmaxf(y, 0.f) + log1pf(expf(-fabsf(y)));
    return s - 0.08f * x - (kind == 1 ? 0.035f : 0.313261687f);
}

// x += bias, then the activation; bias = NULL if none.
template <typename T> __device__ void bias_act_(T* x, const T* bias, int n, int c, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) st(x + i, act(ld(x + i) + (bias ? ld(bias + i % c) : 0.f), kind));
}

// (n, 2c) -> (n, c): a * sigmoid(b)
template <typename T> __device__ void glu_(const T* x, T* out, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T* p = x + (long)(i / c) * 2 * c + i % c;
    st(out + i, ld(p) / (1.f + expf(-ld(p + c))));
}

// x = orig + (x - orig) * scale
template <typename T> __device__ void bypass_(T* x, const T* orig, const T* scale, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float o = ld(orig + i);
    st(x + i, o + (ld(x + i) - o) * ld(scale + i % c));
}

// (b, h, c): rows y >= len[b] become copies of the last real row.
template <typename T> __device__ void hold_(T* x, const int* len, int n, int h, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int b = i / (h * c), last = len[b] - 1;
    if (i / c % h > last) st(x + i, ld(x + ((long)b * h + last) * c + i % c));
}

// Depthwise conv on (b, h, w, c), k: (kh, kw, c), zero pad; rows y >= len[b] count as 0.
template <typename T>
__device__ void depthwise_(const T* x, const T* k, const T* bias, const int* len, T* out, int n, int h, int w, int c,
                           int kh, int kw, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int q = i % c, j = i / c % w, y = i / (c * w) % h, b = i / (c * w * h);
    int end = len[b] < h ? len[b] : h;
    const T* xb = x + (long)b * h * w * c + q;
    float acc = ld(bias + q);
    for (int u = 0; u < kh; u++) {
        int yy = y + u - kh / 2;
        if (yy < 0 || yy >= end) continue;
        for (int v = 0; v < kw; v++) {
            int z = j + v - kw / 2;
            if (z >= 0 && z < w) acc += ld(xb + (yy * w + z) * c) * ld(k + (u * kw + v) * c + q);
        }
    }
    st(out + i, act(acc, kind));
}

// Unfold a 3x3 window: (b, h, w, c) -> (b, oh, ow, c * 9), order [channel][3][3], zero pad on w.
template <typename T>
__device__ void unfold3_(const T* x, T* out, int n, int h, int w, int c, int oh, int ow, int sh, int sw, int pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = i % (9 * c), m = i / (9 * c), j = m % ow, y = m / ow % oh, b = m / (ow * oh);
    int z = j * sw + r % 3 - pad;
    st(out + i, z < 0 || z >= w ? 0.f : ld(x + ((long)(b * h + y * sh + r / 3 % 3) * w + z) * c + r / 9));
}

const int B = 128;
// Reduce the block's B values to v[0]; all threads get the result.
__device__ __forceinline__ float reduce(float* v, float x, bool is_max) {
    v[threadIdx.x] = x;
    __syncthreads();
    for (int s = B / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) v[threadIdx.x] = is_max ? fmaxf(v[threadIdx.x], v[threadIdx.x + s]) : v[threadIdx.x] + v[threadIdx.x + s];
        __syncthreads();
    }
    float r = v[0];
    __syncthreads();
    return r;
}

// One block per row (b, head, target i) of score (b*heads, t, t): add position, mask padding, softmax.
// p: (b, t, heads*4), pos: (2t-1, heads*4).
template <typename T>
__device__ void attn_(float* v, T* score, const T* p, const T* pos, const int* len, int t, int heads) {
    int row = blockIdx.x, i = row % t, h = row / t % heads, b = row / t / heads, hd = heads * 4;
    T* s = score + (long)row * t;
    const T* pr = p + ((long)b * t + i) * hd + h * 4;
    float p0 = ld(pr), p1 = ld(pr + 1), p2 = ld(pr + 2), p3 = ld(pr + 3);
    int n = len[b] < t ? len[b] : t;
    float m = -INFINITY;
    #define SCORE(j) (ld(s + j) + p0 * ld(q) + p1 * ld(q + 1) + p2 * ld(q + 2) + p3 * ld(q + 3))
    for (int j = threadIdx.x; j < n; j += B) {
        const T* q = pos + (long)(t - 1 - i + j) * hd + h * 4;
        m = fmaxf(m, SCORE(j));
    }
    m = reduce(v, m, true);
    float sum = 0;
    for (int j = threadIdx.x; j < n; j += B) {
        const T* q = pos + (long)(t - 1 - i + j) * hd + h * 4;
        sum += expf(SCORE(j) - m);
    }
    sum = reduce(v, sum, false);
    for (int j = threadIdx.x; j < t; j += B) {
        const T* q = pos + (long)(t - 1 - i + j) * hd + h * 4;
        st(s + j, j < n ? expf(SCORE(j) - m) / sum : 0.f);
    }
}

// One block per frame: x *= scale / rms(x - bias)
template <typename T> __device__ void bias_norm_(float* v, T* x, const T* bias, int c, float scale) {
    x += (long)blockIdx.x * c;
    float a = 0;
    for (int i = threadIdx.x; i < c; i += B) {
        float d = ld(x + i) - ld(bias + i);
        a += d * d;
    }
    float k = scale / sqrtf(reduce(v, a, false) / c);
    for (int i = threadIdx.x; i < c; i += B) st(x + i, ld(x + i) * k);
}

#define INST(T, S)                                                                                                     \
    extern "C" __global__ void bias_act##S(T* x, const T* b, int n, int c, int k) { bias_act_(x, b, n, c, k); }        \
    extern "C" __global__ void glu##S(const T* x, T* o, int n, int c) { glu_(x, o, n, c); }                            \
    extern "C" __global__ void bypass##S(T* x, const T* o, const T* s, int n, int c) { bypass_(x, o, s, n, c); }       \
    extern "C" __global__ void hold##S(T* x, const int* l, int n, int h, int c) { hold_(x, l, n, h, c); }              \
    extern "C" __global__ void depthwise##S(const T* x, const T* k, const T* b, const int* l, T* o, int n, int h,      \
                                            int w, int c, int kh, int kw, int kind) {                                  \
        depthwise_(x, k, b, l, o, n, h, w, c, kh, kw, kind);                                                           \
    }                                                                                                                  \
    extern "C" __global__ void unfold3##S(const T* x, T* o, int n, int h, int w, int c, int oh, int ow, int sh,        \
                                          int sw, int pad) {                                                           \
        unfold3_(x, o, n, h, w, c, oh, ow, sh, sw, pad);                                                               \
    }                                                                                                                  \
    extern "C" __global__ void attn##S(T* s, const T* p, const T* pos, const int* l, int t, int h) {                   \
        __shared__ float v[B];                                                                                         \
        attn_(v, s, p, pos, l, t, h);                                                                                  \
    }                                                                                                                  \
    extern "C" __global__ void bias_norm##S(T* x, const T* b, const float* s, int c) {                                 \
        __shared__ float v[B];                                                                                         \
        bias_norm_(v, x, b, c, *s);                                                                                    \
    }
INST(float, _f)
INST(half_t, _h)

// ---- Beam search. Per hypothesis 6 numbers: logp (f32 bits), hash low, hash high, token count, last 2 tokens; logp = -inf is an empty slot.
const int F = 6, MAX_BEAM = 16;

// Decoder: embeddings of the last 2 tokens -> conv kernel 2, groups of 4 channels -> relu.
extern "C" __global__ void beam_ctx(const int* state, const float* emb, const float* conv, float* out, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int o = i % c;
    const int* s = state + i / c * F;
    float acc = 0;
    for (int y = 0; y < 2; y++) {
        int tok = s[4 + y];
        if (tok < 0) continue;
        for (int g = 0; g < 4; g++) acc += conv[o * 8 + g * 2 + y] * emb[tok * c + o / 4 * 4 + g];
    }
    out[i] = fmaxf(acc, 0.f);
}

// x = tanh(x + bias + enc[utterance, frame])
extern "C" __global__ void beam_join(float* x, const float* bias, const float* enc, int n, int c, int t, int frame, int beam) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] + bias[i % c] + enc[((long)(i / c / beam) * t + frame) * c + i % c]);
}

struct Hyp { float logp; unsigned long long hash; int len, y0, y1; };

// One block per utterance: log softmax, take the best `beam` candidates, merge duplicates.
extern "C" __global__ void beam_step(const float* logit, const float* bias, int* state, int* hist, const int* len, int frame,
                                     int batch, int beam, int vocab, int unk) {
    __shared__ float v[B], base[MAX_BEAM], top_v[MAX_BEAM];
    __shared__ int at[B], top_i[MAX_BEAM];
    int b = blockIdx.x, id = threadIdx.x;
    if (frame >= len[b]) return;
    logit += (long)b * beam * vocab;
    state += b * beam * F;
    hist += ((long)frame * batch + b) * beam * 2;
    #define LOGIT(k, j) (logit[(k) * vocab + (j)] + bias[j])
    for (int k = 0; k < beam; k++) {
        float logp = __int_as_float(state[k * F]);
        if (logp == -INFINITY) {
            if (id == 0) base[k] = logp;
            continue;
        }
        float m = -INFINITY, sum = 0;
        for (int j = id; j < vocab; j += B) m = fmaxf(m, LOGIT(k, j));
        m = reduce(v, m, true);
        for (int j = id; j < vocab; j += B) sum += expf(LOGIT(k, j) - m);
        sum = reduce(v, sum, false);
        if (id == 0) base[k] = logp - m - logf(sum);
    }
    __syncthreads();
    // Each round finds the largest candidate after the one just picked; on ties the lower index first, as on CPU.
    float pv = INFINITY;
    int pi = -1;
    for (int r = 0; r < beam; r++) {
        float bv = -INFINITY;
        int bi = -1;
        for (int k = 0; k < beam; k++) {
            float add = base[k];
            if (add == -INFINITY) continue;
            for (int j = id; j < vocab; j += B) {
                float x = LOGIT(k, j) + add;
                int i = k * vocab + j;
                if (x > bv && (x < pv || (x == pv && i > pi))) { bv = x; bi = i; }
            }
        }
        v[id] = bv;
        at[id] = bi;
        __syncthreads();
        for (int s = B / 2; s > 0; s /= 2) {
            if (id < s && (v[id + s] > v[id] || (v[id + s] == v[id] && at[id + s] >= 0 && at[id + s] < at[id]))) {
                v[id] = v[id + s];
                at[id] = at[id + s];
            }
            __syncthreads();
        }
        pv = v[0];
        pi = at[0];
        if (id == 0) { top_v[r] = pv; top_i[r] = pi; }
        __syncthreads();
    }
    if (id) return;
    Hyp old[MAX_BEAM], next[MAX_BEAM];
    int n = 0;
    for (int k = 0; k < beam; k++) {
        const int* s = state + k * F;
        old[k].hash = (unsigned)s[1] | (unsigned long long)(unsigned)s[2] << 32;
        old[k].len = s[3]; old[k].y0 = s[4]; old[k].y1 = s[5];
    }
    for (int r = 0; r < beam && top_i[r] >= 0; r++) {
        int from = top_i[r] / vocab, tok = top_i[r] % vocab;
        Hyp h = old[from];
        h.logp = top_v[r];
        bool emit = tok != 0 && tok != unk;
        if (emit) {
            h.hash = (h.hash ^ (unsigned)(tok + 1)) * 0x9E3779B97F4A7C15ull;
            h.hash ^= h.hash >> 32;
            h.len++; h.y0 = h.y1; h.y1 = tok;
        }
        // NOTE: two hypotheses are one if 64-bit hash, token count and last 2 tokens match; full sequence not compared.
        int k = 0;
        while (k < n && !(next[k].hash == h.hash && next[k].len == h.len && next[k].y0 == h.y0 && next[k].y1 == h.y1)) k++;
        if (k < n) {
            float hi = fmaxf(next[k].logp, h.logp), lo = fminf(next[k].logp, h.logp);
            next[k].logp = hi + log1pf(expf(lo - hi));
        } else {
            next[n] = h;
            hist[n * 2] = from;
            hist[n * 2 + 1] = emit ? tok : -1;
            n++;
        }
    }
    for (int k = 0; k < beam; k++) {
        int* s = state + k * F;
        s[0] = __float_as_int(k < n ? next[k].logp : -INFINITY);
        if (k >= n) continue;
        s[1] = (int)next[k].hash; s[2] = (int)(next[k].hash >> 32);
        s[3] = next[k].len; s[4] = next[k].y0; s[5] = next[k].y1;
    }
}
