// metal/kernels/gr.metal - the hyper-connection (gated residual) read for a window of tokens, with the previous
// sublayer's write folded in.  The math is fused_gr.hpp's (native contract: FP32 activations, BF16 weights):
//
//   gr_norm  R'[c] = R[c] + bo * 2 sigmoid(inj_prev[c] / hc)       (when apply; written back in place)
//            xn[c] = R'[c] * w_norm[c] * rsqrt(mean(R'[c]^2) + eps)
//   gr_down  lo[k] = silu((w_down[k] . xn) / hc)   k < hc_lr;   inject[c] = w_inject[c] . xn
//   gr_up    mixed[d] = mean_c xn[c][d] * sigmoid(w_up[c n + d] . lo), written as prepared activations (xprep's
//            planes and per-16 sums) for the GEMVs that read it
//
// Shapes: n_embd 2560, hc 4, hc_lr 320.  Per token t: R[t] (hc * n), bo[t] (n), inj_prev[t] (hc), xn[t] (hc * n),
// lo[t] (hc_lr), inject[t] (hc), XP planes of n_tok rows.

constant int GR_NTOK [[function_constant(1)]];
// GEO_NJ: n_embd / 256, the elements per thread of one stream's row in gr_norm2 (Flash-Next 10); GEO_GRU_NU: the units of one up row a lane of
// the prefetching gr_up holds, ceil(hc_lr / 32 / 4) (Flash-Next 3).  The host prelude (engine/geo.h) defines them for another shape.
#ifdef GEO_NJ
#define GR_NJ GEO_NJ
#else
#define GR_NJ 10
#endif
#ifdef GEO_GRU_NU
#define GR_NU GEO_GRU_NU
#else
#define GR_NU 3
#endif

struct GrArgs {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint n_tok;
    uint apply;
    float eps;
};

// one threadgroup per (stream c, token t), 256 threads
kernel void gr_norm(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                    device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                    device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256) {
        float v = r[d];
        if (a.apply) {
            v = fma(bo[t * n + d], g, v);
            r[d] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    device const float* w = w_norm + c * n;
    for (uint d = tid; d < n; d += 256) o[d] = r[d] * w[d] * rs;
}

// gr_norm with its loads batched: the same arithmetic, in the same order, as gr_norm (n_embd 2560: ten elements a thread).  gr_norm's
// loop stores R in place between the loads of the next elements, which the compiler cannot move past each other, so its ten
// iterations were ten dependent memory latencies (plus ten more in the second loop); here R, bo and w_norm are all loaded
// first, then summed, reduced and stored.
kernel void gr_norm2(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                     device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                     device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NJ = GR_NJ;
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = w_norm + c * n;
    float rv[NJ], wv[NJ], bv[NJ];
    for (int j = 0; j < NJ; ++j) rv[j] = r[tid + 256 * j];
    if (a.apply)
        for (int j = 0; j < NJ; ++j) bv[j] = b[tid + 256 * j];
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256 * j];
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (int j = 0; j < NJ; ++j) {
        float v = rv[j];
        if (a.apply) {
            v = fma(bv[j], g, v);
            rv[j] = v;
        }
        ss = fma(v, v, ss);
    }
    if (a.apply)
        for (int j = 0; j < NJ; ++j) r[tid + 256 * j] = rv[j];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = rv[j] * wv[j] * rs;
}

// rows: 0 .. hc_lr - 1 = w_down, hc_lr .. hc_lr + hc - 1 = w_inject (both bf16 rows of hc * n_embd).
// SG simdgroups split the row's units KS ways; LPR = 32 (a simdgroup per row); RS = SG / KS rows per threadgroup.
// one row's K-split partial over xn (units of format F)
template <int F>
static inline void grd_acc(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                           thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// Q8_0 specialization: stream each 32-weight block in four 8-weight chunks, pre-scaling the 8 weights into
// float4 w0, w1 once outside the token loop (8 FP32 regs instead of 32, zero per-token int8->float casts,
// 100% FP32 exact).
template <>
inline void grd_acc<T_Q8_0>(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                            thread float* acc, threadgroup const uint*) {
    const int U = nin / 32, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        device const uchar* b = w + ulong(u) * 34;
        const float d = rdh(b);
        device const packed_ushort4* p = (device const packed_ushort4*)(b + 2);
        for (int k = 0; k < 4; ++k) {
            const ushort4 q = ushort4(p[k]);
            const float4 w0 = float4(as_type<char4>(q.xy)) * d;
            const float4 w1 = float4(as_type<char4>(q.zw)) * d;
            const int off = 32 * u + 8 * k;
            #define GRD_Q8_TOK(T) \
                if (T < GR_NTOK) { \
                    device const float4* xv = (device const float4*)(xn + T * nin + off); \
                    const float4 p0 = fma(w1, xv[1], w0 * xv[0]); \
                    acc[T] += (p0.x + p0.y) + (p0.z + p0.w); \
                }
            GRD_Q8_TOK(0) GRD_Q8_TOK(1) GRD_Q8_TOK(2) GRD_Q8_TOK(3)
            GRD_Q8_TOK(4) GRD_Q8_TOK(5) GRD_Q8_TOK(6) GRD_Q8_TOK(7)
            #undef GRD_Q8_TOK
        }
    }
}

// Multi-row Q8_0 gr_down: each simdgroup computes NR rows simultaneously so every xn load is reused NR times in
// registers (cutting L1/L2 xn bandwidth by NR x RS).  KS simdgroups K-split the row, RS = SG / KS row-groups per TG.
// Handles Q8_0 down rows and FI (T_Q8_0 or T_F32) inject rows, 100% FP32 exact.
template <int SG, int KS, int NR, int FI>
kernel void gr_down_q8_nr(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                          device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                          device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    constexpr int RPT = RS * NR;
    threadgroup float red[KS > 1 ? KS * RPT * 8 : 1];
    const int ks = sg / RS, rs = sg % RS;
    const int row0 = (int(tg.x) * RS + rs) * NR;
    const int lr = int(a.hc_lr), nrows = lr + int(a.hc);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / 32 * 34), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    const bool all_q8 = (FI == T_Q8_0) || (row0 + NR <= lr);
    float acc[NR][8];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.0f;
    if (all_q8) {
        device const uchar* rp[NR];
        for (int r = 0; r < NR; ++r) {
            const int rr = min(row0 + r, nrows - 1);
            rp[r] = rr < lr ? w_down + ulong(rr) * rb : w_inject + ulong(rr - lr) * rb;
        }
        const int U = nin / 32, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
        for (int u = u0 + lane; u < u1; u += 32) {
            float sc[NR];
            device const packed_ushort4* pp[NR];
            for (int r = 0; r < NR; ++r) {
                device const uchar* b = rp[r] + ulong(u) * 34;
                sc[r] = rdh(b);
                pp[r] = (device const packed_ushort4*)(b + 2);
            }
            for (int k = 0; k < 4; ++k) {
                float4 w0[NR], w1[NR];
                for (int r = 0; r < NR; ++r) {
                    const ushort4 q = ushort4(pp[r][k]);
                    w0[r] = float4(as_type<char4>(q.xy)) * sc[r];
                    w1[r] = float4(as_type<char4>(q.zw)) * sc[r];
                }
                const int off = 32 * u + 8 * k;
                #define GRDN_TOK(T) \
                    if (T < GR_NTOK) { \
                        device const float4* xv = (device const float4*)(xn + T * nin + off); \
                        const float4 x0 = xv[0], x1 = xv[1]; \
                        for (int r = 0; r < NR; ++r) { \
                            const float4 p0 = fma(w1[r], x1, w0[r] * x0); \
                            acc[r][T] += (p0.x + p0.y) + (p0.z + p0.w); \
                        } \
                    }
                GRDN_TOK(0) GRDN_TOK(1) GRDN_TOK(2) GRDN_TOK(3)
                GRDN_TOK(4) GRDN_TOK(5) GRDN_TOK(6) GRDN_TOK(7)
                #undef GRDN_TOK
            }
        }
    } else {
        threadgroup uint notab[1];
        for (int r = 0; r < NR; ++r) {
            const int rr = min(row0 + r, nrows - 1);
            if (rr < lr) grd_acc<T_Q8_0>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc[r], notab);
            else grd_acc<FI>(w_inject + ulong(rr - lr) * rbi, nin, ks, KS, lane, xn, acc[r], notab);
        }
    }
    for (int r = 0; r < NR; ++r) {
        const int row = row0 + r;
        #define GRDN_RED(T) \
            if (T < GR_NTOK) { \
                const float v = simd_sum(acc[r][T]); \
                if (KS == 1) { \
                    if (lane == 0 && row < nrows) { \
                        if (row < lr) { \
                            const float z = v / float(a.hc); \
                            lo[T * lr + row] = z / (1.0f + exp(-z)); \
                        } else { \
                            inject[T * int(a.hc) + row - lr] = v; \
                        } \
                    } \
                } else if (lane == 0) { \
                    red[(ks * RPT + rs * NR + r) * 8 + T] = v; \
                } \
            }
        GRDN_RED(0) GRDN_RED(1) GRDN_RED(2) GRDN_RED(3)
        GRDN_RED(4) GRDN_RED(5) GRDN_RED(6) GRDN_RED(7)
        #undef GRDN_RED
    }
    if (KS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && lane < GR_NTOK) {
            const int t = lane;
            for (int r = 0; r < NR; ++r) {
                const int row = row0 + r;
                if (row < nrows) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += red[(k * RPT + rs * NR + r) * 8 + t];
                    if (row < lr) {
                        const float z = v / float(a.hc);
                        lo[t * lr + row] = z / (1.0f + exp(-z));
                    } else {
                        inject[t * int(a.hc) + row - lr] = v;
                    }
                }
            }
        }
    }
}

// the same sums with the loads of two units in flight (units u and u + 32 decoded before either is combined): the lane order and the
// per-token addition order are grd_acc's (A then B), so every bit is the same; only the memory latencies overlap.  A lane has 1-2 units here.
template <int F>
static inline void grd_acc_p(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                             thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    int u = u0 + lane;
    for (; u + 32 < u1; u += 64) {
        float qa[UNIT], qb[UNIT];
        float4 sa, sb;
        Dec<F>::run(w, u, qa, sa, notab);
        Dec<F>::run(w, u + 32, qb, sb, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xa[UNIT], xb[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xa + k);
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * (u + 32) + k, xb + k);
            acc[t] += unit_combine<UNIT>(qa, sa, xa, xsum);
            acc[t] += unit_combine<UNIT>(qb, sb, xb, xsum);
        }
    }
    for (; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// FI: the inject rows' format (the Unsloth files: Q8_0 down, F32 inject); FI = F is the original kernel
template <int SG, int KS, int F, int FI, int PF = 0>
kernel void gr_down_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                    device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                    device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS * RS * 8];
    threadgroup uint notab[1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        if (rr < int(a.hc_lr)) grd_acc_p<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc_p<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    } else {
        if (rr < int(a.hc_lr)) grd_acc<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    }
    // Reduce acc[0..GR_NTOK-1] with compile-time indices so acc stays in scalar registers (no thread-local spill)
    #define GRD_RED(T) \
        if (T < GR_NTOK) { \
            const float v = simd_sum(acc[T]); \
            if (lane == 0) red[(ks * RS + rs) * 8 + T] = v; \
        }
    GRD_RED(0) GRD_RED(1) GRD_RED(2) GRD_RED(3)
    GRD_RED(4) GRD_RED(5) GRD_RED(6) GRD_RED(7)
    #undef GRD_RED
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < GR_NTOK && row < nrows) {
        const int t = lane;
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 8 + t];
        if (row < int(a.hc_lr)) {
            const float z = v / float(a.hc);
            lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
        } else {
            inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
        }
    }
}

// A threadgroup owns 16 consecutive d for all hc = 4 streams: 8 simdgroups, simdgroup s -> stream s / 2 and
// d0 + 8 (s % 2) .. + 8; LPR = 4 lanes per row (320 = 20 units of 16, 5 per lane).
// XP: [4 kinds][n_tok][n] then S16 [n_tok][n / 16] (units.metal's xprep layout).
template <int F, int PF = 0>
kernel void gr_up_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                  device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                  constant GrArgs& a [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        // up to three units (U = 10 over 4 lanes) decoded before the first is combined; the per-token order is u = li, li + 4, li + 8
        constexpr int NU = GR_NU;
        float q[NU][UNIT];
        float4 sc[NU];
        for (int j = 0; j < NU; ++j)
            if (li + 4 * j < U) Dec<F>::run(w, li + 4 * j, q[j], sc[j], notab);
        for (int t = 0; t < GR_NTOK; ++t)
            for (int j = 0; j < NU; ++j)
                if (li + 4 * j < U) {
                    float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                    for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * (li + 4 * j) + k, xs + k);
                    acc[t] += unit_combine<UNIT>(q[j], sc[j], xs, xsum);
                }
    } else
    for (int u = li; u < U; u += 4) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 16 threads per token: thread j -> d0 + j
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                              0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        raw[0] = m;
        if (xpmask & 1u) raw[plane] = m * q2s[j & 7];
        if (xpmask & 2u) raw[2 * plane] = m * p4s[j & 3];
        if (xpmask & 4u) raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        if (xh16 && (xpmask & (16u | 32u | 64u))) put_x16(xp, plane, t * n + dd, j, m);
        if (xpmask & 8u) msum[t][j] = m;
    }
    if (xpmask & 8u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            // the per-16 sum in xprep's order (even and odd partial sums, then added)
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}

// LPR = 1 Q8_0 gr_up: 64 threads (2 simdgroups) per threadgroup covering 4 streams x 16 cols (grid = N / 16).
// Every lane owns one complete row of w_up, so all 32 lanes in a simdgroup read the exact same lo[t][32*u..32*u+31]
// in lockstep (100% uniform L1 broadcast, zero lane_sum, zero lo_tg bank conflicts, 2.5 KB threadgroup memory).
kernel void gr_up_q8_l1(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                        constant GrArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    const int n = int(a.n_embd), lr = int(a.hc_lr), U = lr / 32;
    const int c = tid >> 4, dl = tid & 15;
    const int d = int(tg.x) * 16 + dl;
    device const uchar* w = w_up + ulong(c * n + d) * uint(U * 34);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int u = 0; u < U; ++u) {
        device const uchar* b = w + ulong(u) * 34;
        const float sc = rdh(b);
        device const packed_ushort4* p = (device const packed_ushort4*)(b + 2);
        for (int k = 0; k < 4; ++k) {
            const ushort4 q = ushort4(p[k]);
            const float4 w0 = float4(as_type<char4>(q.xy)) * sc;
            const float4 w1 = float4(as_type<char4>(q.zw)) * sc;
            const int off = 32 * u + 8 * k;
            #define GRU1_TOK(T) \
                if (T < GR_NTOK) { \
                    device const float4* xv = (device const float4*)(lo + T * lr + off); \
                    const float4 p0 = fma(w1, xv[1], w0 * xv[0]); \
                    acc[T] += (p0.x + p0.y) + (p0.z + p0.w); \
                }
            GRU1_TOK(0) GRU1_TOK(1) GRU1_TOK(2) GRU1_TOK(3)
            GRU1_TOK(4) GRU1_TOK(5) GRU1_TOK(6) GRU1_TOK(7)
            #undef GRU1_TOK
        }
    }
    #define GRU1_ST(T) if (T < GR_NTOK) gate[T][c][dl] = 1.0f / (1.0f + exp(-acc[T]));
    GRU1_ST(0) GRU1_ST(1) GRU1_ST(2) GRU1_ST(3)
    GRU1_ST(4) GRU1_ST(5) GRU1_ST(6) GRU1_ST(7)
    #undef GRU1_ST
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int j = tid & 15;
    const int dd = int(tg.x) * 16 + j;
    const int hc = int(a.hc);
    const uint plane = a.n_tok * uint(n);
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                          0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    for (int t = tid >> 4; t < GR_NTOK; t += 4) {
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        device float* raw = xp + t * n + dd;
        raw[0] = m;
        if (xpmask & 1u) raw[plane] = m * q2s[j & 7];
        if (xpmask & 2u) raw[2 * plane] = m * p4s[j & 3];
        if (xpmask & 4u) raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        if (xh16 && (xpmask & (16u | 32u | 64u))) put_x16(xp, plane, t * n + dd, j, m);
        if (xpmask & 8u) msum[t][j] = m;
    }
    if (xpmask & 8u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = tid >> 4; t < GR_NTOK; t += 4) {
            if (j == 0) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
                xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
            }
        }
    }
}

#define GRD(S, K) template [[host_name("gr_down_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_BF16>) gr_down_f<S, K, T_BF16, T_BF16>; \
    template [[host_name("gr_down_bf16f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_F32>) gr_down_f<S, K, T_BF16, T_F32>; \
    template [[host_name("gr_down_q8_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_Q8_0>) gr_down_f<S, K, T_Q8_0, T_Q8_0>; \
    template [[host_name("gr_down_q8f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_F32>) gr_down_f<S, K, T_Q8_0, T_F32>;
GRD(8, 8) GRD(8, 4) GRD(4, 4) GRD(4, 2) GRD(16, 16) GRD(16, 8)
#define GRDN(S, K, R) template [[host_name("gr_down_q8_" #S "_" #K "_r" #R)]] kernel decltype(gr_down_q8_nr<S, K, R, T_Q8_0>) gr_down_q8_nr<S, K, R, T_Q8_0>; \
    template [[host_name("gr_down_q8f_" #S "_" #K "_r" #R)]] kernel decltype(gr_down_q8_nr<S, K, R, T_F32>) gr_down_q8_nr<S, K, R, T_F32>;
GRDN(4, 2, 2)
template [[host_name("gr_up")]] kernel decltype(gr_up_f<T_BF16>) gr_up_f<T_BF16>;
template [[host_name("gr_up_q8")]] kernel decltype(gr_up_f<T_Q8_0>) gr_up_f<T_Q8_0>;
// the prefetching variants (the engine's default; STRATA_METAL_HCLD=0 keeps the originals above)
template [[host_name("gr_downp_q8_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>) gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>;
template [[host_name("gr_downp_q8f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_F32, 1>) gr_down_f<8, 8, T_Q8_0, T_F32, 1>;
template [[host_name("gr_downp_bf16f_8_8")]] kernel decltype(gr_down_f<8, 8, T_BF16, T_F32, 1>) gr_down_f<8, 8, T_BF16, T_F32, 1>;
template [[host_name("gr_upp_q8")]] kernel decltype(gr_up_f<T_Q8_0, 1>) gr_up_f<T_Q8_0, 1>;

// ---- simdgroup_matrix Q8_0 hyper-connection kernels (opt-in: STRATA_METAL_HC_MMA=1/2/3) ---------------------------
// gr_down_mma_q8: 8 output rows per threadgroup, KS simdgroups split K (nin = hc * n_embd, Q8_0 blocks of 32).
// Each simdgroup stages its own 8x32 T weight tile and 32x8 T xn tile (zero threadgroup_barrier inside the K loop)
// and accumulates into simdgroup_float8x8 (FP32 accumulation).
template <int KS, typename T>
kernel void gr_down_mma_q8_t(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                             device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                             device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup T w_tg[KS][256];
    threadgroup T x_tg[KS][256];
    threadgroup float ct[KS][64];
    const int row0 = int(tg.x) * 8;
    const int nrows = int(a.hc_lr + a.hc);
    const int nin = int(a.hc * a.n_embd);
    const int U = nin / 32;
    const uint rb = uint(U * 34);
    const int u0 = int(sg) * U / KS, u1 = (int(sg) + 1) * U / KS;
    const int r_w = int(lane >> 2), c4 = int(lane & 3);
    const int rr = min(row0 + r_w, nrows - 1);
    device const uchar* wrow = rr < int(a.hc_lr)
        ? w_down + ulong(rr) * rb
        : w_inject + ulong(rr - int(a.hc_lr)) * rb;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup T* ws = w_tg[sg];
    threadgroup T* xs = x_tg[sg];
    for (int u = u0; u < u1; ++u) {
        device const uchar* blk = wrow + ulong(u) * 34ul;
        const T d = T(*(device const half*)blk);
        device const char* qs = (device const char*)(blk + 2 + c4 * 8);
        threadgroup T* wd = ws + r_w * 32 + c4 * 8;
        for (int j = 0; j < 8; ++j) wd[j] = T(qs[j]) * d;
        const int kbase = u * 32 + int(lane);
        threadgroup T* xd = xs + int(lane) * 8;
        for (int t = 0; t < GR_NTOK; ++t) xd[t] = T(xn[t * nin + kbase]);
        for (int t = GR_NTOK; t < 8; ++t) xd[t] = T(0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_matrix<T, 8, 8> A, B;
            simdgroup_load(A, ws + k8, 32);
            simdgroup_load(B, xs + k8 * 8, 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, ct[sg], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (int e = int(lane); e < 64; e += 32) {
            const int r = e >> 3, t = e & 7;
            const int row = row0 + r;
            if (t < GR_NTOK && row < nrows) {
                float v = 0.0f;
                for (int k = 0; k < KS; ++k) v += ct[k][e];
                if (row < int(a.hc_lr)) {
                    const float z = v / float(a.hc);
                    lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
                } else {
                    inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
                }
            }
        }
    }
}

// gr_up_mma_q8: 16 consecutive d across all hc = 4 streams (64 rows) per threadgroup, 8 simdgroups x 8 rows each.
// Stages the entire lo[GR_NTOK][hc_lr] (<= 320 x 8) in threadgroup memory once, then runs 8x8 T->float MMAs.
template <typename T>
kernel void gr_up_mma_q8_t(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                           device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                           constant GrArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup T lo_tg[320 * 8];
    threadgroup T w_tg[8][256];
    threadgroup float ct[8][64];
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    const int n = int(a.n_embd), lr = int(a.hc_lr);
    for (int k = int(tid); k < lr; k += 256) {
        threadgroup T* ld = lo_tg + k * 8;
        for (int t = 0; t < GR_NTOK; ++t) ld[t] = T(lo[t * lr + k]);
        for (int t = GR_NTOK; t < 8; ++t) ld[t] = T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = int(sg >> 1), d_half = 8 * int(sg & 1);
    const int d0 = int(tg.x) * 16 + d_half;
    const int r_w = int(lane >> 2), c4 = int(lane & 3);
    const int U = lr / 32;
    const uint rb = uint(U * 34);
    device const uchar* wrow = w_up + ulong(c * n + d0 + r_w) * rb;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup T* ws = w_tg[sg];
    for (int u = 0; u < U; ++u) {
        device const uchar* blk = wrow + ulong(u) * 34ul;
        const T d = T(*(device const half*)blk);
        device const char* qs = (device const char*)(blk + 2 + c4 * 8);
        threadgroup T* wd = ws + r_w * 32 + c4 * 8;
        for (int j = 0; j < 8; ++j) wd[j] = T(qs[j]) * d;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_matrix<T, 8, 8> A, B;
            simdgroup_load(A, ws + k8, 32);
            simdgroup_load(B, lo_tg + (u * 32 + k8) * 8, 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, ct[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < GR_NTOK) gate[t][c][d_half + r] = 1.0f / (1.0f + exp(-ct[sg][e]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int t = int(tid) / 16, j = int(tid) & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                              0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        raw[0] = m;
        if (xpmask & 1u) raw[plane] = m * q2s[j & 7];
        if (xpmask & 2u) raw[2 * plane] = m * p4s[j & 3];
        if (xpmask & 4u) raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        if (xh16 && (xpmask & (16u | 32u | 64u))) put_x16(xp, plane, t * n + dd, j, m);
        if (xpmask & 8u) msum[t][j] = m;
    }
    if (xpmask & 8u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}

template [[host_name("gr_down_mma_q8_4")]] kernel decltype(gr_down_mma_q8_t<4, half>) gr_down_mma_q8_t<4, half>;
template [[host_name("gr_down_mma_q8_8")]] kernel decltype(gr_down_mma_q8_t<8, half>) gr_down_mma_q8_t<8, half>;
template [[host_name("gr_down_mma_q8f32_4")]] kernel decltype(gr_down_mma_q8_t<4, float>) gr_down_mma_q8_t<4, float>;
template [[host_name("gr_down_mma_q8f32_8")]] kernel decltype(gr_down_mma_q8_t<8, float>) gr_down_mma_q8_t<8, float>;
template [[host_name("gr_up_mma_q8")]] kernel decltype(gr_up_mma_q8_t<half>) gr_up_mma_q8_t<half>;
template [[host_name("gr_up_mma_q8f32")]] kernel decltype(gr_up_mma_q8_t<float>) gr_up_mma_q8_t<float>;
