// metal/kernels/mma.metal - a GEMV for windows of tokens on the simdgroup matrix units (after quant/units.metal).
//
// y[t][r] = W[r] . x[t] for NTOK (1..8) tokens: each simdgroup owns 8 rows; the K axis runs in chunks of 128.  Per
// chunk the simdgroup decodes its 8 x 128 weights - with ref_quant's arithmetic, so a tile element is exactly the
// dequantized weight - into threadgroup memory, then 16 simdgroup_multiply_accumulate steps take A = the 8 x 8 weight
// tile and B = the 8 (k) x 8 (token) slice of x, loaded transposed straight from device memory (x has 8 rows: the
// tokens past the window are padding, and an output column depends only on its own token).
//
// Activations are the raw plane (no pre-scaling); n_in must be a multiple of 128.  Every format's units sit inside
// one 128-wide chunk: Q4_K/Q5_K units span 64 positions, Q6_K units 128, the others are contiguous.

// ---- decoders to actual weights: w[UNIT] and the chunk offsets of its two halves (p0: w[0..H), p1: w[H..UNIT)) ----
template <int F> struct DW {
    // generic: w = s * q (quant.metal's deq is ref_quant's order: the scale times the code), contiguous
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint* tab) {
        constexpr int UNIT = fmt<F>::UNIT, UPB = fmt<F>::QK / UNIT;
        float q[UNIT];
        const float s = deq<F>(row + (u / UPB) * fmt<F>::BB, u % UPB, q, tab);
        for (int j = 0; j < UNIT; ++j) w[j] = q[j] * s;
        p0 = u * UNIT - k0;
        p1 = p0 + UNIT / 2;
    }
};
// Q2_0: (code - 1) * d
template <> struct DW<T_Q2_0> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 18;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        const float d = rdh(b);
        for (int j = 0; j < 8; ++j) {
            w[j] = float(int((a >> (2 * j)) & 3) - 1) * d;
            w[8 + j] = float(int((c >> (2 * j)) & 3) - 1) * d;
        }
        p0 = 16 * u - k0;
        p1 = p0 + 8;
    }
};
template <> struct DW<T_Q5_1> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint* tab) {
        device const uchar* b = row + u * 24;
        float q[32];
        const float d = deq<T_Q5_1>(b, 0, q, tab), m = rdh(b + 2);
        for (int j = 0; j < 32; ++j) w[j] = q[j] * d + m;
        p0 = 32 * u - k0;
        p1 = p0 + 16;
    }
};
template <> struct DW<T_F32> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const float* p = (device const float*)(row + 64 * u);
        for (int j = 0; j < 16; ++j) w[j] = p[j];
        p0 = 16 * u - k0;
        p1 = p0 + 8;
    }
};
template <> struct DW<T_BF16> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uint4* p = (device const uint4*)(row + 32 * u);
        const uint4 a = p[0], c = p[1];
        const uint v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int k = 0; k < 8; ++k) {
            w[2 * k] = as_type<float>(v[k] << 16);
            w[2 * k + 1] = as_type<float>(v[k] & 0xFFFF0000u);
        }
        p0 = 16 * u - k0;
        p1 = p0 + 8;
    }
};
// Q4_K / Q5_K: d1 * code - m1 (ref: d * sc, dmin * m), runs at 256b + 64c + 16m and + 32
template <> struct DW<T_Q4_K> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 144;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        const float d1 = d * s1, mm1 = dm * m1, d2 = d * s2, mm2 = dm * m2;
        device const uchar* q = b + 16 + 32 * c + 16 * m;
        for (int j = 0; j < 16; ++j) {
            w[j] = d1 * float(q[j] & 15) - mm1;
            w[16 + j] = d2 * float(q[j] >> 4) - mm2;
        }
        p0 = 256 * (u >> 3) + 64 * c + 16 * m - k0;
        p1 = p0 + 32;
    }
};
template <> struct DW<T_Q5_K> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 176;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        const float d1 = d * s1, mm1 = dm * m1, d2 = d * s2, mm2 = dm * m2;
        device const uchar* ql = b + 48 + 32 * c + 16 * m;
        device const uchar* qh = b + 16 + 16 * m;
        const uchar u1 = uchar(1 << (2 * c)), u2 = uchar(2 << (2 * c));
        for (int j = 0; j < 16; ++j) {
            w[j] = d1 * float((ql[j] & 15) + ((qh[j] & u1) ? 16 : 0)) - mm1;
            w[16 + j] = d2 * float((ql[j] >> 4) + ((qh[j] & u2) ? 16 : 0)) - mm2;
        }
        p0 = 256 * (u >> 3) + 64 * c + 16 * m - k0;
        p1 = p0 + 32;
    }
};
// Q6_K: d * sc * (code - 32), runs at 256b + 128n + 32p + 16m and + 64
template <> struct DW<T_Q6_K> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 210;
        const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
        device const uchar* ql = b + 64 * n + 32 * p + 16 * m;
        device const uchar* qh = b + 128 + 32 * n + 16 * m;
        device const char* sc = (device const char*)(b + 192);
        const float d = rdh(b + 208);
        const float ds1 = d * float(sc[8 * n + m + 2 * p]), ds2 = d * float(sc[8 * n + m + 2 * p + 4]);
        for (int j = 0; j < 16; ++j) {
            const int c1 = int((ql[j] & 15) | (((qh[j] >> (2 * p)) & 3) << 4)) - 32;
            const int c2 = int((ql[j] >> 4) | (((qh[j] >> (2 * p + 4)) & 3) << 4)) - 32;
            w[j] = ds1 * float(c1);
            w[16 + j] = ds2 * float(c2);
        }
        p0 = 256 * (u >> 3) + 128 * n + 32 * p + 16 * m - k0;
        p1 = p0 + 64;
    }
};
// Q3_K: d_all * (sc - 32) * (code - (hbit ? 0 : 4)), contiguous 32
template <> struct DW<T_Q3_K> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 110;
        const int n = (u >> 2) & 1, j = u & 3;
        device const uchar* q = b + 32 + 32 * n;
        device const uchar* hm = b;
        device const uchar* s = b + 96;
        const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
        const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(b + 108);
        const float dl1 = d * float(l1 - 32), dl2 = d * float(l2 - 32);
        const uchar hb = uchar(1 << (4 * n + j));
        for (int l = 0; l < 16; ++l) {
            w[l] = dl1 * float(int((q[l] >> (2 * j)) & 3) - ((hm[l] & hb) ? 0 : 4));
            w[16 + l] = dl2 * float(int((q[l + 16] >> (2 * j)) & 3) - ((hm[l + 16] & hb) ? 0 : 4));
        }
        p0 = 32 * u - k0;
        p1 = p0 + 16;
    }
};
// Q2_K: d * (sc & 0xF) * ((q >> 2j) & 3) - dmin * (sc >> 4), contiguous 32
template <> struct DW<T_Q2_K> {
    static inline void run(device const uchar* row, int u, int k0, thread float* w, thread int& p0, thread int& p1,
                           threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 84;
        const int n = (u >> 2) & 1, j = u & 3;
        device const uchar* q = b + 16 + 32 * n;
        const uchar s1 = b[8 * n + 2 * j], s2 = b[8 * n + 2 * j + 1];
        const float d = rdh(b + 80), dm = rdh(b + 82);
        const float d1 = d * float(s1 & 0xF), m1 = dm * float(s1 >> 4);
        const float d2 = d * float(s2 & 0xF), m2 = dm * float(s2 >> 4);
        for (int l = 0; l < 16; ++l) {
            w[l] = d1 * float((q[l] >> (2 * j)) & 3) - m1;
            w[16 + l] = d2 * float((q[l + 16] >> (2 * j)) & 3) - m2;
        }
        p0 = 32 * u - k0;
        p1 = p0 + 16;
    }
};

struct MmaArgs {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint x_stride;   // floats between the 8 token rows of x
    uint y_stride;
};
constant int MMA_NTOK [[function_constant(4)]];

template <int F, int SG>
kernel void gemv_mma(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, UPC = 128 / UNIT, H = UNIT / 2;
    threadgroup float wt[SG][8 * 128];
    threadgroup float ct[SG][64];
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row0 = (int(tg.x) * SG + sg) * 8;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup float* w8 = wt[sg];
    for (int k0 = 0; k0 < int(a.n_in); k0 += 128) {
        for (int it = lane; it < 8 * UPC; it += 32) {
            const int r = it / UPC, uu = it - r * UPC;
            const int rr = min(row0 + r, int(a.n_out) - 1);
            float w[UNIT];
            int p0, p1;
            DW<F>::run(W + ulong(rr) * a.row_bytes, k0 / UNIT + uu, k0, w, p0, p1, tab);
            for (int j = 0; j < H; ++j) {
                w8[r * 128 + p0 + j] = w[j];
                w8[r * 128 + p1 + j] = w[H + j];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k8 = 0; k8 < 128; k8 += 8) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, w8 + k8, 128);
            simdgroup_load(B, x + k0 + k8, a.x_stride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, ct[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = lane; e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < MMA_NTOK && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = ct[sg][e];
    }
}

#define MM(F, S) template [[host_name("gemv_mma_" #F "_" #S)]] kernel decltype(gemv_mma<F, S>) gemv_mma<F, S>;
#define MM_SET(F) MM(F, 1) MM(F, 2) MM(F, 4)
MM_SET(T_BF16) MM_SET(T_Q8_0) MM_SET(T_Q4_0) MM_SET(T_Q5_0) MM_SET(T_IQ4_NL) MM_SET(T_IQ4_XS) MM_SET(T_Q2_0)
MM_SET(T_IQ3_XXS) MM_SET(T_IQ3_S) MM_SET(T_Q2_K) MM_SET(T_Q3_K) MM_SET(T_Q4_K) MM_SET(T_Q5_K) MM_SET(T_Q6_K) MM_SET(T_NVFP4)

// ---- Fast staged simdgroup_matrix GEMV (opt-in: STRATA_METAL_DENSE_MMA) -------------------------------------------
// Fixes the bottlenecks of gemv_mma above on Apple Silicon:
//   1. Stages x[128 x 8] transposed into threadgroup memory ONCE per 128-K chunk (coalesced device reads, shared
//      across SG simdgroups, zero transpose penalty on simdgroup_load(B)).
//   2. Decodes weights directly into bank-conflict-free threadgroup tiles (WSTRIDE = CHUNK + pad, shifting each
//      of the 8 rows by +4 TG banks) using vectorized 4-lanes-per-row decoders (no float w[32] register array).
//   3. Supports half input tiles (simdgroup_half8x8 -> simdgroup_float8x8 FP32 accumulate: 2x MMA throughput,
//      half TG memory) and float input tiles (gemv_mma32).

template <int F, typename T> struct MmaChunk {
    enum { CHUNK = 128, WSTRIDE = (sizeof(T) == 2 ? 136 : 132) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint* tab) {
        constexpr int UNIT = fmt<F>::UNIT, UPC = 128 / UNIT, H = UNIT / 2;
        for (int it = int(lane); it < 8 * UPC; it += 32) {
            const int r = it / UPC, uu = it - r * UPC;
            const int rr = min(row0 + r, n_out - 1);
            float w[UNIT];
            int p0, p1;
            DW<F>::run(W + ulong(rr) * row_bytes, k0 / UNIT + uu, k0, w, p0, p1, tab);
            threadgroup T* wr = w8 + r * WSTRIDE;
            for (int j = 0; j < H; ++j) {
                wr[p0 + j] = T(w[j]);
                wr[p1 + j] = T(w[H + j]);
            }
        }
    }
};

template <typename T> struct MmaChunk<T_Q8_0, T> {
    enum { CHUNK = 32, WSTRIDE = (sizeof(T) == 2 ? 40 : 36) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), c4 = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* blk = W + ulong(rr) * row_bytes + ulong(k0 >> 5) * 34ul;
        const T d = T(*(device const half*)blk);
        device const ushort* p = (device const ushort*)(blk + 2 + c4 * 8);
        threadgroup T* wd = w8 + r * WSTRIDE + c4 * 8;
        const ushort v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
        typedef vec<T, 4> T4;
        *(threadgroup T4*)(wd) = T4(T(as_type<char>(uchar(v0 & 255))), T(as_type<char>(uchar(v0 >> 8))),
                                    T(as_type<char>(uchar(v1 & 255))), T(as_type<char>(uchar(v1 >> 8)))) * d;
        *(threadgroup T4*)(wd + 4) = T4(T(as_type<char>(uchar(v2 & 255))), T(as_type<char>(uchar(v2 >> 8))),
                                        T(as_type<char>(uchar(v3 & 255))), T(as_type<char>(uchar(v3 >> 8)))) * d;
    }
};

template <typename T> struct MmaChunk<T_IQ4_XS, T> {
    enum { CHUNK = 32, WSTRIDE = (sizeof(T) == 2 ? 40 : 36) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint* tab) {
        const int r = int(lane >> 2), c4 = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 136ul;
        const int ui = (k0 >> 5) & 7;
        const uint sh = *(device const ushort*)(b + 2);
        const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
        const T s = T(rdh(b) * float(ls - 32));
        device const ushort* p = (device const ushort*)(b + 8 + 16 * ui + 4 * c4);
        const ushort p0 = p[0], p1 = p[1];
        const half2 a0 = as_type<half2>(tab[p0 & 255]), a1 = as_type<half2>(tab[p0 >> 8]);
        const half2 b0 = as_type<half2>(tab[p1 & 255]), b1 = as_type<half2>(tab[p1 >> 8]);
        typedef vec<T, 4> T4;
        threadgroup T* wd0 = w8 + r * WSTRIDE + 4 * c4;
        *(threadgroup T4*)(wd0)      = T4(T(a0.x), T(a1.x), T(b0.x), T(b1.x)) * s;
        *(threadgroup T4*)(wd0 + 16) = T4(T(a0.y), T(a1.y), T(b0.y), T(b1.y)) * s;
    }
};

template <typename T> struct MmaChunk<T_Q4_K, T> {
    enum { CHUNK = 64, WSTRIDE = (sizeof(T) == 2 ? 72 : 68) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3), m = sub >> 1, h8 = sub & 1;
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 144ul;
        const int c = (k0 >> 6) & 3;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        const T d1 = T(d * s1), mm1 = T(dm * m1), d2 = T(d * s2), mm2 = T(dm * m2);
        device const uint* qp = (device const uint*)(b + 16 + 32 * c + 16 * m + 8 * h8);
        threadgroup T* o0 = w8 + r * WSTRIDE + 16 * m + 8 * h8;
        threadgroup T* o1 = o0 + 32;
        typedef vec<T, 4> T4;
        for (int w = 0; w < 2; ++w) {
            const uint v = qp[w];
            const T4 lo = T4(T(v & 15u), T((v >> 8) & 15u), T((v >> 16) & 15u), T((v >> 24) & 15u));
            const T4 hi = T4(T((v >> 4) & 15u), T((v >> 12) & 15u), T((v >> 20) & 15u), T((v >> 28) & 15u));
            *(threadgroup T4*)(o0 + 4 * w) = fma(lo, d1, -mm1);
            *(threadgroup T4*)(o1 + 4 * w) = fma(hi, d2, -mm2);
        }
    }
};

template <typename T> struct MmaChunk<T_Q5_K, T> {
    enum { CHUNK = 64, WSTRIDE = (sizeof(T) == 2 ? 72 : 68) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3), m = sub >> 1, h8 = sub & 1;
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 176ul;
        const int c = (k0 >> 6) & 3;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        const T d1 = T(d * s1), mm1 = T(dm * m1), d2 = T(d * s2), mm2 = T(dm * m2);
        device const uint* ql = (device const uint*)(b + 48 + 32 * c + 16 * m + 8 * h8);
        device const uint* qh = (device const uint*)(b + 16 + 16 * m + 8 * h8);
        const uint s1b = uint(2 * c), s2b = uint(2 * c + 1);
        threadgroup T* o0 = w8 + r * WSTRIDE + 16 * m + 8 * h8;
        threadgroup T* o1 = o0 + 32;
        typedef vec<T, 4> T4;
        for (int w = 0; w < 2; ++w) {
            const uint vl = ql[w], vh = qh[w];
            const T4 lo = T4(
                T((vl & 15u) | (((vh >> s1b) & 1u) << 4)),
                T(((vl >> 8) & 15u) | (((vh >> (8 + s1b)) & 1u) << 4)),
                T(((vl >> 16) & 15u) | (((vh >> (16 + s1b)) & 1u) << 4)),
                T(((vl >> 24) & 15u) | (((vh >> (24 + s1b)) & 1u) << 4)));
            const T4 hi = T4(
                T(((vl >> 4) & 15u) | (((vh >> s2b) & 1u) << 4)),
                T(((vl >> 12) & 15u) | (((vh >> (8 + s2b)) & 1u) << 4)),
                T(((vl >> 20) & 15u) | (((vh >> (16 + s2b)) & 1u) << 4)),
                T(((vl >> 28) & 15u) | (((vh >> (24 + s2b)) & 1u) << 4)));
            *(threadgroup T4*)(o0 + 4 * w) = fma(lo, d1, -mm1);
            *(threadgroup T4*)(o1 + 4 * w) = fma(hi, d2, -mm2);
        }
    }
};

template <typename T> struct MmaChunk<T_Q6_K, T> {
    enum { CHUNK = 128, WSTRIDE = (sizeof(T) == 2 ? 136 : 132) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3), m = sub >> 1, p = sub & 1;
        const int rr = min(row0 + r, n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 210ul;
        const int n = (k0 >> 7) & 1;
        device const ushort* ql = (device const ushort*)(b + 64 * n + 32 * p + 16 * m);
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + 16 * m);
        device const char* sc = (device const char*)(b + 192);
        const float d = rdh(b + 208);
        const T ds1 = T(d * float(sc[8 * n + m + 2 * p]));
        const T ds2 = T(d * float(sc[8 * n + m + 2 * p + 4]));
        threadgroup T* o0 = w8 + r * WSTRIDE + 32 * p + 16 * m;
        threadgroup T* o1 = o0 + 64;
        const uint sh1 = uint(2 * p), sh2 = uint(2 * p + 4);
        typedef vec<T, 4> T4;
        for (int w = 0; w < 8; w += 2) {
            const ushort vl0 = ql[w], vh0 = qh[w], vl1 = ql[w + 1], vh1 = qh[w + 1];
            const T4 c0 = T4(
                T(int((vl0 & 15u) | (((vh0 >> sh1) & 3u) << 4)) - 32),
                T(int(((vl0 >> 8) & 15u) | ((((vh0 >> 8) >> sh1) & 3u) << 4)) - 32),
                T(int((vl1 & 15u) | (((vh1 >> sh1) & 3u) << 4)) - 32),
                T(int(((vl1 >> 8) & 15u) | ((((vh1 >> 8) >> sh1) & 3u) << 4)) - 32));
            const T4 c1 = T4(
                T(int(((vl0 >> 4) & 15u) | (((vh0 >> sh2) & 3u) << 4)) - 32),
                T(int(((vl0 >> 12) & 15u) | ((((vh0 >> 8) >> sh2) & 3u) << 4)) - 32),
                T(int(((vl1 >> 4) & 15u) | (((vh1 >> sh2) & 3u) << 4)) - 32),
                T(int(((vl1 >> 12) & 15u) | ((((vh1 >> 8) >> sh2) & 3u) << 4)) - 32));
            *(threadgroup T4*)(o0 + 2 * w) = c0 * ds1;
            *(threadgroup T4*)(o1 + 2 * w) = c1 * ds2;
        }
    }
};

template <typename T> struct MmaChunk<T_BF16, T> {
    enum { CHUNK = 32, WSTRIDE = (sizeof(T) == 2 ? 40 : 36) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), c4 = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const uint4* p = (device const uint4*)(W + ulong(rr) * row_bytes + ulong(k0) * 2ul + ulong(c4) * 16ul);
        const uint4 v = p[0];
        typedef vec<T, 4> T4;
        threadgroup T* wd = w8 + r * WSTRIDE + c4 * 8;
        *(threadgroup T4*)(wd)     = T4(T(as_type<float>(v.x << 16)), T(as_type<float>(v.x & 0xFFFF0000u)),
                                        T(as_type<float>(v.y << 16)), T(as_type<float>(v.y & 0xFFFF0000u)));
        *(threadgroup T4*)(wd + 4) = T4(T(as_type<float>(v.z << 16)), T(as_type<float>(v.z & 0xFFFF0000u)),
                                        T(as_type<float>(v.w << 16)), T(as_type<float>(v.w & 0xFFFF0000u)));
    }
};

template <typename T> struct MmaChunk<T_F32, T> {
    enum { CHUNK = 32, WSTRIDE = (sizeof(T) == 2 ? 40 : 36) };
    static inline void decode(device const uchar* W, int row0, int n_out, uint row_bytes, int k0,
                              threadgroup T* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), c4 = int(lane & 3);
        const int rr = min(row0 + r, n_out - 1);
        device const float4* p = (device const float4*)(W + ulong(rr) * row_bytes + ulong(k0) * 4ul + ulong(c4) * 32ul);
        const float4 v0 = p[0], v1 = p[1];
        typedef vec<T, 4> T4;
        threadgroup T* wd = w8 + r * WSTRIDE + c4 * 8;
        *(threadgroup T4*)(wd)     = T4(T(v0.x), T(v0.y), T(v0.z), T(v0.w));
        *(threadgroup T4*)(wd + 4) = T4(T(v1.x), T(v1.y), T(v1.z), T(v1.w));
    }
};

template <int F, int SG, typename T>
kernel void gemv_mma_fast(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int CHUNK = MmaChunk<F, T>::CHUNK;
    constexpr int WSTRIDE = MmaChunk<F, T>::WSTRIDE;
    constexpr int XSTRIDE = (sizeof(T) == 2 ? 136 : 132);
    threadgroup T xt[8 * XSTRIDE];
    threadgroup T wt[SG][8 * WSTRIDE];
    threadgroup float ct[SG][64];
    threadgroup uint tab[fmt<F>::TAB];
    typedef vec<T, 4> T4;
    load_tab<F>(tab, tid, SG * 32);
    // Zero-fill padding token rows once before the K loop
    if (MMA_NTOK < 8) {
        for (int e = int(tid); e < (8 - MMA_NTOK) * 32; e += SG * 32) {
            const int t = MMA_NTOK + (e >> 5), k4 = (e & 31) << 2;
            *(threadgroup T4*)(xt + t * XSTRIDE + k4) = T4(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row0 = (int(tg.x) * SG + int(sg)) * 8;
    const int n_out = int(a.n_out);
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup T* w8 = wt[sg];
    for (int k0 = 0; k0 < int(a.n_in); k0 += 128) {
        for (int e = int(tid); e < 32 * MMA_NTOK; e += SG * 32) {
            const int t = e >> 5, k4 = (e & 31) << 2;
            const float4 xv = *(device const float4*)(x + t * int(a.x_stride) + k0 + k4);
            *(threadgroup T4*)(xt + t * XSTRIDE + k4) = T4(T(xv.x), T(xv.y), T(xv.z), T(xv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ks = 0; ks < 128; ks += CHUNK) {
            MmaChunk<F, T>::decode(W, row0, n_out, a.row_bytes, k0 + ks, w8, lane, tab);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int k8 = 0; k8 < CHUNK; k8 += 8) {
                simdgroup_matrix<T, 8, 8> A, B;
                simdgroup_load(A, w8 + k8, WSTRIDE);
                simdgroup_load(B, xt + ks + k8, XSTRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C, A, B, C);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, ct[sg], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < MMA_NTOK && row0 + r < n_out) y[t * int(a.y_stride) + row0 + r] = ct[sg][e];
    }
}

// Split-K variant for small n_out (e.g., 256/512/2048): 8 output rows per TG, KS simdgroups split K in 128-chunks.
// Zero threadgroup_barrier inside the K loop!
template <int F, int KS, typename T>
kernel void gemv_mma_sk(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int CHUNK = MmaChunk<F, T>::CHUNK;
    constexpr int WSTRIDE = MmaChunk<F, T>::WSTRIDE;
    threadgroup T wt[KS][8 * WSTRIDE];
    threadgroup T xt[KS][CHUNK * 8];
    threadgroup float ct[KS][64];
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, KS * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row0 = int(tg.x) * 8;
    const int n_out = int(a.n_out);
    const int n_ch = int(a.n_in) / CHUNK;
    const int c0 = int(sg) * n_ch / KS, c1 = (int(sg) + 1) * n_ch / KS;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup T* w8 = wt[sg];
    threadgroup T* xs = xt[sg];
    if (MMA_NTOK < 8) {
        for (int k = int(lane); k < CHUNK; k += 32) {
            for (int t = MMA_NTOK; t < 8; ++t) xs[k * 8 + t] = T(0);
        }
    }
    for (int ci = c0; ci < c1; ++ci) {
        const int k0 = ci * CHUNK;
        MmaChunk<F, T>::decode(W, row0, n_out, a.row_bytes, k0, w8, lane, tab);
        for (int e = int(lane); e < CHUNK * MMA_NTOK; e += 32) {
            const int t = e / CHUNK, k = e - t * CHUNK;
            xs[k * 8 + t] = T(x[t * int(a.x_stride) + k0 + k]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int k8 = 0; k8 < CHUNK; k8 += 8) {
            simdgroup_matrix<T, 8, 8> A, B;
            simdgroup_load(A, w8 + k8, WSTRIDE);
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
            if (t < MMA_NTOK && row0 + r < n_out) {
                float v = 0.0f;
                for (int k = 0; k < KS; ++k) v += ct[k][e];
                y[t * int(a.y_stride) + row0 + r] = v;
            }
        }
    }
}

#define MM16_(F, S) template [[host_name("gemv_mma16_" #F "_" #S)]] kernel decltype(gemv_mma_fast<F, S, half>) gemv_mma_fast<F, S, half>;
#define MM32_(F, S) template [[host_name("gemv_mma32_" #F "_" #S)]] kernel decltype(gemv_mma_fast<F, S, float>) gemv_mma_fast<F, S, float>;
#define MM16K_(F, K) template [[host_name("gemv_mma16k_" #F "_" #K)]] kernel decltype(gemv_mma_sk<F, K, half>) gemv_mma_sk<F, K, half>;
#define MM32K_(F, K) template [[host_name("gemv_mma32k_" #F "_" #K)]] kernel decltype(gemv_mma_sk<F, K, float>) gemv_mma_sk<F, K, float>;
#define MM16(F, S) MM16_(F, S)
#define MM32(F, S) MM32_(F, S)
#define MM16K(F, K) MM16K_(F, K)
#define MM32K(F, K) MM32K_(F, K)
#define MM_FAST_SMALL(F) MM16(F, 2) MM16(F, 4) MM32(F, 2) MM32(F, 4) MM16K(F, 4) MM32K(F, 4)
#define MM_FAST_BIG(F)   MM16(F, 2) MM16(F, 4) MM32(F, 2) MM32(F, 4) MM16K(F, 4) MM32K(F, 2)
MM_FAST_SMALL(T_F32) MM_FAST_SMALL(T_BF16) MM_FAST_SMALL(T_Q8_0) MM_FAST_SMALL(T_IQ4_XS)
MM_FAST_SMALL(T_Q4_K) MM_FAST_SMALL(T_Q5_K)
MM_FAST_BIG(T_Q6_K) MM_FAST_BIG(T_Q3_K) MM_FAST_BIG(T_Q2_0)

// ---- Sprint 2A: 2x1 Multi-Tile simdgroup_matrix GEMV (16 rows/simdgroup, B cached in registers, TG ct alias) ----
// Processes 16 output rows per simdgroup (two 8x8 accumulators C0, C1) reusing a single 8-row weight scratch
// buffer w8 per simdgroup and holding B tiles in registers across both 8-row halves (2x fewer B loads, 2x fewer
// x DRAM fetches across TGs, zero extra ct TG memory via alias).
template <int F, int SG, typename T>
kernel void gemv_mma_2r(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int CHUNK = MmaChunk<F, T>::CHUNK;
    constexpr int WSTRIDE = MmaChunk<F, T>::WSTRIDE;
    constexpr int XSTRIDE = (sizeof(T) == 2 ? 136 : 132);
    constexpr int NK8 = CHUNK / 8;
    threadgroup T xt[8 * XSTRIDE];
    // Alias wt (SG * 8 * WSTRIDE * sizeof(T)) with ct (SG * 64 * 4 bytes) — wt is always >= 256 bytes/sg
    threadgroup T wt[SG][8 * WSTRIDE];
    threadgroup uint tab[fmt<F>::TAB];
    typedef vec<T, 4> T4;
    if (fmt<F>::TAB > 1) load_tab<F>(tab, tid, SG * 32);
    if (MMA_NTOK < 8) {
        for (int e = int(tid); e < (8 - MMA_NTOK) * 32; e += SG * 32) {
            const int t = MMA_NTOK + (e >> 5), k4 = (e & 31) << 2;
            *(threadgroup T4*)(xt + t * XSTRIDE + k4) = T4(0);
        }
    }
    if (fmt<F>::TAB > 1 || MMA_NTOK < 8) threadgroup_barrier(mem_flags::mem_threadgroup);
    const int row0 = (int(tg.x) * SG + int(sg)) * 16;
    const int n_out = int(a.n_out);
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup T* w8 = wt[sg];
    for (int k0 = 0; k0 < int(a.n_in); k0 += 128) {
        for (int e = int(tid); e < 32 * MMA_NTOK; e += SG * 32) {
            const int t = e >> 5, k4 = (e & 31) << 2;
            const float4 xv = *(device const float4*)(x + t * int(a.x_stride) + k0 + k4);
            *(threadgroup T4*)(xt + t * XSTRIDE + k4) = T4(T(xv.x), T(xv.y), T(xv.z), T(xv.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int ks = 0; ks < 128; ks += CHUNK) {
            MmaChunk<F, T>::decode(W, row0, n_out, a.row_bytes, k0 + ks, w8, lane, tab);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (NK8 <= 8) {
                simdgroup_matrix<T, 8, 8> B[NK8 <= 8 ? NK8 : 1];
                for (int bi = 0; bi < NK8; ++bi) {
                    simdgroup_matrix<T, 8, 8> A;
                    simdgroup_load(A, w8 + bi * 8, WSTRIDE);
                    simdgroup_load(B[bi], xt + ks + bi * 8, XSTRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A, B[bi], C0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (row0 + 8 < n_out) {
                    MmaChunk<F, T>::decode(W, row0 + 8, n_out, a.row_bytes, k0 + ks, w8, lane, tab);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int bi = 0; bi < NK8; ++bi) {
                        simdgroup_matrix<T, 8, 8> A;
                        simdgroup_load(A, w8 + bi * 8, WSTRIDE);
                        simdgroup_multiply_accumulate(C1, A, B[bi], C1);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (int k8 = 0; k8 < CHUNK; k8 += 8) {
                    simdgroup_matrix<T, 8, 8> A, B;
                    simdgroup_load(A, w8 + k8, WSTRIDE);
                    simdgroup_load(B, xt + ks + k8, XSTRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A, B, C0);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (row0 + 8 < n_out) {
                    MmaChunk<F, T>::decode(W, row0 + 8, n_out, a.row_bytes, k0 + ks, w8, lane, tab);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (int k8 = 0; k8 < CHUNK; k8 += 8) {
                        simdgroup_matrix<T, 8, 8> A, B;
                        simdgroup_load(A, w8 + k8, WSTRIDE);
                        simdgroup_load(B, xt + ks + k8, XSTRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C1, A, B, C1);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* cs = (threadgroup float*)w8;
    simdgroup_store(C0, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < MMA_NTOK && row0 + r < n_out) y[t * int(a.y_stride) + row0 + r] = cs[e];
    }
    if (row0 + 8 < n_out) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C1, cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
            const int r = e >> 3, t = e & 7;
            if (t < MMA_NTOK && row0 + 8 + r < n_out) y[t * int(a.y_stride) + row0 + 8 + r] = cs[e];
        }
    }
}

#ifdef STRATA_METAL_F16
// ---- Sprint 2A: SIMT Fused Shared-Expert Gate + Up + SwiGLU (Q8_0, LPR=16, SG=4 -> 8 rows/TG, ZERO TG barriers!) ----
// Reads XF_ half plane 0 ONCE for both W_gate and W_up, computes silu(g)*u in registers, writes XH_ raw + optional xh0.
// Eliminates 80 dispatches + 40 global GPU barriers + gsh_/ush_ DRAM traffic across 40 layers with 0 extra RAM!
struct ShexpGuArgs {
    ulong wg_off;
    ulong wu_off;
    uint n_in;
    uint n_ff;
    uint row_bytes;
    uint x_stride;
    uint max_t;
    uint pad;
};

template <int LPR, int SG>
kernel void shexp_gu_swiglu_q8_f16(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]],
                                   device float* xp [[buffer(2)]], constant ShexpGuArgs& a [[buffer(3)]],
                                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int li = int(lane % LPR);
    const int row = (int(tg.x) * SG + int(sg)) * RG + int(lane / LPR);
    if (row >= int(a.n_ff)) return;
    device const uchar* rg = W + a.wg_off + ulong(row) * a.row_bytes;
    device const uchar* ru = W + a.wu_off + ulong(row) * a.row_bytes;
    float ag[8], au[8];
    for (int t = 0; t < MMA_NTOK; ++t) ag[t] = au[t] = 0.0f;
    const int U = int(a.n_in) / 32;
    for (int u = li; u < U; u += LPR) {
        half qg[32], qu[32];
        float4 cg, cu;
        Dec16<T_Q8_0>::run(rg, u, qg, cg, nullptr);
        Dec16<T_Q8_0>::run(ru, u, qu, cu, nullptr);
        for (int t = 0; t < MMA_NTOK; ++t) {
            half xs[32];
            float xsum[2];
            X16<T_Q8_0>::load(xh + t * int(a.x_stride), nullptr, u, xs, xsum);
            ag[t] += unit_combine16<32>(qg, cg, xs, xsum);
            au[t] += unit_combine16<32>(qu, cu, xs, xsum);
        }
    }
    const uint plane = a.max_t * a.n_ff;
    for (int t = 0; t < MMA_NTOK; ++t) {
        const float gv = lane_sum<LPR>(ag[t]);
        const float uv = lane_sum<LPR>(au[t]);
        if (li == 0) {
            const float h = gv / (1.0f + exp(-gv)) * uv;
            const uint idx = uint(t) * a.n_ff + uint(row);
            xp[idx] = h;
            if (xh16 && (xpmask & 16u)) {
                device half* dst16 = (device half*)(xp + 4 * plane + plane / 16);
                dst16[idx] = half(h);
            }
        }
    }
}
#endif

#define MM2R16_(F, S) template [[host_name("gemv_mma16_2r_" #F "_" #S)]] kernel decltype(gemv_mma_2r<F, S, half>) gemv_mma_2r<F, S, half>;
#define MM2R32_(F, S) template [[host_name("gemv_mma32_2r_" #F "_" #S)]] kernel decltype(gemv_mma_2r<F, S, float>) gemv_mma_2r<F, S, float>;
#define MM2R16(F, S) MM2R16_(F, S)
#define MM2R32(F, S) MM2R32_(F, S)
#define MM2R_SET(F) MM2R16(F, 2) MM2R16(F, 4) MM2R32(F, 2) MM2R32(F, 4)
MM2R_SET(T_F32) MM2R_SET(T_BF16) MM2R_SET(T_Q8_0) MM2R_SET(T_IQ4_XS) MM2R_SET(T_Q4_K) MM2R_SET(T_Q5_K) MM2R_SET(T_Q6_K)

#ifdef STRATA_METAL_F16
template [[host_name("shexp_gu_swiglu_q8_f16")]] kernel decltype(shexp_gu_swiglu_q8_f16<16, 4>) shexp_gu_swiglu_q8_f16<16, 4>;
#endif

// ---- Phase 4e: 256-Superblock Vectorized Dual-Tile simdgroup_matrix GEMV (0 extra RAM, M4 Pro ALU fix) ------------
// Combines the strengths of MmaChunk (4 lanes/row vectorized loads + half4 TG stores) with 256-superblock staging:
//   1. Stages xt[256][8] ALREADY TRANSPOSED once per 256-element superblock (zero transposed=true on B loads,
//      2x-4x fewer threadgroup_barriers).
//   2. Loads superblock headers (d, dm, scales[12], Q5_K qh[8B], IQ4_XS sh/sl) ONCE per 256 elements per lane
//      instead of 4x-8x redundantly.
//   3. Vectorized uchar4->half4 bit-unpacking (cuts Q5_K/Q6_K/Q4_K unpack ALU 4x-7x) + packed_ushort4 on Q6_K/Q8_0.
//   4. Dual-w8 NR_TILE=2 decodes 16 rows into w8_0 & w8_1 before a SINGLE simdgroup_barrier, then shares 1 B tile
//      register across C0 and C1 (2x fewer barriers, 2x MLP, zero B[8] register pressure).

static inline void scale_min_k4_u3(int j, uint s0, uint s1, uint s2, thread float& sc, thread float& mn) {
    if (j < 4) {
        sc = float((s0 >> (8 * j)) & 63u);
        mn = float((s1 >> (8 * j)) & 63u);
    } else {
        const int k = j - 4;
        const uint q0 = (s0 >> (8 * k)) & 0xFFu;
        const uint q4 = (s1 >> (8 * k)) & 0xFFu;
        const uint q8 = (s2 >> (8 * k)) & 0xFFu;
        sc = float((q8 & 0xFu) | ((q0 >> 6) << 4));
        mn = float((q8 >> 4) | ((q4 >> 6) << 4));
    }
}

template <int F> struct MmaSb;

template <> struct MmaSb<T_Q4_K> {
    enum { CHUNK = 64, WSTRIDE = 72 };
    struct State {
        device const uchar* b;
        uint4 hdr;
        float d, dm;
    };
    struct Raw { uint2 v2; };
    static inline State load_sb(device const uchar* W, int row0, int n_out, uint row_bytes, int k0, ushort lane) {
        const int rr = min(row0 + int(lane >> 2), n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 144ul;
        const uint4 hdr = uint4(*(device const packed_uint4*)b);
        return State{b, hdr, float(as_type<half>(ushort(hdr.x))), float(as_type<half>(ushort(hdr.x >> 16)))};
    }
    static inline Raw fetch_chunk(thread const State& st, int c, ushort lane) {
        return Raw{uint2(*(device const packed_uint2*)(st.b + 16 + 32 * c + 8 * int(lane & 3)))};
    }
    static inline void unpack_chunk(thread const State& st, thread const Raw& raw, int c,
                                    threadgroup half* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        float s1, m1, s2, m2;
        scale_min_k4_u3(2 * c, st.hdr.y, st.hdr.z, st.hdr.w, s1, m1);
        scale_min_k4_u3(2 * c + 1, st.hdr.y, st.hdr.z, st.hdr.w, s2, m2);
        const half d1 = half(st.d * s1), mm1 = half(-st.dm * m1);
        const half d2 = half(st.d * s2), mm2 = half(-st.dm * m2);
        threadgroup half* o0 = w8 + r * WSTRIDE + 8 * sub;
        threadgroup half* o1 = o0 + 32;
        *(threadgroup half4*)(o0)     = fma(half4(as_type<uchar4>(raw.v2.x & 0x0F0F0F0Fu)), d1, mm1);
        *(threadgroup half4*)(o0 + 4) = fma(half4(as_type<uchar4>(raw.v2.y & 0x0F0F0F0Fu)), d1, mm1);
        *(threadgroup half4*)(o1)     = fma(half4(as_type<uchar4>((raw.v2.x >> 4) & 0x0F0F0F0Fu)), d2, mm2);
        *(threadgroup half4*)(o1 + 4) = fma(half4(as_type<uchar4>((raw.v2.y >> 4) & 0x0F0F0F0Fu)), d2, mm2);
    }
    static inline void decode_chunk(thread const State& st, int c, threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const Raw raw = fetch_chunk(st, c, lane);
        unpack_chunk(st, raw, c, w8, lane, tab);
    }
};

template <> struct MmaSb<T_Q5_K> {
    enum { CHUNK = 64, WSTRIDE = 72 };
    struct State {
        device const uchar* b;
        uint4 hdr;
        uint2 vh;
        float d, dm;
    };
    struct Raw { uint2 vl; };
    static inline State load_sb(device const uchar* W, int row0, int n_out, uint row_bytes, int k0, ushort lane) {
        const int rr = min(row0 + int(lane >> 2), n_out - 1);
        const int sub = int(lane & 3);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 176ul;
        const uint4 hdr = uint4(*(device const packed_uint4*)b);
        const uint2 vh  = uint2(*(device const packed_uint2*)(b + 16 + 8 * sub));
        return State{b, hdr, vh, float(as_type<half>(ushort(hdr.x))), float(as_type<half>(ushort(hdr.x >> 16)))};
    }
    static inline Raw fetch_chunk(thread const State& st, int c, ushort lane) {
        return Raw{uint2(*(device const packed_uint2*)(st.b + 48 + 32 * c + 8 * int(lane & 3)))};
    }
    static inline void unpack_chunk(thread const State& st, thread const Raw& raw, int c,
                                    threadgroup half* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        float s1, m1, s2, m2;
        scale_min_k4_u3(2 * c, st.hdr.y, st.hdr.z, st.hdr.w, s1, m1);
        scale_min_k4_u3(2 * c + 1, st.hdr.y, st.hdr.z, st.hdr.w, s2, m2);
        const half d1 = half(st.d * s1), mm1 = half(-st.dm * m1);
        const half d2 = half(st.d * s2), mm2 = half(-st.dm * m2);
        const uint s1b = uint(2 * c), s2b = uint(2 * c + 1);
        const uint q0x = (raw.vl.x & 0x0F0F0F0Fu) | (((st.vh.x >> s1b) & 0x01010101u) << 4);
        const uint q0y = (raw.vl.y & 0x0F0F0F0Fu) | (((st.vh.y >> s1b) & 0x01010101u) << 4);
        const uint q1x = ((raw.vl.x >> 4) & 0x0F0F0F0Fu) | (((st.vh.x >> s2b) & 0x01010101u) << 4);
        const uint q1y = ((raw.vl.y >> 4) & 0x0F0F0F0Fu) | (((st.vh.y >> s2b) & 0x01010101u) << 4);
        threadgroup half* o0 = w8 + r * WSTRIDE + 8 * sub;
        threadgroup half* o1 = o0 + 32;
        *(threadgroup half4*)(o0)     = fma(half4(as_type<uchar4>(q0x)), d1, mm1);
        *(threadgroup half4*)(o0 + 4) = fma(half4(as_type<uchar4>(q0y)), d1, mm1);
        *(threadgroup half4*)(o1)     = fma(half4(as_type<uchar4>(q1x)), d2, mm2);
        *(threadgroup half4*)(o1 + 4) = fma(half4(as_type<uchar4>(q1y)), d2, mm2);
    }
    static inline void decode_chunk(thread const State& st, int c, threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const Raw raw = fetch_chunk(st, c, lane);
        unpack_chunk(st, raw, c, w8, lane, tab);
    }
};

template <> struct MmaSb<T_IQ4_XS> {
    enum { CHUNK = 64, WSTRIDE = 72 };
    struct State {
        device const uchar* b;
        float d;
        uint sh, sl;
    };
    struct Raw { uint2 qv; };
    static inline State load_sb(device const uchar* W, int row0, int n_out, uint row_bytes, int k0, ushort lane) {
        const int rr = min(row0 + int(lane >> 2), n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 136ul;
        const uint2 hdr = uint2(*(device const packed_uint2*)b);
        return State{b, float(as_type<half>(ushort(hdr.x))), hdr.x >> 16, hdr.y};
    }
    static inline Raw fetch_chunk(thread const State& st, int c, ushort lane) {
        return Raw{uint2(*(device const packed_uint2*)(st.b + 8 + 32 * c + 8 * int(lane & 3)))};
    }
    static inline void unpack_chunk(thread const State& st, thread const Raw& raw, int c,
                                    threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        const int u_hi = sub >> 1, h8 = sub & 1;
        const uint ui = uint(2 * c + u_hi);
        const int ls = int((st.sl >> (4 * ui)) & 15u) | int(((st.sh >> (2 * ui)) & 3u) << 4);
        const half s = half(st.d * float(ls - 32));
        const half2 a0 = as_type<half2>(tab[raw.qv.x & 255u]);
        const half2 a1 = as_type<half2>(tab[(raw.qv.x >> 8) & 255u]);
        const half2 a2 = as_type<half2>(tab[(raw.qv.x >> 16) & 255u]);
        const half2 a3 = as_type<half2>(tab[raw.qv.x >> 24]);
        const half2 b0 = as_type<half2>(tab[raw.qv.y & 255u]);
        const half2 b1 = as_type<half2>(tab[(raw.qv.y >> 8) & 255u]);
        const half2 b2 = as_type<half2>(tab[(raw.qv.y >> 16) & 255u]);
        const half2 b3 = as_type<half2>(tab[raw.qv.y >> 24]);
        threadgroup half* wd = w8 + r * WSTRIDE + 32 * u_hi + 8 * h8;
        *(threadgroup half4*)(wd)      = half4(a0.x, a1.x, a2.x, a3.x) * s;
        *(threadgroup half4*)(wd + 4)  = half4(b0.x, b1.x, b2.x, b3.x) * s;
        *(threadgroup half4*)(wd + 16) = half4(a0.y, a1.y, a2.y, a3.y) * s;
        *(threadgroup half4*)(wd + 20) = half4(b0.y, b1.y, b2.y, b3.y) * s;
    }
    static inline void decode_chunk(thread const State& st, int c, threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const Raw raw = fetch_chunk(st, c, lane);
        unpack_chunk(st, raw, c, w8, lane, tab);
    }
};

template <> struct MmaSb<T_Q6_K> {
    enum { CHUNK = 128, WSTRIDE = 136 };
    struct State {
        device const uchar* b;
        float d;
    };
    struct Raw {
        ushort4 ql0, ql1, qh0, qh1;
        char sc1, sc2;
    };
    static inline State load_sb(device const uchar* W, int row0, int n_out, uint row_bytes, int k0, ushort lane) {
        const int rr = min(row0 + int(lane >> 2), n_out - 1);
        device const uchar* b = W + ulong(rr) * row_bytes + ulong(k0 >> 8) * 210ul;
        return State{b, rdh(b + 208)};
    }
    static inline Raw fetch_chunk(thread const State& st, int n, ushort lane) {
        const int sub = int(lane & 3), m = sub >> 1, p = sub & 1;
        device const char* sc = (device const char*)(st.b + 192);
        device const packed_ushort4* qlp = (device const packed_ushort4*)(st.b + 64 * n + 32 * p + 16 * m);
        device const packed_ushort4* qhp = (device const packed_ushort4*)(st.b + 128 + 32 * n + 16 * m);
        return Raw{ushort4(qlp[0]), ushort4(qlp[1]), ushort4(qhp[0]), ushort4(qhp[1]),
                   sc[8 * n + m + 2 * p], sc[8 * n + m + 2 * p + 4]};
    }
    static inline void unpack_chunk(thread const State& st, thread const Raw& raw, int,
                                    threadgroup half* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3), m = sub >> 1, p = sub & 1;
        const float f1 = st.d * float(raw.sc1), f2 = st.d * float(raw.sc2);
        const half ds1 = half(f1), mds1 = half(-32.0f * f1);
        const half ds2 = half(f2), mds2 = half(-32.0f * f2);
        threadgroup half* o0 = w8 + r * WSTRIDE + 32 * p + 16 * m;
        threadgroup half* o1 = o0 + 64;
        const uint sh1 = uint(2 * p), sh2 = uint(2 * p + 4);
        const ushort4 qls[2] = {raw.ql0, raw.ql1};
        const ushort4 qhs[2] = {raw.qh0, raw.qh1};
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const ushort4 ql4 = qls[v], qh4 = qhs[v];
            const uint vl0 = as_type<uint>(ushort2(ql4.x, ql4.y));
            const uint vh0 = as_type<uint>(ushort2(qh4.x, qh4.y));
            const uint q00 = (vl0 & 0x0F0F0F0Fu) | (((vh0 >> sh1) & 0x03030303u) << 4);
            const uint q10 = ((vl0 >> 4) & 0x0F0F0F0Fu) | (((vh0 >> sh2) & 0x03030303u) << 4);
            *(threadgroup half4*)(o0 + 8 * v)     = fma(half4(as_type<uchar4>(q00)), ds1, mds1);
            *(threadgroup half4*)(o1 + 8 * v)     = fma(half4(as_type<uchar4>(q10)), ds2, mds2);
            const uint vl1 = as_type<uint>(ushort2(ql4.z, ql4.w));
            const uint vh1 = as_type<uint>(ushort2(qh4.z, qh4.w));
            const uint q01 = (vl1 & 0x0F0F0F0Fu) | (((vh1 >> sh1) & 0x03030303u) << 4);
            const uint q11 = ((vl1 >> 4) & 0x0F0F0F0Fu) | (((vh1 >> sh2) & 0x03030303u) << 4);
            *(threadgroup half4*)(o0 + 8 * v + 4) = fma(half4(as_type<uchar4>(q01)), ds1, mds1);
            *(threadgroup half4*)(o1 + 8 * v + 4) = fma(half4(as_type<uchar4>(q11)), ds2, mds2);
        }
    }
    static inline void decode_chunk(thread const State& st, int n, threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const Raw raw = fetch_chunk(st, n, lane);
        unpack_chunk(st, raw, n, w8, lane, tab);
    }
};

template <> struct MmaSb<T_Q8_0> {
    enum { CHUNK = 64, WSTRIDE = 72 };
    struct State {
        device const uchar* b;
    };
    struct Raw {
        ushort4 v0, v1;
        half d0, d1;
    };
    static inline State load_sb(device const uchar* W, int row0, int n_out, uint row_bytes, int k0, ushort lane) {
        const int rr = min(row0 + int(lane >> 2), n_out - 1);
        return State{W + ulong(rr) * row_bytes + ulong(k0 >> 5) * 34ul};
    }
    static inline Raw fetch_chunk(thread const State& st, int c, ushort lane) {
        const int sub = int(lane & 3);
        device const uchar* b0 = st.b + ulong(2 * c) * 34ul;
        device const uchar* b1 = b0 + 34ul;
        return Raw{ushort4(*(device const packed_ushort4*)(b0 + 2 + 8 * sub)),
                   ushort4(*(device const packed_ushort4*)(b1 + 2 + 8 * sub)),
                   *(device const half*)b0, *(device const half*)b1};
    }
    static inline void unpack_chunk(thread const State&, thread const Raw& raw, int,
                                    threadgroup half* w8, ushort lane, threadgroup const uint*) {
        const int r = int(lane >> 2), sub = int(lane & 3);
        threadgroup half* wd = w8 + r * WSTRIDE + 8 * sub;
        *(threadgroup half4*)(wd)      = half4(as_type<char4>(ushort2(raw.v0.x, raw.v0.y))) * raw.d0;
        *(threadgroup half4*)(wd + 4)  = half4(as_type<char4>(ushort2(raw.v0.z, raw.v0.w))) * raw.d0;
        *(threadgroup half4*)(wd + 32) = half4(as_type<char4>(ushort2(raw.v1.x, raw.v1.y))) * raw.d1;
        *(threadgroup half4*)(wd + 36) = half4(as_type<char4>(ushort2(raw.v1.z, raw.v1.w))) * raw.d1;
    }
    static inline void decode_chunk(thread const State& st, int c, threadgroup half* w8, ushort lane, threadgroup const uint* tab) {
        const Raw raw = fetch_chunk(st, c, lane);
        unpack_chunk(st, raw, c, w8, lane, tab);
    }
};

// ---- Phase 4e-xt: Zero-TG-barrier MMA reading pre-transposed device half xt[n_in][8] (L1/L2 resident) --------------
// Eliminates xt[256*8] TG staging (frees 4 KB TG/TG) and ALL threadgroup_barriers inside the K loop!
// xt1: double-buffered w8[2] + register-prefetched DRAM/MMA overlap (1 simdgroup_barrier/chunk).
// xt2: dual-row NR_TILE=2 (16 rows/SG, 1 B load per 2 MMAs, lowest register footprint for Q6_K lm_head).
struct XtoXtArgs {
    uint n_in;
    uint x_stride;
};
kernel void x_to_xt_f16(device const float* x [[buffer(0)]], device half* xt [[buffer(1)]],
                        constant XtoXtArgs& a [[buffer(2)]], uint k [[thread_position_in_grid]]) {
    if (k >= a.n_in) return;
    half v[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = (t < MMA_NTOK) ? half(x[ulong(t) * a.x_stride + k]) : 0.0h;
    device half4* dst = (device half4*)(xt + ulong(k) * 8ul);
    dst[0] = half4(v[0], v[1], v[2], v[3]);
    dst[1] = half4(v[4], v[5], v[6], v[7]);
}

template <int F, int SG>
kernel void gemv_mma_xt1(device const uchar* W [[buffer(0)]], device const half* xt_dev [[buffer(1)]],
                         device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int CHUNK = MmaSb<F>::CHUNK;
    constexpr int NCHUNK = 256 / CHUNK;
    constexpr int WSTRIDE = MmaSb<F>::WSTRIDE;
    threadgroup half wt[SG][2][8 * WSTRIDE];
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int row0 = (int(tg.x) * SG + int(sg)) * 8;
    const int n_out = int(a.n_out);
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    typename MmaSb<F>::State st = MmaSb<F>::load_sb(W, row0, n_out, a.row_bytes, 0, lane);
    MmaSb<F>::decode_chunk(st, 0, wt[sg][0], lane, tab);
    int buf = 0;
    for (int k0 = 0; k0 < int(a.n_in); k0 += 256) {
        #pragma unroll
        for (int c = 0; c < NCHUNK; ++c) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup half* w_cur = wt[sg][buf];
            threadgroup half* w_nxt = wt[sg][buf ^ 1];
            device const half* x_cur = xt_dev + ulong(k0 + c * CHUNK) * 8ul;
            // Issue next chunk's device loads BEFORE running MMAs to overlap DRAM latency with matrix ops
            typename MmaSb<F>::Raw r_nxt;
            typename MmaSb<F>::State st_nxt = st;
            const bool has_next_c = (c + 1 < NCHUNK);
            const bool has_next_k = (!has_next_c && (k0 + 256 < int(a.n_in)));
            if (has_next_c) {
                r_nxt = MmaSb<F>::fetch_chunk(st, c + 1, lane);
            } else if (has_next_k) {
                st_nxt = MmaSb<F>::load_sb(W, row0, n_out, a.row_bytes, k0 + 256, lane);
                r_nxt = MmaSb<F>::fetch_chunk(st_nxt, 0, lane);
            }
            #pragma unroll
            for (int k8 = 0; k8 < CHUNK; k8 += 8) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, w_cur + k8, WSTRIDE);
                simdgroup_load(B, x_cur + k8 * 8, 8);
                simdgroup_multiply_accumulate(C, A, B, C);
            }
            if (has_next_c) {
                MmaSb<F>::unpack_chunk(st, r_nxt, c + 1, w_nxt, lane, tab);
            } else if (has_next_k) {
                st = st_nxt;
                MmaSb<F>::unpack_chunk(st, r_nxt, 0, w_nxt, lane, tab);
            }
            buf ^= 1;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* cs = (threadgroup float*)wt[sg][0];
    simdgroup_store(C, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < MMA_NTOK && row0 + r < n_out) y[t * int(a.y_stride) + row0 + r] = cs[e];
    }
}

template <int F, int SG>
kernel void gemv_mma_xt2(device const uchar* W [[buffer(0)]], device const half* xt_dev [[buffer(1)]],
                         device float* y [[buffer(2)]], constant MmaArgs& a [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int CHUNK = MmaSb<F>::CHUNK;
    constexpr int NCHUNK = 256 / CHUNK;
    constexpr int WSTRIDE = MmaSb<F>::WSTRIDE;
    threadgroup half wt[SG][2][8 * WSTRIDE];
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int row0 = (int(tg.x) * SG + int(sg)) * 16;
    const int n_out = int(a.n_out);
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half* w8_0 = wt[sg][0];
    threadgroup half* w8_1 = wt[sg][1];
    for (int k0 = 0; k0 < int(a.n_in); k0 += 256) {
        const typename MmaSb<F>::State s0 = MmaSb<F>::load_sb(W, row0, n_out, a.row_bytes, k0, lane);
        const typename MmaSb<F>::State s1 = MmaSb<F>::load_sb(W, row0 + 8, n_out, a.row_bytes, k0, lane);
        #pragma unroll
        for (int c = 0; c < NCHUNK; ++c) {
            MmaSb<F>::decode_chunk(s0, c, w8_0, lane, tab);
            MmaSb<F>::decode_chunk(s1, c, w8_1, lane, tab);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device const half* x_cur = xt_dev + ulong(k0 + c * CHUNK) * 8ul;
            #pragma unroll
            for (int k8 = 0; k8 < CHUNK; k8 += 8) {
                simdgroup_half8x8 B, A0, A1;
                simdgroup_load(B, x_cur + k8 * 8, 8);
                simdgroup_load(A0, w8_0 + k8, WSTRIDE);
                simdgroup_multiply_accumulate(C0, A0, B, C0);
                simdgroup_load(A1, w8_1 + k8, WSTRIDE);
                simdgroup_multiply_accumulate(C1, A1, B, C1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* cs = (threadgroup float*)w8_0;
    simdgroup_store(C0, cs, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
        const int r = e >> 3, t = e & 7;
        if (t < MMA_NTOK && row0 + r < n_out) y[t * int(a.y_stride) + row0 + r] = cs[e];
    }
    if (row0 + 8 < n_out) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C1, cs, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
            const int r = e >> 3, t = e & 7;
            if (t < MMA_NTOK && row0 + 8 + r < n_out) y[t * int(a.y_stride) + row0 + 8 + r] = cs[e];
        }
    }
}

#define MMXT1_(F, S) template [[host_name("gemv_mma16_xt1_" #F "_" #S)]] kernel decltype(gemv_mma_xt1<F, S>) gemv_mma_xt1<F, S>;
#define MMXT2_(F, S) template [[host_name("gemv_mma16_xt2_" #F "_" #S)]] kernel decltype(gemv_mma_xt2<F, S>) gemv_mma_xt2<F, S>;
#define MMXT_SET(F) MMXT1_(F, 2) MMXT1_(F, 4) MMXT2_(F, 2) MMXT2_(F, 4)
MMXT_SET(T_Q8_0) MMXT_SET(T_IQ4_XS) MMXT_SET(T_Q4_K) MMXT_SET(T_Q5_K) MMXT_SET(T_Q6_K)
