// metal/kernels/units.metal - the dot of one unit with the window's tokens (after quant.metal).
//
// X<F>::load(xrow, u, xs, xsum) prepares unit u's x slice of one token (xrow = the token's row start), once per unit
// and shared by every weight row the lane reads: the UNIT x values in the order the decoder produces weights, and
// up to two partial sums (for the formats with an offset or a min).  Where the codes are read with the mask trick
// (an AND keeps a field in place, so the code arrives multiplied by 2^k), the x values are pre-scaled by 2^-k here:
// exact in float.

// the threadgroup-memory form (x staged once per threadgroup; the same values)
static inline void load16(threadgroup const float* p, thread float* xs) {
    threadgroup const float4* v = (threadgroup const float4*)p;
    for (int j = 0; j < 4; ++j) {
        const float4 a = v[j];
        xs[4 * j] = a.x;
        xs[4 * j + 1] = a.y;
        xs[4 * j + 2] = a.z;
        xs[4 * j + 3] = a.w;
    }
}
static inline void load16(device const float* p, thread float* xs) {
    device const float4* v = (device const float4*)p;
    for (int j = 0; j < 4; ++j) {
        const float4 a = v[j];
        xs[4 * j] = a.x;
        xs[4 * j + 1] = a.y;
        xs[4 * j + 2] = a.z;
        xs[4 * j + 3] = a.w;
    }
}

// ---- prepared x (xprep): XP holds, per token row of n floats, the kinds
//   XK_RAW  x                                  (every format without the mask trick)
//   XK_Q2   x * 4^-(i % 8)                     (Q2_0: 2-bit fields in place in a 16-bit word)
//   XK_P4   x * 2^-(8 (i % 4))                 (Q4_K, Q5_K: byte fields in place in a 32-bit word)
//   XK_P2   x * 2^-(8 (i % 2))                 (Q6_K, Q3_K: byte fields in place in a 16-bit word)
// and S16 = the sum of every 16 consecutive raw x (the formats with an offset or a min).
#define XK_RAW 0
#define XK_Q2 1
#define XK_P4 2
#define XK_P2 3
template <int F> struct XKind { enum { K = XK_RAW }; };
template <> struct XKind<T_Q2_0> { enum { K = XK_Q2 }; };
template <> struct XKind<T_Q4_K> { enum { K = XK_P4 }; };
template <> struct XKind<T_Q5_K> { enum { K = XK_P4 }; };
template <> struct XKind<T_Q6_K> { enum { K = XK_P2 }; };
template <> struct XKind<T_Q3_K> { enum { K = XK_P2 }; };
template <> struct XKind<T_Q2_K> { enum { K = XK_P2 }; };

// X<F>::load(xp, s16, u, xs, xsum): unit u's prepared x (xp = the token's row of the format's kind, s16 = its sums)
template <int F> struct X {
    template <typename P> static inline void load(P xp, P, int u, thread float* xs, thread float* xsum) {
        constexpr int UNIT = fmt<F>::UNIT;
        for (int k = 0; k < UNIT; k += 16) load16(xp + u * UNIT + k, xs + k);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct X<T_Q2_0> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        load16(xp + 16 * u, xs);
        xsum[0] = s16[u];
        xsum[1] = 0.0f;
    }
};
// Q4_K / Q5_K: unit (block b, chunk c, half m): run0 at 256b + 64c + 16m, run1 = run0 + 32
template <> struct X<T_Q4_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 16 * (u & 1);
        load16(xp + p0, xs);
        load16(xp + p0 + 32, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 2];
    }
};
template <> struct X<T_Q5_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        X<T_Q4_K>::load(xp, s16, u, xs, xsum);
    }
};
// Q6_K: unit (block b, half n, m, p): run0 at 256b + 128n + 32p + 16m, run1 = run0 + 64
template <> struct X<T_Q6_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
        load16(xp + p0, xs);
        load16(xp + p0 + 64, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 4];
    }
};
// Q5_1: 32 contiguous raw x, the two per-16 sums formed from them (the GEMVs that read Q5_1 - the routed down - get
// h without prepared sums)
template <> struct X<T_Q5_1> {
    template <typename P> static inline void load(P xp, P, int u, thread float* xs, thread float* xsum) {
        load16(xp + 32 * u, xs);
        load16(xp + 32 * u + 16, xs + 16);
        float a = 0.0f, b = 0.0f;
        for (int j = 0; j < 16; ++j) { a += xs[j]; b += xs[16 + j]; }
        xsum[0] = a;
        xsum[1] = b;
    }
};
// Q3_K / Q2_K: 32 contiguous, sums per 16
template <> struct X<T_Q3_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        load16(xp + 32 * u, xs);
        load16(xp + 32 * u + 16, xs + 16);
        xsum[0] = s16[2 * u];
        xsum[1] = s16[2 * u + 1];
    }
};
template <> struct X<T_Q2_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        X<T_Q3_K>::load(xp, s16, u, xs, xsum);
    }
};

// xprep: one thread per 16 consecutive values of one token row; XP = [4 kinds][n_tok][n] then S16 [n_tok][n / 16]
kernel void xprep(device const float* x [[buffer(0)]], device float* xp [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant uint& n_tok [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint per = n / 16;
    if (gid >= per * n_tok) return;
    const uint t = gid / per, i = gid % per;
    device const float* src = x + t * n + 16 * i;
    const uint plane = n_tok * n;
    device float* raw = xp + t * n + 16 * i;
    float v[16];
    load16(src, v);
    float s0 = 0, s1 = 0;
    for (int j = 0; j < 16; j += 2) { s0 += v[j]; s1 += v[j + 1]; }
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    for (int j = 0; j < 16; ++j) {
        raw[j] = v[j];
        if (xpmask & 1u) raw[plane + j] = v[j] * q2s[j & 7];
        if (xpmask & 2u) raw[2 * plane + j] = v[j] * p4s[j & 3];
        if (xpmask & 4u) raw[3 * plane + j] = (j & 1) ? v[j] * 0.00390625f : v[j];
        if (xh16 && (xpmask & (16u | 32u | 64u))) put_x16(xp, plane, t * n + 16 * i + j, j, v[j]);
    }
    if (xpmask & 8u) xp[4 * plane + t * per + i] = s0 + s1;
}

// ---- decoders: Dec<F>::run(row, u, q, sc) decodes unit u of a row into q[UNIT] and sc = (d1, d2, m1, m2), so that
// for any token: dot = d1 * sum_{j < UNIT/2} q[j] xs[j] + d2 * sum_{j >= UNIT/2} q[j] xs[j] - (m1 xsum0 + m2 xsum1)
// with xs, xsum from X<F>::load.  A unit's weights are decoded once per row and applied to every token.
template <int F> struct Dec {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint* tab) {
        constexpr int UNIT = fmt<F>::UNIT, UPB = fmt<F>::QK / UNIT;
        const float s = deq<F>(row + (u / UPB) * fmt<F>::BB, u % UPB, q, tab);
        sc = float4(s, s, 0.0f, 0.0f);
    }
};

template <> struct Dec<T_Q2_0> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 18;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        for (int j = 0; j < 8; ++j) {
            q[j] = float(a & ushort(3u << (2 * j)));
            q[8 + j] = float(c & ushort(3u << (2 * j)));
        }
        const float d = rdh(b);
        sc = float4(d, d, d, 0.0f);
    }
};

// Q2_0 with raw x: q = c - 1 (shift, and, convert, subtract), one scale
template <> struct Dec<T_Q2_0R> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 18;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        for (int j = 0; j < 8; ++j) {
            q[j] = float((a >> (2 * j)) & 3) - 1.0f;
            q[8 + j] = float((c >> (2 * j)) & 3) - 1.0f;
        }
        const float d = rdh(b);
        sc = float4(d, d, 0.0f, 0.0f);
    }
};

static inline void scale_min_k4(int j, device const uchar* q, thread float& d, thread float& m) {
    if (j < 4) {
        d = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        d = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
static inline void bytes4(uint w, thread float* q) {
    q[0] = float(w & 0xFFu);
    q[1] = float(w & 0xFF00u);
    q[2] = float(w & 0xFF0000u);
    q[3] = float(w & 0xFF000000u);
}
static inline void bytes2(ushort w, thread float* q) {
    q[0] = float(w & 0xFF);
    q[1] = float(w & 0xFF00);
}

template <> struct Dec<T_Q5_1> {   // w = d q + m:  sum = d (q . x) + m (sum x)
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + u * 24;
        const float d = deq<T_Q5_1>(b, 0, q, tab), m = rdh(b + 2);
        sc = float4(d, d, -m, -m);
    }
};

template <> struct Dec<T_Q4_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 144;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        device const uint* qp = (device const uint*)(b + 16 + 32 * c + 16 * m);
        for (int w = 0; w < 4; ++w) {
            const uint v = qp[w];
            bytes4(v & 0x0F0F0F0Fu, q + 4 * w);
            bytes4((v >> 4) & 0x0F0F0F0Fu, q + 16 + 4 * w);
        }
        sc = float4(d * s1, d * s2, dm * m1, dm * m2);
    }
};

template <> struct Dec<T_Q5_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 176;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        device const uint* qp = (device const uint*)(b + 48 + 32 * c + 16 * m);
        device const uint* hp = (device const uint*)(b + 16 + 16 * m);
        for (int w = 0; w < 4; ++w) {
            const uint v = qp[w], h = hp[w];
            bytes4((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4), q + 4 * w);
            bytes4(((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4), q + 16 + 4 * w);
        }
        sc = float4(d * s1, d * s2, dm * m1, dm * m2);
    }
};

template <> struct Dec<T_Q6_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 210;
        const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
        device const ushort* ql = (device const ushort*)(b + 64 * n + 32 * p + 16 * m);
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + 16 * m);
        device const char* scs = (device const char*)(b + 192);
        const float d = rdh(b + 208);
        for (int w = 0; w < 8; ++w) {
            const ushort l = ql[w], h = qh[w];
            bytes2((l & 0x0F0F) | (((h >> (2 * p)) & 0x0303) << 4), q + 2 * w);
            bytes2(((l >> 4) & 0x0F0F) | (((h >> (2 * p + 4)) & 0x0303) << 4), q + 16 + 2 * w);
        }
        const float d1 = d * float(scs[8 * n + m + 2 * p]), d2 = d * float(scs[8 * n + m + 2 * p + 4]);
        sc = float4(d1, d2, 32.0f * d1, 32.0f * d2);
    }
};

template <> struct Dec<T_Q3_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 110;
        const int n = (u >> 2) & 1, j = u & 3;
        // qs and hmask as packed (2-byte aligned) vectors: blocks are 110 bytes, so odd blocks are only 2-aligned
        device const packed_ushort4* qv = (device const packed_ushort4*)(b + 32 + 32 * n);
        device const packed_ushort4* hv = (device const packed_ushort4*)b;
        ushort qq[16], hm[16];
        for (int v = 0; v < 4; ++v) {
            const ushort4 a4 = ushort4(qv[v]), h4 = ushort4(hv[v]);
            qq[4 * v] = a4.x; qq[4 * v + 1] = a4.y; qq[4 * v + 2] = a4.z; qq[4 * v + 3] = a4.w;
            hm[4 * v] = h4.x; hm[4 * v + 1] = h4.y; hm[4 * v + 2] = h4.z; hm[4 * v + 3] = h4.w;
        }
        device const uchar* s = b + 96;
        const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
        const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(b + 108);
        const int hs = 4 * n + j;
        for (int w = 0; w < 8; ++w) {
            bytes2(((qq[w] >> (2 * j)) & 0x0303) | (((hm[w] >> hs) & 0x0101) << 2), q + 2 * w);
            bytes2(((qq[w + 8] >> (2 * j)) & 0x0303) | (((hm[w + 8] >> hs) & 0x0101) << 2), q + 16 + 2 * w);
        }
        const float d1 = d * float(l1 - 32), d2 = d * float(l2 - 32);
        sc = float4(d1, d2, 4.0f * d1, 4.0f * d2);
    }
};

template <> struct Dec<T_Q2_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 84;
        const int n = (u >> 2) & 1, j = u & 3;
        device const ushort* qv = (device const ushort*)(b + 16 + 32 * n);
        const uchar s1 = b[8 * n + 2 * j], s2 = b[8 * n + 2 * j + 1];
        const float d = rdh(b + 80), dm = rdh(b + 82);
        for (int w = 0; w < 8; ++w) {
            bytes2((qv[w] >> (2 * j)) & 0x0303, q + 2 * w);
            bytes2((qv[w + 8] >> (2 * j)) & 0x0303, q + 16 + 2 * w);
        }
        sc = float4(d * float(s1 & 0xF), d * float(s2 & 0xF), dm * float(s1 >> 4), dm * float(s2 >> 4));
    }
};

template <> struct Dec<T_F32> {   // 16 floats a unit (the Unsloth files' router / alpha / beta / inject rows)
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const float4* p = (device const float4*)(row + 64 * u);
        for (int k = 0; k < 4; ++k) {
            const float4 v = p[k];
            q[4 * k] = v.x; q[4 * k + 1] = v.y; q[4 * k + 2] = v.z; q[4 * k + 3] = v.w;
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

template <> struct Dec<T_BF16> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uint4* p = (device const uint4*)(row + 32 * u);
        const uint4 a = p[0], c = p[1];
        const uint v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int k = 0; k < 8; ++k) {
            q[2 * k] = as_type<float>(v[k] << 16);
            q[2 * k + 1] = as_type<float>(v[k] & 0xFFFF0000u);
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

// acc += unit dot of decoded q / sc with one token's prepared slice
template <int UNIT>
static inline float unit_combine(thread const float* q, float4 sc, thread const float* xs, thread const float* xsum) {
    constexpr int H = UNIT / 2;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < H; j += 2) {
        s0 = fma(q[j], xs[j], s0);
        s1 = fma(q[j + 1], xs[j + 1], s1);
        s2 = fma(q[H + j], xs[H + j], s2);
        s3 = fma(q[H + j + 1], xs[H + j + 1], s3);
    }
    return sc.x * (s0 + s1) + sc.y * (s2 + s3) - (sc.z * xsum[0] + sc.w * xsum[1]);
}

#ifdef STRATA_METAL_F16   // window.cpp compiles it in only under STRATA_METAL_F16=1
// ---- the fp16 window path (opt-in, STRATA_METAL_F16): the same decode into half, the window's x as a half plane, the
// products of a half unit (16 weights, 8 for Q2_0) summed in half, the scales and the sum across units in float.
// Unguarded: a product or a half unit's sum past 65504 is inf (IQ4_XS from |x| ~516, Q6_K ~1040, Q5_K ~2113, Q2_0
// ~21835; up to 8x lower for same-sign runs), and |x| below ~2^-6 (2^-8 kinds) or ~2^-8 (Q2_0's 4^-3) is subnormal.
static inline void bytes2h(ushort w, thread half* q) {
    q[0] = half(w & 0xFF);
    q[1] = half(w & 0xFF00);
}
template <int F> struct Dec16;
template <> struct Dec16<T_Q3_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 110;
        const int n = (u >> 2) & 1, j = u & 3;
        device const packed_ushort4* qv = (device const packed_ushort4*)(b + 32 + 32 * n);
        device const packed_ushort4* hv = (device const packed_ushort4*)b;
        ushort qq[16], hm[16];
        for (int v = 0; v < 4; ++v) {
            const ushort4 a4 = ushort4(qv[v]), h4 = ushort4(hv[v]);
            qq[4 * v] = a4.x; qq[4 * v + 1] = a4.y; qq[4 * v + 2] = a4.z; qq[4 * v + 3] = a4.w;
            hm[4 * v] = h4.x; hm[4 * v + 1] = h4.y; hm[4 * v + 2] = h4.z; hm[4 * v + 3] = h4.w;
        }
        device const uchar* s = b + 96;
        const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
        const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(b + 108);
        const int hs = 4 * n + j;
        for (int w = 0; w < 8; ++w) {
            bytes2h(((qq[w] >> (2 * j)) & 0x0303) | (((hm[w] >> hs) & 0x0101) << 2), q + 2 * w);
            bytes2h(((qq[w + 8] >> (2 * j)) & 0x0303) | (((hm[w + 8] >> hs) & 0x0101) << 2), q + 16 + 2 * w);
        }
        const float d1 = d * float(l1 - 32), d2 = d * float(l2 - 32);
        sc = float4(d1, d2, 4.0f * d1, 4.0f * d2);
    }
};
// Q3_K's prepared x (32 contiguous of the 2^-8 plane, sums per 16 in float) from the half plane
template <int F> struct X16;
template <> struct X16<T_Q3_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        device const half4* v = (device const half4*)(xp + 32 * u);
        for (int k = 0; k < 8; ++k) {
            const half4 a = v[k];
            xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
        }
        xsum[0] = s16[2 * u];
        xsum[1] = s16[2 * u + 1];
    }
};
template <int UNIT>
static inline float unit_combine16(thread const half* q, float4 sc, thread const half* xs, thread const float* xsum) {
    constexpr int H = UNIT / 2;
    half s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < H; j += 2) {
        s0 = fma(q[j], xs[j], s0);
        s1 = fma(q[j + 1], xs[j + 1], s1);
        s2 = fma(q[H + j], xs[H + j], s2);
        s3 = fma(q[H + j + 1], xs[H + j + 1], s3);
    }
    return sc.x * (float(s0) + float(s1)) + sc.y * (float(s2) + float(s3)) - (sc.z * xsum[0] + sc.w * xsum[1]);
}

// Pre-unpacked half4 threadgroup LUTs for the IQ2/IQ3 formats on the fp16 path (gemv16, moe_gu16, moe_down16):
// eliminates uchar->half conversion and bit-shift sign logic inside the hot loop (1 TG load + 1 XOR per 4 weights).
template <int F> struct fmt16 { enum { TAB = fmt<F>::TAB }; };
template <> struct fmt16<T_IQ3_XXS> { enum { TAB = 512 + 32 + 32 }; };     // 256 half4 (2048 B) + 128B ksigns + 16 ushort4 sign masks
template <> struct fmt16<T_IQ3_S>   { enum { TAB = 1024 + 32 }; };          // 512 half4 (4096 B) + 16 ushort4 sign masks
template <> struct fmt16<T_IQ2_XXS> { enum { TAB = 1024 + 32 + 32 }; };     // 512 half4 (4096 B) + 128B ksigns + 16 ushort4 sign masks
template <> struct fmt16<T_IQ2_XS>  { enum { TAB = 2048 + 32 + 32 }; };     // 1024 half4 (8192 B) + 128B ksigns + 16 ushort4 sign masks
template <> struct fmt16<T_IQ2_S>   { enum { TAB = 4096 + 32 }; };          // 2048 half4 (16384 B) + 16 ushort4 sign masks

static inline void load_sign4_mask(threadgroup uint* tab, int at, ushort tid, ushort nth) {
    threadgroup ushort4* sm = (threadgroup ushort4*)(tab + at);
    for (int i = tid; i < 16; i += nth)
        sm[i] = ushort4((i & 1) ? 0x8000 : 0, (i & 2) ? 0x8000 : 0, (i & 4) ? 0x8000 : 0, (i & 8) ? 0x8000 : 0);
}
template <int F> static inline void load_tab16(threadgroup uint* tab, ushort tid, ushort nth) {
    load_tab<F>(tab, tid, nth);
}
template <> inline void load_tab16<T_IQ3_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    if (ctab) return;
    threadgroup ushort4* gt = (threadgroup ushort4*)tab;
    for (int i = tid; i < 256; i += nth) gt[i] = as_type<ushort4>(half4(as_type<uchar4>(iq3xxs_grid[i])));
    load_signs(tab, 512, tid, nth);
    load_sign4_mask(tab, 544, tid, nth);
}
template <> inline void load_tab16<T_IQ3_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    if (ctab) return;
    threadgroup ushort4* gt = (threadgroup ushort4*)tab;
    for (int i = tid; i < 512; i += nth) gt[i] = as_type<ushort4>(half4(as_type<uchar4>(iq3s_grid[i])));
    load_sign4_mask(tab, 1024, tid, nth);
}
template <> inline void load_tab16<T_IQ2_XXS>(threadgroup uint* tab, ushort tid, ushort nth) {
    if (ctab) return;
    threadgroup ushort4* gt = (threadgroup ushort4*)tab;
    for (int i = tid; i < 256; i += nth) {
        const ulong g = iq2xxs_grid[i];
        gt[2 * i]     = as_type<ushort4>(half4(as_type<uchar4>(uint(g))));
        gt[2 * i + 1] = as_type<ushort4>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    load_signs(tab, 1024, tid, nth);
    load_sign4_mask(tab, 1056, tid, nth);
}
template <> inline void load_tab16<T_IQ2_XS>(threadgroup uint* tab, ushort tid, ushort nth) {
    if (ctab) return;
    threadgroup ushort4* gt = (threadgroup ushort4*)tab;
    for (int i = tid; i < 512; i += nth) {
        const ulong g = iq2xs_grid[i];
        gt[2 * i]     = as_type<ushort4>(half4(as_type<uchar4>(uint(g))));
        gt[2 * i + 1] = as_type<ushort4>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    load_signs(tab, 2048, tid, nth);
    load_sign4_mask(tab, 2080, tid, nth);
}
template <> inline void load_tab16<T_IQ2_S>(threadgroup uint* tab, ushort tid, ushort nth) {
    if (ctab) return;
    threadgroup ushort4* gt = (threadgroup ushort4*)tab;
    for (int i = tid; i < 1024; i += nth) {
        const ulong g = iq2s_grid[i];
        gt[2 * i]     = as_type<ushort4>(half4(as_type<uchar4>(uint(g))));
        gt[2 * i + 1] = as_type<ushort4>(half4(as_type<uchar4>(uint(g >> 32))));
    }
    load_sign4_mask(tab, 4096, tid, nth);
}
// a 32-bit word of nibble bytes (the K-quants' mask trick) split into two 16-bit halves: the bytes come out with the
// factors 1, 2^8, 1, 2^8 - the 2^-8 plane, which half holds (values <= 31 * 256)
static inline void bytes4h(uint w, thread half* q) {
    bytes2h(ushort(w & 0xFFFFu), q);
    bytes2h(ushort(w >> 16), q + 2);
}
template <> struct Dec16<T_Q4_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 144;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        device const uint* qp = (device const uint*)(b + 16 + 32 * c + 16 * m);
        for (int w = 0; w < 4; ++w) {
            const uint v = qp[w];
            bytes4h(v & 0x0F0F0F0Fu, q + 4 * w);
            bytes4h((v >> 4) & 0x0F0F0F0Fu, q + 16 + 4 * w);
        }
        sc = float4(d * s1, d * s2, dm * m1, dm * m2);
    }
};
template <> struct Dec16<T_Q5_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 176;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        device const uint* qp = (device const uint*)(b + 48 + 32 * c + 16 * m);
        device const uint* hp = (device const uint*)(b + 16 + 16 * m);
        for (int w = 0; w < 4; ++w) {
            const uint v = qp[w], h = hp[w];
            bytes4h((v & 0x0F0F0F0Fu) | (((h >> (2 * c)) & 0x01010101u) << 4), q + 4 * w);
            bytes4h(((v >> 4) & 0x0F0F0F0Fu) | (((h >> (2 * c + 1)) & 0x01010101u) << 4), q + 16 + 4 * w);
        }
        sc = float4(d * s1, d * s2, dm * m1, dm * m2);
    }
};
template <> struct Dec16<T_Q6_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 210;
        const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
        device const ushort* ql = (device const ushort*)(b + 64 * n + 32 * p + 16 * m);
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + 16 * m);
        device const char* scs = (device const char*)(b + 192);
        const float d = rdh(b + 208);
        for (int w = 0; w < 8; ++w) {
            const ushort l = ql[w], h = qh[w];
            bytes2h((l & 0x0F0F) | (((h >> (2 * p)) & 0x0303) << 4), q + 2 * w);
            bytes2h(((l >> 4) & 0x0F0F) | (((h >> (2 * p + 4)) & 0x0303) << 4), q + 16 + 2 * w);
        }
        const float d1 = d * float(scs[8 * n + m + 2 * p]), d2 = d * float(scs[8 * n + m + 2 * p + 4]);
        sc = float4(d1, d2, 32.0f * d1, 32.0f * d2);
    }
};
// IQ4_XS: the grid's values are half already (load_tab), no conversion
template <> struct Dec16<T_IQ4_XS> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 3) * 136;
        const int ui = u & 7;
        device const ushort* p = (device const ushort*)(b + 8 + 16 * ui);
        for (int j = 0; j < 8; ++j) {
            const ushort v = p[j];
            const half2 w0 = as_type<half2>(tab[v & 255]), w1 = as_type<half2>(tab[v >> 8]);
            q[2 * j] = w0.x;
            q[2 * j + 16] = w0.y;
            q[2 * j + 1] = w1.x;
            q[2 * j + 17] = w1.y;
        }
        const uint sh = *(device const ushort*)(b + 2);
        const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
        const float s = rdh(b) * float(ls - 32);
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
// Q2_0 (units of 16): each 16-bit word split into bytes, the code masked in place within its byte - factors 4^(i % 4),
// so the half plane is x * 4^-(i % 4) (no smaller than 1/64)
template <> struct Dec16<T_Q2_0> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 18;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        const ushort a1 = a >> 8, c1 = c >> 8;
        for (int j = 0; j < 4; ++j) {
            const ushort mk = ushort(3u << (2 * j));
            q[j] = half(a & mk);
            q[4 + j] = half(a1 & mk);
            q[8 + j] = half(c & mk);
            q[12 + j] = half(c1 & mk);
        }
        const float d = rdh(b);
        sc = float4(d, d, d, 0.0f);
    }
};
static inline void load16h(device const half* p, thread half* xs) {
    device const half4* v = (device const half4*)p;
    for (int k = 0; k < 4; ++k) {
        const half4 a = v[k];
        xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
    }
}
template <> struct X16<T_Q4_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 16 * (u & 1);
        load16h(xp + p0, xs);
        load16h(xp + p0 + 32, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 2];
    }
};
template <> struct X16<T_Q5_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        X16<T_Q4_K>::load(xp, s16, u, xs, xsum);
    }
};
template <> struct X16<T_Q6_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
        load16h(xp + p0, xs);
        load16h(xp + p0 + 64, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 4];
    }
};
template <> struct X16<T_IQ4_XS> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 32 * u, xs);
        load16h(xp + 32 * u + 16, xs + 16);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct X16<T_Q2_0> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = s16[u];
        xsum[1] = 0.0f;
    }
};

// Q2_0 with raw x (the routed down over h): q = code - 1 in half
template <> struct Dec16<T_Q2_0R> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 18;
        device const ushort* p = (device const ushort*)(b + 2 + 4 * (u & 3));
        const ushort a = p[0], c = p[1];
        for (int j = 0; j < 8; ++j) {
            q[j] = half((a >> (2 * j)) & 3) - 1.0h;
            q[8 + j] = half((c >> (2 * j)) & 3) - 1.0h;
        }
        const float d = rdh(b);
        sc = float4(d, d, 0.0f, 0.0f);
    }
};
template <> struct X16<T_Q2_0R> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_Q2_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 84;
        const int n = (u >> 2) & 1, j = u & 3;
        device const ushort* qv = (device const ushort*)(b + 16 + 32 * n);
        const uchar s1 = b[8 * n + 2 * j], s2 = b[8 * n + 2 * j + 1];
        const float d = rdh(b + 80), dm = rdh(b + 82);
        for (int w = 0; w < 8; ++w) {
            bytes2h((qv[w] >> (2 * j)) & 0x0303, q + 2 * w);
            bytes2h((qv[w + 8] >> (2 * j)) & 0x0303, q + 16 + 2 * w);
        }
        sc = float4(d * float(s1 & 0xF), d * float(s2 & 0xF), dm * float(s1 >> 4), dm * float(s2 >> 4));
    }
};
template <> struct X16<T_Q2_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        X16<T_Q3_K>::load(xp, s16, u, xs, xsum);
    }
};
template <> struct Dec16<T_Q8_0> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + u * 34;
        device const ushort* p = (device const ushort*)(b + 2);
        for (int j = 0; j < 16; ++j) {
            const ushort v = p[j];
            q[2 * j] = half(as_type<char>(uchar(v & 255)));
            q[2 * j + 1] = half(as_type<char>(uchar(v >> 8)));
        }
        const float d = rdh(b);
        sc = float4(d, d, 0.0f, 0.0f);
    }
};
template <> struct X16<T_Q8_0> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        X16<T_IQ4_XS>::load(xp, s16, u, xs, xsum);
    }
};
template <> struct Dec16<T_BF16> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const ushort* p = (device const ushort*)(row + u * 32);
        for (int j = 0; j < 16; ++j) q[j] = half(as_type<float>(uint(p[j]) << 16));
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};
template <> struct X16<T_BF16> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
// 4 signed grid bytes directly to half (ctab fallback: vectorized branchless half4 + IEEE-754 sign-bit XOR)
static inline void put_signed4h(thread half* q, uint g, uint s) {
    const uchar4 v = as_type<uchar4>(g);
    const half4 mag = half4(v);
    const ushort4 sm = ushort4((s & 1u) ? 0x8000u : 0u, (s & 2u) ? 0x8000u : 0u,
                               (s & 4u) ? 0x8000u : 0u, (s & 8u) ? 0x8000u : 0u);
    const half4 r = as_type<half4>(as_type<ushort4>(mag) ^ sm);
    q[0] = r.x; q[1] = r.y; q[2] = r.z; q[3] = r.w;
}
static inline void put_h4_tab(thread half* q, threadgroup const ushort4* gtab, uint idx, threadgroup const ushort4* stab, uint s4) {
    const half4 r = as_type<half4>(gtab[idx] ^ stab[s4]);
    q[0] = r.x; q[1] = r.y; q[2] = r.z; q[3] = r.w;
}
template <> struct Dec16<T_IQ3_XXS> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 4) * 98;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        const uint aux = rd32(b + 66 + 4 * ib);
        device const ushort* qsp = (device const ushort*)(b + 2 + 4 * ui);
        const uint q0 = qsp[0], q1 = qsp[1];
        const uint s0 = ksg(tab, 512, (aux >> (14 * h)) & 127u);
        const uint s1 = ksg(tab, 512, (aux >> (14 * h + 7)) & 127u);
        if (ctab) {
            put_signed4h(q,      iq3xxs_grid[q0 & 255u], s0);
            put_signed4h(q + 4,  iq3xxs_grid[q0 >> 8],   s0 >> 4);
            put_signed4h(q + 8,  iq3xxs_grid[q1 & 255u], s1);
            put_signed4h(q + 12, iq3xxs_grid[q1 >> 8],   s1 >> 4);
        } else {
            threadgroup const ushort4* gt = (threadgroup const ushort4*)tab;
            threadgroup const ushort4* st = (threadgroup const ushort4*)(tab + 544);
            put_h4_tab(q,      gt, q0 & 255u, st, s0 & 15u);
            put_h4_tab(q + 4,  gt, q0 >> 8,   st, s0 >> 4);
            put_h4_tab(q + 8,  gt, q1 & 255u, st, s1 & 15u);
            put_h4_tab(q + 12, gt, q1 >> 8,   st, s1 >> 4);
        }
        const float s = rdh(b) * (0.5f + float(aux >> 28)) * 0.5f;
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ3_XXS> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_IQ3_S> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 4) * 110;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        const uint qhs = uint(b[66 + ib]) >> (4 * h);
        device const ushort* qsp = (device const ushort*)(b + 2 + 4 * ui);
        const uint q0 = qsp[0], q1 = qsp[1];
        const uint sg = *(device const ushort*)(b + 74 + 2 * ui);
        const uint s0 = sg & 255u, s1 = sg >> 8;
        const uint i0 = (q0 & 255u) | ((qhs << 8) & 256u);
        const uint i1 = (q0 >> 8)   | ((qhs << 7) & 256u);
        const uint i2 = (q1 & 255u) | ((qhs << 6) & 256u);
        const uint i3 = (q1 >> 8)   | ((qhs << 5) & 256u);
        if (ctab) {
            put_signed4h(q,      iq3s_grid[i0], s0);
            put_signed4h(q + 4,  iq3s_grid[i1], s0 >> 4);
            put_signed4h(q + 8,  iq3s_grid[i2], s1);
            put_signed4h(q + 12, iq3s_grid[i3], s1 >> 4);
        } else {
            threadgroup const ushort4* gt = (threadgroup const ushort4*)tab;
            threadgroup const ushort4* st = (threadgroup const ushort4*)(tab + 1024);
            put_h4_tab(q,      gt, i0, st, s0 & 15u);
            put_h4_tab(q + 4,  gt, i1, st, s0 >> 4);
            put_h4_tab(q + 8,  gt, i2, st, s1 & 15u);
            put_h4_tab(q + 12, gt, i3, st, s1 >> 4);
        }
        const uint scb = b[106 + (ib >> 1)];
        const float s = rdh(b) * float(1 + 2 * ((scb >> (4 * (ib & 1))) & 15));
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ3_S> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_IQ2_S> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 4) * 82;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        const uint qhs = uint(b[66 + ib]) >> (4 * h);
        const uint q0 = *(device const ushort*)(b + 2 + 2 * ui);
        const uint sg = *(device const ushort*)(b + 34 + 2 * ui);
        const uint idx0 = (q0 & 255u) | ((qhs << 8) & 0x300u);
        const uint idx1 = (q0 >> 8)   | ((qhs << 6) & 0x300u);
        const uint s0 = sg & 255u, s1 = sg >> 8;
        if (ctab) {
            put_signed4h(q,      uint(iq2s_grid[idx0]),       s0);
            put_signed4h(q + 4,  uint(iq2s_grid[idx0] >> 32), s0 >> 4);
            put_signed4h(q + 8,  uint(iq2s_grid[idx1]),       s1);
            put_signed4h(q + 12, uint(iq2s_grid[idx1] >> 32), s1 >> 4);
        } else {
            threadgroup const ushort4* gt = (threadgroup const ushort4*)tab;
            threadgroup const ushort4* st = (threadgroup const ushort4*)(tab + 4096);
            put_h4_tab(q,      gt, 2 * idx0,     st, s0 & 15u);
            put_h4_tab(q + 4,  gt, 2 * idx0 + 1, st, s0 >> 4);
            put_h4_tab(q + 8,  gt, 2 * idx1,     st, s1 & 15u);
            put_h4_tab(q + 12, gt, 2 * idx1 + 1, st, s1 >> 4);
        }
        const uint scb = b[74 + ib];
        const float s = rdh(b) * (0.5f + float((scb >> (4 * h)) & 15)) * 0.25f;
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ2_S> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_IQ2_XS> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 4) * 74;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        device const ushort* qs = (device const ushort*)(b + 2 + 4 * ui);
        const uint v0 = qs[0], v1 = qs[1];
        const uint i0 = v0 & 511u, s0 = ksg(tab, 2048, v0 >> 9);
        const uint i1 = v1 & 511u, s1 = ksg(tab, 2048, v1 >> 9);
        if (ctab) {
            put_signed4h(q,      uint(iq2xs_grid[i0]),       s0);
            put_signed4h(q + 4,  uint(iq2xs_grid[i0] >> 32), s0 >> 4);
            put_signed4h(q + 8,  uint(iq2xs_grid[i1]),       s1);
            put_signed4h(q + 12, uint(iq2xs_grid[i1] >> 32), s1 >> 4);
        } else {
            threadgroup const ushort4* gt = (threadgroup const ushort4*)tab;
            threadgroup const ushort4* st = (threadgroup const ushort4*)(tab + 2080);
            put_h4_tab(q,      gt, 2 * i0,     st, s0 & 15u);
            put_h4_tab(q + 4,  gt, 2 * i0 + 1, st, s0 >> 4);
            put_h4_tab(q + 8,  gt, 2 * i1,     st, s1 & 15u);
            put_h4_tab(q + 12, gt, 2 * i1 + 1, st, s1 >> 4);
        }
        const uint scb = b[66 + ib];
        const float s = rdh(b) * (0.5f + float((scb >> (4 * h)) & 15)) * 0.25f;
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ2_XS> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        device const uchar* b = row + (u >> 4) * 66;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        const uint a0 = rd32(b + 2 + 8 * ib), a1 = rd32(b + 2 + 8 * ib + 4);
        const uint i0 = (a0 >> (16 * h)) & 255u, i1 = (a0 >> (16 * h + 8)) & 255u;
        const uint s0 = ksg(tab, 1024, (a1 >> (14 * h)) & 127u);
        const uint s1 = ksg(tab, 1024, (a1 >> (14 * h + 7)) & 127u);
        if (ctab) {
            put_signed4h(q,      uint(iq2xxs_grid[i0]),       s0);
            put_signed4h(q + 4,  uint(iq2xxs_grid[i0] >> 32), s0 >> 4);
            put_signed4h(q + 8,  uint(iq2xxs_grid[i1]),       s1);
            put_signed4h(q + 12, uint(iq2xxs_grid[i1] >> 32), s1 >> 4);
        } else {
            threadgroup const ushort4* gt = (threadgroup const ushort4*)tab;
            threadgroup const ushort4* st = (threadgroup const ushort4*)(tab + 1056);
            put_h4_tab(q,      gt, 2 * i0,     st, s0 & 15u);
            put_h4_tab(q + 4,  gt, 2 * i0 + 1, st, s0 >> 4);
            put_h4_tab(q + 8,  gt, 2 * i1,     st, s1 & 15u);
            put_h4_tab(q + 12, gt, 2 * i1 + 1, st, s1 >> 4);
        }
        const float s = rdh(b) * (0.5f + float(a1 >> 28)) * 0.25f;
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ2_XXS> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_IQ1_M> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 4) * 56;
        const int ui = u & 15, ib = ui >> 1, h = ui & 1;
        device const ushort* scc = (device const ushort*)(b + 48);
        const float d = float(as_type<half>(ushort((scc[0] >> 12) | ((scc[1] >> 8) & 0x0f0) | ((scc[2] >> 4) & 0x0f00) | (scc[3] & 0xf000))));
        const float dl = d * (2 * ((scc[ib >> 1] >> (6 * (ib & 1) + 3 * h)) & 7) + 1);
        const uint qh = b[32 + 2 * ib + h];
        const int qb = 4 * ib + 2 * h;
        const ulong g0 = iq1s_grid[uint(b[qb]) | ((qh << 8) & 0x700u)];
        const ulong g1 = iq1s_grid[uint(b[qb + 1]) | ((qh << 4) & 0x700u)];
        const half d0 = (qh & 0x08) ? half(-0.125h) : half(0.125h);
        const half d1 = (qh & 0x80) ? half(-0.125h) : half(0.125h);
        for (int j = 0; j < 8; ++j) {
            const uint b0 = uint((g0 >> (8 * j)) & 0xffu), b1 = uint((g1 >> (8 * j)) & 0xffu);
            q[j]     = half(int(b0) - ((b0 & 0x80u) ? 256 : 0)) + d0;
            q[8 + j] = half(int(b1) - ((b1 & 0x80u) ? 256 : 0)) + d1;
        }
        sc = float4(dl, dl, 0.0f, 0.0f);
    }
};
template <> struct X16<T_IQ1_M> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16<T_NVFP4> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 2) * 36;
        const int ui = u & 3;
        device const uchar* qs = b + 4 + 8 * ui;
        for (int j = 0; j < 8; ++j) {
            const uchar v = qs[j];
            q[j] = half(kvalues_fp4[v & 15]);
            q[j + 8] = half(kvalues_fp4[v >> 4]);
        }
        const float s = ue4m3_to_f32_half(b[ui]);
        sc = float4(s, s, 0.0f, 0.0f);
    }
};
template <> struct X16<T_NVFP4> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 16 * u, xs);
        xsum[0] = xsum[1] = 0.0f;
    }
};
#endif   // STRATA_METAL_F16
