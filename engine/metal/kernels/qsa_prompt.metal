// metal/kernels/qsa_prompt.metal - QSA attention for a PROMPT chunk on the matrix units (after qsa.metal: QH, QKV, QD,
// QBUDGET, QCH, QsaArgs).  The same split-K partials as qsa_attn (part [t][chunk][QH][QD + 2]: acc, then m, l), so
// qsa_merge is unchanged; per (chunk of QCH = 64 selected cells, kv head g, token t) one simdgroup:
//   S[12 x 64] = Qh[12 x 256] . K^T / 16      single-simdgroup matmul2d, K (int8 * fp16 scale per 64) decoded into
//                                             the right-input cooperative tensor, 32 dims a step
//   per head: m = max, p = exp(s - m), l = sum p (fp32, through threadgroup memory), P -> fp16
//   acc[12 x 256] = P[12 x 64] . V[64 x 256]  four 64-dim matmuls, V decoded into the right input
// The operands are fp16 (q rounded from fp32; k, v = int8 * scale rounded): to rounding of qsa_attn's fp32.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#ifndef STRATA_COOP_K4
#define STRATA_COOP_K4
// function constant 7: the right-input cooperative tensor holds runs of 4 consecutive k at one n per lane (the M5's
// layout; tests/coop_layout).  false (the M4: runs of 2 n at one k): every element decoded on its own.
constant bool COOP_K4 [[function_constant(7)]];
constant bool coop_k4 = is_function_constant_defined(COOP_K4) ? COOP_K4 : true;
#endif

// a bisection probe (function constant 8): stop at stage n and write m = n (1: after the ids, 2: after S, 3: after
// the softmax); 0 = normal
constant int QSA_STOP [[function_constant(8)]];
constant int qsa_stop = is_function_constant_defined(QSA_STOP) ? QSA_STOP : 0;

// grid (chunks, QKV, n_tok), 32 threads.  qh: the q heads as fp16 [t][QH][QD] (qcur rounded).
kernel void qsa_attn_mm(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                        device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                        device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                        device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV, NCH = (QBUDGET + QCH - 1) / QCH;
    threadgroup float s[16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
#ifdef STRATA_KV_K4
    threadgroup half vs[QCH][8];
#else
    threadgroup half vs[QCH][4];
#endif
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int c0 = chunk * QCH;
    device float* pp = part + ((uint(t) * NCH + chunk) * QH + g * HPG) * (QD + 2);
    if (uint(c0) >= width) {
        if (lane < HPG) { pp[lane * (QD + 2) + QD] = -INFINITY; pp[lane * (QD + 2) + QD + 1] = 0.0f; }
        return;
    }
    const int nc = min(QCH, int(width) - c0);
    for (int c = lane; c < QCH; c += 32) {
        const int id = c < nc ? ids[t * QBUDGET + c0 + c] : -1;
        cid[c] = id;
#ifdef STRATA_KV_K4
        for (int j = 0; j < 8; ++j) vs[c][j] = id >= 0 ? vsc[(uint(id) * QKV + g) * 8 + j] : half(0.0f);
#else
        for (int j = 0; j < 4; ++j) vs[c][j] = id >= 0 ? vsc[(uint(id) * QKV + g) * 4 + j] : half(0.0f);
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 1) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 1.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- S = Q K^T
    {
        constexpr auto desc = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                                   dextents<int32_t, 2>(QD, HPG));
        auto rk = op.template get_right_input_cooperative_tensor<half, half, float>();
        auto tA = tQ.template slice<32, 16>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k0 = 0; k0 < QD; k0 += 32) {
            if (!coop_k4) {
                for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], id = cid[ix[1]];
                    // the row is clamped and the select is on the value: a select with the device load in the arm
                    // loses the threadgroup on the M1 (macOS 26, measured); the discarded value cannot matter
                    const uint row = uint(max(id, 0)) * QKV + g;
#ifdef STRATA_KV_K4
                    const float v = load_kq_elem(kq, row, uint(k)) * float(ksc[row * 8 + (k >> 5)]);
#else
                    const float v = float(kq[row * QD + k]) * float(ksc[row * 4 + (k >> 6)]);
#endif
                    rk[i] = id >= 0 ? half(v) : half(0.0f);
                }
            } else
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                const auto ix = rk.get_multidimensional_index(i);
                const int k = k0 + ix[0], c = ix[1], id = cid[c];
                half4 w = half4(0.0h);
                if (id >= 0) {
                    const uint row = uint(id) * QKV + g;
#ifdef STRATA_KV_K4
                    const uchar2 b2 = *(device const uchar2*)(((device const uchar*)kq) + row * (QD / 2) + (k >> 1));
                    const float sc = float(ksc[row * 8 + (k >> 5)]);
                    const float bias = -8.0f * sc;
                    w = half4(fma(float(b2.x & 0xFu), sc, bias), fma(float(b2.x >> 4), sc, bias),
                              fma(float(b2.y & 0xFu), sc, bias), fma(float(b2.y >> 4), sc, bias));
#else
                    const char4 q4 = *(device const char4*)(kq + row * QD + k);
                    w = half4(float4(q4) * float(ksc[row * 4 + (k >> 6)]));
#endif
                }
                rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
            }
            tA = tQ.template slice<32, 16>(k0, 0);
            op.run(tA, rk, acc);
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(s, dextents<int32_t, 2>(QCH, 16));
        acc.store(tS);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 2) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 2.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- softmax pieces per head (lane = head for the reductions; 12 heads)
    float mh = -INFINITY, lh = 0.0f;
    if (lane < HPG) {
        for (int c = 0; c < nc; ++c) mh = max(mh, s[lane * QCH + c] * 0.0625f);
        for (int c = 0; c < QCH; ++c) {
            const float e = c < nc ? exp(s[lane * QCH + c] * 0.0625f - mh) : 0.0f;
            lh += e;
            p[lane * QCH + c] = half(e);
        }
    } else if (lane < 16) {
        for (int c = 0; c < QCH; ++c) p[lane * QCH + c] = half(0.0f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (qsa_stop == 3) { if (lane < HPG) { pp[lane * (QD + 2) + QD] = 3.0f; pp[lane * (QD + 2) + QD + 1] = 1.0f; } return; }
    // ---- acc = P V, 64 dims at a time
    {
        // K = 32 cells a run (two runs a 64-cell chunk): K = 64 runs compute garbage on the M4
        constexpr auto desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tO(pp, dextents<int32_t, 2>(QD + 2, HPG));
        for (int d0 = 0; d0 < QD; d0 += 64) {
            auto rv = op.template get_right_input_cooperative_tensor<half, half, float>();
            auto tPh = tP.template slice<32, 16>(0, 0);
            auto acc = op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) acc[i] = 0.0f;
            for (int c0 = 0; c0 < QCH; c0 += 32) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                    const auto ix = rv.get_multidimensional_index(i);   // (cell, dim)
                    const int c = c0 + ix[0], d = d0 + ix[1], id = cid[c];
                    const uint row = uint(max(id, 0)) * QKV + g;   // clamped, as in the S fill above
#ifdef STRATA_KV_K4
                    const float v = load_vq_elem(vq, row, uint(d)) * float(vs[c][d >> 5]);
#else
                    const float v = load_vq_elem(vq, row, uint(d)) * float(vs[c][d >> 6]);
#endif
                    rv[i] = id >= 0 ? half(v) : half(0.0f);
                }
                tPh = tP.template slice<32, 16>(c0, 0);
                op.run(tPh, rv, acc);
            }
            if (qsa_stop == 4) {   // the bisection: the old direct store into the 258-float rows
                auto mO = tO.slice(d0, 0);
                acc.store(mO);
                continue;
            }
            // through threadgroup memory (s is free now): a matmul2d store into rows of QD + 2 floats loses the
            // whole threadgroup on the M4
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tT(s, dextents<int32_t, 2>(64, 16));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            acc.store(tT);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int it = lane; it < HPG * 64; it += 32) pp[(it >> 6) * (QD + 2) + d0 + (it & 63)] = s[it];
        }
    }
    if (lane < HPG) { pp[lane * (QD + 2) + QD] = mh; pp[lane * (QD + 2) + QD + 1] = lh; }
}

// qcur (fp32) -> fp16 for qsa_attn_mm
kernel void qsa_q_f16(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid < n) qh[gid] = half(q[gid]);
}

// qsa_merge for a prompt chunk with the fp16 output the attn_output GEMM reads: qsa_merge's y, as half, at [t][h][d]
// (qsa_merge writes y into the first plane of the prepared activations and act_f16 rounds that plane to half; here one
// pass, bitwise the same halves, and no other plane or sum).  grid (QH, n_tok), 256 threads.
kernel void qsa_merge_h(device const float* part [[buffer(0)]], device const float* qfull [[buffer(1)]],
                        device half* xh [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
#ifdef STRATA_KV_K4
    threadgroup float row[256];
#endif
    const int h = int(tg.x), t = int(tg.y);
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nc = int((width + QCH - 1) / QCH);
    device const float* pp = part + (uint(t) * nchunks * QH + uint(h)) * (QD + 2);
    float M = -INFINITY;
    for (int k = 0; k < nc; ++k) M = max(M, pp[k * QH * (QD + 2) + QD]);
    float L = 0.0f, o = 0.0f;
    for (int k = 0; k < nc; ++k) {
        device const float* q = pp + k * QH * (QD + 2);
        const float e = exp(q[QD] - M);
        L = fma(q[QD + 1], e, L);
        o = fma(q[tid], e, o);
    }
    o = (L > 0.0f) ? o / L : 0.0f;   // an empty row (M stays -INFINITY) makes exp(-inf - -inf) NaN; see qsa.metal
#ifdef STRATA_KV_K4
    o = fwht256_tg(o, row, tid, tid & 31);
#endif
    const float gate = qfull[(t * QH + h) * 2 * QD + QD + tid];
    const float y = o * (1.0f / (1.0f + exp(-gate)));
    xh[(uint(t) * QH + uint(h)) * QD + tid] = half(y);
}

// qsa_score as a GEMM (fp32 operands, so the selection sees qsa_score's values to fp32 rounding): S[(t, h)][b] =
// qidx[t][h] . pooled[b] for 16 tokens x IH heads (64 rows) by 64 blocks a threadgroup; the epilogue sums relu over
// the heads.  The tail block n_bid (the `dead` key, + 1e9 when it has cells) and blocks past it are left to the
// scalar path: the tail is scored here by one simdgroup a token; blocks > n_bid are not written (qsa_topk reads
// b <= n_bid).  grid (ceil(max blocks / 64), ceil(T / 16)), 128 threads.
kernel void qsa_score_mm(device const qsa_idx_t* qidx [[buffer(0)]], device const qsa_idx_t* pooled [[buffer(1)]],
                         device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant QsaArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float ot[64 * 64];
    const int b0 = int(tg.x) * 64, t0 = int(tg.y) * 16;
    const uint nb_all = (a.pos0 + a.n_tok) / 4 + 1;   // blocks any token of the chunk can score
    tensor<device qsa_idx_t, dextents<int32_t, 2>, tensor_inline> tQ((device qsa_idx_t*)qidx, dextents<int32_t, 2>(ID, int(a.n_tok) * IH));
    tensor<device qsa_idx_t, dextents<int32_t, 2>, tensor_inline> tK((device qsa_idx_t*)pooled, dextents<int32_t, 2>(ID, int(nb_all)));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(64, 64));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tQ.slice(0, t0 * IH);
    auto mB = tK.slice(0, b0);
    op.run(mA, mB, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = a.max_cells / 4 + 2;
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tt = idx >> 6, j = idx & 63, t = t0 + tt, b = b0 + j;
        if (t >= int(a.n_tok)) continue;
        const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
        if (uint(b) >= n_bid) continue;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) s += max(ot[(tt * IH + h) * 64 + j], 0.0f);
        scores[uint(t) * stride + b] = s;
    }
    // the tail block of each token in this threadgroup's block range (the first column threadgroup does it)
    if (tg.x == 0)
        for (int tt = sg; tt < 16; tt += 4) {
            const int t = t0 + tt;
            if (t >= int(a.n_tok)) break;
            const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2;
            float k[4];
            for (int i = 0; i < 4; ++i) k[i] = dead[lane + 32 * i];
            float s = 0.0f;
            for (int h = 0; h < IH; ++h) {
                float d = 0.0f;
                for (int i = 0; i < 4; ++i) d = fma(float(qidx[(t * IH + h) * ID + lane + 32 * i]), k[i], d);
                d = simd_sum(d);
                s += max(d, 0.0f);
            }
            if ((n_kv & 3) != 0) s += 1e9f;
            if (lane == 0) scores[uint(t) * stride + n_bid] = s;
        }
}

// qsa_flash: the whole attention of a (kv head g, token t) in one threadgroup (no split-K partials, no merge): the
// width selected cells in chunks of 64 with an online softmax; 4 simdgroups, simdgroup s owns dims 64 s .. 64 s + 63
// (its slice of S's K sum and its 64 output dims).  Out: xq = (acc / l) * sigmoid(gate) as fp16 (attn_output's GEMM
// operand).  grid (QKV, n_tok), 128 threads.
kernel void qsa_flash(device const half* qh [[buffer(0)]], device const char* kq [[buffer(1)]],
                      device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                      device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                      device const float* qfull [[buffer(6)]], device half* xqh [[buffer(7)]], constant QsaArgs& a [[buffer(8)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;
    threadgroup float sp[4][16 * QCH];
    threadgroup half p[16 * QCH];
    threadgroup int cid[QCH];
    threadgroup float vs[QCH];
    threadgroup float fac[16], lsum[16], mrun[16];
    const int g = int(tg.x), t = int(tg.y);
    const uint n_kv = a.pos0 + uint(t) + 1, width = min(n_kv, uint(QBUDGET));
    const int nch = int((width + QCH - 1) / QCH);
    if (tid < 16) { mrun[tid] = -INFINITY; lsum[tid] = 0.0f; }
    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*)qh + (uint(t) * QH + g * HPG) * QD,
                                                               dextents<int32_t, 2>(QD, HPG));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, 16));
    threadgroup half* kv_tg = (threadgroup half*)&sp[sg][0];   // 4096 B = 64 x 32 half per simdgroup (reuses sp[sg] when idle!)
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK(kv_tg, dextents<int32_t, 2>(32, QCH));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tV(kv_tg, dextents<int32_t, 2>(32, 64));
    auto tPh = tP.template slice<32, 16>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
    auto tot = opO.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) tot[i] = 0.0f;
    // Zero unused head rows [HPG..15] of p once up front (never modified inside the chunk loop)
    for (int it = tid; it < (16 - HPG) * QCH; it += 128) p[HPG * QCH + it] = half(0.0h);
    if (tid >= HPG && tid < 16) fac[tid] = 0.0f;
    const int d0 = sg * 64;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * QCH, nc = min(QCH, int(width) - c0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QCH) {
            const int id = tid < nc ? ids[t * QBUDGET + c0 + tid] : -1;
            cid[tid] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S partial over this simdgroup's 64 dims: 2 cells per lane (reads cid & ksc once for all 64 dims!)
        {
            const int id0 = cid[lane], id1 = cid[lane + 32];
            const uint row0 = uint(max(id0, 0)) * QKV + g;
            const uint row1 = uint(max(id1, 0)) * QKV + g;
#ifndef STRATA_KV_K4
            const float sc0 = id0 >= 0 ? float(ksc[row0 * 4 + sg]) : 0.0f;
            const float sc1 = id1 >= 0 ? float(ksc[row1 * 4 + sg]) : 0.0f;
#endif
            auto tA = tQ.template slice<32, 16>(d0, 0);
            auto s = opS.template get_destination_cooperative_tensor<decltype(tA), decltype(tK), float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i)
                if (s.is_valid_element(i)) s[i] = 0.0f;
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                threadgroup half4* dst0 = (threadgroup half4*)(kv_tg + lane * 32);
                threadgroup half4* dst1 = (threadgroup half4*)(kv_tg + (lane + 32) * 32);
#ifdef STRATA_KV_K4
                const int grp = k0 >> 5;
                if (id0 >= 0) {
                    const float sc0 = float(ksc[row0 * 8 + grp]);
                    const float b0 = -8.0f * sc0;
                    device const uchar4* kp0 = (device const uchar4*)(((device const uchar*)kq) + row0 * (QD / 2) + (k0 >> 1));
                    for (int j = 0; j < 4; ++j) {
                        const uchar4 u4 = kp0[j];
                        dst0[2 * j + 0] = half4(fma(float(u4.x & 0xFu), sc0, b0), fma(float(u4.x >> 4), sc0, b0),
                                                fma(float(u4.y & 0xFu), sc0, b0), fma(float(u4.y >> 4), sc0, b0));
                        dst0[2 * j + 1] = half4(fma(float(u4.z & 0xFu), sc0, b0), fma(float(u4.z >> 4), sc0, b0),
                                                fma(float(u4.w & 0xFu), sc0, b0), fma(float(u4.w >> 4), sc0, b0));
                    }
                } else {
                    for (int j = 0; j < 8; ++j) dst0[j] = half4(0.0h);
                }
                if (id1 >= 0) {
                    const float sc1 = float(ksc[row1 * 8 + grp]);
                    const float b1 = -8.0f * sc1;
                    device const uchar4* kp1 = (device const uchar4*)(((device const uchar*)kq) + row1 * (QD / 2) + (k0 >> 1));
                    for (int j = 0; j < 4; ++j) {
                        const uchar4 u4 = kp1[j];
                        dst1[2 * j + 0] = half4(fma(float(u4.x & 0xFu), sc1, b1), fma(float(u4.x >> 4), sc1, b1),
                                                fma(float(u4.y & 0xFu), sc1, b1), fma(float(u4.y >> 4), sc1, b1));
                        dst1[2 * j + 1] = half4(fma(float(u4.z & 0xFu), sc1, b1), fma(float(u4.z >> 4), sc1, b1),
                                                fma(float(u4.w & 0xFu), sc1, b1), fma(float(u4.w >> 4), sc1, b1));
                    }
                } else {
                    for (int j = 0; j < 8; ++j) dst1[j] = half4(0.0h);
                }
#else
                device const char4* kp0 = (device const char4*)(kq + row0 * QD + k0);
                device const char4* kp1 = (device const char4*)(kq + row1 * QD + k0);
                if (id0 >= 0) {
                    for (int j = 0; j < 8; ++j) dst0[j] = half4(float4(kp0[j]) * sc0);
                } else {
                    for (int j = 0; j < 8; ++j) dst0[j] = half4(0.0h);
                }
                if (id1 >= 0) {
                    for (int j = 0; j < 8; ++j) dst1[j] = half4(float4(kp1[j]) * sc1);
                } else {
                    for (int j = 0; j < 8; ++j) dst1[j] = half4(0.0h);
                }
#endif
                simdgroup_barrier(mem_flags::mem_threadgroup);
                tA = tQ.template slice<32, 16>(k0, 0);
                opS.run(tA, tK, s);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, 16));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 32-lane SIMD parallel online softmax across ALL 4 simdgroups (2 cells/lane vs 64 serial iterations!)
        for (int h = sg; h < HPG; h += 4) {
            const int q0 = h * QCH + lane;
            const int q1 = q0 + 32;
            const float s0 = lane < nc ? (((sp[0][q0] + sp[1][q0]) + (sp[2][q0] + sp[3][q0])) * 0.0625f) : -INFINITY;
            const float s1 = (lane + 32) < nc ? (((sp[0][q1] + sp[1][q1]) + (sp[2][q1] + sp[3][q1])) * 0.0625f) : -INFINITY;
            const float mc = simd_max(max(s0, s1));
            const float m = max(mrun[h], mc);
            const float e0 = lane < nc ? exp(s0 - m) : 0.0f;
            const float e1 = (lane + 32) < nc ? exp(s1 - m) : 0.0f;
            p[q0] = half(e0);
            p[q1] = half(e1);
            const float lc = simd_sum(e0 + e1);
            if (lane == 0) {
                const float f = exp(mrun[h] - m);
                lsum[h] = lsum[h] * f + lc;
                mrun[h] = m;
                fac[h] = f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // rescale this simdgroup's accumulator rows, then acc += P V over its 64 dims (vectorized TG-staged V!)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int c0 = 0; c0 < QCH; c0 += 32) {   // K = 32 cells a run (K = 64 is wrong on the M4)
            const int id = cid[c0 + lane];
            if (id >= 0) {
                const uint row = uint(id) * QKV + g;
#ifdef STRATA_KV_K4
                const float sc0 = float(vsc[row * 8 + sg * 2 + 0]);
                const float sc1 = float(vsc[row * 8 + sg * 2 + 1]);
                const float b0 = -8.0f * sc0, b1 = -8.0f * sc1;
                device const uchar* vp = ((device const uchar*)vq) + row * (QD / 2) + (d0 >> 1);
                for (int j = 0; j < 32; j += 4) {
                    const float sc = (j < 16) ? sc0 : sc1;
                    const float bias = (j < 16) ? b0 : b1;
                    const uchar4 b4 = *(device const uchar4*)(vp + j);
                    kv_tg[(2 * j + 0) * 32 + lane] = half(fma(float(b4.x & 0xFu), sc, bias));
                    kv_tg[(2 * j + 1) * 32 + lane] = half(fma(float(b4.x >> 4),   sc, bias));
                    kv_tg[(2 * j + 2) * 32 + lane] = half(fma(float(b4.y & 0xFu), sc, bias));
                    kv_tg[(2 * j + 3) * 32 + lane] = half(fma(float(b4.y >> 4),   sc, bias));
                    kv_tg[(2 * j + 4) * 32 + lane] = half(fma(float(b4.z & 0xFu), sc, bias));
                    kv_tg[(2 * j + 5) * 32 + lane] = half(fma(float(b4.z >> 4),   sc, bias));
                    kv_tg[(2 * j + 6) * 32 + lane] = half(fma(float(b4.w & 0xFu), sc, bias));
                    kv_tg[(2 * j + 7) * 32 + lane] = half(fma(float(b4.w >> 4),   sc, bias));
                }
#elif defined(STRATA_KV_V4)
                const float sc = float(vsc[row * 4 + sg]);
                const float bias = -8.0f * sc;
                device const uchar* vp = ((device const uchar*)vq) + row * (QD / 2) + (d0 >> 1);
                for (int j = 0; j < 32; j += 4) {
                    const uchar4 b4 = *(device const uchar4*)(vp + j);
                    kv_tg[(2 * j + 0) * 32 + lane] = half(fma(float(b4.x & 0xFu), sc, bias));
                    kv_tg[(2 * j + 1) * 32 + lane] = half(fma(float(b4.x >> 4),   sc, bias));
                    kv_tg[(2 * j + 2) * 32 + lane] = half(fma(float(b4.y & 0xFu), sc, bias));
                    kv_tg[(2 * j + 3) * 32 + lane] = half(fma(float(b4.y >> 4),   sc, bias));
                    kv_tg[(2 * j + 4) * 32 + lane] = half(fma(float(b4.z & 0xFu), sc, bias));
                    kv_tg[(2 * j + 5) * 32 + lane] = half(fma(float(b4.z >> 4),   sc, bias));
                    kv_tg[(2 * j + 6) * 32 + lane] = half(fma(float(b4.w & 0xFu), sc, bias));
                    kv_tg[(2 * j + 7) * 32 + lane] = half(fma(float(b4.w >> 4),   sc, bias));
                }
#else
                const float sc = float(vsc[row * 4 + sg]);
                device const char* vp = vq + row * QD + d0;
                for (int j = 0; j < 64; j += 4) {
                    const char4 v4 = *(device const char4*)(vp + j);
                    kv_tg[(j + 0) * 32 + lane] = half(float(v4.x) * sc);
                    kv_tg[(j + 1) * 32 + lane] = half(float(v4.y) * sc);
                    kv_tg[(j + 2) * 32 + lane] = half(float(v4.z) * sc);
                    kv_tg[(j + 3) * 32 + lane] = half(float(v4.w) * sc);
                }
#endif
            } else {
                for (int d = 0; d < 64; ++d) kv_tg[d * 32 + lane] = half(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            tPh = tP.template slice<32, 16>(c0, 0);
            opO.run(tPh, tV, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef STRATA_KV_K4
    // Reuse sp[4][16 * QCH] (4096 floats >= HPG * 256) to assemble each head's 256 dims and apply inverse FWHT-256
    threadgroup float* flat_o = &sp[0][0];
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);   // (dim, row)
            const int h = ix[1], d = d0 + ix[0];
            if (h < HPG) {
                const float ls = lsum[h];
                flat_o[h * QD + d] = (ls > 0.0f) ? (tot[i] / ls) : 0.0f;
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = sg; h < HPG; h += 4) {
        float reg[8];
        for (int j = 0; j < 8; ++j) reg[j] = flat_o[h * QD + j * 32 + lane] * 0.0625f;
        for (ushort step = 1; step < 32; step <<= 1) {
            for (int j = 0; j < 8; ++j) {
                const float y = simd_shuffle_xor(reg[j], step);
                reg[j] = ((lane & step) == 0u) ? (reg[j] + y) : (y - reg[j]);
            }
        }
        for (int st = 1; st < 8; st <<= 1) {
            for (int j = 0; j < 8; j += 2 * st) {
                for (int k = 0; k < st; ++k) {
                    const float a0 = reg[j + k], b0 = reg[j + k + st];
                    reg[j + k] = a0 + b0;
                    reg[j + k + st] = a0 - b0;
                }
            }
        }
        const int hh = g * HPG + h;
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            const float gate = qfull[(uint(t) * QH + hh) * 2 * QD + QD + d];
            xqh[(uint(t) * QH + hh) * QD + d] = half(reg[j] * (1.0f / (1.0f + exp(-gate))));
        }
    }
#else
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);   // (dim, row)
            const int h = ix[1], d = d0 + ix[0];
            if (h < HPG) {
                const int hh = g * HPG + h;
                const float gate = qfull[(uint(t) * QH + hh) * 2 * QD + QD + d];
                // lsum starts at 0 and is only advanced by the online-softmax step, whose rescale is exp(mrun - m).
                // With no finite score in the row (mrun and m both -INFINITY) that is exp(NaN), so lsum stays 0 or
                // becomes NaN and this divide writes a canonical qNaN into xqh and from there into the residual.
                // An empty row attends to nothing, so zero is the answer the rest of the path expects.
                const float ls = lsum[h];
                xqh[(uint(t) * QH + hh) * QD + d] = half((ls > 0.0f ? tot[i] / ls : 0.0f) * (1.0f / (1.0f + exp(-gate))));
            }
        }
#endif
}

// ---- prompt chunk QSA top-k split over context, each slice staged once in TG memory (PR #9670):
// qsa_topk_part_p  grid (S, T): S slices of at most TOPK_TG_MAX blocks per row, keeping top TOPK_SLOT_P blocks ascending
// qsa_topk_merge_p grid (T): exact cell selection over slice candidates, bitwise identical to qsa_topk / qsa_topk2
#define TOPK_SLOT_P ((QBUDGET + 3) / 4 + 8)
#define TOPK_TG_MAX 4096
struct TopkSplitArgs { uint nsplit, stride; };
template <typename WK>
static inline uint topk_radix_p(uint n, WK wk, uint need, threadgroup atomic_uint* hist, threadgroup uint* sgs,
                                threadgroup uint* sel, ushort tid, ushort sg, ushort lane, thread uint& need_eq) {
    uint prefix = 0, pmask = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i0 = 0; i0 < n; i0 += 1024) {
            const uint i = i0 + tid;
            uint w = 0, bin = 0;
            if (i < n) {
                uint k;
                const uint wi = wk(i, k);
                if (wi && (k & pmask) == prefix) { w = wi; bin = (k >> shift) & 255u; }
            }
            if (w) atomic_fetch_add_explicit(&hist[bin], w, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint cnt = 0, ex = 0;
        if (tid < 256) {
            cnt = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
            ex = simd_prefix_exclusive_sum(cnt);
            if (lane == 31) sgs[sg] = ex + cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = ex;
            for (int i = 0; i < int(sg); ++i) above += sgs[i];
            if (above < need && above + cnt >= need) { sel[0] = 255u - tid; sel[1] = need - above; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    need_eq = need;
    return prefix;
}
template <typename WK, typename EM>
static inline void topk_emit_p(uint n, WK wk, uint T, uint need_eq, EM emit, threadgroup uint* sgs, threadgroup uint* sgs2,
                               ushort tid, ushort sg, ushort lane) {
    const uint per = (n + 1023) / 1024, i0 = min(n, uint(tid) * per), i1 = min(n, i0 + per);
    uint gt = 0, eq = 0;
    for (uint i = i0; i < i1; ++i) {
        uint k;
        const uint w = wk(i, k);
        if (!w) continue;
        if (k > T) gt += w;
        else if (k == T) eq += w;
    }
    const uint eqb = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sgs2[sg] = eqb + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_before = eqb;
    for (int i = 0; i < int(sg); ++i) eq_before += sgs2[i];
    const uint eq_take = eq_before >= need_eq ? 0u : min(eq, need_eq - eq_before);
    const uint mine = gt + eq_take;
    const uint mb = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sgs[sg] = mb + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = mb;
    for (int i = 0; i < int(sg); ++i) off += sgs[i];
    uint left = eq_take;
    for (uint i = i0; i < i1; ++i) {
        uint k;
        const uint w = wk(i, k);
        if (!w) continue;
        uint take = 0;
        if (k > T) take = w;
        else if (k == T) { take = min(w, left); left -= take; }
        if (take) { emit(i, off, take); off += take; }
    }
}
kernel void qsa_topk_part_p(device const float* scores [[buffer(0)]], device int* cand [[buffer(1)]], device uint* ccnt [[buffer(2)]],
                            constant QsaArgs& a [[buffer(3)]], constant TopkSplitArgs& sp [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[32], sgs2[32], sel[2];
    threadgroup uint tkey[TOPK_TG_MAX];
    const uint s = tg.x, t = tg.y;
    const uint n_kv = a.pos0 + t + 1, n_bid = n_kv >> 2, nb = n_bid + 1;
    if (n_kv <= QBUDGET) return;
    const uint span = (nb + sp.nsplit - 1) / sp.nsplit, lo = min(nb, s * span), hi = min(nb, lo + span), n = hi - lo;
    device const float* sc = scores + t * (a.max_cells / 4 + 2);
    device int* oc = cand + t * sp.stride + s * TOPK_SLOT_P;
    const uint tail_w = n_kv & 3u;
    uint n_valid = n;
    if (hi == nb && !tail_w && n) n_valid = n - 1;   // the empty tail block is the slice's last
    if (n_valid <= TOPK_SLOT_P) {
        for (uint i = tid; i < n_valid; i += 1024) oc[i] = int(lo + i);
        if (tid == 0) ccnt[t * sp.nsplit + s] = n_valid;
        return;
    }
    for (uint i = tid; i < n_valid; i += 1024) tkey[i] = okey(sc[lo + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto wk = [&](uint i, thread uint& k) -> uint { k = tkey[i]; return 1u; };
    uint need_eq = 0;
    const uint T = topk_radix_p(n_valid, wk, TOPK_SLOT_P, hist, sgs, sel, tid, sg, lane, need_eq);
    topk_emit_p(n_valid, wk, T, need_eq, [&](uint i, uint off, uint) { oc[off] = int(lo + i); }, sgs, sgs2, tid, sg, lane);
    if (tid == 0) ccnt[t * sp.nsplit + s] = TOPK_SLOT_P;
}
kernel void qsa_topk_merge_p(device const float* scores [[buffer(0)]], device const int* cand [[buffer(1)]],
                             device const uint* ccnt [[buffer(2)]], device int* ids [[buffer(3)]], constant QsaArgs& a [[buffer(4)]],
                             constant TopkSplitArgs& sp [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[32], sgs2[32], sel[2];
    const uint t = tg.x;
    const uint n_kv = a.pos0 + t + 1, n_bid = n_kv >> 2;
    device int* out = ids + t * QBUDGET;
    if (n_kv <= QBUDGET) {
        for (uint c = tid; c < n_kv; c += 1024) out[c] = int(c);
        return;
    }
    device const float* sc = scores + t * (a.max_cells / 4 + 2);
    device const int* cd = cand + t * sp.stride;
    device const uint* cn = ccnt + t * sp.nsplit;
    const uint tail_w = n_kv & 3u;
    auto wk = [&](uint j, thread uint& k) -> uint {
        const uint s = j / TOPK_SLOT_P, p = j - s * TOPK_SLOT_P;
        if (p >= cn[s]) { k = 0; return 0u; }
        const uint b = uint(cd[j]);
        k = okey(sc[b]);
        return b < n_bid ? 4u : tail_w;
    };
    const uint n = sp.nsplit * TOPK_SLOT_P;
    uint need_eq = 0;
    const uint T = topk_radix_p(n, wk, uint(QBUDGET), hist, sgs, sel, tid, sg, lane, need_eq);
    topk_emit_p(n, wk, T, need_eq, [&](uint j, uint off, uint take) {
        const uint b = uint(cd[j]);
        for (uint c = 0; c < take; ++c) out[off + c] = int(4 * b + c);
    }, sgs, sgs2, tid, sg, lane);
}
