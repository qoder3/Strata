// metal/src/engine/msl/loop.metal - the Looped Qwen3.8-Flash-Next recurrent-core adapter (--loop-adapter) on Metal: the
// FP32 math of include/strata/kernels/loop_adapter.hpp (the CUDA fork's loop_adapter.cu kernels, same arithmetic):
// LoRA deltas on the core / coda projections, the anchor-grounded 4-stream HCWorkspaceEntry and the per-step
// HCCrossPassMixer.  Every grid is threadgroups (Window's Dispatch.grid); one threadgroup of 256 threads.
#include <metal_stdlib>
using namespace metal;

constant uint LTG = 256;   // threads a threadgroup (every kernel here)

// sum over the threadgroup's 256 threads (8 simdgroups of 32)
static float tg_sum(float v, threadgroup float* sm, uint tid) {
    v = simd_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (tid & 31) < (LTG >> 5) ? sm[tid & 31] : 0.0f;   // every simdgroup sums the partials: all threads get the total
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

struct LoraArgs { uint in_dim, out_dim, rank, x_stride, y_stride; };

// tmp[t, r] = sum_k x[t, k] * A[r, k]                         grid (rank, n_tok)
kernel void loop_lora_a(device const float* x [[buffer(0)]], device const float* a [[buffer(1)]], device float* tmp [[buffer(2)]],
                        constant LoraArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint r = tg.x, t = tg.y;
    device const float* xr = x + (size_t) t * p.x_stride;
    device const float* ar = a + (size_t) r * p.in_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.in_dim; k += LTG) s += xr[k] * ar[k];
    s = tg_sum(s, sm, tid);
    if (tid == 0) tmp[t * p.rank + r] = s;
}

// y[t, o] += sum_r tmp[t, r] * B_eff[o, r]                    grid (ceil(out / 256), n_tok)
kernel void loop_lora_b(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
                        constant LoraArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint o = tg.x * LTG + tid, t = tg.y;
    if (o >= p.out_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) o * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * p.y_stride + o] += acc;
}

struct HcArgs { uint n_embd, hc, hc_dim, rank; float eps; };

// grouped RMSNorm per (token, stream): out = x * rsqrt(mean(x^2) + eps) * w; rms[t, c] = sqrt(mean + eps) (when has_rms)
//                                                                 grid (hc, n_tok)
kernel void loop_gnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
                       device float* rms [[buffer(3)]], constant HcArgs& p [[buffer(4)]], constant uint& has_rms [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint c = tg.x, t = tg.y;
    const size_t base = ((size_t) t * p.hc + c) * p.n_embd;
    device const float* wr = w + (size_t) c * p.n_embd;
    float s = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) { const float v = x[base + i]; s += v * v; }
    s = tg_sum(s, sm, tid);
    const float ms = s / (float) p.n_embd + p.eps;
    const float inv = rsqrt(ms);
    if (tid == 0 && has_rms) rms[t * p.hc + c] = sqrt(ms);
    for (uint i = tid; i < p.n_embd; i += LTG) out[base + i] = x[base + i] * inv * wr[i];
}

// tmp[t, r] = ns[t] . A[r, :hc_dim] + na[t] . A[r, hc_dim:]     grid (rank, n_tok)
kernel void loop_ws_a(device const float* ns [[buffer(0)]], device const float* na [[buffer(1)]], device const float* a [[buffer(2)]],
                      device float* tmp [[buffer(3)]], constant HcArgs& p [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint r = tg.x, t = tg.y;
    device const float* nsr = ns + (size_t) t * p.hc_dim;
    device const float* nar = na + (size_t) t * p.hc_dim;
    device const float* ar = a + (size_t) r * 2 * p.hc_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.hc_dim; k += LTG) s += nsr[k] * ar[k] + nar[k] * ar[p.hc_dim + k];
    s = tg_sum(s, sm, tid);
    if (tid == 0) tmp[t * p.rank + r] = s;
}

// R[t, j] = anchor + gs[j] * (ns * rms_a[t, j / n_embd] - anchor) + gm[j] * (tmp[t] . B[j])     grid (hc_dim / 256, n_tok)
kernel void loop_ws_comb(device const float* anchor [[buffer(0)]], device const float* ns [[buffer(1)]], device const float* rms [[buffer(2)]],
                         device const float* tmp [[buffer(3)]], device const float* b [[buffer(4)]], device const float* gs [[buffer(5)]],
                         device const float* gm [[buffer(6)]], device float* R [[buffer(7)]], constant HcArgs& p [[buffer(8)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const float av = anchor[idx];
    const float s_hat = ns[idx] * rms[t * p.hc + j / p.n_embd];
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) j * p.rank;
    float d = 0.0f;
    for (uint r = 0; r < p.rank; ++r) d += tr[r] * br[r];
    R[idx] = av + gs[j] * (s_hat - av) + gm[j] * d;
}

// R[t, j] = x + dk[j] * x + g[j] * (tmp[t] . B[j])   (R may be x: each thread reads its own element first)
//                                                                 grid (hc_dim / 256, n_tok)
kernel void loop_mix_comb(device const float* x [[buffer(0)]], device const float* tmp [[buffer(1)]], device const float* b [[buffer(2)]],
                          device const float* g [[buffer(3)]], device const float* dk [[buffer(4)]], device float* R [[buffer(5)]],
                          constant HcArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const float xv = x[idx];
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) j * p.rank;
    float d = 0.0f;
    for (uint r = 0; r < p.rank; ++r) d += tr[r] * br[r];
    R[idx] = xv + dk[j] * xv + g[j] * d;
}

// ---- strata_dual_coda_loop_v1 (the owner's Qwen4-35B-A3B-Loop.safetensors; trainer 03_train_dual_coda_loop.py) ----
// the mixer's input: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]   (ONE RMS over hc_dim, w1 = 1 + norm)
//                                                                 grid (1, n_tok)
kernel void loop_dual_norm(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]], device const float* w1 [[buffer(2)]],
                           device float* dn [[buffer(3)]], constant HcArgs& p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint t = tg.y;
    const size_t base = (size_t) t * p.hc_dim;
    float s = 0.0f;
    for (uint k = tid; k < p.hc_dim; k += LTG) { const float d = m[base + k] - x[base + k]; s += d * d; }
    s = tg_sum(s, sm, tid);
    const float inv = rsqrt(s / (float) p.hc_dim + p.eps);
    for (uint k = tid; k < p.hc_dim; k += LTG) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

// v[i] = silu(v[i])                                                grid (ceil(n / 256))
kernel void loop_silu(device float* v [[buffer(0)]], constant uint& n [[buffer(1)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg * LTG + tid;
    if (i < n) { const float a = v[i]; v[i] = a / (1.0f + exp(-a)); }
}

// y[t, o] += s_t * sum_r tmp[t, r] * B_eff[o, r], s_t = (flag[t] > 0.5 ? cd : 1)  (the coda LoRA after </think>)
//                                                                 grid (ceil(out / 256), n_tok)
kernel void loop_lora_b_gated(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
                              constant LoraArgs& p [[buffer(3)]], device const float* flag [[buffer(4)]], constant float& cd [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint o = tg.x * LTG + tid, t = tg.y;
    if (o >= p.out_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) o * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * p.y_stride + o] += acc * (flag[t] > 0.5f ? cd : 1.0f);
}

// dst[i] = src[i]                                                  grid (ceil(n / 256))
kernel void loop_copy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = tg * LTG + tid;
    if (i < n) dst[i] = src[i];
}

// ---- Open-Channel Pure-Recurrence v4 (sliderforthewin/Looped-Qwen4-35B-A3B, s_hat rms_match + delta_rms_match) ----
// delta[t, j] = sum_r tmp[t, r] * B[j, r]                          grid (ceil(hc_dim / 256), n_tok)
kernel void loop_delta_b(device const float* tmp [[buffer(0)]], device const float* b [[buffer(1)]],
                         device float* delta [[buffer(2)]], constant HcArgs& p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    device const float* tr = tmp + t * p.rank;
    device const float* br = b + (size_t) j * p.rank;
    float d = 0.0f;
    for (uint r = 0; r < p.rank; ++r) d += tr[r] * br[r];
    delta[(size_t) t * p.hc_dim + j] = d;
}

// out_rms[t, c] = sqrt(mean_i x[t, c, i]^2 + eps)                  grid (hc, n_tok)
kernel void loop_stream_rms(device const float* x [[buffer(0)]], device float* out_rms [[buffer(1)]],
                            constant HcArgs& p [[buffer(2)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint c = tg.x, t = tg.y;
    const size_t base = ((size_t) t * p.hc + c) * p.n_embd;
    float s = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) { const float v = x[base + i]; s += v * v; }
    s = tg_sum(s, sm, tid);
    if (tid == 0) out_rms[t * p.hc + c] = sqrt(s / (float) p.n_embd + p.eps);
}

// v4 WorkspaceEntry blend: bit 0 = s_hat rms_match, bit 1 = delta rms_match   grid (ceil(hc_dim / 256), n_tok)
kernel void loop_ws_blend_v4(device const float* anchor [[buffer(0)]], device const float* ns [[buffer(1)]],
                             device const float* delta [[buffer(2)]], device const float* rms_a [[buffer(3)]],
                             device const float* rms_ns [[buffer(4)]], device const float* rms_d [[buffer(5)]],
                             device const float* gs [[buffer(6)]], device const float* gm [[buffer(7)]],
                             device float* R [[buffer(8)]], constant HcArgs& p [[buffer(9)]],
                             constant uint& rms_mode [[buffer(10)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const uint c = j / p.n_embd;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const uint sc = t * p.hc + c;
    const float ra = rms_a[sc];
    const float s_scale = (rms_mode & 1u) ? (ra / rms_ns[sc]) : ra;
    const float d_scale = (rms_mode & 2u) ? (ra / rms_d[sc]) : 1.0f;
    const float av = anchor[idx];
    const float s_hat = ns[idx] * s_scale;
    R[idx] = av + gs[j] * (s_hat - av) + gm[j] * (delta[idx] * d_scale);
}

// v4 CrossPassMixer blend: bit 1 = delta rms_match                 grid (ceil(hc_dim / 256), n_tok)
kernel void loop_mix_blend_v4(device const float* x [[buffer(0)]], device const float* delta [[buffer(1)]],
                              device const float* rms_x [[buffer(2)]], device const float* rms_d [[buffer(3)]],
                              device const float* g [[buffer(4)]], device const float* dk [[buffer(5)]],
                              device float* R [[buffer(6)]], constant HcArgs& p [[buffer(7)]],
                              constant uint& rms_mode [[buffer(8)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint j = tg.x * LTG + tid, t = tg.y;
    if (j >= p.hc_dim) return;
    const uint c = j / p.n_embd;
    const size_t idx = (size_t) t * p.hc_dim + j;
    const uint sc = t * p.hc + c;
    const float d_scale = (rms_mode & 2u) ? (rms_x[sc] / rms_d[sc]) : 1.0f;
    const float xv = x[idx];
    R[idx] = xv + dk[j] * xv + g[j] * (delta[idx] * d_scale);
}

// Per-token ratio-preserving LoopCD-Hidden with per-stream RMS match (matches CUDA loop_cd_hidden_per_tok_kernel).
// Tokens with omega == 0.0f leave R_out bit-identical to m_cur.    grid (hc, n_tok), TG 256
kernel void loop_cd_hidden_per_tok(device const float* m_cur [[buffer(0)]], device const float* m_ref [[buffer(1)]],
                                   device float* R_out [[buffer(2)]], device const float* omega_per_tok [[buffer(3)]],
                                   constant HcArgs& p [[buffer(4)]],
                                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm1[8], sm2[8];
    const uint c = tg.x, t = tg.y;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * p.hc + c) * p.n_embd;
    device const float* cr = m_cur + base;
    device float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (uint i = tid; i < p.n_embd; i += LTG) yr[i] = cr[i];
        }
        return;
    }
    device const float* rr = m_ref + base;
    float sc = 0.0f, sb = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    sc = tg_sum(sc, sm1, tid);
    sb = tg_sum(sb, sm2, tid);
    const float rms_c = sqrt(sc / (float) p.n_embd + 1e-6f);
    const float rms_b = sqrt(sb / (float) p.n_embd + 1e-6f);
    const float scale = rms_c / rms_b;
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Track 2B (RLD — Recurrent Loop Damping, Nov 2026): cosine-gated LoopCD + oscillation midpoint damping.
// Uses R_2 (m_cur), R_1 (m_prev), R_0 (m_ref) already in memory. Computes per-stream cos(d2, d1) where
// d1 = R_1 - R_0, d2 = R_2 - R_1.
//   rld_mode == 1: hard cosine-gated LoopCD (omega_eff = cos > 0 ? omega : 0) + optional damping (-lambda*cos*d2 when cos < 0)
//   rld_mode == 2: smooth cosine-gated LoopCD (omega_eff = cos > 0 ? omega : omega*(1+cos)) + damping (-lambda*cos*d2 when cos < 0)
//   rld_mode == 3: keep full LoopCD omega + pure RLD damping (-lambda*cos*d2 when cos < 0)
// Always preserves per-stream RMS norm identically to loop_cd_hidden_per_tok.
kernel void loop_rld_cd_per_tok(device const float* m_cur [[buffer(0)]], device const float* m_prev [[buffer(1)]],
                                device const float* m_ref [[buffer(2)]], device float* R_out [[buffer(3)]],
                                device const float* omega_per_tok [[buffer(4)]], constant HcArgs& p [[buffer(5)]],
                                constant float& rld_lambda [[buffer(6)]], constant uint& rld_mode [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm1[8], sm2[8], sm3[8];
    const uint c = tg.x, t = tg.y;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * p.hc + c) * p.n_embd;
    device const float* cr = m_cur + base;
    device const float* pr = m_prev + base;
    device const float* rr = m_ref + base;
    device float* yr = R_out + base;
    float d12 = 0.0f, n1 = 0.0f, n2 = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float d1 = pr[i] - rr[i];
        const float d2 = cr[i] - pr[i];
        d12 += d1 * d2;
        n1 += d1 * d1;
        n2 += d2 * d2;
    }
    d12 = tg_sum(d12, sm1, tid);
    n1 = tg_sum(n1, sm2, tid);
    n2 = tg_sum(n2, sm3, tid);
    const float cos12 = d12 / sqrt(n1 * n2 + 1e-12f);
    const float neg = max(0.0f, -cos12);
    const float damp = min(0.6f, rld_lambda * neg);
    float om_eff = omega;
    if (rld_mode == 1u) om_eff = (cos12 > 0.0f) ? omega : 0.0f;
    else if (rld_mode == 2u) om_eff = (cos12 > 0.0f) ? omega : omega * max(0.0f, 1.0f + cos12);
    if (om_eff == 0.0f && damp == 0.0f) {
        if (yr != cr) {
            for (uint i = tid; i < p.n_embd; i += LTG) yr[i] = cr[i];
        }
        return;
    }
    float sc = 0.0f, sb = 0.0f;
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float cv = cr[i];
        const float pv = pr[i];
        const float rv = rr[i];
        const float bv = (cv - damp * (cv - pv)) + om_eff * (cv - rv);
        sc += cv * cv;
        sb += bv * bv;
    }
    sc = tg_sum(sc, sm1, tid);
    sb = tg_sum(sb, sm2, tid);
    const float scale = sqrt(sc / (float) p.n_embd + 1e-6f) / sqrt(sb / (float) p.n_embd + 1e-6f);
    for (uint i = tid; i < p.n_embd; i += LTG) {
        const float cv = cr[i];
        const float pv = pr[i];
        const float rv = rr[i];
        const float bv = (cv - damp * (cv - pv)) + om_eff * (cv - rv);
        yr[i] = bv * scale;
    }
}
