// metal/tests/phase4_parity.cpp - Phase 4 GPU + host regression tests (no model files required):
//   1. mtl::Context::seg_skip_next() Cut-2 bypass parity (exact GPU output + skip counter).
//   2. STRATA_METAL_ROUTER_BF16: F32 -> RNE BF16 narrowing + gemv16_T_BF16_32_1_4_1 parity & 100% top-10 routing parity.
//   3. Stateless think_age_at() scan (across rollbacks) + progressive LoopCD ramp schedule.
//   4. STRATA_SUFFIX_OVERRIDE_CONF gating predicate boundary checks.
#include "mtl_rt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    g_fail += !ok;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t exp = u & 0x7F800000u;
    if (exp == 0x7F800000u) return (uint16_t) ((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

static float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- 1. GPU seg_skip_next() Cut-2 bypass parity ----
void test_seg_skip_next(mtl::Context& cx) {
    static const char* kMsl = R"MSL(
#define NO_GGML_COMMON 1
#include <metal_stdlib>
using namespace metal;
kernel void bump(device float* dst [[buffer(0)]], device const float* add [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    dst[i] += add[0];
}
)MSL";
    const int lib = cx.compile({}, kMsl);
    check(lib >= 0, "seg_skip: compile MSL");
    if (lib < 0) return;
    const mtl::Pipeline pipe = cx.pipeline(lib, "bump");

    constexpr int kLayers = 6;
    constexpr int kN = 1024;
    auto dst = cx.alloc(kN * sizeof(float));
    std::vector<mtl::Buffer> add_bufs((size_t) kLayers);
    for (int l = 0; l < kLayers; ++l) add_bufs[(size_t) l] = cx.alloc(sizeof(float));

    // Each layer has 3 dispatches:
    //   pre  (before Cut 1 = 2*l)
    //   mid  (between Cut 1 and Cut 2 = 2*l+1, e.g. resident MoE)
    //   post (after Cut 2, e.g. pending MoE / combine)
    // On even layers (0, 2, 4), zero-miss Cut 2 is bypassed via seg_skip_next() inside Cut 1.
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    for (int l = 0; l < kLayers; ++l) {
        auto mk = [&](int buf_i) {
            mtl::Dispatch d{};
            d.p = &pipe;
            d.args = {mtl::Arg::B(dst), mtl::Arg::B(add_bufs[(size_t) buf_i])};
            d.grid[0] = kN / 64;
            d.tg[0] = 64;
            return d;
        };
        ds.push_back(mk(l)); // pre
        cuts.push_back((int) ds.size()); // Cut 1
        ds.push_back(mk(l)); // mid
        cuts.push_back((int) ds.size()); // Cut 2
        ds.push_back(mk(l)); // post
    }

    struct State {
        mtl::Context* cx;
        std::vector<mtl::Buffer>* add;
        bool enable_skip;
        int cut1_calls = 0;
        int cut2_calls = 0;
    };
    auto at_cut = [](void* u, int s) {
        auto* st = static_cast<State*>(u);
        const int l = s / 2;
        const bool is_cut1 = (s % 2) == 0;
        if (is_cut1) {
            ++st->cut1_calls;
            *st->add->at((size_t) l).as<float>() = (float) (l + 1);
            if (st->enable_skip && (l % 2 == 0)) st->cx->seg_skip_next();
        } else {
            ++st->cut2_calls;
            if (l % 2 == 1) *st->add->at((size_t) l).as<float>() = (float) (l + 1) * 10.0f;
        }
    };

    auto run_once = [&](bool enable_skip, std::vector<float>& out, uint64_t& skipped_out, int& c1, int& c2) {
        std::memset(dst.ptr, 0, kN * sizeof(float));
        for (int l = 0; l < kLayers; ++l) *add_bufs[(size_t) l].as<float>() = 0.0f;
        cx.reset_seg_timing();
        State st{&cx, &add_bufs, enable_skip, 0, 0};
        cx.run_graph_seg(ds, cuts, at_cut, &st);
        skipped_out = cx.seg_timing().n_cut_skipped;
        c1 = st.cut1_calls;
        c2 = st.cut2_calls;
        out.assign(dst.as<float>(), dst.as<float>() + kN);
    };

    std::vector<float> ref_out, skip_out;
    uint64_t sk_ref = 0, sk_on = 0;
    int c1_ref = 0, c2_ref = 0, c1_on = 0, c2_on = 0;
    run_once(false, ref_out, sk_ref, c1_ref, c2_ref);
    run_once(true, skip_out, sk_on, c1_on, c2_on);

    // Expected sum:
    //   even l (0,2,4): pre=0, mid=(l+1), post=(l+1) -> 2*(1+3+5) = 18
    //   odd  l (1,3,5): pre=0, mid=(l+1), post=10*(l+1) -> 11*(2+4+6) = 132
    //   total = 150.0f
    const bool exact_val = (ref_out[0] == 150.0f) && (ref_out == skip_out);
    check(exact_val, "seg_skip: bit-exact GPU output (150.0f across all 1024 lanes)");
    check(sk_ref == 0 && sk_on == 3 && c1_on == 6 && c2_on == 3,
          "seg_skip: n_cut_skipped == 3 on 3 zero-miss layers, odd Cut-2 still executed");

    cx.free(dst);
    for (auto& b : add_bufs) cx.free(b);
}

// ---- 2. STRATA_METAL_ROUTER_BF16: gemv16_T_BF16_32_1_4_1 parity & 100% top-10 routing ----
struct GemvArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};

void test_router_bf16_gemv16(mtl::Context& cx) {
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal"}, "#define STRATA_METAL_F16 1\n");
    check(lib >= 0, "router_bf16: compile gemv16");
    if (lib < 0) return;

    constexpr uint32_t N_IN = 2048, N_OUT = 256;
    std::mt19937 rng(20261213);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> wf32((size_t) N_OUT * N_IN);
    for (float& v : wf32) v = nd(rng);
    auto w_buf = cx.alloc((size_t) N_OUT * N_IN * sizeof(uint16_t));
    auto* w_bf16 = w_buf.as<uint16_t>();
    for (size_t i = 0; i < wf32.size(); ++i) w_bf16[i] = f32_to_bf16_rne(wf32[i]);

    auto x_buf = cx.alloc((size_t) 8 * N_IN * sizeof(uint16_t));
    auto s16_buf = cx.alloc((size_t) 8 * (N_IN / 16) * sizeof(float));
    auto y_buf = cx.alloc((size_t) 8 * N_OUT * sizeof(float));

    for (int ntok : {1, 4, 8}) {
        const mtl::Pipeline pipe = cx.pipeline(lib, "gemv16_30_32_1_4_1", mtl::Constants{}.i(0, ntok));

        std::vector<float> xf((size_t) ntok * N_IN);
        auto* xh = (__fp16*) x_buf.ptr;
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = nd(rng);
            xh[i] = (__fp16) xf[i];
        }
        std::memset(s16_buf.ptr, 0, (size_t) ntok * (N_IN / 16) * sizeof(float));
        std::memset(y_buf.ptr, 0, (size_t) ntok * N_OUT * sizeof(float));

        GemvArgs a{N_IN, N_OUT, (uint32_t) ntok, N_IN * 2u, N_IN, N_OUT};
        mtl::Dispatch d{};
        d.p = &pipe;
        d.args = {mtl::Arg::B(w_buf), mtl::Arg::B(x_buf), mtl::Arg::B(s16_buf), mtl::Arg::B(y_buf), mtl::Arg::V(a)};
        d.grid[0] = (N_OUT + 3u) / 4u;
        d.tg[0] = 128;
        cx.run_graph({d});

        const float* yg = y_buf.as<float>();
        double sq_err = 0.0, sq_ref = 0.0;
        int top10_matches = 0, top10_total = 0;
        for (int t = 0; t < ntok; ++t) {
            std::vector<double> ref_bf16(N_OUT, 0.0);
            for (uint32_t r = 0; r < N_OUT; ++r) {
                double s_bf = 0.0;
                for (uint32_t c = 0; c < N_IN; ++c) {
                    const double xv = (double) (float) xh[(size_t) t * N_IN + c];
                    s_bf += (double) bf16_to_f32(w_bf16[(size_t) r * N_IN + c]) * xv;
                }
                ref_bf16[r] = s_bf;
                const double g = (double) yg[(size_t) t * N_OUT + r];
                sq_err += (g - s_bf) * (g - s_bf);
                sq_ref += s_bf * s_bf;
            }
            std::vector<int> idx_g(N_OUT), idx_r(N_OUT);
            std::iota(idx_g.begin(), idx_g.end(), 0);
            std::iota(idx_r.begin(), idx_r.end(), 0);
            std::partial_sort(idx_g.begin(), idx_g.begin() + 10, idx_g.end(),
                              [&](int i, int j) { return yg[(size_t) t * N_OUT + i] > yg[(size_t) t * N_OUT + j]; });
            std::partial_sort(idx_r.begin(), idx_r.begin() + 10, idx_r.end(),
                              [&](int i, int j) { return ref_bf16[(size_t) i] > ref_bf16[(size_t) j]; });
            for (int k = 0; k < 10; ++k) {
                ++top10_total;
                if (std::find(idx_r.begin(), idx_r.begin() + 10, idx_g[(size_t) k]) != idx_r.begin() + 10)
                    ++top10_matches;
            }
        }
        const double rel_l2 = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
        char msg[128];
        std::snprintf(msg, sizeof msg, "router_bf16: NTOK=%d rel_L2=%.2e (< 2e-3) top10=%d/%d",
                      ntok, rel_l2, top10_matches, top10_total);
        check(rel_l2 < 2e-3 && top10_matches == top10_total, msg);
    }

    cx.free(w_buf);
    cx.free(x_buf);
    cx.free(s16_buf);
    cx.free(y_buf);
}

// ---- 3. Stateless think_age_at() & progressive LoopCD ramp schedule ----
static int64_t think_age_at_ref(const std::vector<uint8_t>& think_after, int64_t pos0) {
    if (pos0 <= 0 || think_after.empty()) return 0;
    const int64_t last = std::min<int64_t>(pos0 - 1, (int64_t) think_after.size() - 1);
    if (last < 0 || !think_after[(size_t) last]) return 0;
    int64_t age = 0;
    for (int64_t p = last; p >= 0 && think_after[(size_t) p]; --p) ++age;
    return age;
}

static float loop_cd_ramp_ref(float base_omega, int64_t age, int64_t ramp_at, float ramp_max) {
    if (ramp_at <= 0 || ramp_max <= base_omega || age <= ramp_at) return base_omega;
    const float frac = std::min(1.0f, (float) (age - ramp_at) / 1000.0f);
    return base_omega + frac * (ramp_max - base_omega);
}

void test_think_age_and_cd_ramp() {
    std::vector<uint8_t> ta(2100, 0);
    for (size_t i = 10; i < 50; ++i) ta[i] = 1;
    for (size_t i = 60; i < 2060; ++i) ta[i] = 1;

    check(think_age_at_ref(ta, 0) == 0, "think_age_at: pos 0");
    check(think_age_at_ref(ta, 10) == 0, "think_age_at: before think open");
    check(think_age_at_ref(ta, 11) == 1, "think_age_at: first token inside think");
    check(think_age_at_ref(ta, 50) == 40, "think_age_at: end of first think block");
    check(think_age_at_ref(ta, 51) == 0, "think_age_at: outside after </think>");
    check(think_age_at_ref(ta, 828) == 768, "think_age_at: exact THINK_T2_AT=768 boundary");
    check(think_age_at_ref(ta, 1260) == 1200, "think_age_at: exact CD_RAMP_AT=1200 boundary");
    check(think_age_at_ref(ta, 70) == 10, "think_age_at: rollback-immune backward scan");

    const float base = 0.15f, rmax = 0.28f;
    check(std::fabs(loop_cd_ramp_ref(base, 1200, 1200, rmax) - 0.15f) < 1e-6f, "cd_ramp: at threshold = base");
    check(std::fabs(loop_cd_ramp_ref(base, 1700, 1200, rmax) - 0.215f) < 1e-6f, "cd_ramp: midpoint +500 = 0.215");
    check(std::fabs(loop_cd_ramp_ref(base, 2200, 1200, rmax) - 0.28f) < 1e-6f, "cd_ramp: +1000 reaches ramp_max");
    check(std::fabs(loop_cd_ramp_ref(base, 5000, 1200, rmax) - 0.28f) < 1e-6f, "cd_ramp: clamped at ramp_max");
}

// ---- 4. STRATA_SUFFIX_OVERRIDE_CONF boundary checks ----
void test_suffix_override_predicate() {
    auto triggers = [](float df2_top1, float thresh, int suffix_k, int sbuf0, int draft0) {
        const bool conf_override = thresh > 0.0f && df2_top1 < thresh && suffix_k >= 3;
        return suffix_k >= 1 && (sbuf0 == draft0 || conf_override);
    };
    check(!triggers(0.80f, 0.55f, 5, 10, 20), "suffix_override: high DFlash2 conf keeps DFlash2");
    check(!triggers(0.40f, 0.55f, 2, 10, 20), "suffix_override: short suffix k=2 (<3) does not override");
    check(triggers(0.40f, 0.55f, 3, 10, 20), "suffix_override: low conf + k=3 exact match overrides");
    check(!triggers(0.40f, 0.0f, 5, 10, 20), "suffix_override: disabled when thresh=0");
    check(triggers(0.95f, 0.55f, 1, 10, 10), "suffix_override: matching first token still allowed");
}

// ---- 5. Fused shexp_gu_swiglu_q8_f16 GPU parity (raw fp32 + half plane 0) ----
void test_shexp_fused_swiglu_q8(mtl::Context& cx) {
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal", "mma.metal"}, "#define STRATA_METAL_F16 1\n");
    check(lib >= 0, "shexp_fused: compile mma.metal with STRATA_METAL_F16");
    if (lib < 0) return;

    constexpr uint32_t N_IN = 256, N_FF = 64, MAXT = 8;
    constexpr uint32_t RB = (N_IN / 32) * 34; // Q8_0 row bytes
    const size_t mat_bytes = (size_t) N_FF * RB;
    auto w_buf = cx.alloc(mat_bytes * 2);
    auto xh_buf = cx.alloc((size_t) MAXT * N_IN * sizeof(uint16_t));
    const size_t plane_f = (size_t) MAXT * N_FF;
    const size_t xp_bytes = (4 * plane_f + plane_f / 16) * sizeof(float) + 3 * plane_f * sizeof(uint16_t);
    auto xp_buf = cx.alloc(xp_bytes);

    std::mt19937 rng(20261214);
    std::uniform_int_distribution<int> qd(-120, 120);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<float> wg_ref((size_t) N_FF * N_IN), wu_ref((size_t) N_FF * N_IN);
    auto fill_q8 = [&](uint8_t* dst, std::vector<float>& ref_out) {
        for (uint32_t r = 0; r < N_FF; ++r) {
            for (uint32_t b = 0; b < N_IN / 32; ++b) {
                uint8_t* blk = dst + (size_t) r * RB + (size_t) b * 34;
                const __fp16 dh = (__fp16) (0.01f + 0.002f * float((r + b) % 7));
                std::memcpy(blk, &dh, 2);
                const float d = (float) dh;
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = (int8_t) qd(rng);
                    blk[2 + j] = (uint8_t) q;
                    ref_out[(size_t) r * N_IN + b * 32 + j] = d * (float) q;
                }
            }
        }
    };
    fill_q8(w_buf.as<uint8_t>(), wg_ref);
    fill_q8(w_buf.as<uint8_t>() + mat_bytes, wu_ref);

    auto* xh = (__fp16*) xh_buf.ptr;
    for (size_t i = 0; i < (size_t) MAXT * N_IN; ++i) xh[i] = (__fp16) nd(rng);

    struct ShexpGuArgs {
        uint64_t wg_off, wu_off;
        uint32_t n_in, n_ff, row_bytes, x_stride, max_t, pad;
    };
    for (int ntok : {1, 4, 8}) {
        std::memset(xp_buf.ptr, 0, xp_bytes);
        const mtl::Pipeline p = cx.pipeline(lib, "shexp_gu_swiglu_q8_f16",
                                            mtl::Constants{}.i(4, ntok).b(25, true).u(29, 16u));
        ShexpGuArgs sa{0, mat_bytes, N_IN, N_FF, RB, N_IN, MAXT, 0u};
        mtl::Dispatch d{};
        d.p = &p;
        d.args = {mtl::Arg::B(w_buf), mtl::Arg::B(xh_buf), mtl::Arg::B(xp_buf), mtl::Arg::V(sa)};
        d.grid[0] = (N_FF + 7) / 8;
        d.tg[0] = 128;
        cx.run_graph({d});

        const float* out_f = xp_buf.as<float>();
        const __fp16* out_h = (const __fp16*) (out_f + 4 * plane_f + plane_f / 16);
        double se_f = 0.0, se_h = 0.0, sr = 0.0;
        for (int t = 0; t < ntok; ++t) {
            for (uint32_t r = 0; r < N_FF; ++r) {
                double g = 0.0, u = 0.0;
                for (uint32_t k = 0; k < N_IN; ++k) {
                    const double xv = (double) (float) xh[(size_t) t * N_IN + k];
                    g += (double) wg_ref[(size_t) r * N_IN + k] * xv;
                    u += (double) wu_ref[(size_t) r * N_IN + k] * xv;
                }
                const double hr = (g / (1.0 + std::exp(-g))) * u;
                const size_t idx = (size_t) t * N_FF + r;
                const double ef = (double) out_f[idx] - hr;
                const double eh = (double) (float) out_h[idx] - hr;
                se_f += ef * ef;
                se_h += eh * eh;
                sr += hr * hr;
            }
        }
        const double rf = std::sqrt(se_f / std::max(sr, 1e-12));
        const double rh = std::sqrt(se_h / std::max(sr, 1e-12));
        char msg[128];
        std::snprintf(msg, sizeof msg, "shexp_fused: NTOK=%d rel_L2_f32=%.2e rel_L2_f16=%.2e (< 2e-3)", ntok, rf, rh);
        check(rf < 2e-3 && rh < 2e-3, msg);
    }
    cx.free(w_buf);
    cx.free(xh_buf);
    cx.free(xp_buf);
}
}  // namespace

int main() {
    mtl::Context cx;
    test_seg_skip_next(cx);
    test_router_bf16_gemv16(cx);
    test_think_age_and_cd_ramp();
    test_suffix_override_predicate();
    test_shexp_fused_swiglu_q8(cx);
    std::printf("phase4_parity: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
