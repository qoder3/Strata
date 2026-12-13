// metal/tests/qsa_select_bench.cpp - QSA index selection parity & microbenchmark (PR #9670 + FP16 indexer & T=1..8):
// tests scores and top-k cells for T query rows over `pos` cells (prompt qsa_score_mm + qsa_topk vs split, and decode
// qsa_score vs qsa_score_t + qsa_topk2 vs split), verifying bitwise identity and timing median of --reps.
//   qsa_select_bench [--pos P] [--T 1024] [--reps 5] [--f16] [--max-t 8]
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int QB = strata_metal::geo::BUD, IH = 4, ID = 128;
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int32_t e = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7C00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    uint32_t pos = 524288 - 1024;
    int T = 1024, reps = 5, max_t = 8;
    bool idx_f16 = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--pos" && i + 1 < argc) pos = (uint32_t) std::atoll(argv[++i]);
        else if (k == "--T" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (k == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (k == "--max-t" && i + 1 < argc) max_t = std::atoi(argv[++i]);
        else if (k == "--f16") idx_f16 = true;
    }
    mtl::Context cx;
    const std::string pre = strata_metal::geo::prelude() + "#define NO_GGML_COMMON 1\n" +
                            (idx_f16 ? "#define STRATA_IDX_F16 1\n" : "");
    const int lp = cx.compile({"qsa.metal", "qsa_prompt.metal"}, pre), ld = cx.compile({"qsa.metal", "qsa2.metal"}, pre);
    const uint32_t MAXC = pos + (uint32_t) T + 64, MB = MAXC / 4 + 2;
    std::printf("device %s, pos %u, T %d, %u blocks, QBUDGET %d, idx %s\n",
                cx.device_name().c_str(), pos, T, (pos + T) / 4 + 1, QB, idx_f16 ? "FP16" : "FP32");
    mtl::Buffer qidx = cx.alloc(4 * (size_t) T * IH * ID),
                qidxh = cx.alloc(2 * (size_t) T * IH * ID),
                pooled = cx.alloc((idx_f16 ? 2 : 4) * (size_t) MB * ID),
                dead = cx.alloc(4 * ID),
                sa = cx.alloc(4 * (size_t) T * MB),
                sb = cx.alloc(4 * (size_t) T * MB),
                ia = cx.alloc(4 * (size_t) T * QB),
                ib = cx.alloc(4 * (size_t) T * QB);
    ref::Rng r(7);
    for (size_t i = 0; i < (size_t) T * IH * ID; ++i) {
        const float v = r.sym();
        qidx.as<float>()[i] = v;
        qidxh.as<uint16_t>()[i] = f32_to_f16(v);
    }
    for (size_t i = 0; i < (size_t) MB * ID; ++i) {
        const float v = r.sym() * (0.5f + r.uni());
        if (idx_f16) pooled.as<uint16_t>()[i] = f32_to_f16(v);
        else pooled.as<float>()[i] = v;
    }
    for (int i = 0; i < ID; ++i) dead.as<float>()[i] = r.sym();
    auto D = [&](const mtl::Pipeline& p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
        mtl::Dispatch d; d.p = &p; d.args = std::move(args); d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = 1; d.tg[0] = tg; return d;
    };
    auto timeit = [&](const std::vector<mtl::Dispatch>& ds) {
        cx.run(ds);
        std::vector<double> t;
        for (int i = 0; i < reps; ++i) t.push_back(cx.run(ds));
        return median(t) * 1e3;
    };
    auto same = [](const mtl::Buffer& a, const mtl::Buffer& b, size_t n) { return std::memcmp(a.ptr, b.ptr, n) == 0; };
    int fails = 0;
    // ---- prompt: qsa_score_mm + qsa_topk vs qsa_topk_part_p + qsa_topk_merge_p
    {
        QsaArgs a{pos, 0, MAXC, (uint32_t) T, 1e-6f};
        const uint32_t gb = (pos + T) / 4 / 64 + 1, gt = ((uint32_t) T + 15) / 16;
        mtl::Pipeline s0 = cx.pipeline(lp, "qsa_score_mm"), k0 = cx.pipeline(lp, "qsa_topk");
        const auto d0 = D(s0, {mtl::Arg::B(idx_f16 ? qidxh : qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sa), mtl::Arg::V(a)}, gb, gt, 128);
        cx.run({d0});
        const auto t0 = D(k0, {mtl::Arg::B(sa), mtl::Arg::B(ia), mtl::Arg::V(a)}, (uint32_t) T, 1, 1024);
        cx.run({t0});
        const int SLOT = (QB + 3) / 4 + 8, SMAX = (int) ((MB + 4095) / 4096);
        struct { uint32_t nsplit, stride; } sp{(uint32_t) std::max(1u, ((pos + T) / 4 + 1 + 4095) / 4096), (uint32_t) (SMAX * SLOT)};
        mtl::Buffer cand = cx.alloc(4 * (size_t) T * SMAX * SLOT), cnt = cx.alloc(4 * (size_t) T * SMAX);
        mtl::Pipeline kp = cx.pipeline(lp, "qsa_topk_part_p"), km = cx.pipeline(lp, "qsa_topk_merge_p");
        std::memset(ib.ptr, 0xff, 4 * (size_t) T * QB);
        const auto p1 = D(kp, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::V(a), mtl::Arg::V(sp)}, sp.nsplit, (uint32_t) T, 1024);
        auto p2 = D(km, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::B(ib), mtl::Arg::V(a), mtl::Arg::V(sp)}, (uint32_t) T, 1, 1024);
        p2.barrier = true;
        cx.run({p1, p2});
        const bool oks = same(ia, ib, 4 * (size_t) T * QB);
        fails += !oks;
        std::printf("prompt  T %d: top-k split (%u slices) %s; qsa_score_mm %.2f ms; qsa_topk %.2f ms -> split %.2f ms\n", T, sp.nsplit,
                    oks ? "BITWISE" : "DIFFER", timeit({d0}), timeit({t0}), timeit({p1, p2}));
    }
    // ---- decode: T = 1..max_t rows at the end of the context
    std::vector<int> nts = {1, 2, 3, 4};
    if (max_t >= 6) nts.push_back(6);
    if (max_t >= 8) nts.push_back(8);
    for (int nt : nts) {
        if (nt > max_t || nt > T) continue;
        QsaArgs a{pos + (uint32_t) T - (uint32_t) nt, 0, MAXC, (uint32_t) nt, 1e-6f};
        const uint32_t gx = (a.pos0 + nt) / 4 / 8 + 1;
        mtl::Pipeline s0 = cx.pipeline(ld, "qsa_score"), s1 = cx.pipeline(ld, "qsa_score_t"),
                      k0 = cx.pipeline(ld, "qsa_topk2");
        const auto d0 = D(s0, {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sa), mtl::Arg::V(a)}, gx, (uint32_t) nt, 256);
        const auto d1 = D(s1, {mtl::Arg::B(qidx), mtl::Arg::B(pooled), mtl::Arg::B(dead), mtl::Arg::B(sb), mtl::Arg::V(a)}, gx, 1, 256);
        cx.run({d0}); cx.run({d1});
        bool ok = true;
        for (int t = 0; t < nt && ok; ++t) {
            const size_t nb = (a.pos0 + t + 1) / 4 + 1;
            ok = std::memcmp(sa.as<float>() + (size_t) t * MB, sb.as<float>() + (size_t) t * MB, 4 * nb) == 0;
        }
        fails += !ok;
        const auto t0 = D(k0, {mtl::Arg::B(sa), mtl::Arg::B(ia), mtl::Arg::V(a)}, (uint32_t) nt, 1, 1024);
        cx.run({t0});
        mtl::Pipeline kp = cx.pipeline(ld, "qsa_topk_part"), km = cx.pipeline(ld, "qsa_topk_merge");
        const int SPLIT = 32, SLOT = (QB + 3) / 4 + 8;
        mtl::Buffer cand = cx.alloc(4 * (size_t) nt * SPLIT * SLOT), cnt = cx.alloc(4 * (size_t) nt * SPLIT);
        std::memset(ib.ptr, 0xff, 4 * (size_t) nt * QB);
        const auto p1 = D(kp, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::V(a)}, SPLIT, (uint32_t) nt, 1024);
        auto p2 = D(km, {mtl::Arg::B(sa), mtl::Arg::B(cand), mtl::Arg::B(cnt), mtl::Arg::B(ib), mtl::Arg::V(a)}, (uint32_t) nt, 1, 1024);
        p2.barrier = true;
        cx.run({p1, p2});
        const bool oks = same(ia, ib, 4 * (size_t) nt * QB);
        fails += !oks;
        std::printf("decode  T %d: qsa_score %.3f ms -> qsa_score_t %.3f ms (%s); qsa_topk2 %.3f ms -> split %.3f ms (%s)\n", nt,
                    timeit({d0}), timeit({d1}), ok ? "BITWISE" : "DIFFER", timeit({t0}), timeit({p1, p2}), oks ? "BITWISE" : "DIFFER");
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
