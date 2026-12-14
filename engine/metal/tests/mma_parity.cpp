// metal/tests/mma_parity.cpp - the simdgroup-matrix GEMV (mma.metal): parity vs double for every dense format, each
// token of a window bitwise a one-token call, and its speed on the packs' shapes against the per-lane GEMV.
//
//   mma_parity            parity
//   mma_parity --bench    speed, 1 / 3 / 8 tokens
#include "mtl_rt.h"
#include "ref_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
struct MmaArgs { uint32_t n_in, n_out, row_bytes, x_stride, y_stride; };
struct XtoXtArgs { uint32_t n_in, x_stride; };
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: return 3;
        default: return 0;
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const bool fast = argc > 1 && std::string(argv[1]) == "--fast";
    const bool xover = argc > 1 && std::string(argv[1]) == "--crossover";
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "gemv.metal", "mma.metal"},
                               (fast || xover) ? "#define STRATA_METAL_F16 1\n" : "");
    std::printf("device %s\n", cx.device_name().c_str());
    const int MAXT = 8;
    if (xover) {
        auto x16k = [](int ty) -> int {
            switch (ty) {
                case ref::IQ4_XS: case ref::Q8_0: return 0;
                case ref::Q2_0: return 1;
                case ref::Q3_K: case ref::Q4_K: case ref::Q5_K: case ref::Q6_K: case ref::Q2_K: return 2;
                default: return -1;
            }
        };
        mtl::Pipeline pprep16 = cx.pipeline(lib, "xprep", mtl::Constants().b(25, true));
        struct Shape { const char* name; int type, n_in, n_out; };
        const std::vector<Shape> shapes = {
            {"gdn_qkv",  ref::IQ4_XS, 2048, 8192},
            {"gdn_qkv",  ref::Q4_K,   2048, 8192},
            {"gdn_qkv",  ref::Q5_K,   2048, 8192},
            {"gdn_gate", ref::IQ4_XS, 2048, 4096},
            {"gdn_gate", ref::Q5_K,   2048, 4096},
            {"gdn_out",  ref::IQ4_XS, 4096, 2048},
            {"gdn_out",  ref::Q5_K,   4096, 2048},
            {"gdn_out",  ref::Q6_K,   4096, 2048},
            {"shexp_d",  ref::Q8_0,   512,  2048},
            {"lm_head",  ref::Q6_K,   2048, 248320},
        };
        std::printf("%-8s %-6s %4s | %8s (%-4s) | %8s %8s | %8s %8s | winner\n",
                    "shape", "type", "ntok", "g16_best", "tile", "xt1_sg2", "xt1_sg4", "xt2_sg2", "xt2_sg4");
        for (const Shape& s : shapes) {
            const size_t rb = ref::row_bytes(s.type, s.n_in), mb = rb * s.n_out;
            const int copies = (int)std::max<size_t>(4, std::min<size_t>(48, (768ull << 20) / mb));
            const size_t plane = (size_t)4 * s.n_in * MAXT;
            const size_t x16_off = 4 * plane + 4 * (size_t)(s.n_in / 16) * MAXT;
            const size_t xp_bytes = x16_off + 3 * (size_t)2 * s.n_in * MAXT;
            mtl::Buffer W = cx.alloc(mb * copies), x = cx.alloc(plane), y = cx.alloc(4 * (size_t)s.n_out * MAXT),
                        xp = cx.alloc(xp_bytes), xt = cx.alloc((size_t)2 * s.n_in * MAXT);
            {
                std::vector<uint8_t> tmp(mb);
                ref::random_blocks(s.type, tmp.data(), s.n_out, s.n_in, 3, 0.02f);
                for (int c = 0; c < copies; ++c) std::memcpy(W.as<uint8_t>() + (size_t)c * mb, tmp.data(), mb);
            }
            ref::Rng r(5);
            for (int i = 0; i < s.n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
            {
                mtl::Dispatch d; d.p = &pprep16;
                const uint32_t n = s.n_in, nt = MAXT;
                d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
                d.tg[0] = 256; d.grid[0] = (s.n_in / 16 * MAXT + 255) / 256;
                cx.run({d});
            }
            const int k16 = x16k(s.type);
            const int nrep = std::max(copies, 12);
            for (int nt : {2, 3, 4, 5, 6, 7, 8}) {
                {
                    mtl::Pipeline px = cx.pipeline(lib, "x_to_xt_f16", mtl::Constants().i(4, nt));
                    XtoXtArgs xa{(uint32_t)s.n_in, (uint32_t)s.n_in};
                    mtl::Dispatch dx; dx.p = &px;
                    dx.args = {mtl::Arg::B(x), mtl::Arg::B(xt), mtl::Arg::V(xa)};
                    dx.tg[0] = 256; dx.grid[0] = (s.n_in + 255) / 256;
                    cx.run({dx});
                }
                auto make_g = [&](int L, int Rr, mtl::Pipeline& pl) {
                    const std::string gn = "gemv16_" + std::to_string(s.type) + "_" + std::to_string(L) + "_" + std::to_string(Rr) + "_4_1";
                    pl = cx.pipeline(lib, gn, mtl::Constants().i(0, nt));
                    GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
                    std::vector<mtl::Dispatch> dl;
                    const int rpt = 4 * (32 / L) * Rr;
                    for (int k = 0; k < nrep; ++k) {
                        mtl::Dispatch d; d.p = &pl;
                        d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb),
                                  mtl::Arg::B(xp, x16_off + (size_t)k16 * 2 * MAXT * s.n_in),
                                  mtl::Arg::B(xp, plane * 4), mtl::Arg::B(y), mtl::Arg::V(ga)};
                        d.grid[0] = (s.n_out + rpt - 1) / rpt; d.tg[0] = 128;
                        dl.push_back(d);
                    }
                    return dl;
                };
                auto make_x = [&](const char* pfx, int sg, bool is_2r, mtl::Pipeline& pm) {
                    pm = cx.pipeline(lib, std::string(pfx) + "_" + std::to_string(s.type) + "_" + std::to_string(sg), mtl::Constants().i(4, nt));
                    MmaArgs ma{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
                    std::vector<mtl::Dispatch> dm;
                    const int rpt = (is_2r ? 16 : 8) * sg;
                    for (int k = 0; k < nrep; ++k) {
                        mtl::Dispatch d; d.p = &pm;
                        d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb), mtl::Arg::B(xt), mtl::Arg::B(y), mtl::Arg::V(ma)};
                        d.grid[0] = (s.n_out + rpt - 1) / rpt; d.tg[0] = 32 * sg;
                        dm.push_back(d);
                    }
                    return dm;
                };
                // Find best g16 tile quickly
                const std::vector<std::pair<int,int>> tiles = {{1,1},{2,1},{4,2},{8,2},{16,1}};
                double best_g_q = 1e9; int bL = 8, bR = 2;
                for (auto [L, Rr] : tiles) {
                    mtl::Pipeline pl; auto dl = make_g(L, Rr, pl);
                    cx.warm(dl, 0.03);
                    double tv = cx.run(dl) / dl.size();
                    if (tv < best_g_q) { best_g_q = tv; bL = L; bR = Rr; }
                }
                // Interleaved 5-round A/B comparison across {g16_best, xt1_2, xt1_4, xt2_2, xt2_4}
                mtl::Pipeline pg, px12, px14, px22, px24;
                auto dg = make_g(bL, bR, pg);
                auto dx12 = make_x("gemv_mma16_xt1", 2, false, px12);
                auto dx14 = make_x("gemv_mma16_xt1", 4, false, px14);
                auto dx22 = make_x("gemv_mma16_xt2", 2, true, px22);
                auto dx24 = make_x("gemv_mma16_xt2", 4, true, px24);
                std::vector<double> vg, v12, v14, v22, v24;
                cx.warm(dg, 0.03); cx.warm(dx14, 0.03);
                for (int r0 = 0; r0 < 5; ++r0) {
                    vg.push_back(cx.run(dg) / dg.size());
                    v12.push_back(cx.run(dx12) / dx12.size());
                    v14.push_back(cx.run(dx14) / dx14.size());
                    v22.push_back(cx.run(dx22) / dx22.size());
                    v24.push_back(cx.run(dx24) / dx24.size());
                }
                const double tg = median(vg), t12 = median(v12), t14 = median(v14), t22 = median(v22), t24 = median(v24);
                const double best = std::min({tg, t12, t14, t22, t24});
                const char* w = best == tg ? "g16" : (best == t12 ? "xt1_2" : (best == t14 ? "xt1_4" : (best == t22 ? "xt2_2" : "xt2_4")));
                char tb[16]; std::snprintf(tb, sizeof(tb), "L%dR%d", bL, bR);
                std::printf("%-8s %-6s %4d | %8.2f (%-4s) | %8.2f %8.2f | %8.2f %8.2f | %-5s %5.1f GB/s (%.2fx vs g16)\n",
                            s.name, ref::type_name(s.type), nt, tg * 1e6, tb, t12 * 1e6, t14 * 1e6, t22 * 1e6, t24 * 1e6,
                            w, mb / best / 1e9, tg / best);
            }
            cx.free(W); cx.free(x); cx.free(y); cx.free(xp); cx.free(xt);
        }
        return 0;
    }
    if (fast) {
        // Parity + benchmark for gemv_mma16 / gemv_mma32 / gemv_mma16k vs gemv16 on q4_lite dense shapes
        int fails = 0;
        const std::vector<int> ftypes = {ref::F32, ref::BF16, ref::Q8_0, ref::IQ4_XS, ref::Q4_K, ref::Q5_K, ref::Q6_K};
        for (int t : ftypes) {
            const int n_in = 2048, n_out = 100;
            const size_t rb = ref::row_bytes(t, n_in);
            mtl::Buffer W = cx.alloc(rb * n_out), x = cx.alloc(4 * n_in * MAXT), y = cx.alloc(4 * n_out * MAXT),
                        y1 = cx.alloc(4 * n_out * MAXT), xt = cx.alloc(2 * n_in * MAXT);
            ref::random_blocks(t, W.as<uint8_t>(), n_out, n_in, 41 + t, 0.02f);
            ref::Rng r(9);
            for (int i = 0; i < n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
            std::vector<float> wf((size_t)n_in * n_out);
            ref::dequant(t, W.ptr, wf.data(), wf.size());
            std::vector<const char*> kinds = {"gemv_mma32", "gemv_mma16", "gemv_mma16k", "gemv_mma32_2r", "gemv_mma16_2r"};
            if (t == ref::Q8_0 || t == ref::IQ4_XS || t == ref::Q4_K || t == ref::Q5_K || t == ref::Q6_K) {
                kinds.push_back("gemv_mma16_xt1");
                kinds.push_back("gemv_mma16_xt2");
            }
            for (const char* kind : kinds) {
                const bool is_sk = std::string(kind) == "gemv_mma16k";
                const bool is_xt = std::string(kind).find("_xt") != std::string::npos;
                const bool is_2r = std::string(kind).find("_2r") != std::string::npos ||
                                   std::string(kind) == "gemv_mma16_xt2";
                const bool is_f16 = std::string(kind).find("32") == std::string::npos;
                const int sg = is_2r ? 2 : 4;
                const double tol = is_f16 ? 2e-3 : 1e-5;
                for (int nt : {1, 3, 8}) {
                    if (is_xt) {
                        mtl::Pipeline px = cx.pipeline(lib, "x_to_xt_f16", mtl::Constants().i(4, nt));
                        XtoXtArgs xa{(uint32_t)n_in, (uint32_t)n_in};
                        mtl::Dispatch dx; dx.p = &px;
                        dx.args = {mtl::Arg::B(x), mtl::Arg::B(xt), mtl::Arg::V(xa)};
                        dx.tg[0] = 256; dx.grid[0] = (n_in + 255) / 256;
                        cx.run({dx});
                    }
                    const std::string kn = std::string(kind) + "_" + std::to_string(t) + "_" + std::to_string(sg);
                    mtl::Pipeline p = cx.pipeline(lib, kn, mtl::Constants().i(4, nt));
                    MmaArgs a{(uint32_t)n_in, (uint32_t)n_out, (uint32_t)rb, (uint32_t)n_in, (uint32_t)n_out};
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(is_xt ? xt : x), mtl::Arg::B(y), mtl::Arg::V(a)};
                    const int rpt = is_sk ? 8 : (is_2r ? 16 * sg : 8 * sg);
                    d.grid[0] = (n_out + rpt - 1) / rpt;
                    d.tg[0] = 32 * sg;
                    cx.run({d});
                    double se = 0, sr = 0;
                    for (int tt = 0; tt < nt; ++tt)
                        for (int o = 0; o < n_out; ++o) {
                            double rv = 0;
                            for (int k = 0; k < n_in; ++k) rv += (double)wf[(size_t)o * n_in + k] * x.as<float>()[tt * n_in + k];
                            const double e = y.as<float>()[tt * n_out + o] - rv;
                            se += e * e;
                            sr += rv * rv;
                        }
                    int notex = 0;
                    if (nt > 1) {
                        mtl::Pipeline p1 = cx.pipeline(lib, kn, mtl::Constants().i(4, 1));
                        mtl::Pipeline px1 = cx.pipeline(lib, "x_to_xt_f16", mtl::Constants().i(4, 1));
                        for (int tt = 0; tt < nt; ++tt) {
                            if (is_xt) {
                                XtoXtArgs xa{(uint32_t)n_in, (uint32_t)n_in};
                                mtl::Dispatch dx; dx.p = &px1;
                                dx.args = {mtl::Arg::B(x, 4 * (size_t)tt * n_in), mtl::Arg::B(xt), mtl::Arg::V(xa)};
                                dx.tg[0] = 256; dx.grid[0] = (n_in + 255) / 256;
                                cx.run({dx});
                            }
                            mtl::Dispatch d1 = d;
                            d1.p = &p1;
                            d1.args = {mtl::Arg::B(W), is_xt ? mtl::Arg::B(xt) : mtl::Arg::B(x, 4 * (size_t)tt * n_in), mtl::Arg::B(y1), mtl::Arg::V(a)};
                            cx.run({d1});
                            notex += std::memcmp(y1.ptr, y.as<float>() + tt * n_out, 4 * n_out) != 0;
                        }
                    }
                    const double rel = std::sqrt(se / sr);
                    const bool ok = rel < tol && notex == 0;
                    fails += !ok;
                    std::printf("%-14s %-7s ntok %d: rel L2 %.2e, win==1: %s  %s\n",
                                kind, ref::type_name(t), nt, rel, nt == 1 ? "-" : notex ? "NO" : "bitwise", ok ? "PASS" : "FAIL");
                }
            }
            cx.free(W); cx.free(x); cx.free(y); cx.free(y1); cx.free(xt);
        }
        std::printf("PARITY: %s\n\n", fails ? "SOME FAILED" : "ALL PASS");
        if (fails) return 1;

        auto x16k = [](int ty) -> int {
            switch (ty) {
                case ref::IQ4_XS: case ref::Q8_0: return 0;
                case ref::Q2_0: return 1;
                case ref::Q3_K: case ref::Q4_K: case ref::Q5_K: case ref::Q6_K: case ref::Q2_K: return 2;
                default: return -1;
            }
        };
        mtl::Pipeline pprep16 = cx.pipeline(lib, "xprep", mtl::Constants().b(25, true));
        struct Shape { const char* name; int type, n_in, n_out; };
        const std::vector<Shape> shapes = {
            {"gdn_qkv", ref::IQ4_XS, 2048, 8192},
            {"gdn_qkv", ref::Q4_K,   2048, 8192},
            {"gdn_qkv", ref::Q5_K,   2048, 8192},
            {"gdn_out", ref::IQ4_XS, 4096, 2048},
            {"gdn_out", ref::Q5_K,   4096, 2048},
            {"gdn_out", ref::Q6_K,   4096, 2048},
            {"shexp_g", ref::Q8_0,   2048, 512},
            {"shexp_d", ref::Q8_0,   512,  2048},
            {"router",  ref::F32,    2048, 256},
            {"lm_head", ref::Q6_K,   2048, 248320},
        };
        std::printf("%-8s %-6s %4s | %8s %8s %8s %8s %8s | best GB/s\n",
                    "shape", "type", "ntok", "g16_best", "mma16", "mma2r", "xt1r", "xt2r");
        for (const Shape& s : shapes) {
            const size_t rb = ref::row_bytes(s.type, s.n_in), mb = rb * s.n_out;
            const int copies = (int)std::max<size_t>(4, std::min<size_t>(64, (1ull << 30) / mb));
            const size_t plane = (size_t)4 * s.n_in * MAXT;
            const size_t x16_off = 4 * plane + 4 * (size_t)(s.n_in / 16) * MAXT;
            const size_t xp_bytes = x16_off + 3 * (size_t)2 * s.n_in * MAXT;
            mtl::Buffer W = cx.alloc(mb * copies), x = cx.alloc(plane), y = cx.alloc(4 * (size_t)s.n_out * MAXT),
                        xp = cx.alloc(xp_bytes), xt = cx.alloc((size_t)2 * s.n_in * MAXT);
            {
                std::vector<uint8_t> tmp(mb);
                ref::random_blocks(s.type, tmp.data(), s.n_out, s.n_in, 3, 0.02f);
                for (int c = 0; c < copies; ++c) std::memcpy(W.as<uint8_t>() + (size_t)c * mb, tmp.data(), mb);
            }
            ref::Rng r(5);
            for (int i = 0; i < s.n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
            {
                mtl::Dispatch d;
                d.p = &pprep16;
                const uint32_t n = s.n_in, nt = MAXT;
                d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
                d.tg[0] = 256; d.grid[0] = (s.n_in / 16 * MAXT + 255) / 256;
                cx.run({d});
            }
            auto time = [&](std::vector<mtl::Dispatch>& ds) {
                cx.warm(ds, 0.06);
                std::vector<double> tv;
                for (int i = 0; i < 5; ++i) tv.push_back(cx.run(ds) / ds.size());
                return median(tv);
            };
            const int k16 = x16k(s.type);
            const int Ldef = s.n_out <= 640 ? 32 : 16, S = 4, K = 1;
            const int nrep = std::max(copies, 16);
            for (int nt : {2, 4, 8}) {
                auto run_g = [&](int L, int Rr) {
                    const std::string gn = std::string(k16 >= 0 ? "gemv16_" : "gemv_") + std::to_string(s.type) + "_" +
                                           std::to_string(L) + "_" + std::to_string(Rr) + "_" + std::to_string(S) + "_" + std::to_string(K);
                    mtl::Pipeline pl = cx.pipeline(lib, gn, mtl::Constants().i(0, nt));
                    GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
                    std::vector<mtl::Dispatch> dl;
                    for (int k = 0; k < nrep; ++k) {
                        mtl::Dispatch d; d.p = &pl;
                        d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb),
                                  k16 >= 0 ? mtl::Arg::B(xp, x16_off + (size_t)k16 * 2 * MAXT * s.n_in)
                                           : mtl::Arg::B(xp, plane * xkind(s.type)),
                                  mtl::Arg::B(xp, plane * 4), mtl::Arg::B(y), mtl::Arg::V(ga)};
                        const int rpt = (S / K) * (32 / L) * Rr;
                        d.grid[0] = (s.n_out + rpt - 1) / rpt; d.tg[0] = S * 32;
                        dl.push_back(d);
                    }
                    return time(dl);
                };
                const double t_gdef = run_g(Ldef, 1);
                double t_gbest = t_gdef; int bL = Ldef, bR = 1;
                for (auto [L, Rr] : std::vector<std::pair<int,int>>{{1,1},{2,1},{4,1},{8,1},{16,1},{32,1},{2,2},{4,2},{8,2}}) {
                    const double tg = run_g(L, Rr);
                    if (tg < t_gbest) { t_gbest = tg; bL = L; bR = Rr; }
                }
                auto bench_mma = [&](const char* pfx, std::initializer_list<int> sgs, bool is_sk, bool is_2r, bool is_xt, int& best_sg) {
                    if (is_xt) {
                        mtl::Pipeline px = cx.pipeline(lib, "x_to_xt_f16", mtl::Constants().i(4, nt));
                        XtoXtArgs xa{(uint32_t)s.n_in, (uint32_t)s.n_in};
                        mtl::Dispatch dx; dx.p = &px;
                        dx.args = {mtl::Arg::B(x), mtl::Arg::B(xt), mtl::Arg::V(xa)};
                        dx.tg[0] = 256; dx.grid[0] = (s.n_in + 255) / 256;
                        cx.run({dx});
                    }
                    double best = 1e9;
                    for (int sg : sgs) {
                        mtl::Pipeline pm = cx.pipeline(lib, std::string(pfx) + "_" + std::to_string(s.type) + "_" + std::to_string(sg),
                                                       mtl::Constants().i(4, nt));
                        MmaArgs ma{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
                        std::vector<mtl::Dispatch> dm;
                        const int rpt = is_sk ? 8 : (is_2r ? 16 * sg : 8 * sg);
                        for (int k = 0; k < nrep; ++k) {
                            mtl::Dispatch d; d.p = &pm;
                            d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb), mtl::Arg::B(is_xt ? xt : x), mtl::Arg::B(y), mtl::Arg::V(ma)};
                            d.grid[0] = (s.n_out + rpt - 1) / rpt;
                            d.tg[0] = 32 * sg;
                            dm.push_back(d);
                        }
                        const double tm = time(dm);
                        if (tm < best) { best = tm; best_sg = sg; }
                    }
                    return best;
                };
                int sg16 = 0, sg2r = 0, sgxt1 = 0, sgxt2 = 0;
                const double t_m16 = bench_mma("gemv_mma16", {2, 4}, false, false, false, sg16);
                const double t_m2r = bench_mma("gemv_mma16_2r", {2, 4}, false, true, false, sg2r);
                const bool has_xt = (s.type == ref::Q8_0 || s.type == ref::IQ4_XS || s.type == ref::Q4_K || s.type == ref::Q5_K || s.type == ref::Q6_K);
                const double t_xt1 = has_xt ? bench_mma("gemv_mma16_xt1", {2, 4}, false, false, true, sgxt1) : 1e9;
                const double t_xt2 = has_xt ? bench_mma("gemv_mma16_xt2", {2, 4}, false, true, true, sgxt2) : 1e9;
                const double best_all = std::min({t_gbest, t_m16, t_m2r, t_xt1, t_xt2});
                const char* who = best_all == t_gbest ? "g16" : (best_all == t_xt2 ? "xt2" : (best_all == t_xt1 ? "xt1" : (best_all == t_m2r ? "m2r" : "m16")));
                std::printf("%-8s %-6s %4d | %8.2f %8.2f %8.2f %8.2f %8.2f | %s %5.1f GB/s (L%dR%d x1=%d x2=%d)\n",
                            s.name, ref::type_name(s.type), nt,
                            t_gbest * 1e6, t_m16 * 1e6, t_m2r * 1e6,
                            has_xt ? t_xt1 * 1e6 : 0.0, has_xt ? t_xt2 * 1e6 : 0.0,
                            who, mb / best_all / 1e9, bL, bR, sgxt1, sgxt2);
            }
            cx.free(W); cx.free(x); cx.free(y); cx.free(xp); cx.free(xt);
        }
        return 0;
    }
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep");
    const std::vector<int> types = {ref::BF16, ref::Q8_0, ref::Q4_0, ref::Q5_0, ref::IQ4_NL, ref::IQ4_XS, ref::Q2_0,
                                    ref::IQ3_S, ref::Q3_K, ref::Q4_K, ref::Q5_K, ref::Q6_K};
    if (!bench) {
        int fails = 0;
        for (int t : types)
            for (int n_in : {2560, 640, 6144}) {
                if (n_in % ref::block_elems(t) || (n_in == 640 && ref::block_elems(t) == 256)) continue;
                const int n_out = 100;
                const size_t rb = ref::row_bytes(t, n_in);
                mtl::Buffer W = cx.alloc(rb * n_out), x = cx.alloc(4 * n_in * MAXT), y = cx.alloc(4 * n_out * MAXT),
                            y1 = cx.alloc(4 * n_out * MAXT);
                ref::random_blocks(t, W.as<uint8_t>(), n_out, n_in, 41 + t, 0.02f);
                ref::Rng r(9);
                for (int i = 0; i < n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
                std::vector<float> wf((size_t)n_in * n_out);
                ref::dequant(t, W.ptr, wf.data(), wf.size());
                for (int nt : {1, 3, 8}) {
                    mtl::Pipeline p = cx.pipeline(lib, "gemv_mma_" + std::to_string(t) + "_2", mtl::Constants().i(4, nt));
                    MmaArgs a{(uint32_t)n_in, (uint32_t)n_out, (uint32_t)rb, (uint32_t)n_in, (uint32_t)n_out};
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(W), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::V(a)};
                    d.grid[0] = (n_out + 15) / 16;
                    d.tg[0] = 64;
                    cx.run({d});
                    double se = 0, sr = 0;
                    for (int tt = 0; tt < nt; ++tt)
                        for (int o = 0; o < n_out; ++o) {
                            double ref = 0;
                            for (int k = 0; k < n_in; ++k) ref += (double)wf[(size_t)o * n_in + k] * x.as<float>()[tt * n_in + k];
                            const double e = y.as<float>()[tt * n_out + o] - ref;
                            se += e * e;
                            sr += ref * ref;
                        }
                    // the window property: token tt's column vs a one-token call on x shifted to row 0
                    int notex = 0;
                    if (nt > 1) {
                        mtl::Pipeline p1 = cx.pipeline(lib, "gemv_mma_" + std::to_string(t) + "_2", mtl::Constants().i(4, 1));
                        for (int tt = 0; tt < nt; ++tt) {
                            mtl::Dispatch d1 = d;
                            d1.p = &p1;
                            d1.args = {mtl::Arg::B(W), mtl::Arg::B(x, 4 * (size_t)tt * n_in), mtl::Arg::B(y1), mtl::Arg::V(a)};
                            // rows past the window come from the following tokens' memory: padding only
                            cx.run({d1});
                            notex += std::memcmp(y1.ptr, y.as<float>() + tt * n_out, 4 * n_out) != 0;
                        }
                    }
                    const double rel = std::sqrt(se / sr);
                    const bool ok = rel < 1e-5 && notex == 0;
                    fails += !ok;
                    std::printf("mma parity %-7s n_in %5d ntok %d: rel L2 %.2e, window == one token: %s  %s\n",
                                ref::type_name(t), n_in, nt, rel, nt == 1 ? "-" : notex ? "NO" : "bitwise", ok ? "PASS" : "FAIL");
                }
                cx.free(W);
                cx.free(x);
                cx.free(y);
                cx.free(y1);
            }
        std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
        return fails ? 1 : 0;
    }
    struct Shape { const char* name; int type, n_in, n_out; };
    const std::vector<Shape> shapes = {{"gdn qkv", ref::IQ4_XS, 2560, 10240}, {"gdn qkv", ref::Q3_K, 2560, 10240},
                                       {"gdn qkv", ref::Q4_K, 2560, 10240},   {"gdn qkv", ref::Q6_K, 2560, 10240},
                                       {"gdn out", ref::Q5_K, 6144, 2560},    {"qsa q", ref::Q2_0, 2560, 12288},
                                       {"router", ref::BF16, 2560, 512},      {"lm head", ref::Q5_K, 2560, 248320}};
    std::printf("%-9s %-7s %5s | %9s %9s | %s\n", "shape", "type", "ntok", "lane us", "mma us", "mma GB/s (best SG)");
    for (const Shape& s : shapes) {
        const size_t rb = ref::row_bytes(s.type, s.n_in), mb = rb * s.n_out;
        const int copies = (int)std::max<size_t>(4, std::min<size_t>(64, (1ull << 30) / mb));
        mtl::Buffer W = cx.alloc(mb * copies), x = cx.alloc(4 * s.n_in * MAXT), y = cx.alloc(4 * (size_t)s.n_out * MAXT),
                    xp = cx.alloc(4 * (4 * s.n_in * MAXT + s.n_in / 16 * MAXT));
        {
            std::vector<uint8_t> tmp(mb);
            ref::random_blocks(s.type, tmp.data(), s.n_out, s.n_in, 3, 0.02f);
            for (int c = 0; c < copies; ++c) std::memcpy(W.as<uint8_t>() + (size_t)c * mb, tmp.data(), mb);
        }
        ref::Rng r(5);
        for (int i = 0; i < s.n_in * MAXT; ++i) x.as<float>()[i] = r.sym();
        {
            mtl::Dispatch d;
            d.p = &pprep;
            const uint32_t n = s.n_in, nt = MAXT;
            d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(nt)};
            d.tg[0] = 256;
            d.grid[0] = (s.n_in / 16 * MAXT + 255) / 256;
            cx.run({d});
        }
        const size_t plane = (size_t)4 * s.n_in * MAXT;
        for (int nt : {1, 3, 8}) {
            auto time = [&](std::vector<mtl::Dispatch>& ds) {
                cx.warm(ds, 0.1);
                std::vector<double> t;
                for (int i = 0; i < 5; ++i) t.push_back(cx.run(ds) / ds.size());
                return median(t);
            };
            // the per-lane GEMV with its usual tile
            const int L = s.n_in >= 6144 ? 32 : (s.n_out <= 640 || s.type == ref::Q2_0 || s.type == ref::BF16) ? 32 : 16;
            const int S = s.n_in >= 6144 ? 8 : 4, K = s.n_in >= 6144 ? 2 : 1;
            mtl::Pipeline pl = cx.pipeline(lib, "gemv_" + std::to_string(s.type) + "_" + std::to_string(L) + "_1_" +
                                                    std::to_string(S) + "_" + std::to_string(K), mtl::Constants().i(0, nt));
            GemvArgs ga{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)nt, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
            std::vector<mtl::Dispatch> dl;
            for (int k = 0; k < std::max(copies, 16); ++k) {
                mtl::Dispatch d;
                d.p = &pl;
                d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb), mtl::Arg::B(xp, plane * xkind(s.type)),
                          mtl::Arg::B(xp, plane * 4), mtl::Arg::B(y), mtl::Arg::V(ga)};
                const int rpt = (S / K) * (32 / L);
                d.grid[0] = (s.n_out + rpt - 1) / rpt;
                d.tg[0] = S * 32;
                dl.push_back(d);
            }
            const double tl = time(dl);
            double best = 1e9;
            int bsg = 0;
            for (int sgn : {1, 2, 4}) {
                mtl::Pipeline pm = cx.pipeline(lib, "gemv_mma_" + std::to_string(s.type) + "_" + std::to_string(sgn),
                                               mtl::Constants().i(4, nt));
                MmaArgs ma{(uint32_t)s.n_in, (uint32_t)s.n_out, (uint32_t)rb, (uint32_t)s.n_in, (uint32_t)s.n_out};
                std::vector<mtl::Dispatch> dm;
                for (int k = 0; k < std::max(copies, 16); ++k) {
                    mtl::Dispatch d;
                    d.p = &pm;
                    d.args = {mtl::Arg::B(W, (size_t)(k % copies) * mb), mtl::Arg::B(x), mtl::Arg::B(y), mtl::Arg::V(ma)};
                    d.grid[0] = (s.n_out + 8 * sgn - 1) / (8 * sgn);
                    d.tg[0] = 32 * sgn;
                    dm.push_back(d);
                }
                const double tm = time(dm);
                if (tm < best) { best = tm; bsg = sgn; }
            }
            std::printf("%-9s %-7s %5d | %9.2f %9.2f | %6.1f (SG %d)  lane %6.1f GB/s\n", s.name, ref::type_name(s.type), nt,
                        tl * 1e6, best * 1e6, mb / best / 1e9, bsg, mb / tl / 1e9);
        }
        cx.free(W);
        cx.free(x);
        cx.free(y);
        cx.free(xp);
    }
    return 0;
}
