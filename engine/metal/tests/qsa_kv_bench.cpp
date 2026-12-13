// Short Metal parity by default. --long runs the actual QSA selectors and replays
// their output on one layer of MFlashKV, with synthetic inputs and no model.
#include "coop_probe.h"
#include "engine/mflash_kv.h"
#include "engine/msl_libs.h"
#include "mtl_rt.h"
#include "ref_quant.h"
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace {
using namespace strata_metal::geo;
using strata::metal_engine::MFlashKv;
using mtl::Arg;
constexpr int batch = 64;
struct Args { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
void check(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

struct Selectors {
    mtl::Context cx;
    mtl::Pipeline score, original, parallel;

    Selectors() {
        auto compile = [&](const strata_metal::MslLib& lib) { return cx.compile(lib.files, lib.prelude); };
        int pg = compile(strata_metal::lib_prompt_qsa(false, true, true));
        int dec = compile(strata_metal::lib_qsa(false, true, true));
        score = cx.pipeline(pg, "qsa_score_mm");
        original = cx.pipeline(pg, "qsa_topk");
        parallel = cx.pipeline(dec, "qsa_topk2");
    }

    std::vector<int32_t> trace(int cells, int rows, bool ties) {
        const int stride = cells / 4 + 2;
        auto pooled = cx.alloc(2ull * stride * ID), q = cx.alloc(2ull * batch * IQR);
        auto dead = cx.alloc(4 * ID), scores = cx.alloc(4ull * batch * stride);
        auto ids = cx.alloc(4ull * batch * BUD), alt = cx.alloc(4ull * batch * BUD);
        std::vector<int32_t> result((size_t) rows * BUD, -1);
        ref::Rng rng(711);
        for (int i = 0; i < stride * ID; ++i) pooled.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym());
        std::memset(dead.ptr, 0, dead.bytes);
        float topics[4][IQR];
        for (auto& topic : topics) for (float& f : topic) f = rng.sym();
        std::vector<double> ms[2];
        uint64_t selected = 0;
        for (int start = 0; start < rows; start += batch) {
            const int pos = cells - rows + start;
            Args a{(uint32_t) pos, 0, (uint32_t) cells, batch, 1e-6f};
            for (int t = 0; t < batch; ++t) {
                // A recurring topic every 8 rows, with an independent query every fourth row.
                for (int i = 0; i < IQR; ++i) {
                    float x = rng.sym();
                    if (t % 4) x = 0.8f * topics[(t / 8) % 4][i] + 0.6f * x;
                    q.as<uint16_t>()[t * IQR + i] = ref::f32_to_f16(x);
                }
            }
            if (ties) std::memset(scores.ptr, 0, scores.bytes);
            else {
                mtl::Dispatch d;
                d.p = &score;
                d.args = {Arg::B(q), Arg::B(pooled), Arg::B(dead), Arg::B(scores), Arg::V(a)};
                d.grid[0] = ((pos + batch) / 4 + 1 + 63) / 64;
                d.grid[1] = batch / 16;
                d.tg[0] = 128;
                cx.run({d});
            }
            std::memset(ids.ptr, 0xff, ids.bytes);
            std::memset(alt.ptr, 0xfe, alt.bytes);
            for (int rep = 0; rep < 2; ++rep) {
                const bool v2 = (rep + start / batch) % 2;
                mtl::Dispatch d;
                d.p = v2 ? &parallel : &original;
                d.args = {Arg::B(scores), Arg::B(v2 ? alt : ids), Arg::V(a)};
                d.grid[0] = batch;
                d.tg[0] = 1024;
                ms[v2].push_back(cx.run({d}) * 1e3);
            }
            for (int t = 0; t < batch; ++t) {
                int width = std::min(BUD, pos + t + 1);
                auto* row = ids.as<int32_t>() + t * BUD;
                auto* other = alt.as<int32_t>() + t * BUD;
                for (int j = 0; j < width; ++j) {
                    check(row[j] == other[j], "QSA selector mismatch");
                    check(row[j] >= 0 && row[j] <= pos + t && (!j || row[j] > row[j-1]), "invalid QSA row");
                    if (ties || width < BUD) check(row[j] == j, "tie order or identity");
                }
                selected += width;
                std::copy_n(row, width, result.data() + (size_t) (start + t) * BUD);
            }
        }
        auto median = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            return 0.5 * (v[v.size()/2] + v[(v.size()-1)/2]);
        };
        std::printf("{\"cells\":%d,\"rows\":%d,\"ties\":%d,\"matched_ids\":%llu,\"batch\":%d,"
                    "\"topk_ms\":%.6f,\"topk2_ms\":%.6f}\n", cells, rows, (int) ties,
                    (unsigned long long) selected, batch, median(ms[0]), median(ms[1]));
        return result;
    }
};

// Deterministic per-cell and per-component payload. Check each byte on every lookup.
void replay(const char* policy, int cells, const std::vector<int32_t>& logical) {
    constexpr int hot = 112 * 1024, prompt = 1024, decode = 256;
    const int width[] = {QKV * QD / 2, QKV * QD / 2, 2 * QKV * 8, 2 * QKV * 8};
    MFlashKv kv;
    setenv("STRATA_METAL_KV_POLICY", policy, 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    std::string err;
    if (!kv.init(1, cells, hot, width[0], width[1], width[2], "", err)) throw std::runtime_error(err);
    std::vector<uint32_t> data[4];
    for (int i = 0; i < 4; ++i) data[i].resize((size_t) hot * width[i] / 4);
    kv.bind_layer(0, data[0].data(), data[1].data(), data[2].data(), data[3].data());
    auto row = [&](int c, int s, bool fill) {
        check(s >= 0 && s < hot, "invalid hot slot");
        for (int i = 0; i < 4; ++i) {
            const uint32_t value = (uint32_t) c * 4 + i + 1;
            auto* words = data[i].data() + (size_t) s * (width[i] / 4);
            if (fill) std::fill_n(words, width[i] / 4, value);
            else for (int j = 0; j < width[i] / 4; ++j) check(words[j] == value, "cold KV mismatch");
        }
    };
    auto write = [&](int pos, int count) {
        int32_t map[prompt];
        kv.prepare_write(0, pos, count, map);
        for (int t = 0; t < count; ++t) row(pos + t, map[t], true);
    };
    const int first = cells - prompt - decode;
    for (int pos = 0; pos < first; pos += prompt) write(pos, std::min(prompt, first - pos));
    // PromptGemm flushes dirty blocks at the end of each prompt chunk.
    kv.flush_all();
    auto ids = logical;
    for (int phase = 0; phase < 2; ++phase) {
        auto before = kv.stats();
        const int start = phase ? prompt : 0, end = phase ? prompt + decode : prompt;
        if (!phase) write(first, prompt);
        int slices = 0;
        for (int t = start; t < end; ) {
            const int n = phase ? 8 : kv.plan_prefill_slice(first, t, end, ids.data(), BUD);
            if (phase) write(first + t, n);
            kv.resolve_qids(0, n, first + t, ids.data() + (size_t) t * BUD, BUD, false, !phase);
            for (int j = t * BUD; j < (t + n) * BUD; ++j) row(logical[j], ids[j], false);
            t += n;
            ++slices;
        }
        if (!phase) kv.flush_all();
        check(!kv.failed(), "KV I/O error");
        auto after = kv.stats();
        const char* gap = std::getenv("STRATA_METAL_KV_READ_GAP");
        std::printf("{\"cells\":%d,\"hot\":%d,\"policy\":\"%s\",\"phase\":\"%s\",\"slices\":%d,"
                    "\"block\":%llu,\"gap\":\"%s\",\"read_runs\":%llu,\"checked\":%d,\"misses\":%llu,\"read_bytes\":%llu,\"write_bytes\":%llu,\"resolve_ms\":%.3f}\n",
                    cells, hot, policy, phase ? "decode8" : "prefill", slices, (unsigned long long) after.disk_block, gap ? gap : "4",
                    (unsigned long long) (after.read_runs - before.read_runs), (end-start)*BUD,
                    (unsigned long long) (after.misses - before.misses),
                    (unsigned long long) (after.read_bytes - before.read_bytes),
                    (unsigned long long) (after.write_bytes - before.write_bytes), after.resolve_ms - before.resolve_ms);
    }
}

// End-to-end 1-layer Metal GPU (qsa_score_mm + qsa_topk2 + qsa_flash) + MFlashKV 3-stage pipeline benchmark & bit-exact parity.
void bench_pipe(mtl::Context& cx, int cells, bool reverse) {
    constexpr int hot = 112 * 1024, T = 1024;
    const size_t k_row_b = QKV * QD / 2, v_row_b = QKV * QD / 2, sc_row_b = 2 * QKV * 8;
    const bool k4 = coop_k4(cx);
    auto compile = [&](const strata_metal::MslLib& lib) { return cx.compile(lib.files, lib.prelude); };
    const int pg = compile(strata_metal::lib_prompt_qsa(false, true, true));
    const int dec = compile(strata_metal::lib_qsa(false, true, true));
    const mtl::Pipeline p_qf16 = cx.pipeline(pg, "qsa_q_f16");
    const mtl::Pipeline p_score = cx.pipeline(pg, "qsa_score_mm");
    const mtl::Pipeline p_topk2 = cx.pipeline(dec, "qsa_topk2");
    const mtl::Pipeline p_flash = cx.pipeline(pg, "qsa_flash", mtl::Constants().b(7, k4));

    const int stride = cells / 4 + 2;
    const int pos0 = cells - T;
    auto pooled = cx.alloc(2ull * stride * ID);
    auto dead = cx.alloc(4ull * ID);
    auto qidx = cx.alloc(4ull * T * IQR);
    auto qcur = cx.alloc(4ull * T * QOUT);
    auto qcurh = cx.alloc(2ull * T * QOUT);
    auto qfull = cx.alloc(4ull * T * QFULL);
    auto scores = cx.alloc(4ull * T * stride);
    auto qids = cx.alloc(4ull * T * BUD);
    auto xqh = cx.alloc(2ull * T * QOUT);
    auto kq = cx.alloc((size_t) hot * k_row_b);
    auto vq = cx.alloc((size_t) hot * v_row_b);
    auto ksc = cx.alloc((size_t) hot * sc_row_b);
    auto vsc = cx.alloc((size_t) hot * sc_row_b);

    ref::Rng rng(1337 + cells);
    for (int i = 0; i < stride * ID; ++i) pooled.as<uint16_t>()[i] = ref::f32_to_f16(rng.sym());
    std::memset(dead.ptr, 0, dead.bytes);
    float topics[8][IQR];
    for (auto& tp : topics) for (float& f : tp) f = rng.sym();
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < IQR; ++i) {
            float x = rng.sym();
            if (t % 3) x = 0.75f * topics[(t / 16) % 8][i] + 0.65f * x;
            qidx.as<float>()[t * IQR + i] = x;
        }
        for (int i = 0; i < QOUT; ++i) qcur.as<float>()[t * QOUT + i] = 0.25f * rng.sym();
        for (int i = 0; i < QFULL; ++i) qfull.as<float>()[t * QFULL + i] = 0.25f * rng.sym();
    }

    struct Cfg { int packed; int gap; int pipe; };
    std::vector<Cfg> cfgs = {
        {0, 4, 0},
        {0, 4, 256},
        {1, 6, 0},
        {1, 6, 128},
        {1, 6, 256},
        {1, 6, 512},
    };
    if (reverse) std::reverse(cfgs.begin(), cfgs.end());
    std::vector<uint16_t> ref_xqh;

    auto push_d = [](std::vector<mtl::Dispatch>& sds, const mtl::Pipeline* pp, std::vector<mtl::Arg> a,
                     uint32_t gx, uint32_t gy, uint32_t tg) {
        mtl::Dispatch d;
        d.p = pp; d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = 1; d.tg[0] = tg;
        d.barrier = true;
        sds.push_back(std::move(d));
    };

    for (const auto& c : cfgs) {
        setenv("STRATA_METAL_KV_POLICY", "clock", 1);
        setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
        setenv("STRATA_METAL_KV_PACKED", c.packed ? "1" : "0", 1);
        setenv("STRATA_METAL_KV_READ_GAP", std::to_string(c.gap).c_str(), 1);
        setenv("STRATA_METAL_KV_PIPE", std::to_string(c.pipe).c_str(), 1);
        MFlashKv kv;
        std::string err;
        check(kv.init(1, cells, hot, k_row_b, v_row_b, sc_row_b, "", err), err.c_str());
        kv.bind_layer(0, kq.ptr, vq.ptr, ksc.ptr, vsc.ptr);

        // Deterministic synthetic K/V payload for all `cells` written sequentially and flushed to backing file
        auto fill_cell = [&](int cell, int slot) {
            const uint32_t seed = (uint32_t) cell * 2654435761u;
            uint8_t* kp = kq.as<uint8_t>() + (size_t) slot * k_row_b;
            uint8_t* vp = vq.as<uint8_t>() + (size_t) slot * v_row_b;
            uint16_t* ksp = ksc.as<uint16_t>() + (size_t) slot * (sc_row_b / 2);
            uint16_t* vsp = vsc.as<uint16_t>() + (size_t) slot * (sc_row_b / 2);
            for (size_t j = 0; j < k_row_b; ++j) {
                kp[j] = (uint8_t) ((seed + j * 13u) & 0xFFu);
                vp[j] = (uint8_t) ((seed ^ (j * 29u + 7u)) & 0xFFu);
            }
            const uint16_t sc = ref::f32_to_f16(0.03125f * (1.0f + (float) (cell & 7) * 0.125f));
            for (size_t j = 0; j < sc_row_b / 2; ++j) { ksp[j] = sc; vsp[j] = sc; }
        };
        int32_t wmap[T];
        for (int p = 0; p < cells; p += T) {
            const int cnt = std::min(T, cells - p);
            kv.prepare_write(0, p, cnt, wmap);
            for (int t = 0; t < cnt; ++t) fill_cell(p + t, wmap[t]);
        }
        kv.flush_all();
        std::memset(xqh.ptr, 0, xqh.bytes);

        // Warm-up GPU pipelines on 1 trivial dispatch so compile/wake jitter is excluded
        {
            std::vector<mtl::Dispatch> wds;
            const uint32_t n1 = 256;
            push_d(wds, &p_qf16, {Arg::B(qcur), Arg::B(qcurh), Arg::V(n1)}, 1, 1, 256);
            cx.run_graph(wds);
        }

        auto before = kv.stats();
        const auto tw0 = std::chrono::steady_clock::now();
        double gpu_ms_tot = 0.0;
        int n_slices = 0;

        auto emit_score_topk = [&](std::vector<mtl::Dispatch>& sds, int r0, int nr) {
            Args a{(uint32_t) (pos0 + r0), 0, (uint32_t) cells, (uint32_t) nr, 1e-6f};
            const uint32_t niq = (uint32_t) nr * IQR;
            push_d(sds, &p_qf16, {Arg::B(qidx, (size_t) r0 * IQR * 4), Arg::B(qcurh, (size_t) r0 * QOUT * 2), Arg::V(niq)},
                   (niq + 255) / 256, 1, 256);
            push_d(sds, &p_score, {Arg::B(qcurh, (size_t) r0 * QOUT * 2), Arg::B(pooled), Arg::B(dead), Arg::B(scores), Arg::V(a)},
                   (uint32_t) (((pos0 + r0 + nr) / 4 + 1 + 63) / 64), (uint32_t) ((nr + 15) / 16), 128);
            push_d(sds, &p_topk2, {Arg::B(scores), Arg::B(qids, (size_t) r0 * BUD * 4), Arg::V(a)}, (uint32_t) nr, 1, 1024);
        };
        auto emit_attn = [&](std::vector<mtl::Dispatch>& sds, int r0, int nr) {
            Args a{(uint32_t) (pos0 + r0), 0, (uint32_t) cells, (uint32_t) nr, 1e-6f};
            const uint32_t nq = (uint32_t) nr * QOUT;
            push_d(sds, &p_qf16, {Arg::B(qcur, (size_t) r0 * QOUT * 4), Arg::B(qcurh, (size_t) r0 * QOUT * 2), Arg::V(nq)},
                   (nq + 255) / 256, 1, 256);
            push_d(sds, &p_flash, {Arg::B(qcurh, (size_t) r0 * QOUT * 2), Arg::B(kq), Arg::B(vq), Arg::B(ksc), Arg::B(vsc),
                                   Arg::B(qids, (size_t) r0 * BUD * 4), Arg::B(qfull, (size_t) r0 * QFULL * 4),
                                   Arg::B(xqh, (size_t) r0 * QOUT * 2), Arg::V(a)},
                   QKV, (uint32_t) nr, 128);
        };

        if (c.pipe > 0) {
            const int B = std::min(T, c.pipe);
            int scored_end = B;
            {
                std::vector<mtl::Dispatch> sds;
                emit_score_topk(sds, 0, scored_end);
                gpu_ms_tot += 1000.0 * cx.run_graph(sds);
            }
            void* tok_score = nullptr;
            int pending_scored_end = scored_end;
            auto launch_next_score = [&]() {
                if (tok_score == nullptr && scored_end < T) {
                    const int nb = std::min(B, T - scored_end);
                    std::vector<mtl::Dispatch> sds;
                    emit_score_topk(sds, scored_end, nb);
                    tok_score = cx.run_graph_async(sds);
                    pending_scored_end = scored_end + nb;
                }
            };
            launch_next_score();

            int t0 = 0;
            double wave_cpu_ms = 0.0;
            while (t0 < T) {
                if (tok_score != nullptr && (scored_end - t0) < (B / 2)) {
                    const double g_ms = 1000.0 * cx.wait_async(tok_score);
                    gpu_ms_tot += g_ms;
                    tok_score = nullptr;
                    if (wave_cpu_ms > 0.0) kv.record_pipe_overlap(std::min(wave_cpu_ms, g_ms));
                    wave_cpu_ms = 0.0;
                    scored_end = pending_scored_end;
                    launch_next_score();
                }
                const auto tr0 = std::chrono::steady_clock::now();
                const int ns = kv.plan_prefill_slice(pos0, t0, scored_end, qids.as<int32_t>(), BUD);
                kv.resolve_qids(0, ns, pos0 + t0, qids.as<int32_t>() + (size_t) t0 * BUD, BUD, false, true);
                ++n_slices;
                if (tok_score != nullptr)
                    wave_cpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
                std::vector<mtl::Dispatch> ads;
                emit_attn(ads, t0, ns);
                gpu_ms_tot += 1000.0 * cx.run_graph(ads);
                t0 += ns;
            }
            if (tok_score != nullptr) {
                const double g_ms = 1000.0 * cx.wait_async(tok_score);
                gpu_ms_tot += g_ms;
                if (wave_cpu_ms > 0.0) kv.record_pipe_overlap(std::min(wave_cpu_ms, g_ms));
            }
        } else {
            std::vector<mtl::Dispatch> sds;
            emit_score_topk(sds, 0, T);
            const uint32_t nq = (uint32_t) T * QOUT;
            push_d(sds, &p_qf16, {Arg::B(qcur), Arg::B(qcurh), Arg::V(nq)}, (nq + 255) / 256, 1, 256);
            gpu_ms_tot += 1000.0 * cx.run_graph(sds);
            for (int t0 = 0; t0 < T; ) {
                const int ns = kv.plan_prefill_slice(pos0, t0, T, qids.as<int32_t>(), BUD);
                kv.resolve_qids(0, ns, pos0 + t0, qids.as<int32_t>() + (size_t) t0 * BUD, BUD, false, true);
                ++n_slices;
                Args a{(uint32_t) (pos0 + t0), 0, (uint32_t) cells, (uint32_t) ns, 1e-6f};
                std::vector<mtl::Dispatch> ads;
                push_d(ads, &p_flash, {Arg::B(qcurh, (size_t) t0 * QOUT * 2), Arg::B(kq), Arg::B(vq), Arg::B(ksc), Arg::B(vsc),
                                       Arg::B(qids, (size_t) t0 * BUD * 4), Arg::B(qfull, (size_t) t0 * QFULL * 4),
                                       Arg::B(xqh, (size_t) t0 * QOUT * 2), Arg::V(a)},
                       QKV, (uint32_t) ns, 128);
                gpu_ms_tot += 1000.0 * cx.run_graph(ads);
                t0 += ns;
            }
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        check(!kv.failed(), "bench_pipe KV I/O error");
        auto after = kv.stats();

        const uint16_t* cur_out = xqh.as<uint16_t>();
        if (ref_xqh.empty()) {
            ref_xqh.assign(cur_out, cur_out + (size_t) T * QOUT);
        } else {
            size_t diff_cnt = 0;
            for (size_t i = 0; i < (size_t) T * QOUT; ++i)
                if (cur_out[i] != ref_xqh[i]) ++diff_cnt;
            check(diff_cnt == 0, "bench_pipe BIT-EXACT MISMATCH!");
        }
        std::printf("{\"bench\":\"pipe\",\"cells\":%d,\"packed\":%d,\"gap\":%d,\"pipe\":%d,\"slices\":%d,\"runs\":%llu,\"wall_ms\":%.2f,"
                    "\"gpu_ms\":%.2f,\"resolve_ms\":%.2f,\"overlap_ms\":%.2f,\"misses\":%llu,\"read_mib\":%.1f,\"bit_exact\":true}\n",
                    cells, c.packed, c.gap, c.pipe, n_slices, (unsigned long long) (after.read_runs - before.read_runs),
                    wall_ms, gpu_ms_tot,
                    after.resolve_ms - before.resolve_ms, after.pipe_overlap_ms - before.pipe_overlap_ms,
                    (unsigned long long) (after.misses - before.misses),
                    (double) (after.read_bytes - before.read_bytes) / (1024.0 * 1024.0));
        kv.close();
    }
    unsetenv("STRATA_METAL_KV_PIPE");
    unsetenv("STRATA_METAL_KV_PACKED");
    unsetenv("STRATA_METAL_KV_READ_GAP");
    cx.free(pooled); cx.free(dead); cx.free(qidx); cx.free(qcur); cx.free(qcurh);
    cx.free(qfull); cx.free(scores); cx.free(qids); cx.free(xqh);
    cx.free(kq); cx.free(vq); cx.free(ksc); cx.free(vsc);
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Selectors selectors;
    selectors.trace(BUD + batch / 2, batch, false);
    selectors.trace(32768, batch, true);
    selectors.trace(32768, batch, false);
    if (argc == 2 && (std::string(argv[1]) == "--packed" || std::string(argv[1]) == "--packed-reverse")) {
        std::vector<int> modes{0, 4, 6, 8};
        if (std::string(argv[1]) == "--packed-reverse") std::reverse(modes.begin(), modes.end());
        for (int cells : {131072, 262144, 524288}) {
            const auto ids = selectors.trace(cells, 1024 + 256, false);
            for (int gap : modes) {
                setenv("STRATA_METAL_KV_PACKED", gap ? "1" : "0", 1);
                setenv("STRATA_METAL_KV_READ_GAP", std::to_string(gap ? gap : 4).c_str(), 1);
                replay("clock", cells, ids);
            }
        }
    }
    if (argc == 2 && (std::string(argv[1]) == "--gaps" || std::string(argv[1]) == "--gaps-reverse")) {
        std::vector<const char*> modes{"4", "2", "1", "0", "auto"};
        if (std::string(argv[1]) == "--gaps-reverse") std::reverse(modes.begin(), modes.end());
        for (int cells : {131072, 262144, 524288}) {
            const auto ids = selectors.trace(cells, 1024 + 256, false);
            for (const char* gap : modes) {
                setenv("STRATA_METAL_KV_READ_GAP", gap, 1);
                replay("clock", cells, ids);
            }
        }
    }
    if (argc == 2 && (std::string(argv[1]) == "--pipe" || std::string(argv[1]) == "--pipe-reverse")) {
        const bool reverse = std::string(argv[1]) == "--pipe-reverse";
        for (int cells : {131072, 262144, 524288}) bench_pipe(selectors.cx, cells, reverse);
    }
    if (argc == 2 && (std::string(argv[1]) == "--long" || std::string(argv[1]) == "--reverse")) {
        const bool reverse = std::string(argv[1]) == "--reverse";
        for (int cells : {131072, 262144, 524288}) {
            auto ids = selectors.trace(cells, 1024 + 256, false);
            replay(reverse ? "reuse" : "clock", cells, ids);
            replay(reverse ? "clock" : "reuse", cells, ids);
        }
    }
}
