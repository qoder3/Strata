// Short Metal parity by default. --long runs the actual QSA selectors and replays
// their output on one layer of MFlashKV, with synthetic inputs and no model.
#include "engine/mflash_kv.h"
#include "engine/msl_libs.h"
#include "mtl_rt.h"
#include "ref_quant.h"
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
    if (argc == 2 && (std::string(argv[1]) == "--long" || std::string(argv[1]) == "--reverse")) {
        const bool reverse = std::string(argv[1]) == "--reverse";
        for (int cells : {131072, 262144, 524288}) {
            auto ids = selectors.trace(cells, 1024 + 256, false);
            replay(reverse ? "reuse" : "clock", cells, ids);
            replay(reverse ? "clock" : "reuse", cells, ids);
        }
    }
}
