// metal/src/engine/loop.inc - the Looped Qwen3.8-Flash-Next recurrent-core adapter on Metal (--loop-adapter FILE
// [--loop-passes T]), included by window.cpp.  The same math as the CUDA fork's (alesha-pro/Strata feat/looped-qwen4exp,
// engine/src/kernels/cuda/loop_adapter.cu): after the prelude [0, core_start) and core pass 0, the core
// [core_start, core_end) runs T - 1 more times on the same base weights and routed experts, each extra pass with its own
// GDN / QSA running state (extra slots after the model's own in gst_ / kq_ ...), an HCWorkspaceEntry before its first
// step, an HCCrossPassMixer before every step and pre-folded per-pass LoRAs on the core's projections; the coda's first
// layers carry their own LoRAs on pass 0.  Unloaded: nothing here runs and the window is the stock one.
//
// The checkpoint's JSON keeps its settings under "loop_config"; absent keys take the CUDA loader's defaults.

namespace {
std::string g_loop_path;   // --loop-adapter
int g_loop_passes = 0;     // --loop-passes (0: kLoopDefaultPasses)
float g_loop_cd_omega = 0.0f;          // --loop-cd-omega F
bool g_loop_cd_thinking = false;       // --loop-cd-thinking
int32_t g_loop_cd_think_start = 248068; // --loop-cd-think-ids START END
int32_t g_loop_cd_think_end = 248069;

constexpr int kLoopDefaultPasses = 2;       // T when --loop-passes is not given (the checkpoint's evaluated setting)
constexpr int kLoopMaxPasses = 8;           // the checkpoint's pass_delta / rem_delta rows (7 extra passes)
constexpr int kLoopDefCoreStart = 16;       // the CUDA loader's defaults (loop_adapter.hpp LoopAdapter)
constexpr int kLoopDefCoreEnd = 32;
constexpr int kLoopDefCodaLayers = 8;
constexpr int kLoopDefTMax = 0;             // t_max absent or null: no per-pass slot clamp (the vLLM plugin's rule); t_max >= 2 clamps at t_max - 2
constexpr float kLoopDefAlpha = 32.0f;      // LoRA alpha (scale alpha / rank)
constexpr int kLoopMaxRank = 128;           // the largest rank the scratch rows hold (entry / mixer rank)

// the 13 LoRA targets (LoopT, window.cpp): the checkpoint's name suffix per target (loop_adapter.cu target_suffix)
const char* const kLoopSuffix[kLoopT] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
                                         "linear_attn.in_proj_b", "linear_attn.out_proj", "self_attn.q_proj",
                                         "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate",
                                         "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                                         "mlp.shared_expert.down_proj", "(dual attn)", "(dual mlp)"};
std::string g_loop_coda = "universal";   // --loop-coda (strata_dual_coda_loop_v1 only): universal | compact

// a number after "key": in the JSON text (the checkpoint's flat loop_config); false when absent or not a number
bool loop_json_num(const std::string& s, const char* key, double& v) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = s.find(k);
    if (i == std::string::npos) return false;
    i = s.find(':', i + k.size());
    if (i == std::string::npos) return false;
    ++i;
    while (i < s.size() && std::isspace((unsigned char) s[i])) ++i;
    if (i < s.size() && s[i] == 't') { v = 1; return s.compare(i, 4, "true") == 0; }
    if (i < s.size() && s[i] == 'f') { v = 0; return s.compare(i, 5, "false") == 0; }
    char* e = nullptr;
    v = std::strtod(s.c_str() + i, &e);
    return e != s.c_str() + i;
}
bool loop_json_str_is(const std::string& s, const char* key, const char* want) {
    const std::string k = std::string("\"") + key + "\"";
    size_t i = s.find(k);
    if (i == std::string::npos) return true;   // absent: the default mode
    i = s.find('"', s.find(':', i + k.size()));
    return i != std::string::npos && s.compare(i + 1, std::strlen(want), want) == 0 && s[i + 1 + std::strlen(want)] == '"';
}
}  // namespace

void loop_adapter_set(const char* path, int passes) {
    g_loop_path = path ? path : "";
    g_loop_passes = passes;
}
void loop_cd_set(float omega, bool thinking, int32_t think_start, int32_t think_end) {
    g_loop_cd_omega = omega;
    g_loop_cd_thinking = thinking;
    if (think_start >= 0) g_loop_cd_think_start = think_start;
    if (think_end >= 0) g_loop_cd_think_end = think_end;
}
bool loop_adapter_wanted() { return !g_loop_path.empty(); }
void loop_coda_set(const char* sel) { g_loop_coda = sel ? sel : "universal"; }

struct Window::LoopA {
    // strata_dual_coda_loop_v1 (Qwen4-35B-A3B-Loop.safetensors, trainer 03_train_dual_coda_loop.py): attn / mlp LoRAs (scale 0.25) on the
    // block outputs, mixer R = x + sigmoid(gate) * up(silu(down(rms(m_prev - x) * (1 + norm)))), the entry of an extra pass is the anchor,
    // the coda LoRA delta is scaled by cd_omega[layer] from the first </think> on
    bool dual = false;
    bool v4 = false;                       // mlx_serve_looped_qwen4_exp_v1 (Open-Channel Pure-Recurrence v4, sparse mixers + rms_match)
    uint32_t rms_mode = 0;                 // bit 0: s_hat rms_match; bit 1: delta rms_match
    std::vector<float> cd;                 // meta.cd_omega, one per coda layer
    mtl::Buffer flag;                      // [MAXT] the window rows' after-</think> flags (1 / 0)
    int64_t close_pos = INT64_MAX;         // the position of the first </think> token of the sequence in the KV (INT64_MAX: none yet)
    int T = 1, core_start = 0, core_end = 0, coda = 0, t_max = kLoopDefTMax;
    float alpha = kLoopDefAlpha;
    bool per_pass = true;
    int ngc = 0, nqc = 0;                  // GDN / QSA layers in the core
    int entry_rank = 0, mixer_rank = 0, hooks = 0, active_mixers = 0;
    int lib = -1;
    mtl::Buffer W;                         // every weight (FP32), the offsets below index it (bytes)
    struct Lora { size_t a = 0, b = 0; uint32_t in = 0, out = 0, rank = 0; };
    std::map<int64_t, Lora> lora;          // (pass, layer, target)
    static int64_t key(int pass, int l, int t) { return ((int64_t) pass * 256 + l) * kLoopT + t; }
    size_t we_ns = 0, we_na = 0, we_a = 0, we_b = 0;
    std::vector<size_t> we_gs, we_gm;      // per extra pass [hc_dim] (gs tanh-folded)
    struct Mix { bool active = true; size_t norm = 0, a = 0, b = 0; std::vector<size_t> g, dk; };
    std::vector<Mix> mix;                  // per core step
    // scratch: the anchor (core input on pass 0), m_prev (core output of the last pass), m0 (pass 0 core exit for LoopCD-Hidden),
    // cd_omega (per-token LoopCD weight), and the entry's normed rows
    int rows_cap = 0;
    mtl::Buffer anchor, mprev, m0, cd_omega, ns, na, rms, rms_ns, rms_d, tmp;
    mtl::Buffer gdn_save_st, gdn_save_hist, gdn_tmp_st, gdn_tmp_hist;   // prompt-only scratch for STRATA_METAL_LOOP_SHARE_GDN
    // Track 2B (RLD Cosine-Gated LoopCD / Update Damping) & Track 2C (Oscillation-Triggered Dynamic T=3 -> T=2)
    float rld_lambda = 0.0f;
    uint32_t rld_mode = 0;      // 0: off, 1: hard cos-gate + damp, 2: smooth cos-gate + damp, 3: full LoopCD + damp
    bool dyn_t2_on = false;
    float dyn_t2_thresh = -0.14f;
    int dyn_t2_probe = 8;
    int dyn_t2_t3_seen = 0;
    int dyn_t2_since_probe = 0;
    bool dyn_t2_demoted = false;
    double dyn_t2_ema_cos = 0.0;
    int64_t dyn_t2_wins_total = 0, dyn_t2_wins_demoted = 0, dyn_t2_last_pos = -1;
    // Lever 4: mid-<think> budget demotion T=3 -> T=2 (safe when SHARE_GDN=1 & SHARE_QSA=1) + progressive LoopCD ramp
    int64_t think_t2_at = 0;       // STRATA_METAL_LOOP_THINK_T2_AT=N (0 = off)
    int64_t think_t2_wins = 0;
    int64_t cd_ramp_at = 0;        // STRATA_METAL_LOOP_CD_RAMP_AT=N (0 = off)
    float cd_ramp_max = 0.0f;      // STRATA_METAL_LOOP_CD_RAMP_MAX=W (0 = off)
    // STRATA_METAL_LOOP_DIAG=1 (opt-in Looped v4 X-Ray telemetry; zero allocation/overhead when off)
    bool diag = false;
    mtl::Buffer m2_diag, diag_ids, diag_wts;
    int64_t diag_wins = 0, diag_toks = 0, diag_neg_cos = 0, diag_route_toks = 0, diag_pos_base = -1;
    double diag_rel1 = 0, diag_rel2 = 0, diag_ratio = 0, diag_cos12 = 0, diag_r01 = 0, diag_r12 = 0;
    struct DiagBucket { int64_t n = 0, neg = 0; double rel1 = 0, rel2 = 0, ratio = 0, cos12 = 0; };
    DiagBucket diag_bkt[4];   // decode token buckets: [0..15], [16..47], [48..127], [128+]
    double diag_ov01[32]{}, diag_ov12[32]{}, diag_ov02[32]{}, diag_t1_01[32]{}, diag_t1_12[32]{};
    double diag_wtop4[3]{}, diag_wtail4[3]{}, diag_wtail2[3]{};
    const Lora* find(int pass, int l, int t) const {
        auto it = lora.find(key(pass, l, t));
        return it == lora.end() ? nullptr : &it->second;
    }
    bool core(int l) const { return l >= core_start && l < core_end; }
};

// the adapter read and folded into one shared buffer (loop_adapter.cu upload_to_store, the same folds)
bool Window::loop_open(std::string& err) {
    using strata::image::StFile;
    StFile sf;
    std::string e = strata::image::st_read_header(g_loop_path, sf);
    if (!e.empty()) { err = "loop adapter: " + e; return false; }
    std::vector<unsigned char> raw;
    e = strata::image::st_read_all(g_loop_path, sf, raw);
    if (!e.empty()) { err = "loop adapter: " + e; return false; }
    auto lp = std::make_unique<LoopA>();
    LoopA& L = *lp;
    L.T = g_loop_passes > 0 ? g_loop_passes : kLoopDefaultPasses;
    L.core_start = kLoopDefCoreStart; L.core_end = kLoopDefCoreEnd; L.coda = kLoopDefCodaLayers;
    L.v4 = sf.tensors.count("workspace_entry.entry_a_t") != 0;
    {
        std::string jp = g_loop_path;
        const size_t dot = jp.rfind(".safetensors");
        if (dot != std::string::npos) jp.replace(dot, std::string(".safetensors").size(), ".json");
        std::ifstream jf(jp);
        if (jf) {
            const std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            double v;
            if (loop_json_num(js, "core_start", v)) L.core_start = (int) v;
            if (loop_json_num(js, "core_end", v)) L.core_end = (int) v;
            if (loop_json_num(js, "coda_lora_layers", v)) L.coda = (int) v;
            if (loop_json_num(js, "lora_alpha", v)) L.alpha = (float) v;
            if (loop_json_num(js, "t_max", v)) L.t_max = (int) v;
            if (loop_json_num(js, "per_pass_conditioning", v)) L.per_pass = v != 0;
            if (L.v4) {
                if (g_loop_passes <= 0 && loop_json_num(js, "num_passes", v)) L.T = (int) v;
                bool s_hat_rms = loop_json_str_is(js, "s_hat_mode", "rms_match");
                double drm = 1.0;
                loop_json_num(js, "delta_rms_match", drm);
                L.rms_mode = (s_hat_rms ? 1u : 0u) | (drm != 0.0 ? 2u : 0u);
            } else {
                if (!loop_json_str_is(js, "mode", "gated_workspace")) { err = "loop adapter: only mode gated_workspace is implemented"; return false; }
            }
        } else if (L.v4) {
            L.core_start = 12; L.core_end = 28; L.coda = 0; L.rms_mode = 3u;
            if (g_loop_passes <= 0) L.T = 3;
        }
    }
    if (L.T < 2 || L.T > kLoopMaxPasses) { err = "loop adapter: --loop-passes must be 2.." + std::to_string(kLoopMaxPasses); return false; }
    L.dual = sf.tensors.count("meta.cd_omega") != 0;
    if (L.dual) {   // the owner's file: core L12..27, coda L28..39 (its metadata says the same), at most T = 3 (core_lora.pass_1 / pass_2)
        L.core_start = 12; L.core_end = 28; L.coda = 12;
        if (L.T > 3) { err = "loop adapter: the dual-coda file supports --loop-passes 2 or 3"; return false; }
        if (g_loop_coda != "universal" && g_loop_coda != "compact") { err = "loop adapter: --loop-coda is universal or compact"; return false; }
    }
    if (L.core_start < 1 || L.core_end <= L.core_start || L.core_end > G_NL) { err = "loop adapter: core range outside the model"; return false; }
    L.coda = std::max(0, std::min(L.coda, G_NL - L.core_end));
    for (int l = L.core_start; l < L.core_end; ++l) (l % G_QI == G_QI - 1 ? L.nqc : L.ngc)++;
    const int64_t HD = (int64_t) HC * N;
    const int extra = L.T - 1;
    const int max_slot = L.t_max >= 2 ? std::max(0, L.t_max - 2) : -1;
    auto clamp_slot = [&](int idx, int n) { int cap = n - 1; if (max_slot >= 0) cap = std::min(cap, max_slot); return std::max(0, std::min(idx, cap)); };

    // host copies of every tensor as float (F32 in this checkpoint; BF16 / F16 widened)
    auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) return false;
        const auto& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= (uint64_t) d;
        const unsigned char* p = raw.data() + t.begin;
        out.resize(n);
        if (t.dtype == "F32" && t.end - t.begin == n * 4) std::memcpy(out.data(), p, n * 4);
        else if (t.dtype == "BF16" && t.end - t.begin == n * 2)
            for (uint64_t i = 0; i < n; ++i) { uint32_t w = (uint32_t) ((const uint16_t*) p)[i] << 16; std::memcpy(&out[i], &w, 4); }
        else if (t.dtype == "F16" && t.end - t.begin == n * 2)
            for (uint64_t i = 0; i < n; ++i) out[i] = ref::f16_to_f32(((const uint16_t*) p)[i]);
        else { err = "loop adapter: tensor " + name + " has dtype " + t.dtype + " or a wrong size"; return false; }
        if (shape) *shape = t.shape;
        return true;
    };
    std::vector<float> blob;   // everything for W, appended; offsets in bytes
    auto put = [&](const std::vector<float>& v) { const size_t o = blob.size() * 4; blob.insert(blob.end(), v.begin(), v.end()); return o; };
    auto need = [&](const std::string& name, std::vector<float>& v, int64_t n) {
        if (!get(name, v)) { if (err.empty()) err = "loop adapter: missing tensor " + name; return false; }
        if ((int64_t) v.size() != n) { err = "loop adapter: tensor " + name + " has the wrong size"; return false; }
        return true;
    };
    // a per-pass vector: base + pass row + rem row (when per_pass and both exist)
    auto fold_pass = [&](const std::string& pass_name, const std::string& rem_name, std::vector<float>& v, int p_idx, int rem_idx) {
        std::vector<float> P, R;
        std::vector<int64_t> sp;
        if (!L.per_pass || !get(pass_name, P, &sp) || !get(rem_name, R) || sp.size() != 2 || sp[1] != (int64_t) v.size()) return;
        const int ns = (int) sp[0];
        const size_t w = v.size(), pi = (size_t) clamp_slot(p_idx, ns), ri = (size_t) clamp_slot(rem_idx, ns);
        for (size_t j = 0; j < w; ++j) v[j] += P[pi * w + j] + R[ri * w + j];
    };
    if (L.dual) {
        const int core_len = L.core_end - L.core_start;
        std::vector<float> zeros((size_t) HD, 0.0f);
        const size_t zero_off = put(zeros);
        for (int i = 0; i < core_len; ++i) {
            const std::string pf = "mixers." + std::to_string(L.core_start + i) + ".";
            std::vector<float> w1, ma, mb, gt;
            std::vector<int64_t> sa;
            if (!need(pf + "norm.weight", w1, HD)) return false;
            if (!get(pf + "mix_a.weight", ma, &sa) || sa.size() != 2 || sa[1] != HD || sa[0] > kLoopMaxRank) {
                err = "loop adapter: " + pf + "mix_a.weight missing or of the wrong shape"; return false;
            }
            L.mixer_rank = (int) sa[0];
            if (!need(pf + "mix_b.weight", mb, HD * L.mixer_rank) || !need(pf + "gate.weight", gt, HD)) return false;
            for (float& v : w1) v += 1.0f;                          // rms_norm_f32(delta, 1 + norm)
            for (float& v : gt) v = 1.0f / (1.0f + std::exp(-v));   // g = sigmoid(gate)
            LoopA::Mix m;
            m.norm = put(w1); m.a = put(ma); m.b = put(mb);
            const size_t go = put(gt);
            for (int p = 1; p < L.T; ++p) { m.g.push_back(go); m.dk.push_back(zero_off); }
            L.mix.push_back(std::move(m));
        }
        auto pair = [&](const std::string& an, const std::string& bn, int pass, int l, int t) -> bool {
            std::vector<float> A, B;
            std::vector<int64_t> sa, sb;
            if (!get(an, A, &sa) || !get(bn, B, &sb) || sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kLoopMaxRank) {
                if (err.empty()) err = "loop adapter: missing or bad LoRA pair " + an;
                return false;
            }
            for (float& v : B) v *= 0.25f;                          // the trainer's apply_lora scale
            LoopA::Lora x;
            x.a = put(A); x.b = put(B);
            x.in = (uint32_t) sa[1]; x.out = (uint32_t) sb[0]; x.rank = (uint32_t) sa[0];
            L.lora[LoopA::key(pass, l, t)] = x;
            ++L.hooks;
            return true;
        };
        const char* kinds[2] = {"attn", "mlp"};
        for (int p = 1; p < L.T; ++p)
            for (int i = 0; i < core_len; ++i)
                for (int k = 0; k < 2; ++k) {
                    const std::string b = "core_lora.pass_" + std::to_string(p) + "." + std::to_string(L.core_start + i) + "." + kinds[k];
                    if (!pair(b + "_a.weight", b + "_b.weight", p, L.core_start + i, kAttn + k)) return false;
                }
        for (int j = 0; j < L.coda; ++j)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "coda_lora." + g_loop_coda + "." + std::to_string(L.core_end + j) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight", 0, L.core_end + j, kAttn + k)) return false;
            }
        if (!need("meta.cd_omega", L.cd, L.coda)) return false;
        for (float& v : L.cd) v = std::min(1.0f, std::max(0.0f, v));
        L.active_mixers = core_len;
    } else if (L.v4) {
        // Open-Channel Pure-Recurrence v4 (sliderforthewin/Looped-Qwen4-35B-A3B, mlx_serve_looped_qwen4_exp_v1):
        // zero-centered (1+w) norms, transposed *_a_t / *_b_t matrices, tanh gates, sparse mixers, zero layer LoRAs.
        auto transpose_2d = [](const std::vector<float>& src, int64_t rows, int64_t cols) {
            std::vector<float> dst((size_t) (rows * cols));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c)
                    dst[(size_t) (c * rows + r)] = src[(size_t) (r * cols + c)];
            return dst;
        };
        std::vector<float> nsw, naw, eat, ebt;
        std::vector<int64_t> sa, sb;
        if (!need("workspace_entry.norm_s.weight", nsw, HD) || !need("workspace_entry.norm_a.weight", naw, HD)) return false;
        for (float& v : nsw) v += 1.0f;
        for (float& v : naw) v += 1.0f;
        if (!get("workspace_entry.entry_a_t", eat, &sa) || sa.size() != 2 || sa[0] != 2 * HD || sa[1] > kLoopMaxRank) {
            err = "loop adapter: workspace_entry.entry_a_t missing or of the wrong shape"; return false;
        }
        L.entry_rank = (int) sa[1];
        if (!get("workspace_entry.entry_b_t", ebt, &sb) || sb.size() != 2 || sb[0] != L.entry_rank || sb[1] != HD) {
            err = "loop adapter: workspace_entry.entry_b_t missing or of the wrong shape"; return false;
        }
        L.we_ns = put(nsw);
        L.we_na = put(naw);
        L.we_a = put(transpose_2d(eat, 2 * HD, L.entry_rank));
        L.we_b = put(transpose_2d(ebt, L.entry_rank, HD));
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> gs, gm;
            const std::string ep = "pass." + std::to_string(p) + ".workspace_entry.";
            if (!need(ep + "gs_tanh", gs, HD) || !need(ep + "gm", gm, HD)) return false;
            for (float& x : gm) x = std::tanh(x);
            L.we_gs.push_back(put(gs));
            L.we_gm.push_back(put(gm));
        }
        const int core_len = L.core_end - L.core_start;
        for (int i = 0; i < core_len; ++i) {
            const int lid = L.core_start + i;
            const std::string mp = "mixer." + std::to_string(lid) + ".";
            if (sf.tensors.count(mp + "norm.weight") == 0) {
                LoopA::Mix empty;
                empty.active = false;
                L.mix.push_back(std::move(empty));
                continue;
            }
            std::vector<float> nw, mat, mbt;
            std::vector<int64_t> sma, smb;
            if (!need(mp + "norm.weight", nw, HD)) return false;
            for (float& v : nw) v += 1.0f;
            if (!get(mp + "mix_a_t", mat, &sma) || sma.size() != 2 || sma[0] != HD || sma[1] > kLoopMaxRank) {
                err = "loop adapter: " + mp + "mix_a_t missing or of the wrong shape"; return false;
            }
            L.mixer_rank = (int) sma[1];
            if (!get(mp + "mix_b_t", mbt, &smb) || smb.size() != 2 || smb[0] != L.mixer_rank || smb[1] != HD) {
                err = "loop adapter: " + mp + "mix_b_t missing or of the wrong shape"; return false;
            }
            LoopA::Mix m;
            m.active = true;
            m.norm = put(nw);
            m.a = put(transpose_2d(mat, HD, L.mixer_rank));
            m.b = put(transpose_2d(mbt, L.mixer_rank, HD));
            for (int p = 1; p < L.T; ++p) {
                std::vector<float> gm, opdk;
                const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
                if (!need(pp + "gamma", gm, HD) || !need(pp + "one_plus_dkappa", opdk, HD)) return false;
                for (float& x : gm) x = std::tanh(x);
                for (float& x : opdk) x = std::tanh(x - 1.0f);
                m.g.push_back(put(gm));
                m.dk.push_back(put(opdk));
            }
            L.mix.push_back(std::move(m));
            ++L.active_mixers;
        }
    } else {
    // 1. the workspace entry
    {
        std::vector<float> nsw, naw, ea, eb, gsb, gmb;
        std::vector<int64_t> sa;
        if (!need("workspace_entry.norm_s.weight", nsw, HD) || !need("workspace_entry.norm_a.weight", naw, HD)) return false;
        if (!get("workspace_entry.entry_a", ea, &sa) || sa.size() != 2 || sa[1] != 2 * HD || sa[0] > kLoopMaxRank) {
            err = "loop adapter: workspace_entry.entry_a missing or of the wrong shape"; return false;
        }
        L.entry_rank = (int) sa[0];
        if (!need("workspace_entry.entry_b", eb, HD * L.entry_rank) || !need("workspace_entry.g_state_base", gsb, HD) ||
            !need("workspace_entry.g_mix_base", gmb, HD)) return false;
        L.we_ns = put(nsw); L.we_na = put(naw); L.we_a = put(ea); L.we_b = put(eb);
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> gs = gsb, gm = gmb;
            fold_pass("workspace_entry.g_state_pass", "workspace_entry.g_state_rem", gs, p - 1, L.T - 1 - p);
            fold_pass("workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", gm, p - 1, L.T - 1 - p);
            for (float& x : gs) x = std::tanh(x);
            L.we_gs.push_back(put(gs));
            L.we_gm.push_back(put(gm));
        }
    }
    // 2. the cross-pass mixers, one per core step
    for (int i = 0; i < L.core_end - L.core_start; ++i) {
        const std::string pf = "core_steps." + std::to_string(i) + ".mixer.";
        std::vector<float> nw, ma, mb, gm, dk;
        std::vector<int64_t> sa;
        if (!need(pf + "norm.weight", nw, HD)) return false;
        if (!get(pf + "mix_a", ma, &sa) || sa.size() != 2 || sa[1] != HD || sa[0] > kLoopMaxRank) { err = "loop adapter: " + pf + "mix_a missing or of the wrong shape"; return false; }
        L.mixer_rank = (int) sa[0];
        if (!need(pf + "mix_b", mb, HD * L.mixer_rank) || !need(pf + "gamma", gm, HD) || !need(pf + "delta_kappa", dk, HD)) return false;
        LoopA::Mix m;
        m.norm = put(nw); m.a = put(ma); m.b = put(mb);
        for (int p = 1; p < L.T; ++p) {
            std::vector<float> g = gm, d = dk;
            fold_pass(pf + "gamma_pass", pf + "gamma_rem", g, p - 1, L.T - 1 - p);
            fold_pass(pf + "dkappa_pass", pf + "dkappa_rem", d, p - 1, L.T - 1 - p);
            m.g.push_back(put(g));
            m.dk.push_back(put(d));
        }
        L.mix.push_back(std::move(m));
        ++L.active_mixers;
    }
    // 3. the LoRAs: B scaled by alpha / rank and the per-pass rank gate (1 + pass_delta + rem_delta)
    auto add_lora = [&](const std::string& pfx, int pass, int l, int t, int p_idx, int rem_idx) -> bool {
        std::vector<float> A, B;
        std::vector<int64_t> sa, sb;
        if (!get(pfx + ".lora_a", A, &sa)) return err.empty();   // absent is normal (GDN against QSA layers)
        if (!get(pfx + ".lora_b", B, &sb) || sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kLoopMaxRank) {
            if (err.empty()) err = "loop adapter: bad LoRA pair " + pfx;
            return false;
        }
        const int rank = (int) sa[0];
        std::vector<float> gate((size_t) rank, 1.0f);
        if (p_idx >= 0) fold_pass(pfx + ".pass_delta", pfx + ".rem_delta", gate, p_idx, rem_idx);
        const float scale = L.alpha > 0.0f ? L.alpha / (float) rank : 1.0f;
        for (int64_t o = 0; o < sb[0]; ++o)
            for (int r = 0; r < rank; ++r) B[(size_t) o * rank + r] *= gate[(size_t) r] * scale;
        // GDN value heads: HF's grouped order into the GGUF's tiled one (loop_vhead.h): the rows of qkv's V block, of z, a
        // and b, and the input columns of out
        if (t == kGdnQkv || t == kGdnZ || t == kGdnA || t == kGdnB || t == kGdnOut) {
            const int64_t dv = t == kGdnA || t == kGdnB ? 1 : G_ZV / G_HV;
            const bool ok = t == kGdnOut ? loop_vhead_tile(A, sa[0], sa[1], false, 0, G_HK, G_HV, dv)
                                         : loop_vhead_tile(B, sb[0], sb[1], true, t == kGdnQkv ? G_CONV - G_ZV : 0, G_HK, G_HV, dv);
            if (!ok) { err = "loop adapter: " + pfx + " does not match the model's GDN value heads"; return false; }
        }
        LoopA::Lora x;
        x.a = put(A); x.b = put(B);
        x.in = (uint32_t) sa[1]; x.out = (uint32_t) sb[0]; x.rank = (uint32_t) rank;
        L.lora[LoopA::key(pass, l, t)] = x;
        ++L.hooks;
        return true;
    };
    for (int p = 1; p < L.T; ++p)
        for (int i = 0; i < L.core_end - L.core_start; ++i)
            for (int t = 0; t < kLoopT; ++t)
                if (!add_lora("core_steps." + std::to_string(i) + ".layer." + kLoopSuffix[t], p, L.core_start + i, t, p - 1, L.T - 1 - p)) return false;
    for (int j = 0; j < L.coda; ++j)
        for (int t = 0; t < kLoopT; ++t)
            if (!add_lora("coda." + std::to_string(j) + "." + kLoopSuffix[t], 0, L.core_end + j, t, -1, -1)) return false;
    }   // (not the dual-coda file)
    // the LoRA shapes against this model's projections (a different model's adapter stops here, not in a kernel)
    const uint32_t want_out[kLoopT] = {(uint32_t) G_CONV, (uint32_t) G_ZV, (uint32_t) G_HV, (uint32_t) G_HV, (uint32_t) N,
                                       (uint32_t) G_QFULL, (uint32_t) G_KV, (uint32_t) G_KV, (uint32_t) N, (uint32_t) nexp_,
                                       (uint32_t) NFF, (uint32_t) NFF, (uint32_t) N, (uint32_t) N, (uint32_t) N};
    const uint32_t want_in[kLoopT] = {(uint32_t) N, (uint32_t) N, (uint32_t) N, (uint32_t) N, (uint32_t) G_ZV, (uint32_t) N,
                                      (uint32_t) N, (uint32_t) N, (uint32_t) G_QOUT, (uint32_t) N, (uint32_t) N, (uint32_t) N,
                                      (uint32_t) NFF, (uint32_t) N, (uint32_t) N};
    for (const auto& [k, x] : L.lora) {
        const int t = (int) (k % kLoopT);
        if (x.in != want_in[t] || x.out != want_out[t]) {
            err = std::string("loop adapter: a ") + kLoopSuffix[t] + " LoRA is " + std::to_string(x.in) + " -> " + std::to_string(x.out) +
                  ", this model's projection " + std::to_string(want_in[t]) + " -> " + std::to_string(want_out[t]);
            return false;
        }
    }
    if (rot_ && L.hooks > 0) {
        err = "metal window: this GGUF keeps the dense weights in the .strata's rotated domain (qwen4exp.dense_rot); a Loop adapter with layer LoRAs reads the raw activations: convert with Q4S_ROT=0 for the Loop";
        return false;
    }
    L.W = cx_->alloc(blob.size() * 4);
    std::memcpy(L.W.ptr, blob.data(), blob.size() * 4);
    L.flag = cx_->alloc((size_t) 4 * MAXT);
    std::memset(L.flag.ptr, 0, (size_t) 4 * MAXT);
    L.lib = cx_->compile(strata_metal::lib_loop(engine_msl_dir()).files, strata_metal::lib_loop(engine_msl_dir()).prelude);
    if (L.lib < 0) { err = "loop adapter: loop.metal did not compile"; return false; }
    std::fprintf(stderr, "strata metal: loop adapter %s: %s T=%d core=[%d,%d) coda=%d hooks=%d mixers=%d rms_mode=%u entry rank %d mixer rank %d (%.1f MB)%s\n",
                 g_loop_path.c_str(), L.v4 ? "v4-open-channel" : (L.dual ? "dual-coda" : "gated-ws"),
                 L.T, L.core_start, L.core_end, L.coda, L.hooks, L.active_mixers, L.rms_mode, L.entry_rank, L.mixer_rank,
                 (double) blob.size() * 4 / 1e6,
                 (!L.dual && g_loop_cd_omega != 0.0f)
                     ? (std::string(" LoopCD(omega=") + std::to_string(g_loop_cd_omega) +
                        (g_loop_cd_thinking ? ", think-only)" : ")")).c_str()
                     : "");
    lp_ = lp.release();
    think_start_id_ = g_loop_cd_think_start;
    think_end_id_ = g_loop_cd_think_end;
    req_loop_passes_ = lp_->T;
    req_cd_omega_ = lp_->dual ? 0.0f : g_loop_cd_omega;
    req_cd_thinking_ = g_loop_cd_thinking;
    loop_ensure_rows(MAXT);
    lp_->diag = std::getenv("STRATA_METAL_LOOP_DIAG") && std::atoi(std::getenv("STRATA_METAL_LOOP_DIAG")) != 0;
    if (const char* erld = std::getenv("STRATA_METAL_LOOP_RLD"); erld && *erld)
        lp_->rld_lambda = std::max(0.0f, std::min(1.0f, (float) std::atof(erld)));
    if (const char* erlm = std::getenv("STRATA_METAL_LOOP_RLD_MODE"); erlm && *erlm)
        lp_->rld_mode = (uint32_t) std::max(0, std::min(3, std::atoi(erlm)));
    if (lp_->rld_lambda > 0.0f && lp_->rld_mode == 0) lp_->rld_mode = 1u;
    if (lp_->rld_mode > 0)
        std::fprintf(stderr, "strata metal: RLD Cosine-Gated LoopCD/Damping ON (mode=%u, lambda=%.3f)\n", lp_->rld_mode, lp_->rld_lambda);
    if (const char* edt = std::getenv("STRATA_METAL_LOOP_DYN_T2"); edt && *edt && std::string(edt) != "0") {
        lp_->dyn_t2_on = true;
        lp_->dyn_t2_thresh = (float) std::atof(edt);
        if (lp_->dyn_t2_thresh > 0.0f) lp_->dyn_t2_thresh = -lp_->dyn_t2_thresh;   // accept magnitude or negative cos
        if (const char* edp = std::getenv("STRATA_METAL_LOOP_DYN_T2_PROBE"); edp && *edp)
            lp_->dyn_t2_probe = std::max(2, std::min(64, std::atoi(edp)));
        std::fprintf(stderr, "strata metal: Dynamic T=3->T=2 Oscillation Demotion ON (ema_cos < %.3f, probe every %d wins)\n",
                     lp_->dyn_t2_thresh, lp_->dyn_t2_probe);
    }
    if (const char* et2 = std::getenv("STRATA_METAL_LOOP_THINK_T2_AT"); et2 && *et2 && std::atoi(et2) > 0) {
        lp_->think_t2_at = (int64_t) std::atoi(et2);
        std::fprintf(stderr, "strata metal: Mid-Think T=3->T=2 Demotion ON (after %lld think toks, requires SHARE_GDN=1 & SHARE_QSA=1)\n",
                     (long long) lp_->think_t2_at);
    }
    if (const char* ecr = std::getenv("STRATA_METAL_LOOP_CD_RAMP_AT"); ecr && *ecr && std::atoi(ecr) > 0) {
        lp_->cd_ramp_at = (int64_t) std::atoi(ecr);
        if (const char* ecm = std::getenv("STRATA_METAL_LOOP_CD_RAMP_MAX"); ecm && *ecm)
            lp_->cd_ramp_max = std::max(0.0f, std::min(0.5f, (float) std::atof(ecm)));
        if (lp_->cd_ramp_max <= 0.0f) lp_->cd_ramp_max = std::min(0.35f, std::max(0.25f, req_cd_omega_ * 1.8f));
        std::fprintf(stderr, "strata metal: Progressive Anti-Loop LoopCD Ramp ON (after %lld think toks: %.3f -> %.3f)\n",
                     (long long) lp_->cd_ramp_at, req_cd_omega_, lp_->cd_ramp_max);
    }
    if (loop_cd_active(lp_->T) || lp_->diag || lp_->rld_mode > 0 || lp_->dyn_t2_on) loop_ensure_m0(MAXT);
    if (lp_->diag || lp_->dyn_t2_on) lp_->m2_diag = cx_->alloc((size_t) MAXT * HC * N * 4);
    if (lp_->diag) {
        const int ncore = std::max(1, lp_->core_end - lp_->core_start);
        lp_->diag_ids = cx_->alloc((size_t) 3 * ncore * MAXT * TOPK * 4);
        lp_->diag_wts = cx_->alloc((size_t) 3 * ncore * MAXT * TOPK * 4);
        std::fprintf(stderr, "strata metal: STRATA_METAL_LOOP_DIAG=1 enabled (Looped v4 X-Ray, ncore=%d)\n", ncore);
    }
    return true;
}

bool Window::loop_prompt_ok() const { return lp_ && lp_->v4 && lp_->hooks == 0; }
int Window::loop_default_passes() const { return lp_ ? lp_->T : 1; }
float Window::loop_default_cd_omega() const { return (lp_ && !lp_->dual) ? g_loop_cd_omega : 0.0f; }
bool Window::loop_default_cd_thinking() const { return lp_ && !lp_->dual && g_loop_cd_thinking; }
int Window::loop_gdn_slots_for(int passes) const {
    if (!lp_ || passes <= 1 || loop_share_gdn_ == 1) return G_NGDN;
    if (loop_share_gdn_ == 2) return G_NGDN + lp_->ngc;
    return G_NGDN + (std::min(passes, lp_->T) - 1) * lp_->ngc;
}
int Window::loop_qsa_slots_for(int passes) const {
    if (!lp_ || passes <= 1 || loop_share_qsa_ == 1) return G_NL / G_QI;
    if (loop_share_qsa_ == 2) return G_NL / G_QI + lp_->nqc;
    return G_NL / G_QI + (std::min(passes, lp_->T) - 1) * lp_->nqc;
}
int Window::active_loop_passes() const {
    if (!lp_) return 1;
    const int p = req_loop_passes_ > 0 ? req_loop_passes_ : lp_->T;
    return std::max(1, std::min(p, lp_->T));
}
int Window::loop_eff_T() const {
    if (!lp_ || adaptive_t1_ || prefill_t1_now_) return 1;
    const int base = active_loop_passes();
    return (dyn_t2_active_ && base >= 3) ? 2 : base;
}
bool Window::loop_cd_active(int eff_passes) const {
    return lp_ != nullptr && !lp_->dual && eff_passes >= 2 &&
           (req_cd_omega_ != 0.0f || (eff_passes >= 3 && lp_->rld_mode > 0));
}
void Window::loop_set_request(int passes, float cd_omega, bool cd_thinking) {
    if (!lp_) {
        req_loop_passes_ = 1;
        req_cd_omega_ = 0.0f;
        req_cd_thinking_ = false;
        return;
    }
    req_loop_passes_ = passes > 0 ? std::max(1, std::min(passes, lp_->T)) : lp_->T;
    req_cd_omega_ = (lp_->dual || req_loop_passes_ <= 1) ? 0.0f : cd_omega;
    req_cd_thinking_ = cd_thinking;
}

void Window::loop_ensure_m0(int rows) {
    if (!lp_) return;
    LoopA& L = *lp_;
    const int need_rows = std::max(rows, L.rows_cap);
    const size_t need_bytes = (size_t) need_rows * (size_t) HC * N * 4;
    if (L.m0.handle && L.m0.bytes >= need_bytes) return;
    if (L.m0.handle) {
        cx_->free(L.m0);
        wcache_.clear();
    }
    L.m0 = cx_->alloc(need_bytes);
}

void Window::loop_ensure_rows(int rows) {
    if (!lp_ || rows <= lp_->rows_cap) return;
    LoopA& L = *lp_;
    const bool had_m0 = L.m0.handle != nullptr;
    if (L.rows_cap > 0) {
        cx_->free(L.anchor); cx_->free(L.mprev); cx_->free(L.cd_omega); cx_->free(L.ns); cx_->free(L.na);
        cx_->free(L.rms); cx_->free(L.rms_ns); cx_->free(L.rms_d); cx_->free(L.tmp);
        if (had_m0) { cx_->free(L.m0); L.m0 = {}; }
        wcache_.clear();
    }
    const size_t hd = (size_t) HC * N;
    const size_t rbytes = (size_t) rows * hd * 4;
    L.anchor = cx_->alloc(rbytes); L.mprev = cx_->alloc(rbytes); L.ns = cx_->alloc(rbytes); L.na = cx_->alloc(rbytes);
    L.cd_omega = cx_->alloc((size_t) 4 * rows);
    std::memset(L.cd_omega.ptr, 0, (size_t) 4 * rows);
    L.rms = cx_->alloc((size_t) 4 * rows * HC);
    L.rms_ns = cx_->alloc((size_t) 4 * rows * HC);
    L.rms_d = cx_->alloc((size_t) 4 * rows * HC);
    L.tmp = cx_->alloc((size_t) 4 * rows * kLoopMaxRank);
    if (molt_r_) {
        for (auto& bank : molt_banks_) {
            if (bank.handle) cx_->free(bank);
            bank = cx_->alloc((size_t) rows * 4 * 2 * G_KV * sizeof(float));
        }
    }
    L.rows_cap = rows;
    if (had_m0 || req_cd_omega_ != 0.0f) L.m0 = cx_->alloc(rbytes);
}

void Window::loop_ensure_gdn_pscratch() {
    if (!lp_ || loop_share_gdn_ <= 0 || lp_->ngc <= 0) return;
    LoopA& L = *lp_;
    if (L.gdn_save_st.handle) return;
    L.gdn_save_st = cx_->alloc((size_t) L.ngc * GST_B);
    L.gdn_save_hist = cx_->alloc((size_t) L.ngc * HIST_B);
    L.gdn_tmp_st = cx_->alloc(GST_B);
    L.gdn_tmp_hist = cx_->alloc(HIST_B);
}

void Window::loop_free_gdn_pscratch() {
    if (!lp_) return;
    LoopA& L = *lp_;
    if (L.gdn_save_st.handle) { cx_->free(L.gdn_save_st); L.gdn_save_st = {}; }
    if (L.gdn_save_hist.handle) { cx_->free(L.gdn_save_hist); L.gdn_save_hist = {}; }
    if (L.gdn_tmp_st.handle) { cx_->free(L.gdn_tmp_st); L.gdn_tmp_st = {}; }
    if (L.gdn_tmp_hist.handle) { cx_->free(L.gdn_tmp_hist); L.gdn_tmp_hist = {}; }
}

void Window::loop_shrink_rows() {
    if (!lp_) return;
    loop_free_gdn_pscratch();
    if (lp_->rows_cap <= MAXT) return;
    LoopA& L = *lp_;
    const bool had_m0 = L.m0.handle != nullptr;
    cx_->free(L.anchor); cx_->free(L.mprev); cx_->free(L.cd_omega); cx_->free(L.ns); cx_->free(L.na);
    cx_->free(L.rms); cx_->free(L.rms_ns); cx_->free(L.rms_d); cx_->free(L.tmp);
    if (had_m0) { cx_->free(L.m0); L.m0 = {}; }
    L.rows_cap = 0;
    wcache_.clear();
    loop_ensure_rows(MAXT);
    if (had_m0) loop_ensure_m0(MAXT);
}

void Window::molt_save(std::vector<mtl::Dispatch>& ds, int slot, const mtl::Buffer& k, const mtl::Buffer& v,
                       size_t kn, const QsaArgs& a) {
    mtl::Dispatch d;
    d.p = P(lqsa_, "qsa_molt_save", qsa_c(), "qsa_molt_save#" + qsa_k());
    d.args = {mtl::Arg::B(k), mtl::Arg::B(v), mtl::Arg::B(W_, kn), mtl::Arg::B(cs_), mtl::Arg::B(mrope_),
              mtl::Arg::B(molt_banks_[pass_ & 1], (size_t) slot * 2 * G_KV * sizeof(float)), mtl::Arg::V(a)};
    d.grid[0] = G_QKV; d.grid[1] = a.n_tok; d.tg[0] = G_QD;
    nb_ = false;
    push(ds, d);
    if (rec_) rec_->push_back({(int) ds.size() - 1, 0});   // refresh RoPE position on graph reuse
}

void Window::molt_fold(std::vector<mtl::Dispatch>& ds, int slot, const mtl::Buffer& q, const mtl::Buffer& part,
                       int start, int count) {
    mtl::Dispatch d;
    d.p = P(lqsa_, "qsa_molt_fold", {}, "qsa_molt_fold");
    d.args = {mtl::Arg::B(q, (size_t) start * G_QOUT * sizeof(float)),
              mtl::Arg::B(molt_banks_[(pass_ - 1) & 1], (size_t) start * 8 * G_KV * sizeof(float)),
              mtl::Arg::B(part), mtl::Arg::V((uint32_t) slot)};
    d.grid[0] = G_QH; d.grid[1] = count; d.tg[0] = 32;
    nb_ = false;
    push(ds, d);
}

int Window::loop_next_layer(int l) const {
    const int eff_T = loop_eff_T();
    if (lp_ && l == lp_->core_end - 1 && pass_ + 1 < eff_T) return lp_->core_start;
    return l + 1;
}

bool Window::loop_core_info(int& lo, int& hi, int& passes) const {
    if (!lp_) return false;
    lo = lp_->core_start;
    hi = lp_->core_end;
    passes = lp_->T;
    return true;
}

void Window::loop_cd_fill(int Tn, int64_t pos0) {
    if (!lp_ || lp_->dual) return;
    if (req_cd_omega_ == 0.0f && lp_->rld_mode == 0) return;
    loop_ensure_rows(Tn);
    loop_ensure_m0(Tn);
    float* out = lp_->cd_omega.as<float>();
    if (req_cd_omega_ == 0.0f) {
        for (int t = 0; t < Tn; ++t) out[t] = 0.0f;
        return;
    }
    if (!req_cd_thinking_ || g_loop_cd_think_start < 0 || g_loop_cd_think_end < 0 ||
        g_loop_cd_think_start == g_loop_cd_think_end) {
        for (int t = 0; t < Tn; ++t) out[t] = req_cd_omega_;
        return;
    }
    const float* tf = think_flag_.as<float>();
    const bool do_ramp = pos0 >= 0 && lp_->cd_ramp_at > 0 && lp_->cd_ramp_max > req_cd_omega_;
    const int64_t base_age = do_ramp ? think_age_at(pos0) : 0;
    for (int t = 0; t < Tn; ++t) {
        if (tf[t] <= 0.5f) { out[t] = 0.0f; continue; }
        float w = req_cd_omega_;
        if (do_ramp) {
            const int64_t age = base_age + t;
            if (age > lp_->cd_ramp_at) {
                const float frac = std::min(1.0f, (float) (age - lp_->cd_ramp_at) / 1000.0f);
                w = req_cd_omega_ + frac * (lp_->cd_ramp_max - req_cd_omega_);
            }
        }
        out[t] = w;
    }
}

void Window::loop_cd_apply(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Rbuf, int ntok, int eff_T) {
    LoopA& L = *lp_;
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), 0, eps_};
    mtl::Dispatch d;
    if (eff_T >= 3 && L.rld_mode > 0) {
        d.p = P(L.lib, "loop_rld_cd_per_tok", {}, "loop_rld_cd_per_tok");
        d.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.mprev), mtl::Arg::B(L.m0), mtl::Arg::B(Rbuf),
                  mtl::Arg::B(L.cd_omega), mtl::Arg::V(a), mtl::Arg::V(L.rld_lambda), mtl::Arg::V(L.rld_mode)};
    } else {
        d.p = P(L.lib, "loop_cd_hidden_per_tok", {}, "loop_cd_hidden_per_tok");
        d.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.m0), mtl::Arg::B(Rbuf), mtl::Arg::B(L.cd_omega), mtl::Arg::V(a)};
    }
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}

void Window::loop_prompt_run(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Rbuf, int nT,
                             const std::function<void(int)>& run_layer,
                             const std::function<void(int)>& materialize, bool& pending) {
    const int eff_T = prefill_t1_now_ ? 1 : active_loop_passes();
    if (!lp_ || eff_T <= 1) {
        pass_ = 0;
        for (int l = 0; l < G_NL; ++l) run_layer(l);
        return;
    }
    LoopA& L = *lp_;
    const bool cd = loop_cd_active(eff_T);
    loop_ensure_rows(nT);
    if (cd) loop_ensure_m0(nT);
    if (loop_share_gdn_ > 0 && eff_T >= (loop_share_gdn_ == 1 ? 2 : 3)) loop_ensure_gdn_pscratch();
    ds.reserve(5000);
    pass_ = 0;
    for (int l = 0; l < L.core_end; ++l) {
        run_layer(l);
        if (l == L.core_start - 1) { materialize(l); nb_ = false; loop_copy(ds, Rbuf, L.anchor, nT); }
    }
    materialize(L.core_end - 1);
    if (cd) { nb_ = false; loop_copy(ds, Rbuf, L.m0, nT); }
    for (int pass = 1; pass < eff_T; ++pass) {
        nb_ = false;
        loop_copy(ds, Rbuf, L.mprev, nT);
        pass_ = pass;
        for (int l = L.core_start; l < L.core_end; ++l) {
            if (l == L.core_start) { nb_ = false; loop_entry_on(ds, Rbuf, pass, nT); }
            nb_ = false;
            loop_mixer_on(ds, Rbuf, pass, l - L.core_start, nT);
            nb_ = false;
            pending = false;
            run_layer(l);
            materialize(l);
        }
    }
    if (cd) loop_cd_apply(ds, Rbuf, nT, eff_T);
    pass_ = 0;
    for (int l = L.core_end; l < G_NL; ++l) run_layer(l);
}

// the GDN / QSA state index of layer l on pass pass_ (extra passes: the slots after the model's own)
int Window::loop_gi(int l) const {
    const int base = l - l / G_QI;
    if (!lp_ || pass_ == 0 || loop_share_gdn_ == 1) return base;
    const int eff_p = (loop_share_gdn_ == 2) ? 1 : pass_;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += k % G_QI != G_QI - 1;
    return G_NGDN + (eff_p - 1) * lp_->ngc + r;
}
int Window::loop_core_g_idx(int l) const {
    if (!lp_ || l < lp_->core_start || l >= lp_->core_end || l % G_QI == G_QI - 1) return -1;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += (k % G_QI != G_QI - 1);
    return r;
}
bool Window::loop_gdn_readonly() const {
    return (loop_share_gdn_ == 1 && pass_ >= 1) || (loop_share_gdn_ == 2 && pass_ >= 2);
}
bool Window::loop_gdn_shared_owner(int l) const {
    if (!lp_ || loop_share_gdn_ == 0 || !lp_->core(l)) return false;
    const int eff_T = loop_eff_T();
    if (loop_share_gdn_ == 1) return pass_ == 0 && eff_T >= 2;
    if (loop_share_gdn_ == 2) return pass_ == 1 && eff_T >= 3;
    return false;
}
int Window::loop_qi(int l) const {
    const int base = l / G_QI;
    if (!lp_ || pass_ == 0 || loop_share_qsa_ == 1) return base;
    const int eff_p = (loop_share_qsa_ == 2) ? 1 : pass_;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += k % G_QI == G_QI - 1;
    return G_NL / G_QI + (eff_p - 1) * lp_->nqc + r;
}
int Window::loop_core_q_idx(int l) const {
    if (!lp_ || l < lp_->core_start || l >= lp_->core_end || l % G_QI != G_QI - 1) return -1;
    int r = 0;
    for (int k = lp_->core_start; k < l; ++k) r += (k % G_QI == G_QI - 1);
    return r;
}
int Window::loop_core_q_idx_from_qi(int qi) const {
    if (!lp_ || qi < 0 || qi >= G_NL / G_QI) return -1;
    return loop_core_q_idx(qi * G_QI + G_QI - 1);
}
bool Window::loop_qsa_qonly() const {
    return (loop_share_qsa_ == 1 && pass_ >= 1) || (loop_share_qsa_ == 2 && pass_ >= 2);
}
bool Window::loop_tap_here(int l) const {
    const int eff_T = loop_eff_T();
    return !lp_ || eff_T <= 1 || (lp_->core(l) ? pass_ == eff_T - 1 : pass_ == 0);
}

void Window::loop_clone_pass0_state(int64_t pos0, int Tn) {
    const int eff_T = active_loop_passes();
    if (!lp_ || eff_T <= 1 || Tn <= 0) return;
    LoopA& L = *lp_;
    const size_t k_rb = kv_k_row_b(), v_rb = kv_v_row_b(), sc_rb = kv_sc_row_b();
    const size_t idx_row_b = idx_elem_b() * (size_t) G_ID;
    const int64_t pb0 = pos0 >> 2;
    const int64_t pb1 = (pos0 + Tn - 1) >> 2;
    const size_t p_bytes = (size_t) (pb1 - pb0 + 1) * idx_row_b;
    const size_t p_off = (size_t) pb0 * idx_row_b;
    const int saved_pass = pass_;
    for (int p = 1; p < eff_T; ++p) {
        for (int l = L.core_start; l < L.core_end; ++l) {
            if (l % G_QI != G_QI - 1) {
                pass_ = 0; const int g0 = loop_gi(l);
                pass_ = p; const int gd = loop_gi(l);
                if (gd == g0 || (loop_share_gdn_ == 2 && p > 1)) continue;
                std::memcpy(gst_[(size_t) gd].ptr, gst_[(size_t) g0].ptr, GST_B);
                std::memcpy(ghist_[1 - hp_][(size_t) gd].ptr, ghist_[1 - hp_][(size_t) g0].ptr, HIST_B);
            } else {
                pass_ = 0; const int q0 = loop_qi(l);
                pass_ = p; const int qd = loop_qi(l);
                if (qd == q0 || (loop_share_qsa_ == 2 && p > 1)) continue;
                std::memcpy(tail_[(size_t) qd].ptr, tail_[(size_t) q0].ptr, TAIL_B);
                std::memcpy(dead_[(size_t) qd].ptr, dead_[(size_t) q0].ptr, DEAD_B);
                std::memcpy((uint8_t*) pooled_[(size_t) qd].ptr + p_off, (const uint8_t*) pooled_[(size_t) q0].ptr + p_off, p_bytes);
                if (kv_ssd_) {
                    kv_ssd_->clone_range(q0, qd, pos0, Tn);
                } else {
                    std::memcpy((uint8_t*) kq_[(size_t) qd].ptr + (size_t) pos0 * k_rb,
                                (const uint8_t*) kq_[(size_t) q0].ptr + (size_t) pos0 * k_rb, (size_t) Tn * k_rb);
                    std::memcpy((uint8_t*) vq_[(size_t) qd].ptr + (size_t) pos0 * v_rb,
                                (const uint8_t*) vq_[(size_t) q0].ptr + (size_t) pos0 * v_rb, (size_t) Tn * v_rb);
                    std::memcpy((uint8_t*) ksc_[(size_t) qd].ptr + (size_t) pos0 * sc_rb,
                                (const uint8_t*) ksc_[(size_t) q0].ptr + (size_t) pos0 * sc_rb, (size_t) Tn * sc_rb);
                    std::memcpy((uint8_t*) vsc_[(size_t) qd].ptr + (size_t) pos0 * sc_rb,
                                (const uint8_t*) vsc_[(size_t) q0].ptr + (size_t) pos0 * sc_rb, (size_t) Tn * sc_rb);
                }
            }
        }
    }
    pass_ = saved_pass;
}
int Window::loop_extra_qsa() const {
    if (!lp_ || lp_->T <= 1 || loop_share_qsa_ == 1) return 0;
    if (loop_share_qsa_ == 2) return lp_->nqc;
    return (lp_->T - 1) * lp_->nqc;
}
// every GDN state slot with the physical layer whose weights it runs (fold, the slot lists)
std::vector<std::pair<int, int>> Window::gdn_slots() const {
    std::vector<std::pair<int, int>> v;
    for (int l = 0; l < G_NL; ++l)
        if (l % G_QI != G_QI - 1) v.push_back({l - l / G_QI, l});
    if (lp_ && loop_share_gdn_ != 1) {
        const int max_p = (loop_share_gdn_ == 2) ? std::min(lp_->T, 2) : lp_->T;
        for (int p = 1; p < max_p; ++p) {
            int r = 0;
            for (int l = lp_->core_start; l < lp_->core_end; ++l)
                if (l % G_QI != G_QI - 1) v.push_back({G_NGDN + (p - 1) * lp_->ngc + r++, l});
        }
    }
    return v;
}

// y[t] += B_eff (A x[t]) for the (pass_, l, target) LoRA, when there is one.  x / y: FP32 rows (x_stride, y_stride floats).
void Window::loop_lora(std::vector<mtl::Dispatch>& ds, int l, int t, const mtl::Buffer& x, uint32_t xs, const mtl::Buffer& y,
                       size_t y_off, uint32_t ys, int ntok) {
    if (!lp_) return;
    const LoopA::Lora* q = lp_->find(pass_, l, t);
    if (!q) return;
    struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } a{q->in, q->out, q->rank, xs, ys};
    mtl::Dispatch d1, d2;
    d1.p = P(lp_->lib, "loop_lora_a", {}, "loop_lora_a");
    d1.args = {mtl::Arg::B(x), mtl::Arg::B(lp_->W, q->a), mtl::Arg::B(lp_->tmp), mtl::Arg::V(a)};
    d1.grid[0] = q->rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    nb_ = false;   // after the projection that wrote y (and whatever wrote x)
    push(ds, d1);
    if (lp_->dual && l >= lp_->core_end && (size_t) (l - lp_->core_end) < lp_->cd.size()) {   // the coda: the delta times cd_omega after </think>
        const float cd = lp_->cd[(size_t) (l - lp_->core_end)];
        d2.p = P(lp_->lib, "loop_lora_b_gated", {}, "loop_lora_b_gated");
        d2.args = {mtl::Arg::B(lp_->tmp), mtl::Arg::B(lp_->W, q->b), mtl::Arg::B(y, y_off), mtl::Arg::V(a), mtl::Arg::B(lp_->flag), mtl::Arg::V(cd)};
    } else {
        d2.p = P(lp_->lib, "loop_lora_b", {}, "loop_lora_b");
        d2.args = {mtl::Arg::B(lp_->tmp), mtl::Arg::B(lp_->W, q->b), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
    }
    d2.grid[0] = (q->out + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
// the window rows' after-</think> flags (strata_dual_coda_loop_v1): row t is 1 from the first </think> token of the sequence on.  The sequence's
// first </think> position is kept across windows; a window starting at or before it (a rewind, a new prompt) forgets it first.
void Window::loop_flags(const int32_t* tokens, int Tn, int64_t pos0) {
    if (!lp_ || !lp_->dual) return;
    LoopA& L = *lp_;
    constexpr int32_t kThinkEnd = 248069;
    if (pos0 == 0 || pos0 <= L.close_pos) L.close_pos = INT64_MAX;
    float* f = L.flag.as<float>();
    for (int t = 0; t < Tn; ++t) {
        if (L.close_pos == INT64_MAX && tokens[t] == kThinkEnd) L.close_pos = pos0 + t;
        f[t] = pos0 + t >= L.close_pos ? 1.0f : 0.0f;
    }
}
bool Window::loop_has(int l, int t) const { return lp_ && lp_->find(pass_, l, t) != nullptr; }

// R_ with the last sublayer's pending write applied (gr_norm with apply; its xn_ output unused), as the PLE block does;
// the next layer's first read then must not apply it again (r_live_)
void Window::loop_materialize(std::vector<mtl::Dispatch>& ds, int l, int ntok) {
    if (r_live_) return;
    const gguf::Tensor& tn = T("blk." + std::to_string(l) + ".hc_attn_norm.weight");
    GrArgs a{N, HC, LR, (uint32_t) ntok, 1u, eps_};
    mtl::Dispatch d;
    d.p = P(lib_, k_norm(), {}, k_norm());
    d.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_), mtl::Arg::V(a)};
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
    r_live_ = true;
}
void Window::loop_copy_f32(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, size_t src_off,
                           const mtl::Buffer& dst, size_t dst_off, uint32_t n_floats) {
    mtl::Dispatch d;
    d.p = P(lp_->lib, "loop_copy", {}, "loop_copy");
    d.args = {mtl::Arg::B(src, src_off), mtl::Arg::B(dst, dst_off), mtl::Arg::V(n_floats)};
    d.grid[0] = (n_floats + 255) / 256; d.tg[0] = 256;
    push(ds, d);
}
void Window::loop_gdn_prompt_args(std::vector<mtl::Dispatch>& ds, int l, int gi, int hp,
                                  mtl::Arg& st_arg, mtl::Arg& h_in_arg, mtl::Arg& h_out_arg) {
    if (!lp_ || loop_share_gdn_ <= 0 || !lp_->gdn_save_st.handle) return;
    const int cg = loop_core_g_idx(l);
    if (cg < 0) return;
    if (loop_gdn_shared_owner(l)) {
        nb_ = false;
        loop_copy_f32(ds, gst_[(size_t) gi], 0, lp_->gdn_save_st, (size_t) cg * GST_B, (uint32_t) (GST_B / 4));
        nb_ = true;
        loop_copy_f32(ds, ghist_[hp][(size_t) gi], 0, lp_->gdn_save_hist, (size_t) cg * HIST_B, (uint32_t) (HIST_B / 4));
    } else if (loop_gdn_readonly()) {
        nb_ = false;
        loop_copy_f32(ds, lp_->gdn_save_st, (size_t) cg * GST_B, lp_->gdn_tmp_st, 0, (uint32_t) (GST_B / 4));
        st_arg = mtl::Arg::B(lp_->gdn_tmp_st);
        h_in_arg = mtl::Arg::B(lp_->gdn_save_hist, (size_t) cg * HIST_B);
        h_out_arg = mtl::Arg::B(lp_->gdn_tmp_hist);
    }
}
void Window::loop_fold_shared_gdn(std::vector<mtl::Dispatch>& ds, int hp) {
    if (!lp_ || loop_share_gdn_ <= 0) return;
    const int saved_pass = pass_;
    pass_ = (loop_share_gdn_ == 1) ? 0 : 1;
    nb_ = false;
    for (int l = lp_->core_start; l < lp_->core_end; ++l) {
        if (l % G_QI == G_QI - 1) continue;
        const int gi = loop_gi(l);
        const std::string b = "blk." + std::to_string(l) + ".";
        const size_t o_qkv = (size_t) gi * MAXT * G_CONV * 4, o_ab = (size_t) gi * MAXT * G_HV * 4,
                     o_z = (size_t) gi * MAXT * G_ZV * 4;
        GdnArgs a{G_HK, G_HV, G_CONV, 1u, eps_, 0};
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, 1), "gdn_step#1");
        d.args = {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                  mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                  mtl::Arg::B(ydump_), mtl::Arg::V(a), mtl::Arg::B(ghist_[1 - hp][(size_t) gi])};
        d.grid[0] = G_HV;
        d.tg[0] = 512;
        push(ds, d);
        nb_ = true;
    }
    nb_ = false;
    pass_ = saved_pass;
}
void Window::loop_copy(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, const mtl::Buffer& dst, int ntok) {
    const uint32_t n = (uint32_t) ntok * HC * N;
    mtl::Dispatch d;
    d.p = P(lp_->lib, "loop_copy", {}, "loop_copy");
    d.args = {mtl::Arg::B(src), mtl::Arg::B(dst), mtl::Arg::V(n)};
    d.grid[0] = (n + 255) / 256; d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}
void Window::loop_gnorm(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t w_off, const mtl::Buffer& out, bool rms, int ntok) {
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), 0, eps_};
    const uint32_t has = rms ? 1u : 0u;
    mtl::Dispatch d;
    d.p = P(lp_->lib, "loop_gnorm", {}, "loop_gnorm");
    d.args = {mtl::Arg::B(x), mtl::Arg::B(lp_->W, w_off), mtl::Arg::B(out), mtl::Arg::B(lp_->rms), mtl::Arg::V(a), mtl::Arg::V(has)};
    d.grid[0] = HC; d.grid[1] = (uint32_t) ntok; d.tg[0] = 256;
    push(ds, d);
}
// Rbuf = WorkspaceEntry(anchor, m_prev) for extra pass p (1..T-1)
void Window::loop_entry_on(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Rbuf, int p, int ntok) {
    LoopA& L = *lp_;
    if (L.dual) {   // every extra pass restarts from the core's input state (the trainer's R_entries[12])
        loop_copy(ds, L.anchor, Rbuf, ntok);
        return;
    }
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), (uint32_t) L.entry_rank, eps_};
    nb_ = false;
    loop_gnorm(ds, L.mprev, L.we_ns, L.ns, false, ntok);
    nb_ = true;   // beside: the two norms are independent
    loop_gnorm(ds, L.anchor, L.we_na, L.na, true, ntok);
    static const bool loop_mm = [] { const char* e = std::getenv("STRATA_METAL_LOOP_MM"); return !(e && std::string(e) == "0"); }();
    const int mmlib = pg_ ? pg_->lib : pb_.lib;
    const bool use_mm = loop_mm && ntok >= 32 && mmlib >= 0;
    mtl::Dispatch d1, d2;
    if (use_mm) {
        PgGemm ga{ntok, L.entry_rank, HC * N, 0};
        d1.p = P(mmlib, "gemm_f32_ws_64_64_4", {}, "pg:gemm_f32_ws_64_64_4");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.na), mtl::Arg::B(L.W, L.we_a), mtl::Arg::B(L.tmp), mtl::Arg::V(ga)};
        d1.grid[0] = (uint32_t) (L.entry_rank + 63) / 64; d1.grid[1] = (uint32_t) (ntok + 63) / 64; d1.tg[0] = 128;
    } else {
        d1.p = P(L.lib, "loop_ws_a", {}, "loop_ws_a");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.na), mtl::Arg::B(L.W, L.we_a), mtl::Arg::B(L.tmp), mtl::Arg::V(a)};
        d1.grid[0] = (uint32_t) L.entry_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    }
    nb_ = false;
    push(ds, d1);
    if (L.v4 && L.rms_mode != 0u) {
        mtl::Dispatch db, rn, rd, bl;
        if (use_mm) {
            PgGemm gb{ntok, HC * N, L.entry_rank, 0};
            db.p = P(mmlib, "gemm_f32_64_64_4", {}, "pg:gemm_f32_64_64_4");
            db.args = {mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, L.we_b), mtl::Arg::B(L.na), mtl::Arg::V(gb)};
            db.grid[0] = (uint32_t) (HC * N + 63) / 64; db.grid[1] = (uint32_t) (ntok + 63) / 64; db.tg[0] = 128;
        } else {
            db.p = P(L.lib, "loop_delta_b", {}, "loop_delta_b");
            db.args = {mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, L.we_b), mtl::Arg::B(L.na), mtl::Arg::V(a)};
            db.grid[0] = (uint32_t) (HC * N + 255) / 256; db.grid[1] = (uint32_t) ntok; db.tg[0] = 256;
        }
        nb_ = false;
        push(ds, db);
        rn.p = P(L.lib, "loop_stream_rms", {}, "loop_stream_rms");
        rn.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.rms_ns), mtl::Arg::V(a)};
        rn.grid[0] = HC; rn.grid[1] = (uint32_t) ntok; rn.tg[0] = 256;
        nb_ = false;
        push(ds, rn);
        rd.p = P(L.lib, "loop_stream_rms", {}, "loop_stream_rms");
        rd.args = {mtl::Arg::B(L.na), mtl::Arg::B(L.rms_d), mtl::Arg::V(a)};
        rd.grid[0] = HC; rd.grid[1] = (uint32_t) ntok; rd.tg[0] = 256;
        nb_ = true;
        push(ds, rd);
        const uint32_t mode = L.rms_mode;
        bl.p = P(L.lib, "loop_ws_blend_v4", {}, "loop_ws_blend_v4");
        bl.args = {mtl::Arg::B(L.anchor), mtl::Arg::B(L.ns), mtl::Arg::B(L.na), mtl::Arg::B(L.rms),
                   mtl::Arg::B(L.rms_ns), mtl::Arg::B(L.rms_d), mtl::Arg::B(L.W, L.we_gs[(size_t) p - 1]),
                   mtl::Arg::B(L.W, L.we_gm[(size_t) p - 1]), mtl::Arg::B(Rbuf), mtl::Arg::V(a), mtl::Arg::V(mode)};
        bl.grid[0] = (uint32_t) (HC * N + 255) / 256; bl.grid[1] = (uint32_t) ntok; bl.tg[0] = 256;
        nb_ = false;
        push(ds, bl);
        return;
    }
    d2.p = P(L.lib, "loop_ws_comb", {}, "loop_ws_comb");
    d2.args = {mtl::Arg::B(L.anchor), mtl::Arg::B(L.ns), mtl::Arg::B(L.rms), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, L.we_b),
               mtl::Arg::B(L.W, L.we_gs[(size_t) p - 1]), mtl::Arg::B(L.W, L.we_gm[(size_t) p - 1]), mtl::Arg::B(Rbuf), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
void Window::loop_entry(std::vector<mtl::Dispatch>& ds, int p, int ntok) { loop_entry_on(ds, R_, p, ntok); }

// Rbuf = CrossPassMixer_step(Rbuf, m_prev) for extra pass p
void Window::loop_mixer_on(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& Rbuf, int p, int step, int ntok) {
    LoopA& L = *lp_;
    const LoopA::Mix& m = L.mix[(size_t) step];
    if (!m.active) return;
    struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } a{N, HC, (uint32_t) (HC * N), (uint32_t) L.mixer_rank, eps_};
    if (L.dual) {   // R = x + sigmoid(gate) * up(silu(down(rms(m_prev - x) * (1 + norm)))), eps 1e-6
        struct { uint32_t n_embd, hc, hc_dim, rank; float eps; } da{N, HC, (uint32_t) (HC * N), (uint32_t) L.mixer_rank, 1e-6f};
        nb_ = false;
        mtl::Dispatch n1;
        n1.p = P(L.lib, "loop_dual_norm", {}, "loop_dual_norm");
        n1.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.mprev), mtl::Arg::B(L.W, m.norm), mtl::Arg::B(L.ns), mtl::Arg::V(da)};
        n1.grid[0] = 1; n1.grid[1] = (uint32_t) ntok; n1.tg[0] = 256;
        push(ds, n1);
        mtl::Dispatch d1, ds1, d2;
        struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } la{(uint32_t) (HC * N), 0, (uint32_t) L.mixer_rank, (uint32_t) (HC * N), 0};
        d1.p = P(L.lib, "loop_lora_a", {}, "loop_lora_a");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.W, m.a), mtl::Arg::B(L.tmp), mtl::Arg::V(la)};
        d1.grid[0] = (uint32_t) L.mixer_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
        push(ds, d1);
        const uint32_t nsil = (uint32_t) (ntok * L.mixer_rank);
        ds1.p = P(L.lib, "loop_silu", {}, "loop_silu");
        ds1.args = {mtl::Arg::B(L.tmp), mtl::Arg::V(nsil)};
        ds1.grid[0] = (nsil + 255) / 256; ds1.tg[0] = 256;
        push(ds, ds1);
        d2.p = P(L.lib, "loop_mix_comb", {}, "loop_mix_comb");
        d2.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.W, m.g[(size_t) p - 1]),
                   mtl::Arg::B(L.W, m.dk[(size_t) p - 1]), mtl::Arg::B(Rbuf), mtl::Arg::V(a)};
        d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
        push(ds, d2);
        return;
    }
    nb_ = false;
    loop_gnorm(ds, L.mprev, m.norm, L.ns, false, ntok);
    static const bool loop_mm = [] { const char* e = std::getenv("STRATA_METAL_LOOP_MM"); return !(e && std::string(e) == "0"); }();
    const int mmlib = pg_ ? pg_->lib : pb_.lib;
    const bool use_mm = loop_mm && ntok >= 32 && mmlib >= 0;
    mtl::Dispatch d1, d2;
    struct { uint32_t in_dim, out_dim, rank, x_stride, y_stride; } la{(uint32_t) (HC * N), 0, (uint32_t) L.mixer_rank, (uint32_t) (HC * N), 0};
    if (use_mm) {
        PgGemm ga{ntok, L.mixer_rank, HC * N, 0};
        d1.p = P(mmlib, "gemm_f32_64_64_4", {}, "pg:gemm_f32_64_64_4");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.W, m.a), mtl::Arg::B(L.tmp), mtl::Arg::V(ga)};
        d1.grid[0] = (uint32_t) (L.mixer_rank + 63) / 64; d1.grid[1] = (uint32_t) (ntok + 63) / 64; d1.tg[0] = 128;
    } else {
        d1.p = P(L.lib, "loop_lora_a", {}, "loop_lora_a");
        d1.args = {mtl::Arg::B(L.ns), mtl::Arg::B(L.W, m.a), mtl::Arg::B(L.tmp), mtl::Arg::V(la)};
        d1.grid[0] = (uint32_t) L.mixer_rank; d1.grid[1] = (uint32_t) ntok; d1.tg[0] = 256;
    }
    nb_ = false;
    push(ds, d1);
    if (L.v4 && (L.rms_mode & 2u) != 0u) {
        mtl::Dispatch db, rx, rd, bl;
        if (use_mm) {
            PgGemm gb{ntok, HC * N, L.mixer_rank, 0};
            db.p = P(mmlib, "gemm_f32_64_64_4", {}, "pg:gemm_f32_64_64_4");
            db.args = {mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.na), mtl::Arg::V(gb)};
            db.grid[0] = (uint32_t) (HC * N + 63) / 64; db.grid[1] = (uint32_t) (ntok + 63) / 64; db.tg[0] = 128;
        } else {
            db.p = P(L.lib, "loop_delta_b", {}, "loop_delta_b");
            db.args = {mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.na), mtl::Arg::V(a)};
            db.grid[0] = (uint32_t) (HC * N + 255) / 256; db.grid[1] = (uint32_t) ntok; db.tg[0] = 256;
        }
        nb_ = false;
        push(ds, db);
        rx.p = P(L.lib, "loop_stream_rms", {}, "loop_stream_rms");
        rx.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.rms), mtl::Arg::V(a)};
        rx.grid[0] = HC; rx.grid[1] = (uint32_t) ntok; rx.tg[0] = 256;
        nb_ = false;
        push(ds, rx);
        rd.p = P(L.lib, "loop_stream_rms", {}, "loop_stream_rms");
        rd.args = {mtl::Arg::B(L.na), mtl::Arg::B(L.rms_d), mtl::Arg::V(a)};
        rd.grid[0] = HC; rd.grid[1] = (uint32_t) ntok; rd.tg[0] = 256;
        nb_ = true;
        push(ds, rd);
        const uint32_t mode = L.rms_mode;
        bl.p = P(L.lib, "loop_mix_blend_v4", {}, "loop_mix_blend_v4");
        bl.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.na), mtl::Arg::B(L.rms), mtl::Arg::B(L.rms_d),
                   mtl::Arg::B(L.W, m.g[(size_t) p - 1]), mtl::Arg::B(L.W, m.dk[(size_t) p - 1]),
                   mtl::Arg::B(Rbuf), mtl::Arg::V(a), mtl::Arg::V(mode)};
        bl.grid[0] = (uint32_t) (HC * N + 255) / 256; bl.grid[1] = (uint32_t) ntok; bl.tg[0] = 256;
        nb_ = false;
        push(ds, bl);
        return;
    }
    d2.p = P(L.lib, "loop_mix_comb", {}, "loop_mix_comb");
    d2.args = {mtl::Arg::B(Rbuf), mtl::Arg::B(L.tmp), mtl::Arg::B(L.W, m.b), mtl::Arg::B(L.W, m.g[(size_t) p - 1]),
               mtl::Arg::B(L.W, m.dk[(size_t) p - 1]), mtl::Arg::B(Rbuf), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) (HC * N + 255) / 256; d2.grid[1] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);
}
void Window::loop_mixer(std::vector<mtl::Dispatch>& ds, int p, int step, int ntok) { loop_mixer_on(ds, R_, p, step, ntok); }

// layers 1..NL-1 of a window, looped: prelude and core pass 0, the extra core passes, optional LoopCD-Hidden, the coda
void Window::loop_layers(std::vector<mtl::Dispatch>& ds, int Tn, int64_t pos0) {
    const int eff_T = loop_eff_T();
    if (!lp_ || eff_T <= 1) {
        pass_ = 0;
        for (int l = 1; l < G_NL; ++l) layer(ds, l, Tn, pos0);
        return;
    }
    LoopA& L = *lp_;
    const bool cd = loop_cd_active(eff_T);
    if (cd || L.diag || L.dyn_t2_on) loop_ensure_m0(Tn);
    pass_ = 0;
    for (int l = 1; l < L.core_end; ++l) {
        layer(ds, l, Tn, pos0);
        if (l == L.core_start - 1) { loop_materialize(ds, l, Tn); loop_copy(ds, R_, L.anchor, Tn); }
    }
    loop_materialize(ds, L.core_end - 1, Tn);
    if (cd || L.diag || L.dyn_t2_on) loop_copy(ds, R_, L.m0, Tn);
    for (int p = 1; p < eff_T; ++p) {
        loop_copy(ds, R_, L.mprev, Tn);
        pass_ = p;
        for (int l = L.core_start; l < L.core_end; ++l) {
            if (l == L.core_start) loop_entry(ds, p, Tn);
            loop_mixer(ds, p, l - L.core_start, Tn);
            r_live_ = true;   // R_ is whole (the mixer wrote it): the layer's first read applies nothing
            layer(ds, l, Tn, pos0);
            loop_materialize(ds, l, Tn);
        }
    }
    if (Tn == 1 && !rows_ && loop_share_gdn_ > 0 && eff_T >= (loop_share_gdn_ == 1 ? 2 : 3))
        loop_fold_shared_gdn(ds, hp_);
    if ((L.diag || L.dyn_t2_on) && eff_T >= 3 && L.m2_diag.handle) loop_copy(ds, R_, L.m2_diag, Tn);
    if (cd) loop_cd_apply(ds, R_, Tn, eff_T);
    pass_ = 0;
    for (int l = L.core_end; l < G_NL; ++l) layer(ds, l, Tn, pos0);
}

bool Window::loop_dyn_t2_want(int64_t pos0) {
    if (!lp_) return false;
    LoopA& L = *lp_;
    if (L.think_t2_at > 0 && loop_share_gdn_ == 1 && loop_share_qsa_ == 1 && think_age_at(pos0) >= L.think_t2_at) {
        ++L.dyn_t2_wins_total;
        ++L.dyn_t2_wins_demoted;
        ++L.think_t2_wins;
        return true;
    }
    if (!L.dyn_t2_on) return false;
    if (pos0 <= L.dyn_t2_last_pos) {   // rewind / new prompt resets controller cleanly
        L.dyn_t2_t3_seen = 0;
        L.dyn_t2_since_probe = 0;
        L.dyn_t2_demoted = false;
        L.dyn_t2_ema_cos = 0.0;
    }
    L.dyn_t2_last_pos = pos0;
    ++L.dyn_t2_wins_total;
    if (L.dyn_t2_t3_seen < 2) return false;   // 2-window T=3 warmup
    if (!L.dyn_t2_demoted) return false;
    if (++L.dyn_t2_since_probe >= L.dyn_t2_probe) {
        L.dyn_t2_since_probe = 0;
        return false;   // periodic T=3 probe window to detect renewed convergent reasoning
    }
    ++L.dyn_t2_wins_demoted;
    return true;
}

void Window::loop_dyn_t2_update(int Tn, int64_t) {
    if (!lp_ || !lp_->dyn_t2_on || dyn_t2_active_ || adaptive_t1_) return;
    if (loop_eff_T() < 3 || !lp_->m0.handle || !lp_->mprev.handle || !lp_->m2_diag.handle) return;
    LoopA& L = *lp_;
    const size_t hd = (size_t) HC * N;
    const float* r0 = L.m0.as<float>();
    const float* r1 = L.mprev.as<float>();
    const float* r2 = L.m2_diag.as<float>();
    double sum_cos = 0.0;
    for (int t = 0; t < Tn; ++t) {
        const float* p0 = r0 + (size_t) t * hd;
        const float* p1 = r1 + (size_t) t * hd;
        const float* p2 = r2 + (size_t) t * hd;
        double d1n = 0, d2n = 0, d12 = 0;
        for (size_t i = 0; i < hd; ++i) {
            const double d1 = p1[i] - p0[i], d2 = p2[i] - p1[i];
            d1n += d1 * d1; d2n += d2 * d2; d12 += d1 * d2;
        }
        sum_cos += d12 / std::sqrt(std::max(d1n * d2n, 1e-12));
    }
    const double mean_cos = sum_cos / std::max(1, Tn);
    if (L.dyn_t2_t3_seen == 0) L.dyn_t2_ema_cos = mean_cos;
    else L.dyn_t2_ema_cos = 0.65 * L.dyn_t2_ema_cos + 0.35 * mean_cos;
    ++L.dyn_t2_t3_seen;
    if (L.dyn_t2_t3_seen >= 2) {
        if (!L.dyn_t2_demoted && L.dyn_t2_ema_cos < (double) L.dyn_t2_thresh) {
            L.dyn_t2_demoted = true;
            L.dyn_t2_since_probe = 0;
        } else if (L.dyn_t2_demoted && L.dyn_t2_ema_cos > (double) L.dyn_t2_thresh + 0.03) {
            L.dyn_t2_demoted = false;
        }
    }
}

void Window::loop_dyn_t2_report(FILE* f) const {
    if (!lp_ || (!lp_->dyn_t2_on && lp_->think_t2_at <= 0) || lp_->dyn_t2_wins_total <= 0) return;
    std::fprintf(f, "stream dyn-T2           demoted %lld / %lld thinking windows (%.1f%%, mid_think=%lld, ema_cos=%.4f, thresh=%.3f)\n",
                 (long long) lp_->dyn_t2_wins_demoted, (long long) lp_->dyn_t2_wins_total,
                 100.0 * (double) lp_->dyn_t2_wins_demoted / (double) lp_->dyn_t2_wins_total,
                 (long long) lp_->think_t2_wins, lp_->dyn_t2_ema_cos, lp_->dyn_t2_thresh);
}

void Window::loop_dyn_t2_counts(int64_t& dem, int64_t& tot, int64_t& mid) const {
    if (!lp_) { dem = tot = mid = 0; return; }
    dem = lp_->dyn_t2_wins_demoted;
    tot = lp_->dyn_t2_wins_total;
    mid = lp_->think_t2_wins;
}

bool Window::loop_diag_active() const { return lp_ != nullptr && lp_->diag; }

void Window::loop_diag_route(std::vector<mtl::Dispatch>& ds, int l, int ntok) {
    LoopA& L = *lp_;
    if (!L.diag || !L.core(l) || pass_ < 0 || pass_ >= 3 || !L.diag_ids.handle) return;
    const int ncore = L.core_end - L.core_start;
    const size_t off = (size_t) (pass_ * ncore + (l - L.core_start)) * MAXT * TOPK * 4;
    const uint32_t n = (uint32_t) (ntok * TOPK);
    mtl::Dispatch d1, d2;
    d1.p = P(L.lib, "loop_copy", {}, "loop_copy");
    d1.args = {mtl::Arg::B(ids_), mtl::Arg::B(L.diag_ids, off), mtl::Arg::V(n)};
    d1.grid[0] = (n + 255) / 256; d1.tg[0] = 256;
    nb_ = false;
    push(ds, d1);
    d2.p = d1.p;
    d2.args = {mtl::Arg::B(wts_), mtl::Arg::B(L.diag_wts, off), mtl::Arg::V(n)};
    d2.grid[0] = (n + 255) / 256; d2.tg[0] = 256;
    nb_ = true;
    push(ds, d2);
}

void Window::loop_diag_record(int Tn, int64_t pos0) {
    if (!lp_ || !lp_->diag) return;
    const int eff_T = loop_eff_T();
    if (eff_T < 3) return;
    LoopA& L = *lp_;
    if (L.diag_pos_base < 0 || pos0 < L.diag_pos_base) L.diag_pos_base = pos0;
    const size_t hd = (size_t) HC * N;
    const float* r0 = L.m0.as<float>();
    const float* r1 = L.mprev.as<float>();
    const float* r2 = L.m2_diag.as<float>();
    for (int t = 0; t < Tn; ++t) {
        const float* p0 = r0 + (size_t) t * hd;
        const float* p1 = r1 + (size_t) t * hd;
        const float* p2 = r2 + (size_t) t * hd;
        double n0 = 0, n1 = 0, n2 = 0, d1n = 0, d2n = 0, d12 = 0, dot01 = 0, dot12 = 0;
        for (size_t i = 0; i < hd; ++i) {
            const double a = p0[i], b = p1[i], c = p2[i];
            const double d1 = b - a, d2 = c - b;
            n0 += a * a; n1 += b * b; n2 += c * c;
            d1n += d1 * d1; d2n += d2 * d2; d12 += d1 * d2;
            dot01 += a * b; dot12 += b * c;
        }
        const double rel1 = std::sqrt(d1n / std::max(n0, 1e-12));
        const double rel2 = std::sqrt(d2n / std::max(n1, 1e-12));
        const double ratio = std::sqrt(d2n / std::max(d1n, 1e-12));
        const double cos12 = d12 / std::sqrt(std::max(d1n * d2n, 1e-12));
        const double r01 = dot01 / std::sqrt(std::max(n0 * n1, 1e-12));
        const double r12 = dot12 / std::sqrt(std::max(n1 * n2, 1e-12));
        ++L.diag_toks;
        if (cos12 < 0.0) ++L.diag_neg_cos;
        L.diag_rel1 += rel1; L.diag_rel2 += rel2; L.diag_ratio += ratio;
        L.diag_cos12 += cos12; L.diag_r01 += r01; L.diag_r12 += r12;
        const int64_t age = (pos0 + t) - L.diag_pos_base;
        const int bi = age < 16 ? 0 : (age < 48 ? 1 : (age < 128 ? 2 : 3));
        auto& bk = L.diag_bkt[bi];
        ++bk.n; if (cos12 < 0.0) ++bk.neg;
        bk.rel1 += rel1; bk.rel2 += rel2; bk.ratio += ratio; bk.cos12 += cos12;
    }
    const int ncore = std::min(32, L.core_end - L.core_start);
    const int* dids = L.diag_ids.as<int>();
    const float* dwts = L.diag_wts.as<float>();
    for (int t = 0; t < Tn; ++t) {
        ++L.diag_route_toks;
        for (int s = 0; s < ncore; ++s) {
            const int* e0 = dids + (size_t) ((0 * ncore + s) * MAXT * TOPK + t * TOPK);
            const int* e1 = dids + (size_t) ((1 * ncore + s) * MAXT * TOPK + t * TOPK);
            const int* e2 = dids + (size_t) ((2 * ncore + s) * MAXT * TOPK + t * TOPK);
            int c01 = 0, c12 = 0, c02 = 0;
            for (int i = 0; i < TOPK; ++i) {
                for (int j = 0; j < TOPK; ++j) {
                    if (e0[i] == e1[j]) ++c01;
                    if (e1[i] == e2[j]) ++c12;
                    if (e0[i] == e2[j]) ++c02;
                }
            }
            L.diag_ov01[s] += (double) c01 / TOPK;
            L.diag_ov12[s] += (double) c12 / TOPK;
            L.diag_ov02[s] += (double) c02 / TOPK;
            if (e0[0] == e1[0]) L.diag_t1_01[s] += 1.0;
            if (e1[0] == e2[0]) L.diag_t1_12[s] += 1.0;
            for (int p = 0; p < 3; ++p) {
                const float* w = dwts + (size_t) ((p * ncore + s) * MAXT * TOPK + t * TOPK);
                double top4 = 0, tail4 = 0, tail2 = 0;
                for (int k = 0; k < TOPK; ++k) {
                    if (k < 4) top4 += w[k];
                    if (k >= TOPK - 4) tail4 += w[k];
                    if (k >= TOPK - 2) tail2 += w[k];
                }
                L.diag_wtop4[p] += top4;
                L.diag_wtail4[p] += tail4;
                L.diag_wtail2[p] += tail2;
            }
        }
    }
    ++L.diag_wins;
    if (L.diag_wins == 8 || L.diag_wins == 24 || L.diag_wins % 32 == 0) {
        const double nt = (double) std::max<int64_t>(1, L.diag_toks);
        const double rt = (double) std::max<int64_t>(1, L.diag_route_toks);
        double ov01 = 0, ov12 = 0, ov02 = 0, t1_01 = 0, t1_12 = 0;
        for (int s = 0; s < ncore; ++s) {
            ov01 += L.diag_ov01[s]; ov12 += L.diag_ov12[s]; ov02 += L.diag_ov02[s];
            t1_01 += L.diag_t1_01[s]; t1_12 += L.diag_t1_12[s];
        }
        ov01 /= (rt * ncore); ov12 /= (rt * ncore); ov02 /= (rt * ncore);
        t1_01 /= (rt * ncore); t1_12 /= (rt * ncore);
        std::fprintf(stderr,
            "LOOP_DIAG win=%lld toks=%lld | rel1=%.4f rel2=%.4f ratio(d2/d1)=%.4f cos(d2,d1)=%.4f neg_cos=%.1f%% | cos(R0,R1)=%.5f cos(R1,R2)=%.5f\n",
            (long long) L.diag_wins, (long long) L.diag_toks,
            L.diag_rel1 / nt, L.diag_rel2 / nt, L.diag_ratio / nt, L.diag_cos12 / nt,
            100.0 * (double) L.diag_neg_cos / nt, L.diag_r01 / nt, L.diag_r12 / nt);
        const char* bnames[4] = {"0..15", "16..47", "48..127", "128+"};
        for (int bi = 0; bi < 4; ++bi) {
            const auto& bk = L.diag_bkt[bi];
            if (bk.n > 0)
                std::fprintf(stderr, "  LOOP_DIAG_BKT[%s] n=%lld rel1=%.4f rel2=%.4f ratio=%.4f cos12=%.4f neg=%.1f%%\n",
                             bnames[bi], (long long) bk.n, bk.rel1 / bk.n, bk.rel2 / bk.n, bk.ratio / bk.n,
                             bk.cos12 / bk.n, 100.0 * (double) bk.neg / bk.n);
        }
        const double rtot = rt * ncore;
        std::fprintf(stderr,
            "  LOOP_DIAG_MOE ov01=%.3f ov12=%.3f ov02=%.3f | top1_01=%.3f top1_12=%.3f | w_top4=(%.3f,%.3f,%.3f) w_tail4=(%.3f,%.3f,%.3f) w_tail2=(%.3f,%.3f,%.3f)\n",
            ov01, ov12, ov02, t1_01, t1_12,
            L.diag_wtop4[0] / rtot, L.diag_wtop4[1] / rtot, L.diag_wtop4[2] / rtot,
            L.diag_wtail4[0] / rtot, L.diag_wtail4[1] / rtot, L.diag_wtail4[2] / rtot,
            L.diag_wtail2[0] / rtot, L.diag_wtail2[1] / rtot, L.diag_wtail2[2] / rtot);
        // Cross-loop GDN state cosine similarity across all 12 core GDN layers
        const int saved_pass = pass_;
        double g_c01 = 0, g_c12 = 0, g_c02 = 0, g_rel12 = 0, g_min12 = 1.0;
        int ng = 0;
        const size_t nels = GST_B / 4;
        for (int l = L.core_start; l < L.core_end; ++l) {
            if (l % G_QI == G_QI - 1) continue;
            pass_ = 0; const int g0 = loop_gi(l);
            pass_ = 1; const int g1 = loop_gi(l);
            pass_ = 2; const int g2 = loop_gi(l);
            const float* s0 = gst_[(size_t) g0].as<float>();
            const float* s1 = gst_[(size_t) g1].as<float>();
            const float* s2 = gst_[(size_t) g2].as<float>();
            double a0 = 0, a1 = 0, a2 = 0, d01 = 0, d12 = 0, d02 = 0, diff12 = 0;
            for (size_t i = 0; i < nels; ++i) {
                const double v0 = s0[i], v1 = s1[i], v2 = s2[i];
                a0 += v0 * v0; a1 += v1 * v1; a2 += v2 * v2;
                d01 += v0 * v1; d12 += v1 * v2; d02 += v0 * v2;
                const double dd = v2 - v1; diff12 += dd * dd;
            }
            const double c01 = d01 / std::sqrt(std::max(a0 * a1, 1e-12));
            const double c12 = d12 / std::sqrt(std::max(a1 * a2, 1e-12));
            const double c02 = d02 / std::sqrt(std::max(a0 * a2, 1e-12));
            const double rl12 = std::sqrt(diff12 / std::max(a1, 1e-12));
            g_c01 += c01; g_c12 += c12; g_c02 += c02; g_rel12 += rl12;
            g_min12 = std::min(g_min12, c12);
            ++ng;
        }
        pass_ = saved_pass;
        if (ng > 0)
            std::fprintf(stderr, "  LOOP_DIAG_GDN(%d layers) cos(S0,S1)=%.5f cos(S1,S2)=%.5f (min=%.5f) cos(S0,S2)=%.5f relL2(S2-S1)=%.4f\n",
                         ng, g_c01 / ng, g_c12 / ng, g_min12, g_c02 / ng, g_rel12 / ng);
    }
    if (L.dyn_t2_on && L.dyn_t2_wins_total > 0 && (L.dyn_t2_wins_total % 16 == 0))
        std::fprintf(stderr, "strata metal: dyn-T2 demoted %lld/%lld thinking windows (%.1f%%, ema_cos=%.4f)\n",
                     (long long) L.dyn_t2_wins_demoted, (long long) L.dyn_t2_wins_total,
                     100.0 * (double) L.dyn_t2_wins_demoted / (double) L.dyn_t2_wins_total, L.dyn_t2_ema_cos);
}

