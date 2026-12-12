// Compare per-token cross-pass attention with an independent FP64 softmax on CPU.
// Test the actual Metal projections on both K4 (Hadamard) and plain QSA.
#include "mtl_rt.h"
#include "engine/geo.h"
#include "engine/msl_libs.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using namespace strata_metal::geo;
using mtl::Arg;
constexpr int T = 8, START = 2, NT = T - START;
constexpr int STRIDE = ((BUD + 63) / 64) * QH * (QD + 2);
struct Qsa { uint32_t pos, base, cells, count; float eps; };
void rotate(float* x) {
    for (int k = 1; k < QD; k *= 2)
        for (int i = 0; i < QD; i += 2 * k)
            for (int j = i; j < i + k; ++j) {
                const float a = x[j], b = x[j + k];
                x[j] = a + b; x[j + k] = a - b;
            }
    for (int j = 0; j < QD; ++j) x[j] /= 16;
}

bool check(bool k4) {
    mtl::Context cx;
    auto spec = strata_metal::lib_qsa(false, k4);
    int lib = cx.compile(spec.files, spec.prelude);
    auto save = cx.pipeline(lib, "qsa_molt_save", mtl::Constants().b(24, true));
    auto fold = cx.pipeline(lib, "qsa_molt_fold");
    auto alloc = [&](size_t n) { return cx.alloc(n * sizeof(float)); };
    auto k = alloc(T * KV), v = alloc(T * KV), kn = alloc(QD), q = alloc(T * QOUT);
    auto cs = alloc(32 * 64), tab = alloc(32 * 3), mem = alloc(T * 8 * KV), part = alloc(NT * STRIDE);
    std::vector<float> ref(T * 8 * KV);
    for (int i = 0; i < QD; ++i) kn.as<float>()[i] = 1.f + i * 0.001f;
    for (int i = 0; i < 32 * 3; ++i) tab.as<int>()[i] = i % 32;
    for (int i = 0; i < 32 * 32; ++i) {
        cs.as<float>()[2*i] = std::cos(i * 0.037);
        cs.as<float>()[2*i+1] = std::sin(i * 0.037);
    }
    Qsa a{7, 0, 32, T, 1e-6f};
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < T; ++t) for (int g = 0; g < QKV; ++g) {
            float* row = ref.data() + (t * 8 + r * 2) * KV + g * QD;
            double ss = 0;
            for (int j = 0; j < QD; ++j) {
                int i = t * KV + g * QD + j;
                row[j] = k.as<float>()[i] = std::sin(i * 0.031 + r);
                row[KV+j] = v.as<float>()[i] = std::cos(i * 0.017 + r);
                ss += row[j] * row[j];
            }
            for (int j = 0; j < QD; ++j) row[j] *= kn.as<float>()[j] / std::sqrt(ss / QD + a.eps);
            for (int j = 0; j < 32; ++j) {
                int p = tab.as<int>()[(7+t)*3+j%3];
                auto c = cs.as<float>() + 2*(p*32+j);
                float u = row[j], w = row[j+32];
                row[j] = u*c[0]-w*c[1]; row[j+32] = u*c[1]+w*c[0];
            }
            if (k4) { rotate(row); rotate(row+KV); }
        }
        mtl::Dispatch d;
        d.p = &save; d.grid[0] = QKV; d.grid[1] = T; d.tg[0] = 256;
        d.args = {Arg::B(k),Arg::B(v),Arg::B(kn),Arg::B(cs),Arg::B(tab),Arg::B(mem,r*2*KV*4),Arg::V(a)};
        cx.run_graph({d});
    }
    double worst = 0;
    auto compare = [&](double val, double expected) {
        if (!std::isfinite(val)) worst = 1e6;
        else worst = std::max(worst, std::abs(val-expected));
    };
    for (size_t i = 0; i < ref.size(); ++i) compare(mem.as<float>()[i],ref[i]);
    for (int i = 0; i < T * QOUT; ++i) q.as<float>()[i] = std::sin(i * 0.033);
    for (unsigned slot = 0; slot < 4; ++slot) {
        std::fill_n(part.as<float>(), NT * STRIDE, 1.25f);
        for (int t = 0; t < NT; ++t) for (int h = 0; h < QH; ++h) {
            auto o = part.as<float>() + t*STRIDE + h*(QD+2);
            o[QD] = t - 2; o[QD+1] = 2;
        }
        mtl::Dispatch d;
        d.p = &fold; d.grid[0] = QH; d.grid[1] = NT; d.tg[0] = 32;
        d.args = {Arg::B(q, START*QOUT*4), Arg::B(mem, START*8*KV*4), Arg::B(part), Arg::V(slot)};
        cx.run_graph({d});
        for (int t = 0; t < NT; ++t) for (int h = 0; h < QH; ++h) {
            auto o = part.as<float>() + t*STRIDE + h*(QD+2);
            const int g = h / (QH / QKV);
            double z = 2*std::exp(t-2.), y[QD];
            std::fill_n(y, QD, 1.25*std::exp(t-2.));
            for (unsigned r = 0; r < 4; ++r) if (slot != r) {
                auto key = ref.data()+((t+START)*8+2*r)*KV+g*QD;
                double dot = 0;
                for (int j = 0; j < QD; ++j) dot += key[j]*q.as<float>()[((t+START)*QH+h)*QD+j];
                double w = std::exp(dot/16) / 8;
                z += w;
                for (int j = 0; j < QD; ++j) y[j] += w*key[KV+j];
            }
            compare(o[QD]+std::log(o[QD+1]), std::log(z));
            for (int j = 0; j < QD; ++j) compare(o[j]/o[QD+1],y[j]/z);
            compare(o[QH*(QD+2)],1.25);
        }
    }
    std::printf("sparse MoLT-R k4=%d max abs error %.6g\n", k4, worst);
    return worst < 0.0001;
}
}
int main() { return check(false) && check(true) ? 0 : 1; }
