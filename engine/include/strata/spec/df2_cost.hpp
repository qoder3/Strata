#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::spec {
// Request-independent timings only. No token IDs, logits or text are retained.
// The Metal drafter produces a whole block. Select a prefix for the existing
// verifier, never change the target's acceptance rule or the expert routing.
class Df2Cost {
    struct Price {
        int n = 0;
        double elapsed = 0, wait = 0;
        void add(double ms, double stall) {
            if (!(ms > 0 && ms < 5000 && stall >= 0 && stall <= ms)) return;
            if (n && ms > elapsed * 4) return;
            double w = 1. / std::min(++n, 32);
            elapsed += w * (ms - elapsed);
            wait += w * (stall - wait);
        }
        double predicted(double pressure) const {
            // Only rescale the part spent blocked on expert I/O.
            return elapsed + wait * (pressure - 1.);
        }
    };
    struct Bucket {
        Price prices[9];
        double recent_stall = 0, avg_stall = 0;
        int samples = 0;
    } cost_[3][3]{};
    static int ctx(int64_t p) { return p < 131072 ? 0 : p < 262144 ? 1 : 2; }
    static int depth(int pass) { return std::clamp(pass, 1, 3) - 1; }
public:
    struct Totals {
        struct Row {
            uint64_t rounds = 0, verified = 0, accepted = 0, changed = 0, reads = 0;
            double ms = 0, wait = 0;
        } rows[3][2][9]{};
        void record(int pass, bool lookup, int t, int accepted, bool changed,
                    double ms, double wait, uint64_t bytes) {
            if (t < 1 || t > 8) return;
            auto& r = rows[depth(pass)][lookup][t];
            ++r.rounds; r.verified += t - 1; r.accepted += accepted;
            r.ms += ms; r.changed += changed; r.reads += bytes; r.wait += wait;
        }
        void report(FILE* out, int64_t prompt) const {
            for (int d = 0; d < 3; ++d) for (int src = 0; src < 2; ++src) for (int t = 1; t <= 8; ++t) {
                const auto& r = rows[d][src][t];
                if (r.rounds)
                    std::fprintf(out, "strata df2: prompt=%lld depth=%d src=%s width=%d rounds=%llu proposed=%llu accepted=%llu changed=%llu ms=%.3f expert_wait_ms=%.3f kv_bytes=%llu\n",
                        (long long)prompt,d+1,src ? "suffix" : "df2",t,(unsigned long long)r.rounds,
                        (unsigned long long)r.verified,(unsigned long long)r.accepted,
                        (unsigned long long)r.changed,r.ms,r.wait,(unsigned long long)r.reads);
            }
        }
    };
    void observe(int pass, int64_t p, int width, double ms, double stall) {
        if (width < 1 || width > 8) return;
        auto& b = cost_[depth(pass)][ctx(p)];
        auto& row = b.prices[width];
        const int prev = row.n;
        row.add(ms, stall);
        if (prev == row.n) return;
        const double fraction = stall/ms;
        b.avg_stall += (fraction - b.avg_stall) / std::min(++b.samples, 128);
        b.recent_stall += (fraction - b.recent_stall) / std::min(b.samples, 8);
    }
    int select(int pass, int64_t p, int usual, int cap, const float* prob) const {
        if (!prob || usual < 1 || usual > cap || cap > 8) return usual;
        const auto& b = cost_[depth(pass)][ctx(p)];
        if (b.samples < 32 || b.prices[usual].n < 4) return usual;
        const double pressure = std::clamp((b.recent_stall + .05)/(b.avg_stall + .05), .5, 2.);
        double expected = 1., survival = 1., rate[9]{};
        for (int t = 1; t <= cap; ++t) {
            if (t > 1) {
                const double q = prob[t-2];
                if (!(q >= 0 && q <= 1)) return usual;
                survival *= q;
                expected += survival;
            }
            if (b.prices[t].n >= 4 && (t <= usual || survival >= .12))
                rate[t] = expected / b.prices[t].predicted(pressure);
        }
        int best = usual;
        for (int t = std::max(1, usual-2); t <= std::min(cap, usual+1); ++t)
            if (rate[t] > rate[best]) best = t;
        return rate[best] > rate[usual] * 1.05 ? best : usual;
    }
};
} // namespace strata::spec
