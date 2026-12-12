// Host-only MFlashKV regression. Check every component, including cold partial writes.
#include "engine/mflash_kv.h"
#include <stdexcept>

namespace {
using strata::metal_engine::MFlashKv;
void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

uint64_t run(MFlashKv& kv, const char* policy) {
    constexpr int cells = 16384, hot = 8192, chunk = 512;
    std::string err;
    if (policy) setenv("STRATA_METAL_KV_POLICY", policy, 1);
    else unsetenv("STRATA_METAL_KV_POLICY");
    check(kv.init(1, cells, hot, 4, 4, 4, "", err), "init");
    check(kv.stats().misses == 0, "counters on init");
    std::vector<int32_t> physical[4], logical[4];
    for (int i = 0; i < 4; ++i) {
        physical[i].resize(hot);
        logical[i].resize(cells);
        for (int c = 0; c < cells; ++c) logical[i][c] = i * cells + c + 1;
    }
    kv.bind_layer(0, physical[0].data(), physical[1].data(), physical[2].data(), physical[3].data());
    auto write = [&](int pos, int n) {
        int32_t map[chunk];
        kv.prepare_write(0, pos, n, map);
        for (int j = 0; j < n; ++j) {
            check(map[j] >= 0 && map[j] < hot, "write map");
            for (int i = 0; i < 4; ++i) physical[i][map[j]] = logical[i][pos + j];
        }
    };
    auto read = [&](std::vector<int32_t> ids, bool advance) {
        const auto orig = ids;
        kv.resolve_qids(0, 1, cells - 1, ids.data(), (int) ids.size(), false, advance);
        for (size_t j = 0; j < ids.size(); ++j) {
            if (orig[j] < 0) { check(ids[j] == orig[j], "padding"); continue; }
            check(ids[j] >= 0 && ids[j] < hot, "read map");
            for (int i = 0; i < 4; ++i) check(physical[i][ids[j]] == logical[i][orig[j]], "KV mismatch");
        }
    };
    for (int pos = 0; pos < hot; pos += chunk) write(pos, chunk);
    for (int j = 0; j < 4; ++j) read({0, 512, 513, 515, -1}, true);
    check(kv.stats().read_bytes == 0 && kv.stats().write_bytes == 0, "SSD below capacity");
    write(hot, chunk);
    // Block 128 is the first CLOCK victim, but repeated accesses should protect it.
    read({0, 512, 513, 515, hot, hot + 511}, false);
    const auto first = kv.stats().misses;
    for (int pos = hot + chunk; pos < cells; pos += chunk) write(pos, chunk);
    kv.flush_all();
    kv.reset_layer(0, false);
    for (int i = 0; i < 4; ++i) logical[i][1025] += 90000;
    write(1025, 1);
    read({1024, 1025, 1026, 1027, 0, cells - 1, 1024}, false);
    for (int i = 0; i < 4; ++i) {
        std::vector<int32_t> snapshot(cells);
        check(kv.snapshot_read(0, i, 0, snapshot.data(), cells * 4), "snapshot read");
        check(logical[i] == snapshot, "snapshot mismatch");
    }
    kv.reset_all();
    for (int i = 0; i < 4; ++i)
        check(kv.snapshot_write(0, i, 0, logical[i].data(), cells * 4), "snapshot restore");
    read({0, 1025, 1026, hot + 97, cells - 1}, true);
    check(kv.stats().read_bytes && kv.stats().evicts && kv.stats().write_bytes, "missing SSD operations");
    kv.close();
    return first;
}
}  // namespace

int main() {
    MFlashKv kv;
    check(run(kv, nullptr) == 1, "default CLOCK");
    check(run(kv, "clock") == 1, "explicit CLOCK");
    check(run(kv, "reuse") == 0, "frequent block lost");
    std::string err;
    setenv("STRATA_METAL_KV_POLICY", "bad", 1);
    check(!kv.init(1, 16384, 8192, 4, 4, 4, "", err), "invalid policy");
    std::puts("MFlashKV host parity PASS");
}
