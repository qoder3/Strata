// Host-only MFlashKV regression. Check every component, including cold partial writes.
#define STRATA_KV_TEST 1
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

// Restore logical snapshots into the other file layout, including misaligned
// snapshot chunks, cold reads, layer offsets and a cloned Loop range.
void convert_snapshot(bool packed_source) {
    constexpr int layers = 10, hot = 8192, cells = 9216;
    constexpr int width[] = {256, 256, 32, 32};
    std::vector<uint8_t> saved[layers][4], pool[layers][4];
    auto value = [](int qi, int part, int cell) {
        return (uint32_t) ((qi + 1) * 1000000 + part * 100000 + cell);
    };
    MFlashKv kv;
    std::string err;
    setenv("STRATA_METAL_KV_POLICY", "clock", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    for (int stage = 0; stage < 2; ++stage) {
        const bool packed = stage == 0 ? packed_source : !packed_source;
        setenv("STRATA_METAL_KV_PACKED", packed ? "1" : "0", 1);
        setenv("STRATA_METAL_KV_READ_GAP", packed ? "6" : "4", 1);
        check(kv.init(layers, cells, hot, 256, 256, 32, "", err), "snapshot init");
        check(kv.stats().disk_block == (packed ? 2304 : 4096), "snapshot stride");
        for (int qi = 0; qi < layers; ++qi) {
            auto& row = pool[qi];
            for (int i = 0; i < 4; ++i) row[i].assign(hot * width[i], 0);
            kv.bind_layer(qi, row[0].data(), row[1].data(), row[2].data(), row[3].data());
            if (!stage) {
                int32_t map[512];
                for (int pos = 0; pos < cells; pos += 512) {
                    kv.prepare_write(qi, pos, 512, map);
                    for (int j = 0; j < 512; ++j) {
                        check(map[j] >= 0 && map[j] < hot, "snapshot map");
                        for (int i = 0; i < 4; ++i) {
                            auto* dest = row[i].data() + map[j] * width[i];
                            const uint32_t v = value(qi, i, pos+j);
                            for (int u = 0; u < width[i]; u += 4) std::memcpy(dest+u, &v, 4);
                        }
                    }
                }
            } else {
                for (int i = 0; i < 4; ++i) {
                    auto& s = saved[qi][i];
                    check(kv.snapshot_write(qi, i, 0, s.data(), 73), "first partial restore");
                    check(kv.snapshot_write(qi, i, 73, s.data()+73, s.size()-73), "remaining restore");
                }
            }
        }
        if (!stage) {
            kv.flush_all();
            kv.clone_range(0, layers-1, 512, 2048);
        } else {
            for (int qi = 0; qi < layers; ++qi) {
                int32_t ids[] = {0, 511, 512, 1025, 1537, 2559, 2560, cells-1};
                kv.resolve_qids(qi, 1, cells-1, ids, 8, false, true);
            }
            check(kv.stats().read_bytes > 0, "restore must access the file");
        }
        check(kv.check_io(err), "snapshot I/O");
        for (int qi = 0; qi < layers; ++qi) for (int i = 0; i < 4; ++i) {
            std::vector<uint8_t> s(cells * width[i]);
            check(kv.snapshot_read(qi, i, 0, s.data(), s.size()), "snapshot readback");
            for (int cell = 0; cell < cells; ++cell) {
                const bool cloned = qi == layers-1 && cell >= 512 && cell < 2560;
                const uint32_t v = value(cloned ? 0 : qi, i, cell);
                for (int u = 0; u < width[i]; u += 4)
                    check(!std::memcmp(s.data()+cell*width[i]+u, &v, 4), "snapshot data");
            }
            if (!stage) saved[qi][i].swap(s);
            else check(s == saved[qi][i], "changed cross-layout snapshot");
        }
        kv.close();
    }
}

// Verify pin_epoch/unpin_epoch protects an in-flight GPU slice while the next slice forces heavy CLOCK evictions.
void test_pin_epoch() {
    constexpr int cells = 32768, hot = 8192, chunk = 512, budget = 2048;
    std::string err;
    setenv("STRATA_METAL_KV_POLICY", "clock", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    setenv("STRATA_METAL_KV_PACKED", "1", 1);
    setenv("STRATA_METAL_KV_PIPE", "1", 1);
    MFlashKv kv;
    check(kv.init(1, cells, hot, 4, 4, 4, "", err), "pin init");
    check(kv.pipe_rows() == 256, "pipe=1 default rows");
    std::vector<int32_t> physical[4], logical[4];
    for (int i = 0; i < 4; ++i) {
        physical[i].resize(hot);
        logical[i].resize(cells);
        for (int c = 0; c < cells; ++c) logical[i][c] = i * cells + c + 17;
    }
    kv.bind_layer(0, physical[0].data(), physical[1].data(), physical[2].data(), physical[3].data());
    for (int pos = 0; pos < cells; pos += chunk) {
        int32_t map[chunk];
        kv.prepare_write(0, pos, chunk, map);
        for (int j = 0; j < chunk; ++j)
            for (int i = 0; i < 4; ++i) physical[i][map[j]] = logical[i][pos + j];
    }
    kv.flush_all();
    check(kv.is_cold_active(0, cells), "cold active");

    // Build 12 rows spanning disjoint cold blocks; cap each slice to max_batch_blocks()/2.
    const int pipe_cap = std::max(514, kv.max_batch_blocks() / 2);
    constexpr int n_rows = 12;
    std::vector<int32_t> orig((size_t) n_rows * budget);
    for (int r = 0; r < n_rows; ++r) {
        const int base = (r * 640) % (cells - budget);
        for (int c = 0; c < budget; ++c) orig[(size_t) r * budget + c] = base + c;
    }
    std::vector<int32_t> ids = orig;
    int t0 = 0;
    int ns_prev = kv.plan_prefill_slice(cells - n_rows, t0, n_rows, ids.data(), budget, pipe_cap);
    check(ns_prev >= 1 && ns_prev < n_rows, "pipe_cap splits rows");
    kv.resolve_qids(0, ns_prev, cells - n_rows + t0, ids.data() + (size_t) t0 * budget, budget, false, true);
    int prev_t0 = t0;
    t0 += ns_prev;

    while (t0 < n_rows) {
        // Pin previous slice (simulating in-flight GPU qsa_flash reading physical[] via ids[prev_t0..prev_t0+ns_prev))
        kv.pin_epoch(0);
        const int ns = kv.plan_prefill_slice(cells - n_rows, t0, n_rows, ids.data(), budget, pipe_cap);
        kv.resolve_qids(0, ns, cells - n_rows + t0, ids.data() + (size_t) t0 * budget, budget, false, true);
        // Verify BOTH previous (pinned) slice AND newly resolved slice are 100% intact in physical[]!
        for (int j = prev_t0 * budget; j < (prev_t0 + ns_prev) * budget; ++j) {
            const int s = ids[j];
            check(s >= 0 && s < hot, "pinned slot range");
            for (int i = 0; i < 4; ++i) check(physical[i][s] == logical[i][orig[j]], "pinned slice clobbered!");
        }
        for (int j = t0 * budget; j < (t0 + ns) * budget; ++j) {
            const int s = ids[j];
            check(s >= 0 && s < hot, "next slot range");
            for (int i = 0; i < 4; ++i) check(physical[i][s] == logical[i][orig[j]], "next slice mismatch!");
        }
        kv.unpin_epoch(0);
        prev_t0 = t0;
        ns_prev = ns;
        t0 += ns;
    }
    check(kv.check_io(err), "pin I/O");
    kv.close();

    // Validate STRATA_METAL_KV_PIPE parsing
    setenv("STRATA_METAL_KV_PIPE", "auto", 1);
    check(kv.init(1, 16384, 8192, 4, 4, 4, "", err) && kv.pipe_rows() == 256, "pipe=auto");
    setenv("STRATA_METAL_KV_PIPE", "128", 1);
    check(kv.init(1, 16384, 8192, 4, 4, 4, "", err) && kv.pipe_rows() == 128, "pipe=128");
    for (const char* bad : {"-1", "8", "2048", "abc"}) {
        setenv("STRATA_METAL_KV_PIPE", bad, 1);
        check(!kv.init(1, 16384, 8192, 4, 4, 4, "", err), "invalid pipe");
    }
    unsetenv("STRATA_METAL_KV_PIPE");
    unsetenv("STRATA_METAL_KV_PACKED");
}

// Verify warm_range() sequentially warms sinks + active tail right after conversation restore.
void test_warm_range() {
    constexpr int cells = 16384, hot = 8192, chunk = 512;
    std::string err;
    setenv("STRATA_METAL_KV_POLICY", "clock", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    setenv("STRATA_METAL_KV_PACKED", "1", 1);
    unsetenv("STRATA_METAL_KV_WARM_RESTORE");

    MFlashKv kv;
    check(kv.init(1, cells, hot, 4, 4, 4, "", err), "warm init");
    std::vector<int32_t> physical[4], logical[4];
    for (int i = 0; i < 4; ++i) {
        physical[i].resize(hot);
        logical[i].resize(cells);
        for (int c = 0; c < cells; ++c) logical[i][c] = i * cells + c + 31;
    }
    kv.bind_layer(0, physical[0].data(), physical[1].data(), physical[2].data(), physical[3].data());
    for (int i = 0; i < 4; ++i)
        check(kv.snapshot_write(0, i, 0, logical[i].data(), cells * 4), "warm snap write");

    // Case 1: below hot capacity (upto = 4096) -> 100% resident in RAM, 0 cold misses!
    kv.reset_layer(0, false);
    kv.warm_range(0, 4096);
    {
        auto b = kv.stats();
        std::vector<int32_t> ids = {0, 100, 511, 512, 2048, 4095};
        const auto orig = ids;
        kv.resolve_qids(0, 1, 4095, ids.data(), (int) ids.size(), false, true);
        auto a = kv.stats();
        check(a.misses == b.misses && a.read_bytes == b.read_bytes, "warm below cap should have 0 misses");
        for (size_t j = 0; j < ids.size(); ++j)
            for (int i = 0; i < 4; ++i) check(physical[i][ids[j]] == logical[i][orig[j]], "warm below cap mismatch");
    }

    // Case 2: above hot capacity (upto = 16384, hot = 8192) -> sinks [0..512) + tail [8704..16384) have 0 misses!
    kv.reset_layer(0, false);
    kv.warm_range(0, cells);
    {
        auto b = kv.stats();
        std::vector<int32_t> ids = {0, 255, 511, 8704, 12000, cells - 1};
        const auto orig = ids;
        kv.resolve_qids(0, 1, cells - 1, ids.data(), (int) ids.size(), false, true);
        auto a = kv.stats();
        check(a.misses == b.misses && a.read_bytes == b.read_bytes, "warm sinks+tail should have 0 misses");
        for (size_t j = 0; j < ids.size(); ++j)
            for (int i = 0; i < 4; ++i) check(physical[i][ids[j]] == logical[i][orig[j]], "warm sinks+tail mismatch");
        // Cold middle [512..8704) faults cleanly from disk with bit-exact data
        std::vector<int32_t> mid = {512, 1025, 4096, 8700};
        const auto morig = mid;
        kv.resolve_qids(0, 1, cells - 1, mid.data(), (int) mid.size(), false, true);
        auto a2 = kv.stats();
        check(a2.misses > a.misses, "cold middle should fault from SSD");
        for (size_t j = 0; j < mid.size(); ++j)
            for (int i = 0; i < 4; ++i) check(physical[i][mid[j]] == logical[i][morig[j]], "cold middle mismatch");
    }
    kv.close();

    // Case 3: opt-out STRATA_METAL_KV_WARM_RESTORE=0 leaves pool cold
    setenv("STRATA_METAL_KV_WARM_RESTORE", "0", 1);
    check(kv.init(1, cells, hot, 4, 4, 4, "", err), "warm off init");
    kv.bind_layer(0, physical[0].data(), physical[1].data(), physical[2].data(), physical[3].data());
    for (int i = 0; i < 4; ++i)
        check(kv.snapshot_write(0, i, 0, logical[i].data(), cells * 4), "warm off snap write");
    kv.reset_layer(0, false);
    kv.warm_range(0, cells);
    {
        auto b = kv.stats();
        std::vector<int32_t> ids = {0, cells - 1};
        kv.resolve_qids(0, 1, cells - 1, ids.data(), (int) ids.size(), false, true);
        check(kv.stats().misses == b.misses + 2, "warm off must stay cold");
    }
    kv.close();
    unsetenv("STRATA_METAL_KV_WARM_RESTORE");
    unsetenv("STRATA_METAL_KV_PACKED");
}

void test_parallel_snapshot_staging() {
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    setenv("STRATA_METAL_KV_PACKED", "1", 1);
    setenv("STRATA_METAL_KV_WARM_RESTORE", "1", 1);
    constexpr int layers = 2, max_cells = 16392, cells = 16387, hot = 8192;
    constexpr size_t kb = 16, vb = 16, sb = 4;
    const size_t rsz[4] = {kb, vb, sb, sb};
    MFlashKv kv;
    std::string err;
    check(kv.init(layers, max_cells, hot, kb, vb, sb, "", err), "snap stage init");

    std::vector<std::vector<uint8_t>> phys[2][4];
    std::vector<uint8_t> expected[2][4];
    for (int l = 0; l < layers; ++l) {
        for (int p = 0; p < 4; ++p) {
            phys[l][p].resize(1);
            phys[l][p][0].assign((size_t) hot * rsz[p], 0);
            expected[l][p].resize((size_t) cells * rsz[p]);
            for (size_t i = 0; i < expected[l][p].size(); ++i)
                expected[l][p][i] = (uint8_t) ((i * 131u + (size_t) l * 37u + (size_t) p * 17u + 3u) & 0xFFu);
        }
        kv.bind_layer(l, phys[l][0][0].data(), phys[l][1][0].data(), phys[l][2][0].data(), phys[l][3][0].data());
    }

    // 1. Multi-chunk streaming 4-part snapshot_write (non-4-aligned cell count)
    for (int l = 0; l < layers; ++l) {
        for (int p = 0; p < 4; ++p) {
            const size_t total = expected[l][p].size();
            const size_t step = 31337;
            for (size_t off = 0; off < total; off += step) {
                const size_t take = std::min(step, total - off);
                check(kv.snapshot_write(l, p, off, expected[l][p].data() + off, take), "chunked snap write");
            }
        }
    }
    for (int l = 0; l < layers; ++l) {
        kv.reset_layer(l, false);
        kv.warm_range(l, cells);
    }

    // 2. Chunked snapshot_read across hot+cold blocks for all 4 parts (exercises ReadStage cache)
    for (int l = 0; l < layers; ++l) {
        for (int p = 0; p < 4; ++p) {
            const size_t total = expected[l][p].size();
            std::vector<uint8_t> got(total, 0xCC);
            const size_t step = 41999;
            for (size_t off = 0; off < total; off += step) {
                const size_t take = std::min(step, total - off);
                check(kv.snapshot_read(l, p, off, got.data() + off, take), "chunked snap read");
            }
            check(got == expected[l][p], "chunked snap roundtrip mismatch");
        }
    }

    // 3. Partial-part write (part 0 only, prefix) followed immediately by snapshot_read of all 4 parts
    {
        const size_t patch_bytes = 5000 * kb;
        for (size_t i = 0; i < patch_bytes; ++i) expected[0][0][i] ^= 0x5Au;
        check(kv.snapshot_write(0, 0, 0, expected[0][0].data(), patch_bytes), "partial part-0 write");
        for (int p = 0; p < 4; ++p) {
            std::vector<uint8_t> got(expected[0][p].size(), 0);
            check(kv.snapshot_read(0, p, 0, got.data(), got.size()), "read after partial write");
            check(got == expected[0][p], "partial write corrupted untouched part/tail");
        }
    }

    // 4. Unaligned mid-part overwrite + unaligned read spanning hot and cold regions
    {
        const size_t uoff = 613 * vb + 5;
        const size_t ulen = 9103;
        for (size_t i = 0; i < ulen; ++i) expected[1][1][uoff + i] ^= 0xA5u;
        check(kv.snapshot_write(1, 1, uoff, expected[1][1].data() + uoff, ulen), "unaligned snap write");
        std::vector<uint8_t> got(ulen + 333, 0);
        const size_t roff = uoff - 111;
        check(kv.snapshot_read(1, 1, roff, got.data(), got.size()), "unaligned snap read");
        check(std::memcmp(got.data(), expected[1][1].data() + roff, got.size()) == 0, "unaligned mismatch");
    }

    kv.close();

    // Optional realistic 256K 10-layer K4V4 snapshot benchmark (STRATA_KV_SNAP_BENCH=1)
    if (const char* eb = std::getenv("STRATA_KV_SNAP_BENCH"); eb && std::strcmp(eb, "1") == 0) {
        for (int packed : {0, 1}) {
            setenv("STRATA_METAL_KV_PACKED", packed ? "1" : "0", 1);
            setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
            constexpr int b_layers = 10, b_max = 262144, b_cells = 257516, b_hot = 114688;
            constexpr size_t b_kb = 256, b_vb = 256, b_sb = 32;
            const size_t b_rsz[4] = {b_kb, b_vb, b_sb, b_sb};
            MFlashKv bkv;
            check(bkv.init(b_layers, b_max, b_hot, b_kb, b_vb, b_sb, "", err), "bench init");
            // Share one hot pool buffer per layer just to bound test RAM to ~640 MiB
            std::vector<std::vector<uint8_t>> pool_k(b_layers), pool_v(b_layers), pool_ks(b_layers), pool_vs(b_layers);
            for (int l = 0; l < b_layers; ++l) {
                pool_k[l].resize((size_t) b_hot * b_kb);
                pool_v[l].resize((size_t) b_hot * b_vb);
                pool_ks[l].resize((size_t) b_hot * b_sb);
                pool_vs[l].resize((size_t) b_hot * b_sb);
                bkv.bind_layer(l, pool_k[l].data(), pool_v[l].data(), pool_ks[l].data(), pool_vs[l].data());
            }
            std::vector<uint8_t> chunk(16u << 20, 0x3Cu);
            auto t_wr0 = std::chrono::steady_clock::now();
            for (int l = 0; l < b_layers; ++l) {
                for (int p = 0; p < 4; ++p) {
                    const size_t total = (size_t) b_cells * b_rsz[p];
                    for (size_t off = 0; off < total; off += chunk.size()) {
                        const size_t take = std::min(chunk.size(), total - off);
                        check(bkv.snapshot_write(l, p, off, chunk.data(), take), "bench snap write");
                    }
                }
            }
            auto t_wr1 = std::chrono::steady_clock::now();
            for (int l = 0; l < b_layers; ++l) {
                bkv.reset_layer(l, false);
                bkv.warm_range(l, b_cells);
            }
            auto t_warm1 = std::chrono::steady_clock::now();
            for (int l = 0; l < b_layers; ++l) {
                for (int p = 0; p < 4; ++p) {
                    const size_t total = (size_t) b_cells * b_rsz[p];
                    for (size_t off = 0; off < total; off += chunk.size()) {
                        const size_t take = std::min(chunk.size(), total - off);
                        check(bkv.snapshot_read(l, p, off, chunk.data(), take), "bench snap read");
                    }
                }
            }
            auto t_rd1 = std::chrono::steady_clock::now();
            const double wr_ms = std::chrono::duration<double, std::milli>(t_wr1 - t_wr0).count();
            const double warm_ms = std::chrono::duration<double, std::milli>(t_warm1 - t_wr1).count();
            const double rd_ms = std::chrono::duration<double, std::milli>(t_rd1 - t_warm1).count();
            std::printf("SNAP_BENCH 257K x 10 layers (packed=%d, blk=%llu): write=%.1f ms  warm=%.1f ms  read=%.1f ms  total=%.1f ms\n",
                        packed, (unsigned long long) bkv.stats().disk_block, wr_ms, warm_ms, rd_ms, wr_ms + warm_ms + rd_ms);
            bkv.close();
        }
    }
    unsetenv("STRATA_METAL_KV_WARM_RESTORE");
    unsetenv("STRATA_METAL_KV_PACKED");
}
}  // namespace

int main() {
    MFlashKv kv;
    check(run(kv, nullptr) == 1, "default CLOCK");
    check(run(kv, "clock") == 1, "explicit CLOCK");
    check(run(kv, "reuse") == 0, "frequent block lost");
    std::string err;
    for (const char* gap : {"0","1","2","3","4","auto"}) {
        setenv("STRATA_METAL_KV_READ_GAP", gap, 1);
        check(run(kv,"clock") == 1, "gap parity");
    }
    setenv("STRATA_METAL_KV_PACKED", "1", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    for (const char* gap : {"4", "6", "8"}) {
        setenv("STRATA_METAL_KV_READ_GAP", gap, 1);
        check(run(kv,"clock") == 1 && kv.stats().disk_block == 64, "packed block parity");
    }
    setenv("STRATA_METAL_KV_SSD_CACHE", "0", 1);
    check(run(kv,"clock") == 1 && kv.stats().disk_block == 4096, "uncached alignment");
    unsetenv("STRATA_METAL_KV_PACKED");
    setenv("STRATA_METAL_KV_READ_GAP", "-1", 1);
    check(!kv.init(1, 16384, 8192, 4, 4, 4, "", err), "invalid gap");
    unsetenv("STRATA_METAL_KV_READ_GAP");
    // Corrupt only this test's unlinked temporary file. A failed cache is
    // unusable until re-init, even after resetting mappings.
    for (bool writing : {false, true}) {
        check(kv.init(1, 16384, 8192, 4, 4, 4, "", err), "failure setup");
        std::vector<int> map(8192), data(8192, 5);
        kv.bind_layer(0, data.data(), data.data(), data.data(), data.data());
        kv.prepare_write(0, 0, 256, map.data());
        if (writing) {
            const int ro = ::open("/dev/null", O_RDONLY);
            check(ro >= 0 && ::dup2(ro,kv.test_fd()) >= 0, "read-only fd");
            ::close(ro);
            kv.flush_all();
        } else {
            kv.flush_all();
            check(!kv.failed() && !::ftruncate(kv.test_fd(), 16), "truncate");
            kv.reset_layer(0, false);
            int32_t ids[] = {0, 40, 80, 120};
            kv.resolve_qids(0, 1, 255, ids, 4, false, true);
        }
        check(!kv.check_io(err) && !kv.snapshot_read(0,0,0,data.data(),4), "I/O failure missed");
    }
    kv.close();
    setenv("STRATA_METAL_KV_POLICY", "bad", 1);
    check(!kv.init(1, 16384, 8192, 4, 4, 4, "", err), "invalid policy");
    convert_snapshot(false);
    convert_snapshot(true);
    test_pin_epoch();
    test_warm_range();
    test_parallel_snapshot_staging();
    std::puts("MFlashKV host parity PASS");
}
