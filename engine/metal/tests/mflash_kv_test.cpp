// Host-only MFlashKV regression. Check every component, including cold partial writes.
#define STRATA_KV_TEST 1
#include "engine/mflash_kv.h"
#include "engine/mflash_swap.h"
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

void test_zero_copy_swap(bool os_cache) {
    constexpr int n_qsa = 2, max_cells = 16384, hot_cells = 8192;
    constexpr size_t k_row = 32, v_row = 32, sc_row = 8, pooled_row = 256;
    constexpr size_t pooled_cap = (size_t) (max_cells / MFlashKv::kBlk) + 4;
    setenv("STRATA_METAL_KV_POLICY", "clock", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", os_cache ? "1" : "0", 1);
    setenv("STRATA_METAL_KV_PACKED", os_cache ? "1" : "0", 1);
    setenv("STRATA_METAL_KV_WARM_RESTORE", "1", 1);

    MFlashKv kv;
    std::string err;
    check(kv.init(n_qsa, max_cells, hot_cells, k_row, v_row, sc_row, "", err), "swap init");

    std::vector<uint8_t> kq[n_qsa], vq[n_qsa], ksc[n_qsa], vsc[n_qsa], pooled[n_qsa];
    const void* pooled_c[n_qsa];
    void* pooled_m[n_qsa];
    for (int qi = 0; qi < n_qsa; ++qi) {
        kq[qi].assign((size_t) hot_cells * k_row, 0);
        vq[qi].assign((size_t) hot_cells * v_row, 0);
        ksc[qi].assign((size_t) hot_cells * sc_row, 0);
        vsc[qi].assign((size_t) hot_cells * sc_row, 0);
        pooled[qi].assign(pooled_cap * pooled_row, 0);
        pooled_c[qi] = pooled[qi].data();
        pooled_m[qi] = pooled[qi].data();
        kv.bind_layer(qi, kq[qi].data(), vq[qi].data(), ksc[qi].data(), vsc[qi].data());
    }

    auto fill_conv = [&](int tag, int from_cell, int to_cell) {
        std::vector<int32_t> wmap(64);
        for (int qi = 0; qi < n_qsa; ++qi) {
            for (int pos = from_cell; pos < to_cell; pos += 64) {
                const int tn = std::min(64, to_cell - pos);
                kv.prepare_write(qi, pos, tn, wmap.data());
                for (int t = 0; t < tn; ++t) {
                    const int c = pos + t, s = wmap[(size_t) t];
                    const uint8_t b0 = (uint8_t) ((tag * 37 + qi * 13 + c * 7) & 0xFF);
                    std::memset(kq[qi].data() + (size_t) s * k_row, (uint8_t) (b0 ^ 0x11), k_row);
                    std::memset(vq[qi].data() + (size_t) s * v_row, (uint8_t) (b0 ^ 0x22), v_row);
                    std::memset(ksc[qi].data() + (size_t) s * sc_row, (uint8_t) (b0 ^ 0x33), sc_row);
                    std::memset(vsc[qi].data() + (size_t) s * sc_row, (uint8_t) (b0 ^ 0x44), sc_row);
                }
            }
            const int r0 = from_cell / MFlashKv::kBlk;
            const int r1 = to_cell / MFlashKv::kBlk + 2;
            for (int r = r0; r < r1; ++r) {
                const uint8_t pb = (uint8_t) ((tag * 53 + qi * 19 + r * 11) & 0xFF);
                std::memset(pooled[qi].data() + (size_t) r * pooled_row, pb, pooled_row);
            }
        }
    };

    auto verify_conv = [&](int tag, int n_cells) {
        std::vector<uint8_t> rk((size_t) n_cells * k_row), rv((size_t) n_cells * v_row);
        std::vector<uint8_t> rks((size_t) n_cells * sc_row), rvs((size_t) n_cells * sc_row);
        for (int qi = 0; qi < n_qsa; ++qi) {
            check(kv.snapshot_read(qi, 0, 0, rk.data(), rk.size()), "swap verify K");
            check(kv.snapshot_read(qi, 1, 0, rv.data(), rv.size()), "swap verify V");
            check(kv.snapshot_read(qi, 2, 0, rks.data(), rks.size()), "swap verify Ksc");
            check(kv.snapshot_read(qi, 3, 0, rvs.data(), rvs.size()), "swap verify Vsc");
            for (int c = 0; c < n_cells; ++c) {
                const uint8_t b0 = (uint8_t) ((tag * 37 + qi * 13 + c * 7) & 0xFF);
                check(rk[(size_t) c * k_row] == (uint8_t) (b0 ^ 0x11), "K byte mismatch");
                check(rv[(size_t) c * v_row] == (uint8_t) (b0 ^ 0x22), "V byte mismatch");
                check(rks[(size_t) c * sc_row] == (uint8_t) (b0 ^ 0x33), "Ksc byte mismatch");
                check(rvs[(size_t) c * sc_row] == (uint8_t) (b0 ^ 0x44), "Vsc byte mismatch");
            }
            const int n_rows = n_cells / MFlashKv::kBlk;
            for (int r = 0; r < n_rows; ++r) {
                const uint8_t pb = (uint8_t) ((tag * 53 + qi * 19 + r * 11) & 0xFF);
                check(pooled[qi][(size_t) r * pooled_row] == pb &&
                      pooled[qi][(size_t) r * pooled_row + pooled_row - 1] == pb, "pooled mismatch");
            }
        }
    };

    auto make_meta = [](int tag, int n_cells, int ckpt_at) {
        strata::core::SavedConversation m;
        m.geometry.fill(tag);
        m.layer_lo = 0;
        m.layer_hi = 40;
        m.cvec = true;
#if defined(STRATA_WITH_LOOP) || defined(STRATA_GPU_METAL)
        m.loop_key = 42;
#endif
        m.live.ids.resize((size_t) n_cells);
        for (int i = 0; i < n_cells; ++i) m.live.ids[(size_t) i] = tag * 100000 + i;
        m.live.gdn.assign(64, (uint8_t) (tag + 1));
        m.live.ple.assign(32, (uint8_t) (tag + 2));
        m.live.tails.assign(16, (uint8_t) (tag + 3));
        m.live.dead.assign(16, (uint8_t) (tag + 4));
        m.live.block_pos.assign(8, 0);
        if (ckpt_at > 0 && ckpt_at < n_cells) {
            strata::core::ConversationCheckpoint ck;
            ck.ids.assign(m.live.ids.begin(), m.live.ids.begin() + ckpt_at);
            ck.gdn.assign(64, (uint8_t) (tag + 9));
            ck.ple.assign(32, (uint8_t) (tag + 10));
            ck.tails.assign(16, (uint8_t) (tag + 11));
            ck.dead.assign(16, (uint8_t) (tag + 12));
            ck.block_pos.assign(8, 0);
            m.checkpoints.push_back(std::move(ck));
        }
        return m;
    };

    // 1. Populate conversation A (2100 cells > hot_cells? Let's use 9000 cells to force cold blocks on SSD!)
    const int nA = 9000, nB = 9400;
    fill_conv(1, 0, nA);
    auto metaA = make_meta(1, nA, 1026);
    std::vector<uint8_t> blobA;
    strata::metal_engine::serialize_swap_meta(metaA, blobA);
    MFlashKv::Backing backA;
    check(kv.detach_backing(backA, nA, pooled_c, pooled_row, (size_t) (nA / MFlashKv::kBlk) + 2,
                            blobA.data(), blobA.size(), true, err), "detach A");
    check(backA.valid() && backA.pooled_synced_rows == (size_t) (nA / MFlashKv::kBlk), "backA valid");

    // 2. Populate conversation B (9400 cells) on fresh backing
    fill_conv(2, 0, nB);
    auto metaB = make_meta(2, nB, 512);
    std::vector<uint8_t> blobB;
    strata::metal_engine::serialize_swap_meta(metaB, blobB);
    MFlashKv::Backing backB;
    check(kv.detach_backing(backB, nB, pooled_c, pooled_row, (size_t) (nB / MFlashKv::kBlk) + 2,
                            blobB.data(), blobB.size(), false, err), "detach B");

    // 3. Read directly from parked backB while attaching backA (verify read_backing_* doesn't disturb live state!)
    std::vector<uint8_t> got_blobA;
    check(kv.attach_backing(std::move(backA), nA, pooled_m, pooled_row, pooled_cap, got_blobA, true, err), "attach A");
    strata::core::SavedConversation decA;
    check(strata::metal_engine::deserialize_swap_meta(got_blobA.data(), got_blobA.size(), decA, err), "deser A");
    check(decA.live.ids == metaA.live.ids && decA.live.gdn == metaA.live.gdn &&
          decA.checkpoints.size() == 1 && decA.checkpoints[0].ids.size() == 1026, "metaA parity");
    verify_conv(1, nA);

    // Direct parked read on backB (for Tier-2 eviction/shutdown spill) while A is live
    std::vector<uint8_t> b_k_sample(k_row * 8), b_p_sample(pooled_row * 2), b_meta;
    check(kv.read_backing_part(backB, 1, 0, (size_t) 500 * k_row, b_k_sample.data(), b_k_sample.size()), "read_backing_part B");
    check(kv.read_backing_pooled(backB, 1, (size_t) 200 * pooled_row, b_p_sample.data(), b_p_sample.size()), "read_backing_pooled B");
    check(kv.read_backing_meta(backB, b_meta, err) && b_meta == blobB, "read_backing_meta B");
    check(b_k_sample[0] == (uint8_t) (((2 * 37 + 1 * 13 + 500 * 7) & 0xFF) ^ 0x11), "read_backing_part B data");
    check(b_p_sample[0] == (uint8_t) ((2 * 53 + 1 * 19 + 200 * 11) & 0xFF), "read_backing_pooled B data");
    verify_conv(1, nA); // Live A untouched!

    // 4. Grow A by +256 cells (incremental pooled delta write!), detach, then rewind A to non-block-aligned 1026!
    fill_conv(1, nA, nA + 256);
    auto metaA2 = make_meta(1, nA + 256, 1026);
    strata::metal_engine::serialize_swap_meta(metaA2, blobA);
    check(kv.detach_backing(backA, nA + 256, pooled_c, pooled_row, (size_t) ((nA + 256) / MFlashKv::kBlk) + 2,
                            blobA.data(), blobA.size(), false, err), "detach A grown");
    // Re-attach full A2 to check incremental delta pooled rows + grown KV
    check(kv.attach_backing(std::move(backA), nA + 256, pooled_m, pooled_row, pooled_cap, got_blobA, true, err), "attach A2");
    verify_conv(1, nA + 256);

    // Detach A2 and partial-rewind attach to 1026 tokens
    check(kv.detach_backing(backA, nA + 256, pooled_c, pooled_row, (size_t) ((nA + 256) / MFlashKv::kBlk) + 2,
                            blobA.data(), blobA.size(), false, err), "detach A2 for rewind");
    check(kv.attach_backing(std::move(backA), 1026, pooled_m, pooled_row, pooled_cap, got_blobA, true, err), "rewind attach 1026");
    verify_conv(1, 1026);

    // 5. Non-destructive borrow of 512 tokens from backB; verify backB stays intact and restorable whole!
    std::vector<uint8_t> got_borrow;
    check(kv.borrow_backing_prefix(backB, 512, pooled_m, pooled_row, pooled_cap, got_borrow, err), "borrow B 512");
    check(got_borrow == blobB, "borrow meta B");
    verify_conv(2, 512);
    check(kv.attach_backing(std::move(backB), nB, pooled_m, pooled_row, pooled_cap, got_borrow, true, err), "attach B full after borrow");
    verify_conv(2, nB);

    kv.close();
    unsetenv("STRATA_METAL_KV_SSD_CACHE");
    unsetenv("STRATA_METAL_KV_PACKED");
    unsetenv("STRATA_METAL_KV_WARM_RESTORE");
}

void test_swap_pool_policy() {
    using strata::metal_engine::MFlashSwapPool;
    MFlashSwapPool pool;
    std::string err;
    setenv("STRATA_METAL_KV_SWAP_SLOTS", "9", 1);
    check(!pool.configure_from_env(err), "reject slots > 8");
    setenv("STRATA_METAL_KV_SWAP_SLOTS", "bad", 1);
    check(!pool.configure_from_env(err), "reject non-int slots");
    setenv("STRATA_METAL_KV_SWAP_SLOTS", "3", 1);
    check(pool.configure_from_env(err) && pool.max_slots() == 3, "valid slots=3");
    unsetenv("STRATA_METAL_KV_SWAP_SLOTS");

    auto mk = [](int tag, size_t n_tok) {
        MFlashSwapPool::Entry e;
        e.live_key.ids.resize(n_tok);
        for (size_t i = 0; i < n_tok; ++i) e.live_key.ids[i] = tag * 1000000 + (int32_t) i;
        e.cvec = true;
        e.loop_key = 7;
        e.backing.fd = ::open("/dev/null", O_RDONLY);
        check(e.backing.fd >= 0, "open /dev/null");
        return e;
    };

    // Park 2 large sessions (>= 8192) and 3 short side-requests (< 8192): short requests must evict each other,
    // leaving BOTH large sessions protected in the pool!
    const uint64_t sA = pool.put(mk(1, 12000));
    const uint64_t sB = pool.put(mk(2, 16000));
    const uint64_t sC1 = pool.put(mk(3, 1024));
    check(pool.size() == 3, "3 entries");
    std::optional<MFlashSwapPool::Entry> ev;
    const uint64_t sC2 = pool.put(mk(4, 1500), nullptr, &ev);
    check(ev.has_value() && ev->serial == sC1, "side-request C1 evicted instead of large A/B");
    check(pool.find(sA) != nullptr && pool.find(sB) != nullptr && pool.find(sC2) != nullptr, "A and B protected");

    // Superseding A (12000 -> 14000 with same prefix) drops old A without evicting B or C2!
    auto eA2 = mk(1, 14000);
    std::vector<size_t> gone;
    ev.reset();
    const uint64_t sA2 = pool.put(std::move(eA2), &gone, &ev);
    check(gone.size() == 1 && gone[0] == 12000 && !ev.has_value() && pool.size() == 3, "superseded A cleanly");

    // Prefix match returns A2 (14000) for a 14001-token continuation prompt.
    std::vector<int64_t> prompt(14001);
    for (size_t i = 0; i < 14000; ++i) prompt[i] = 1000000 + (int64_t) i;
    prompt[14000] = 999999;
    const auto m = pool.best(prompt, {}, true, 7);
    check(m.serial == sA2 && m.tokens == 14000 && m.live, "best match A2");
    check(pool.best(prompt, {}, true, 99).tokens == 0, "loop_key isolation");
    check(pool.best(prompt, {}, false, 7).tokens == 0, "cvec isolation");
    check(pool.clear() == 3 && pool.size() == 0, "clear closes all fds");
}

void test_hot_identity_invariant() {
    setenv("STRATA_METAL_KV_PACKED", "1", 1);
    setenv("STRATA_METAL_KV_SSD_CACHE", "1", 1);
    setenv("STRATA_METAL_KV_WARM_RESTORE", "1", 1);
    constexpr int layers = 2, max_cells = 16384, hot = 8192;
    MFlashKv kv;
    std::string err;
    check(kv.init(layers, max_cells, hot, 16, 16, 4, "", err), "hot_id init");
    std::vector<uint8_t> k[2], v[2], ks[2], vs[2];
    for (int l = 0; l < layers; ++l) {
        k[l].assign((size_t) hot * 16, 0);
        v[l].assign((size_t) hot * 16, 0);
        ks[l].assign((size_t) hot * 4, 0);
        vs[l].assign((size_t) hot * 4, 0);
        kv.bind_layer(l, k[l].data(), v[l].data(), ks[l].data(), vs[l].data());
    }
    check(!kv.all_hot_identity(layers, 16), "hot_id false before writes");
    std::vector<int32_t> wmap(64);
    for (int pos = 0; pos < 512; pos += 64) {
        for (int l = 0; l < layers; ++l) kv.prepare_write(l, pos, 64, wmap.data());
    }
    check(kv.all_hot_identity(layers, 512), "hot_id true for contiguous prefix in hot pool");
    check(!kv.all_hot_identity(layers, 520), "hot_id false past max_contig_blk");

    // Overflow hot pool -> triggers eviction -> identity must become false!
    for (int pos = 512; pos < hot + 256; pos += 64) {
        for (int l = 0; l < layers; ++l) kv.prepare_write(l, pos, 64, wmap.data());
    }
    check(!kv.all_hot_identity(layers, 512), "hot_id false after eviction");
    check(!kv.all_hot_identity(layers, hot + 64), "hot_id false past hot_cells");

    // Reset + warm_range within hot pool restores identity cleanly
    kv.reset_all(false);
    for (int l = 0; l < layers; ++l) kv.warm_range(l, 1024);
    check(kv.all_hot_identity(layers, 1024), "hot_id true after reset + warm_range <= hot");
    kv.close();
    unsetenv("STRATA_METAL_KV_PACKED");
    unsetenv("STRATA_METAL_KV_SSD_CACHE");
    unsetenv("STRATA_METAL_KV_WARM_RESTORE");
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
    test_zero_copy_swap(false);
    test_zero_copy_swap(true);
    test_swap_pool_policy();
    test_hot_identity_invariant();
    std::puts("MFlashKV host parity PASS");
}
