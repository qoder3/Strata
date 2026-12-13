// metal/src/engine/mflash_kv.h - MFlashKV-inspired tiered QSA KV cache for Apple Silicon Metal.
//
// Keeps a fixed-size Hot RAM Pool of `n_hot_blks * kBlk` cells per QSA layer inside the Metal shared buffers
// (kq_, vq_, ksc_, vsc_), while offloading cold historical blocks (up to 1,048,576+ tokens) to a sparse,
// unbuffered (F_NOCACHE), 4 KiB-aligned NVMe SSD backing file.
//
// Bit-exact lossless with full-RAM KV:
//   * QSA attention kernels (`qsa_attn`, `qsa2.metal`, `qsa_flash`) are 100% unchanged: after `qsa_topk`
//     writes logical cell IDs into `qids`, `resolve_qids` fetches any cold 4-cell blocks in parallel across
//     NVMe I/O threads into CLOCK-LRU victim slots and rewrites `qids` in-place to physical hot-pool cells.
//   * `qsa_prep` uses a tiny `wmap[t]` buffer (function constant 26) to write each incoming token's K/V into
//     its pinned physical hot-pool cell, while `pooled_` / `tail_` / `dead_` / RoPE stay in logical coordinates.
//   * Below `hot_cells()` with no evictions, physical cell == logical cell (zero SSD reads on short contexts).
//   * The backing file is unlinked immediately after open() so macOS reclaims 100% of disk space on exit/crash.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace strata::metal_engine {

class MFlashKv {
public:
    static constexpr int kBlk = 4;           // cells per cold block (= 1 QSA indexer block; 1:1 with QSA top-k!)
    static constexpr int kBlkShift = 2;
    static constexpr int kSinkBlks = 128;    // first 512 tokens pinned in RAM

    ~MFlashKv() { close(); }

    bool init(int n_qsa, int64_t max_cells, int hot_cells_req,
              size_t k_row_b, size_t v_row_b, size_t sc_row_b,
              const std::string& dir_hint, std::string& err) {
        close();
        const char* policy = std::getenv("STRATA_METAL_KV_POLICY");
        reuse_ = policy && std::strcmp(policy, "reuse") == 0;
        if (policy && *policy && !reuse_ && std::strcmp(policy, "clock") != 0) {
            err = "STRATA_METAL_KV_POLICY expects clock or reuse";
            return false;
        }
        // Workers start at generation zero. No previous batch may be seen on re-init.
        job_gen_ = 0;
        target_workers_ = 0;
        claimed_workers_ = 0;
        workers_done_ = 0;
        read_gap_ = kMaxReadGap;
        const char* gap = std::getenv("STRATA_METAL_KV_READ_GAP");
        if (gap && *gap) {
            if (std::strcmp(gap, "auto") == 0) read_gap_ = -1;
            else if (!gap[1] && *gap >= '0' && *gap <= '8') read_gap_ = *gap - '0';
            else { err = "STRATA_METAL_KV_READ_GAP expects auto or a digit from 0 to 8"; return false; }
        }
        pipe_rows_ = 0;
        const char* pipe = std::getenv("STRATA_METAL_KV_PIPE");
        if (pipe && *pipe) {
            if (std::strcmp(pipe, "0") == 0) pipe_rows_ = 0;
            else if (std::strcmp(pipe, "1") == 0 || std::strcmp(pipe, "auto") == 0) pipe_rows_ = 256;
            else {
                char* end = nullptr;
                const long v = std::strtol(pipe, &end, 10);
                if (!end || *end != '\0' || v < 16 || v > 1024) {
                    err = "STRATA_METAL_KV_PIPE expects 0, 1, auto, or a batch size from 16 to 1024";
                    return false;
                }
                pipe_rows_ = (int) v;
            }
        }
        const char* warm = std::getenv("STRATA_METAL_KV_WARM_RESTORE");
        warm_restore_ = !(warm && std::strcmp(warm, "0") == 0);
        io_failed_ = false;
        read_runs_ = advised_bytes_ = 0;
        hits_ = misses_ = evicts_ = 0;
        flushes_ = read_bytes_ = write_bytes_ = 0;
        resolve_ms_ = 0;
        pipe_overlap_ms_ = 0;
        pipe_waves_ = 0;
        warm_restore_ms_ = 0;
        snap_read_ms_ = 0;
        snap_write_ms_ = 0;
        swap_out_ms_ = 0;
        swap_in_ms_ = 0;
        swap_out_count_ = 0;
        swap_in_count_ = 0;
        pooled_synced_rows_ = 0;
        discard_snapshot_stages();
        n_qsa_ = n_qsa;
        max_cells_ = max_cells;
        n_logical_blks_ = (int) ((max_cells + kBlk - 1) / kBlk);
        int hot_blks = std::max(2048, (hot_cells_req + kBlk - 1) / kBlk);
        hot_blks = std::min(hot_blks, n_logical_blks_);
        n_hot_blks_ = hot_blks;

        k_row_b_ = k_row_b;
        v_row_b_ = v_row_b;
        sc_row_b_ = sc_row_b;
        len_k_ = (size_t) kBlk * k_row_b_;
        len_v_ = (size_t) kBlk * v_row_b_;
        len_sc_ = (size_t) kBlk * sc_row_b_;
        off_k_ = 0;
        off_v_ = off_k_ + len_k_;
        off_ks_ = off_v_ + len_v_;
        off_vs_ = off_ks_ + len_sc_;
        raw_blk_bytes_ = off_vs_ + len_sc_;
        blk_disk_bytes_ = (raw_blk_bytes_ + 4095u) & ~size_t(4095u);

        std::string base = dir_hint;
        if (base.empty()) {
            if (const char* e = std::getenv("STRATA_METAL_KV_SSD_DIR"); e && *e) base = e;
            else base = "/tmp";
        }
        base_dir_ = base;
        const char* ecache = std::getenv("STRATA_METAL_KV_SSD_CACHE");
        os_cache_ = ecache && std::atoi(ecache) != 0;
        // This file is unlinked and private to a single cache instance. The
        // external snapshot format is unchanged. Leave uncached I/O aligned.
        const char* packed = std::getenv("STRATA_METAL_KV_PACKED");
        if (os_cache_ && packed && std::strcmp(packed, "1") == 0)
            blk_disk_bytes_ = raw_blk_bytes_;
        const char* ahead = std::getenv("STRATA_METAL_KV_ADVISE");
        advise_ = os_cache_ && ahead && std::strcmp(ahead, "1") == 0;
        fd_ = open_backing_fd(err);
        if (fd_ < 0) return false;

        layers_.resize((size_t) n_qsa_);
        plan_seen_.assign((size_t) ((n_logical_blks_ + 63) / 64), 0ULL);
        for (int qi = 0; qi < n_qsa_; ++qi) {
            Layer& L = layers_[(size_t) qi];
            L.blk_to_slot.assign((size_t) n_logical_blks_, -1);
            L.blk_on_disk.assign((size_t) n_logical_blks_, 0);
            L.slot_to_blk.assign((size_t) n_hot_blks_, -1);
            L.slot_dirty.assign((size_t) n_hot_blks_, 0);
            L.slot_ref.assign((size_t) n_hot_blks_, 0);
            L.slot_epoch.assign((size_t) n_hot_blks_, 0);
            L.clock_hand = 0;
            L.epoch = 1;
            L.gpu_pinned_epoch = 0;
            L.used_slots = 0;
            L.max_contig_blk = 0;
            L.all_hot_identity = true;
        }

        // Start 6 NVMe I/O worker threads (matching ExpertStream)
        n_workers_ = 6;
        stop_ = false;
        io_threads_.reserve((size_t) n_workers_);
        for (int i = 0; i < n_workers_; ++i)
            io_threads_.emplace_back([this] { worker_loop(); });

        std::fprintf(stderr,
                     "strata metal: MFlashKV ON (hot=%d cells / %d blocks = %.1f MiB RAM across %d QSA layers; "
                     "logical=%lld cells, disk block=%zu B %s, %d I/O threads, policy=%s%s)\n",
                     hot_cells(), n_hot_blks_,
                     (double) n_qsa_ * (double) hot_cells() * (double) (k_row_b_ + v_row_b_ + 2 * sc_row_b_) / (1024.0 * 1024.0),
                     n_qsa_, (long long) max_cells_, blk_disk_bytes_, os_cache_ ? "OS-cache" : "F_NOCACHE", n_workers_, reuse_ ? "reuse" : "clock",
                     pipe_rows_ > 0 ? (", pipe=" + std::to_string(pipe_rows_)).c_str() : "");
        return true;
    }

    void close() {
        if (!io_threads_.empty()) {
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                stop_ = true;
            }
            io_cv_.notify_all();
            for (auto& t : io_threads_) if (t.joinable()) t.join();
            io_threads_.clear();
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        discard_snapshot_stages();
        layers_.clear();
    }

    void bind_layer(int qi, void* kq, void* vq, void* ksc, void* vsc) {
        if (qi < 0 || qi >= n_qsa_) return;
        Layer& L = layers_[(size_t) qi];
        L.kq = static_cast<uint8_t*>(kq);
        L.vq = static_cast<uint8_t*>(vq);
        L.ksc = static_cast<uint8_t*>(ksc);
        L.vsc = static_cast<uint8_t*>(vsc);
    }

    int hot_cells() const { return n_hot_blks_ * kBlk; }
    int hot_blocks() const { return n_hot_blks_; }
    int n_qsa() const { return n_qsa_; }
    int pipe_rows() const { return pipe_rows_; }
    // Safe upper bound of distinct blocks that can simultaneously be pinned in one resolve batch
    int max_batch_blocks() const { return std::max(514, n_hot_blks_ - kSinkBlks - 16); }

    bool has_evicted(int qi) const {
        return qi >= 0 && qi < n_qsa_ && layers_[(size_t) qi].evicted_any;
    }

    // O(1) proof that every logical cell in [0, end_cell) across the first `n_layers` QSA layers is currently
    // resident in the hot RAM pool at physical cell == logical cell (so resolve_qids is a bit-exact no-op).
    bool all_hot_identity(int n_layers, int64_t end_cell) const {
        if (end_cell <= 0 || end_cell > (int64_t) hot_cells()) return false;
        const int n_blks = (int) ((end_cell + kBlk - 1) >> kBlkShift);
        const int nl = std::min(n_layers, n_qsa_);
        for (int qi = 0; qi < nl; ++qi) {
            const Layer& L = layers_[(size_t) qi];
            if (!L.all_hot_identity || L.evicted_any || L.max_contig_blk < n_blks) return false;
        }
        return true;
    }

    bool is_cold_active(int qi, int64_t pos_end) const {
        return qi >= 0 && qi < n_qsa_ && (layers_[(size_t) qi].evicted_any || pos_end > hot_cells());
    }

    // Protect the current epoch's hot-pool slots while an async GPU attention slice reads them.
    void pin_epoch(int qi) {
        if (qi >= 0 && qi < n_qsa_) layers_[(size_t) qi].gpu_pinned_epoch = layers_[(size_t) qi].epoch;
    }
    void unpin_epoch(int qi) {
        if (qi >= 0 && qi < n_qsa_) layers_[(size_t) qi].gpu_pinned_epoch = 0;
    }
    void record_pipe_overlap(double overlap_ms) {
        pipe_overlap_ms_ += overlap_ms;
        ++pipe_waves_;
    }

    void reset_layer(int qi, bool clear_disk_flags = false) {
        if (qi < 0 || qi >= n_qsa_) return;
        invalidate_read_stage();
        if (write_stage_.active) {
            if (clear_disk_flags && write_stage_.qi == qi) clear_write_stage();
            else flush_write_stage();
        }
        Layer& L = layers_[(size_t) qi];
        std::fill(L.blk_to_slot.begin(), L.blk_to_slot.end(), -1);
        if (clear_disk_flags) std::fill(L.blk_on_disk.begin(), L.blk_on_disk.end(), 0);
        std::fill(L.slot_to_blk.begin(), L.slot_to_blk.end(), -1);
        std::fill(L.slot_dirty.begin(), L.slot_dirty.end(), 0);
        std::fill(L.slot_ref.begin(), L.slot_ref.end(), 0);
        std::fill(L.slot_epoch.begin(), L.slot_epoch.end(), 0);
        L.clock_hand = 0;
        L.epoch = 1;
        L.gpu_pinned_epoch = 0;
        L.used_slots = 0;
        L.max_contig_blk = 0;
        L.evicted_any = false;
        L.all_hot_identity = true;
        pooled_synced_rows_ = 0;
    }

    void reset_all(bool clear_disk_flags = true) {
        for (int qi = 0; qi < n_qsa_; ++qi) reset_layer(qi, clear_disk_flags);
        pooled_synced_rows_ = 0;
    }

    size_t pooled_synced_rows() const { return pooled_synced_rows_; }
    void set_pooled_synced_rows(size_t rows) { pooled_synced_rows_ = rows; }
    void clamp_pooled_synced_rows(size_t rows) {
        if (rows < pooled_synced_rows_) pooled_synced_rows_ = rows;
    }

    // Detached unlinked backing file for Zero-Copy MFlashKV conversation switching.
    // Holds the full cold KV blocks (at offsets [0 .. kv_region)), synced indexer pooled rows
    // (at [pooled_off .. meta_off)), and serialized live+checkpoint running state (at meta_off).
    struct Backing {
        int fd = -1;
        std::vector<std::vector<uint8_t>> blk_on_disk;
        size_t pooled_row_bytes = 0;
        size_t pooled_rows = 0;
        size_t pooled_synced_rows = 0;
        uint64_t pooled_off = 0;
        uint64_t pooled_layer_stride = 0;
        uint64_t meta_off = 0;
        uint64_t meta_bytes = 0;
        int64_t captured_tokens = 0;

        Backing() = default;
        Backing(const Backing&) = delete;
        Backing& operator=(const Backing&) = delete;
        Backing(Backing&& o) noexcept
            : fd(o.fd), blk_on_disk(std::move(o.blk_on_disk)),
              pooled_row_bytes(o.pooled_row_bytes), pooled_rows(o.pooled_rows),
              pooled_synced_rows(o.pooled_synced_rows), pooled_off(o.pooled_off),
              pooled_layer_stride(o.pooled_layer_stride), meta_off(o.meta_off),
              meta_bytes(o.meta_bytes), captured_tokens(o.captured_tokens) {
            o.fd = -1;
            o.pooled_rows = 0;
            o.pooled_synced_rows = 0;
            o.meta_bytes = 0;
            o.captured_tokens = 0;
        }
        Backing& operator=(Backing&& o) noexcept {
            if (this != &o) {
                close();
                fd = o.fd;
                blk_on_disk = std::move(o.blk_on_disk);
                pooled_row_bytes = o.pooled_row_bytes;
                pooled_rows = o.pooled_rows;
                pooled_synced_rows = o.pooled_synced_rows;
                pooled_off = o.pooled_off;
                pooled_layer_stride = o.pooled_layer_stride;
                meta_off = o.meta_off;
                meta_bytes = o.meta_bytes;
                captured_tokens = o.captured_tokens;
                o.fd = -1;
                o.pooled_rows = 0;
                o.pooled_synced_rows = 0;
                o.meta_bytes = 0;
                o.captured_tokens = 0;
            }
            return *this;
        }
        ~Backing() { close(); }
        void close() {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
            blk_on_disk.clear();
            pooled_rows = 0;
            pooled_synced_rows = 0;
            meta_bytes = 0;
            captured_tokens = 0;
        }
        bool valid() const { return fd >= 0; }
    };

    // Flush dirty hot-pool blocks, append delta pooled rows + metadata blob to current backing fd,
    // and move ownership of the backing fd + disk bitmasks into `out`.
    // When `open_fresh` is true, opens a fresh empty backing fd and resets the live hot pool.
    // When `open_fresh` is false, caller MUST immediately call `attach_backing` (swap path).
    bool detach_backing(Backing& out, int64_t captured_tokens,
                        const void* const* pooled_ptrs, size_t pooled_row_bytes, size_t pooled_rows,
                        const void* meta_blob, size_t meta_bytes, bool open_fresh, std::string& err) {
        if (failed() || fd_ < 0 || n_qsa_ <= 0) {
            err = "mflashkv: cannot detach backing (not ready or I/O failed)";
            return false;
        }
        if (captured_tokens < 0 || captured_tokens > max_cells_) {
            err = "mflashkv: detach captured_tokens out of range";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        invalidate_read_stage();
        if (write_stage_.active && !flush_write_stage()) {
            err = "mflashkv: flush write stage failed before detach";
            return false;
        }
        flush_all();
        if (failed()) {
            err = "mflashkv: flush dirty failed before detach";
            return false;
        }

        const uint64_t pooled_off = align4k((uint64_t) n_qsa_ * (uint64_t) n_logical_blks_ * (uint64_t) blk_disk_bytes_);
        const size_t max_pooled_rows = (size_t) n_logical_blks_ + 4;
        const size_t clamped_rows = std::min(pooled_rows, max_pooled_rows);
        const uint64_t pooled_stride = pooled_row_bytes > 0
            ? align4k((uint64_t) max_pooled_rows * (uint64_t) pooled_row_bytes)
            : 0;
        const uint64_t meta_off = align4k(pooled_off + (uint64_t) n_qsa_ * pooled_stride);

        // Write only unsynced pooled rows [row0 .. clamped_rows) across all QSA layers in parallel.
        // Round row0 down to a 4 KiB page boundary so F_NOCACHE writes stay strictly aligned.
        if (pooled_ptrs != nullptr && pooled_row_bytes > 0 && clamped_rows > 0) {
            const size_t complete_rows = (size_t) (captured_tokens / kBlk);
            size_t row0 = std::min(pooled_synced_rows_, std::min(complete_rows, clamped_rows));
            if (pooled_row_bytes <= 4096 && (4096 % pooled_row_bytes) == 0) {
                const size_t rpp = 4096 / pooled_row_bytes;
                row0 = (row0 / rpp) * rpp;
            } else {
                row0 = 0;
            }
            if (row0 < clamped_rows) {
                const size_t delta_bytes = (clamped_rows - row0) * pooled_row_bytes;
                const size_t write_len = os_cache_ ? delta_bytes : align4k_sz(delta_bytes);
                const uint64_t rel_off = (uint64_t) row0 * (uint64_t) pooled_row_bytes;
                std::atomic<bool> ok{true};
                parallel_for_io((size_t) n_qsa_, [&](size_t qi, std::vector<uint8_t>& buf) {
                    const uint8_t* src = static_cast<const uint8_t*>(pooled_ptrs[qi]);
                    if (!src) return;
                    const uint64_t off = pooled_off + (uint64_t) qi * pooled_stride + rel_off;
                    if (write_len == delta_bytes) {
                        if (!pwrite_all_fd(fd_, src + rel_off, delta_bytes, off)) ok.store(false, std::memory_order_relaxed);
                    } else {
                        if (buf.size() < write_len) buf.resize(write_len);
                        std::memcpy(buf.data(), src + rel_off, delta_bytes);
                        std::memset(buf.data() + delta_bytes, 0, write_len - delta_bytes);
                        if (!pwrite_all_fd(fd_, buf.data(), write_len, off)) ok.store(false, std::memory_order_relaxed);
                    }
                });
                if (!ok.load(std::memory_order_relaxed)) {
                    err = "mflashkv: failed to write pooled rows during detach";
                    return false;
                }
            }
        }

        // Write serialized live+checkpoints metadata blob in parallel 1 MiB chunks.
        if (meta_blob != nullptr && meta_bytes > 0) {
            constexpr size_t kChunk = 1u << 20;
            const size_t n_chunks = (meta_bytes + kChunk - 1) / kChunk;
            const uint8_t* msrc = static_cast<const uint8_t*>(meta_blob);
            std::atomic<bool> ok{true};
            parallel_for_io(n_chunks, [&](size_t ci, std::vector<uint8_t>& buf) {
                const size_t off = ci * kChunk;
                const size_t n = std::min(kChunk, meta_bytes - off);
                const size_t wlen = os_cache_ ? n : align4k_sz(n);
                if (wlen == n) {
                    if (!pwrite_all_fd(fd_, msrc + off, n, meta_off + off)) ok.store(false, std::memory_order_relaxed);
                } else {
                    if (buf.size() < wlen) buf.resize(wlen);
                    std::memcpy(buf.data(), msrc + off, n);
                    std::memset(buf.data() + n, 0, wlen - n);
                    if (!pwrite_all_fd(fd_, buf.data(), wlen, meta_off + off)) ok.store(false, std::memory_order_relaxed);
                }
            });
            if (!ok.load(std::memory_order_relaxed)) {
                err = "mflashkv: failed to write metadata blob during detach";
                return false;
            }
        }

        int fresh_fd = -1;
        if (open_fresh) {
            fresh_fd = open_backing_fd(err);
            if (fresh_fd < 0) return false;
        }

        out.close();
        out.fd = fd_;
        out.blk_on_disk.resize((size_t) n_qsa_);
        for (int qi = 0; qi < n_qsa_; ++qi) {
            out.blk_on_disk[(size_t) qi] = std::move(layers_[(size_t) qi].blk_on_disk);
            layers_[(size_t) qi].blk_on_disk.assign((size_t) n_logical_blks_, 0);
        }
        out.pooled_row_bytes = pooled_row_bytes;
        out.pooled_rows = (pooled_ptrs != nullptr && pooled_row_bytes > 0) ? clamped_rows : 0;
        out.pooled_synced_rows = (pooled_ptrs != nullptr && pooled_row_bytes > 0 && clamped_rows > 0)
            ? (size_t) (captured_tokens / kBlk) : 0;
        out.pooled_off = pooled_off;
        out.pooled_layer_stride = pooled_stride;
        out.meta_off = meta_off;
        out.meta_bytes = meta_bytes;
        out.captured_tokens = captured_tokens;

        fd_ = fresh_fd;
        if (open_fresh) reset_all(true);
        swap_out_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++swap_out_count_;
        return true;
    }

    // Install a detached backing fd into live MFlashKv, read pooled rows + metadata blob in parallel,
    // and optionally warm the hot RAM pool for [0 .. restore_upto).
    bool attach_backing(Backing&& in, int64_t restore_upto,
                        void* const* pooled_ptrs, size_t pooled_row_bytes, size_t pooled_cap_rows,
                        std::vector<uint8_t>& meta_out, bool warm, std::string& err) {
        if (failed() || !in.valid() || (int) in.blk_on_disk.size() != n_qsa_) {
            err = "mflashkv: invalid backing for attach";
            return false;
        }
        if (restore_upto < 0 || restore_upto > in.captured_tokens || restore_upto > max_cells_) {
            err = "mflashkv: attach restore_upto out of range";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        invalidate_read_stage();
        clear_write_stage();

        // Read metadata blob & pooled rows BEFORE mutating live fd_ so failure keeps state clean if caller still has fd_.
        if (!read_backing_meta(in, meta_out, err)) return false;

        if (pooled_ptrs != nullptr && pooled_row_bytes > 0 && in.pooled_rows > 0) {
            if (in.pooled_row_bytes != pooled_row_bytes) {
                err = "mflashkv: backing pooled row bytes mismatch";
                return false;
            }
            const size_t want_rows = std::min(in.pooled_rows, std::min(pooled_cap_rows, (size_t) (restore_upto / kBlk) + 2));
            if (want_rows > 0) {
                const size_t need_bytes = want_rows * pooled_row_bytes;
                const size_t read_len = os_cache_ ? need_bytes : align4k_sz(need_bytes);
                std::atomic<bool> ok{true};
                parallel_for_io((size_t) n_qsa_, [&](size_t qi, std::vector<uint8_t>& buf) {
                    uint8_t* dst = static_cast<uint8_t*>(pooled_ptrs[qi]);
                    if (!dst) return;
                    const uint64_t off = in.pooled_off + (uint64_t) qi * in.pooled_layer_stride;
                    if (read_len == need_bytes) {
                        if (!pread_all_fd(in.fd, dst, need_bytes, off, true)) ok.store(false, std::memory_order_relaxed);
                    } else {
                        if (buf.size() < read_len) buf.resize(read_len);
                        if (!pread_all_fd(in.fd, buf.data(), read_len, off, true)) { ok.store(false, std::memory_order_relaxed); return; }
                        std::memcpy(dst, buf.data(), need_bytes);
                    }
                });
                if (!ok.load(std::memory_order_relaxed)) {
                    err = "mflashkv: failed to read pooled rows during attach";
                    return false;
                }
            }
        }

        if (fd_ >= 0) ::close(fd_);
        fd_ = in.fd;
        in.fd = -1;
        const int keep_blks = (int) ((restore_upto + kBlk - 1) / kBlk);
        for (int qi = 0; qi < n_qsa_; ++qi) {
            Layer& L = layers_[(size_t) qi];
            L.blk_on_disk = std::move(in.blk_on_disk[(size_t) qi]);
            if ((int) L.blk_on_disk.size() != n_logical_blks_) L.blk_on_disk.resize((size_t) n_logical_blks_, 0);
            if (restore_upto < in.captured_tokens && keep_blks < n_logical_blks_) {
                std::fill(L.blk_on_disk.begin() + keep_blks, L.blk_on_disk.end(), 0);
            }
            reset_layer(qi, false);
        }
        if (warm && restore_upto > 0) {
            for (int qi = 0; qi < n_qsa_; ++qi) warm_range(qi, restore_upto);
        }
        pooled_synced_rows_ = std::min(in.pooled_synced_rows, (size_t) (restore_upto / kBlk));
        in.close();
        swap_in_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++swap_in_count_;
        return !failed();
    }

    // Non-destructively copy leading [0 .. upto) blocks + pooled rows + metadata from `donor`
    // into a fresh live backing fd, leaving `donor` completely untouched in the swap pool.
    bool borrow_backing_prefix(const Backing& donor, int64_t upto,
                               void* const* pooled_ptrs, size_t pooled_row_bytes, size_t pooled_cap_rows,
                               std::vector<uint8_t>& meta_out, std::string& err) {
        if (failed() || !donor.valid() || (int) donor.blk_on_disk.size() != n_qsa_) {
            err = "mflashkv: invalid donor backing for borrow";
            return false;
        }
        if (upto <= 0 || upto > donor.captured_tokens || upto > max_cells_) {
            err = "mflashkv: borrow prefix out of range";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        invalidate_read_stage();
        clear_write_stage();

        if (!read_backing_meta(donor, meta_out, err)) return false;
        int fresh_fd = open_backing_fd(err);
        if (fresh_fd < 0) return false;

        const int nb = (int) ((upto + kBlk - 1) / kBlk);
        struct CopyJob { int qi, b0, cnt; };
        std::vector<CopyJob> jobs;
        for (int qi = 0; qi < n_qsa_; ++qi) {
            const auto& disk = donor.blk_on_disk[(size_t) qi];
            int b = 0;
            while (b < nb) {
                while (b < nb && !disk[(size_t) b]) ++b;
                if (b >= nb) break;
                const int b0 = b;
                while (b < nb && disk[(size_t) b] && (b - b0) < kSnapChunkBlks) ++b;
                jobs.push_back({qi, b0, b - b0});
            }
        }
        std::atomic<bool> ok{true};
        parallel_for_io(jobs.size(), [&](size_t idx, std::vector<uint8_t>& slab) {
            const CopyJob j = jobs[idx];
            const size_t bytes = (size_t) j.cnt * blk_disk_bytes_;
            if (slab.size() < bytes) slab.resize(bytes);
            const uint64_t off = disk_off(j.qi, j.b0);
            if (!pread_all_fd(donor.fd, slab.data(), bytes, off, true) ||
                !pwrite_all_fd(fresh_fd, slab.data(), bytes, off)) {
                ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!ok.load(std::memory_order_relaxed)) {
            ::close(fresh_fd);
            err = "mflashkv: failed to copy prefix blocks during borrow";
            return false;
        }

        if (pooled_ptrs != nullptr && pooled_row_bytes > 0 && donor.pooled_rows > 0) {
            if (donor.pooled_row_bytes != pooled_row_bytes) {
                ::close(fresh_fd);
                err = "mflashkv: donor pooled row bytes mismatch";
                return false;
            }
            const size_t want_rows = std::min(donor.pooled_rows, std::min(pooled_cap_rows, (size_t) (upto / kBlk) + 2));
            if (want_rows > 0) {
                const size_t need_bytes = want_rows * pooled_row_bytes;
                const size_t read_len = os_cache_ ? need_bytes : align4k_sz(need_bytes);
                parallel_for_io((size_t) n_qsa_, [&](size_t qi, std::vector<uint8_t>& buf) {
                    uint8_t* dst = static_cast<uint8_t*>(pooled_ptrs[qi]);
                    if (!dst) return;
                    const uint64_t off = donor.pooled_off + (uint64_t) qi * donor.pooled_layer_stride;
                    if (read_len == need_bytes) {
                        if (!pread_all_fd(donor.fd, dst, need_bytes, off, true)) ok.store(false, std::memory_order_relaxed);
                    } else {
                        if (buf.size() < read_len) buf.resize(read_len);
                        if (!pread_all_fd(donor.fd, buf.data(), read_len, off, true)) { ok.store(false, std::memory_order_relaxed); return; }
                        std::memcpy(dst, buf.data(), need_bytes);
                    }
                });
                if (!ok.load(std::memory_order_relaxed)) {
                    ::close(fresh_fd);
                    err = "mflashkv: failed to read donor pooled rows during borrow";
                    return false;
                }
            }
        }

        if (fd_ >= 0) ::close(fd_);
        fd_ = fresh_fd;
        for (int qi = 0; qi < n_qsa_; ++qi) {
            Layer& L = layers_[(size_t) qi];
            std::fill(L.blk_on_disk.begin(), L.blk_on_disk.end(), 0);
            const auto& d = donor.blk_on_disk[(size_t) qi];
            for (int b = 0; b < nb && b < (int) d.size(); ++b) L.blk_on_disk[(size_t) b] = d[(size_t) b];
            reset_layer(qi, false);
            warm_range(qi, upto);
        }
        pooled_synced_rows_ = 0; // fresh fd does not have pooled rows written yet
        swap_in_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++swap_in_count_;
        return !failed();
    }

    // Read metadata blob directly from a parked Backing without touching the live hot pool or fd_.
    bool read_backing_meta(const Backing& b, std::vector<uint8_t>& meta_out, std::string& err) {
        if (!b.valid()) { err = "mflashkv: backing not valid"; return false; }
        meta_out.resize((size_t) b.meta_bytes);
        if (b.meta_bytes == 0) return true;
        constexpr size_t kChunk = 1u << 20;
        const size_t n_chunks = ((size_t) b.meta_bytes + kChunk - 1) / kChunk;
        std::atomic<bool> ok{true};
        parallel_for_io(n_chunks, [&](size_t ci, std::vector<uint8_t>& buf) {
            const size_t off = ci * kChunk;
            const size_t n = std::min(kChunk, (size_t) b.meta_bytes - off);
            const size_t rlen = os_cache_ ? n : align4k_sz(n);
            if (rlen == n) {
                if (!pread_all_fd(b.fd, meta_out.data() + off, n, b.meta_off + off, false)) ok.store(false, std::memory_order_relaxed);
            } else {
                if (buf.size() < rlen) buf.resize(rlen);
                if (!pread_all_fd(b.fd, buf.data(), rlen, b.meta_off + off, true)) { ok.store(false, std::memory_order_relaxed); return; }
                std::memcpy(meta_out.data() + off, buf.data(), n);
            }
        });
        if (!ok.load(std::memory_order_relaxed)) {
            err = "mflashkv: failed to read backing metadata blob";
            return false;
        }
        return true;
    }

    // Read a linear K/V part (0=k, 1=v, 2=ksc, 3=vsc) directly from a parked Backing without disturbing live state.
    bool read_backing_part(const Backing& b, int qi, int part, size_t offset, void* dst, size_t n) {
        if (!b.valid() || qi < 0 || qi >= n_qsa_ || qi >= (int) b.blk_on_disk.size() || part < 0 || part >= 4) return false;
        if (n == 0) return true;
        const size_t part_blk_len = part_len(part);
        const size_t part_disk_off = part_off(part);
        const size_t max_part_bytes = (size_t) n_logical_blks_ * part_blk_len;
        if (offset > max_part_bytes || n > max_part_bytes - offset) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        const auto& disk = b.blk_on_disk[(size_t) qi];
        const int b0 = (int) (offset / part_blk_len);
        const int b1 = (int) ((offset + n - 1) / part_blk_len);
        struct Run { int b0, nb; };
        std::vector<Run> runs;
        for (int blk = b0; blk <= b1; ++blk) {
            const size_t blk_start = (size_t) blk * part_blk_len;
            const size_t in_blk = (blk == b0) ? (offset - blk_start) : 0;
            const size_t take = std::min(part_blk_len - in_blk, (offset + n) - (blk_start + in_blk));
            const size_t dst_off = (blk_start + in_blk) - offset;
            if (blk >= (int) disk.size() || !disk[(size_t) blk]) {
                std::memset(out + dst_off, 0, take);
                continue;
            }
            if (!runs.empty() && runs.back().b0 + runs.back().nb == blk && runs.back().nb < kSnapChunkBlks) {
                ++runs.back().nb;
            } else {
                runs.push_back({blk, 1});
            }
        }
        if (runs.empty()) return true;
        std::atomic<bool> ok{true};
        parallel_for_io(runs.size(), [&](size_t idx, std::vector<uint8_t>& slab) {
            const Run r = runs[idx];
            const size_t slab_b = (size_t) r.nb * blk_disk_bytes_;
            if (slab.size() < slab_b) slab.resize(slab_b);
            if (!pread_all_fd(b.fd, slab.data(), slab_b, disk_off(qi, r.b0), true)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            for (int i = 0; i < r.nb; ++i) {
                const int blk = r.b0 + i;
                const size_t blk_start = (size_t) blk * part_blk_len;
                const size_t in_blk = (blk == b0) ? (offset - blk_start) : 0;
                const size_t take = std::min(part_blk_len - in_blk, (offset + n) - (blk_start + in_blk));
                const size_t dst_off = (blk_start + in_blk) - offset;
                std::memcpy(out + dst_off, slab.data() + (size_t) i * blk_disk_bytes_ + part_disk_off + in_blk, take);
            }
        });
        return ok.load(std::memory_order_relaxed);
    }

    // Read pooled indexer bytes directly from a parked Backing without disturbing live state.
    bool read_backing_pooled(const Backing& b, int qi, size_t offset, void* dst, size_t n) const {
        if (!b.valid() || qi < 0 || qi >= n_qsa_) return false;
        if (n == 0) return true;
        const size_t max_b = b.pooled_rows * b.pooled_row_bytes;
        if (offset > max_b || n > max_b - offset) return false;
        const uint64_t base_off = b.pooled_off + (uint64_t) qi * b.pooled_layer_stride + offset;
        if (os_cache_) return pread_all_fd(b.fd, dst, n, base_off, true);
        const uint64_t aligned_off = base_off & ~uint64_t(4095u);
        const size_t lead = (size_t) (base_off - aligned_off);
        const size_t rlen = align4k_sz(lead + n);
        std::vector<uint8_t> tmp(rlen);
        if (!pread_all_fd(b.fd, tmp.data(), rlen, aligned_off, true)) return false;
        std::memcpy(dst, tmp.data() + lead, n);
        return true;
    }

    // Sequentially warm the hot RAM pool right after a conversation snapshot restore (`reset_layer(qi, false)`):
    // loads sink blocks [0..kSinkBlks) + the most recent (n_hot_blks_ - kSinkBlks) blocks in contiguous 64-block
    // runs across 6 I/O threads straight from hot OS page cache, avoiding multi-second cold-start resolve thrashing
    // on long-context conversation switches. 100% bit-exact; opt-out via STRATA_METAL_KV_WARM_RESTORE=0.
    void warm_range(int qi, int64_t upto) {
        if (write_stage_.active) flush_write_stage();
        if (!warm_restore_ || failed() || upto <= 0 || qi < 0 || qi >= n_qsa_) {
            if (qi == n_qsa_ - 1 && stages_allocated_) release_snapshot_stages();
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        Layer& L = layers_[(size_t) qi];
        const int n_blks = std::min(n_logical_blks_, (int) ((upto + kBlk - 1) / kBlk));
        if (n_blks <= 0) return;
        read_jobs_buf_.clear();
        zero_slots_buf_.clear();
        auto map_span = [&](int b0, int count, int s0) {
            for (int i = 0; i < count; ++i) {
                const int b = b0 + i;
                const int s = s0 + i;
                L.blk_to_slot[(size_t) b] = s;
                L.slot_to_blk[(size_t) s] = b;
                L.slot_dirty[(size_t) s] = 0;
                L.slot_ref[(size_t) s] = 1;
                L.slot_epoch[(size_t) s] = L.epoch;
                if (L.blk_on_disk[(size_t) b]) read_jobs_buf_.push_back({false, qi, b, s});
                else zero_slots_buf_.push_back(s);
            }
        };
        if (n_blks <= n_hot_blks_) {
            map_span(0, n_blks, 0);
            L.used_slots = n_blks;
            L.evicted_any = false;
            L.max_contig_blk = n_blks;
            L.all_hot_identity = true;
        } else {
            const int sinks = std::min(kSinkBlks, n_hot_blks_);
            const int tail_n = n_hot_blks_ - sinks;
            map_span(0, sinks, 0);
            if (tail_n > 0) map_span(n_blks - tail_n, tail_n, sinks);
            L.used_slots = n_hot_blks_;
            L.evicted_any = true;
            L.max_contig_blk = sinks;
            L.all_hot_identity = false;
        }
        L.clock_hand = 0;
        for (int s : zero_slots_buf_) zero_slot(L, s);
        if (!read_jobs_buf_.empty()) run_jobs(read_jobs_buf_, true);
        warm_restore_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (qi == n_qsa_ - 1 && stages_allocated_) release_snapshot_stages();
    }

    // Prepare physical hot-pool cells for `qsa_prep` writing `[pos0, pos0 + Tn)` on layer `qi`.
    // Leaves those blocks pinned in the current `L.epoch` so the following `resolve_qids` never evicts them.
    void prepare_write(int qi, int64_t pos0, int Tn, int32_t* wmap_out) {
        if (stages_allocated_) {
            if (write_stage_.active) flush_write_stage();
            release_snapshot_stages();
        }
        Layer& L = layers_[(size_t) qi];
        advance_epoch(L);
        const int b0 = (int) (pos0 >> kBlkShift);
        const int b1 = (int) ((pos0 + Tn - 1) >> kBlkShift);

        std::vector<IoJob> jobs;
        std::vector<int> newly_assigned;
        for (int b = b0; b <= b1; ++b) {
            int s = L.blk_to_slot[(size_t) b];
            if (s >= 0) {
                L.slot_epoch[(size_t) s] = L.epoch;
                // Appending to a partial block is a write, not another independent query.
                if (!reuse_ || !L.slot_ref[(size_t) s]) L.slot_ref[(size_t) s] = 1;
                L.slot_dirty[(size_t) s] = 1;
                continue;
            }
            // Need a slot for block b
            s = alloc_slot(qi, L, b, jobs);
            L.slot_epoch[(size_t) s] = L.epoch;
            L.slot_ref[(size_t) s] = 1;
            L.slot_dirty[(size_t) s] = 1;
            // If writing starts mid-block (or ends before block end) and the block already exists on SSD,
            // pre-load its existing cells so untouched cells in the same 4-cell block are preserved.
            const int64_t blk_start = (int64_t) b << kBlkShift;
            const bool partial_lead = (pos0 > blk_start);
            if (partial_lead && L.blk_on_disk[(size_t) b]) {
                newly_assigned.push_back(s);
            }
        }
        // Flush any dirty victims first, then read any partial existing blocks from SSD
        if (!jobs.empty()) run_jobs(jobs);
        if (!newly_assigned.empty()) {
            std::vector<IoJob> rjobs;
            rjobs.reserve(newly_assigned.size());
            for (int s : newly_assigned) rjobs.push_back({false, qi, L.slot_to_blk[(size_t) s], s});
            run_jobs(rjobs);
            misses_ += (uint64_t) rjobs.size();
        }
        for (int t = 0; t < Tn; ++t) {
            const int64_t c = pos0 + t;
            const int b = (int) (c >> kBlkShift);
            const int s = L.blk_to_slot[(size_t) b];
            wmap_out[t] = (s << kBlkShift) | (int) (c & (kBlk - 1));
        }
    }

    // Resolve `n_tok` rows of logical cell IDs in `qids` (stride = `budget`) in-place to physical hot-pool cells.
    // `new_epoch`: false when called right after `prepare_write` in the same step (keeps written blocks pinned);
    //              true for subsequent greedy prefill slices after the first.
    void resolve_qids(int qi, int n_tok, int64_t pos0, int32_t* qids, int budget,
                      bool init_identity_if_small, bool new_epoch = false) {
        if (stages_allocated_) {
            if (write_stage_.active) flush_write_stage();
            release_snapshot_stages();
        }
        const auto t0 = std::chrono::steady_clock::now();
        Layer& L = layers_[(size_t) qi];
        if (new_epoch) advance_epoch(L);
        // Pass 1: optionally fill identity for small contexts (fuse_ path), pin all resident hits, collect cold misses
        miss_blks_buf_.clear();
        // Track dedup of miss_blks using a temporary sentinel (-2) in blk_to_slot
        for (int t = 0; t < n_tok; ++t) {
            const int64_t n_kv = pos0 + t + 1;
            const int width = (int) std::min<int64_t>(n_kv, budget);
            int32_t* row = qids + (size_t) t * (size_t) budget;
            if (init_identity_if_small && n_kv <= budget) {
                for (int c = 0; c < width; ++c) row[c] = c;
            }
            int prev_b = -1;
            for (int c = 0; c < width; ++c) {
                const int cell = row[c];
                if (cell < 0) continue;
                const int b = cell >> kBlkShift;
                if (b == prev_b) continue;
                prev_b = b;
                const int s = L.blk_to_slot[(size_t) b];
                if (s >= 0) {
                    // One promotion per independent slice. Repeated rows within a
                    // single prefill batch must not saturate a one-off reference.
                    auto& credit = L.slot_ref[(size_t) s];
                    if (!reuse_) credit = 1;
                    else if (L.slot_epoch[(size_t) s] != L.epoch && credit < kMaxCredit) ++credit;
                    L.slot_epoch[(size_t) s] = L.epoch;
                    ++hits_;
                } else if (s == -1) {
                    L.blk_to_slot[(size_t) b] = -2;   // mark queued
                    miss_blks_buf_.push_back(b);
                }
            }
        }

        if (!miss_blks_buf_.empty()) {
            std::sort(miss_blks_buf_.begin(), miss_blks_buf_.end());
            flush_jobs_buf_.clear();
            read_jobs_buf_.clear();
            zero_slots_buf_.clear();
            for (int b : miss_blks_buf_) {
                L.blk_to_slot[(size_t) b] = -1;
                const int s = alloc_slot(qi, L, b, flush_jobs_buf_);
                L.slot_epoch[(size_t) s] = L.epoch;
                L.slot_ref[(size_t) s] = 1;
                L.slot_dirty[(size_t) s] = 0;
                if (L.blk_on_disk[(size_t) b]) {
                    read_jobs_buf_.push_back({false, qi, b, s});
                } else {
                    zero_slots_buf_.push_back(s);
                }
            }
            if (!flush_jobs_buf_.empty()) run_jobs(flush_jobs_buf_);
            for (int s : zero_slots_buf_) zero_slot(L, s);
            if (!read_jobs_buf_.empty()) run_jobs(read_jobs_buf_, true);   // sorted miss_blks
            misses_ += (uint64_t) read_jobs_buf_.size();
        }

        // Pass 2: rewrite logical cell IDs in-place to physical hot-pool cell IDs
        for (int t = 0; t < n_tok; ++t) {
            const int64_t n_kv = pos0 + t + 1;
            const int width = (int) std::min<int64_t>(n_kv, budget);
            int32_t* row = qids + (size_t) t * (size_t) budget;
            int prev_b = -1, prev_s = -1;
            for (int c = 0; c < width; ++c) {
                const int cell = row[c];
                if (cell < 0) continue;
                const int b = cell >> kBlkShift;
                if (b != prev_b) {
                    prev_b = b;
                    prev_s = L.blk_to_slot[(size_t) b];
                }
                row[c] = (prev_s << kBlkShift) | (cell & (kBlk - 1));
            }
        }
        resolve_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Greedily find the largest token count `ns >= 1` starting at `t0` (up to `max_rows` if > 0) whose union of unique
    // 4-cell blocks in `qids` fits inside `cap_blocks` (default `max_batch_blocks()`). Guarantees zero hot-pool overflow!
    int plan_prefill_slice(int64_t pos0, int t0, int T, const int32_t* qids, int budget,
                           int cap_blocks = 0, int max_rows = 0) const {
        const int cap = (cap_blocks > 0) ? std::min(cap_blocks, max_batch_blocks()) : max_batch_blocks();
        const int t_end = (max_rows > 0) ? std::min(T, t0 + max_rows) : T;
        // Reusable L1-resident bitset over n_logical_blks_ (16 KB at 512K, 32 KB at 1M) — single pass per row!
        const size_t nwords = (size_t) ((n_logical_blks_ + 63) / 64);
        if (plan_seen_.size() < nwords) plan_seen_.assign(nwords, 0ULL);
        else std::memset(plan_seen_.data(), 0, nwords * sizeof(uint64_t));
        uint64_t* seen = plan_seen_.data();
        int uniq = 0;
        int t = t0;
        for (; t < t_end; ++t) {
            const int64_t n_kv = pos0 + t + 1;
            const int width = (int) std::min<int64_t>(n_kv, budget);
            const int32_t* row = qids + (size_t) t * (size_t) budget;
            int add = 0;
            int prev_b = -1;
            for (int c = 0; c < width; ++c) {
                const int cell = row[c];
                if (cell < 0) continue;
                const int b = cell >> kBlkShift;
                if (b == prev_b) continue;
                prev_b = b;
                const uint64_t bit = 1ULL << (b & 63);
                uint64_t& w = seen[(size_t) (b >> 6)];
                if (!(w & bit)) {
                    w |= bit;
                    ++add;
                }
            }
            if (t > t0 && uniq + add > cap) break;
            uniq += add;
        }
        return std::max(1, t - t0);
    }

    // A hint only. Use the next logical rows already selected by QSA before the GPU
    // runs the current slice. Never mutate the maps, copy KV or pin/evict a slot here.
    void advise_next(int qi, int rows, const int32_t* ids, int budget) {
#ifdef F_RDADVISE
        if (!advise_ || rows <= 0 || failed()) return;
        const Layer& l = layers_[(size_t) qi];
        std::vector<int> blocks;
        int prev = -1;
        for (int i = 0; i < std::min(rows, 8) * budget; ++i) {
            if (ids[i] < 0) continue;
            const int b = ids[i] >> kBlkShift;
            if (b == prev || b >= n_logical_blks_) continue;
            prev = b;
            if (l.blk_to_slot[b] < 0 && l.blk_on_disk[b]) blocks.push_back(b);
        }
        std::sort(blocks.begin(), blocks.end());
        blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
        int hints = 0;
        for (size_t i = 0; i < blocks.size() && hints < 8; ) {
            const int first = blocks[i++];
            int len = 1;
            while (i < blocks.size() && blocks[i] == first + len && len < kMaxRunBlks) { ++i; ++len; }
            if (len < 4) continue;
            struct radvisory hint{(off_t) disk_off(qi, first), (int) (len * blk_disk_bytes_)};
            if (::fcntl(fd_, F_RDADVISE, &hint) == 0) advised_bytes_ += hint.ra_count;
            ++hints;
        }
#endif
    }

    // Flush all dirty hot-pool blocks of layer `qi` (or all layers) to the SSD backing file.
    void flush_layer(int qi) {
        if (qi < 0 || qi >= n_qsa_) return;
        invalidate_read_stage();
        if (write_stage_.active) flush_write_stage();
        Layer& L = layers_[(size_t) qi];
        std::vector<IoJob> jobs;
        for (int s = 0; s < n_hot_blks_; ++s) {
            if (L.slot_dirty[(size_t) s] && L.slot_to_blk[(size_t) s] >= 0) {
                jobs.push_back({true, qi, L.slot_to_blk[(size_t) s], s});
                L.slot_dirty[(size_t) s] = 0;
                L.blk_on_disk[(size_t) L.slot_to_blk[(size_t) s]] = 1;
            }
        }
        if (!jobs.empty()) run_jobs(jobs);
    }

    void flush_all() {
        invalidate_read_stage();
        if (write_stage_.active) flush_write_stage();
        std::vector<IoJob> jobs;
        for (int qi = 0; qi < n_qsa_; ++qi) {
            Layer& L = layers_[(size_t) qi];
            for (int s = 0; s < n_hot_blks_; ++s) {
                if (L.slot_dirty[(size_t) s] && L.slot_to_blk[(size_t) s] >= 0) {
                    jobs.push_back({true, qi, L.slot_to_blk[(size_t) s], s});
                    L.slot_dirty[(size_t) s] = 0;
                    L.blk_on_disk[(size_t) L.slot_to_blk[(size_t) s]] = 1;
                }
            }
        }
        if (!jobs.empty()) run_jobs(jobs);
    }

    // Copy logical cells [pos0, pos0 + Tn) from QSA layer `qi_src` to `qi_dst` (opt-in T=1 prefill -> T=3 decode).
    void clone_range(int qi_src, int qi_dst, int64_t pos0, int Tn) {
        if (Tn <= 0 || qi_src == qi_dst || qi_src < 0 || qi_dst < 0 || qi_src >= n_qsa_ || qi_dst >= n_qsa_) return;
        invalidate_read_stage();
        if (write_stage_.active) flush_write_stage();
        const int b0 = (int) (pos0 >> kBlkShift);
        const int b1 = (int) ((pos0 + Tn - 1) >> kBlkShift);
        const int nb_tot = b1 - b0 + 1;
        Layer& Ls = layers_[(size_t) qi_src];
        Layer& Ld = layers_[(size_t) qi_dst];
        std::vector<uint8_t> slab;
        for (int off_b = 0; off_b < nb_tot; off_b += 256) {
            const int cnt = std::min(256, nb_tot - off_b);
            const int bb = b0 + off_b;
            const size_t slab_b = (size_t) cnt * blk_disk_bytes_;
            if (slab.size() < slab_b) slab.resize(slab_b);
            bool any_src_disk = false;
            for (int i = 0; i < cnt; ++i)
                if (Ls.blk_to_slot[(size_t) (bb + i)] < 0 && Ls.blk_on_disk[(size_t) (bb + i)]) { any_src_disk = true; break; }
            if (any_src_disk) {
                if (!pread_all(slab.data(), slab_b, disk_off(qi_src, bb), true)) { io_failed_ = true; return; }
            }
            else std::memset(slab.data(), 0, slab_b);
            for (int i = 0; i < cnt; ++i) {
                const int b = bb + i;
                uint8_t* d = slab.data() + (size_t) i * blk_disk_bytes_;
                const int ss = Ls.blk_to_slot[(size_t) b];
                if (ss >= 0) {
                    std::memcpy(d + off_k_, Ls.kq + (size_t) ss * len_k_, len_k_);
                    std::memcpy(d + off_v_, Ls.vq + (size_t) ss * len_v_, len_v_);
                    std::memcpy(d + off_ks_, Ls.ksc + (size_t) ss * len_sc_, len_sc_);
                    std::memcpy(d + off_vs_, Ls.vsc + (size_t) ss * len_sc_, len_sc_);
                }
                const int sd = Ld.blk_to_slot[(size_t) b];
                if (sd >= 0) {
                    std::memcpy(Ld.kq + (size_t) sd * len_k_, d + off_k_, len_k_);
                    std::memcpy(Ld.vq + (size_t) sd * len_v_, d + off_v_, len_v_);
                    std::memcpy(Ld.ksc + (size_t) sd * len_sc_, d + off_ks_, len_sc_);
                    std::memcpy(Ld.vsc + (size_t) sd * len_sc_, d + off_vs_, len_sc_);
                    Ld.slot_dirty[(size_t) sd] = 0;
                } else {
                    Ld.all_hot_identity = false;
                }
                Ld.blk_on_disk[(size_t) b] = 1;
            }
            if (!pwrite_all(slab.data(), slab_b, disk_off(qi_dst, bb))) { io_failed_ = true; return; }
        }
    }

    // Authoritative linear snapshot read/write for conversation_snapshot.cpp (part: 0=k, 1=v, 2=ksc, 3=vsc).
    // Single-pass parallel staging across the 6 I/O threads:
    //   * snapshot_read(part=0) reads cold blocks ONCE in parallel slabs and caches cold (V, Ksc, Vsc) in RAM for
    //     parts 1..3 (eliminates 4x cold-block F_NOCACHE read amplification during spill).
    //   * snapshot_write(parts 0..3) coalesces all 4 parts of a layer in RAM and writes complete blocks ONCE in
    //     parallel slabs with zero preads (eliminates 3x full-layer RMW preads + 4x write amplification on restore).
    bool snapshot_read(int qi, int part, size_t offset, void* dst, size_t n) {
        if (failed()) return false;
        if (n == 0) return true;
        if (qi < 0 || qi >= n_qsa_ || part < 0 || part >= 4) return false;
        if (write_stage_.active && !flush_write_stage()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        const Layer& L = layers_[(size_t) qi];
        const size_t part_blk_len = part_len(part);
        const size_t part_disk_off = part_off(part);
        const size_t max_part_bytes = (size_t) n_logical_blks_ * part_blk_len;
        if (offset > max_part_bytes || n > max_part_bytes - offset) return false;
        const uint8_t* hot_base = part_ptr(L, part);
        uint8_t* out = static_cast<uint8_t*>(dst);

        const int b0 = (int) (offset / part_blk_len);
        const int b1 = (int) ((offset + n - 1) / part_blk_len);

        struct ColdRun { int b0, nb; };
        std::vector<ColdRun> cold_runs;

        const bool use_rcache = (part > 0 && read_stage_.qi == qi && !read_stage_.cold_idx.empty());
        const uint8_t* rcache_base = use_rcache
            ? (part == 1 ? read_stage_.v.data() : (part == 2 ? read_stage_.ksc.data() : read_stage_.vsc.data()))
            : nullptr;

        for (int b = b0; b <= b1; ++b) {
            const size_t blk_start = (size_t) b * part_blk_len;
            const size_t in_blk = (b == b0) ? (offset - blk_start) : 0;
            const size_t take = std::min(part_blk_len - in_blk, (offset + n) - (blk_start + in_blk));
            const size_t dst_off = (blk_start + in_blk) - offset;
            const int s = L.blk_to_slot[(size_t) b];
            if (s >= 0) {
                std::memcpy(out + dst_off, hot_base + (size_t) s * part_blk_len + in_blk, take);
                continue;
            }
            if (!L.blk_on_disk[(size_t) b]) {
                std::memset(out + dst_off, 0, take);
                continue;
            }
            if (use_rcache) {
                const int ci = read_stage_.cold_idx[(size_t) b];
                if (ci >= 0) {
                    std::memcpy(out + dst_off, rcache_base + (size_t) ci * part_blk_len + in_blk, take);
                    continue;
                }
            }
            if (!cold_runs.empty() &&
                cold_runs.back().b0 + cold_runs.back().nb == b &&
                cold_runs.back().nb < kSnapChunkBlks) {
                ++cold_runs.back().nb;
            } else {
                cold_runs.push_back({b, 1});
            }
        }

        if (!cold_runs.empty()) {
            bool populate_cache = false;
            if (part == 0) {
                if (read_stage_.qi != qi) {
                    clear_read_stage();
                    read_stage_.qi = qi;
                    if ((int) read_stage_.cold_idx.size() != n_logical_blks_) {
                        read_stage_.cold_idx.assign((size_t) n_logical_blks_, -1);
                    }
                    const size_t per_blk = len_v_ + 2 * len_sc_;
                    read_stage_.max_cached_blks = per_blk ? (kMaxReadStageBytes / per_blk) : 0;
                }
                size_t add = 0;
                for (const auto& run : cold_runs) {
                    for (int i = 0; i < run.nb; ++i) {
                        const int b = run.b0 + i;
                        if (read_stage_.cold_idx[(size_t) b] < 0 &&
                            (size_t) read_stage_.n_cached + add < read_stage_.max_cached_blks) {
                            ++add;
                        }
                    }
                }
                if (add > 0) {
                    const size_t new_n = (size_t) read_stage_.n_cached + add;
                    read_stage_.v.resize(new_n * len_v_);
                    read_stage_.ksc.resize(new_n * len_sc_);
                    read_stage_.vsc.resize(new_n * len_sc_);
                    for (const auto& run : cold_runs) {
                        for (int i = 0; i < run.nb; ++i) {
                            const int b = run.b0 + i;
                            if (read_stage_.cold_idx[(size_t) b] < 0 &&
                                (size_t) read_stage_.n_cached < new_n) {
                                read_stage_.cold_idx[(size_t) b] = read_stage_.n_cached++;
                            }
                        }
                    }
                    stages_allocated_ = true;
                }
                populate_cache = (read_stage_.n_cached > 0);
            }

            parallel_for_io(cold_runs.size(), [&](size_t idx, std::vector<uint8_t>& slab) {
                const ColdRun run = cold_runs[idx];
                const size_t slab_b = (size_t) run.nb * blk_disk_bytes_;
                if (slab.size() < slab_b) slab.resize(slab_b);
                if (!pread_all(slab.data(), slab_b, disk_off(qi, run.b0))) {
                    io_failed_.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int i = 0; i < run.nb; ++i) {
                    const int b = run.b0 + i;
                    const uint8_t* blk_p = slab.data() + (size_t) i * blk_disk_bytes_;
                    const size_t blk_start = (size_t) b * part_blk_len;
                    const size_t in_blk = (b == b0) ? (offset - blk_start) : 0;
                    const size_t take = std::min(part_blk_len - in_blk, (offset + n) - (blk_start + in_blk));
                    const size_t dst_off = (blk_start + in_blk) - offset;
                    std::memcpy(out + dst_off, blk_p + part_disk_off + in_blk, take);
                    if (populate_cache) {
                        const int ci = read_stage_.cold_idx[(size_t) b];
                        if (ci >= 0) {
                            std::memcpy(read_stage_.v.data() + (size_t) ci * len_v_, blk_p + off_v_, len_v_);
                            std::memcpy(read_stage_.ksc.data() + (size_t) ci * len_sc_, blk_p + off_ks_, len_sc_);
                            std::memcpy(read_stage_.vsc.data() + (size_t) ci * len_sc_, blk_p + off_vs_, len_sc_);
                        }
                    }
                }
            });
            if (failed()) return false;
        }
        snap_read_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool snapshot_write(int qi, int part, size_t offset, const void* src, size_t n) {
        if (failed()) return false;
        if (n == 0) return true;
        if (qi < 0 || qi >= n_qsa_ || part < 0 || part >= 4) return false;
        const size_t part_blk_len = part_len(part);
        const size_t max_part_bytes = (size_t) n_logical_blks_ * part_blk_len;
        if (offset > max_part_bytes || n > max_part_bytes - offset) return false;

        invalidate_read_stage();
        if (write_stage_.active && write_stage_.qi != qi) {
            if (!flush_write_stage()) return false;
        }

        const size_t staged_now = write_stage_.total_bytes();
        const bool can_stage = (offset == write_stage_.written[(size_t) part]) &&
                               (staged_now + n <= kMaxWriteStageBytes);
        if (can_stage) {
            write_stage_.active = true;
            write_stage_.qi = qi;
            stages_allocated_ = true;
            auto& dst_vec = write_stage_.data[(size_t) part];
            const size_t old_sz = dst_vec.size();
            dst_vec.resize(old_sz + n);
            std::memcpy(dst_vec.data() + old_sz, src, n);
            write_stage_.written[(size_t) part] = offset + n;

            // Flush immediately once all 4 parts cover the exact same non-zero cell extent.
            const size_t w0 = write_stage_.written[0];
            if (w0 > 0 && k_row_b_ > 0 && (w0 % k_row_b_) == 0) {
                const size_t cells = w0 / k_row_b_;
                if (write_stage_.written[1] == cells * v_row_b_ &&
                    write_stage_.written[2] == cells * sc_row_b_ &&
                    write_stage_.written[3] == cells * sc_row_b_) {
                    return flush_write_stage();
                }
            }
            return true;
        }

        // Fallback for non-contiguous offsets or layers larger than kMaxWriteStageBytes.
        if (write_stage_.active && !flush_write_stage()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        Layer& L = layers_[(size_t) qi];
        const size_t part_disk_off = part_off(part);
        const uint8_t* in = static_cast<const uint8_t*>(src);
        std::vector<uint8_t> slab;
        size_t pos = offset, rem = n;
        while (rem > 0) {
            const int b0 = (int) (pos / part_blk_len);
            if (b0 < 0 || b0 >= n_logical_blks_) return false;
            const size_t in_blk0 = pos % part_blk_len;
            int nb = 1;
            if (in_blk0 == 0 && rem >= part_blk_len) {
                nb = std::min<int>(kSnapChunkBlks, std::min<int>(n_logical_blks_ - b0, (int) (rem / part_blk_len)));
            }
            const size_t slab_b = (size_t) nb * blk_disk_bytes_;
            if (slab.size() < slab_b) slab.resize(slab_b);
            bool any_on_disk = false;
            for (int i = 0; i < nb; ++i)
                if (L.blk_on_disk[(size_t) (b0 + i)]) { any_on_disk = true; break; }
            if (any_on_disk) {
                if (!pread_all(slab.data(), slab_b, disk_off(qi, b0), true)) return false;
            } else {
                std::memset(slab.data(), 0, slab_b);
            }
            for (int i = 0; i < nb; ++i) {
                const int b = b0 + i;
                const size_t in_blk = (i == 0) ? in_blk0 : 0;
                const size_t take = std::min(rem, part_blk_len - in_blk);
                std::memcpy(slab.data() + (size_t) i * blk_disk_bytes_ + part_disk_off + in_blk, in, take);
                const int s = L.blk_to_slot[(size_t) b];
                if (s >= 0) {
                    std::memcpy(part_ptr(L, part) + (size_t) s * part_blk_len + in_blk, in, take);
                    L.slot_dirty[(size_t) s] = 0;
                } else {
                    L.all_hot_identity = false;
                }
                L.blk_on_disk[(size_t) b] = 1;
                in += take; pos += take; rem -= take;
            }
            if (!pwrite_all(slab.data(), slab_b, disk_off(qi, b0))) { io_failed_ = true; return false; }
        }
        snap_write_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Sticky until a new backing file is created. Never expose a failed read
    // to the sampler, even when the I/O happened inside a Metal cut callback.
    bool failed() const { return io_failed_.load(std::memory_order_relaxed); }
    bool check_io(std::string& err) const {
        if (!failed()) return true;
        err = "MFlashKV backing file I/O failed; reload the engine";
        return false;
    }
#ifdef STRATA_KV_TEST
    int test_fd() const { return fd_; }
#endif
    struct Stats {
        uint64_t hits, misses, evicts, flushes, read_bytes, write_bytes;
        double resolve_ms;
        uint64_t read_runs, advised_bytes, disk_block;
        double pipe_overlap_ms;
        uint64_t pipe_waves;
        double warm_restore_ms, snap_read_ms, snap_write_ms;
        double swap_out_ms, swap_in_ms;
        uint64_t swap_out_count, swap_in_count;
    };

    // Snapshot from the caller thread between batches (after run_jobs has joined).
    Stats stats() const {
        return {hits_, misses_, evicts_, flushes_.load(), read_bytes_.load(), write_bytes_.load(), resolve_ms_, read_runs_, advised_bytes_, blk_disk_bytes_, pipe_overlap_ms_, pipe_waves_, warm_restore_ms_, snap_read_ms_, snap_write_ms_, swap_out_ms_, swap_in_ms_, swap_out_count_, swap_in_count_};
    }

    void report(FILE* f) const {
        const uint64_t tot = hits_ + misses_;
        const double hr = tot ? 100.0 * (double) hits_ / (double) tot : 100.0;
        std::fprintf(f,
                     "strata metal MFlashKV: hits=%llu misses=%llu (%.2f%% hit), evicts=%llu flushes=%llu, "
                     "SSD read=%.1f MiB write=%.1f MiB, resolve=%.1f ms\n",
                     (unsigned long long) hits_, (unsigned long long) misses_, hr,
                     (unsigned long long) evicts_, (unsigned long long) flushes_,
                     (double) read_bytes_ / (1024.0 * 1024.0), (double) write_bytes_ / (1024.0 * 1024.0),
                     resolve_ms_);
        if (read_gap_ != kMaxReadGap || advise_ || blk_disk_bytes_ % 4096 != 0 || pipe_rows_ > 0 ||
            warm_restore_ms_ > 0.0 || snap_read_ms_ > 0.0 || snap_write_ms_ > 0.0 ||
            swap_out_count_ > 0 || swap_in_count_ > 0)
            std::fprintf(f, "strata metal KV I/O: gap=%d block=%zu reads=%llu requested_blocks=%llu advised_bytes=%llu pipe=%d waves=%llu overlap=%.1f ms warm_restore=%.1f ms snap_rd=%.1f ms snap_wr=%.1f ms swap_out=%llu(%.1f ms) swap_in=%llu(%.1f ms) failed=%d\n",
                         read_gap_, blk_disk_bytes_, (unsigned long long) read_runs_, (unsigned long long) misses_,
                         (unsigned long long) advised_bytes_, pipe_rows_, (unsigned long long) pipe_waves_,
                         pipe_overlap_ms_, warm_restore_ms_, snap_read_ms_, snap_write_ms_,
                         (unsigned long long) swap_out_count_, swap_out_ms_,
                         (unsigned long long) swap_in_count_, swap_in_ms_, (int) failed());
    }

private:
    struct Layer {
        uint8_t *kq = nullptr, *vq = nullptr, *ksc = nullptr, *vsc = nullptr;
        std::vector<int32_t> blk_to_slot;
        std::vector<uint8_t> blk_on_disk;
        std::vector<int32_t> slot_to_blk;
        std::vector<uint8_t> slot_dirty;
        std::vector<uint8_t> slot_ref;
        std::vector<uint32_t> slot_epoch;
        int clock_hand = 0;
        uint32_t epoch = 1;
        uint32_t gpu_pinned_epoch = 0;
        int used_slots = 0;
        int max_contig_blk = 0;
        bool evicted_any = false;
        bool all_hot_identity = true;
    };

    void advance_epoch(Layer& L) {
        ++L.epoch;
        if (L.gpu_pinned_epoch && L.epoch == L.gpu_pinned_epoch) ++L.epoch;
        if (L.epoch == 0) {
            if (L.gpu_pinned_epoch) {
                for (uint32_t& e : L.slot_epoch) e = (e == L.gpu_pinned_epoch) ? 1u : 0u;
                L.gpu_pinned_epoch = 1u;
                L.epoch = 2u;
            } else {
                std::fill(L.slot_epoch.begin(), L.slot_epoch.end(), 0u);
                L.epoch = 1u;
            }
        }
    }

    struct IoJob {
        bool is_write;
        int qi;
        int blk;
        int slot;
    };

    static constexpr int kMaxRunBlks = 64;   // up to 256 KiB per coalesced pread/pwrite
    static constexpr int kMaxReadGap = 4;    // coalesce reads separated by <=4 blocks (16 KiB) into 1 NVMe pread
    static constexpr int kSnapChunkBlks = 256;
    static constexpr size_t kMaxReadStageBytes = 256ULL << 20;
    static constexpr size_t kMaxWriteStageBytes = 384ULL << 20;

    struct ReadStage {
        int qi = -1;
        std::vector<int32_t> cold_idx;
        std::vector<uint8_t> v, ksc, vsc;
        int n_cached = 0;
        size_t max_cached_blks = 0;
    };

    struct WriteStage {
        int qi = -1;
        bool active = false;
        std::array<std::vector<uint8_t>, 4> data;
        std::array<size_t, 4> written = {0, 0, 0, 0};
        size_t total_bytes() const {
            return written[0] + written[1] + written[2] + written[3];
        }
    };

    void clear_read_stage() {
        if (read_stage_.n_cached > 0) {
            std::fill(read_stage_.cold_idx.begin(), read_stage_.cold_idx.end(), -1);
            read_stage_.v.clear();
            read_stage_.ksc.clear();
            read_stage_.vsc.clear();
            read_stage_.n_cached = 0;
        }
        read_stage_.qi = -1;
    }

    void invalidate_read_stage() {
        if (read_stage_.qi >= 0) clear_read_stage();
    }

    void clear_write_stage() {
        write_stage_.active = false;
        write_stage_.qi = -1;
        write_stage_.written = {0, 0, 0, 0};
        for (auto& d : write_stage_.data) d.clear();
    }

    void release_snapshot_stages() {
        clear_read_stage();
        std::vector<int32_t>().swap(read_stage_.cold_idx);
        std::vector<uint8_t>().swap(read_stage_.v);
        std::vector<uint8_t>().swap(read_stage_.ksc);
        std::vector<uint8_t>().swap(read_stage_.vsc);
        clear_write_stage();
        for (auto& d : write_stage_.data) std::vector<uint8_t>().swap(d);
        stages_allocated_ = false;
    }

    void discard_snapshot_stages() {
        release_snapshot_stages();
    }

    bool flush_write_stage() {
        if (!write_stage_.active) return !failed();
        const int qi = write_stage_.qi;
        if (failed() || qi < 0 || qi >= n_qsa_) {
            clear_write_stage();
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        Layer& L = layers_[(size_t) qi];
        int n_blks = 0;
        for (int p = 0; p < 4; ++p) {
            const size_t pl = part_len(p);
            if (pl > 0 && write_stage_.written[(size_t) p] > 0) {
                const int nb_p = (int) ((write_stage_.written[(size_t) p] + pl - 1) / pl);
                if (nb_p > n_blks) n_blks = nb_p;
            }
        }
        n_blks = std::min(n_blks, n_logical_blks_);
        if (n_blks > 0) {
            const size_t n_chunks = (size_t) ((n_blks + kSnapChunkBlks - 1) / kSnapChunkBlks);
            parallel_for_io(n_chunks, [&](size_t ci, std::vector<uint8_t>& slab) {
                const int b0 = (int) (ci * (size_t) kSnapChunkBlks);
                const int nb = std::min(kSnapChunkBlks, n_blks - b0);
                const size_t slab_b = (size_t) nb * blk_disk_bytes_;
                if (slab.size() < slab_b) slab.resize(slab_b);
                for (int i = 0; i < nb; ++i) {
                    const int b = b0 + i;
                    uint8_t* d = slab.data() + (size_t) i * blk_disk_bytes_;
                    size_t want[4];
                    for (int p = 0; p < 4; ++p) {
                        const size_t pl = part_len(p);
                        const size_t start = (size_t) b * pl;
                        want[p] = (write_stage_.written[(size_t) p] > start)
                            ? std::min(pl, write_stage_.written[(size_t) p] - start)
                            : 0;
                    }
                    const bool full = (want[0] == len_k_ && want[1] == len_v_ &&
                                       want[2] == len_sc_ && want[3] == len_sc_);
                    const int s = L.blk_to_slot[(size_t) b];
                    if (full) {
                        if (blk_disk_bytes_ > raw_blk_bytes_)
                            std::memset(d + raw_blk_bytes_, 0, blk_disk_bytes_ - raw_blk_bytes_);
                    } else {
                        if (s >= 0) {
                            std::memcpy(d + off_k_, L.kq + (size_t) s * len_k_, len_k_);
                            std::memcpy(d + off_v_, L.vq + (size_t) s * len_v_, len_v_);
                            std::memcpy(d + off_ks_, L.ksc + (size_t) s * len_sc_, len_sc_);
                            std::memcpy(d + off_vs_, L.vsc + (size_t) s * len_sc_, len_sc_);
                            if (blk_disk_bytes_ > raw_blk_bytes_)
                                std::memset(d + raw_blk_bytes_, 0, blk_disk_bytes_ - raw_blk_bytes_);
                        } else if (L.blk_on_disk[(size_t) b]) {
                            if (!pread_all(d, blk_disk_bytes_, disk_off(qi, b), true)) {
                                io_failed_.store(true, std::memory_order_relaxed);
                                return;
                            }
                        } else {
                            std::memset(d, 0, blk_disk_bytes_);
                        }
                    }
                    for (int p = 0; p < 4; ++p) {
                        if (want[p] == 0) continue;
                        const size_t pl = part_len(p);
                        const uint8_t* sp = write_stage_.data[(size_t) p].data() + (size_t) b * pl;
                        std::memcpy(d + part_off(p), sp, want[p]);
                        if (s >= 0) std::memcpy(part_ptr(L, p) + (size_t) s * pl, sp, want[p]);
                    }
                    if (s >= 0) L.slot_dirty[(size_t) s] = 0;
                    else L.all_hot_identity = false;
                    L.blk_on_disk[(size_t) b] = 1;
                }
                if (!pwrite_all(slab.data(), slab_b, disk_off(qi, b0))) {
                    io_failed_.store(true, std::memory_order_relaxed);
                }
            });
        }
        clear_write_stage();
        snap_write_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return !failed();
    }

    void parallel_for_io(size_t count, const std::function<void(size_t, std::vector<uint8_t>&)>& fn) {
        if (count == 0) return;
        if (count == 1 || n_workers_ <= 0) {
            thread_local std::vector<uint8_t> tbuf;
            for (size_t i = 0; i < count; ++i) fn(i, tbuf);
            return;
        }
        const int wake = std::min(n_workers_, (int) count - 1);
        {
            std::lock_guard<std::mutex> lk_d(done_mu_);
            workers_done_ = 0;
        }
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            cur_runs_ = nullptr;
            cur_fn_ = &fn;
            next_job_.store(0, std::memory_order_relaxed);
            total_jobs_ = count;
            claimed_workers_ = 0;
            target_workers_ = wake;
            ++job_gen_;
        }
        if (wake >= n_workers_) io_cv_.notify_all();
        else for (int i = 0; i < wake; ++i) io_cv_.notify_one();
        thread_local std::vector<uint8_t> tbuf;
        for (;;) {
            const size_t idx = next_job_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= count) break;
            fn(idx, tbuf);
        }
        int need = 0;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            need = claimed_workers_;
            target_workers_ = need;
        }
        if (need > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return workers_done_ >= need; });
        }
        cur_fn_ = nullptr;
    }
    struct IoRun {
        bool is_write;
        int qi;
        int blk0;
        int span;                 // total disk blocks covered [blk0 .. blk0 + span)
        int count;                // number of actual entries in blks_off/slots
        uint8_t blk_off[kMaxRunBlks];
        int slots[kMaxRunBlks];
    };

    uint64_t disk_off(int qi, int blk) const {
        return ((uint64_t) qi * (uint64_t) n_logical_blks_ + (uint64_t) blk) * (uint64_t) blk_disk_bytes_;
    }

    size_t part_len(int part) const {
        return part == 0 ? len_k_ : (part == 1 ? len_v_ : len_sc_);
    }
    size_t part_off(int part) const {
        return part == 0 ? off_k_ : (part == 1 ? off_v_ : (part == 2 ? off_ks_ : off_vs_));
    }
    static uint8_t* part_ptr(const Layer& L, int part) {
        return part == 0 ? L.kq : (part == 1 ? L.vq : (part == 2 ? L.ksc : L.vsc));
    }

    void zero_slot(Layer& L, int s) const {
        std::memset(L.kq + (size_t) s * len_k_, 0, len_k_);
        std::memset(L.vq + (size_t) s * len_v_, 0, len_v_);
        std::memset(L.ksc + (size_t) s * len_sc_, 0, len_sc_);
        std::memset(L.vsc + (size_t) s * len_sc_, 0, len_sc_);
    }

    int alloc_slot(int qi, Layer& L, int new_blk, std::vector<IoJob>& flush_jobs) {
        // Phase 1: fill free slots linearly (preserves slot == blk below hot_blocks()!)
        if (L.used_slots < n_hot_blks_) {
            int s = -1;
            if (new_blk < n_hot_blks_ && L.slot_to_blk[(size_t) new_blk] < 0) {
                s = new_blk;
            } else {
                for (int i = 0; i < n_hot_blks_; ++i) {
                    const int cand = (L.clock_hand + i) % n_hot_blks_;
                    if (L.slot_to_blk[(size_t) cand] < 0) {
                        s = cand;
                        L.clock_hand = (cand + 1) % n_hot_blks_;
                        break;
                    }
                }
            }
            if (s >= 0) {
                ++L.used_slots;
                L.slot_to_blk[(size_t) s] = new_blk;
                L.blk_to_slot[(size_t) new_blk] = s;
                if (s != new_blk) {
                    L.all_hot_identity = false;
                } else {
                    while (L.max_contig_blk < n_hot_blks_ &&
                           L.blk_to_slot[(size_t) L.max_contig_blk] == L.max_contig_blk)
                        ++L.max_contig_blk;
                }
                return s;
            }
        }

        // Phase 2: CLOCK sweep avoiding current-epoch blocks and (when possible) pinned sink blocks [0..kSinkBlks)
        const int n = n_hot_blks_;
        int victim = -1;
        // CLOCK keeps its original one-bit sweep. With reuse, age each
        // non-pinned slot once per revolution, bounded even if all are hot.
        const int sweeps = reuse_ ? kMaxCredit : 1;
        for (int pass = 0; pass <= sweeps + 1 && victim < 0; ++pass) {
            const bool allow_sinks = (pass > sweeps);
            for (int step = 0; step < n; ++step) {
                const int s = L.clock_hand;
                L.clock_hand = (s + 1) % n;
                const uint32_t se = L.slot_epoch[(size_t) s];
                if (se == L.epoch || (L.gpu_pinned_epoch && se == L.gpu_pinned_epoch)) continue;
                const int old_b = L.slot_to_blk[(size_t) s];
                if (!allow_sinks && old_b >= 0 && old_b < kSinkBlks) continue;
                if (pass < sweeps && L.slot_ref[(size_t) s]) {
                    --L.slot_ref[(size_t) s];
                    continue;
                }
                victim = s;
                break;
            }
        }
        if (victim < 0) {
            // Absolute fallback (should be unreachable because plan_prefill_slice caps unique blocks)
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "strata metal MFlashKV: WARNING hot pool over-pinned (n_hot_blks=%d); increase STRATA_METAL_KV_HOT_K\n", n_hot_blks_);
            }
            victim = L.clock_hand;
            L.clock_hand = (victim + 1) % n;
        }

        const int old_b = L.slot_to_blk[(size_t) victim];
        if (old_b >= 0) {
            if (L.slot_dirty[(size_t) victim]) {
                flush_jobs.push_back({true, qi, old_b, victim});
                L.slot_dirty[(size_t) victim] = 0;
                L.blk_on_disk[(size_t) old_b] = 1;
            }
            L.blk_to_slot[(size_t) old_b] = -1;
            L.evicted_any = true;
            L.all_hot_identity = false;
            ++evicts_;
        }
        if (victim != new_blk) L.all_hot_identity = false;
        L.slot_to_blk[(size_t) victim] = new_blk;
        L.blk_to_slot[(size_t) new_blk] = victim;
        return victim;
    }

    static uint64_t align4k(uint64_t v) { return (v + 4095ull) & ~uint64_t(4095ull); }
    static size_t align4k_sz(size_t v) { return (v + 4095u) & ~size_t(4095u); }

    int open_backing_fd(std::string& err) {
        const uint64_t id = ++next_backing_id_;
        const std::string path = base_dir_ + "/strata-mflashkv-" + std::to_string((long long) getpid()) +
                                 "-" + std::to_string((unsigned long long) id) + ".bin";
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) {
            err = "mflashkv: failed to open backing file " + path;
            return -1;
        }
        // Unlink immediately so disk space is always reclaimed even on SIGKILL/crash.
        ::unlink(path.c_str());
#ifdef F_NOCACHE
        if (!os_cache_) ::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
        ::fcntl(fd, F_RDAHEAD, 0);
#endif
        return fd;
    }

    static bool pread_all_fd(int fd, void* dst, size_t n, uint64_t off, bool sparse_tail = false) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pread(fd, p + done, n - done, (off_t) (off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 || (r == 0 && !sparse_tail)) return false;
            if (r == 0) { std::memset(p + done, 0, n - done); return true; }
            done += (size_t) r;
        }
        return true;
    }

    static bool pwrite_all_fd(int fd, const void* src, size_t n, uint64_t off) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        size_t done = 0;
        while (done < n) {
            const ssize_t r = ::pwrite(fd, p + done, n - done, (off_t) (off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            done += (size_t) r;
        }
        return true;
    }

    bool pread_all(void* dst, size_t n, uint64_t off, bool sparse_tail = false) const {
        return pread_all_fd(fd_, dst, n, off, sparse_tail);
    }

    bool pwrite_all(const void* src, size_t n, uint64_t off) const {
        return pwrite_all_fd(fd_, src, n, off);
    }

    void exec_run(const IoRun& r, std::vector<uint8_t>& buf) {
        const Layer& L = layers_[(size_t) r.qi];
        const size_t total_b = (size_t) r.span * blk_disk_bytes_;
        const uint64_t off = disk_off(r.qi, r.blk0);
        if (buf.size() < total_b) buf.assign(total_b, 0);
        if (r.is_write) {
            if (blk_disk_bytes_ > raw_blk_bytes_) std::memset(buf.data(), 0, total_b);
            for (int i = 0; i < r.count; ++i) {
                const size_t s = (size_t) r.slots[i];
                uint8_t* dst = buf.data() + (size_t) r.blk_off[i] * blk_disk_bytes_;
                std::memcpy(dst + off_k_, L.kq + s * len_k_, len_k_);
                std::memcpy(dst + off_v_, L.vq + s * len_v_, len_v_);
                std::memcpy(dst + off_ks_, L.ksc + s * len_sc_, len_sc_);
                std::memcpy(dst + off_vs_, L.vsc + s * len_sc_, len_sc_);
            }
            if (!pwrite_all(buf.data(), total_b, off)) { io_failed_ = true; return; }
            write_bytes_.fetch_add(total_b, std::memory_order_relaxed);
            flushes_.fetch_add((uint64_t) r.count, std::memory_order_relaxed);
        } else {
            if (!pread_all(buf.data(), total_b, off)) { io_failed_ = true; return; }
            for (int i = 0; i < r.count; ++i) {
                const size_t s = (size_t) r.slots[i];
                const uint8_t* src = buf.data() + (size_t) r.blk_off[i] * blk_disk_bytes_;
                std::memcpy(L.kq + s * len_k_, src + off_k_, len_k_);
                std::memcpy(L.vq + s * len_v_, src + off_v_, len_v_);
                std::memcpy(L.ksc + s * len_sc_, src + off_ks_, len_sc_);
                std::memcpy(L.vsc + s * len_sc_, src + off_vs_, len_sc_);
            }
            read_bytes_.fetch_add(total_b, std::memory_order_relaxed);
        }
    }

    void run_jobs(std::vector<IoJob>& jobs, bool sorted = false) {
        if (jobs.empty()) return;
        if (!sorted && jobs.size() > 1) {
            std::sort(jobs.begin(), jobs.end(), [](const IoJob& a, const IoJob& b) {
                if (a.is_write != b.is_write) return a.is_write < b.is_write;
                if (a.qi != b.qi) return a.qi < b.qi;
                return a.blk < b.blk;
            });
        }
        runs_buf_.clear();
        for (const auto& j : jobs) {
            if (!runs_buf_.empty()) {
                IoRun& prev = runs_buf_.back();
                const int new_span = j.blk - prev.blk0 + 1;
                const int gap = j.blk - (prev.blk0 + prev.span);
                // Auto: bridge at most two pages, only when the resulting
                // read is at least 75% useful. Writes never bridge a gap.
                const bool near = read_gap_ >= 0 ? gap <= read_gap_ :
                    (gap <= 2 && 3 * new_span <= 4 * (prev.count + 1));
                const bool can_merge = prev.is_write == j.is_write && prev.qi == j.qi &&
                                       prev.count < kMaxRunBlks && new_span <= kMaxRunBlks &&
                                       (j.is_write ? (gap == 0) : (gap >= 0 && near));
                if (can_merge) {
                    prev.blk_off[prev.count] = (uint8_t) (j.blk - prev.blk0);
                    prev.slots[prev.count] = j.slot;
                    ++prev.count;
                    prev.span = new_span;
                    continue;
                }
            }
            IoRun nr{};
            nr.is_write = j.is_write;
            nr.qi = j.qi;
            nr.blk0 = j.blk;
            nr.span = 1;
            nr.count = 1;
            nr.blk_off[0] = 0;
            nr.slots[0] = j.slot;
            runs_buf_.push_back(nr);
        }
        if (!jobs.front().is_write) read_runs_ += runs_buf_.size();
        if (runs_buf_.size() <= 2) {
            thread_local std::vector<uint8_t> tbuf;
            for (const auto& r : runs_buf_) exec_run(r, tbuf);
            return;
        }
        const int wake = std::min(n_workers_, (int) runs_buf_.size() - 1);
        {
            std::lock_guard<std::mutex> lk_d(done_mu_);
            workers_done_ = 0;
        }
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            cur_runs_ = &runs_buf_;
            cur_fn_ = nullptr;
            next_job_.store(0, std::memory_order_relaxed);
            total_jobs_ = runs_buf_.size();
            claimed_workers_ = 0;
            target_workers_ = wake;
            ++job_gen_;
        }
        if (wake >= n_workers_) io_cv_.notify_all();
        else for (int i = 0; i < wake; ++i) io_cv_.notify_one();
        // Calling thread participates too!
        thread_local std::vector<uint8_t> tbuf;
        for (;;) {
            const size_t idx = next_job_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total_jobs_) break;
            exec_run(runs_buf_[idx], tbuf);
        }
        // Close the gate so slow un-woken workers never stall small decode batches;
        // wait ONLY for workers that actually claimed this generation.
        int need = 0;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            need = claimed_workers_;
            target_workers_ = need;
        }
        if (need > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            done_cv_.wait(lk, [&] { return workers_done_ >= need; });
        }
        cur_runs_ = nullptr;
    }

    void worker_loop() {
        std::vector<uint8_t> tbuf;
        uint64_t seen_gen = 0;
        for (;;) {
            const std::vector<IoRun>* runs = nullptr;
            const std::function<void(size_t, std::vector<uint8_t>&)>* fn = nullptr;
            size_t tot = 0;
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                io_cv_.wait(lk, [&] { return stop_ || (job_gen_ != seen_gen && claimed_workers_ < target_workers_); });
                if (stop_) return;
                seen_gen = job_gen_;
                ++claimed_workers_;
                runs = cur_runs_;
                fn = cur_fn_;
                tot = total_jobs_;
            }
            if (runs) {
                for (;;) {
                    const size_t idx = next_job_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= tot) break;
                    exec_run((*runs)[idx], tbuf);
                }
            } else if (fn) {
                for (;;) {
                    const size_t idx = next_job_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= tot) break;
                    (*fn)(idx, tbuf);
                }
            }
            {
                std::lock_guard<std::mutex> lk(done_mu_);
                ++workers_done_;
            }
            done_cv_.notify_one();
        }
    }

    static constexpr uint8_t kMaxCredit = 3;
    std::atomic<bool> io_failed_{false};
    int read_gap_ = kMaxReadGap;
    int pipe_rows_ = 0;
    bool warm_restore_ = true;
    bool advise_ = false;
    uint64_t read_runs_ = 0, advised_bytes_ = 0;
    bool reuse_ = false;
    bool os_cache_ = false;
    std::string base_dir_;
    uint64_t next_backing_id_ = 0;
    size_t pooled_synced_rows_ = 0;
    int fd_ = -1;
    int n_qsa_ = 0;
    int64_t max_cells_ = 0;
    int n_logical_blks_ = 0;
    int n_hot_blks_ = 0;
    size_t k_row_b_ = 0, v_row_b_ = 0, sc_row_b_ = 0;
    size_t off_k_ = 0, off_v_ = 0, off_ks_ = 0, off_vs_ = 0;
    size_t len_k_ = 0, len_v_ = 0, len_sc_ = 0;
    size_t raw_blk_bytes_ = 0, blk_disk_bytes_ = 0;
    std::vector<Layer> layers_;
    mutable std::vector<uint64_t> plan_seen_;
    std::vector<int> miss_blks_buf_;
    std::vector<IoJob> flush_jobs_buf_, read_jobs_buf_;
    std::vector<int> zero_slots_buf_;
    std::vector<IoRun> runs_buf_;

    std::vector<std::thread> io_threads_;
    int n_workers_ = 0;
    std::mutex io_mu_, done_mu_;
    std::condition_variable io_cv_, done_cv_;
    bool stop_ = false;
    uint64_t job_gen_ = 0;
    const std::vector<IoRun>* cur_runs_ = nullptr;
    const std::function<void(size_t, std::vector<uint8_t>&)>* cur_fn_ = nullptr;
    size_t total_jobs_ = 0;
    std::atomic<size_t> next_job_{0};
    int target_workers_ = 0;
    int claimed_workers_ = 0;
    int workers_done_ = 0;

    ReadStage read_stage_;
    WriteStage write_stage_;
    bool stages_allocated_ = false;

    uint64_t hits_ = 0, misses_ = 0, evicts_ = 0;
    std::atomic<uint64_t> flushes_{0}, read_bytes_{0}, write_bytes_{0};
    double resolve_ms_ = 0.0;
    double pipe_overlap_ms_ = 0.0;
    double warm_restore_ms_ = 0.0;
    double snap_read_ms_ = 0.0;
    double snap_write_ms_ = 0.0;
    double swap_out_ms_ = 0.0;
    double swap_in_ms_ = 0.0;
    uint64_t swap_out_count_ = 0;
    uint64_t swap_in_count_ = 0;
    uint64_t pipe_waves_ = 0;
};

}  // namespace strata::metal_engine
