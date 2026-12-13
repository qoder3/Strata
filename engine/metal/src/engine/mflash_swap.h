// metal/src/engine/mflash_swap.h - Zero-Copy MFlashKV multi-backing conversation swap pool.
//
// Keeps up to STRATA_METAL_KV_SWAP_SLOTS (default 3, 0 = off, max 8) detached unlinked MFlashKv::Backing
// files keyed by conversation token/image/cvec/loop_key prefixes. Switching between active long-context
// conversations (e.g. 308K <-> 370K) swaps backing fds + restores pooled indexer rows & checkpoints in
// ~50-150 ms with ~0 GB KV rewrite and ~7 MiB RAM per parked conversation, while protecting large sessions
// (>= 8K tokens) from eviction by short side-requests.
#pragma once

#include "mflash_kv.h"
#include "strata/core/conversation_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strata::metal_engine {

struct MFlashSwapMatch {
    uint64_t serial = 0;
    int64_t tokens = 0;
    int64_t entry_live_tokens = 0;
    bool live = false;
};

namespace mflash_swap_detail {

constexpr uint32_t kMetaMagic = 0x4D53464Du; // "MFSM"
constexpr uint32_t kMetaVersion = 1u;

template <class T>
inline void put_pod(std::vector<uint8_t>& out, const T& v) {
    const size_t at = out.size();
    out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &v, sizeof(T));
}

inline void put_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    put_pod<uint64_t>(out, (uint64_t) n);
    if (n == 0) return;
    const size_t at = out.size();
    out.resize(at + n);
    std::memcpy(out.data() + at, p, n);
}

inline void put_ckpt(std::vector<uint8_t>& out, const strata::core::ConversationCheckpoint& c) {
    put_bytes(out, c.ids.data(), c.ids.size() * sizeof(int32_t));
    put_pod<uint64_t>(out, (uint64_t) c.imgs.size());
    for (const auto& img : c.imgs) {
        put_pod<int64_t>(out, img.start);
        put_pod<uint64_t>(out, img.hash);
    }
    put_bytes(out, c.gdn.data(), c.gdn.size());
    put_bytes(out, c.ple.data(), c.ple.size());
    put_bytes(out, c.tails.data(), c.tails.size());
    put_bytes(out, c.dead.data(), c.dead.size());
    put_bytes(out, c.block_pos.data(), c.block_pos.size());
    put_pod<uint64_t>(out, c.used);
    put_pod<uint8_t>(out, c.pinned ? 1u : 0u);
    put_pod<int64_t>(out, c.plan.chunk);
    put_pod<int64_t>(out, c.plan.from);
    put_pod<int64_t>(out, c.plan.to);
    put_pod<int64_t>(out, c.plan.lend);
    put_pod<double>(out, c.plan.pipe);
    put_pod<uint8_t>(out, c.plan.single ? 1u : 0u);
    put_pod<uint8_t>(out, c.plan.chunked ? 1u : 0u);
}

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t at = 0;
    bool bad = false;

    template <class T>
    T pod() {
        T v{};
        if (bad || sizeof(T) > n - at) {
            bad = true;
            return v;
        }
        std::memcpy(&v, p + at, sizeof(T));
        at += sizeof(T);
        return v;
    }

    bool bytes(std::vector<uint8_t>& dst) {
        const uint64_t len = pod<uint64_t>();
        if (bad || len > (uint64_t) (n - at)) {
            bad = true;
            return false;
        }
        dst.resize((size_t) len);
        if (len > 0) {
            std::memcpy(dst.data(), p + at, (size_t) len);
            at += (size_t) len;
        }
        return true;
    }

    bool ids(std::vector<int32_t>& dst) {
        const uint64_t len = pod<uint64_t>();
        if (bad || len > (uint64_t) (n - at) || (len % sizeof(int32_t)) != 0) {
            bad = true;
            return false;
        }
        dst.resize((size_t) (len / sizeof(int32_t)));
        if (len > 0) {
            std::memcpy(dst.data(), p + at, (size_t) len);
            at += (size_t) len;
        }
        return true;
    }
};

inline bool get_ckpt(Reader& r, strata::core::ConversationCheckpoint& c) {
    c = {};
    if (!r.ids(c.ids)) return false;
    const uint64_t n_imgs = r.pod<uint64_t>();
    if (r.bad || n_imgs > (r.n - r.at) / (sizeof(int64_t) + sizeof(uint64_t))) {
        r.bad = true;
        return false;
    }
    c.imgs.resize((size_t) n_imgs);
    for (uint64_t i = 0; i < n_imgs; ++i) {
        c.imgs[(size_t) i].start = r.pod<int64_t>();
        c.imgs[(size_t) i].hash = r.pod<uint64_t>();
    }
    if (!r.bytes(c.gdn) || !r.bytes(c.ple) || !r.bytes(c.tails) || !r.bytes(c.dead) || !r.bytes(c.block_pos))
        return false;
    c.used = r.pod<uint64_t>();
    c.pinned = r.pod<uint8_t>() != 0;
    c.plan.chunk = r.pod<int64_t>();
    c.plan.from = r.pod<int64_t>();
    c.plan.to = r.pod<int64_t>();
    c.plan.lend = r.pod<int64_t>();
    c.plan.pipe = r.pod<double>();
    c.plan.single = r.pod<uint8_t>() != 0;
    c.plan.chunked = r.pod<uint8_t>() != 0;
    return !r.bad;
}

}  // namespace mflash_swap_detail

inline void serialize_swap_meta(const strata::core::SavedConversation& meta, std::vector<uint8_t>& out) {
    out.clear();
    size_t est = 256 + meta.live.bytes();
    for (const auto& c : meta.checkpoints) est += c.bytes() + 128;
    out.reserve(est);
    mflash_swap_detail::put_pod<uint32_t>(out, mflash_swap_detail::kMetaMagic);
    mflash_swap_detail::put_pod<uint32_t>(out, mflash_swap_detail::kMetaVersion);
    for (int64_t g : meta.geometry) mflash_swap_detail::put_pod<int64_t>(out, g);
    mflash_swap_detail::put_pod<int64_t>(out, meta.layer_lo);
    mflash_swap_detail::put_pod<int64_t>(out, meta.layer_hi);
    mflash_swap_detail::put_pod<uint8_t>(out, meta.cvec ? 1u : 0u);
#if defined(STRATA_WITH_LOOP) || defined(STRATA_GPU_METAL)
    mflash_swap_detail::put_pod<uint64_t>(out, meta.loop_key);
#else
    mflash_swap_detail::put_pod<uint64_t>(out, 0ull);
#endif
    mflash_swap_detail::put_ckpt(out, meta.live);
    mflash_swap_detail::put_pod<uint64_t>(out, (uint64_t) meta.checkpoints.size());
    for (const auto& c : meta.checkpoints) mflash_swap_detail::put_ckpt(out, c);
}

inline bool deserialize_swap_meta(const uint8_t* data, size_t n,
                                  strata::core::SavedConversation& out, std::string& err) {
    out = {};
    mflash_swap_detail::Reader r{data, n, 0, false};
    const uint32_t magic = r.pod<uint32_t>();
    const uint32_t ver = r.pod<uint32_t>();
    if (r.bad || magic != mflash_swap_detail::kMetaMagic || ver != mflash_swap_detail::kMetaVersion) {
        err = "mflash swap: invalid metadata header";
        return false;
    }
    for (int64_t& g : out.geometry) g = r.pod<int64_t>();
    out.layer_lo = r.pod<int64_t>();
    out.layer_hi = r.pod<int64_t>();
    out.cvec = r.pod<uint8_t>() != 0;
    const uint64_t lk = r.pod<uint64_t>();
#if defined(STRATA_WITH_LOOP) || defined(STRATA_GPU_METAL)
    out.loop_key = lk;
#else
    (void) lk;
#endif
    if (r.bad || !mflash_swap_detail::get_ckpt(r, out.live)) {
        err = "mflash swap: corrupt live checkpoint metadata";
        return false;
    }
    const uint64_t n_ck = r.pod<uint64_t>();
    if (r.bad || n_ck > 1024) {
        err = "mflash swap: invalid checkpoint count";
        return false;
    }
    out.checkpoints.resize((size_t) n_ck);
    for (uint64_t i = 0; i < n_ck; ++i) {
        if (!mflash_swap_detail::get_ckpt(r, out.checkpoints[(size_t) i])) {
            err = "mflash swap: corrupt checkpoint metadata";
            return false;
        }
    }
    if (r.bad || r.at != r.n) {
        err = "mflash swap: trailing metadata bytes";
        return false;
    }
    return true;
}

class MFlashSwapPool {
public:
    static constexpr size_t kDefaultSlots = 3;
    static constexpr size_t kMaxSlots = 8;
    // Conversations at or above this threshold are protected from eviction by short side-requests (< 8K).
    static constexpr size_t kProtectedTokens = 8192;

    struct Entry {
        uint64_t serial = 0;
        uint64_t used = 0;
        strata::core::ConversationCheckpoint live_key;               // ids + imgs only (tiny RAM footprint)
        std::vector<strata::core::ConversationCheckpoint> ckpt_keys; // ids + imgs only
        bool cvec = true;
        uint64_t loop_key = 0;
        MFlashKv::Backing backing;
    };

    bool configure_from_env(std::string& err) {
        max_slots_ = kDefaultSlots;
        const char* e = std::getenv("STRATA_METAL_KV_SWAP_SLOTS");
        if (e && *e) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (!end || *end != '\0' || v < 0 || v > (long) kMaxSlots) {
                err = "STRATA_METAL_KV_SWAP_SLOTS expects an integer from 0 to 8";
                return false;
            }
            max_slots_ = (size_t) v;
        }
        return true;
    }

    void set_max_slots(size_t slots) { max_slots_ = std::min(slots, kMaxSlots); }
    size_t max_slots() const { return max_slots_; }
    bool enabled() const { return max_slots_ > 0; }
    size_t size() const { return entries_.size(); }

    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        return n;
    }

    template <class Token>
    MFlashSwapMatch best(const std::vector<Token>& prompt,
                         const std::vector<strata::core::ConversationImageKey>& imgs,
                         bool cvec, uint64_t loop_key) const {
        MFlashSwapMatch m{};
        for (const Entry& e : entries_) {
            if (e.cvec != cvec || e.loop_key != loop_key || !e.backing.valid()) continue;
            const int64_t live_n = strata::core::conversation_prefix(e.live_key, prompt, imgs);
            if (live_n > m.tokens || (live_n == m.tokens && live_n > 0 && !m.live)) {
                m = {e.serial, live_n, (int64_t) e.live_key.ids.size(), true};
            }
            for (const auto& ck : e.ckpt_keys) {
                const int64_t ck_n = strata::core::conversation_prefix(ck, prompt, imgs);
                if (ck_n > m.tokens) {
                    m = {e.serial, ck_n, (int64_t) e.live_key.ids.size(), false};
                }
            }
        }
        return m;
    }

    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids,
                                        const std::vector<strata::core::ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key) {
        std::vector<size_t> gone;
        for (size_t i = entries_.size(); i-- > 0;) {
            if (superseded_by(entries_[i], ids, imgs, cvec, loop_key)) {
                gone.push_back(entries_[i].live_key.ids.size());
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        return gone;
    }

    // Insert an entry (assigns serial & LRU stamp). Drops superseded entries first; if still full,
    // evicts a victim (preferring short < 8K side-requests before evicting >= 8K sessions) into `evicted`.
    uint64_t put(Entry&& e, std::vector<size_t>* dropped_superseded = nullptr,
                 std::optional<Entry>* evicted = nullptr) {
        if (evicted) evicted->reset();
        if (max_slots_ == 0) return 0;
        const auto gone = drop_superseded(e.live_key.ids, e.live_key.imgs, e.cvec, e.loop_key);
        if (dropped_superseded) dropped_superseded->insert(dropped_superseded->end(), gone.begin(), gone.end());
        if (entries_.size() >= max_slots_) {
            const size_t vi = pick_victim();
            if (vi < entries_.size()) {
                if (evicted) evicted->emplace(std::move(entries_[vi]));
                entries_.erase(entries_.begin() + (std::ptrdiff_t) vi);
            }
        }
        e.serial = ++next_serial_;
        e.used = ++use_clock_;
        const uint64_t s = e.serial;
        entries_.push_back(std::move(e));
        return s;
    }

    const Entry* find(uint64_t serial) const {
        for (const Entry& e : entries_) if (e.serial == serial) return &e;
        return nullptr;
    }

    void touch(uint64_t serial) {
        for (Entry& e : entries_) {
            if (e.serial == serial) {
                e.used = ++use_clock_;
                return;
            }
        }
    }

    std::optional<Entry> take(uint64_t serial) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].serial == serial) {
                Entry out = std::move(entries_[i]);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                return out;
            }
        }
        return std::nullopt;
    }

    // Drain all entries in most-recently-used first order (e.g. for graceful shutdown persistence).
    std::vector<Entry> take_all_mru() {
        std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) {
            return a.used > b.used;
        });
        std::vector<Entry> out = std::move(entries_);
        entries_.clear();
        return out;
    }

private:
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<strata::core::ConversationImageKey>& imgs,
                              bool cvec, uint64_t loop_key) {
        const size_t n = e.live_key.ids.size();
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
            !std::equal(e.live_key.ids.begin(), e.live_key.ids.end(), ids.begin()))
            return false;
        for (const auto& k : e.live_key.imgs) {
            bool found = false;
            for (const auto& m : imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live_key.imgs.size();
    }

    size_t pick_victim() const {
        if (entries_.empty()) return 0;
        bool has_large = false;
        for (const Entry& e : entries_) {
            if (e.live_key.ids.size() >= kProtectedTokens) {
                has_large = true;
                break;
            }
        }
        // Protect large sessions (>= 8K tokens) by evicting short side-requests first.
        size_t best_short = SIZE_MAX;
        if (has_large) {
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].live_key.ids.size() < kProtectedTokens) {
                    if (best_short == SIZE_MAX || entries_[i].used < entries_[best_short].used)
                        best_short = i;
                }
            }
            if (best_short != SIZE_MAX) return best_short;
        }
        size_t best_lru = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].used < entries_[best_lru].used) best_lru = i;
        }
        return best_lru;
    }

    size_t max_slots_ = kDefaultSlots;
    uint64_t next_serial_ = 0;
    uint64_t use_clock_ = 0;
    std::vector<Entry> entries_;
};

}  // namespace strata::metal_engine
