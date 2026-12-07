// src/core/kv_ssd_tier.cpp - MFlashKV-inspired 3-tier NVMe KV pager implementation.
#include "strata/core/kv_ssd_tier.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace strata::core {

using strata::platform::Completion;
using strata::platform::DirectFile;
using strata::platform::now_us;

namespace {

std::atomic<int> g_kv_ssd_io_waiters{0};
std::atomic<int> g_kv_ssd_io_sleepers{0};
std::mutex g_kv_ssd_io_mu;
std::condition_variable g_kv_ssd_io_cv;

struct IoWaitGuard {
    explicit IoWaitGuard(bool active) : active_(active) {
        if (active_) g_kv_ssd_io_waiters.fetch_add(1, std::memory_order_seq_cst);
    }
    ~IoWaitGuard() {
        if (active_) {
            const int prev = g_kv_ssd_io_waiters.fetch_sub(1, std::memory_order_seq_cst);
            if (prev == 1 && g_kv_ssd_io_sleepers.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(g_kv_ssd_io_mu);
                g_kv_ssd_io_cv.notify_all();
            }
        }
    }
    bool active_;
};

constexpr int kMaxLayers = 64;

inline bool is_power_of_two(uint32_t x) { return x != 0 && (x & (x - 1)) == 0; }

inline uint32_t log2_pow2(uint32_t x) {
    uint32_t s = 0;
    while (x > 1) { x >>= 1; ++s; }
    return s;
}

inline uint64_t make_sp_key(int layer, int32_t sp_id) {
    return (uint64_t(uint32_t(layer)) << 32) | uint64_t(uint32_t(sp_id));
}

// Tag bit layout for DirectFile completions: bit 63 = is_write, bits 32..62 = layer, bits 0..31 = slot_id
inline uint64_t make_io_tag(bool is_write, int layer, int32_t slot_id) {
    return (is_write ? (1ull << 63) : 0ull) | (uint64_t(uint32_t(layer)) << 32) | uint64_t(uint32_t(slot_id));
}
inline bool tag_is_write(uint64_t tag) { return (tag >> 63) != 0; }
inline int32_t tag_slot(uint64_t tag) { return int32_t(tag & 0xFFFFFFFFull); }

struct SlotMeta {
    int32_t prev = -1;       // Towards Cold (tail)
    int32_t next = -1;       // Towards Hot (head)
    int32_t layer = -1;
    int32_t sp_id = -1;
    uint32_t generation = 0;
    uint16_t pin_count = 0;       // Persistent pins (Sink / Local / Tail)
    uint16_t transient_pins = 0;  // In-flight read/prefetch protection
    bool dirty = false;
    bool inflight_read = false;
    bool inflight_write = false;
};

}  // namespace

struct KvSsdTier::Impl {
    mutable std::mutex mu;
    KvSsdConfig cfg;
    DirectFile file;
    uint32_t sp_shift = 4;
    uint32_t sp_mask = 15;
    uint32_t sp_disk_bytes = 0;
    int32_t sp_per_layer = 0;
    int32_t n_l2_slots = 0;
    uint64_t backing_bytes = 0;

    uint8_t* l2_pool = nullptr;
    // Fixed-address per-layer page tables: l2_pt[layer][block] = slot * pages_per_sp + (block & sp_mask), or -1
    std::vector<int32_t*> l2_tables;

    // Single Global Exact-LRU across all QSA layers (head = Hot/MRU, tail = Cold/LRU)
    std::vector<SlotMeta> slots;
    int32_t lru_head = -1;
    int32_t lru_tail = -1;

    // Per-layer generation counter for O(1) session/layer reset and written-superpage tracking.
    // A superpage (layer, sp_id) has valid data in this session iff sp_written_gen[layer * sp_per_layer + sp_id] == layer_gen[layer].
    std::vector<uint32_t> layer_gen;
    std::vector<uint32_t> sp_written_gen;

    // O(1) lookup: (layer, sp_id) -> slot_id (only valid when slots[id].generation == layer_gen[layer])
    std::unordered_map<uint64_t, int32_t> sp_map;

    struct PendingSlot {
        int32_t sid = -1;
        bool from_ssd = false;
    };
    // Pending async prefetch slots per layer (for split submit_prefetch / finish_prefetch)
    std::vector<std::vector<PendingSlot>> pending_layer_slots;
    // Currently pinned active-write slots from the latest prepare_write_all_layers() call
    std::vector<int32_t> active_write_slots;
    int inflight_reads = 0;
    int inflight_writes = 0;

    // Reusable scratch vectors (zero hot-path allocations)
    std::vector<int32_t> scratch_sp;

    // Optional debug checksum map (STRATA_KV_SSD_VERIFY=1): verifies NVMe round-trip bit-exactness
    std::unordered_map<uint64_t, uint64_t> dbg_crc;

    static uint64_t hash_bytes(const uint8_t* p, size_t n) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
        return h;
    }

    KvSsdStats st;

    uint64_t sp_file_offset(int layer, int32_t sp_id) const {
        const uint64_t idx = uint64_t(layer) * uint64_t(sp_per_layer) + uint64_t(sp_id);
        return idx * uint64_t(sp_disk_bytes);
    }

    size_t sp_written_idx(int layer, int32_t sp_id) const {
        return size_t(layer) * size_t(sp_per_layer) + size_t(sp_id);
    }

    bool sp_is_written(int layer, int32_t sp_id) const {
        return sp_written_gen[sp_written_idx(layer, sp_id)] == layer_gen[size_t(layer)];
    }

    void mark_sp_written(int layer, int32_t sp_id) {
        sp_written_gen[sp_written_idx(layer, sp_id)] = layer_gen[size_t(layer)];
    }

    uint8_t* slot_data(int32_t slot_id) const {
        return l2_pool + uint64_t(slot_id) * uint64_t(sp_disk_bytes);
    }

    void lru_unlink(int32_t id) {
        SlotMeta& m = slots[id];
        if (m.prev != -1) slots[m.prev].next = m.next;
        else lru_tail = m.next;
        if (m.next != -1) slots[m.next].prev = m.prev;
        else lru_head = m.prev;
        m.prev = m.next = -1;
    }

    void lru_push_hot(int32_t id) {
        SlotMeta& m = slots[id];
        m.prev = lru_head;
        m.next = -1;
        if (lru_head != -1) slots[lru_head].next = id;
        else lru_tail = id;
        lru_head = id;
    }

    void lru_promote(int32_t id) {
        if (id == lru_head) return;
        lru_unlink(id);
        lru_push_hot(id);
    }

    void set_page_table_sp(int layer, int32_t sp_id, int32_t slot_id) {
        int32_t* pt = l2_tables[size_t(layer)];
        const int64_t b0 = int64_t(sp_id) << sp_shift;
        const int64_t b1 = std::min(b0 + int64_t(cfg.pages_per_superpage), cfg.max_blocks_per_layer);
        if (slot_id < 0) {
            for (int64_t b = b0; b < b1; ++b) pt[b] = -1;
        } else {
            const int32_t base_page = slot_id * int32_t(cfg.pages_per_superpage);
            for (int64_t b = b0; b < b1; ++b) pt[b] = base_page + int32_t(b - b0);
        }
    }

    // Drain any already-completed I/O packets without blocking (or wait if wait_one=true).
    bool poll_completions(bool wait_one, std::string& err) {
        Completion comps[64];
        int n = 0;
        {
            IoWaitGuard wg(wait_one);
            n = file.wait(comps, 64, wait_one ? -1 : 0);
        }
        for (int i = 0; i < n; ++i) {
            if (comps[i].tag == DirectFile::WAKE_TAG) continue;
            if (!comps[i].ok) {
                err = "KvSsdTier: DirectFile I/O completion failed";
                return false;
            }
            const int32_t sid = tag_slot(comps[i].tag);
            if (tag_is_write(comps[i].tag)) {
                if (sid >= 0 && sid < n_l2_slots) {
                    slots[sid].inflight_write = false;
                    slots[sid].dirty = false;
                }
                if (inflight_writes > 0) --inflight_writes;
            } else {
                if (sid >= 0 && sid < n_l2_slots) {
                    slots[sid].inflight_read = false;
                }
                if (inflight_reads > 0) --inflight_reads;
            }
        }
        return true;
    }

    bool wait_slot_io(int32_t sid, std::string& err) {
        while (slots[sid].inflight_read || slots[sid].inflight_write) {
            if (!poll_completions(true, err)) return false;
        }
        return true;
    }

    bool drain_all_io(std::string& err) {
        while (inflight_reads > 0 || inflight_writes > 0) {
            if (!poll_completions(true, err)) return false;
        }
        return true;
    }

    // Evict coldest unpinned slot (batched parallel QD=32 writeback when cold tail is dirty).
    // Calls `before_evict` at most once (via `evict_synced` guard) before modifying a live resident slot.
    int32_t acquire_slot(std::string& err, void (*before_evict)(void*) = nullptr, void* before_evict_ctx = nullptr,
                         bool* evict_synced = nullptr) {
        if (inflight_writes > 0 || inflight_reads > 0) {
            if (!poll_completions(false, err)) return -1;
        }
        for (;;) {
            int32_t cur = lru_tail;
            while (cur != -1) {
                SlotMeta& m = slots[cur];
                if (m.inflight_read || m.inflight_write) {
                    cur = m.next;
                    continue;
                }
                const bool stale = (m.layer < 0) || (m.generation != layer_gen[size_t(m.layer)]);
                if (stale) {
                    m.layer = -1;
                    m.sp_id = -1;
                    m.pin_count = 0;
                    m.transient_pins = 0;
                    m.dirty = false;
                    return cur;
                }
                if (m.pin_count == 0 && m.transient_pins == 0) {
                    if (before_evict != nullptr && (evict_synced == nullptr || !*evict_synced)) {
                        before_evict(before_evict_ctx);
                        if (evict_synced) *evict_synced = true;
                    }
                    // Evict this cold super-page: batch-submit up to 32 cold dirty super-pages in parallel
                    // so subsequent evictions find clean slots without stalling at QD=1.
                    if (m.dirty) {
                        static const bool verify_crc = std::getenv("STRATA_KV_SSD_VERIFY") != nullptr;
                        constexpr int kWriteBatch = 32;
                        int submitted = 0;
                        int32_t scan = cur;
                        while (scan != -1 && submitted < kWriteBatch) {
                            SlotMeta& sm = slots[scan];
                            if (sm.layer >= 0 && sm.generation == layer_gen[size_t(sm.layer)] &&
                                sm.dirty && !sm.inflight_read && !sm.inflight_write &&
                                sm.pin_count == 0 && sm.transient_pins == 0) {
                                if (verify_crc) {
                                    dbg_crc[make_sp_key(sm.layer, sm.sp_id)] = hash_bytes(slot_data(scan), sp_disk_bytes);
                                }
                                const uint64_t off = sp_file_offset(sm.layer, sm.sp_id);
                                sm.inflight_write = true;
                                ++inflight_writes;
                                if (!file.submit_write(off, slot_data(scan), sp_disk_bytes,
                                                       make_io_tag(true, sm.layer, scan), err)) {
                                    sm.inflight_write = false;
                                    --inflight_writes;
                                    if (scan == cur) return -1;
                                    break;
                                }
                                ++st.ssd_write_sp;
                                ++submitted;
                            }
                            scan = sm.next;
                        }
                        if (!wait_slot_io(cur, err)) return -1;
                    }
                    set_page_table_sp(m.layer, m.sp_id, -1);
                    sp_map.erase(make_sp_key(m.layer, m.sp_id));
                    m.layer = -1;
                    m.sp_id = -1;
                    m.dirty = false;
                    ++st.evictions;
                    return cur;
                }
                cur = m.next;
            }
            // If all unpinned cold slots were temporarily in-flight, wait for a completion and retry.
            if (inflight_writes > 0 || inflight_reads > 0) {
                if (!poll_completions(true, err)) return -1;
                continue;
            }
            break;
        }
        err = "KvSsdTier: L2 pool exhausted (all slots pinned or in-flight)";
        return -1;
    }

    int32_t find_resident(int layer, int32_t sp_id) const {
        auto it = sp_map.find(make_sp_key(layer, sp_id));
        if (it == sp_map.end()) return -1;
        const int32_t sid = it->second;
        if (slots[sid].layer != layer || slots[sid].generation != layer_gen[size_t(layer)]) return -1;
        return sid;
    }

    // Load an evicted previously-written superpage synchronously from NVMe into `sid` (for RMW).
    bool load_sp_sync(int layer, int32_t sp_id, int32_t sid, std::string& err) {
        SlotMeta& m = slots[sid];
        m.inflight_read = true;
        ++inflight_reads;
        const uint64_t off = sp_file_offset(layer, sp_id);
        if (!file.submit(off, slot_data(sid), sp_disk_bytes, make_io_tag(false, layer, sid), err)) {
            m.inflight_read = false;
            --inflight_reads;
            return false;
        }
        ++st.ssd_read_sp;
        ++st.rmw_reads;
        if (!wait_slot_io(sid, err)) return false;
        static const bool verify_crc = std::getenv("STRATA_KV_SSD_VERIFY") != nullptr;
        if (verify_crc) {
            auto it = dbg_crc.find(make_sp_key(layer, sp_id));
            if (it != dbg_crc.end()) {
                const uint64_t got = hash_bytes(slot_data(sid), sp_disk_bytes);
                if (got != it->second) {
                    std::fprintf(stderr, "[CRC-MISMATCH-RMW] layer=%d sp=%d exp=%016llx got=%016llx\n",
                                 layer, sp_id, (unsigned long long) it->second, (unsigned long long) got);
                    std::fflush(stderr);
                }
            } else {
                std::fprintf(stderr, "[CRC-MISSING-RMW] layer=%d sp=%d (never written to SSD!)\n", layer, sp_id);
                std::fflush(stderr);
            }
        }
        return true;
    }

    // Bring superpage (layer, sp_id) into L2 for writing; if `skip_rmw` is false and the superpage was
    // previously written in this session and evicted, reads it from SSD first so partial writes never
    // clobber sibling blocks.
    int32_t acquire_for_write(int layer, int32_t sp_id, bool skip_rmw, std::string& err,
                              void (*before_evict)(void*) = nullptr, void* before_evict_ctx = nullptr,
                              bool* evict_synced = nullptr) {
        int32_t sid = find_resident(layer, sp_id);
        if (sid >= 0) {
            if (!wait_slot_io(sid, err)) return -1;
            lru_promote(sid);
            slots[sid].dirty = true;
            mark_sp_written(layer, sp_id);
            ++st.write_prep_hits;
            return sid;
        }
        sid = acquire_slot(err, before_evict, before_evict_ctx, evict_synced);
        if (sid < 0) return -1;

        const bool need_rmw = !skip_rmw && sp_is_written(layer, sp_id);
        SlotMeta& m = slots[sid];
        m.layer = layer;
        m.sp_id = sp_id;
        m.generation = layer_gen[size_t(layer)];
        m.pin_count = 0;
        m.transient_pins = 0;
        m.dirty = true;
        lru_promote(sid);

        if (need_rmw) {
            if (!load_sp_sync(layer, sp_id, sid, err)) {
                m.layer = -1;
                m.sp_id = -1;
                m.dirty = false;
                return -1;
            }
        } else if (!skip_rmw) {
            std::memset(slot_data(sid), 0, sp_disk_bytes);
        }

        sp_map[make_sp_key(layer, sp_id)] = sid;
        set_page_table_sp(layer, sp_id, sid);
        mark_sp_written(layer, sp_id);
        ++st.write_prep_allocs;
        return sid;
    }

    void reset_layer_locked(int layer) {
        if (layer < 0 || layer >= cfg.n_layers) return;
        std::string ignored;
        drain_all_io(ignored);
        pending_layer_slots[size_t(layer)].clear();
        // Remove all map entries and reset slots owned by this layer
        active_write_slots.erase(
            std::remove_if(active_write_slots.begin(), active_write_slots.end(),
                           [&](int32_t sid) { return sid >= 0 && sid < n_l2_slots && slots[sid].layer == layer; }),
            active_write_slots.end());
        for (int32_t sid = 0; sid < n_l2_slots; ++sid) {
            SlotMeta& m = slots[sid];
            if (m.layer == layer) {
                if (m.sp_id >= 0) sp_map.erase(make_sp_key(layer, m.sp_id));
                m.layer = -1;
                m.sp_id = -1;
                m.pin_count = 0;
                m.transient_pins = 0;
                m.dirty = false;
            }
        }
        std::fill_n(l2_tables[size_t(layer)], cfg.max_blocks_per_layer, -1);
        ++layer_gen[size_t(layer)];
        if (layer_gen[size_t(layer)] == 0) {
            layer_gen[size_t(layer)] = 1;
            std::fill_n(sp_written_gen.data() + size_t(layer) * size_t(sp_per_layer), size_t(sp_per_layer), 0u);
        }
    }
};

KvSsdTier::KvSsdTier() : impl_(new Impl) {}
KvSsdTier::~KvSsdTier() {
    shutdown();
    delete impl_;
}

bool KvSsdTier::init(const KvSsdConfig& cfg, std::string& err) {
    shutdown();
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (cfg.n_layers <= 0 || cfg.n_layers > kMaxLayers) { err = "KvSsdTier: invalid n_layers"; return false; }
    if (!is_power_of_two(cfg.pages_per_superpage)) { err = "KvSsdTier: pages_per_superpage must be power of two"; return false; }
    if (cfg.block_bytes == 0) { err = "KvSsdTier: block_bytes must be > 0"; return false; }
    if (cfg.ssd_path.empty()) { err = "KvSsdTier: ssd_path is empty"; return false; }

    impl_->cfg = cfg;
    impl_->sp_shift = log2_pow2(cfg.pages_per_superpage);
    impl_->sp_mask = cfg.pages_per_superpage - 1;

    const uint32_t raw_sp = cfg.block_bytes * cfg.pages_per_superpage;
    const uint32_t align = DirectFile::alignment();
    impl_->sp_disk_bytes = ((raw_sp + align - 1) / align) * align;
    impl_->sp_per_layer = int32_t((cfg.max_blocks_per_layer + cfg.pages_per_superpage - 1) / cfg.pages_per_superpage);
    impl_->backing_bytes = uint64_t(cfg.n_layers) * uint64_t(impl_->sp_per_layer) * uint64_t(impl_->sp_disk_bytes);

    impl_->n_l2_slots = int32_t(cfg.l2_budget_bytes / impl_->sp_disk_bytes);
    if (impl_->n_l2_slots < 32) {
        err = "KvSsdTier: l2_budget_bytes too small (< 32 superpages)";
        return false;
    }

    if (!impl_->file.open_rw(cfg.ssd_path, impl_->backing_bytes, err)) {
        return false;
    }

    // Re-check dynamic hardware sector alignment (e.g. 4K / 8K / 16K) and re-preallocate if needed
    const uint32_t sec = impl_->file.sector_alignment();
    if (impl_->sp_disk_bytes % sec != 0) {
        impl_->sp_disk_bytes = ((raw_sp + sec - 1) / sec) * sec;
        impl_->backing_bytes = uint64_t(cfg.n_layers) * uint64_t(impl_->sp_per_layer) * uint64_t(impl_->sp_disk_bytes);
        impl_->n_l2_slots = int32_t(cfg.l2_budget_bytes / impl_->sp_disk_bytes);
        if (impl_->n_l2_slots < 32) {
            err = "KvSsdTier: l2_budget_bytes too small after sector alignment";
            impl_->file.close();
            return false;
        }
        if (!impl_->file.open_rw(cfg.ssd_path, impl_->backing_bytes, err)) {
            return false;
        }
    }

    const size_t pool_bytes = size_t(impl_->n_l2_slots) * size_t(impl_->sp_disk_bytes);
    if (cfg.alloc_pinned) {
        impl_->l2_pool = static_cast<uint8_t*>(cfg.alloc_pinned(pool_bytes));
    } else {
        impl_->l2_pool = static_cast<uint8_t*>(DirectFile::alloc_aligned(pool_bytes));
    }
    if (!impl_->l2_pool) {
        err = "KvSsdTier: failed to allocate L2 pinned RAM pool";
        impl_->file.close();
        return false;
    }

    // Allocate fixed-address per-layer page tables
    impl_->l2_tables.assign(size_t(cfg.n_layers), nullptr);
    const size_t pt_bytes = size_t(cfg.max_blocks_per_layer) * sizeof(int32_t);
    for (int l = 0; l < cfg.n_layers; ++l) {
        int32_t* pt = cfg.alloc_pinned
            ? static_cast<int32_t*>(cfg.alloc_pinned(pt_bytes))
            : static_cast<int32_t*>(DirectFile::alloc_aligned(pt_bytes));
        if (!pt) {
            err = "KvSsdTier: failed to allocate l2_page_table";
            for (int32_t* p : impl_->l2_tables) {
                if (!p) continue;
                if (cfg.free_pinned) cfg.free_pinned(p);
                else DirectFile::free_aligned(p);
            }
            impl_->l2_tables.clear();
            if (cfg.free_pinned) cfg.free_pinned(impl_->l2_pool);
            else DirectFile::free_aligned(impl_->l2_pool);
            impl_->l2_pool = nullptr;
            impl_->file.close();
            return false;
        }
        std::fill_n(pt, cfg.max_blocks_per_layer, -1);
        impl_->l2_tables[size_t(l)] = pt;
    }

    // Build initial Exact-LRU list: 0 (tail/Cold) -> ... -> n-1 (head/Hot)
    impl_->slots.assign(size_t(impl_->n_l2_slots), SlotMeta{});
    for (int32_t i = 0; i < impl_->n_l2_slots; ++i) {
        impl_->slots[size_t(i)].prev = (i > 0) ? (i - 1) : -1;
        impl_->slots[size_t(i)].next = (i + 1 < impl_->n_l2_slots) ? (i + 1) : -1;
    }
    impl_->lru_tail = 0;
    impl_->lru_head = impl_->n_l2_slots - 1;
    impl_->layer_gen.assign(size_t(cfg.n_layers), 1u);
    impl_->sp_written_gen.assign(size_t(cfg.n_layers) * size_t(impl_->sp_per_layer), 0u);
    impl_->sp_map.clear();
    impl_->sp_map.reserve(size_t(impl_->n_l2_slots) * 2);
    impl_->pending_layer_slots.assign(size_t(cfg.n_layers), {});
    impl_->active_write_slots.clear();
    impl_->st = KvSsdStats{};
    return true;
}

void KvSsdTier::shutdown() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::string ignored;
    if (impl_->file.is_open()) {
        impl_->drain_all_io(ignored);
        impl_->file.close();
    }
    for (int32_t* pt : impl_->l2_tables) {
        if (!pt) continue;
        if (impl_->cfg.free_pinned) impl_->cfg.free_pinned(pt);
        else DirectFile::free_aligned(pt);
    }
    impl_->l2_tables.clear();
    if (impl_->l2_pool) {
        if (impl_->cfg.free_pinned) impl_->cfg.free_pinned(impl_->l2_pool);
        else DirectFile::free_aligned(impl_->l2_pool);
        impl_->l2_pool = nullptr;
    }
    impl_->slots.clear();
    impl_->layer_gen.clear();
    impl_->sp_written_gen.clear();
    impl_->sp_map.clear();
    impl_->pending_layer_slots.clear();
    impl_->active_write_slots.clear();
    impl_->inflight_reads = 0;
    impl_->inflight_writes = 0;
}

void*    KvSsdTier::l2_pool_base() const { return impl_->l2_pool; }
int32_t* KvSsdTier::l2_page_table(int layer) const { return impl_->l2_tables[size_t(layer)]; }
uint8_t* KvSsdTier::l2_slot_ptr(int32_t sp_slot) const { return impl_->slot_data(sp_slot); }
uint32_t KvSsdTier::superpage_disk_bytes() const { return impl_->sp_disk_bytes; }
uint32_t KvSsdTier::block_bytes() const { return impl_->cfg.block_bytes; }
uint32_t KvSsdTier::pages_per_superpage() const { return impl_->cfg.pages_per_superpage; }
int      KvSsdTier::num_layers() const { return impl_->cfg.n_layers; }
int32_t  KvSsdTier::num_l2_superpages() const { return impl_->n_l2_slots; }
int32_t  KvSsdTier::superpages_per_layer() const { return impl_->sp_per_layer; }
uint64_t KvSsdTier::backing_file_bytes() const { return impl_->backing_bytes; }

bool KvSsdTier::submit_prefetch(int layer, const int32_t* cand_blocks, int n_cand, std::string& err) {
    if (n_cand <= 0) return true;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) { err = "KvSsdTier: invalid layer"; return false; }
    const double t0 = now_us();

    // 1. Deduplicate super-page IDs from candidate logical blocks
    auto& sp_list = impl_->scratch_sp;
    sp_list.clear();
    sp_list.reserve(size_t(n_cand));
    for (int i = 0; i < n_cand; ++i) {
        const int32_t b = cand_blocks[i];
        if (b < 0 || b >= impl_->cfg.max_blocks_per_layer) continue;
        sp_list.push_back(b >> impl_->sp_shift);
    }
    std::sort(sp_list.begin(), sp_list.end());
    sp_list.erase(std::unique(sp_list.begin(), sp_list.end()), sp_list.end());

    // 2. Resolve against Global Exact-LRU & queue misses to DirectFile IOCP
    auto& pend = impl_->pending_layer_slots[size_t(layer)];
    for (int32_t sp_id : sp_list) {
        const int32_t hit_sid = impl_->find_resident(layer, sp_id);
        if (hit_sid >= 0) {
            impl_->lru_promote(hit_sid);
            ++impl_->st.l2_hits;
            ++impl_->st.layer_hits[layer];
            // Pin hit slots transiently too so later misses in this same batch cannot evict them
            ++impl_->slots[hit_sid].transient_pins;
            pend.push_back(Impl::PendingSlot{hit_sid, false});
            continue;
        }
        // Miss: acquire Cold slot, mark resident in map + pin transiently, issue async NVMe read
        const int32_t sid = impl_->acquire_slot(err);
        if (sid < 0) return false;

        SlotMeta& m = impl_->slots[sid];
        m.layer = layer;
        m.sp_id = sp_id;
        m.generation = impl_->layer_gen[size_t(layer)];
        m.pin_count = 0;
        m.transient_pins = 0;
        m.dirty = false;
        m.inflight_read = true;
        ++m.transient_pins;
        impl_->lru_promote(sid);
        impl_->sp_map[make_sp_key(layer, sp_id)] = sid;
        impl_->set_page_table_sp(layer, sp_id, sid);

        const uint64_t off = impl_->sp_file_offset(layer, sp_id);
        if (!impl_->file.submit(off, impl_->slot_data(sid), impl_->sp_disk_bytes,
                                make_io_tag(false, layer, sid), err)) {
            m.inflight_read = false;
            --m.transient_pins;
            impl_->set_page_table_sp(layer, sp_id, -1);
            impl_->sp_map.erase(make_sp_key(layer, sp_id));
            m.layer = -1;
            m.sp_id = -1;
            return false;
        }
        ++impl_->inflight_reads;
        ++impl_->st.l2_misses;
        ++impl_->st.layer_misses[layer];
        ++impl_->st.ssd_read_sp;
        pend.push_back(Impl::PendingSlot{sid, true});
    }

    ++impl_->st.batches;
    impl_->st.submit_us += (now_us() - t0);
    return true;
}

bool KvSsdTier::finish_prefetch(int layer, std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) { err = "KvSsdTier: invalid layer"; return false; }
    auto& pend = impl_->pending_layer_slots[size_t(layer)];
    if (pend.empty()) return true;
    const double t0 = now_us();
    static const bool verify_crc = std::getenv("STRATA_KV_SSD_VERIFY") != nullptr;
    for (const Impl::PendingSlot& ps : pend) {
        const int32_t sid = ps.sid;
        if (!impl_->wait_slot_io(sid, err)) return false;
        if (verify_crc && ps.from_ssd) {
            const SlotMeta& m = impl_->slots[sid];
            auto it = impl_->dbg_crc.find(make_sp_key(m.layer, m.sp_id));
            if (it != impl_->dbg_crc.end()) {
                const uint64_t got = Impl::hash_bytes(impl_->slot_data(sid), impl_->sp_disk_bytes);
                if (got != it->second) {
                    std::fprintf(stderr, "[CRC-MISMATCH-RD] layer=%d sp=%d slot=%d exp=%016llx got=%016llx\n",
                                 m.layer, m.sp_id, sid, (unsigned long long) it->second, (unsigned long long) got);
                    std::fflush(stderr);
                }
            } else {
                std::fprintf(stderr, "[CRC-MISSING-RD] layer=%d sp=%d slot=%d (never written to SSD!)\n",
                             m.layer, m.sp_id, sid);
                std::fflush(stderr);
            }
        }
        if (impl_->slots[sid].transient_pins > 0) --impl_->slots[sid].transient_pins;
    }
    pend.clear();
    impl_->st.read_wait_us += (now_us() - t0);
    return true;
}

bool KvSsdTier::ensure_resident(int layer, const int32_t* miss_blocks, int n_miss, std::string& err) {
    if (!submit_prefetch(layer, miss_blocks, n_miss, err)) return false;
    return finish_prefetch(layer, err);
}

bool KvSsdTier::prepare_write_range(int layer, int32_t b0, int32_t b1, std::string& err,
                                    void (*before_evict)(void*), void* before_evict_ctx) {
    if (b0 >= b1) return true;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) { err = "KvSsdTier: invalid layer"; return false; }
    const int32_t sp0 = std::max<int32_t>(0, b0 >> impl_->sp_shift);
    const int32_t sp1 = std::min<int32_t>(impl_->sp_per_layer - 1, (b1 - 1) >> impl_->sp_shift);
    bool synced = false;
    for (int32_t sp = sp0; sp <= sp1; ++sp) {
        if (impl_->acquire_for_write(layer, sp, /*skip_rmw=*/false, err, before_evict, before_evict_ctx, &synced) < 0) {
            return false;
        }
    }
    return true;
}

bool KvSsdTier::prepare_write_all_layers(int active_layers, int32_t b0, int32_t b1, std::string& err,
                                         void (*before_evict)(void*), void* before_evict_ctx) {
    if (b0 >= b1 || active_layers <= 0) return true;
    std::lock_guard<std::mutex> lk(impl_->mu);
    // Release pins from the previous step's active write superpages before acquiring the new ones.
    for (int32_t prev_sid : impl_->active_write_slots) {
        if (prev_sid >= 0 && prev_sid < impl_->n_l2_slots && impl_->slots[prev_sid].pin_count > 0) {
            --impl_->slots[prev_sid].pin_count;
        }
    }
    impl_->active_write_slots.clear();

    const int nl = std::min(active_layers, impl_->cfg.n_layers);
    const int32_t sp0 = std::max<int32_t>(0, b0 >> impl_->sp_shift);
    const int32_t sp1 = std::min<int32_t>(impl_->sp_per_layer - 1, (b1 - 1) >> impl_->sp_shift);
    bool synced = false;
    for (int l = 0; l < nl; ++l) {
        for (int32_t sp = sp0; sp <= sp1; ++sp) {
            const int32_t sid = impl_->acquire_for_write(l, sp, /*skip_rmw=*/false, err, before_evict, before_evict_ctx, &synced);
            if (sid < 0) return false;
            ++impl_->slots[sid].pin_count;
            impl_->active_write_slots.push_back(sid);
        }
    }
    return true;
}

bool KvSsdTier::write_block(int layer, int32_t block_id, const void* src, std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) { err = "KvSsdTier: invalid layer"; return false; }
    if (block_id < 0 || block_id >= impl_->cfg.max_blocks_per_layer) { err = "KvSsdTier: block_id out of range"; return false; }
    const int32_t sp_id = block_id >> impl_->sp_shift;
    const uint32_t in_sp = uint32_t(block_id) & impl_->sp_mask;
    const int32_t sid = impl_->acquire_for_write(layer, sp_id, /*skip_rmw=*/false, err);
    if (sid < 0) return false;
    std::memcpy(impl_->slot_data(sid) + size_t(in_sp) * impl_->cfg.block_bytes, src, impl_->cfg.block_bytes);
    return true;
}

bool KvSsdTier::write_blocks_planes(int layer, int32_t b0, int32_t count,
                                    const uint8_t* const* planes, const int64_t* lens, int n_planes,
                                    std::string& err) {
    if (count <= 0) return true;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) { err = "KvSsdTier: invalid layer"; return false; }
    if (n_planes <= 0 || n_planes > 4) { err = "KvSsdTier: invalid n_planes"; return false; }

    size_t plane_off[4] = {};
    size_t total_blk = 0;
    for (int a = 0; a < n_planes; ++a) {
        plane_off[a] = total_blk;
        total_blk += size_t(lens[a]);
    }
    if (total_blk != impl_->cfg.block_bytes) {
        err = "KvSsdTier: write_blocks_planes size mismatch";
        return false;
    }

    const int32_t psp = int32_t(impl_->cfg.pages_per_superpage);
    int32_t i = 0;
    while (i < count) {
        const int32_t b = b0 + i;
        if (b < 0 || b >= impl_->cfg.max_blocks_per_layer) { ++i; continue; }
        const int32_t sp_id = b >> impl_->sp_shift;
        const int32_t in_sp0 = int32_t(uint32_t(b) & impl_->sp_mask);
        const int32_t run = std::min(count - i, psp - in_sp0);
        const bool full_sp = (in_sp0 == 0 && run == psp);

        const int32_t sid = impl_->acquire_for_write(layer, sp_id, /*skip_rmw=*/full_sp, err);
        if (sid < 0) return false;

        uint8_t* sp_base = impl_->slot_data(sid);
        if (full_sp && size_t(psp) * total_blk < impl_->sp_disk_bytes) {
            std::memset(sp_base + size_t(psp) * total_blk, 0, impl_->sp_disk_bytes - size_t(psp) * total_blk);
        }
        for (int32_t r = 0; r < run; ++r) {
            uint8_t* blk_dst = sp_base + size_t(in_sp0 + r) * total_blk;
            const int32_t src_idx = i + r;
            for (int a = 0; a < n_planes; ++a) {
                std::memcpy(blk_dst + plane_off[a], planes[a] + size_t(src_idx) * size_t(lens[a]), size_t(lens[a]));
            }
        }
        i += run;
    }
    return true;
}

bool KvSsdTier::write_superpage_async(int layer, int32_t sp_id, const void* src_aligned, std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t off = impl_->sp_file_offset(layer, sp_id);
    if (!impl_->file.submit_write(off, src_aligned, impl_->sp_disk_bytes,
                                  make_io_tag(true, layer, -1), err)) {
        return false;
    }
    ++impl_->inflight_writes;
    ++impl_->st.ssd_write_sp;
    impl_->mark_sp_written(layer, sp_id);
    return true;
}

bool KvSsdTier::flush_dirty(std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (int32_t sid = 0; sid < impl_->n_l2_slots; ++sid) {
        SlotMeta& m = impl_->slots[sid];
        if (m.layer < 0 || m.generation != impl_->layer_gen[size_t(m.layer)] || !m.dirty || m.inflight_write) continue;
        if (!impl_->wait_slot_io(sid, err)) return false;
        const uint64_t off = impl_->sp_file_offset(m.layer, m.sp_id);
        m.inflight_write = true;
        ++impl_->inflight_writes;
        if (!impl_->file.submit_write(off, impl_->slot_data(sid), impl_->sp_disk_bytes,
                                      make_io_tag(true, m.layer, sid), err)) {
            m.inflight_write = false;
            --impl_->inflight_writes;
            return false;
        }
        ++impl_->st.ssd_write_sp;
    }
    while (impl_->inflight_writes > 0) {
        if (!impl_->poll_completions(true, err)) return false;
    }
    return true;
}

bool KvSsdTier::drain_writes(std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    while (impl_->inflight_writes > 0) {
        if (!impl_->poll_completions(true, err)) return false;
    }
    return true;
}

bool KvSsdTier::warm_from_prefill(int layer, const int32_t* tail_blocks, int n_blocks, std::string& err) {
    return ensure_resident(layer, tail_blocks, n_blocks, err);
}

void KvSsdTier::pin_block_range(int layer, int32_t b0, int32_t b1, bool pinned) {
    if (b0 >= b1) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (layer < 0 || layer >= impl_->cfg.n_layers) return;
    const int32_t sp0 = std::max<int32_t>(0, b0 >> impl_->sp_shift);
    const int32_t sp1 = std::min<int32_t>(impl_->sp_per_layer - 1, (b1 - 1) >> impl_->sp_shift);
    for (int32_t sp = sp0; sp <= sp1; ++sp) {
        const int32_t sid = impl_->find_resident(layer, sp);
        if (sid < 0) continue;
        if (pinned) ++impl_->slots[sid].pin_count;
        else if (impl_->slots[sid].pin_count > 0) --impl_->slots[sid].pin_count;
    }
}

void KvSsdTier::reset_layer(int layer) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->reset_layer_locked(layer);
}

void KvSsdTier::reset_session() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::string ignored;
    impl_->drain_all_io(ignored);
    impl_->sp_map.clear();
    impl_->active_write_slots.clear();
    for (int32_t sid = 0; sid < impl_->n_l2_slots; ++sid) {
        SlotMeta& m = impl_->slots[sid];
        m.layer = -1;
        m.sp_id = -1;
        m.pin_count = 0;
        m.transient_pins = 0;
        m.dirty = false;
    }
    for (int l = 0; l < impl_->cfg.n_layers; ++l) {
        std::fill_n(impl_->l2_tables[size_t(l)], impl_->cfg.max_blocks_per_layer, -1);
        impl_->pending_layer_slots[size_t(l)].clear();
        ++impl_->layer_gen[size_t(l)];
        if (impl_->layer_gen[size_t(l)] == 0) {
            impl_->layer_gen[size_t(l)] = 1;
            std::fill_n(impl_->sp_written_gen.data() + size_t(l) * size_t(impl_->sp_per_layer),
                        size_t(impl_->sp_per_layer), 0u);
        }
    }
}

KvSsdStats KvSsdTier::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

void KvSsdTier::reset_stats() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->st = KvSsdStats{};
}

bool KvSsdTier::io_waiting() {
    return g_kv_ssd_io_waiters.load(std::memory_order_acquire) > 0;
}

void KvSsdTier::wait_io_idle(uint32_t timeout_ms) {
    if (g_kv_ssd_io_waiters.load(std::memory_order_acquire) <= 0) return;
    std::unique_lock<std::mutex> lk(g_kv_ssd_io_mu);
    g_kv_ssd_io_sleepers.fetch_add(1, std::memory_order_seq_cst);
    if (g_kv_ssd_io_waiters.load(std::memory_order_seq_cst) > 0) {
        g_kv_ssd_io_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [] {
            return g_kv_ssd_io_waiters.load(std::memory_order_acquire) <= 0;
        });
    }
    g_kv_ssd_io_sleepers.fetch_sub(1, std::memory_order_relaxed);
}

uint64_t KvSsdTier::choose_auto_l2_mib(uint64_t full_kv_bytes,
                                       uint64_t avail_ram_bytes,
                                       uint64_t expert_arena_bytes) {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kQuantumMiB = 64;
    constexpr uint64_t kMinMiB = 256;
    constexpr uint64_t kFallbackMiB = 512;
    constexpr uint64_t kMaxAutoMiB = 4096;

    uint64_t headroom_mib = 3072; // 3.0 GiB OS + CUDA + Strata pin-reserve headroom
    if (const char* env_h = std::getenv("STRATA_KV_CACHE_HEADROOM_MIB")) {
        const long long v = std::atoll(env_h);
        if (v >= 256 && v <= 65536) headroom_mib = (uint64_t) v;
    }
    const uint64_t headroom_bytes = headroom_mib * kMiB;

    const uint64_t full_mib = full_kv_bytes > 0
        ? (((full_kv_bytes + kQuantumMiB * kMiB - 1) / (kQuantumMiB * kMiB)) * kQuantumMiB)
        : kFallbackMiB;
    const uint64_t upper_mib = std::max<uint64_t>(kMinMiB, std::min<uint64_t>(full_mib, kMaxAutoMiB));

    if (avail_ram_bytes == 0) {
        return std::min<uint64_t>(kFallbackMiB, upper_mib);
    }

    const uint64_t reserved = expert_arena_bytes + headroom_bytes;
    if (avail_ram_bytes <= reserved) {
        const uint64_t compact = avail_ram_bytes >= (4096ull * kMiB) ? kFallbackMiB : kMinMiB;
        return std::min<uint64_t>(compact, upper_mib);
    }

    const uint64_t spare_mib = (avail_ram_bytes - reserved) / kMiB;
    const uint64_t aligned_mib = (spare_mib / kQuantumMiB) * kQuantumMiB;
    return std::clamp<uint64_t>(aligned_mib, kMinMiB, upper_mib);
}

}  // namespace strata::core
