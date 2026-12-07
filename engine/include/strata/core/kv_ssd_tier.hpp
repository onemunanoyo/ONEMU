// include/strata/core/kv_ssd_tier.hpp - MFlashKV-inspired 3-tier NVMe KV pager for Strata QSA layers.
//
// Replaces full-context pinned RAM (5.63 GiB Q4_0 / 7.97 GiB K8V4 at 1M) with:
//   VRAM (--kv-resident) <- Pinned RAM Global Exact-LRU Pool (e.g. 512 MiB) <- DirectFile NVMe L3.
//
// Superpage memory layout (Block-Major / AoS within each superpage):
//   Superpage slot s starts at l2_pool_base() + s * superpage_disk_bytes().
//   Logical block b maps to (sp_id = b >> sp_shift, in_sp = b & sp_mask).
//   Block in_sp starts at sp_base + in_sp * block_bytes, with its KV planes packed contiguously
//   in format order (all plane lengths are multiples of 16 bytes for uint4 coalesced copies):
//     Q4_0 (2,304 B):  K_q4 (1152) | V_q4 (1152)                        -> M=16: 36 KiB (0.0% pad)
//     K8V4 (3,264 B):  K_q8 (2048) | K_scale (64) | V_q4 (1152)         -> M=16: 52 KiB (1.9% pad)
//     INT8 (4,224 B):  K_q8 (2048) | V_q8 (2048) | K_sc (64) | V_sc (64)-> M=16: 68 KiB (3.0% pad)
//     FP16 (8,192 B):  K_f16 (4096) | V_f16 (4096)                      -> M=16: 128 KiB (0.0% pad)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {

struct KvSsdConfig {
    int n_layers = 10;                     // Number of QSA layers sharing the global L2 pool (up to 64)
    int64_t max_blocks_per_layer = 262144; // 1M tokens / 4 cells per logical page
    uint32_t block_bytes = 2304;           // kv_block_bytes(s, fmt): 2304 (Q4_0), 3264 (K8V4), 4224 (INT8), 8192 (FP16)
    uint32_t pages_per_superpage = 16;     // Power of two: 16 or 32
    uint64_t l2_budget_bytes = 512ull << 20;
    std::string ssd_path;
    // Production passes kv_host_alloc / cudaHostFree; unit tests default to DirectFile::alloc_aligned.
    void* (*alloc_pinned)(size_t bytes) = nullptr;
    void  (*free_pinned)(void* p) = nullptr;
    // Enable FNV-1a round-trip CRC verification on NVMe writes/reads/RMW (also enabled by STRATA_KV_SSD_VERIFY=1).
    bool verify_crc = false;
    // Optional deterministic fault-injection hooks for unit tests (nullptr in production).
    bool (*fault_on_submit)(void* ctx, bool is_write, int layer, int32_t sp_id) = nullptr;
    void (*fault_on_completion)(void* ctx, bool is_write, int layer, int32_t slot_id, uint32_t* bytes, bool* ok) = nullptr;
    bool (*fault_on_wait_empty)(void* ctx) = nullptr;
    void* fault_ctx = nullptr;
};

struct KvSsdStats {
    uint64_t l2_hits = 0;
    uint64_t l2_misses = 0;
    uint64_t evictions = 0;
    uint64_t ssd_read_sp = 0;
    uint64_t ssd_write_sp = 0;
    uint64_t rmw_reads = 0;
    uint64_t write_prep_hits = 0;
    uint64_t write_prep_allocs = 0;
    double   submit_us = 0.0;
    double   read_wait_us = 0.0;
    uint64_t batches = 0;
    uint64_t layer_hits[64] = {};
    uint64_t layer_misses[64] = {};
};

class KvSsdTier {
public:
    KvSsdTier();
    ~KvSsdTier();
    KvSsdTier(const KvSsdTier&) = delete;
    KvSsdTier& operator=(const KvSsdTier&) = delete;

    bool init(const KvSsdConfig& cfg, std::string& err);
    void shutdown();

    // Fixed addresses for CUDA Graph compatibility (invariant across steps and resets).
    void*    l2_pool_base() const;
    int32_t* l2_page_table(int layer) const; // [max_blocks_per_layer] -> L2 logical page index, or -1
    uint8_t* l2_slot_ptr(int32_t sp_slot) const;
    uint32_t superpage_disk_bytes() const;
    uint32_t block_bytes() const;
    uint32_t pages_per_superpage() const;
    int      num_layers() const;
    int32_t  num_l2_superpages() const;
    int32_t  superpages_per_layer() const;
    uint64_t backing_file_bytes() const;

    // Synchronous batch resolution (called from CUDA Graph Host Node on L1 misses).
    bool ensure_resident(int layer, const int32_t* miss_blocks, int n_miss, std::string& err);

    // Split Submit / Finish async prefetch (for hiding NVMe I/O behind GDN 3-layer compute).
    bool submit_prefetch(int layer, const int32_t* cand_blocks, int n_cand, std::string& err);
    bool finish_prefetch(int layer, std::string& err);

    // Ensure superpages covering logical blocks [b0, b1) are resident in L2, MRU, and marked dirty so
    // GPU append kernels can write directly into L2 via UVA without losing tokens or clobbering prior
    // blocks (performs SSD RMW if the superpage was previously written in this session and evicted).
    // If `before_evict` is non-null, it is invoked once before any live slot eviction so the caller
    // can synchronize an in-flight CUDA stream only on the rare eviction path.
    bool prepare_write_range(int layer, int32_t b0, int32_t b1, std::string& err,
                             void (*before_evict)(void*) = nullptr, void* before_evict_ctx = nullptr);

    // Convenience: prepare blocks [b0, b1) across all active layers [0, active_layers).
    bool prepare_write_all_layers(int active_layers, int32_t b0, int32_t b1, std::string& err,
                                  void (*before_evict)(void*) = nullptr, void* before_evict_ctx = nullptr);

    // Write a single logical QSA block into L2 (with RMW if evicted superpage was previously written).
    bool write_block(int layer, int32_t block_id, const void* src, std::string& err);

    // Batch write `count` contiguous logical blocks [b0, b0 + count) from SoA host plane buffers
    // (`planes[a]` holds `count * lens[a]` bytes) into AoS L2 superpages. Skips SSD RMW when a full
    // superpage is overwritten in one call.
    bool write_blocks_planes(int layer, int32_t b0, int32_t count,
                             const uint8_t* const* planes, const int64_t* lens, int n_planes,
                             std::string& err);

    // Async unbuffered writeback of a full aligned super-page to SSD.
    bool write_superpage_async(int layer, int32_t sp_id, const void* src_aligned, std::string& err);
    bool flush_dirty(std::string& err);
    bool drain_writes(std::string& err);

    // Prefill Tail Warm-up & Sink/Local/Tail pin protection.
    bool warm_from_prefill(int layer, const int32_t* tail_blocks, int n_blocks, std::string& err);
    void pin_block_range(int layer, int32_t b0, int32_t b1, bool pinned);

    // Reset one layer (safe for multi-slot serve) or the entire session, draining in-flight I/O first.
    void reset_layer(int layer);
    void reset_session();

    KvSsdStats stats() const;
    void reset_stats();
    // True if an unrecoverable I/O failure quarantined this tier (subsequent operations fail fast).
    bool is_quarantined() const;

    // True while any thread is inside a blocking DirectFile IOCP wait.
    static bool io_waiting();
    // Sleep on a condition variable until active blocking DirectFile I/O finishes (or timeout_ms elapses).
    static void wait_io_idle(uint32_t timeout_ms);
    // Deterministic L2 pinned-RAM sizing for `--kv-cache-mb auto`:
    //   - Never exceeds the full context KV size (rounded up to 64 MiB) or 4,096 MiB auto cap.
    //   - Reserves expert_arena_bytes + OS/CUDA headroom so MoE experts stay resident in RAM.
    //   - Clamps to [256, 4096] MiB on 64 MiB boundaries.
    static uint64_t choose_auto_l2_mib(uint64_t full_kv_bytes,
                                       uint64_t avail_ram_bytes,
                                       uint64_t expert_arena_bytes);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::core
