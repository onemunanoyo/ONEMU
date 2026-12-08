// tests/core/kv_ssd_tier_test.cpp - Unit tests + real-NVMe 1M-context Qwen4-35B-A3B benchmark for KvSsdTier.
#include "strata/core/kv_ssd_tier.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using strata::core::KvSsdConfig;
using strata::core::KvSsdStats;
using strata::core::KvSsdTier;
using strata::platform::now_us;

namespace {

void fill_pattern(std::vector<uint8_t>& buf, int layer, int32_t block_id) {
    const uint32_t seed = uint32_t(layer * 1000003 + block_id * 9176 + 17);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = uint8_t((seed + i * 31u) & 0xFFu);
    }
}

void test_bit_exact_and_lru(const std::string& dir) {
    std::printf("=== [Suite 1] Bit-Exact Writeback / Cold NVMe Reload / Exact-LRU / Pin / O(1) Reset ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_correctness.kv").string();
    std::filesystem::remove(path);

    KvSsdConfig cfg;
    cfg.n_layers = 4;
    cfg.max_blocks_per_layer = 4096;
    cfg.block_bytes = 2304;        // Q4_0: 2304 B * 16 = 36,864 B = 36 KiB (0.0% padding)
    cfg.pages_per_superpage = 16;
    cfg.l2_budget_bytes = 64ull * 36864ull; // Exactly 64 super-pages in L2 RAM
    cfg.ssd_path = path;

    KvSsdTier tier;
    std::string err;
    if (!tier.init(cfg, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        std::exit(1);
    }
    assert(tier.superpage_disk_bytes() == 36864); // Exact 9 * 4 KiB, zero padding waste!
    assert(tier.num_l2_superpages() == 64);

    // 1. Write 120 super-pages (exceeding 64-slot L2 -> forces 56+ evictions with dirty writeback to NVMe)
    std::vector<uint8_t> blk(cfg.block_bytes);
    for (int sp = 0; sp < 120; ++sp) {
        const int layer = sp % cfg.n_layers;
        const int32_t block_id = sp * 16 + (sp % 16);
        fill_pattern(blk, layer, block_id);
        if (!tier.write_block(layer, block_id, blk.data(), err)) {
            std::fprintf(stderr, "write_block failed: %s\n", err.c_str());
            std::exit(1);
        }
        // Pin super-page 0 (Sink) so it never gets evicted
        if (sp == 0) tier.pin_block_range(0, 0, 16, true);
    }
    if (!tier.flush_dirty(err)) {
        std::fprintf(stderr, "flush_dirty failed: %s\n", err.c_str());
        std::exit(1);
    }

    // Verify Sink super-page 0 stayed resident in L2 despite 120 writes into a 64-slot pool
    assert(tier.l2_page_table(0)[0] >= 0);

    // 2. Reload all 120 blocks (cold NVMe misses + L2 hits) and verify bit-exact equality
    std::vector<uint8_t> expected(cfg.block_bytes);
    for (int sp = 0; sp < 120; ++sp) {
        const int layer = sp % cfg.n_layers;
        const int32_t block_id = sp * 16 + (sp % 16);
        if (!tier.ensure_resident(layer, &block_id, 1, err)) {
            std::fprintf(stderr, "ensure_resident failed: %s\n", err.c_str());
            std::exit(1);
        }
        const int32_t l2_page = tier.l2_page_table(layer)[block_id];
        assert(l2_page >= 0);
        const int32_t sp_slot = l2_page / 16;
        const int32_t in_sp = l2_page % 16;
        const uint8_t* got = tier.l2_slot_ptr(sp_slot) + size_t(in_sp) * cfg.block_bytes;
        fill_pattern(expected, layer, block_id);
        assert(std::memcmp(got, expected.data(), cfg.block_bytes) == 0);
    }

    // 3. O(1) session reset
    tier.reset_session();
    assert(tier.l2_page_table(0)[0] == -1);
    const KvSsdStats st = tier.stats();
    std::printf("PASS: 120/120 blocks bit-exact after NVMe eviction+reload | sp_bytes=%u (0%% pad) | evictions=%llu | writes=%llu | reads=%llu\n\n",
                tier.superpage_disk_bytes(),
                (unsigned long long) st.evictions,
                (unsigned long long) st.ssd_write_sp,
                (unsigned long long) st.ssd_read_sp);
    tier.shutdown();
    std::filesystem::remove(path);
}

void test_k8v4_planes_rmw_pinning_reset(const std::string& dir) {
    std::printf("=== [Suite 2] K8V4 AoS Planes / Partial-SP RMW / QD=32 Eviction / Active-Write Pin / reset_layer ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_k8v4_rmw.kv").string();
    std::filesystem::remove(path);

    // K8V4 planes per logical block (4 cells): K_q8 (2048 B) + K_scale (64 B) + V_q4 (1152 B) = 3264 B
    constexpr int64_t plane_lens[3] = {2048, 64, 1152};
    constexpr uint32_t kBlockBytes = 3264;

    KvSsdConfig cfg;
    cfg.n_layers = 4;
    cfg.max_blocks_per_layer = 4096;
    cfg.block_bytes = kBlockBytes;
    cfg.pages_per_superpage = 16;             // 16 * 3264 = 52,224 B -> 53,248 B (52 KiB, 1.9% pad)
    cfg.l2_budget_bytes = 48ull * 53248ull;   // Tight 48-slot L2 -> heavy QD=32 writebacks
    cfg.ssd_path = path;

    KvSsdTier tier;
    std::string err;
    if (!tier.init(cfg, err)) {
        std::fprintf(stderr, "k8v4 init failed: %s\n", err.c_str());
        std::exit(1);
    }
    assert(tier.superpage_disk_bytes() == 53248);
    assert(tier.num_l2_superpages() == 48);
    assert(!KvSsdTier::io_waiting());
    KvSsdTier::wait_io_idle(5);

    // 1. Write 24 full blocks + 8 partial blocks (blocks 0..23 = SP 0 full + SP 1 half [16..23]) on layers 0 & 1
    //    via write_blocks_planes (SoA -> AoS conversion).
    auto make_plane_block = [&](int layer, int32_t b, std::vector<uint8_t>& out) {
        out.resize(kBlockBytes);
        fill_pattern(out, layer + 100, b);
    };
    const int32_t n_init = 24;
    for (int layer = 0; layer < 2; ++layer) {
        std::vector<uint8_t> p0(size_t(n_init) * size_t(plane_lens[0]));
        std::vector<uint8_t> p1(size_t(n_init) * size_t(plane_lens[1]));
        std::vector<uint8_t> p2(size_t(n_init) * size_t(plane_lens[2]));
        std::vector<uint8_t> tmp;
        for (int32_t i = 0; i < n_init; ++i) {
            make_plane_block(layer, i, tmp);
            std::memcpy(p0.data() + size_t(i) * size_t(plane_lens[0]), tmp.data(), size_t(plane_lens[0]));
            std::memcpy(p1.data() + size_t(i) * size_t(plane_lens[1]), tmp.data() + plane_lens[0], size_t(plane_lens[1]));
            std::memcpy(p2.data() + size_t(i) * size_t(plane_lens[2]), tmp.data() + plane_lens[0] + plane_lens[1], size_t(plane_lens[2]));
        }
        const uint8_t* ptrs[3] = {p0.data(), p1.data(), p2.data()};
        if (!tier.write_blocks_planes(layer, 0, n_init, ptrs, plane_lens, 3, err)) {
            std::fprintf(stderr, "write_blocks_planes failed: %s\n", err.c_str());
            std::exit(1);
        }
    }

    // 2. Flood L2 with 80 dirty superpages on layers 2 & 3 to force QD=32 eviction of layers 0 & 1 SP 0..1 to NVMe!
    std::vector<uint8_t> filler(kBlockBytes);
    for (int sp = 0; sp < 80; ++sp) {
        const int layer = 2 + (sp & 1);
        const int32_t b = sp * 16;
        fill_pattern(filler, layer + 500, b);
        if (!tier.write_block(layer, b, filler.data(), err)) {
            std::fprintf(stderr, "flood write_block failed: %s\n", err.c_str());
            std::exit(1);
        }
    }
    assert(tier.l2_page_table(0)[16] == -1); // SP 1 of layer 0 was evicted to NVMe
    assert(tier.l2_page_table(1)[16] == -1); // SP 1 of layer 1 was evicted to NVMe

    // 3. Partial-SP RMW via prepare_write_all_layers + simulated GPU UVA direct write to blocks 24..31 (second half of SP 1)!
    //    If RMW were missing, blocks 16..23 would be clobbered with zeros/stale bytes!
    if (!tier.prepare_write_all_layers(2, 24, 32, err)) {
        std::fprintf(stderr, "prepare_write_all_layers failed: %s\n", err.c_str());
        std::exit(1);
    }
    for (int layer = 0; layer < 2; ++layer) {
        std::vector<uint8_t> tmp;
        for (int32_t b = 24; b < 32; ++b) {
            const int32_t lp = tier.l2_page_table(layer)[b];
            assert(lp >= 0);
            uint8_t* dst = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * kBlockBytes;
            make_plane_block(layer, b, tmp);
            std::memcpy(dst, tmp.data(), kBlockBytes);
        }
    }

    // 4. Verify all 32 blocks (0..31) on both layer 0 and layer 1 are 100% bit-exact after reload
    std::vector<int32_t> all_b(32);
    std::iota(all_b.begin(), all_b.end(), 0);
    std::vector<uint8_t> expected;
    for (int layer = 0; layer < 2; ++layer) {
        if (!tier.ensure_resident(layer, all_b.data(), (int) all_b.size(), err)) {
            std::fprintf(stderr, "ensure_resident k8v4 failed: %s\n", err.c_str());
            std::exit(1);
        }
        for (int32_t b = 0; b < 32; ++b) {
            const int32_t lp = tier.l2_page_table(layer)[b];
            assert(lp >= 0);
            const uint8_t* got = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * kBlockBytes;
            make_plane_block(layer, b, expected);
            assert(std::memcmp(got, expected.data(), kBlockBytes) == 0);
        }
    }

    // 5. Verify reset_layer(0) resets ONLY layer 0 while layer 1 remains intact and readable
    tier.reset_layer(0);
    assert(tier.l2_page_table(0)[0] == -1);
    assert(tier.l2_page_table(0)[16] == -1);
    if (!tier.ensure_resident(1, all_b.data(), (int) all_b.size(), err)) {
        std::fprintf(stderr, "ensure_resident layer 1 after reset_layer(0) failed: %s\n", err.c_str());
        std::exit(1);
    }
    for (int32_t b = 0; b < 32; ++b) {
        const int32_t lp = tier.l2_page_table(1)[b];
        assert(lp >= 0);
        const uint8_t* got = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * kBlockBytes;
        make_plane_block(1, b, expected);
        assert(std::memcmp(got, expected.data(), kBlockBytes) == 0);
    }

    const KvSsdStats st = tier.stats();
    assert(st.rmw_reads >= 2);
    std::printf("PASS: K8V4 64/64 blocks bit-exact across SoA->AoS planes, QD=32 eviction, partial-SP RMW (rmw=%llu) & isolated reset_layer\n\n",
                (unsigned long long) st.rmw_reads);
    tier.shutdown();
    std::filesystem::remove(path);
}

void test_auto_l2_sizing() {
    std::printf("=== [Suite 3] Deterministic --kv-cache-mb auto Sizing Across RAM & Context Regimes ===\n");
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MiB = 1ull << 20;
    const uint64_t moe_35b = uint64_t(19.92 * double(GiB));

    // 1. 32 GB host (24.5 GiB avail) + 35B MoE: small contexts never over-allocate L2
    assert(KvSsdTier::choose_auto_l2_mib(520 * MiB, uint64_t(24.5 * double(GiB)), moe_35b) == 576);
    assert(KvSsdTier::choose_auto_l2_mib(1040 * MiB, uint64_t(24.5 * double(GiB)), moe_35b) == 1088);
    // 2. 32 GB host (24.5 GiB avail) + 35B MoE + 1M K8V4 (8.12 GiB): clamps safely in 1.5-2.0 GiB sweet spot
    const uint64_t l2_32g_1m = KvSsdTier::choose_auto_l2_mib(uint64_t(8.12 * double(GiB)), uint64_t(24.5 * double(GiB)), moe_35b);
    assert(l2_32g_1m >= 1536 && l2_32g_1m <= 2048);
    // 3. Crowded 32 GB host (21.5 GiB avail) + 35B MoE: drops to compact 512 MiB so MoE arena never spills
    assert(KvSsdTier::choose_auto_l2_mib(uint64_t(8.12 * double(GiB)), uint64_t(21.5 * double(GiB)), moe_35b) == 512);
    // 4. Very tight RAM (3 GiB avail): clamps to 256 MiB floor
    assert(KvSsdTier::choose_auto_l2_mib(uint64_t(8.12 * double(GiB)), 3 * GiB, moe_35b) == 256);
    // 5. 64 GB host (54 GiB avail) + 35B MoE + 1M K8V4: scales up to 4096 MiB auto cap
    assert(KvSsdTier::choose_auto_l2_mib(uint64_t(8.12 * double(GiB)), 54 * GiB, moe_35b) == 4096);
    // 6. Unknown host RAM (0): safe 512 MiB fallback
    assert(KvSsdTier::choose_auto_l2_mib(uint64_t(8.12 * double(GiB)), 0, moe_35b) == 512);

    std::printf("PASS: choose_auto_l2_mib verified across 6 RAM/context regimes (32G/1M=%llu MiB, 64G/1M=4096 MiB)\n\n",
                (unsigned long long) l2_32g_1m);
}

void test_issue1_fault_safety_and_short_io(const std::string& dir) {
    std::printf("=== [Suite 4] Issue #1: Failed/Mixed Batch, Short/Zero-Byte I/O, CRC Rejection & Quarantine ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_issue1_faults.kv").string();
    std::filesystem::remove(path);

    struct FaultState {
        bool fail_first_write = false;
        bool short_next_write = false;
        bool short_next_read = false;
        bool zero_next_read = false;
        bool empty_wait = false;
        int comp_seen = 0;
    } fs;

    KvSsdConfig cfg;
    cfg.n_layers = 2;
    cfg.max_blocks_per_layer = 2048;
    cfg.block_bytes = 2304;
    cfg.pages_per_superpage = 16;             // 36,864 B
    cfg.l2_budget_bytes = 32ull * 36864ull;   // 32 slots
    cfg.ssd_path = path;
    cfg.verify_crc = true;
    cfg.fault_ctx = &fs;
    cfg.fault_on_completion = [](void* ctx, bool is_write, int /*layer*/, int32_t /*slot_id*/, uint32_t* bytes, bool* ok) {
        auto* s = static_cast<FaultState*>(ctx);
        ++s->comp_seen;
        if (is_write && s->fail_first_write) {
            s->fail_first_write = false;
            *ok = false;
            *bytes = 0;
        } else if (is_write && s->short_next_write) {
            s->short_next_write = false;
            *ok = true;
            *bytes = 4096;
        } else if (!is_write && s->short_next_read) {
            s->short_next_read = false;
            *ok = true;
            *bytes = 4096;
        } else if (!is_write && s->zero_next_read) {
            s->zero_next_read = false;
            *ok = true;
            *bytes = 0;
        }
    };
    cfg.fault_on_wait_empty = [](void* ctx) -> bool {
        return static_cast<FaultState*>(ctx)->empty_wait;
    };

    KvSsdTier tier;
    std::string err;
    assert(tier.init(cfg, err));

    // 1. Mixed completion batch: write 4 dirty SPs, inject failure on 1st write completion -> flush_dirty must fail,
    //    account for ALL 4 completions (no hang), and retain dirty on the failed SP so retry persists bit-exact data!
    std::vector<uint8_t> blk(cfg.block_bytes);
    for (int sp = 0; sp < 4; ++sp) {
        fill_pattern(blk, 0, sp * 16);
        assert(tier.write_block(0, sp * 16, blk.data(), err));
    }
    fs.fail_first_write = true;
    fs.comp_seen = 0;
    assert(!tier.flush_dirty(err));
    assert(fs.comp_seen == 4); // All 4 completions accounted for even though #1 failed!
    assert(!tier.is_quarantined());

    // 2. Short write completion (ok=true, bytes=4096 != 36864): must fail and keep dirty retained
    fs.short_next_write = true;
    assert(!tier.flush_dirty(err));
    assert(err.find("short write") != std::string::npos);

    // 3. Clear faults and retry flush_dirty: the previously-failed dirty SP must flush cleanly now
    assert(tier.flush_dirty(err));

    // Force SP 0..3 out of L2 by writing 32 other SPs on layer 1
    for (int sp = 0; sp < 32; ++sp) {
        fill_pattern(blk, 1, sp * 16);
        assert(tier.write_block(1, sp * 16, blk.data(), err));
    }
    assert(tier.l2_page_table(0)[0] == -1);

    // 4. Short read (ok=true, bytes=4096) and zero-byte EOF read (ok=true, bytes=0) must be rejected & stay unmapped
    const int32_t b0 = 0;
    fs.short_next_read = true;
    assert(!tier.ensure_resident(0, &b0, 1, err));
    assert(err.find("short read") != std::string::npos);
    assert(tier.l2_page_table(0)[0] == -1);

    fs.zero_next_read = true;
    assert(!tier.ensure_resident(0, &b0, 1, err));
    assert(err.find("short read") != std::string::npos);
    assert(tier.l2_page_table(0)[0] == -1);

    // Normal reload now succeeds and is 100% bit-exact (proving zero leaked pins / stuck inflight state)
    assert(tier.ensure_resident(0, &b0, 1, err));
    assert(tier.l2_page_table(0)[0] >= 0);
    {
        const int32_t lp = tier.l2_page_table(0)[0];
        const uint8_t* got = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * cfg.block_bytes;
        fill_pattern(blk, 0, 0);
        assert(std::memcmp(got, blk.data(), cfg.block_bytes) == 0);
    }

    // 5. CRC mismatch rejection: evict SP 0, corrupt 1 byte on disk, verify both ensure_resident and RMW write_block reject it!
    for (int sp = 32; sp < 64; ++sp) {
        fill_pattern(blk, 1, sp * 16);
        assert(tier.write_block(1, sp * 16, blk.data(), err));
    }
    assert(tier.l2_page_table(0)[0] == -1);
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        assert(f.is_open());
        char byte0 = 0;
        f.seekg(0);
        f.read(&byte0, 1);
        byte0 ^= 0x5A;
        f.seekp(0);
        f.write(&byte0, 1);
        f.flush();
    }
    assert(!tier.ensure_resident(0, &b0, 1, err));
    assert(err.find("CRC") != std::string::npos);
    assert(tier.l2_page_table(0)[0] == -1); // Corrupted page was NEVER published/consumed!

    // RMW write_block to sibling block 1 of corrupted SP 0 must also reject CRC mismatch
    fill_pattern(blk, 0, 1);
    assert(!tier.write_block(0, 1, blk.data(), err));
    assert(err.find("CRC") != std::string::npos);
    assert(tier.l2_page_table(0)[1] == -1);

    // 6. Reset after failure recovers cleanly; unrecoverable empty-wait drain quarantines tier!
    tier.reset_session();
    assert(!tier.is_quarantined());
    fill_pattern(blk, 0, 0);
    assert(tier.write_block(0, 0, blk.data(), err));
    assert(tier.flush_dirty(err));

    // Trigger unrecoverable drain failure during reset_session: submit async read, then inject empty wait
    for (int sp = 0; sp < 32; ++sp) {
        fill_pattern(blk, 1, sp * 16);
        assert(tier.write_block(1, sp * 16, blk.data(), err));
    }
    assert(tier.submit_prefetch(0, &b0, 1, err));
    fs.empty_wait = true;
    tier.reset_session();
    assert(tier.is_quarantined());
    assert(!tier.ensure_resident(0, &b0, 1, err));
    assert(err.find("quarantined") != std::string::npos);
    // Clear fault before shutdown so file closes cleanly
    fs.empty_wait = false;
    tier.shutdown();
    std::filesystem::remove(path);
    std::printf("PASS: Suite 4 (failed/mixed batch, short/zero I/O, CRC rejection, reset & quarantine)\n\n");
}

void test_issue2_transactional_prefetch_and_ownership(const std::string& dir) {
    std::printf("=== [Suite 5] Issue #2: Delayed Publish, Transactional Rollback, Overlapping Prefetch & Write-Pin Safety ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_issue2_tx.kv").string();
    std::filesystem::remove(path);

    struct FaultState {
        int fail_submit_on_call = 0;
        int submit_calls = 0;
        int fail_read_comp_on_call = 0;
        int read_comp_calls = 0;
    } fs;

    KvSsdConfig cfg;
    cfg.n_layers = 4;
    cfg.max_blocks_per_layer = 2048;
    cfg.block_bytes = 2304;
    cfg.pages_per_superpage = 16;
    cfg.l2_budget_bytes = 32ull * 36864ull; // Exactly 32 slots
    cfg.ssd_path = path;
    cfg.fault_ctx = &fs;
    cfg.fault_on_submit = [](void* ctx, bool is_write, int /*layer*/, int32_t /*sp_id*/) -> bool {
        auto* s = static_cast<FaultState*>(ctx);
        if (!is_write && s->fail_submit_on_call > 0) {
            ++s->submit_calls;
            if (s->submit_calls == s->fail_submit_on_call) return true;
        }
        return false;
    };
    cfg.fault_on_completion = [](void* ctx, bool is_write, int /*layer*/, int32_t /*slot_id*/, uint32_t* bytes, bool* ok) {
        auto* s = static_cast<FaultState*>(ctx);
        if (!is_write && s->fail_read_comp_on_call > 0) {
            ++s->read_comp_calls;
            if (s->read_comp_calls == s->fail_read_comp_on_call) {
                *ok = false;
                *bytes = 0;
            }
        }
    };

    KvSsdTier tier;
    std::string err;
    assert(tier.init(cfg, err));

    // Seed SP 0..39 on layer 0 (40 SPs > 32 L2 slots -> SP 0..7 evicted to NVMe)
    std::vector<uint8_t> blk(cfg.block_bytes);
    for (int sp = 0; sp < 40; ++sp) {
        fill_pattern(blk, 0, sp * 16);
        assert(tier.write_block(0, sp * 16, blk.data(), err));
    }
    assert(tier.flush_dirty(err));
    assert(tier.l2_page_table(0)[0] == -1);

    // 1. Delayed page-table publication: submit_prefetch must NOT publish page table until finish_prefetch completes!
    const int32_t b0 = 0;
    assert(tier.submit_prefetch(0, &b0, 1, err));
    assert(tier.l2_page_table(0)[0] == -1); // Not yet published!
    // Overlapping submit_prefetch for the same in-flight SP 0 must deduplicate without double-read or error
    const uint64_t reads_before = tier.stats().ssd_read_sp;
    assert(tier.submit_prefetch(0, &b0, 1, err));
    assert(tier.stats().ssd_read_sp == reads_before); // Deduplicated onto existing in-flight slot!
    assert(tier.finish_prefetch(0, err));
    assert(tier.l2_page_table(0)[0] >= 0);  // Published only after finish_prefetch!

    // 2. Partial submit_prefetch failure (injected submit error on 2nd of 3 cold SPs): must roll back 1st SP's transient_pin!
    //    Evict SP 0..7 again first
    for (int sp = 8; sp < 40; ++sp) {
        fill_pattern(blk, 0, sp * 16);
        assert(tier.write_block(0, sp * 16, blk.data(), err));
    }
    assert(tier.flush_dirty(err));
    const int32_t cold3[3] = {0, 16, 32};
    fs.fail_submit_on_call = 2;
    fs.submit_calls = 0;
    assert(!tier.submit_prefetch(0, cold3, 3, err));
    assert(tier.l2_page_table(0)[0] == -1);
    assert(tier.l2_page_table(0)[16] == -1);
    fs.fail_submit_on_call = 0;

    // 3. Partial finish_prefetch failure (1 of 3 reads fails): must drain ALL 3 and release ALL transient_pins!
    fs.fail_read_comp_on_call = 2;
    fs.read_comp_calls = 0;
    assert(tier.submit_prefetch(0, cold3, 3, err));
    assert(!tier.finish_prefetch(0, err));
    assert(fs.read_comp_calls == 3); // All 3 reads completed & accounted for
    fs.fail_read_comp_on_call = 0;

    // Verify ZERO leaked transient_pins: we can still pin 31 slots and acquire the 32nd!
    // Reload SP 8..39 (32 SPs) so all 32 slots are occupied by SP 8..39
    for (int sp = 8; sp < 40; ++sp) {
        const int32_t b = sp * 16;
        assert(tier.ensure_resident(0, &b, 1, err));
    }
    // Pin 31 slots (SP 9..39) -> only 1 slot (SP 8) remains free
    tier.pin_block_range(0, 9 * 16, 40 * 16, true);
    // 4. Pool exhaustion mid-batch in submit_prefetch (asks for 2 cold SPs when only 1 slot is free):
    //    must fail AND roll back the 1st SP's transient_pin so a 1-SP ensure_resident still succeeds!
    const int32_t cold2[2] = {0, 16};
    assert(!tier.submit_prefetch(0, cold2, 2, err));
    assert(tier.ensure_resident(0, &b0, 1, err)); // Succeeds ONLY if 0 transient_pins leaked!

    // 5. Transactional prepare_write_all_layers rollback on partial failure:
    //    Only 1 slot is unpinned; asking for 4 layers fails on layer 1 -> layer 0's pin MUST be rolled back!
    assert(!tier.prepare_write_all_layers(4, 16, 17, err));
    // Verify layer 0's pin was rolled back by loading another cold SP (32) into that sole unpinned slot:
    const int32_t b32 = 32;
    assert(tier.ensure_resident(0, &b32, 1, err)); // Succeeds ONLY if prepare_write_all_layers rolled back layer 0's pin!

    tier.pin_block_range(0, 9 * 16, 40 * 16, false);
    tier.shutdown();
    std::filesystem::remove(path);
    std::printf("PASS: Suite 5 (delayed publish, overlapping prefetch, submit/finish/write-pin transactional rollbacks)\n\n");
}

void test_review_regressions(const std::string& dir) {
    std::printf("=== [Suite 6] PR #6 Review Regressions: Write-Path CRC, Batch Quarantine, IOCP Shutdown & Epoch Reuse ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_review_reg.kv").string();
    std::filesystem::remove(path);

    // 1. P0 #1: Corrupted SSD data -> submit_prefetch -> write_block BEFORE finish_prefetch must reject CRC mismatch;
    //    Valid SSD data -> submit_prefetch -> write_block BEFORE finish_prefetch -> finish_prefetch must keep writer's update!
    {
        KvSsdConfig cfg;
        cfg.n_layers = 2;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;             // 36,864 B
        cfg.l2_budget_bytes = 32ull * 36864ull;   // 32 slots
        cfg.ssd_path = path;
        cfg.verify_crc = true;

        KvSsdTier tier;
        std::string err;
        assert(tier.init(cfg, err));

        std::vector<uint8_t> blk(cfg.block_bytes);
        // Write SP 0 (block 0) and SP 1 (block 16) on layer 0, flush, then evict both via layer 1
        fill_pattern(blk, 0, 0);
        assert(tier.write_block(0, 0, blk.data(), err));
        fill_pattern(blk, 0, 16);
        assert(tier.write_block(0, 16, blk.data(), err));
        assert(tier.flush_dirty(err));

        for (int sp = 0; sp < 32; ++sp) {
            fill_pattern(blk, 1, sp * 16);
            assert(tier.write_block(1, sp * 16, blk.data(), err));
        }
        assert(tier.l2_page_table(0)[0] == -1);
        assert(tier.l2_page_table(0)[16] == -1);

        // Corrupt 1 byte on disk for SP 0 (offset 0); leave SP 1 intact
        {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            assert(f.is_open());
            char byte0 = 0;
            f.seekg(0);
            f.read(&byte0, 1);
            byte0 ^= 0x3C;
            f.seekp(0);
            f.write(&byte0, 1);
            f.flush();
        }

        // 1a. Corrupted SP 0: submit_prefetch -> write_block(sibling block 1) BEFORE finish_prefetch must FAIL CRC and stay -1!
        const int32_t b0 = 0;
        assert(tier.submit_prefetch(0, &b0, 1, err));
        assert(tier.l2_page_table(0)[0] == -1);
        fill_pattern(blk, 0, 1);
        assert(!tier.write_block(0, 1, blk.data(), err));
        assert(err.find("CRC") != std::string::npos);
        assert(tier.l2_page_table(0)[0] == -1);
        assert(tier.l2_page_table(0)[1] == -1);
        // Subsequent finish_prefetch must also fail cleanly and leave SP 0 unmapped
        assert(!tier.finish_prefetch(0, err));
        assert(tier.l2_page_table(0)[0] == -1);
        assert(tier.l2_page_table(0)[1] == -1);

        // 1b. Valid SP 1: submit_prefetch -> write_block(sibling block 17) BEFORE finish_prefetch -> finish_prefetch
        //     must SUCCEED and NOT falsely invalidate the legitimate writer's modified page!
        const int32_t b16 = 16;
        assert(tier.submit_prefetch(0, &b16, 1, err));
        assert(tier.l2_page_table(0)[16] == -1);
        std::vector<uint8_t> mod_blk(cfg.block_bytes);
        fill_pattern(mod_blk, 0, 17 + 777);
        assert(tier.write_block(0, 17, mod_blk.data(), err));
        assert(tier.l2_page_table(0)[17] >= 0);
        assert(tier.finish_prefetch(0, err));
        assert(tier.l2_page_table(0)[17] >= 0);
        {
            const int32_t lp16 = tier.l2_page_table(0)[16];
            const int32_t lp17 = tier.l2_page_table(0)[17];
            const uint8_t* got16 = tier.l2_slot_ptr(lp16 / 16) + size_t(lp16 % 16) * cfg.block_bytes;
            const uint8_t* got17 = tier.l2_slot_ptr(lp17 / 16) + size_t(lp17 % 16) * cfg.block_bytes;
            fill_pattern(blk, 0, 16);
            assert(std::memcmp(got16, blk.data(), cfg.block_bytes) == 0);
            assert(std::memcmp(got17, mod_blk.data(), cfg.block_bytes) == 0);
        }
        tier.shutdown();
    }

    // 2. P0 #2: Mixed-batch quarantine prevents subsequent already-completed slot from being republished!
    {
        struct QState { bool empty_wait = false; } qs;
        KvSsdConfig cfg;
        cfg.n_layers = 2;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;
        cfg.l2_budget_bytes = 32ull * 36864ull;
        cfg.ssd_path = path;
        cfg.fault_ctx = &qs;
        cfg.fault_on_wait_empty = [](void* ctx) -> bool {
            return static_cast<QState*>(ctx)->empty_wait;
        };

        KvSsdTier tier;
        std::string err;
        assert(tier.init(cfg, err));

        std::vector<uint8_t> blk(cfg.block_bytes);
        for (int sp = 0; sp < 4; ++sp) {
            fill_pattern(blk, 0, sp * 16);
            assert(tier.write_block(0, sp * 16, blk.data(), err));
        }
        assert(tier.flush_dirty(err));
        // Evict SP 0..3 via layer 1
        for (int sp = 0; sp < 32; ++sp) {
            fill_pattern(blk, 1, sp * 16);
            assert(tier.write_block(1, sp * 16, blk.data(), err));
        }
        // Make SP 1 already resident in L2 (completed, inflight_read==false), while SP 0 stays cold on SSD
        const int32_t b16 = 16;
        assert(tier.ensure_resident(0, &b16, 1, err));
        assert(tier.l2_page_table(0)[0] == -1);
        assert(tier.l2_page_table(0)[16] >= 0);

        // Mixed batch: SP 0 (cold, inflight read -> triggers quarantine on wait) + SP 1 (already resident, inflight_read==false)
        const int32_t mixed[2] = {0, 16};
        assert(tier.submit_prefetch(0, mixed, 2, err));
        qs.empty_wait = true;
        assert(!tier.finish_prefetch(0, err));
        assert(tier.is_quarantined());
        // ALL page-table entries across all layers MUST remain -1 (SP 1 must NOT be republished after quarantine!)
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int32_t* pt = tier.l2_page_table(l);
            for (int64_t b = 0; b < cfg.max_blocks_per_layer; ++b) {
                assert(pt[b] == -1);
            }
        }
        // Keep qs.empty_wait = true during shutdown() to also verify DirectFile cancels & drains actual outstanding IOCP I/O!
        tier.shutdown();
    }

    // 3. P0 #3: DirectFile & quarantined KvSsdTier shutdown with ACTUAL outstanding IOCP requests (16 concurrent reads)
    {
        strata::platform::DirectFile df;
        std::string err;
        assert(df.open_rw(path, 64ull * 36864ull, err));
        const uint32_t sp_bytes = 36864;
        uint8_t* bufs = static_cast<uint8_t*>(strata::platform::DirectFile::alloc_aligned(16ull * sp_bytes));
        assert(bufs != nullptr);
        for (int i = 0; i < 16; ++i) {
            assert(df.submit(uint64_t(i) * sp_bytes, bufs + size_t(i) * sp_bytes, sp_bytes, uint64_t(i + 1), err));
        }
        // Immediately cancel and drain without calling wait()
        assert(df.cancel_and_drain(5000));
        assert(!df.has_unsettled_io());
        df.close();
        strata::platform::DirectFile::free_aligned(bufs);

        // Now test KvSsdTier quarantined shutdown with 16 actual outstanding async reads
        struct QState2 { bool empty_wait = false; } qs2;
        KvSsdConfig cfg;
        cfg.n_layers = 2;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;
        cfg.l2_budget_bytes = 32ull * 36864ull;
        cfg.ssd_path = path;
        cfg.fault_ctx = &qs2;
        cfg.fault_on_wait_empty = [](void* ctx) -> bool {
            return static_cast<QState2*>(ctx)->empty_wait;
        };
        KvSsdTier tier;
        assert(tier.init(cfg, err));
        int32_t cold16[16];
        for (int i = 0; i < 16; ++i) cold16[i] = i * 16;
        assert(tier.submit_prefetch(0, cold16, 16, err));
        qs2.empty_wait = true;
        tier.reset_session();
        assert(tier.is_quarantined());
        // Shut down directly while quarantined (do NOT clear empty_wait): must cancel & drain all 16 IOCP reads cleanly
        tier.shutdown();
    }

    // 4. P1: Failed read leaves slot invalidated (layer=-1) while pending entry still holds transient_pin:
    //    must NOT be reused by acquire_slot until finish_prefetch retires the old pending entry!
    {
        struct EState { bool fail_next_read = false; } es;
        KvSsdConfig cfg;
        cfg.n_layers = 3;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;
        cfg.l2_budget_bytes = 32ull * 36864ull; // Exactly 32 slots
        cfg.ssd_path = path;
        cfg.fault_ctx = &es;
        cfg.fault_on_completion = [](void* ctx, bool is_write, int /*layer*/, int32_t /*slot_id*/, uint32_t* bytes, bool* ok) {
            auto* s = static_cast<EState*>(ctx);
            if (!is_write && s->fail_next_read) {
                s->fail_next_read = false;
                *ok = false;
                *bytes = 0;
            }
        };

        KvSsdTier tier;
        std::string err;
        assert(tier.init(cfg, err));

        std::vector<uint8_t> blk(cfg.block_bytes);
        // Seed layer 0 SP 0 and layer 2 SP 0 on SSD
        fill_pattern(blk, 0, 0);
        assert(tier.write_block(0, 0, blk.data(), err));
        fill_pattern(blk, 2, 0);
        assert(tier.write_block(2, 0, blk.data(), err));
        assert(tier.flush_dirty(err));

        // Occupy 31 of 32 slots with layer 1 SP 1..31 and pin all 31 -> only 1 slot remains unpinned
        for (int sp = 1; sp <= 31; ++sp) {
            fill_pattern(blk, 1, sp * 16);
            assert(tier.write_block(1, sp * 16, blk.data(), err));
        }
        assert(tier.flush_dirty(err));
        tier.pin_block_range(1, 16, 32 * 16, true);
        // Ensure layer 0 SP 0 is evicted (not resident) by writing layer 1 SP 0 into the 32nd slot
        fill_pattern(blk, 1, 0);
        assert(tier.write_block(1, 0, blk.data(), err));
        assert(tier.flush_dirty(err));
        assert(tier.l2_page_table(0)[0] == -1);
        assert(tier.l2_page_table(2)[0] == -1);

        // Submit read for layer 0 SP 0 into the sole unpinned slot, with injected read completion failure
        const int32_t b0 = 0;
        es.fail_next_read = true;
        assert(tier.submit_prefetch(0, &b0, 1, err));
        // Let the real async read complete into IOCP so opportunistic poll_completions reaps it (setting layer=-1
        // while pend[0] still holds transient_pins=1!)
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        // Attempt to acquire that sole slot from layer 2 BEFORE finish_prefetch(0) cleans up pend[0]:
        // MUST fail with pool exhaustion rather than reusing a slot whose transient_pin is still owned by pend[0]!
        assert(!tier.ensure_resident(2, &b0, 1, err));
        assert(tier.l2_page_table(2)[0] == -1);

        // Now finish_prefetch(0) cleans up the failed read & retires its transient_pin
        assert(!tier.finish_prefetch(0, err));
        assert(tier.l2_page_table(0)[0] == -1);

        // Now that the old pending reference is retired, layer 2 can cleanly acquire the slot and load bit-exact data!
        assert(tier.ensure_resident(2, &b0, 1, err));
        assert(tier.l2_page_table(2)[0] >= 0);
        {
            const int32_t lp = tier.l2_page_table(2)[0];
            const uint8_t* got = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * cfg.block_bytes;
            fill_pattern(blk, 2, 0);
            assert(std::memcmp(got, blk.data(), cfg.block_bytes) == 0);
        }

        tier.pin_block_range(1, 16, 32 * 16, false);
        tier.shutdown();
    }

    std::filesystem::remove(path);
    std::printf("PASS: Suite 6 (write-path CRC, mixed-batch quarantine, IOCP cancel/drain shutdown & epoch pin safety)\n\n");
}

void test_second_review_regressions(const std::string& dir) {
    std::printf("=== [Suite 7] Second Review Regressions: DirectFile Wait Bounds, reset_layer Pin Leak & Unsettled Reopen ===\n");
    const std::string path = (std::filesystem::path(dir) / "test_review2_reg.kv").string();
    std::filesystem::remove(path);

    // 1. P0: DirectFile::wait mixed normal + immediate (past-EOF) + wake with small max=2 and canary bounds checks
    {
        strata::platform::DirectFile df;
        std::string err;
        const uint32_t page_sz = 4096;
        assert(df.open_rw(path, 16ull * page_sz, err)); // 64 KiB file
        uint8_t* bufs = static_cast<uint8_t*>(strata::platform::DirectFile::alloc_aligned(16ull * page_sz));
        assert(bufs != nullptr);
        std::memset(bufs, 0xAB, 16ull * page_sz);

        const strata::platform::Completion kCanary{0xDEADBEEF11223344ull, 0xCAFEBABEu, true};
        for (int round = 0; round < 10; ++round) {
            constexpr int kNormal = 8;
            constexpr int kEof = 8;
            // Interleave normal reads, past-EOF reads (immediate queue + wake packet), and explicit wakes
            for (int i = 0; i < kNormal; ++i) {
                assert(df.submit(uint64_t(i) * page_sz, bufs + size_t(i) * page_sz, page_sz, uint64_t(100 + i), err));
                assert(df.submit(uint64_t(16 + i) * page_sz, bufs + size_t(8 + i) * page_sz, page_sz, uint64_t(200 + i), err));
                if ((i % 2) == 0) df.wake();
            }
            // Let workers issue & queue both immediate and IOCP packets concurrently
            std::this_thread::sleep_for(std::chrono::milliseconds(5));

            int seen_normal[kNormal] = {};
            int seen_eof[kEof] = {};
            int total_seen = 0;
            int guard_iters = 0;
            while (total_seen < kNormal + kEof && ++guard_iters < 200) {
                strata::platform::Completion out[4] = {
                    strata::platform::Completion{}, strata::platform::Completion{}, kCanary, kCanary
                };
                const int got = df.wait(out, 2, 1000);
                assert(got >= 0 && got <= 2);
                // Canaries right past out[0..1] MUST NEVER be overwritten
                assert(out[2].tag == kCanary.tag && out[2].bytes == kCanary.bytes && out[2].ok == kCanary.ok);
                assert(out[3].tag == kCanary.tag && out[3].bytes == kCanary.bytes && out[3].ok == kCanary.ok);
                for (int i = 0; i < got; ++i) {
                    if (out[i].tag == strata::platform::DirectFile::WAKE_TAG) continue;
                    if (out[i].tag >= 100 && out[i].tag < 100 + kNormal) {
                        const int idx = int(out[i].tag - 100);
                        assert(out[i].ok && out[i].bytes == page_sz);
                        ++seen_normal[idx];
                        ++total_seen;
                    } else if (out[i].tag >= 200 && out[i].tag < 200 + kEof) {
                        const int idx = int(out[i].tag - 200);
                        assert(out[i].ok && out[i].bytes == 0);
                        ++seen_eof[idx];
                        ++total_seen;
                    } else {
                        assert(false && "unexpected completion tag");
                    }
                }
            }
            assert(total_seen == kNormal + kEof);
            for (int i = 0; i < kNormal; ++i) assert(seen_normal[i] == 1);
            for (int i = 0; i < kEof; ++i) assert(seen_eof[i] == 1);
        }
        // Drain any leftover wake packets before closing
        strata::platform::Completion drain_buf[16];
        while (df.wait(drain_buf, 16, 0) > 0) {}
        df.close();
        strata::platform::DirectFile::free_aligned(bufs);
    }

    // 2. P1: reset_layer after failed prefetch WITHOUT finish_prefetch must retire pins & recover full L2 capacity
    {
        struct FailState { bool fail_next_read = false; } fs;
        KvSsdConfig cfg;
        cfg.n_layers = 3;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;
        cfg.l2_budget_bytes = 32ull * 36864ull; // Exactly 32 slots
        cfg.ssd_path = path;
        cfg.fault_ctx = &fs;
        cfg.fault_on_completion = [](void* ctx, bool is_write, int /*layer*/, int32_t /*slot_id*/, uint32_t* bytes, bool* ok) {
            auto* s = static_cast<FailState*>(ctx);
            if (!is_write && s->fail_next_read) {
                s->fail_next_read = false;
                *ok = false;
                *bytes = 0;
            }
        };

        KvSsdTier tier;
        std::string err;
        assert(tier.init(cfg, err));

        std::vector<uint8_t> blk(cfg.block_bytes);
        fill_pattern(blk, 2, 0);
        assert(tier.write_block(2, 0, blk.data(), err));
        assert(tier.flush_dirty(err));

        // Repeat 6 times to prove ZERO cumulative transient_pin leakage across repeated failed-prefetch + reset_layer!
        for (int iter = 0; iter < 6; ++iter) {
            fill_pattern(blk, 0, 0);
            assert(tier.write_block(0, 0, blk.data(), err));
            assert(tier.flush_dirty(err));

            // Occupy and pin 31 of 32 slots on layer 1 (SP 1..31), plus evict layer 0 SP 0 & layer 2 SP 0 via layer 1 SP 0
            for (int sp = 1; sp <= 31; ++sp) {
                fill_pattern(blk, 1, sp * 16);
                assert(tier.write_block(1, sp * 16, blk.data(), err));
            }
            assert(tier.flush_dirty(err));
            tier.pin_block_range(1, 16, 32 * 16, true);
            fill_pattern(blk, 1, 0);
            assert(tier.write_block(1, 0, blk.data(), err));
            assert(tier.flush_dirty(err));
            assert(tier.l2_page_table(0)[0] == -1);
            assert(tier.l2_page_table(2)[0] == -1);

            // Submit prefetch on layer 0 -> inject read failure -> call reset_layer(0) WITHOUT finish_prefetch(0)
            const int32_t b0 = 0;
            fs.fail_next_read = true;
            assert(tier.submit_prefetch(0, &b0, 1, err));
            tier.reset_layer(0);
            assert(!tier.is_quarantined());

            // Full 32/32 L2 capacity MUST be recoverable: layer 2 SP 0 must fit into the sole unpinned 32nd slot!
            assert(tier.ensure_resident(2, &b0, 1, err));
            assert(tier.l2_page_table(2)[0] >= 0);
            {
                const int32_t lp = tier.l2_page_table(2)[0];
                const uint8_t* got = tier.l2_slot_ptr(lp / 16) + size_t(lp % 16) * cfg.block_bytes;
                fill_pattern(blk, 2, 0);
                assert(std::memcmp(got, blk.data(), cfg.block_bytes) == 0);
            }
            tier.pin_block_range(1, 16, 32 * 16, false);
        }
        tier.shutdown();
    }

    // 3. P1: Deterministic unsettled timeout path & terminal reopen rejection (DirectFile + KvSsdTier)
    {
        strata::platform::DirectFile df;
        std::string err;
        assert(df.open_rw(path, 16ull * 4096ull, err));
        uint8_t* buf = static_cast<uint8_t*>(strata::platform::DirectFile::alloc_aligned(4ull * 4096ull));
        assert(buf != nullptr);
        for (int i = 0; i < 4; ++i) {
            assert(df.submit(uint64_t(i) * 4096ull, buf + size_t(i) * 4096ull, 4096, uint64_t(i + 1), err));
        }
        df.set_test_force_cancel_timeout(true);
        assert(!df.cancel_and_drain(50));
        assert(df.has_unsettled_io());
        df.close();
        assert(df.has_unsettled_io());
        // Reopening a terminal unsettled DirectFile MUST be rejected for both open() and open_rw()
        assert(!df.open(path, err));
        assert(err.find("unsettled") != std::string::npos);
        assert(!df.open_rw(path, 16ull * 4096ull, err));
        assert(err.find("unsettled") != std::string::npos);
        strata::platform::DirectFile::free_aligned(buf);
    }

    {
        // Verify KvSsdTier::shutdown() retains l2_pool when cancel_and_drain reports unsettled I/O,
        // and subsequent init() on the same tier rejects reopening the unsettled DirectFile instance.
        static void* g_retained_pool = nullptr;
        static int g_pool_freed = 0;
        static int g_other_freed = 0;
        g_retained_pool = nullptr;
        g_pool_freed = 0;
        g_other_freed = 0;

        auto alloc_fn = [](size_t bytes) -> void* { return strata::platform::DirectFile::alloc_aligned(bytes); };
        auto free_fn = [](void* p) {
            if (p == g_retained_pool) { ++g_pool_freed; }
            else { ++g_other_freed; }
            strata::platform::DirectFile::free_aligned(p);
        };

        KvSsdConfig cfg;
        cfg.n_layers = 2;
        cfg.max_blocks_per_layer = 2048;
        cfg.block_bytes = 2304;
        cfg.pages_per_superpage = 16;
        cfg.l2_budget_bytes = 32ull * 36864ull;
        cfg.ssd_path = path;
        cfg.alloc_pinned = alloc_fn;
        cfg.free_pinned = free_fn;
        cfg.fault_on_cancel_timeout = [](void*) -> bool { return true; };

        KvSsdTier tier;
        std::string err;
        assert(tier.init(cfg, err));
        g_retained_pool = tier.l2_pool_base();
        assert(g_retained_pool != nullptr);
        tier.shutdown();
        // l2_pool MUST NOT have been freed when cancel_and_drain timed out, while page tables were freed!
        assert(g_pool_freed == 0);
        assert(g_other_freed == cfg.n_layers);

        // Re-initializing the same tier instance MUST fail cleanly instead of reusing unsettled DirectFile state
        assert(!tier.init(cfg, err));
        assert(err.find("unsettled") != std::string::npos);

        // Clean up the test's simulated-retained pool now that real OS I/O was already cancelled before simulation
        strata::platform::DirectFile::free_aligned(g_retained_pool);
        g_retained_pool = nullptr;
    }

    std::filesystem::remove(path);
    std::printf("PASS: Suite 7 (DirectFile wait bounds/canary, repeated reset_layer pin recovery & unsettled timeout/reopen)\n\n");
}

void bench_1m_qwen4_trace(const std::string& dir, uint32_t pages_per_sp, uint64_t l2_mib) {
    const std::string path = (std::filesystem::path(dir) / "qwen4_1m_q4.kv").string();
    KvSsdConfig cfg;
    cfg.n_layers = 10;                     // Qwen4-35B-A3B: 10 QSA layers
    cfg.max_blocks_per_layer = 262144;     // 1,048,576 tokens / 4 cells
    cfg.block_bytes = 2304;                // Q4_0
    cfg.pages_per_superpage = pages_per_sp;
    cfg.l2_budget_bytes = l2_mib << 20;
    cfg.ssd_path = path;

    KvSsdTier tier;
    std::string err;
    if (!tier.init(cfg, err)) {
        std::fprintf(stderr, "1M init failed: %s\n", err.c_str());
        std::exit(1);
    }

    const double full_gib = double(tier.backing_file_bytes()) / double(1ull << 30);
    std::printf("=== [Bench] Qwen4-35B-A3B 1M Q4_0 | M=%u (%u KiB/SP) | NVMe=%.2f GiB | L2 RAM=%llu MiB (%d SP slots) ===\n",
                pages_per_sp,
                tier.superpage_disk_bytes() / 1024u,
                full_gib,
                (unsigned long long) l2_mib,
                tier.num_l2_superpages());

    std::mt19937 rng(20261207);
    const int n_sp_layer = tier.superpages_per_layer();

    // Generate realistic sparse QSA top_k=2048 selections (clustered into superpages: ~24-40 unique SPs per layer)
    // Models Zipfian hot working set (~1200 SPs/layer, skewed heavier on layers 2-4 like MFlashKV paper) + 5% cold tail
    auto sample_step_blocks = [&](int layer, std::vector<int32_t>& prev_sps, std::vector<int32_t>& out_blocks) {
        out_blocks.clear();
        const int target_sps = 32; // ~32 unique superpages per QSA layer (512-1024 logical pages = 2048+ tokens)
        std::vector<int32_t> chosen;
        chosen.reserve(target_sps);
        // Sink (SP 0) + Local tail (last SP)
        chosen.push_back(0);
        chosen.push_back(n_sp_layer - 1);
        // 75% temporal reuse from previous step (paper reports ~67-95% step-to-step overlap)
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        for (int32_t sp : prev_sps) {
            if ((int) chosen.size() >= target_sps) break;
            if (sp != 0 && sp != n_sp_layer - 1 && u01(rng) < 0.78) chosen.push_back(sp);
        }
        // Fill remaining from hot Zipfian working set (92%) or cold 1M history (8%)
        const int hot_span = (layer >= 2 && layer <= 4) ? 1600 : 800;
        while ((int) chosen.size() < target_sps) {
            int32_t sp = (u01(rng) < 0.92)
                ? int32_t(1 + (rng() % hot_span))
                : int32_t(1 + (rng() % (n_sp_layer - 2)));
            chosen.push_back(sp);
        }
        prev_sps = chosen;
        for (int32_t sp : chosen) {
            out_blocks.push_back(sp * int32_t(pages_per_sp));
        }
    };

    // Prefill Tail Warm-up: seed hot set & pin Sink
    std::vector<std::vector<int32_t>> prev_sps(cfg.n_layers);
    std::vector<int32_t> blocks;
    for (int w = 0; w < 20; ++w) {
        for (int l = 0; l < cfg.n_layers; ++l) {
            sample_step_blocks(l, prev_sps[l], blocks);
            tier.warm_from_prefill(l, blocks.data(), (int) blocks.size(), err);
        }
    }
    for (int l = 0; l < cfg.n_layers; ++l) tier.pin_block_range(l, 0, int32_t(pages_per_sp), true);
    tier.reset_stats();

    // Replay 60 decode steps with Split Submit / Finish overlapped with simulated 3-layer GDN compute (1.5 ms)
    const int steps = 60;
    std::vector<double> step_exposed_us;
    step_exposed_us.reserve(steps);

    for (int s = 0; s < steps; ++s) {
        double exposed_us = 0.0;
        // Pre-submit layer 0
        std::vector<std::vector<int32_t>> step_plans(cfg.n_layers);
        for (int l = 0; l < cfg.n_layers; ++l) {
            sample_step_blocks(l, prev_sps[l], step_plans[l]);
        }
        const double ts0 = now_us();
        if (!tier.submit_prefetch(0, step_plans[0].data(), (int) step_plans[0].size(), err)) {
            std::fprintf(stderr, "submit failed: %s\n", err.c_str());
            std::exit(1);
        }
        exposed_us += (now_us() - ts0);

        for (int l = 0; l < cfg.n_layers; ++l) {
            // Simulate 3 GDN layers + MoE compute (~1.5 ms) running on GPU/CPU while NVMe fetches layer l
            const double busy_until = now_us() + 1500.0;
            while (now_us() < busy_until) { /* GPU/CPU compute window */ }

            // Measure ONLY the exposed stall when QSA layer l needs its KV blocks
            const double tf0 = now_us();
            if (!tier.finish_prefetch(l, err)) {
                std::fprintf(stderr, "finish failed: %s\n", err.c_str());
                std::exit(1);
            }
            exposed_us += (now_us() - tf0);

            // Immediately submit next QSA layer l+1 before entering the next 3 GDN layers
            if (l + 1 < cfg.n_layers) {
                const double tsub = now_us();
                if (!tier.submit_prefetch(l + 1, step_plans[l + 1].data(), (int) step_plans[l + 1].size(), err)) {
                    std::fprintf(stderr, "submit failed: %s\n", err.c_str());
                    std::exit(1);
                }
                exposed_us += (now_us() - tsub);
            }
        }
        step_exposed_us.push_back(exposed_us);
    }

    const KvSsdStats st = tier.stats();
    const uint64_t total_lookups = st.l2_hits + st.l2_misses;
    const double hit_rate = total_lookups ? (100.0 * double(st.l2_hits) / double(total_lookups)) : 0.0;
    double worst_layer_hr = 100.0;
    int worst_layer = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const uint64_t tot = st.layer_hits[l] + st.layer_misses[l];
        const double hr = tot ? (100.0 * double(st.layer_hits[l]) / double(tot)) : 100.0;
        if (hr < worst_layer_hr) { worst_layer_hr = hr; worst_layer = l; }
    }
    std::sort(step_exposed_us.begin(), step_exposed_us.end());
    const double p50_ms = step_exposed_us[steps / 2] / 1000.0;
    const double p99_ms = step_exposed_us[size_t(steps * 0.99)] / 1000.0;
    const double avg_reads_per_step = double(st.ssd_read_sp) / double(steps);
    const double ram_saved_gib = full_gib - double(l2_mib) / 1024.0;

    std::printf("  Global Exact-LRU Hit Rate : %.2f%% (Worst QSA Layer %d: %.2f%%)\n", hit_rate, worst_layer, worst_layer_hr);
    std::printf("  Avg NVMe Reads / Token    : %.1f superpages (%.2f MiB/tok)\n",
                avg_reads_per_step, avg_reads_per_step * double(tier.superpage_disk_bytes()) / (1024.0 * 1024.0));
    std::printf("  Exposed Stall / Token     : P50 = %.3f ms | P99 = %.3f ms (behind 3x GDN window)\n", p50_ms, p99_ms);
    std::printf("  Pinned RAM Saved          : %.2f GiB -> %.2f GiB (freed %.2f GiB = -%.1f%% for MoE Experts!)\n\n",
                full_gib, double(l2_mib) / 1024.0, ram_saved_gib, (ram_saved_gib / full_gib) * 100.0);

    tier.shutdown();
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    const char* env_dir = std::getenv("STRATA_KV_SSD_TEST_DIR");
    const std::filesystem::path dir_path = (env_dir != nullptr && env_dir[0] != '\0')
        ? std::filesystem::path(env_dir)
        : (std::filesystem::temp_directory_path() / "jimoto_mflashkv_test");
    std::filesystem::create_directories(dir_path);
    const std::string bench_dir = dir_path.string();

    test_bit_exact_and_lru(bench_dir);
    test_k8v4_planes_rmw_pinning_reset(bench_dir);
    test_auto_l2_sizing();
    test_issue1_fault_safety_and_short_io(bench_dir);
    test_issue2_transactional_prefetch_and_ownership(bench_dir);
    test_review_regressions(bench_dir);
    test_second_review_regressions(bench_dir);
    bench_1m_qwen4_trace(bench_dir, 16, 512);  // M=16 (36 KiB), 512 MiB L2
    bench_1m_qwen4_trace(bench_dir, 32, 512);  // M=32 (72 KiB), 512 MiB L2
    bench_1m_qwen4_trace(bench_dir, 16, 1024); // M=16 (36 KiB), 1024 MiB L2
    return 0;
}
