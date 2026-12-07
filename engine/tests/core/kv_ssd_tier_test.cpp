// tests/core/kv_ssd_tier_test.cpp - Unit tests + real-NVMe 1M-context Qwen4-35B-A3B benchmark for KvSsdTier.
#include "strata/core/kv_ssd_tier.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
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
    const std::string path = dir + "\\test_correctness.kv";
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

void bench_1m_qwen4_trace(const std::string& dir, uint32_t pages_per_sp, uint64_t l2_mib) {
    const std::string path = dir + "\\qwen4_1m_q4.kv";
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
    const std::string bench_dir = R"(C:\MflashKV\tmp_kv_bench)";
    std::filesystem::create_directories(bench_dir);

    test_bit_exact_and_lru(bench_dir);
    bench_1m_qwen4_trace(bench_dir, 16, 512);  // M=16 (36 KiB), 512 MiB L2
    bench_1m_qwen4_trace(bench_dir, 32, 512);  // M=32 (72 KiB), 512 MiB L2
    bench_1m_qwen4_trace(bench_dir, 16, 1024); // M=16 (36 KiB), 1024 MiB L2
    return 0;
}
