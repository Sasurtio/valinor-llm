#include "avalon-autopilot.h"
#include "ggml.h"
#include "gguf.h"
#include "speculative.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

static avalon_gpu_info make_gpu(int kfd_idx, int ord, uint32_t gfx, uint64_t total_mib, uint64_t used_mib) {
    avalon_gpu_info g;
    g.kfd_index          = kfd_idx;
    g.rocm_ordinal       = ord;
    g.drm_render_minor   = 128 + kfd_idx;
    g.gfx_target_version = gfx;
    g.arch               = avalon_classify_gfx_version(gfx);
    g.vram_total_mib     = total_mib;
    g.vram_used_mib      = used_mib;
    g.vram_free_mib      = total_mib > used_mib ? (total_mib - used_mib) : 0;
    g.render_accessible  = true;
    g.is_discrete        = total_mib >= 8192;
    g.is_free            = g.is_discrete && g.vram_free_mib >= 14336 &&
                           (g.vram_used_mib <= 3072 || g.vram_free_mib * 5 >= g.vram_total_mib * 4);
    return g;
}

static avalon_model_snapshot make_nemochonk(uint64_t exp_mib, uint64_t dense_mib, avalon_draft_kind draft = AVALON_DRAFT_NONE, uint64_t draft_mib = 0) {
    avalon_model_snapshot m;
    m.probed       = true;
    m.path         = "/models/NemoChonk-Nano.gguf";
    m.arch         = "nemochonk";
    m.block_count  = 40;
    m.expert_count = 512;
    m.split_count  = 1;
    m.expert_bytes = exp_mib * 1024ull * 1024ull;
    m.dense_bytes  = dense_mib * 1024ull * 1024ull;
    m.total_bytes  = m.expert_bytes + m.dense_bytes;
    m.draft_kind   = draft;
    m.draft_bytes  = draft_mib * 1024ull * 1024ull;
    if (draft != AVALON_DRAFT_NONE) {
        m.draft_path = "/models/draft.gguf";
        m.discovered_draft_vocab_path = "/models/nemochonk-en65k.bin";
    }
    return m;
}

static avalon_model_snapshot make_qwen38(uint64_t exp_mib, uint64_t dense_mib, avalon_draft_kind draft = AVALON_DRAFT_NONE, uint64_t draft_mib = 0) {
    avalon_model_snapshot m;
    m.probed       = true;
    m.path         = "/models/Qwen3.8-Flash-Next-00001-of-00033.gguf";
    m.arch         = "qwen4exp";
    m.block_count  = 48;
    m.expert_count = 512;
    m.split_count  = 33;
    m.expert_bytes = exp_mib * 1024ull * 1024ull;
    m.dense_bytes  = dense_mib * 1024ull * 1024ull;
    m.total_bytes  = m.expert_bytes + m.dense_bytes;
    m.draft_kind   = draft;
    m.draft_bytes  = draft_mib * 1024ull * 1024ull;
    if (draft != AVALON_DRAFT_NONE) {
        m.draft_path = "/models/dflash2.gguf";
    }
    return m;
}

static std::string find_env(const avalon_plan & plan, const std::string & key) {
    for (const auto & kv : plan.env_vars) {
        if (kv.first == key) {
            return kv.second;
        }
    }
    return "";
}

static void test_single_7900xt_64gb_nemochonk_iq3() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 60 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 512));

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(32928, 4433, AVALON_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(!plan.use_tp);
    CHECK(!plan.partial_arena_expected);
    CHECK(plan.host_tier_desc == "PIN_ALL");
    CHECK(plan.arena_margin_mib == 4096);
    CHECK(plan.cache_ram_mib == 4096);
    CHECK(plan.n_ctx == 262144);
    CHECK(plan.n_batch == 2048);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.cache_reserve_mib == 768);
    CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    CHECK(plan.spec_n_max == 7);
    CHECK(plan.spec_vocab_path == "/models/nemochonk-en65k.bin");
    CHECK(find_env(plan, "LLAMA_TP").empty());
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "4096");
}

static void test_dual_7900xt_128gb_qwen38_dflash2() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 120 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_qwen38(81000, 5500, AVALON_DRAFT_DFLASH2, 1100), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.device_name == "ROCm0");
    CHECK(avalon_format_plan_summary(plan, false).find("gfx1100,") != std::string::npos);
    CHECK(!plan.set_hip_visible);
    CHECK(plan.tp_expert_pct0 >= 45 && plan.tp_expert_pct0 <= 49);
    CHECK(!plan.partial_arena_expected);
    CHECK(plan.arena_margin_mib == 10240);
    CHECK(plan.cache_ram_mib == 10240);
    CHECK(plan.n_ctx == 262144);
    CHECK(plan.n_batch == 32768);
    CHECK(plan.n_ubatch == 32768);
    CHECK(plan.moe_tail_skip == 5);
    CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    CHECK(plan.spec_n_max == 6);
    CHECK(find_env(plan, "LLAMA_TP") == "1");
    CHECK(find_env(plan, "GGML_TP_FP16") == "1");
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "5");
    CHECK(find_env(plan, "GPU_MAX_HW_QUEUES") == "3");
    CHECK(find_env(plan, "LLAMA_DFLASH_NT") == "1");
}

static void test_dual_7900xtx_64gb_nemochonk_mxfp4() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 46927; // matches user report (~42,831 MiB room after 4096 margin)
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(45864, 4500), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.device_name == "ROCm0");
    CHECK(avalon_format_plan_summary(plan, false).find("gfx1100,") != std::string::npos);
    CHECK(plan.partial_arena_expected);
    CHECK(plan.host_tier_desc == "PARTIAL_ARENA");
    CHECK(plan.cache_ram_mib == 0); // must not compete with partial arena
    CHECK(!plan.warnings.empty());
    CHECK(plan.tp_expert_pct0 == 50); // symmetric cards, no drafter
    CHECK(plan.n_batch == 2048);
    CHECK(plan.add_cpu_moe);
}

static void test_mixed_7900xt_and_7900xtx_auto_reorder() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    // Slot 0 = 7900 XT (20 GiB), Slot 1 = 7900 XTX (24 GiB)
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(32928, 4433, AVALON_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    // Auto-orders XTX (kfd 1) to rank 0 and XT (kfd 0) to rank 1
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "1,0");
    CHECK(find_env(plan, "HIP_VISIBLE_DEVICES") == "1,0");
    CHECK(plan.tp_expert_pct0 >= 52 && plan.tp_expert_pct0 <= 57);
}

static void test_mixed_7900xt_and_7900xtx_user_pinned_order() {
    avalon_hw_snapshot hw;
    hw.probed               = true;
    hw.hip_visible_explicit = true; // user explicitly set HIP_VISIBLE_DEVICES=0,1
    hw.ram_total_mib        = 128 * 1024;
    hw.ram_avail_mib        = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(32928, 4433, AVALON_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(!plan.set_hip_visible); // never overrides user's HIP_VISIBLE_DEVICES
    // Rank 0 is the smaller 20 GiB XT with draft -> smaller expert share (~40-45%)
    CHECK(plan.tp_expert_pct0 >= 39 && plan.tp_expert_pct0 <= 45);
}

static void test_busy_second_gpu_falls_back_single() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 512));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 20000)); // only ~4.5 GiB free

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(32928, 4433), ov);

    CHECK(plan.active);
    CHECK(!plan.use_tp);
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "0");
    CHECK(!plan.warnings.empty());
}

static void test_igpu_filtered_out_with_dual_dgpus() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110002, 2048, 256));   // Ryzen iGPU (2 GiB)
    hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));  // 7900 XT
    hw.gpus.push_back(make_gpu(2, 2, 110000, 20464, 128));  // 7900 XT

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_qwen38(81000, 5500), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "1,2");
    CHECK(plan.device_name == "ROCm0");
}

static void test_dual_rdna2_safe_guards() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 60 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 100300, 16368, 256)); // RX 6800 XT (gfx1030)
    hw.gpus.push_back(make_gpu(1, 1, 100300, 16368, 256)); // RX 6800 XT (gfx1030)

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_qwen38(40000, 4000), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.n_ctx == 131072); // scaled for 16 GiB cards
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty()); // never forced to 3 on RDNA2
}

static void test_non_avalon_arch_untouched() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    avalon_model_snapshot m;
    m.probed = true;
    m.arch   = "llama";
    m.total_bytes = 40ull * 1024ull * 1024ull * 1024ull;

    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, m, ov);

    CHECK(!plan.active);
    CHECK(plan.env_vars.empty());
}

static void test_borderline_64gb_margin_nudge() {
    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 50 * 1024; // 51200 MiB
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    // Experts = 47500 MiB: exceeds 51200-4096 (47104) but fits 51200-3072 (48128)
    avalon_user_overrides ov;
    const auto plan = avalon_compute_plan(hw, make_nemochonk(47500, 4400), ov);

    CHECK(plan.active);
    CHECK(plan.arena_margin_mib == 3072);
    CHECK(!plan.partial_arena_expected);
    CHECK(plan.host_tier_desc == "PIN_ALL");
    CHECK(plan.cache_ram_mib == 0);
}

static void test_overrides_and_apply_params_sentinels() {
    // Verify argv override parsing
    const char * raw_argv[] = {
        "llama-server",
        "-m", "/tmp/model.gguf",
        "-md", "/tmp/draft.gguf",
        "-b", "512",
        "-c", "65536",
        "--cache-ram", "2048",
        "-sm", "layer"
    };
    const int argc = (int) (sizeof(raw_argv) / sizeof(raw_argv[0]));
    std::vector<char *> argv(argc);
    for (int i = 0; i < argc; ++i) {
        argv[i] = const_cast<char *>(raw_argv[i]);
    }
    const avalon_user_overrides ov = avalon_parse_overrides(argc, argv.data());
    CHECK(!ov.auto_disabled);
    CHECK(ov.model_path == "/tmp/model.gguf");
    CHECK(ov.draft_path == "/tmp/draft.gguf");
    CHECK(ov.batch_explicit);
    CHECK(ov.ctx_explicit && ov.ctx_value == 65536);
    CHECK(ov.cache_ram_explicit);
    CHECK(ov.split_mode_explicit);
    CHECK(!ov.ubatch_explicit);

    avalon_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 120 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    const auto plan = avalon_compute_plan(hw, make_nemochonk(32928, 4433, AVALON_DRAFT_DFLASH2, 737), ov);
    CHECK(plan.active);
    CHECK(!plan.use_tp); // -sm layer blocked TP=2

    // Simulate common_params after common_params_parse() (padded tensor_buft_overrides with null sentinels)
    common_params params;
    params.n_batch                        = 512;
    params.n_ctx                          = 65536;
    params.cache_ram_mib                  = 2048;
    params.speculative.draft.mparams.path = "/tmp/draft.gguf";
    params.tensor_buft_overrides.assign(8, { nullptr, nullptr });

    avalon_autopilot_apply_params(plan, params, ov);

    // Explicit user values preserved
    CHECK(params.n_batch == 512);
    CHECK(params.n_ctx == 65536);
    CHECK(params.cache_ram_mib == 2048);

    // Unset values filled in
    CHECK(params.n_ubatch == 2048);
    CHECK(params.n_gpu_layers == 99);
    CHECK(params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED);
    CHECK(params.cache_type_k == GGML_TYPE_Q8_0);
    CHECK(params.cache_type_v == GGML_TYPE_Q4_0);
    CHECK(params.n_parallel == 1);

    // tensor_buft_overrides has -cmoe inserted BEFORE trailing null terminator
    CHECK(params.tensor_buft_overrides.size() >= 2);
    CHECK(params.tensor_buft_overrides[0].pattern != nullptr);
    CHECK(params.tensor_buft_overrides.back().pattern == nullptr);

    // Draft speculative type & draft cpu-moe sentinel set properly
    CHECK(!params.speculative.types.empty());
    CHECK(params.speculative.types[0] == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    CHECK(params.speculative.draft.n_max == 7);
    CHECK(params.speculative.draft.tensor_buft_overrides.size() == 2);
    CHECK(params.speculative.draft.tensor_buft_overrides[0].pattern != nullptr);
    CHECK(params.speculative.draft.tensor_buft_overrides.back().pattern == nullptr);

    // --avalon-auto=off disables autopilot completely
    const char * off_argv[] = { "llama-server", "--avalon-auto=off", "-m", "/tmp/model.gguf" };
    std::vector<char *> off_v(4);
    for (int i = 0; i < 4; ++i) off_v[i] = const_cast<char *>(off_argv[i]);
    const auto ov_off = avalon_parse_overrides(4, off_v.data());
    CHECK(ov_off.auto_disabled);
    const auto plan_off = avalon_compute_plan(hw, make_nemochonk(32928, 4433), ov_off);
    CHECK(!plan_off.active);
    CHECK(plan_off.env_vars.empty());
}

static void write_synthetic_gguf(
        const std::string & path,
        const std::string & arch,
        uint32_t block_count,
        uint32_t expert_count,
        uint16_t split_count,
        int      extra_flag, // 0=none, 1=dflash_noncausal, 2=dflash_causal, 3=mtp
        const std::vector<std::pair<std::string, int64_t>> & tensors) {
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    if (block_count > 0) {
        gguf_set_val_u32(ctx, (arch + ".block_count").c_str(), block_count);
    }
    if (expert_count > 0) {
        gguf_set_val_u32(ctx, (arch + ".expert_count").c_str(), expert_count);
    }
    if (split_count > 1) {
        gguf_set_val_u16(ctx, "split.count", split_count);
    }
    if (extra_flag == 1) {
        gguf_set_val_bool(ctx, "dflash.attention.causal", false);
    } else if (extra_flag == 2) {
        gguf_set_val_bool(ctx, "dflash.attention.causal", true);
    } else if (extra_flag == 3) {
        gguf_set_val_u32(ctx, (arch + ".nextn_predict_layers").c_str(), 1);
    }

    ggml_init_params gparams = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * gctx = ggml_init(gparams);
    for (const auto & td : tensors) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, td.second);
        ggml_set_name(t, td.first.c_str());
        gguf_add_tensor(ctx, t);
    }
    CHECK(gguf_write_to_file(ctx, path.c_str(), /*only_meta=*/true));
    ggml_free(gctx);
    gguf_free(ctx);
}

static void write_strp_ranking(const std::string & path, uint32_t n_layers, uint32_t n_experts) {
    std::FILE * f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (!f) return;
    const char magic[4] = { 'S', 'T', 'R', 'P' };
    const uint32_t hdr[5] = { 2, n_layers, n_experts, 0, 0 };
    std::fwrite(magic, 1, 4, f);
    std::fwrite(hdr, 4, 5, f);
    std::fclose(f);
}

static void test_gguf_probe_and_companion_discovery() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "avalon_autopilot_test_dir";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    const std::string s1 = (tmp / "NemoChonk-Nano-MXFP4-00001-of-00002.gguf").string();
    const std::string s2 = (tmp / "NemoChonk-Nano-MXFP4-00002-of-00002.gguf").string();
    const std::string d_dflash  = (tmp / "draft-dflash.gguf").string();
    const std::string d_dspine  = (tmp / "draft-dspine.gguf").string();
    const std::string d_dspine2 = (tmp / "draft-dspine2.gguf").string();
    const std::string d_mtp     = (tmp / "draft-mtp.gguf").string();
    const std::string ranking   = (tmp / "moe-cache-ranking-mxfp4.bin").string();
    const std::string vocab     = (tmp / "nemochonk-en65k.bin").string();

    // Shard 1: 1000 F32 dense + 2000 F32 expert; Shard 2: 3000 F32 expert -> dense=4000B, expert=20000B
    write_synthetic_gguf(s1, "nemochonk", 40, 512, 2, 0, {
        { "blk.0.attn_q.weight", 1000 },
        { "blk.1.ffn_up_exps.weight", 2000 },
    });
    write_synthetic_gguf(s2, "nemochonk", 40, 512, 2, 0, {
        { "blk.2.ffn_down_exps.weight", 3000 },
    });
    write_synthetic_gguf(d_dflash,  "dflash",    5, 0,   1, 1, {});
    write_synthetic_gguf(d_dspine,  "dflash",    5, 0,   1, 2, {});
    write_synthetic_gguf(d_dspine2, "dspine2",   5, 0,   1, 0, {});
    write_synthetic_gguf(d_mtp,     "nemochonk", 41, 512, 1, 3, {});
    write_strp_ranking(ranking, 28, 512);
    {
        std::FILE * vf = std::fopen(vocab.c_str(), "wb");
        CHECK(vf != nullptr);
        if (vf) {
            uint32_t tok = 42;
            std::fwrite(&tok, 4, 1, vf);
            std::fclose(vf);
        }
    }

    const auto m_df = avalon_probe_model(s1, d_dflash);
    CHECK(m_df.probed);
    CHECK(m_df.arch == "nemochonk");
    CHECK(m_df.block_count == 40);
    CHECK(m_df.expert_count == 512);
    CHECK(m_df.split_count == 2);
    CHECK(m_df.dense_bytes == 4000);
    CHECK(m_df.expert_bytes == 20000);
    CHECK(m_df.draft_kind == AVALON_DRAFT_DFLASH2);
    CHECK(m_df.discovered_ranking_path == ranking);
    CHECK(m_df.discovered_draft_vocab_path == vocab);

    CHECK(avalon_probe_model(s1, d_dspine).draft_kind  == AVALON_DRAFT_DSPINE);
    CHECK(avalon_probe_model(s1, d_dspine2).draft_kind == AVALON_DRAFT_DSPINE2);
    CHECK(avalon_probe_model(s1, d_mtp).draft_kind     == AVALON_DRAFT_MTP);

    // Ranking files that include the MTP layer (block_count + 1) must be accepted
    write_strp_ranking(ranking, 41, 512);
    CHECK(avalon_probe_model(s1, "").discovered_ranking_path == ranking);

    // Mismatched expert count in ranking file must be rejected
    write_strp_ranking(ranking, 28, 256);
    CHECK(avalon_probe_model(s1, "").discovered_ranking_path.empty());

    fs::remove_all(tmp, ec);
}

} // namespace

int main() {
    test_single_7900xt_64gb_nemochonk_iq3();
    test_dual_7900xt_128gb_qwen38_dflash2();
    test_dual_7900xtx_64gb_nemochonk_mxfp4();
    test_mixed_7900xt_and_7900xtx_auto_reorder();
    test_mixed_7900xt_and_7900xtx_user_pinned_order();
    test_busy_second_gpu_falls_back_single();
    test_igpu_filtered_out_with_dual_dgpus();
    test_dual_rdna2_safe_guards();
    test_non_avalon_arch_untouched();
    test_borderline_64gb_margin_nudge();
    test_overrides_and_apply_params_sentinels();
    test_gguf_probe_and_companion_discovery();

    if (g_failed != 0) {
        std::fprintf(stderr, "test-avalon-autopilot: %d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test-avalon-autopilot: all checks PASSED\n");
    return 0;
}
