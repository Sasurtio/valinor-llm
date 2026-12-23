#include "valinor-autopilot.h"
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

static valinor_gpu_info make_gpu(int kfd_idx, int ord, uint32_t gfx, uint64_t total_mib, uint64_t used_mib) {
    valinor_gpu_info g;
    g.kfd_index          = kfd_idx;
    g.rocm_ordinal       = ord;
    g.drm_render_minor   = 128 + kfd_idx;
    g.gfx_target_version = gfx;
    g.arch               = valinor_classify_gfx_version(gfx);
    g.vram_total_mib     = total_mib;
    g.vram_used_mib      = used_mib;
    g.vram_free_mib      = total_mib > used_mib ? (total_mib - used_mib) : 0;
    g.render_accessible  = true;
    g.is_unified         = (gfx >= 110500 && gfx < 110600);
    g.is_discrete        = !g.is_unified && total_mib >= 7168;
    g.is_free            = valinor_gpu_is_free_for_plan(g);
    return g;
}

static valinor_model_snapshot make_nemochonk(uint64_t exp_mib, uint64_t dense_mib, valinor_draft_kind draft = VALINOR_DRAFT_NONE, uint64_t draft_mib = 0) {
    valinor_model_snapshot m;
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
    if (draft != VALINOR_DRAFT_NONE) {
        m.draft_path = "/models/draft.gguf";
        m.discovered_draft_vocab_path = "/models/nemochonk-en65k.bin";
    }
    return m;
}

static valinor_model_snapshot make_qwen38(uint64_t exp_mib, uint64_t dense_mib, valinor_draft_kind draft = VALINOR_DRAFT_NONE, uint64_t draft_mib = 0, uint64_t ple_mib = 0) {
    valinor_model_snapshot m;
    m.probed       = true;
    m.path         = "/models/Qwen3.8-Flash-Next-00001-of-00033.gguf";
    m.arch         = "qwen4exp";
    m.block_count  = 48;
    m.expert_count = 512;
    m.split_count  = 33;
    m.expert_bytes = exp_mib * 1024ull * 1024ull;
    m.ple_bytes    = ple_mib * 1024ull * 1024ull;
    m.dense_bytes  = dense_mib * 1024ull * 1024ull;
    m.total_bytes  = m.expert_bytes + m.ple_bytes + m.dense_bytes;
    m.draft_kind   = draft;
    m.draft_bytes  = draft_mib * 1024ull * 1024ull;
    if (draft != VALINOR_DRAFT_NONE) {
        m.draft_path = "/models/dflash2.gguf";
    }
    return m;
}

static valinor_model_snapshot make_cascade3(uint64_t exp_mib = 15758, uint64_t dense_mib = 2257) {
    valinor_model_snapshot m;
    m.probed       = true;
    m.path         = "/models/Nemotron-Labs-Cascade-3-30B-A3B-IQ4_NL_M.gguf";
    m.arch         = "nemotron_h_moe";
    m.block_count  = 52;
    m.expert_count = 128;
    m.split_count  = 1;
    m.expert_bytes = exp_mib * 1024ull * 1024ull;
    m.dense_bytes  = dense_mib * 1024ull * 1024ull;
    m.total_bytes  = m.expert_bytes + m.dense_bytes;
    return m;
}

static std::string find_env(const valinor_plan & plan, const std::string & key) {
    for (const auto & kv : plan.env_vars) {
        if (kv.first == key) {
            return kv.second;
        }
    }
    return "";
}

static void test_single_7900xt_64gb_nemochonk_iq3() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 60 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 512));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(!plan.use_tp);
    CHECK(!plan.partial_arena_expected);
    CHECK(plan.host_tier_desc == "PIN_ALL");
    CHECK(plan.arena_margin_mib == 5120); // 8.5% of 60 GiB rounded down to 512 MiB
    CHECK(plan.cache_ram_mib == 8192);    // smooth 45% of excess headroom above 4 GiB
    CHECK(plan.n_ctx == 262144);
    CHECK(plan.n_batch == 16384);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.cache_reserve_mib == 1024);
    CHECK(plan.oom_spare_mib == 512);
    CHECK(find_env(plan, "GGML_CUDA_MOE_CACHE_RESERVE_MB") == "1024");
    CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
    CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    CHECK(plan.spec_n_max == 7);
    CHECK(plan.spec_vocab_path == "/models/nemochonk-en65k.bin");
    CHECK(find_env(plan, "LLAMA_TP").empty());
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "5120");
}

static void test_dual_7900xt_128gb_qwen38_dflash2() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 120 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500, VALINOR_DRAFT_DFLASH2, 1100), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.device_name == "ROCm0");
    CHECK(valinor_format_plan_summary(plan, false).find("gfx1100,") != std::string::npos);
    CHECK(!plan.set_hip_visible);
    CHECK(plan.tp_expert_pct0 >= 45 && plan.tp_expert_pct0 <= 49);
    CHECK(!plan.partial_arena_expected);
    CHECK(plan.arena_margin_mib == 10240);
    CHECK(plan.cache_ram_mib == 12288); // smooth 45% of ~27.6 GiB excess headroom
    CHECK(plan.n_ctx == 262144);
    CHECK(plan.n_batch == 32768);
    CHECK(plan.cache_reserve_mib == 1024);
    CHECK(plan.oom_spare_mib == 512);
    CHECK(find_env(plan, "GGML_CUDA_MOE_CACHE_RESERVE_MB") == "1024");
    CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
    CHECK(plan.n_ubatch == 32768);
    CHECK(plan.moe_tail_skip == 5);
    CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    CHECK(plan.spec_n_max == 6);
    CHECK(find_env(plan, "LLAMA_TP") == "1");
    CHECK(find_env(plan, "GGML_TP_FP16") == "1");
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
    CHECK(find_env(plan, "LLAMA_DFLASH_NT") == "1");
}

static void test_dual_7900xtx_64gb_nemochonk_mxfp4() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 46927; // matches user report (~42,831 MiB room after 4096 margin)
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(45864, 4500), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.add_cpu_moe);
    CHECK(plan.device_name == "ROCm0");
    CHECK(valinor_format_plan_summary(plan, false).find("gfx1100,") != std::string::npos);
    CHECK(plan.partial_arena_expected);
    CHECK(plan.host_tier_desc == "PARTIAL_ARENA");
    CHECK(plan.cache_ram_mib == 0); // must not compete with partial arena
    CHECK(!plan.warnings.empty());
    CHECK(plan.tp_expert_pct0 == 50); // symmetric cards, no drafter
    CHECK(plan.n_batch == 2048);
    CHECK(plan.add_cpu_moe);
}

static void test_mixed_7900xt_and_7900xtx_auto_reorder() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    // Slot 0 = 7900 XT (20 GiB), Slot 1 = 7900 XTX (24 GiB)
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    // Auto-orders XTX (kfd 1) to rank 0 and XT (kfd 0) to rank 1
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "1,0");
    CHECK(find_env(plan, "HIP_VISIBLE_DEVICES") == "1,0");
    CHECK(plan.tp_expert_pct0 >= 52 && plan.tp_expert_pct0 <= 57);
}

static void test_mixed_7900xt_and_7900xtx_user_pinned_order() {
    valinor_hw_snapshot hw;
    hw.probed               = true;
    hw.hip_visible_explicit = true; // user explicitly set HIP_VISIBLE_DEVICES=0,1
    hw.ram_total_mib        = 128 * 1024;
    hw.ram_avail_mib        = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(!plan.set_hip_visible); // never overrides user's HIP_VISIBLE_DEVICES
    // Rank 0 is the smaller 20 GiB XT with draft -> smaller expert share (~40-45%)
    CHECK(plan.tp_expert_pct0 >= 39 && plan.tp_expert_pct0 <= 45);
}

static void test_busy_second_gpu_falls_back_single() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 512));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 20000)); // only ~4.5 GiB free

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433), ov);

    CHECK(plan.active);
    CHECK(!plan.use_tp);
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "0");
    CHECK(!plan.warnings.empty());
}

static void test_igpu_filtered_out_with_dual_dgpus() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110002, 2048, 256));   // Ryzen iGPU (2 GiB)
    hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));  // 7900 XT
    hw.gpus.push_back(make_gpu(2, 2, 110000, 20464, 128));  // 7900 XT

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "1,2");
    CHECK(plan.device_name == "ROCm0");
}

static void test_dual_rdna2_safe_guards() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 60 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 100300, 16368, 256)); // RX 6800 XT (gfx1030)
    hw.gpus.push_back(make_gpu(1, 1, 100300, 16368, 256)); // RX 6800 XT (gfx1030)

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_qwen38(40000, 4000), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.n_ctx == 131072); // scaled for 16 GiB cards
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty()); // never forced to 3 on RDNA2
}

static void test_non_valinor_arch_untouched() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    valinor_model_snapshot m;
    m.probed = true;
    m.arch   = "llama";
    m.total_bytes = 40ull * 1024ull * 1024ull * 1024ull;

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, m, ov);

    CHECK(!plan.active);
    CHECK(plan.env_vars.empty());
}

static void test_borderline_64gb_margin_nudge() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 50 * 1024; // 51200 MiB
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    // Experts = 47500 MiB: exceeds 51200-4096 (47104) but fits 51200-3072 (48128)
    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(47500, 4400), ov);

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
    const valinor_user_overrides ov = valinor_parse_overrides(argc, argv.data());
    CHECK(!ov.auto_disabled);
    CHECK(ov.model_path == "/tmp/model.gguf");
    CHECK(ov.draft_path == "/tmp/draft.gguf");
    CHECK(ov.batch_explicit);
    CHECK(ov.ctx_explicit && ov.ctx_value == 65536);
    CHECK(ov.cache_ram_explicit);
    CHECK(ov.split_mode_explicit);
    CHECK(!ov.ubatch_explicit);

    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 120 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 737), ov);
    CHECK(plan.active);
    CHECK(!plan.use_tp); // -sm layer blocked TP=2

    // Simulate common_params after common_params_parse() (padded tensor_buft_overrides with null sentinels)
    common_params params;
    params.n_batch                        = 512;
    params.n_ctx                          = 65536;
    params.cache_ram_mib                  = 2048;
    params.speculative.draft.mparams.path = "/tmp/draft.gguf";
    params.tensor_buft_overrides.assign(8, { nullptr, nullptr });

    valinor_autopilot_apply_params(plan, params, ov);

    // Explicit user values preserved
    CHECK(params.n_batch == 512);
    CHECK(params.n_ctx == 65536);
    CHECK(params.cache_ram_mib == 2048);

    // Unset values filled in
    CHECK(params.n_ubatch == 16384);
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

    // --valinor-auto=off disables autopilot completely
    const char * off_argv[] = { "llama-server", "--valinor-auto=off", "-m", "/tmp/model.gguf" };
    std::vector<char *> off_v(4);
    for (int i = 0; i < 4; ++i) off_v[i] = const_cast<char *>(off_argv[i]);
    const auto ov_off = valinor_parse_overrides(4, off_v.data());
    CHECK(ov_off.auto_disabled);
    const auto plan_off = valinor_compute_plan(hw, make_nemochonk(32928, 4433), ov_off);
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
    const fs::path tmp = fs::temp_directory_path() / "valinor_autopilot_test_dir";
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

    const auto m_df = valinor_probe_model(s1, d_dflash);
    CHECK(m_df.probed);
    CHECK(m_df.arch == "nemochonk");
    CHECK(m_df.block_count == 40);
    CHECK(m_df.expert_count == 512);
    CHECK(m_df.split_count == 2);
    CHECK(m_df.dense_bytes == 4000);
    CHECK(m_df.expert_bytes == 20000);
    CHECK(m_df.draft_kind == VALINOR_DRAFT_DFLASH2);
    CHECK(m_df.discovered_ranking_path == ranking);
    CHECK(m_df.discovered_draft_vocab_path == vocab);

    CHECK(valinor_probe_model(s1, d_dspine).draft_kind  == VALINOR_DRAFT_DSPINE);
    CHECK(valinor_probe_model(s1, d_dspine2).draft_kind == VALINOR_DRAFT_DSPINE2);
    CHECK(valinor_probe_model(s1, d_mtp).draft_kind     == VALINOR_DRAFT_MTP);

    // Ranking files that include the MTP layer (block_count + 1) must be accepted
    write_strp_ranking(ranking, 41, 512);
    CHECK(valinor_probe_model(s1, "").discovered_ranking_path == ranking);

    // Mismatched expert count in ranking file must be rejected
    write_strp_ranking(ranking, 28, 256);
    CHECK(valinor_probe_model(s1, "").discovered_ranking_path.empty());

    // PLE tensor (per_layer_token_embd.weight) must be classified into ple_bytes separately from expert_bytes
    const std::string q38_ple = (tmp / "Qwen3.8-PLE-Test.gguf").string();
    write_synthetic_gguf(q38_ple, "qwen4exp", 48, 512, 1, 0, {
        { "blk.0.attn_q.weight", 1000 },
        { "blk.1.ffn_up_exps.weight", 2500 },
        { "per_layer_token_embd.weight", 4000 },
    });
    const auto m_ple = valinor_probe_model(q38_ple, "");
    CHECK(m_ple.probed);
    CHECK(m_ple.dense_bytes  == 4000);
    CHECK(m_ple.expert_bytes == 10000);
    CHECK(m_ple.ple_bytes    == 16000);
    CHECK(m_ple.total_bytes  == 30000);

    fs::remove_all(tmp, ec);
}

static void test_windows_9070xt_with_igpu() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.is_windows    = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 45 * 1024;
    // Matches Windows desktop: 610M iGPU at index 0, RX 9070 XT (gfx1201) at index 1
    hw.gpus.push_back(make_gpu(0, 0, 100306, 2021, 1484));
    hw.gpus.push_back(make_gpu(1, 1, 120001, 16191, 415));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 737), ov);

    CHECK(plan.active);
    CHECK(!plan.use_tp);
    CHECK(plan.set_hip_visible);
    CHECK(plan.hip_visible_value == "1");
    CHECK(find_env(plan, "HIP_VISIBLE_DEVICES") == "1");
    CHECK(plan.device_name == "ROCm0");
    CHECK(plan.n_ctx == 131072);
    CHECK(plan.host_tier_desc == "WIN_PAGE_CACHE");
    CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == std::to_string(plan.arena_margin_mib));
    CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MB").empty());
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(valinor_format_plan_summary(plan, false).find("RDNA4(gfx1201,") != std::string::npos);

    // 16 GiB desktop card with 2.4 GiB WDDM/browser usage (~13.4 GiB free) must still qualify at 65k ctx
    hw.gpus[1] = make_gpu(1, 1, 120001, 16191, 2450);
    const auto plan_desktop = valinor_compute_plan(hw, make_nemochonk(32928, 4433), ov);
    CHECK(plan_desktop.active);
    CHECK(plan_desktop.n_ctx == 65536);
}

static void test_dual_rdna4_tp_and_pci_classifier() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 118 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
    hw.gpus.push_back(make_gpu(1, 1, 120001, 16191, 400));

    valinor_user_overrides ov;
    const auto plan = valinor_compute_plan(hw, make_qwen38(40000, 4000, VALINOR_DRAFT_DFLASH2, 1100), ov);

    CHECK(plan.active);
    CHECK(plan.use_tp);
    CHECK(plan.n_ctx == 131072);
    CHECK(find_env(plan, "LLAMA_TP") == "1");
    CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());

    // PCI Device ID & description classifier checks
    CHECK(valinor_classify_amd_pci_device(0x7550, "AMD Radeon RX 9070 XT") == 120001);
    CHECK(valinor_classify_amd_pci_device(0x7551, "AMD Radeon AI PRO R9700") == 120001);
    CHECK(valinor_classify_amd_pci_device(0x7590, "AMD Radeon RX 9060 XT") == 120000);
    CHECK(valinor_classify_amd_pci_device(0x744C, "AMD Radeon RX 7900 XTX") == 110000);
    CHECK(valinor_classify_amd_pci_device(0x7448, "AMD Radeon PRO W7900") == 110000);
    CHECK(valinor_classify_amd_pci_device(0x744A, "AMD Radeon PRO W7900 Dual Slot") == 110000);
    CHECK(valinor_classify_amd_pci_device(0x747E, "AMD Radeon RX 7800 XT") == 110001);
    CHECK(valinor_classify_amd_pci_device(0x7480, "AMD Radeon RX 7600 XT") == 110002);
    CHECK(valinor_classify_amd_pci_device(0x1586, "AMD Radeon 8060S") == 110501);
    CHECK(valinor_classify_amd_pci_device(0x73BF, "AMD Radeon RX 6800 XT") == 100300);
    CHECK(valinor_classify_amd_pci_device(0x73A3, "AMD Radeon PRO W6800") == 100300);
    CHECK(valinor_classify_amd_pci_device(0x73A1, "AMD Radeon PRO V620") == 100300);
    CHECK(valinor_classify_amd_pci_device(0x73AF, "AMD Radeon RX 6900 XT LC") == 100300);
    CHECK(valinor_classify_amd_pci_device(0x73DF, "AMD Radeon RX 6700 XT") == 100301);
    CHECK(valinor_classify_amd_pci_device(0x73EF, "AMD Radeon RX 6650 XT") == 100302);
    CHECK(valinor_classify_amd_pci_device(0x164E, "AMD Radeon(TM) 610M") == 100306);
    CHECK(valinor_classify_amd_pci_device(0x0000, "AMD Radeon AI PRO R9700") == 120001);
    CHECK(valinor_classify_gfx_version(120001) == VALINOR_GPU_RDNA4);
    CHECK(valinor_classify_gfx_version(110501) == VALINOR_GPU_RDNA3);
}

static valinor_model_snapshot make_qwen4_35b(uint64_t exp_mib = 18500, uint64_t dense_mib = 2250, valinor_draft_kind draft = VALINOR_DRAFT_NONE, uint64_t draft_mib = 0) {
    valinor_model_snapshot m;
    m.probed       = true;
    m.path         = "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    m.arch         = "qwen4exp";
    m.block_count  = 40;
    m.expert_count = 256;
    m.split_count  = 2;
    m.expert_bytes = exp_mib * 1024ull * 1024ull;
    m.dense_bytes  = dense_mib * 1024ull * 1024ull;
    m.total_bytes  = m.expert_bytes + m.dense_bytes;
    m.draft_kind   = draft;
    m.draft_bytes  = draft_mib * 1024ull * 1024ull;
    if (draft != VALINOR_DRAFT_NONE) {
        m.draft_path = "/models/dflash-Qwen4-35B-A3B-Q8_0.gguf";
    }
    return m;
}

static void test_unusual_ram_capacities_linux_and_windows() {
    // Non-power-of-two and boundary RAM sizes: 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 GB
    const uint64_t tiers_gb[] = { 16, 24, 32, 48, 64, 80, 96, 128, 192, 256 };
    for (int win = 0; win <= 1; ++win) {
        int64_t prev_margin = 0;
        int32_t prev_cache  = -1;
        for (uint64_t gb : tiers_gb) {
            valinor_hw_snapshot hw;
            hw.probed        = true;
            hw.is_windows    = (win != 0);
            hw.ram_total_mib = gb * 1024;
            hw.ram_avail_mib = (gb * 90 / 100) * 1024; // ~90% available
            hw.gpus.push_back(make_gpu(0, 0, 120001, 16384, 512));

            valinor_user_overrides ov;
            const auto plan = valinor_compute_plan(hw, make_qwen4_35b(18500, 2250, VALINOR_DRAFT_DFLASH2, 700), ov);

            CHECK(plan.active);
            CHECK(plan.arena_margin_mib >= 1536 && plan.arena_margin_mib <= 10240);
            CHECK(plan.arena_margin_mib >= prev_margin);
            CHECK(plan.cache_ram_mib >= 0 && plan.cache_ram_mib <= 32768);
            CHECK(plan.cache_ram_mib >= prev_cache);
            if (plan.partial_arena_expected) {
                CHECK(plan.cache_ram_mib == 0);
            } else {
                // Prompt cache must never exceed remaining RAM headroom
                const int64_t headroom = (int64_t) hw.ram_avail_mib - plan.arena_margin_mib - 18500;
                CHECK((int64_t) plan.cache_ram_mib <= std::max<int64_t>(0, headroom));
            }
            prev_margin = plan.arena_margin_mib;
            prev_cache  = plan.cache_ram_mib;
        }
    }

    // Specific unusual RAM checks:
    // 1) 48 GB Linux (44 GiB avail) + NemoChonk 33 GiB -> PIN_ALL, margin ~3.5 GiB, modest cache_ram (>0, <=2 GiB)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 48 * 1024;
        hw.ram_avail_mib = 44 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        const auto plan = valinor_compute_plan(hw, make_nemochonk(32928, 4433), {});
        CHECK(plan.active);
        CHECK(!plan.partial_arena_expected);
        CHECK(plan.arena_margin_mib == 3584);
        CHECK(plan.cache_ram_mib >= 1024 && plan.cache_ram_mib <= 2560);
        CHECK(plan.ctx_checkpoints == 4 && plan.park_checkpoints == 1);
    }
    // 2) 96 GB Linux (90 GiB avail) + Qwen3.8 81 GiB -> PIN_ALL (fits with 7 GiB margin!), cache_ram=0 to protect experts
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 96 * 1024;
        hw.ram_avail_mib = 90 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));
        const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500), {});
        CHECK(plan.active);
        CHECK(!plan.partial_arena_expected);
        CHECK(plan.arena_margin_mib == 7680);
        CHECK(plan.cache_ram_mib == 0);
    }
    // 3) 192 GB Linux (180 GiB avail) + Qwen3.8 81 GiB -> capped at 32 GiB prompt cache
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 192 * 1024;
        hw.ram_avail_mib = 180 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 32768, 256)); // R9700 32 GB
        const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500), {});
        CHECK(plan.active);
        CHECK(plan.arena_margin_mib == 10240);
        CHECK(plan.cache_ram_mib == 32768);
        CHECK(plan.n_ctx == 262144);
        CHECK(plan.n_batch == 32768);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    }
    // 4) 24 GB Windows (18 GiB avail) + Qwen4-35B 18.5 GiB -> WIN_ARENA, cache_ram=0, warning emitted
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 24 * 1024;
        hw.ram_avail_mib = 18 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16384, 512));
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(18500, 2250), {});
        CHECK(plan.active);
        CHECK(plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "WIN_ARENA");
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MB") == "auto");
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == std::to_string(plan.arena_margin_mib));
        CHECK(plan.cache_ram_mib == 0);
        CHECK(plan.n_batch == 8192);
        CHECK(!plan.warnings.empty());
    }
}

static void test_gpu_matrix_rdna2_rdna3_strix_rdna4_and_same_gpu_tp() {
    // 1) Windows RX 7900 XTX (Navi 31): must keep SHEXP_STREAM=0 on Windows WDDM!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 54 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 1024));
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(), {});
        CHECK(plan.active);
        CHECK(plan.n_ctx == 262144);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
    }
    // 2) Linux RX 7800 XT (16 GB, Navi 32 gfx1101): untested die -> conservative SHEXP_STREAM=0, batch=8192, ctx=131072
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110001, 16368, 300));
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(), {});
        CHECK(plan.active);
        CHECK(plan.n_ctx == 131072);
        CHECK(plan.n_batch == 8192);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
    }
    // 3) 12 GB discrete cards (RX 7700 XT / RX 6700 XT / RX 9070 GRE 12G): ctx=32768, batch=4096
    for (uint32_t gfx : { 110001u, 100301u, 120001u }) {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 48 * 1024;
        hw.ram_avail_mib = 40 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, gfx, 12288, 1200)); // ~11 GiB free
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(), {});
        CHECK(plan.active);
        CHECK(plan.n_ctx == 32768);
        CHECK(plan.n_batch == 4096);
        CHECK(plan.cache_reserve_mib == 1280);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
    }
    // 4) 8 GB discrete card (RX 9060 XT 8G / RX 7600 / RX 6600 XT):
    //    Qwen4-35B (2.25 GiB dense) fits safely at ctx=16384, batch=2048; NemoChonk (5.2 GiB dense) safely declines!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 32 * 1024;
        hw.ram_avail_mib = 28 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120000, 8176, 600)); // ~7.4 GiB free
        const auto plan_ok = valinor_compute_plan(hw, make_qwen4_35b(18500, 2250), {});
        CHECK(plan_ok.active);
        CHECK(plan_ok.n_ctx == 16384);
        CHECK(plan_ok.n_batch == 2048);

        const auto plan_oom = valinor_compute_plan(hw, make_nemochonk(32928, 5200), {});
        CHECK(!plan_oom.active); // dense 5200 + 2560 > 7576 free -> safely skipped
    }
    // 5) Strix Halo (gfx1151, RDNA3.5 unified LPDDR5X): recognized via is_unified, conservative reserve=1536, cache<=8192
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 96 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110501, 65536, 1024)); // 64 GiB UMA pool
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(18500, 2250), {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.cache_reserve_mib == 1536);
        CHECK(plan.cache_ram_mib <= 8192);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
        CHECK(valinor_format_plan_summary(plan, false).find("unified") != std::string::npos);
    }
    // 6) Workstation PRO W7900 (48 GB) + W7800 (32 GB) mixed RDNA3 Linux TP pair: auto-orders W7900 to rank 0
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 32768, 256)); // W7800
        hw.gpus.push_back(make_gpu(1, 1, 110000, 49152, 256)); // W7900
        const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500, VALINOR_DRAFT_DFLASH2, 1100), {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.set_hip_visible && plan.hip_visible_value == "1,0");
        CHECK(plan.tp_expert_pct0 >= 57 && plan.tp_expert_pct0 <= 65);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
    }
    // 7) RDNA2 PRO W6800 (32 GB, gfx1030): ctx=262144, SHEXP_STREAM=0
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 100300, 32768, 256));
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(), {});
        CHECK(plan.active);
        CHECK(plan.n_ctx == 262144);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());
    }
    // 8) Opt-in LLAMA_TP=1 LLAMA_TP_SAME_GPU=1 on single RX 9070 XT (16 GB)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 48 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 100306, 2021, 1484));
        hw.gpus.push_back(make_gpu(1, 1, 120001, 16191, 600));
        valinor_user_overrides ov;
        ov.tp_explicit          = true;
        ov.tp_value             = true;
        ov.tp_same_gpu_explicit = true;
        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(), ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.same_gpu_tp);
        CHECK(plan.set_hip_visible && plan.hip_visible_value == "1");
        CHECK(plan.n_ctx == 16384); // halved free VRAM (~7.8 GiB/rank)
        CHECK(plan.n_batch == 2048);
        CHECK(find_env(plan, "LLAMA_TP") == "1");
        CHECK(find_env(plan, "LLAMA_TP_SAME_GPU") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_GPU_FAST").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(!plan.warnings.empty());
    }
}

static void test_user_override_reflection_and_partial_arena_margin() {
    // 1) User's exact 64 GB Ubuntu 26.04 box (55.4 GiB avail) + 2x 7900 XTX + Qwen3.8 IQ3_KS (83.2 GiB exp) + DFlash2:
    //    Linux TP=2 PARTIAL_ARENA bumps margin to 11% (>= 6144 MiB on 48+ GiB avail) + 2048 MiB for rank-1 host
    //    buffers = 8192 MiB, and caps ctx_checkpoints to 4 even with cache_ram=0 (never leaving llama.cpp's 32!).
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 56730; // 55.4 GiB
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 738));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 26));

    const auto q38 = make_qwen38(85197, 5120, VALINOR_DRAFT_DFLASH2, 1100);
    {
        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, q38, ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "PARTIAL_ARENA");
        CHECK(plan.arena_margin_mib == 8192);
        CHECK(!plan.margin_from_user);
        CHECK(plan.cache_ram_mib == 0);
        CHECK(plan.ctx_checkpoints == 4);
        CHECK(!plan.ctx_checkpoints_from_user);
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "8192");
        const std::string s = valinor_format_plan_summary(plan, false);
        CHECK(s.find("margin 8192 MiB)") != std::string::npos);
        CHECK(s.find("ckpts=4") != std::string::npos);
        CHECK(s.find("[user]") == std::string::npos);

        // Verify valinor_autopilot_apply_params actually overrides common_params default (32) -> 4 when cache_ram==0!
        common_params params;
        CHECK(params.n_ctx_checkpoints == 32);
        params.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.cache_ram_mib == 0);
        CHECK(params.n_ctx_checkpoints == 4);
    }

    // 1b) Tight < 36 GiB PARTIAL_ARENA caps ctx_checkpoints to 2, and explicit --ctx-checkpoints N is respected
    {
        valinor_hw_snapshot hw32;
        hw32.probed        = true;
        hw32.ram_total_mib = 32 * 1024;
        hw32.ram_avail_mib = 28 * 1024;
        hw32.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        const auto plan32 = valinor_compute_plan(hw32, q38, {});
        CHECK(plan32.active);
        CHECK(!plan32.use_tp);
        CHECK(plan32.partial_arena_expected);
        CHECK(plan32.cache_ram_mib == 0);
        CHECK(plan32.ctx_checkpoints == 2);

        const char * cp_argv[] = { "llama-server", "-m", "/tmp/m.gguf", "--ctx-checkpoints", "6", "--no-mmproj-offload" };
        std::vector<char *> argv_v(6);
        for (int i = 0; i < 6; ++i) argv_v[i] = const_cast<char *>(cp_argv[i]);
        const auto ov_cp = valinor_parse_overrides(6, argv_v.data());
        CHECK(ov_cp.ctx_checkpoints_explicit && ov_cp.ctx_checkpoints_value == 6);
        CHECK(ov_cp.mmproj_no_offload);
        const auto plan_cp = valinor_compute_plan(hw32, q38, ov_cp);
        CHECK(plan_cp.ctx_checkpoints == 6 && plan_cp.ctx_checkpoints_from_user);
        CHECK(valinor_format_plan_summary(plan_cp, false).find("ckpts=6 [user]") != std::string::npos);

        // --no-mmproj-offload deducts mmproj CPU weight size from effective available host RAM
        auto m_mm = make_nemochonk(46500, 4400);
        m_mm.mmproj_path  = "/models/mmproj-bf16.gguf";
        m_mm.mmproj_bytes = 2048ull * 1024ull * 1024ull; // 2 GiB on CPU
        valinor_hw_snapshot hw_border = hw;
        hw_border.ram_avail_mib = 50 * 1024; // 50 GiB avail: fits 46.5 GiB experts without CPU mmproj, partial with 2 GiB CPU mmproj
        valinor_user_overrides ov_gpu_mm;
        const auto p_gpu_mm = valinor_compute_plan(hw_border, m_mm, ov_gpu_mm);
        CHECK(!p_gpu_mm.partial_arena_expected);
        valinor_user_overrides ov_cpu_mm;
        ov_cpu_mm.mmproj_no_offload = true;
        const auto p_cpu_mm = valinor_compute_plan(hw_border, m_mm, ov_cpu_mm);
        CHECK(p_cpu_mm.partial_arena_expected);
    }

    // 2) Explicit user env + CLI overrides are reflected accurately in plan calculations & [user] summary tags
    {
        valinor_user_overrides ov;
        ov.margin_env_explicit    = true;
        ov.margin_env_value       = 8192;
        ov.reserve_env_explicit   = true;
        ov.reserve_env_value      = 2048;
        ov.oom_spare_env_explicit = true;
        ov.oom_spare_env_value    = 1024;
        ov.pct0_env_explicit      = true;
        ov.pct0_env_value         = 45;
        ov.ctx_explicit           = true;
        ov.ctx_value              = 184320;
        ov.batch_explicit         = true;
        ov.batch_value            = 4096;
        ov.ubatch_explicit        = true;
        ov.ubatch_value           = 4096;
        ov.moe_tail_skip_explicit = true;
        ov.moe_tail_skip_value    = 7;

        const auto plan = valinor_compute_plan(hw, q38, ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.arena_margin_mib == 8192);
        CHECK(plan.margin_from_user);
        CHECK(plan.cache_reserve_mib == 2048);
        CHECK(plan.reserve_from_user);
        CHECK(plan.oom_spare_mib == 1024);
        CHECK(plan.oom_spare_from_user);
        CHECK(plan.tp_expert_pct0 == 45);
        CHECK(plan.pct0_from_user);
        CHECK(plan.n_ctx == 184320 && plan.ctx_from_user);
        CHECK(plan.n_batch == 4096 && plan.n_ubatch == 4096 && plan.batch_from_user);
        CHECK(plan.moe_tail_skip == 7 && plan.tail_skip_from_user);

        // User-set env vars must NOT be emitted into plan.env_vars
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_CACHE_RESERVE_MB").empty());
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB").empty());
        CHECK(find_env(plan, "GGML_TP_EXPERT_PCT0").empty());
        // Other Autopilot settings stay intact
        CHECK(find_env(plan, "LLAMA_TP") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GPU_MAX_HW_QUEUES").empty());

        const std::string compact = valinor_format_plan_summary(plan, false);
        CHECK(compact.find("45/55 [user]") != std::string::npos);
        CHECK(compact.find("margin 8192 MiB [user]") != std::string::npos);
        CHECK(compact.find("ctx=184320 [user]") != std::string::npos);
        CHECK(compact.find("batch=4096/4096 [user]") != std::string::npos);
        CHECK(compact.find("reserve=2048 MiB [user]") != std::string::npos);
        CHECK(compact.find("spare=1024 MiB [user]") != std::string::npos);
        CHECK(compact.find("tail_skip=7 [user]") != std::string::npos);

        const std::string verbose = valinor_format_plan_summary(plan, true);
        CHECK(verbose.find("GGML_TP_EXPERT_PCT0=45  [user env kept]") != std::string::npos);
        CHECK(verbose.find("GGML_CUDA_MOE_ARENA_MARGIN_MB=8192  [user env kept]") != std::string::npos);
        CHECK(verbose.find("GGML_CUDA_MOE_CACHE_RESERVE_MB=2048  [user env kept]") != std::string::npos);
        CHECK(verbose.find("GGML_CUDA_OOM_SPARE_MB=1024  [user env kept]") != std::string::npos);
    }

    // 3) Explicit user margin feeds into cache_ram_mib headroom calculation
    {
        valinor_hw_snapshot hw64 = hw;
        hw64.ram_avail_mib = 60 * 1024;
        valinor_user_overrides ov;
        ov.margin_env_explicit = true;
        ov.margin_env_value    = 24576; // leaves only ~36 GiB room for 32.9 GiB experts (< 6 GiB headroom)
        const auto plan = valinor_compute_plan(hw64, make_nemochonk(32928, 4433), ov);
        CHECK(plan.active);
        CHECK(!plan.partial_arena_expected);
        CHECK(plan.arena_margin_mib == 24576 && plan.margin_from_user);
        CHECK(plan.cache_ram_mib == 0);
    }

    // 4) Linux PARTIAL_ARENA margin remains monotonic across 16..128 GB (1-GPU: >= 6144, TP=2: >= 8192 on >= 48 GiB)
    for (int tp = 0; tp <= 1; ++tp) {
        const uint64_t tiers_gb[] = { 16, 24, 32, 48, 64, 80, 96, 128 };
        int64_t prev_margin = 0;
        for (uint64_t gb : tiers_gb) {
            valinor_hw_snapshot h;
            h.probed        = true;
            h.ram_total_mib = gb * 1024;
            h.ram_avail_mib = (gb * 90 / 100) * 1024;
            h.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
            if (tp) {
                h.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));
            }
            const auto p = valinor_compute_plan(h, make_qwen38(120000, 5120), {});
            CHECK(p.active);
            CHECK(p.partial_arena_expected);
            CHECK(p.arena_margin_mib >= prev_margin);
            if (h.ram_avail_mib >= 48 * 1024) {
                CHECK(p.arena_margin_mib >= (tp ? 8192 : 6144));
            }
            prev_margin = p.arena_margin_mib;
        }
    }
}

static void test_nextgen_perf_autopilot_profile() {
    // 1) Opt-out (VALINOR_NEXTGEN_PERF=0): ZERO nextgen env vars emitted (strict legacy baseline invariance).
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 54 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
        valinor_user_overrides ov;
        ov.nextgen_perf_enabled = false;
        const auto plan = valinor_compute_plan(hw, make_nemochonk(45864, 4500, VALINOR_DRAFT_DFLASH2, 737), ov);
        CHECK(plan.active);
        CHECK(find_env(plan, "GGML_CPU_WIN_PIN").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_SMOOTH_SWAP").empty());
        CHECK(find_env(plan, "GGML_MOE_SPARSE_W2").empty());
        CHECK(find_env(plan, "GGML_CUDA_WRES_FUSE_WRITE_READ").empty());
        CHECK(find_env(plan, "GGML_CUDA_ROUTER_F16_PAIR").empty());
        CHECK(find_env(plan, "GGML_CUDA_Q8_PLANAR").empty());
        CHECK(find_env(plan, "GGML_CUDA_GDP_FUSED_DECODE").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH").empty());
        CHECK(find_env(plan, "LLAMA_SPEC_NGRAM_HYBRID").empty());
        CHECK(find_env(plan, "GGML_TP_DECODE_P2P").empty());
    }

    // 2) Default promoted nextgen profile on Windows RDNA4 + NemoChonk + DFlash2: emits full NemoChonk + Windows suite.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 54 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, make_nemochonk(45864, 4500, VALINOR_DRAFT_DFLASH2, 737), ov);
        CHECK(plan.active);
        CHECK(find_env(plan, "GGML_CPU_WIN_PIN") == "1");
        CHECK(find_env(plan, "GGML_CUDA_EMBED_MAPPED_HOST") == "1");
        CHECK(find_env(plan, "GGML_CUDA_ROUTER_F16_PAIR") == "1");
        CHECK(find_env(plan, "GGML_CUDA_Q8_PLANAR").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_SMOOTH_SWAP") == "1");
        CHECK(find_env(plan, "GGML_MOE_SPARSE_W2") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_ROUTER_F32") == "1");
        CHECK(find_env(plan, "GGML_CUDA_NEMOCHONK_PREFILL_RING") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_RING_PROMOTE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_FUSE_MERGE_REDUCE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_PREFILL_CPU_SPLIT") == "1");
        CHECK(find_env(plan, "LLAMA_NEMOCHONK_PREFILL_HOIST") == "1");
        CHECK(find_env(plan, "GGML_CUDA_WRES_FUSE_WRITE_READ") == "1");
        CHECK(find_env(plan, "GGML_CUDA_GDP_FUSED_DECODE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH").empty());
        CHECK(find_env(plan, "LLAMA_NEMOCHONK_GDP_REPLAY") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_LOOKUP_CHAIN") == "7");
        CHECK(find_env(plan, "LLAMA_DFLASH_COPY_SKIP") == "6");
        CHECK(find_env(plan, "LLAMA_DFLASH_CONF") == "0.20");
        CHECK(find_env(plan, "GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW") == "1");
        CHECK(find_env(plan, "GGML_TP_DECODE_P2P").empty());
        // Pending/manual opt-in flags must stay off in default VALINOR_NEXTGEN_PERF profile
        CHECK(find_env(plan, "LLAMA_SPEC_NGRAM_HYBRID").empty());
        CHECK(find_env(plan, "LLAMA_MTP_SKIP_COLD").empty());
    }

    // 3) Default promoted nextgen profile on Linux 2x 7900 XT TP=2 + NemoChonk MXFP4 + DFlash2: emits P2P + fused TP + shexp split.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = false;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, make_nemochonk(45864, 4500, VALINOR_DRAFT_DFLASH2, 794), ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.n_batch == 16384 && plan.n_ubatch == 16384);
        CHECK(find_env(plan, "GGML_TP_PREFILL_P2P") == "1");
        CHECK(find_env(plan, "GGML_TP_DECODE_P2P") == "1");
        CHECK(find_env(plan, "GGML_TP_FUSE_RMS_NORM") == "1");
        CHECK(find_env(plan, "GGML_TP_FUSE_WRES") == "1");
        CHECK(find_env(plan, "LLAMA_TP_SHEXP_SPLIT") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_PREFILL_CPU_SPLIT").empty()); // 1x GPU only
        CHECK(plan.cache_reserve_mib == 1024);
        CHECK(plan.oom_spare_mib == 512);
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
    }

    // 4) Default promoted nextgen profile on Linux RDNA3 + Qwen3.8 + explicit --spec-type: no Windows or NemoChonk-only flags.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = false;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        valinor_user_overrides ov;
        ov.spec_type_explicit   = true; // user passed --spec-type explicitly
        const auto plan = valinor_compute_plan(hw, make_qwen38(81000, 5500, VALINOR_DRAFT_DFLASH2, 1100), ov);
        CHECK(plan.active);
        CHECK(find_env(plan, "GGML_CPU_WIN_PIN").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_SMOOTH_SWAP").empty());
        CHECK(find_env(plan, "GGML_MOE_SPARSE_W2").empty());
        CHECK(find_env(plan, "GGML_CUDA_WRES_FUSE_WRITE_READ").empty());
        CHECK(find_env(plan, "GGML_CUDA_GDP_FUSED_DECODE").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH").empty());
        CHECK(find_env(plan, "LLAMA_SPEC_NGRAM_HYBRID").empty());
        CHECK(find_env(plan, "GGML_CUDA_EMBED_MAPPED_HOST") == "1");
        CHECK(find_env(plan, "GGML_CUDA_ROUTER_F16_PAIR") == "1");
        CHECK(find_env(plan, "GGML_CUDA_Q8_PLANAR").empty());
        CHECK(find_env(plan, "GGML_TP_PREFILL_P2P") == "1");
        CHECK(find_env(plan, "GGML_TP_DECODE_P2P").empty());
        CHECK(find_env(plan, "LLAMA_DFLASH_LOOKUP_CHAIN").empty());
        CHECK(find_env(plan, "LLAMA_DFLASH_COPY_SKIP").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW") == "1");
        CHECK(plan.cache_reserve_mib == 1024);
        CHECK(plan.oom_spare_mib == 512);
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
    }
}

static valinor_model_snapshot make_muse_glimmer(uint64_t dense_mib, valinor_draft_kind draft = VALINOR_DRAFT_NONE, uint64_t draft_mib = 0, uint64_t mmproj_mib = 0, uint64_t q4k_dense_mib = 0, uint64_t qwmma_dense_mib = 0) {
    valinor_model_snapshot m;
    m.probed            = true;
    m.path              = "/models/Muse-Glimmer-1.5-30B.gguf";
    m.arch              = "muse-glimmer";
    m.block_count       = 52;
    m.expert_count      = 0;
    m.split_count       = 1;
    m.expert_bytes      = 0;
    m.dense_bytes       = dense_mib * 1024ull * 1024ull;
    m.q4k_dense_bytes   = q4k_dense_mib * 1024ull * 1024ull;
    m.qwmma_dense_bytes = (qwmma_dense_mib > 0 ? qwmma_dense_mib : q4k_dense_mib) * 1024ull * 1024ull;
    m.total_bytes       = m.dense_bytes;
    m.draft_kind      = draft;
    m.draft_bytes     = draft_mib * 1024ull * 1024ull;
    m.mmproj_bytes    = mmproj_mib * 1024ull * 1024ull;
    if (draft != VALINOR_DRAFT_NONE) {
        m.draft_path = "/models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf";
    }
    if (mmproj_mib > 0) {
        m.mmproj_path = "/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf";
    }
    return m;
}

static void test_muse_glimmer_quants_and_tp() {
    // 1) Dual 7900 XT (20+20 GiB) + 128 GB RAM + UD-Q4_K_XL (14.6 GiB) + DFlash2 + mmproj Q8_0 (1.9 GiB)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(14960, VALINOR_DRAFT_DFLASH2, 1792, 1955, 14220), {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(!plan.add_cpu_moe);
        CHECK(plan.n_gpu_layers == 99);
        CHECK(plan.host_tier_desc == "DENSE_VRAM");
        CHECK(plan.n_ctx == 262144);
        CHECK(plan.n_batch == 4096);
        CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        CHECK(plan.spec_n_max == 15);
        CHECK(find_env(plan, "LLAMA_TP") == "1");
        CHECK(find_env(plan, "GGML_TP_FP16") == "1");
        CHECK(find_env(plan, "GGML_CUDA_Q4K_PLANAR") == "1");
        CHECK(find_env(plan, "GGML_CUDA_QUANT_WMMA") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_NT") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_HEAD_Q4") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_WEIGHT_Q4") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_TREE") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_TREE_ALPHA") == "0.7");
        CHECK(find_env(plan, "LLAMA_DFLASH_TREE_MINP") == "0.0");
        CHECK(find_env(plan, "LLAMA_DFLASH_LOOKUP_CHAIN") == "15");
        CHECK(find_env(plan, "LLAMA_DFLASH_COPY_SKIP") == "6");
        CHECK(find_env(plan, "LLAMA_DFLASH_G") == "24.5,24.7,24.9,25.1,25.3,25.5,25.7,25.9");
        CHECK(find_env(plan, "GGML_CUDA_ROUTER_F16_PAIR").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB").empty());
        CHECK(find_env(plan, "GGML_TP_EXPERT_PCT0").empty());
        CHECK(valinor_format_plan_summary(plan, false).find("TP=2 (dense)") != std::string::npos);
    }
    // 1b) Heterogeneous IQ3_S (12.5 GiB: ~10.0 GiB qwmma quants, ~1.4% Q4_K) + DFlash2 ->
    //     Universal quant-wmma enabled (no Q4K planar repack), 15-node branching tree unlocked on both 1x and 2x TP!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        const auto m_iq3 = make_muse_glimmer(12820, VALINOR_DRAFT_DFLASH2, 1792, 0, 180, 10237);
        const auto p2 = valinor_compute_plan(hw, m_iq3, {});
        CHECK(p2.active && p2.use_tp);
        CHECK(p2.spec_n_max == 15);
        CHECK(find_env(p2, "GGML_CUDA_Q4K_PLANAR").empty());
        CHECK(find_env(p2, "GGML_CUDA_QUANT_WMMA") == "1");
        CHECK(find_env(p2, "LLAMA_DFLASH_TREE") == "1");
        CHECK(find_env(p2, "LLAMA_DFLASH_LOOKUP_CHAIN") == "15");
        CHECK(find_env(p2, "LLAMA_DFLASH_G") == "24.5,24.7,24.9,25.1,25.3,25.5,25.7,25.9");

        hw.gpus.resize(1);
        const auto p1 = valinor_compute_plan(hw, m_iq3, {});
        CHECK(p1.active && !p1.use_tp);
        CHECK(p1.n_ctx == 262144);
        CHECK(p1.spec_n_max == 15);
        CHECK(find_env(p1, "GGML_CUDA_QUANT_WMMA") == "1");
        CHECK(find_env(p1, "LLAMA_DFLASH_TREE") == "1");
        CHECK(find_env(p1, "LLAMA_DFLASH_G") == "34.5,34.7,34.9,35.1,35.3,35.5,35.7,35.9");

        // Disabling GGML_CUDA_QUANT_WMMA=0 drops back to 4-node tree + non-WMMA curve
        valinor_user_overrides ov_noqwmma;
        ov_noqwmma.quant_wmma_off = true;
        const auto p1_noq = valinor_compute_plan(hw, m_iq3, ov_noqwmma);
        CHECK(p1_noq.spec_n_max == 4);
        CHECK(find_env(p1_noq, "GGML_CUDA_QUANT_WMMA").empty());
        CHECK(find_env(p1_noq, "LLAMA_DFLASH_LOOKUP_CHAIN") == "7");

        // User LLAMA_DFLASH_TREE=0 falls back cleanly to linear n_max=7
        valinor_user_overrides ov_notree;
        ov_notree.dflash_tree_off = true;
        const auto p1_lin = valinor_compute_plan(hw, m_iq3, ov_notree);
        CHECK(p1_lin.spec_n_max == 7);
        CHECK(find_env(p1_lin, "LLAMA_DFLASH_TREE").empty());
    }
    // 2) Dual 7900 XT (20+20 GiB) + Q8_0 (27.6 GiB) + DFlash2 -> fits in TP=2, auto enables Q4 draft weights+head
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(28240, VALINOR_DRAFT_DFLASH2, 1792), {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.n_gpu_layers == 99);
        CHECK(plan.n_ctx >= 65536);
        CHECK(find_env(plan, "LLAMA_TP") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_HEAD_Q4") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_WEIGHT_Q4") == "1");
    }
    // 3) Dual 7900 XT (20+20 GiB) + BF16 (51.9 GiB) -> exceeds per-card TP VRAM, disables auto-TP cleanly
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(53145), {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.n_gpu_layers == -1);
        CHECK(plan.host_tier_desc == "DENSE_PARTIAL");
        CHECK(plan.device_name.empty());
        CHECK(!plan.warnings.empty());
    }
    // 4) Dual PRO W7800 (32+32 GiB) + BF16 (51.9 GiB) -> fits in TP=2!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 32768, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 32768, 256));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(53145), {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.n_gpu_layers == 99);
        CHECK(plan.host_tier_desc == "DENSE_VRAM");
    }
    // 5) Single 7900 XT (20 GiB) + NVFP4 (15.2 GiB) -> fits single-GPU full offload
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 256));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(15605), {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.n_gpu_layers == 99);
        CHECK(plan.host_tier_desc == "DENSE_VRAM");
        CHECK(plan.n_ctx == 262144);
    }
    // 6) Single 7900 XT (20 GiB) + Q8_0 (27.6 GiB) -> partial offload (-ngl auto) with note
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 256));

        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(28240), {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.n_gpu_layers == -1);
        CHECK(plan.host_tier_desc == "DENSE_PARTIAL");
        CHECK(!plan.warnings.empty());
    }
    // 7) Dual 7900 XT + --parallel 2 + DFlash2 -> stays on multi-slot native DFlash2 (keeps vocab split);
    //    LLAMA_DFLASH_NATIVE=0 falls back to ggml DFlash and auto-sets LLAMA_TP_VOCAB_SPLIT=0.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 256));

        valinor_user_overrides ov;
        ov.parallel_explicit = true;
        ov.parallel_value    = 2;
        const auto plan = valinor_compute_plan(hw, make_muse_glimmer(14960, VALINOR_DRAFT_DFLASH2, 1790, 0, 14220), ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.spec_n_max == 7);
        CHECK(find_env(plan, "LLAMA_DFLASH_TREE").empty());
        CHECK(find_env(plan, "GGML_CUDA_Q4K_PLANAR") == "1");
        CHECK(find_env(plan, "LLAMA_TP_VOCAB_SPLIT").empty());

        valinor_user_overrides ov_nonat = ov;
        ov_nonat.dflash_native_off = true;
        const auto plan_nonat = valinor_compute_plan(hw, make_muse_glimmer(14960, VALINOR_DRAFT_DFLASH2, 1790), ov_nonat);
        CHECK(plan_nonat.active);
        CHECK(find_env(plan_nonat, "LLAMA_TP_VOCAB_SPLIT") == "0");
    }
}

static void test_ple_ram_accounting_and_cache_ram_eviction() {
    constexpr uint64_t IQ3_EXP_MIB   = 49743; // ~48.6 GiB routed experts
    constexpr uint64_t AGNES_EXP_MIB = 63488; // ~62.0 GiB routed experts
    constexpr uint64_t PLE_MIB       = 36659; // ~35.8 GiB n-gram PLE table

    // 1) 96 GB Linux (~90 GiB avail) + 2x 7900 XTX + Flash-Next IQ3_KS (48.6 GiB exp + 35.8 GiB PLE):
    //    Experts fit 100% PIN_ALL; PLE stays on disk (LLAMA_PLE_RAM=0); gentle auto cache_ram (~8 GiB) enabled; full batch=32768.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 96 * 1024;
        hw.ram_avail_mib = 90 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

        const auto m_iq3 = make_qwen38(IQ3_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB);
        const auto plan  = valinor_compute_plan(hw, m_iq3, {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(!plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "PIN_ALL");
        CHECK(plan.has_ple);
        CHECK(!plan.ple_in_ram);
        CHECK(plan.emit_ple_ram_env);
        CHECK(find_env(plan, "LLAMA_PLE_RAM") == "0");
        CHECK(plan.cache_ram_mib == 8704); // 30% of (82.5 - 48.6 - 4.0) GiB = 8.97 GiB -> 8704 MiB
        CHECK(plan.n_batch == 32768 && plan.n_ubatch == 32768);
        const std::string s = valinor_format_plan_summary(plan, false);
        CHECK(s.find("ple 35.7 GiB") != std::string::npos || s.find("ple 35.8 GiB") != std::string::npos);
        CHECK(s.find("ple=disk") != std::string::npos);

        // Verify valinor_autopilot_apply_params marks cache_ram_set=true so server-context doesn't wipe auto cache_ram on >RAM total GGUF!
        common_params params;
        params.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(plan, params, {});
        CHECK(params.cache_ram_mib == 8704);
        CHECK(params.cache_ram_set);
    }

    // 2) 96 GB Linux (~90 GiB avail) + 2x 7900 XTX + Agnes IQ4_XS (62 GiB exp + 35.8 GiB PLE = 101.8 GiB total):
    //    Experts still fit 100% PIN_ALL with PLE on disk, auto cache_ram=4608 MiB, batch=32768!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 96 * 1024;
        hw.ram_avail_mib = 90 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

        const auto m_agnes = make_qwen38(AGNES_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB);
        const auto plan    = valinor_compute_plan(hw, m_agnes, {});
        CHECK(plan.active);
        CHECK(!plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "PIN_ALL");
        CHECK(plan.has_ple && !plan.ple_in_ram);
        CHECK(find_env(plan, "LLAMA_PLE_RAM") == "0");
        CHECK(plan.cache_ram_mib == 4608);
        CHECK(plan.n_batch == 32768 && plan.n_ubatch == 32768);
    }

    // 3) 64 GB Linux (~55.4 GiB avail) + 2x 7900 XTX:
    //    - IQ3_KS (48.6 GiB exp): PIN_ALL (fits!), PLE on disk, cache_ram=0 (tight headroom < 6 GiB), ckpts=4
    //    - Agnes IQ4_XS (62 GiB exp): PARTIAL_ARENA (margin 8192), PLE on disk, cache_ram=0, batch=8192
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 56730; // 55.4 GiB
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

        const auto p_iq3 = valinor_compute_plan(hw, make_qwen38(IQ3_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB), {});
        CHECK(p_iq3.active);
        CHECK(!p_iq3.partial_arena_expected);
        CHECK(p_iq3.host_tier_desc == "PIN_ALL");
        CHECK(!p_iq3.ple_in_ram && find_env(p_iq3, "LLAMA_PLE_RAM") == "0");
        CHECK(p_iq3.cache_ram_mib == 0);
        CHECK(p_iq3.ctx_checkpoints == 4);

        const auto p_agnes = valinor_compute_plan(hw, make_qwen38(AGNES_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB), {});
        CHECK(p_agnes.active);
        CHECK(p_agnes.partial_arena_expected);
        CHECK(p_agnes.host_tier_desc == "PARTIAL_ARENA");
        CHECK(p_agnes.arena_margin_mib == 8192);
        CHECK(!p_agnes.ple_in_ram && find_env(p_agnes, "LLAMA_PLE_RAM") == "0");
        CHECK(p_agnes.cache_ram_mib == 0);
        CHECK(p_agnes.n_batch == 8192);
    }

    // 4) 128 GB Linux (120 GiB avail) + 2x 7900 XT + Flash-Next IQ3_KS:
    //    - Default: PLE fits in RAM! (48.6 + 35.8 + 2*10 = 104.4 <= 120 GiB), auto cache_ram ~9.5 GiB
    //    - Modest explicit --cache-ram 16384: still fits with PLE in RAM -> keeps ple=RAM
    //    - Large explicit --cache-ram 32768: would not fit alongside PLE -> auto-leaves PLE on disk (LLAMA_PLE_RAM=0) + note!
    //    - Unlimited explicit --cache-ram -1: auto-leaves PLE on disk (LLAMA_PLE_RAM=0)!
    //    - Explicit LLAMA_PLE_RAM=0 user override: keeps user env, ple=disk [user], auto cache_ram capped at 12288 for PLE page cache
    //    - Explicit LLAMA_PLE_RAM=1 user override with --cache-ram 32768: honors user's LLAMA_PLE_RAM=1
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        const auto m_iq3 = make_qwen38(IQ3_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB);

        // 4a) Default: PLE in RAM
        const auto p_def = valinor_compute_plan(hw, m_iq3, {});
        CHECK(p_def.active);
        CHECK(!p_def.partial_arena_expected);
        CHECK(p_def.has_ple && p_def.ple_in_ram);
        CHECK(!p_def.emit_ple_ram_env);
        CHECK(find_env(p_def, "LLAMA_PLE_RAM").empty());
        CHECK(p_def.cache_ram_mib == 9728); // 45% of (110 - 48.6 - 35.8 - 4.0) GiB = 9.7 GiB -> 9728 MiB
        CHECK(valinor_format_plan_summary(p_def, false).find("ple=RAM") != std::string::npos);

        // 4b) Modest explicit --cache-ram 16384 still fits alongside RAM-resident PLE
        valinor_user_overrides ov_modest;
        ov_modest.cache_ram_explicit = true;
        ov_modest.cache_ram_value    = 16384;
        const auto p_modest = valinor_compute_plan(hw, m_iq3, ov_modest);
        CHECK(p_modest.ple_in_ram);
        CHECK(find_env(p_modest, "LLAMA_PLE_RAM").empty());
        CHECK(p_modest.cache_ram_mib == 16384 && p_modest.cache_ram_from_user);

        // 4c) Large explicit --cache-ram 32768 evicts PLE to disk automatically
        valinor_user_overrides ov_large;
        ov_large.cache_ram_explicit = true;
        ov_large.cache_ram_value    = 32768;
        const auto p_large = valinor_compute_plan(hw, m_iq3, ov_large);
        CHECK(!p_large.ple_in_ram);
        CHECK(p_large.emit_ple_ram_env);
        CHECK(find_env(p_large, "LLAMA_PLE_RAM") == "0");
        CHECK(p_large.cache_ram_mib == 32768 && p_large.cache_ram_from_user);
        CHECK(!p_large.warnings.empty());
        CHECK(p_large.warnings[0].find("LLAMA_PLE_RAM=0") != std::string::npos);
        CHECK(p_large.warnings[0].find("32768") != std::string::npos);

        // 4d) Unlimited --cache-ram -1 evicts PLE to disk automatically
        valinor_user_overrides ov_unlim;
        ov_unlim.cache_ram_explicit = true;
        ov_unlim.cache_ram_value    = -1;
        const auto p_unlim = valinor_compute_plan(hw, m_iq3, ov_unlim);
        CHECK(!p_unlim.ple_in_ram);
        CHECK(find_env(p_unlim, "LLAMA_PLE_RAM") == "0");

        // 4e) Explicit user LLAMA_PLE_RAM=0 override
        valinor_user_overrides ov_ple_off;
        ov_ple_off.ple_ram_env_explicit = true;
        ov_ple_off.ple_ram_env_value    = false;
        const auto p_ple_off = valinor_compute_plan(hw, m_iq3, ov_ple_off);
        CHECK(!p_ple_off.ple_in_ram && p_ple_off.ple_ram_from_user);
        CHECK(find_env(p_ple_off, "LLAMA_PLE_RAM").empty()); // never re-emit user env
        CHECK(p_ple_off.cache_ram_mib == 12288);             // capped at 12 GiB while PLE uses OS page cache
        CHECK(valinor_format_plan_summary(p_ple_off, false).find("ple=disk [user]") != std::string::npos);
        CHECK(valinor_format_plan_summary(p_ple_off, true).find("LLAMA_PLE_RAM=0  [user env kept]") != std::string::npos);

        // 4f) Explicit user LLAMA_PLE_RAM=1 override with large --cache-ram still honors user's explicit LLAMA_PLE_RAM=1
        valinor_user_overrides ov_ple_on;
        ov_ple_on.ple_ram_env_explicit = true;
        ov_ple_on.ple_ram_env_value    = true;
        ov_ple_on.cache_ram_explicit   = true;
        ov_ple_on.cache_ram_value      = 32768;
        const auto p_ple_on = valinor_compute_plan(hw, m_iq3, ov_ple_on);
        CHECK(p_ple_on.ple_in_ram && p_ple_on.ple_ram_from_user);
        CHECK(find_env(p_ple_on, "LLAMA_PLE_RAM").empty());
        CHECK(valinor_format_plan_summary(p_ple_on, false).find("ple=RAM [user]") != std::string::npos);
    }

    // 5) 128 GB Linux (120 GiB avail) + Agnes IQ4_XS (62 GiB exp + 35.8 GiB PLE):
    //    Default fits PLE in RAM (62 + 35.8 + 20 = 117.8 <= 120), cache_ram=3584; --cache-ram 16384 auto-evicts PLE to disk!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        const auto m_agnes = make_qwen38(AGNES_EXP_MIB, 5120, VALINOR_DRAFT_DFLASH2, 1100, PLE_MIB);

        const auto p_def = valinor_compute_plan(hw, m_agnes, {});
        CHECK(p_def.ple_in_ram);
        CHECK(find_env(p_def, "LLAMA_PLE_RAM").empty());
        CHECK(p_def.cache_ram_mib == 3584);

        valinor_user_overrides ov_16g;
        ov_16g.cache_ram_explicit = true;
        ov_16g.cache_ram_value    = 16384;
        const auto p_16g = valinor_compute_plan(hw, m_agnes, ov_16g);
        CHECK(!p_16g.ple_in_ram);
        CHECK(find_env(p_16g, "LLAMA_PLE_RAM") == "0");
    }
}

static void test_kv_host_sparse_autopilot_policy() {
    // 1) CT121-class Linux 2x RX 7900 XT (20+20 GiB high-VRAM dual-GPU) + 120 GiB avail RAM + Qwen4-35B:
    //    - Default 262K & 512K: OFF (high-VRAM dual-GPU keeps sparse KV in VRAM for +15-18% decode & full host RAM)
    //    - 1M: auto ON (4.16 GiB/GPU >= 22% post-dense VRAM), deducts host KV (~8.1 GiB) before sizing cache_ram
    //    - Explicit --no-kv-host-sparse at 1M: stays OFF [user]
    //    - Explicit --kv-host-sparse at 512K & 262K: turns ON [user]
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = false;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        const auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);

        const auto p_262 = valinor_compute_plan(hw, m_q4, {});
        CHECK(p_262.active);
        CHECK(p_262.n_ctx == 262144);
        CHECK(!p_262.kv_host_sparse);
        CHECK(!p_262.kv_host_sparse_from_user);
        CHECK(p_262.kv_host_sparse_mib == 0);

        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        const auto p_512 = valinor_compute_plan(hw, m_q4, ov_512);
        CHECK(p_512.active);
        CHECK(!p_512.kv_host_sparse);
        CHECK(!p_512.kv_host_sparse_from_user);
        CHECK(p_512.kv_host_sparse_mib == 0);

        common_params params_512;
        params_512.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(p_512, params_512, ov_512);
        CHECK(!params_512.kv_host_sparse);

        valinor_user_overrides ov_1m;
        ov_1m.ctx_explicit = true;
        ov_1m.ctx_value    = 1048576;
        const auto p_1m = valinor_compute_plan(hw, m_q4, ov_1m);
        CHECK(p_1m.kv_host_sparse);
        CHECK(!p_1m.kv_host_sparse_from_user);
        CHECK(p_1m.kv_host_sparse_mib >= 8000 && p_1m.kv_host_sparse_mib <= 8600);
        CHECK(p_1m.cache_ram_mib <= p_512.cache_ram_mib);
        const std::string s1m = valinor_format_plan_summary(p_1m, true);
        CHECK(s1m.find("kv_host_sparse=on") != std::string::npos);
        CHECK(s1m.find("[auto]") != std::string::npos);
        CHECK(s1m.find("--kv-host-sparse") != std::string::npos);

        common_params params_1m;
        params_1m.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(p_1m, params_1m, ov_1m);
        CHECK(params_1m.kv_host_sparse);

        // Explicit --no-kv-host-sparse at 1M overrides auto-ON
        valinor_user_overrides ov_1m_off = ov_1m;
        ov_1m_off.kv_host_sparse_explicit = true;
        ov_1m_off.kv_host_sparse_value    = false;
        const auto p_1m_off = valinor_compute_plan(hw, m_q4, ov_1m_off);
        CHECK(!p_1m_off.kv_host_sparse);
        CHECK(p_1m_off.kv_host_sparse_from_user);
        CHECK(p_1m_off.kv_host_sparse_mib == 0);
        CHECK(valinor_format_plan_summary(p_1m_off, false).find("kv_host_sparse=off [user]") != std::string::npos);

        common_params params_off;
        params_off.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(p_1m_off, params_off, ov_1m_off);
        CHECK(!params_off.kv_host_sparse);

        // Explicit --kv-host-sparse at 512K & 262K overrides auto-OFF
        valinor_user_overrides ov_512_on = ov_512;
        ov_512_on.kv_host_sparse_explicit = true;
        ov_512_on.kv_host_sparse_value    = true;
        const auto p_512_on = valinor_compute_plan(hw, m_q4, ov_512_on);
        CHECK(p_512_on.kv_host_sparse && p_512_on.kv_host_sparse_from_user);
        CHECK(p_512_on.kv_host_sparse_mib >= 4000 && p_512_on.kv_host_sparse_mib <= 4300);

        valinor_user_overrides ov_262_on;
        ov_262_on.kv_host_sparse_explicit = true;
        ov_262_on.kv_host_sparse_value    = true;
        const auto p_262_on = valinor_compute_plan(hw, m_q4, ov_262_on);
        CHECK(p_262_on.kv_host_sparse);
        CHECK(p_262_on.kv_host_sparse_from_user);
        CHECK(p_262_on.kv_host_sparse_mib >= 2000 && p_262_on.kv_host_sparse_mib <= 2200);
        CHECK(valinor_format_plan_summary(p_262_on, false).find("[user]") != std::string::npos);
    }

    // 2) Windows 1x RX 9070 XT (16 GiB, ~15 GiB free) + 64 GB RAM (~56 GiB avail):
    //    - Qwen4-35B @ default 131K: OFF (sparse KV ~1.0 GiB < 1.5 GiB threshold)
    //    - Qwen4-35B @ 262K: auto ON (saves ~2.08 GiB = ~16% of post-dense VRAM)
    //    - Qwen4-35B @ 512K: auto ON (saves ~4.16 GiB)
    //    - NemoChonk IQ2_XXS @ 512K: auto ON (saves ~1.66 GiB; 21.7 GiB exp fits easily in 56 GiB RAM)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 56 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 1200));

        const auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);
        const auto p_131 = valinor_compute_plan(hw, m_q4, {});
        CHECK(p_131.active);
        CHECK(p_131.n_ctx == 131072);
        CHECK(!p_131.kv_host_sparse);

        valinor_user_overrides ov_262;
        ov_262.ctx_explicit = true;
        ov_262.ctx_value    = 262144;
        const auto p_262 = valinor_compute_plan(hw, m_q4, ov_262);
        CHECK(p_262.kv_host_sparse);
        CHECK(p_262.kv_host_sparse_mib >= 2000 && p_262.kv_host_sparse_mib <= 2200);

        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        const auto p_512 = valinor_compute_plan(hw, m_q4, ov_512);
        CHECK(p_512.kv_host_sparse);

        const auto m_nemo = make_nemochonk(22200, 3300);
        const auto p_nemo_512 = valinor_compute_plan(hw, m_nemo, ov_512);
        CHECK(p_nemo_512.kv_host_sparse);
        CHECK(p_nemo_512.kv_host_sparse_mib >= 1600 && p_nemo_512.kv_host_sparse_mib <= 1750);
    }

    // 3) Hard RAM safety gate: tight 32 GB host must NOT auto-enable kv_host_sparse (protects expert arena)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = false;
        hw.ram_total_mib = 32 * 1024;
        hw.ram_avail_mib = 29 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 512));

        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        const auto p_tight = valinor_compute_plan(hw, make_qwen4_35b(32500, 2350), ov_512);
        CHECK(p_tight.active);
        CHECK(!p_tight.kv_host_sparse);
        CHECK(p_tight.partial_arena_expected);
    }

    // 4) Unified memory APU (Strix Halo gfx1151) & dense muse-glimmer must NOT auto-enable kv_host_sparse
    {
        valinor_hw_snapshot hw_uma;
        hw_uma.probed        = true;
        hw_uma.ram_total_mib = 128 * 1024;
        hw_uma.ram_avail_mib = 110 * 1024;
        hw_uma.gpus.push_back(make_gpu(0, 0, 110501, 65536, 1024));
        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        const auto p_uma = valinor_compute_plan(hw_uma, make_qwen4_35b(32500, 2350), ov_512);
        CHECK(p_uma.active);
        CHECK(!p_uma.kv_host_sparse);

        valinor_hw_snapshot hw_dgpu;
        hw_dgpu.probed        = true;
        hw_dgpu.ram_total_mib = 128 * 1024;
        hw_dgpu.ram_avail_mib = 120 * 1024;
        hw_dgpu.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        const auto p_muse = valinor_compute_plan(hw_dgpu, make_muse_glimmer(14960), ov_512);
        CHECK(p_muse.active);
        CHECK(!p_muse.kv_host_sparse);
    }

    // 5) High-VRAM dual-GPU (2x 7900 XT 20+20G & 2x 7900 XTX 24+24G) vs single-GPU 20G & dual-GPU 16+16G @ 512K/1M:
    {
        valinor_hw_snapshot hw_2xt;
        hw_2xt.probed        = true;
        hw_2xt.ram_total_mib = 128 * 1024;
        hw_2xt.ram_avail_mib = 120 * 1024;
        hw_2xt.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw_2xt.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));
        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        valinor_user_overrides ov_1m;
        ov_1m.ctx_explicit = true;
        ov_1m.ctx_value    = 1048576;

        // 2x 7900 XT + NemoChonk MXFP4 @ 512K: stays OFF (VRAM KV: 2309 MiB/GPU, +17% decode, frees 3.3 GiB RAM)
        const auto p_nemo_tp = valinor_compute_plan(hw_2xt, make_nemochonk(45864, 5120, VALINOR_DRAFT_DFLASH2, 794), ov_512);
        CHECK(p_nemo_tp.active && p_nemo_tp.use_tp);
        CHECK(!p_nemo_tp.kv_host_sparse);
        CHECK(p_nemo_tp.kv_host_sparse_mib == 0);

        // 2x 7900 XT + Qwen3.8-125B @ 512K: OFF; @ 1M: auto ON (4.99 GiB/GPU = 32% post-dense VRAM)
        const auto m_q38 = make_qwen38(49000, 5120, VALINOR_DRAFT_DFLASH2, 1100);
        const auto p_q38_512 = valinor_compute_plan(hw_2xt, m_q38, ov_512);
        CHECK(p_q38_512.active && !p_q38_512.kv_host_sparse);
        const auto p_q38_1m = valinor_compute_plan(hw_2xt, m_q38, ov_1m);
        CHECK(p_q38_1m.active && p_q38_1m.kv_host_sparse);

        // 2x 7900 XTX (24+24G) + Qwen4-35B @ 1M: stays OFF (4.16 GiB/GPU = 19% < 22% post-dense VRAM)
        valinor_hw_snapshot hw_2xtx = hw_2xt;
        hw_2xtx.gpus[0] = make_gpu(0, 0, 110000, 24560, 256);
        hw_2xtx.gpus[1] = make_gpu(1, 1, 110000, 24560, 256);
        const auto p_xtx_1m = valinor_compute_plan(hw_2xtx, make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750), ov_1m);
        CHECK(p_xtx_1m.active && !p_xtx_1m.kv_host_sparse);

        // 1x 7900 XT (single-GPU) + NemoChonk @ 512K: still auto ON
        valinor_hw_snapshot hw_1xt = hw_2xt;
        hw_1xt.gpus.resize(1);
        const auto p_1xt_512 = valinor_compute_plan(hw_1xt, make_nemochonk(32928, 4433, VALINOR_DRAFT_DFLASH2, 794), ov_512);
        CHECK(p_1xt_512.active && !p_1xt_512.use_tp && p_1xt_512.kv_host_sparse);

        // 2x RX 9070 XT (16+16G, min_free < 18 GiB) + Qwen4-35B @ 512K: still auto ON
        valinor_hw_snapshot hw_2x16 = hw_2xt;
        hw_2x16.gpus[0] = make_gpu(0, 0, 120001, 16304, 512);
        hw_2x16.gpus[1] = make_gpu(1, 1, 120001, 16304, 512);
        const auto p_2x16_512 = valinor_compute_plan(hw_2x16, make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750), ov_512);
        CHECK(p_2x16_512.active && p_2x16_512.use_tp && p_2x16_512.kv_host_sparse);
    }
}

static void test_dynamic_prefill_vram_autopilot_policy() {
    // 1) Windows 1x RX 9070 XT (16 GiB, ~15 GiB free) + 64 GB RAM (~56 GiB avail) + Qwen4-35B + DFlash2 + mmproj (861 MiB):
    //    All 4 dynamic prefill VRAM phases auto-ON: ubatch_fit_nkv, spec_skip_prefill_taps, spec_prefill_evict=16384, mmproj_lazy_gpu.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 56 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 1200));

        auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);
        m_q4.mmproj_path  = "/models/mmproj-BF16.gguf";
        m_q4.mmproj_bytes = 861ull * 1024ull * 1024ull;

        const auto plan = valinor_compute_plan(hw, m_q4, {});
        CHECK(plan.active);
        CHECK(plan.ubatch_fit_nkv && !plan.ubatch_fit_nkv_from_user);
        CHECK(plan.spec_skip_prefill_taps && !plan.spec_skip_prefill_taps_from_user);
        CHECK(plan.spec_prefill_evict_tokens == 16384 && !plan.spec_prefill_evict_from_user);
        CHECK(plan.mmproj_lazy_gpu && !plan.mmproj_lazy_gpu_from_user);

        const std::string verbose = valinor_format_plan_summary(plan, true);
        CHECK(verbose.find("ubatch_fit=nkv") != std::string::npos);
        CHECK(verbose.find("skip_taps=on") != std::string::npos);
        CHECK(verbose.find("spec_evict=16384") != std::string::npos);
        CHECK(verbose.find("mmproj=lazy-gpu") != std::string::npos);
        CHECK(verbose.find("--ubatch-fit-nkv") != std::string::npos);
        CHECK(verbose.find("--spec-skip-prefill-taps") != std::string::npos);
        CHECK(verbose.find("--spec-prefill-evict 16384") != std::string::npos);
        CHECK(verbose.find("--mmproj-lazy-gpu") != std::string::npos);

        common_params params;
        params.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(plan, params, {});
        CHECK(params.ubatch_fit_by_nkv);
        CHECK(params.spec_skip_prefill_taps);
        CHECK(params.spec_prefill_evict_tokens == 16384);
        CHECK(params.mmproj_lazy_gpu);

        // Explicit CLI overrides disable every single phase cleanly (and apply_params leaves them untouched)
        const char * off_argv[] = {
            "llama-server", "-m", "/tmp/m.gguf",
            "--no-ubatch-fit-nkv",
            "--no-spec-skip-prefill-taps",
            "--spec-prefill-evict", "0",
            "--no-mmproj-lazy-gpu"
        };
        std::vector<char *> argv_v(8);
        for (int i = 0; i < 8; ++i) argv_v[i] = const_cast<char *>(off_argv[i]);
        const auto ov_off = valinor_parse_overrides(8, argv_v.data());
        CHECK(ov_off.ubatch_fit_nkv_explicit && !ov_off.ubatch_fit_nkv_value);
        CHECK(ov_off.spec_skip_prefill_taps_explicit && !ov_off.spec_skip_prefill_taps_value);
        CHECK(ov_off.spec_prefill_evict_explicit && ov_off.spec_prefill_evict_value == 0);
        CHECK(ov_off.mmproj_lazy_gpu_explicit && !ov_off.mmproj_lazy_gpu_value);

        const auto p_off = valinor_compute_plan(hw, m_q4, ov_off);
        CHECK(!p_off.ubatch_fit_nkv && p_off.ubatch_fit_nkv_from_user);
        CHECK(!p_off.spec_skip_prefill_taps && p_off.spec_skip_prefill_taps_from_user);
        CHECK(p_off.spec_prefill_evict_tokens == 0 && p_off.spec_prefill_evict_from_user);
        CHECK(!p_off.mmproj_lazy_gpu && p_off.mmproj_lazy_gpu_from_user);

        const std::string s_off = valinor_format_plan_summary(p_off, false);
        CHECK(s_off.find("ubatch_fit=ctx [user]") != std::string::npos);
        CHECK(s_off.find("skip_taps=off [user]") != std::string::npos);
        CHECK(s_off.find("spec_evict=off [user]") != std::string::npos);
        CHECK(s_off.find("mmproj=static-gpu [user]") != std::string::npos);

        common_params params_off;
        params_off.tensor_buft_overrides.assign(4, { nullptr, nullptr });
        valinor_autopilot_apply_params(p_off, params_off, ov_off);
        CHECK(!params_off.ubatch_fit_by_nkv);
        CHECK(!params_off.spec_skip_prefill_taps);
        CHECK(params_off.spec_prefill_evict_tokens == 0);
        CHECK(!params_off.mmproj_lazy_gpu);
    }

    // 2) Dual RX 7900 XTX (24+24 GiB) + 128 GB RAM + Qwen4-35B + DFlash2:
    //    At default 262K: ample VRAM -> spec_prefill_evict=0 (while ubatch_fit_nkv & skip_taps stay ON).
    //    At 512K: long context -> spec_prefill_evict auto-enables (16384)!
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));
        const auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);

        const auto p_262 = valinor_compute_plan(hw, m_q4, {});
        CHECK(p_262.active);
        CHECK(p_262.ubatch_fit_nkv);
        CHECK(p_262.spec_skip_prefill_taps);
        CHECK(p_262.spec_prefill_evict_tokens == 0);

        valinor_user_overrides ov_512;
        ov_512.ctx_explicit = true;
        ov_512.ctx_value    = 524288;
        const auto p_512 = valinor_compute_plan(hw, m_q4, ov_512);
        CHECK(p_512.active);
        CHECK(p_512.ubatch_fit_nkv);
        CHECK(p_512.spec_skip_prefill_taps);
        CHECK(p_512.spec_prefill_evict_tokens == 16384);
    }

    // 3) Hard RAM safety gate: tight 32 GB host (PARTIAL_ARENA) must NOT auto-enable mmproj_lazy_gpu or spec_prefill_evict
    //    (protects host expert arena), while zero-RAM-cost ubatch_fit_nkv and skip_taps remain ON.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 32 * 1024;
        hw.ram_avail_mib = 29 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 512));

        auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);
        m_q4.mmproj_path  = "/models/mmproj-BF16.gguf";
        m_q4.mmproj_bytes = 861ull * 1024ull * 1024ull;

        const auto p_tight = valinor_compute_plan(hw, m_q4, {});
        CHECK(p_tight.active);
        CHECK(p_tight.partial_arena_expected);
        CHECK(p_tight.ubatch_fit_nkv);
        CHECK(p_tight.spec_skip_prefill_taps);
        CHECK(p_tight.spec_prefill_evict_tokens == 0);
        CHECK(!p_tight.mmproj_lazy_gpu);
    }

    // 4) Unified APU (Strix Halo) & dense muse-glimmer do NOT auto-enable mmproj_lazy_gpu or spec_prefill_evict.
    {
        valinor_hw_snapshot hw_uma;
        hw_uma.probed        = true;
        hw_uma.ram_total_mib = 128 * 1024;
        hw_uma.ram_avail_mib = 110 * 1024;
        hw_uma.gpus.push_back(make_gpu(0, 0, 110501, 65536, 1024));
        auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);
        m_q4.mmproj_path  = "/models/mmproj-BF16.gguf";
        m_q4.mmproj_bytes = 861ull * 1024ull * 1024ull;
        const auto p_uma = valinor_compute_plan(hw_uma, m_q4, {});
        CHECK(p_uma.active);
        CHECK(p_uma.ubatch_fit_nkv);
        CHECK(!p_uma.mmproj_lazy_gpu);
        CHECK(p_uma.spec_prefill_evict_tokens == 0);

        valinor_hw_snapshot hw_dgpu;
        hw_dgpu.probed        = true;
        hw_dgpu.ram_total_mib = 128 * 1024;
        hw_dgpu.ram_avail_mib = 120 * 1024;
        hw_dgpu.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        const auto p_muse = valinor_compute_plan(hw_dgpu, make_muse_glimmer(14960, VALINOR_DRAFT_DFLASH2, 1792, 1955), {});
        CHECK(p_muse.active);
        CHECK(!p_muse.ubatch_fit_nkv);
        CHECK(!p_muse.mmproj_lazy_gpu);
        CHECK(p_muse.spec_prefill_evict_tokens == 0);
        CHECK(!p_muse.spec_skip_prefill_taps);
    }

    // 5) Multi-slot (--parallel 2) or LLAMA_DFLASH_NATIVE=0 disables auto spec_prefill_evict and skip_taps
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 56 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 1200));
        const auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_DFLASH2, 750);

        valinor_user_overrides ov_par;
        ov_par.parallel_explicit = true;
        ov_par.parallel_value    = 2;
        const auto p_par = valinor_compute_plan(hw, m_q4, ov_par);
        CHECK(p_par.active);
        CHECK(p_par.spec_prefill_evict_tokens == 0);
        CHECK(!p_par.spec_skip_prefill_taps);

        valinor_user_overrides ov_nonat;
        ov_nonat.dflash_native_off = true;
        const auto p_nonat = valinor_compute_plan(hw, m_q4, ov_nonat);
        CHECK(p_nonat.active);
        CHECK(p_nonat.spec_prefill_evict_tokens == 0);
        CHECK(!p_nonat.spec_skip_prefill_taps);
    }
}

static void test_multislot_auto_kv_unified() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 64 * 1024;
    hw.ram_avail_mib = 58 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 256));

    const auto m_q4 = make_qwen4_35b(32500, 2350, VALINOR_DRAFT_NONE, 0);

    // 1) Default (-np unset): single-slot (--parallel 1), set_kv_unified remains false
    {
        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, m_q4, ov);
        CHECK(plan.active);
        CHECK(plan.set_parallel_1);
        CHECK(!plan.set_kv_unified);
        CHECK(!plan.kv_unified_from_user);
    }

    // 2) Explicit -np 2 without -kvu: auto-enables --kv-unified and applies params.kv_unified = true
    {
        char arg0[] = "llama-server";
        char arg1[] = "-m";
        char arg2[] = "/models/Qwen4-35B.gguf";
        char arg3[] = "-np";
        char arg4[] = "2";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4 };
        const auto ov = valinor_parse_overrides(5, argv);
        CHECK(ov.parallel_explicit && ov.parallel_value == 2);
        CHECK(!ov.kv_unified_explicit);

        const auto plan = valinor_compute_plan(hw, m_q4, ov);
        CHECK(plan.active);
        CHECK(plan.set_kv_unified);
        CHECK(!plan.kv_unified_from_user);
        const std::string sum = valinor_format_plan_summary(plan, true);
        CHECK(sum.find("kv_unified=on [auto]") != std::string::npos);
        CHECK(sum.find("auto-enabling --kv-unified") != std::string::npos);
        CHECK(sum.find("--kv-unified") != std::string::npos);

        common_params params;
        params.n_parallel = 2;
        params.kv_unified = false;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.n_parallel == 2);
        CHECK(params.kv_unified == true);
    }

    // 3) Explicit -np 2 --no-kv-unified: respects user override, does not force kv_unified, emits warning
    {
        char arg0[] = "llama-server";
        char arg1[] = "-m";
        char arg2[] = "/models/Qwen4-35B.gguf";
        char arg3[] = "-np";
        char arg4[] = "2";
        char arg5[] = "--no-kv-unified";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5 };
        const auto ov = valinor_parse_overrides(6, argv);
        CHECK(ov.parallel_explicit && ov.parallel_value == 2);
        CHECK(ov.kv_unified_explicit && !ov.kv_unified_value);

        const auto plan = valinor_compute_plan(hw, m_q4, ov);
        CHECK(plan.active);
        CHECK(!plan.set_kv_unified);
        CHECK(plan.kv_unified_from_user);
        const std::string sum = valinor_format_plan_summary(plan, false);
        CHECK(sum.find("kv_unified=off [user]") != std::string::npos);
        CHECK(sum.find("disables sparse pos_mode") != std::string::npos);

        common_params params;
        params.n_parallel = 2;
        params.kv_unified = false;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.kv_unified == false);
    }

    // 4) Explicit -np 2 -kvu: reflects user override cleanly without auto-enable note
    {
        char arg0[] = "llama-server";
        char arg1[] = "-m";
        char arg2[] = "/models/Qwen4-35B.gguf";
        char arg3[] = "-np";
        char arg4[] = "2";
        char arg5[] = "-kvu";
        char * argv[] = { arg0, arg1, arg2, arg3, arg4, arg5 };
        const auto ov = valinor_parse_overrides(6, argv);
        CHECK(ov.kv_unified_explicit && ov.kv_unified_value);

        const auto plan = valinor_compute_plan(hw, m_q4, ov);
        CHECK(plan.active);
        CHECK(plan.set_kv_unified);
        CHECK(plan.kv_unified_from_user);
        const std::string sum = valinor_format_plan_summary(plan, false);
        CHECK(sum.find("kv_unified=on [user]") != std::string::npos);
        CHECK(sum.find("auto-enabling --kv-unified") == std::string::npos);
    }
}

static void test_concurrency_deadline_and_mmproj_ttl() {
    valinor_hw_snapshot hw;
    hw.probed        = true;
    hw.ram_total_mib = 128 * 1024;
    hw.ram_avail_mib = 120 * 1024;
    hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
    hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

    const auto m_muse = make_muse_glimmer(14960, VALINOR_DRAFT_DFLASH2, 1792, 1955);

    // 1) Default single-slot (--parallel 1): decode_deadline_ms stays 0 (zero single-stream impact)
    {
        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, m_muse, ov);
        CHECK(plan.active);
        CHECK(plan.decode_deadline_ms == 0);
        CHECK(!plan.decode_deadline_from_user);
        CHECK(plan.mmproj_gpu_ttl_sec == 0);

        common_params params;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.decode_deadline_ms == 0);
    }

    // 2) Multi-slot (--parallel 4): auto-enables decode_deadline_ms = 200
    {
        const char * argv_c[] = { "llama-server", "-m", "/tmp/muse.gguf", "--parallel", "4" };
        std::vector<char *> argv_v(5);
        for (int i = 0; i < 5; ++i) argv_v[i] = const_cast<char *>(argv_c[i]);
        const auto ov = valinor_parse_overrides(5, argv_v.data());
        CHECK(ov.parallel_explicit && ov.parallel_value == 4);
        CHECK(!ov.decode_deadline_ms_explicit);

        const auto plan = valinor_compute_plan(hw, m_muse, ov);
        CHECK(plan.active);
        CHECK(plan.decode_deadline_ms == 200);
        CHECK(!plan.decode_deadline_from_user);
        const std::string sum = valinor_format_plan_summary(plan, true);
        CHECK(sum.find("decode_deadline=200ms [auto]") != std::string::npos);
        CHECK(sum.find("--decode-deadline-ms 200") != std::string::npos);

        common_params params;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.decode_deadline_ms == 200);
    }

    // 3) Explicit --decode-deadline-ms 0 disables preemption even when --parallel > 1
    {
        const char * argv_c[] = { "llama-server", "-m", "/tmp/muse.gguf", "-np", "4", "--decode-deadline-ms", "0" };
        std::vector<char *> argv_v(7);
        for (int i = 0; i < 7; ++i) argv_v[i] = const_cast<char *>(argv_c[i]);
        const auto ov = valinor_parse_overrides(7, argv_v.data());
        CHECK(ov.decode_deadline_ms_explicit && ov.decode_deadline_ms_value == 0);

        const auto plan = valinor_compute_plan(hw, m_muse, ov);
        CHECK(plan.active);
        CHECK(plan.decode_deadline_ms == 0);
        CHECK(plan.decode_deadline_from_user);
        CHECK(valinor_format_plan_summary(plan, false).find("decode_deadline=off [user]") != std::string::npos);

        common_params params;
        params.decode_deadline_ms = 0;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.decode_deadline_ms == 0);
    }

    // 4) Dense Muse + --mmproj-lazy-gpu + --parallel 4 auto-sets mmproj_gpu_ttl_sec = 10; explicit --mmproj-gpu-ttl overrides
    {
        const char * argv_c[] = { "llama-server", "-m", "/tmp/muse.gguf", "-np", "4", "--mmproj-lazy-gpu" };
        std::vector<char *> argv_v(6);
        for (int i = 0; i < 6; ++i) argv_v[i] = const_cast<char *>(argv_c[i]);
        const auto ov = valinor_parse_overrides(6, argv_v.data());
        const auto plan = valinor_compute_plan(hw, m_muse, ov);
        CHECK(plan.active);
        CHECK(plan.mmproj_lazy_gpu);
        CHECK(plan.mmproj_gpu_ttl_sec == 10);
        CHECK(!plan.mmproj_gpu_ttl_from_user);

        common_params params;
        valinor_autopilot_apply_params(plan, params, ov);
        CHECK(params.mmproj_gpu_ttl_sec == 10);

        const char * argv_u[] = { "llama-server", "-m", "/tmp/muse.gguf", "-np", "4", "--mmproj-lazy-gpu", "--mmproj-gpu-ttl", "30" };
        std::vector<char *> argv_uv(8);
        for (int i = 0; i < 8; ++i) argv_uv[i] = const_cast<char *>(argv_u[i]);
        const auto ov_u = valinor_parse_overrides(8, argv_uv.data());
        CHECK(ov_u.mmproj_gpu_ttl_explicit && ov_u.mmproj_gpu_ttl_value == 30);
        const auto plan_u = valinor_compute_plan(hw, m_muse, ov_u);
        CHECK(plan_u.mmproj_gpu_ttl_sec == 30 && plan_u.mmproj_gpu_ttl_from_user);
    }
}

static void test_nemotron_cascade3_matrix_and_tp() {
    // 1) Windows 1x RX 9070 XT (16 GiB) + Ryzen 610M iGPU + 64 GiB RAM (IQ4_NL_M)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 48 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 100306, 512, 128));    // 610M iGPU
        hw.gpus.push_back(make_gpu(1, 1, 120001, 16304, 1500)); // RX 9070 XT (14804 MiB free)

        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, make_cascade3(15758, 2257), ov);
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.set_hip_visible);
        CHECK(plan.hip_visible_value == "1");
        CHECK(plan.device_name == "ROCm0");
        CHECK(plan.add_cpu_moe);
        CHECK(plan.n_ctx == 262144);
        CHECK(plan.n_batch == 8192);
        CHECK(plan.n_ubatch == 8192);
        CHECK(plan.cache_reserve_mib == 768);
        CHECK(!plan.kv_host_sparse);
        CHECK(plan.host_tier_desc == "WIN_PAGE_CACHE");
        CHECK(plan.cache_ram_mib > 0);
        CHECK(find_env(plan, "GGML_CUDA_MOE_SHEXP_STREAM") == "0");
        CHECK(find_env(plan, "GGML_CUDA_SSM_SSD") == "1");
        CHECK(find_env(plan, "GGML_CUDA_SSM_CONV_BIAS_FUSE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_SSM_DT_FUSE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MAMBA2_POST_FUSE") == "1");
        CHECK(find_env(plan, "GGML_CUDA_NEMOCHONK_PREFILL_RING") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_FUSE_MERGE_REDUCE") == "1");
        CHECK(find_env(plan, "GGML_CPU_WIN_PIN") == "1");
        CHECK(find_env(plan, "GGML_CUDA_MOE_SMOOTH_SWAP") == "1");
    }

    // 2) Linux 2x RX 7900 XT (20 GiB each) + 128 GiB RAM -> auto TP=2 with BAR1 P2P & 8192 L2-optimal batch
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, make_cascade3(15758, 2257), ov);
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(!plan.same_gpu_tp);
        CHECK(plan.device_name == "ROCm0");
        CHECK(plan.tp_expert_pct0 == 50);
        CHECK(plan.n_ctx == 262144);
        CHECK(plan.n_batch == 8192);
        CHECK(plan.n_ubatch == 8192);
        CHECK(!plan.kv_host_sparse);
        CHECK(plan.host_tier_desc == "PIN_ALL");
        CHECK(find_env(plan, "LLAMA_TP") == "1");
        CHECK(find_env(plan, "GGML_TP_FP16") == "1");
        CHECK(find_env(plan, "GGML_TP_DECODE_P2P") == "1");
        CHECK(find_env(plan, "GGML_TP_PREFILL_P2P") == "1");
        CHECK(find_env(plan, "LLAMA_TP_EXPERT_VRAM") == "0");
        CHECK(find_env(plan, "GGML_CUDA_SSM_SSD") == "1");
    }

    // 2b) Cascade-3 + DFlash2 on 2x RX 7900 XT -> Q4_0 drafter + calibrated LLAMA_DFLASH_G + n_max=7
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 20464, 128));

        auto m = make_cascade3(15758, 2257);
        m.draft_kind  = VALINOR_DRAFT_DFLASH2;
        m.draft_bytes = 544ULL * 1024ULL * 1024ULL;
        const auto plan = valinor_compute_plan(hw, m, {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        CHECK(plan.spec_n_max == 7);
        CHECK(find_env(plan, "LLAMA_DFLASH_NT") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_HEAD_Q4") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_WEIGHT_Q4") == "1");
        CHECK(find_env(plan, "LLAMA_DFLASH_G") == "5.2,5.4,5.6,5.8,6.0,6.2,6.4,6.6");
    }

    // 3) Mixed 7900 XT (20 GiB) + 7900 XTX (24 GiB) -> auto-reorder XTX to rank 0, pct0 > 50
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 118 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

        valinor_user_overrides ov;
        const auto plan = valinor_compute_plan(hw, make_cascade3(18200, 5120), ov); // Q4_K_M
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.set_hip_visible);
        CHECK(plan.hip_visible_value == "1,0");
        CHECK(plan.tp_expert_pct0 >= 54 && plan.tp_expert_pct0 <= 58);
    }

    // 4) Tight 12 GiB & 8 GiB cards + tight 24 GiB RAM (PARTIAL_ARENA -> cache_ram=0)
    {
        valinor_hw_snapshot hw12;
        hw12.probed        = true;
        hw12.ram_total_mib = 24 * 1024;
        hw12.ram_avail_mib = 17 * 1024; // 17408 MiB avail, experts=18200 -> PARTIAL_ARENA
        hw12.gpus.push_back(make_gpu(0, 0, 110001, 12288, 1200)); // 11088 MiB free
        const auto p12 = valinor_compute_plan(hw12, make_cascade3(18200, 5120), {});
        CHECK(p12.active);
        CHECK(p12.n_ctx == 131072);
        CHECK(p12.n_batch == 4096);
        CHECK(p12.partial_arena_expected);
        CHECK(p12.cache_ram_mib == 0);

        valinor_hw_snapshot hw8;
        hw8.probed        = true;
        hw8.ram_total_mib = 32 * 1024;
        hw8.ram_avail_mib = 28 * 1024;
        hw8.gpus.push_back(make_gpu(0, 0, 110002, 8192, 600)); // 7592 MiB free
        const auto p8 = valinor_compute_plan(hw8, make_cascade3(15758, 2257), {});
        CHECK(p8.active);
        CHECK(p8.n_ctx == 65536);
        CHECK(p8.n_batch == 2048);
    }

    // 5) Multi-slot (--parallel 8) auto-enables --kv-unified and --decode-deadline-ms 200
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 48 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16304, 1500));

        const char * argv_c[] = { "llama-server", "-m", "/tmp/cascade3.gguf", "--parallel", "8" };
        std::vector<char *> argv_v(5);
        for (int i = 0; i < 5; ++i) argv_v[i] = const_cast<char *>(argv_c[i]);
        const auto ov = valinor_parse_overrides(5, argv_v.data());

        const auto plan = valinor_compute_plan(hw, make_cascade3(15758, 2257), ov);
        CHECK(plan.active);
        CHECK(plan.set_kv_unified);
        CHECK(plan.decode_deadline_ms == 200);
        CHECK(!plan.kv_host_sparse);
    }
}

static void test_reserve_and_oom_spare_safety_policy() {
    // 1) Issue #5 repro host: Linux 2x RX 7900 XTX (24 GiB each) + 64 GiB RAM + Qwen3.8 Q4_K_M + DFlash2
    //    Option 3: keep 32768 prefill batch, restore safe 1024 MiB reserve + 512 MiB OOM spare.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 60 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));
        hw.gpus.push_back(make_gpu(1, 1, 110000, 24560, 128));

        auto m = make_qwen38(49460, 6144, VALINOR_DRAFT_DFLASH2, 1100);
        m.ple_bytes = 35800ULL * 1024ULL * 1024ULL;
        const auto plan = valinor_compute_plan(hw, m, {});
        CHECK(plan.active);
        CHECK(plan.use_tp);
        CHECK(plan.n_batch == 32768 && plan.n_ubatch == 32768);
        CHECK(plan.cache_reserve_mib == 1024 && !plan.reserve_from_user);
        CHECK(plan.oom_spare_mib == 512 && !plan.oom_spare_from_user);
        CHECK(find_env(plan, "GGML_CUDA_MOE_CACHE_RESERVE_MB") == "1024");
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
        const std::string compact = valinor_format_plan_summary(plan, false);
        CHECK(compact.find("reserve=1024 MiB, spare=512 MiB") != std::string::npos);
    }

    // 2) Single-GPU 24 GiB Qwen3.8 also receives 512 MiB OOM spare (previously inherited C++ 0 on 1x GPU)
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 128 * 1024;
        hw.ram_avail_mib = 120 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 128));

        const auto plan = valinor_compute_plan(hw, make_qwen38(49460, 6144, VALINOR_DRAFT_DFLASH2, 1100), {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.cache_reserve_mib == 1024);
        CHECK(plan.oom_spare_mib == 512);
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "512");
    }

    // 3) Tight < 14 GiB GPU (12 GiB RX 7700 XT) gets 256 MiB spare; bleeding-edge user override (512 / 0) wins
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110001, 12272, 256));

        const auto plan = valinor_compute_plan(hw, make_qwen4_35b(32500, 2350), {});
        CHECK(plan.active);
        CHECK(plan.cache_reserve_mib == 1024);
        CHECK(plan.oom_spare_mib == 256);
        CHECK(find_env(plan, "GGML_CUDA_OOM_SPARE_MB") == "256");

        valinor_user_overrides ov_tune;
        ov_tune.reserve_env_explicit   = true;
        ov_tune.reserve_env_value      = 512;
        ov_tune.oom_spare_env_explicit = true;
        ov_tune.oom_spare_env_value    = 0;
        const auto p_tune = valinor_compute_plan(hw, make_qwen4_35b(32500, 2350), ov_tune);
        CHECK(p_tune.cache_reserve_mib == 512 && p_tune.reserve_from_user);
        CHECK(p_tune.oom_spare_mib == 0 && p_tune.oom_spare_from_user);
        CHECK(find_env(p_tune, "GGML_CUDA_MOE_CACHE_RESERVE_MB").empty());
        CHECK(find_env(p_tune, "GGML_CUDA_OOM_SPARE_MB").empty());
    }

    // 4) Batch-aware reserve scaling: Cascade-3 stays 768 MiB at default ub=8192, scales to 1024 if user sets -ub 16384
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 20464, 256));

        const auto p_def = valinor_compute_plan(hw, make_cascade3(15758, 2257), {});
        CHECK(p_def.n_ubatch == 8192);
        CHECK(p_def.cache_reserve_mib == 768);
        CHECK(p_def.oom_spare_mib == 512);

        valinor_user_overrides ov_big;
        ov_big.ubatch_explicit = true;
        ov_big.ubatch_value    = 16384;
        const auto p_big = valinor_compute_plan(hw, make_cascade3(15758, 2257), ov_big);
        CHECK(p_big.n_ubatch == 16384);
        CHECK(p_big.cache_reserve_mib == 1024);
        CHECK(p_big.oom_spare_mib == 512);
    }

    // 5) Dense muse-glimmer emits neither moe-cache reserve nor OOM spare
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 58 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));

        const auto p_dense = valinor_compute_plan(hw, make_muse_glimmer(14960), {});
        CHECK(p_dense.active);
        CHECK(p_dense.oom_spare_mib == 0);
        CHECK(find_env(p_dense, "GGML_CUDA_MOE_CACHE_RESERVE_MB").empty());
        CHECK(find_env(p_dense, "GGML_CUDA_OOM_SPARE_MB").empty());
    }
}

static void test_free_ram_margin_and_ssd_streaming() {
    constexpr uint64_t AGNES_EXP_MIB   = 62406; // ~60.9 GiB packed experts
    constexpr uint64_t AGNES_PLE_MIB   = 36621; // ~35.7 GiB PLE table
    constexpr uint64_t AGNES_DENSE_MIB = 5120;  // ~5.0 GiB dense weights
    const auto m_agnes = make_qwen38(AGNES_EXP_MIB, AGNES_DENSE_MIB, VALINOR_DRAFT_NONE, 0, AGNES_PLE_MIB);

    // 1) Windows 64 GiB host (61.7 GiB usable, 43.4 GiB currently free) + RX 9070 XT + Agnes 101.8 GiB:
    //    Selects WIN_ARENA with Direct-I/O host arena, enforces 15% free-RAM margin (6656 MiB), PLE on disk.
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 63200; // ~61.7 GiB
        hw.ram_avail_mib = 44490; // ~43.4 GiB
        hw.gpus.push_back(make_gpu(0, 0, 100306, 2021, 1500));
        hw.gpus.push_back(make_gpu(1, 1, 120001, 16191, 200));

        const auto plan = valinor_compute_plan(hw, m_agnes, {});
        CHECK(plan.active);
        CHECK(!plan.use_tp);
        CHECK(plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "WIN_ARENA");
        CHECK(plan.arena_margin_mib == 6656); // 15% of 43.4 GiB rounded down to 512 MiB
        CHECK(!plan.ple_in_ram && plan.emit_ple_ram_env);
        CHECK(plan.cache_ram_mib == 0);
        CHECK(plan.ctx_checkpoints == 4);
        CHECK(find_env(plan, "LLAMA_PLE_RAM") == "0");
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MB") == "auto");
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "6656");
        const std::string s = valinor_format_plan_summary(plan, false);
        CHECK(s.find("WIN_ARENA (margin 6656 MiB)") != std::string::npos);
        CHECK(s.find("RAM avail: 43.4/61.7 GiB") != std::string::npos);
    }

    // 2) Same 64 GiB Windows host under heavy desktop load vs idle 24 GiB host with the SAME 20 GiB free:
    //    Margin adapts strictly to currently free RAM (not total RAM), AND adds an active-pressure cushion
    //    when >25% of total RAM is occupied by other apps (capped so >= 75% of free RAM stays for the arena).
    {
        valinor_hw_snapshot hw_busy64;
        hw_busy64.probed        = true;
        hw_busy64.is_windows    = true;
        hw_busy64.ram_total_mib = 64 * 1024;
        hw_busy64.ram_avail_mib = 20 * 1024; // 44 GiB actively in use by other apps!
        hw_busy64.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
        const auto p_busy64 = valinor_compute_plan(hw_busy64, m_agnes, {});
        CHECK(p_busy64.active && p_busy64.partial_arena_expected);
        CHECK(p_busy64.host_tier_desc == "WIN_ARENA");
        CHECK(p_busy64.arena_margin_mib == 4608); // 3072 (15%) + 1536 pressure cushion <= 5120 (25% cap)
        CHECK(p_busy64.ctx_checkpoints == 2);     // < 36 GiB avail -> tighter checkpoints

        valinor_hw_snapshot hw_idle24 = hw_busy64;
        hw_idle24.ram_total_mib = 24 * 1024;
        hw_idle24.ram_avail_mib = 20 * 1024; // only 4 GiB in use (17% <= 25%)
        const auto p_idle24 = valinor_compute_plan(hw_idle24, m_agnes, {});
        CHECK(p_idle24.active && p_idle24.partial_arena_expected);
        CHECK(p_idle24.arena_margin_mib == 3072); // pure 15% of 20 GiB free, no active-pressure boost
        CHECK(p_busy64.arena_margin_mib > p_idle24.arena_margin_mib);

        // Same 64 GiB host with only 10 GiB free: scales down so arena still keeps ~8 GiB (never frozen at 6+ GiB!)
        valinor_hw_snapshot hw_low64 = hw_busy64;
        hw_low64.ram_avail_mib = 10 * 1024;
        const auto p_low64 = valinor_compute_plan(hw_low64, m_agnes, {});
        CHECK(p_low64.active && p_low64.partial_arena_expected);
        CHECK(p_low64.arena_margin_mib == 2560); // 25% cap of 10 GiB free -> leaves 7.5 GiB for arena
        CHECK(p_low64.arena_margin_mib < p_busy64.arena_margin_mib);
    }

    // 3) RAM-limited 32 GiB Windows host (22 GiB free and 12 GiB free) streaming Agnes 101.8 GiB
    {
        valinor_hw_snapshot hw32;
        hw32.probed        = true;
        hw32.is_windows    = true;
        hw32.ram_total_mib = 32 * 1024;
        hw32.ram_avail_mib = 22 * 1024;
        hw32.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
        const auto p22 = valinor_compute_plan(hw32, m_agnes, {});
        CHECK(p22.active && p22.host_tier_desc == "WIN_ARENA");
        CHECK(p22.arena_margin_mib == 3072); // 15% of 22 GiB = 3379 -> 3072 (in_use=10G, excess=2G -> +0)
        CHECK(find_env(p22, "GGML_CUDA_MOE_ARENA_MB") == "auto");
        CHECK(find_env(p22, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "3072");

        hw32.ram_avail_mib = 12 * 1024; // 20 GiB actively used
        const auto p12 = valinor_compute_plan(hw32, m_agnes, {});
        CHECK(p12.active && p12.host_tier_desc == "WIN_ARENA");
        CHECK(p12.arena_margin_mib == 2560); // 2048 + 512 pressure cushion <= 3072 (25% cap)
        CHECK(p12.arena_margin_mib < p22.arena_margin_mib);
    }

    // 4) Ultra-low currently-free RAM (3 GiB free on 16 GiB Windows): margin scales down below 2048 and warns
    {
        valinor_hw_snapshot hw_tiny;
        hw_tiny.probed        = true;
        hw_tiny.is_windows    = true;
        hw_tiny.ram_total_mib = 16 * 1024;
        hw_tiny.ram_avail_mib = 3 * 1024;
        hw_tiny.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));
        const auto p_tiny = valinor_compute_plan(hw_tiny, m_agnes, {});
        CHECK(p_tiny.active && p_tiny.partial_arena_expected);
        CHECK(p_tiny.arena_margin_mib == 1024); // avail/3 = 1024, never consumes 100% of free RAM
        CHECK(p_tiny.warnings.size() >= 2);     // partial arena note + low free RAM warning
    }

    // 5) Explicit Windows user overrides for GGML_CUDA_MOE_ARENA_MARGIN_MB & GGML_CUDA_MOE_ARENA_MB are respected
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = true;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 42 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 120001, 16191, 400));

        valinor_user_overrides ov;
        ov.margin_env_explicit   = true;
        ov.margin_env_value      = 8192;
        ov.arena_mb_env_explicit = true;
        const auto plan = valinor_compute_plan(hw, m_agnes, ov);
        CHECK(plan.active && plan.partial_arena_expected);
        CHECK(plan.arena_margin_mib == 8192 && plan.margin_from_user);
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB").empty());
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MB").empty());
        CHECK(valinor_format_plan_summary(plan, false).find("margin 8192 MiB [user]") != std::string::npos);
    }

    // 6) Linux busy 64 GiB host (only 20 GiB free, 44 GiB in use) streaming Agnes: scales from currently free RAM
    {
        valinor_hw_snapshot hw;
        hw.probed        = true;
        hw.is_windows    = false;
        hw.ram_total_mib = 64 * 1024;
        hw.ram_avail_mib = 20 * 1024;
        hw.gpus.push_back(make_gpu(0, 0, 110000, 24560, 256));
        const auto plan = valinor_compute_plan(hw, m_agnes, {});
        CHECK(plan.active && plan.partial_arena_expected);
        CHECK(plan.host_tier_desc == "PARTIAL_ARENA");
        CHECK(plan.arena_margin_mib == 3584); // 2048 (11% of 20G) + 1536 pressure cushion <= 4096 (20% cap)
        CHECK(find_env(plan, "GGML_CUDA_MOE_ARENA_MARGIN_MB") == "3584");
    }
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
    test_non_valinor_arch_untouched();
    test_borderline_64gb_margin_nudge();
    test_overrides_and_apply_params_sentinels();
    test_gguf_probe_and_companion_discovery();
    test_windows_9070xt_with_igpu();
    test_dual_rdna4_tp_and_pci_classifier();
    test_unusual_ram_capacities_linux_and_windows();
    test_gpu_matrix_rdna2_rdna3_strix_rdna4_and_same_gpu_tp();
    test_user_override_reflection_and_partial_arena_margin();
    test_nextgen_perf_autopilot_profile();
    test_muse_glimmer_quants_and_tp();
    test_ple_ram_accounting_and_cache_ram_eviction();
    test_kv_host_sparse_autopilot_policy();
    test_dynamic_prefill_vram_autopilot_policy();
    test_multislot_auto_kv_unified();
    test_concurrency_deadline_and_mmproj_ttl();
    test_nemotron_cascade3_matrix_and_tp();
    test_reserve_and_oom_spare_safety_policy();
    test_free_ram_margin_and_ssd_streaming();

    if (g_failed != 0) {
        std::fprintf(stderr, "test-valinor-autopilot: %d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test-valinor-autopilot: all checks PASSED\n");
    return 0;
}
