// ingine-serve: the OpenAI-compatible chat completions server (flags and defaults of `python -m ingine.server`).
#include "engine/fake_generator.h"
#include "engine/log.h"
#include "image/image.h"
#include "ingine/generator.h"
#include "serve/chat_server.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

int g_stop_pipe[2] = {-1, -1};

void handle_signal(int) {
  const char c = 's';
  (void)!::write(g_stop_pipe[1], &c, 1);
}

// tokenizer_config.json "model_max_length" (the Python server's fallback context limit), else 1 << 20.
int tokenizer_max_length(const std::filesystem::path& model_dir) {
  std::ifstream in(model_dir / "tokenizer_config.json");
  if (!in) return 1 << 20;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
      return int(std::min<double>(it->get<double>(), 2147483647.0));
    }
  } catch (const nlohmann::json::exception&) {
  }
  return 1 << 20;
}

// Sampling of requests that omit temperature / top_p / top_k: generation_config.json's values where present,
// else ingine's defaults (temperature 1, no top-p, no top-k).
ingine::model::Sampling generation_defaults(const std::filesystem::path& model_dir) {
  ingine::model::Sampling s;
  std::ifstream in(model_dir / "generation_config.json");
  if (!in) return s;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) s.temperature = it->get<float>();
    if (auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) s.top_p = it->get<float>();
    if (auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) s.top_k = std::max(0, it->get<int>());
  } catch (const nlohmann::json::exception&) {
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", ablation, backend = "fast", model_id, log_level = "INFO";
  int port = 8003, max_ctx = 65536, max_queue = 4, max_model_len = 0, park_mb = -1, prefill_chunk = 3072;
  int short_slot_ctx = -1, read_yield_chunk = -1, read_yield_share = -1;
  int batch_slots = -1, slot_ctx = -1, vram_floor_mib = -1;
  int park_host_mb = 0, prefix_cache_mb = 0;
  bool embed_host = false;
  int prefill_stage_mib = 0;
  std::string expert_plan;
  bool engine = false, fake = false, dense_fp8 = false, kv_fp8 = false, spec = false, no_vision = false;
  bool kv_v4 = false, kv_k4 = false, prefill_overlap = false;
  std::string dflash2_dir;
  bool suffix_draft = false, elastic_kv = false, profile_spec = false, profile_experts = false;
  int spec_shortlist_rows = 32768;
  int image_max_tokens = 4096, max_images = 16, max_image_tokens = 32768;
  double spec_threshold = 0.8, fake_delay = 0.02;
  // sampling defaults; negative: from generation_config.json
  double temperature = -1, top_p = -1;
  int top_k = -1;

  ingine::serve::ArgParser ap("ingine-serve", "OpenAI-compatible chat completions server for ingine.");
  ap.option("--model-dir", "", "checkpoint dir (tokenizer + chat template)", &model_dir, {}, true);
  ap.option("--host", "", "", &host);
  ap.option("--port", "", "", &port);
  ap.flag("--engine", "serve the model with ingine", &engine);
  ap.flag("--fake", "serve canned outputs (FakeGenerator)", &fake);
  ap.exclusive({"--engine", "--fake"}, true);
  ap.option("--ablation", "", "ablation file (safetensors) applied at every visit", &ablation);
  ap.option("--max-ctx", "", "positions held by the full-attention caches", &max_ctx);
  ap.option("--backend", "{fast}", "decode step implementation", &backend, {"fast"});
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections and head (row scales)", &dense_fp8);
  ap.flag("--spec", "DSpark speculative decoding (mtp.safetensors drafter)", &spec);
  ap.flag("--suffix-draft", "look up exact history continuations during greedy speculative decoding", &suffix_draft);
  ap.option("--dflash2", "DIR", "DFlash2 drafter checkpoint directory (with --spec)", &dflash2_dir);
  ap.flag("--profile-spec", "measure verify and draft phases with CUDA events", &profile_spec);
  ap.flag("--profile-experts", "record actual GPU and host expert routes during verification", &profile_experts);
  ap.option("--draft-shortlist", "", "number of ranked DSpark head rows (1..32768)", &spec_shortlist_rows);
  ap.flag("--elastic-kv", "map full-attention KV pages on demand in device memory", &elastic_kv);
  ap.flag("--kv-fp8", "FP8 E4M3 full-attention KV caches (half the memory; needed for 262144 positions on 32 GB)",
          &kv_fp8);
  ap.flag("--kv-v4", "FP8 global keys and compact 4-bit global values (experimental)", &kv_v4);
  ap.flag("--kv-k4", "compact 4-bit global keys and values (K4/V4)", &kv_k4);
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--park-mb", "",
            "device memory (MiB) for conversations displaced by another one, released when memory runs short, "
            "0 = off (default: min(3072, free memory after start-up - 4096))",
            &park_mb);
  ap.option("--park-host-mb", "", "pinned host RAM (MiB) for displaced conversation checkpoints (0: off)",
            &park_host_mb);
  ap.option("--prefix-cache-mb", "",
            "pinned host RAM (MiB) for shared-prefix snapshots: prompts that start like a recent one prefill only "
            "the rest (0: off)",
            &prefix_cache_mb);
  ap.option("--prefill-chunk", "", "tokens per prefill chunk (1..4096; larger chunks use more scratch)",
            &prefill_chunk);
  ap.option("--batch-slots", "",
            "requests decoded at once (1 = one at a time; env INGINE_BATCH_SLOTS): the others ride along in the main "
            "request's verify calls with their own caches, mapped from free VRAM while they run",
            &batch_slots);
  ap.option("--slot-ctx", "", "longest prompt plus answer of a rider request (default 32768; env INGINE_SLOT_CTX)",
            &slot_ctx);
  ap.option("--vram-floor-mib", "", "free VRAM (NVML view) that rider admission keeps (default 450; env "
            "INGINE_VRAM_FLOOR_MIB)", &vram_floor_mib);
  ap.option("--short-slot-ctx", "",
            "older form of --batch-slots 2 --slot-ctx N (0 = off; env INGINE_SHORT_SLOT_CTX)",
            &short_slot_ctx);
  ap.option("--read-yield-chunk", "",
            "prefill chunk rows while riders are served between the chunks of a long prefill (default 2048; env "
            "INGINE_READ_YIELD_CHUNK)",
            &read_yield_chunk);
  ap.option("--read-yield-share", "",
            "percentage of previous long-prefill chunk wall time budgeted to the short slot (1..90, default 25; "
            "env INGINE_READ_YIELD_SHARE)",
            &read_yield_share);
  ap.flag("--embed-host", "keep the token embedding table (0.93 GB) in pinned host memory (RTX 5080 port)", &embed_host);
  ap.option("--expert-plan", "", "routed-expert placement JSON: hot (VRAM), host-tier and pruned experts per layer",
            &expert_plan);
  ap.option("--prefill-stage-mib", "", "VRAM (MiB) to stage host-resident experts during long prefills (0: off)",
            &prefill_stage_mib);
  ap.flag("--prefill-overlap", "overlap staged expert copies with each visit's attention", &prefill_overlap);
  ap.flag("--no-vision", "text only: do not load the vision tower (saves 0.6 GB) and reject requests with images",
          &no_vision);
  ap.option("--image-max-tokens", "",
            "tokens of one image (one per 40x40 pixels); a larger image is reduced to fit (at most 10609)",
            &image_max_tokens);
  ap.option("--max-images", "", "images accepted in one request", &max_images);
  ap.option("--max-image-tokens", "", "image tokens accepted in one request", &max_image_tokens);
  ap.option("--fake-delay", "", "seconds per fake token", &fake_delay);
  ap.option("--model-id", "", "model name reported by the API (default: generator.model_id)", &model_id);
  ap.option("--max-queue", "", "requests allowed to wait behind the running one", &max_queue);
  ap.option("--max-model-len", "",
            "context limit (default: generator.max_model_len or tokenizer model_max_length)", &max_model_len);
  ap.option("--log-level", "", "", &log_level);
  ap.option("--temperature", "", "temperature of requests that omit it (default: generation_config.json, else 1)",
            &temperature);
  ap.option("--top-p", "", "top_p of requests that omit it (default: generation_config.json, else 1)", &top_p);
  ap.option("--top-k", "", "top_k of requests that omit it, 0 = off (default: generation_config.json, else 0)",
            &top_k);
  ap.parse(argc, argv);
  if (profile_experts && !spec) {
    std::cerr << "ingine-serve: --profile-experts requires --spec\n";
    return 2;
  }
  if ((suffix_draft && !spec) || spec_shortlist_rows < 1 || spec_shortlist_rows > 32768) {
    std::cerr << "ingine-serve: --suffix-draft requires --spec, and --draft-shortlist must be in 1..32768\n";
    return 2;
  }
  if (park_host_mb < 0) {
    std::cerr << "ingine-serve: error: --park-host-mb must be at least 0\n";
    return 2;
  }
  if (image_max_tokens < 1 || image_max_tokens > ingine::image::MAX_TOKENS || max_images < 0 || max_image_tokens < 0) {
    std::cerr << "ingine-serve: error: --image-max-tokens must be in [1, " << ingine::image::MAX_TOKENS
              << "] and --max-images, --max-image-tokens at least 0\n";
    return 2;
  }
  if (temperature > 2 || top_p == 0 || top_p > 1) {
    std::cerr << "ingine-serve: error: --temperature must be in [0, 2] and --top-p in (0, 1]\n";
    return 2;
  }
  if (short_slot_ctx < 0) {
    const char* e = std::getenv("INGINE_SHORT_SLOT_CTX");
    short_slot_ctx = e ? std::atoi(e) : 0;
  }
  auto env_int = [](const char* name, int fallback) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : fallback;
  };
  if (batch_slots < 0) batch_slots = env_int("INGINE_BATCH_SLOTS", short_slot_ctx > 0 ? 2 : 1);
  if (slot_ctx < 0) slot_ctx = env_int("INGINE_SLOT_CTX", short_slot_ctx > 0 ? short_slot_ctx : 32768);
  if (vram_floor_mib < 0) vram_floor_mib = env_int("INGINE_VRAM_FLOOR_MIB", 450);
  if (batch_slots < 1 || batch_slots > 7 || slot_ctx < 2048 || vram_floor_mib < 0) {
    std::cerr << "ingine-serve: error: --batch-slots must be in 1..7, --slot-ctx >= 2048, --vram-floor-mib >= 0\n";
    return 2;
  }
  if (read_yield_chunk < 0) {
    const char* e = std::getenv("INGINE_READ_YIELD_CHUNK");
    read_yield_chunk = e ? std::atoi(e) : 2048;
  }
  if (read_yield_share < 0) {
    const char* e = std::getenv("INGINE_READ_YIELD_SHARE");
    read_yield_share = e ? std::atoi(e) : 25;
  }
  if ((short_slot_ctx != 0 && short_slot_ctx < 64) || read_yield_chunk < 16 || read_yield_share < 1 ||
      read_yield_share > 90) {
    std::cerr << "ingine-serve: error: --short-slot-ctx must be 0 or >= 64, --read-yield-chunk >= 16, "
                 "and --read-yield-share in 1..90\n";
    return 2;
  }

  auto& log = ingine::engine::server_log();
  if (!ingine::engine::set_log_level(log_level)) {
    std::cerr << "ingine-serve: error: unknown level: '" << log_level << "'\n";
    return 2;
  }
  std::signal(SIGPIPE, SIG_IGN);

  try {
    const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(model_dir);
    std::unique_ptr<ingine::model::Generator> generator;
    if (fake) {
      generator = std::make_unique<ingine::engine::FakeGenerator>(
          fmt.tokenizer(), "Inkling-2-Mini-fake", tokenizer_max_length(model_dir), ingine::engine::FakeGenerator::Responder{},
          fake_delay);
    } else {
#ifdef INGINE_WITH_MODEL
      ingine::model::RuntimeOptions options;
      options.model_dir = model_dir;
      options.ablation = ablation;
      options.max_ctx = max_ctx;
      options.dense_fp8 = dense_fp8;
      options.kv_fp8 = kv_fp8 || kv_v4 || kv_k4;
      options.kv_v4 = kv_v4 || kv_k4;
      options.kv_k4 = kv_k4;
      options.elastic_kv = elastic_kv;
      options.spec = spec;
      options.suffix_draft = suffix_draft;
    if (!dflash2_dir.empty()) options.dflash2_dir = dflash2_dir;
      options.profile_spec = profile_spec;
      options.profile_experts = profile_experts;
      options.spec_shortlist_rows = spec_shortlist_rows;
      options.spec_threshold = float(spec_threshold);
      options.park_mb = park_mb;
      options.park_host_mb = park_host_mb;
      options.prefix_cache_mb = std::max(0, prefix_cache_mb);
      options.vision = !no_vision;
      options.prefill_chunk = prefill_chunk;
      options.embed_host = embed_host;
      options.expert_plan = expert_plan;
      options.prefill_stage_mib = prefill_stage_mib;
      options.prefill_overlap = prefill_overlap;
      options.batch_slots = batch_slots;
      options.slot_ctx = slot_ctx;
      options.vram_floor_mib = vram_floor_mib;
      options.read_yield_chunk = read_yield_chunk;
      options.read_yield_share = read_yield_share;
      generator = ingine::model::make_generator(options);
#else
      log.critical("--engine: this ingine-serve was built without ingine_model (src/model)");
      return 1;
#endif
    }

    ingine::serve::ServerOptions server_options;
    server_options.max_queue = max_queue;
    server_options.max_model_len = max_model_len;
    server_options.model_id = model_id;
    server_options.sampling = generation_defaults(model_dir);
    if (temperature >= 0) server_options.sampling.temperature = float(temperature);
    if (top_p >= 0) server_options.sampling.top_p = float(top_p);
    if (top_k >= 0) server_options.sampling.top_k = top_k;
    server_options.images.enabled = !no_vision;
    server_options.images.limits.max_tokens = image_max_tokens;
    server_options.images.max_images = max_images;
    server_options.images.max_total_tokens = max_image_tokens;
    log.info("default sampling: temperature {} top_p {} top_k {}", server_options.sampling.temperature,
             server_options.sampling.top_p, server_options.sampling.top_k);
    ingine::serve::ChatServer server(*generator, fmt, server_options);
    if (!server.bind(host, port)) {
      log.critical("cannot bind {}:{}", host, port);
      return 1;
    }

    if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    log.info("image input: {}", !no_vision && generator->supports_images()
                                    ? fmt::format("on (at most {} tokens per image, {} images and {} image tokens per request)",
                                                  image_max_tokens, max_images, max_image_tokens)
                                    : std::string("off"));
    log.info("serving {} on http://{}:{}/v1", server.model_id(), host, server.port());
    bool listened = true;
    std::thread listener([&] {
      listened = server.listen();
      handle_signal(0);  // the accept loop ended on its own: wake the main thread
    });
    char c;
    while (::read(g_stop_pipe[0], &c, 1) < 0 && errno == EINTR) {
    }
    server.stop();
    listener.join();
    if (!listened) {
      log.critical("listen failed on {}:{}", host, server.port());
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    log.critical("{}", e.what());
    return 1;
  }
}
