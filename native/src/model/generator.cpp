// The Generator (engine.Engine): one resident model, one request at a time. Prefill runs in chunks through
// the Prefiller; plain decoding replays the width-1 graph per token, pipelined (each step's input token
// stays on the device, the host launches the next step before it reads the current token); with
// options.spec the speculative loop (SpecLoop) drafts with DSpark and verifies with the width-2/4/8 graphs.
// A prompt that extends the tokens already in the state only prefills the new suffix; any other prompt
// starts from an empty state.
#include "ingine/generator.h"

#include "core/arena.h"
#include "core/device.h"
#include "kernels/head/head.h"
#include "model/drafter.h"
#include "model/dflash2.h"
#include "model/prefill.h"
#include "model/runtime.h"
#include "model/spec.h"
#include "model/vision.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ingine::model {
namespace {

namespace head = kernels::head;

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

const RuntimeOptions& without_spec(const RuntimeOptions& options) {
  if (options.spec) throw std::invalid_argument("make_generator over given weights: spec needs the model directory");
  return options;
}

// 128-bit content + vision-preprocess identity hash for host RAM image-embedding LRU cache (Strata #6780).
struct ImageEmbedKey {
  std::uint64_t a = 0, b = 0;
  bool operator==(const ImageEmbedKey& o) const = default;
};
struct ImageEmbedKeyHash {
  std::size_t operator()(const ImageEmbedKey& k) const noexcept {
    return std::size_t(k.a ^ (k.b * 0x9E3779B97F4A7C15ull));
  }
};

ImageEmbedKey image_embed_key(const PromptImage& img) {
  std::uint64_t h1 = 14695981039346656037ull;
  std::uint64_t h2 = 0x6A09E667F3BCC909ull;
  auto mix_word = [&](std::uint64_t w) {
    h2 ^= w * 0x9E3779B97F4A7C15ull;
    h2 = ((h2 << 31) | (h2 >> 33)) * 0xBF58476D1CE4E5B9ull;
  };
  auto mix_bytes = [&](const void* p, std::size_t n) {
    const auto* bytes = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h1 ^= bytes[i];
      h1 *= 1099511628211ull;
    }
  };
  // Include preprocess identity (tile geometry + hidden dim + RGB shape) so incompatible outputs never collide.
  const std::uint32_t meta[4] = {1u, std::uint32_t(img.height), std::uint32_t(img.width), std::uint32_t(VISION_OUT)};
  mix_bytes(meta, sizeof(meta));
  mix_word((std::uint64_t(meta[0]) << 32) | meta[3]);
  mix_word((std::uint64_t(meta[1]) << 32) | meta[2]);
  const std::uint8_t* rgb = img.rgb->data();
  const std::size_t n = img.rgb->size();
  mix_bytes(rgb, n);
  for (std::size_t i = 0; i < n; i += 8) {
    std::uint64_t w = 0;
    std::memcpy(&w, rgb + i, std::min<std::size_t>(8, n - i));
    mix_word(w);
  }
  mix_word(std::uint64_t(n));
  h2 ^= h2 >> 29;
  h2 *= 0xBF58476D1CE4E5B9ull;
  h2 ^= h2 >> 32;
  return ImageEmbedKey{h1, h2};
}

// Byte-capped host RAM LRU cache for encoded vision embeddings (BF16 [tokens, HIDDEN]).
// Bounded by INGINE_IMAGE_EMBED_CACHE_MB (default 512 MiB; 0 disables). Zero GPU VRAM cost.
class ImageEmbedCache {
 public:
  ImageEmbedCache() {
    const char* e = std::getenv("INGINE_IMAGE_EMBED_CACHE_MB");
    const long mb = e ? std::atol(e) : 512;
    cap_ = mb > 0 ? std::size_t(mb) * 1024 * 1024 : 0;
  }

  bool enabled() const noexcept { return cap_ > 0; }
  bool fits(std::size_t bytes) const noexcept { return cap_ > 0 && bytes <= cap_; }

  std::shared_ptr<const std::vector<std::uint16_t>> get(const ImageEmbedKey& k) {
    auto it = map_.find(k);
    if (it == map_.end()) return nullptr;
    it->second.tick = ++tick_;
    return it->second.emb;
  }

  void put(const ImageEmbedKey& k, std::shared_ptr<const std::vector<std::uint16_t>> emb) {
    if (!emb) return;
    const std::size_t bytes = emb->size() * sizeof(std::uint16_t);
    if (cap_ == 0 || bytes > cap_ || map_.contains(k)) return;
    while (used_ + bytes > cap_ && !map_.empty()) {
      auto old = map_.begin();
      for (auto it = map_.begin(); it != map_.end(); ++it)
        if (it->second.tick < old->second.tick) old = it;
      used_ -= old->second.emb->size() * sizeof(std::uint16_t);
      map_.erase(old);
    }
    map_.emplace(k, Entry{std::move(emb), ++tick_});
    used_ += bytes;
  }

 private:
  struct Entry {
    std::shared_ptr<const std::vector<std::uint16_t>> emb;
    std::uint64_t tick = 0;
  };
  std::unordered_map<ImageEmbedKey, Entry, ImageEmbedKeyHash> map_;
  std::size_t cap_ = 0, used_ = 0;
  std::uint64_t tick_ = 0;
};

class EngineGenerator final : public Generator {
 public:
  explicit EngineGenerator(const RuntimeOptions& options)
      : EngineGenerator(options, std::make_unique<Runtime>(options)) {}
  EngineGenerator(const RuntimeOptions& options, Weights weights, Ablation ablation)
      : EngineGenerator(without_spec(options),
                        std::make_unique<Runtime>(options, std::move(weights), std::move(ablation))) {}

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }

  bool supports_images() const override { return vision_ != nullptr; }
  int spec_draft_window() const override {
    const auto widths = rt_.verify_widths();
    return drafter_ && !widths.empty() ? *std::max_element(widths.begin(), widths.end()) - 1 : 0;
  }
  int short_slot_ctx() const override { return rt_.short_slot_ctx(); }
  int read_yield_chunk() const override {
    return std::clamp(options_.read_yield_chunk, std::min(16, options_.prefill_chunk), options_.prefill_chunk);
  }
  int read_yield_share() const override { return std::clamp(options_.read_yield_share, 1, 90); }

 private:
  EngineGenerator(const RuntimeOptions& options, std::unique_ptr<Runtime> runtime)
      : options_(options),
        runtime_(std::move(runtime)),
        rt_(*runtime_),
        prefiller_(rt_.weights(), rt_.ablation(), options.prefill_chunk, rt_.stream(), options.prefill_stage_mib,
                   options.prefill_overlap),
        chunk_tokens_(std::size_t(options.prefill_chunk) * sizeof(std::int32_t)),
        logits_(std::size_t(UNPADDED_VOCAB) * sizeof(float)),
        token_(sizeof(std::int32_t)),
        host_token_(sizeof(std::int32_t)) {
    if (options.prefill_chunk < 1) throw std::invalid_argument("prefill_chunk must be positive");
    if (options.spec) {
      drafter_ = std::make_unique<Drafter>(options.model_dir, rt_.weights(), options.max_ctx, rt_.stream(),
                                           options.spec_shortlist_rows);
      drafter_->capture();
      taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
      if (!options.dflash2_dir.empty()) {
        const auto& head = rt_.weights().unembed_nvfp4;
        if (!head.codes)
          throw std::invalid_argument("DFlash2 needs the NVFP4 head copy: set INGINE_HEAD_NVFP4=1 (with --dense-fp8)");
        flash_ = std::make_unique<DFlash2>(options.dflash2_dir, rt_.stream(), false);
        flash_->bind_head(head, ptr<const __nv_bfloat16>(rt_.weights().embed), ptr<const float>(rt_.weights().embed_norm));
        flash_->warmup();
      }
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_, flash_.get());
    }
    // checkpoint layout: target state | drafter context | last prompt logits (in pinned host RAM to free ~300 MiB VRAM)
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = std::make_unique<PinnedHostBuffer>(checkpoint_logits_ + logits_.bytes);
    // the vision tower's weights are resident: loaded before short-slot, extra lend and park budgets are measured
    if (options.vision) vision_ = std::make_unique<VisionEncoder>(options.model_dir, rt_.stream());
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    const std::size_t unmapped_elastic_kv = [&] {
      if (!rt_.state().elastic()) return std::size_t{0};
      std::size_t sum = 0;
      for (int i = 0; i < NUM_FULL_VISITS; ++i) {
        sum += rt_.state().elastic_k[i].unmapped_bytes();
        sum += rt_.state().elastic_v[i].unmapped_bytes();
      }
      return sum;
    }();
    // On WSL2/WDDM, cudaMemGetInfo() withholds ~700-800 MiB of desktop/WDDM budget from `free`
    // (nvidia-smi reports ~750 MiB more free VRAM than cudaMemGetInfo). Avoid double-counting
    // the reserve on WSL2 while still honoring explicit INGINE_LEND_RESERVE_MIB and elastic KV.
    const bool is_wsl = [] {
      std::ifstream f("/proc/version");
      std::string s((std::istreambuf_iterator<char>(f)), {});
      return s.find("microsoft") != std::string::npos || s.find("Microsoft") != std::string::npos ||
             s.find("WSL") != std::string::npos;
    }();
    const std::size_t safety_reserve = [&] {
      const char* res_env = std::getenv("INGINE_LEND_RESERVE_MIB");
      const std::size_t base =
          (res_env ? std::size_t(std::max(0, std::atoi(res_env))) : std::size_t(vision_ ? 704 : 256)) << 20;
      return base + unmapped_elastic_kv;
    }();
    const std::size_t wsl_wddm_slack = is_wsl ? (std::size_t{640} << 20) : std::size_t{0};
    std::size_t reclaimed_left = prefiller_.reclaimed_bytes();
    if (options.short_slot_ctx > 0) {
      const int req_ctx = std::min(options.short_slot_ctx, options.max_ctx);
      std::size_t free = 0, total = 0;
      CUDA_CHECK(cudaMemGetInfo(&free, &total));
      const std::size_t need = rt_.short_slot_estimate_bytes(req_ctx);
      const std::size_t effective_free = free + wsl_wddm_slack;
      const std::size_t short_reserve =
          is_wsl && !std::getenv("INGINE_LEND_RESERVE_MIB")
              ? (std::size_t(vision_ ? 448 : 128) << 20) + unmapped_elastic_kv
              : safety_reserve;
      if (req_ctx >= 64 && effective_free >= need + short_reserve) {
        try {
          rt_.enable_short_slot(req_ctx);
          short_logits_ = DeviceBuffer(std::size_t(UNPADDED_VOCAB) * sizeof(float));
          reclaimed_left = reclaimed_left > need ? reclaimed_left - need : 0;
          CUDA_CHECK(cudaMemGetInfo(&free, &total));
          spdlog::info("short slot enabled: ctx={} (est {:.1f} MiB, cudaMemGetInfo {:.1f} MiB free, yield_chunk={}, share={}%)",
                       req_ctx, double(need) / (1024.0 * 1024.0), double(free) / (1024.0 * 1024.0),
                       read_yield_chunk(), read_yield_share());
        } catch (const std::exception& e) {
          spdlog::warn("short slot disabled on allocation failure: {}", e.what());
        }
      } else {
        spdlog::warn("short slot disabled: requested ctx={} needs {:.1f} MiB + {:.1f} MiB reserve, only {:.1f} MiB effective free (cuda {:.1f} MiB)",
                     req_ctx, double(need) / (1024.0 * 1024.0), double(short_reserve) / (1024.0 * 1024.0),
                     double(effective_free) / (1024.0 * 1024.0), double(free) / (1024.0 * 1024.0));
      }
    }
    {
      const std::size_t cold = rt_.cold_expert_bytes();
      const std::size_t arena_b = prefiller_.lend_arena_bytes();
      const std::size_t need_extra = cold > arena_b ? cold - arena_b : 0;
      const bool lend_enabled = [] {
        const char* e = std::getenv("INGINE_PREFILL_LEND");
        return !e || std::atoi(e) != 0;
      }();
      if (lend_enabled && need_extra > 0) {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const bool use_headroom = [] {
          const char* e = std::getenv("INGINE_LEND_HEADROOM");
          return e && std::atoi(e) != 0;
        }();
        // Reclaimed prefill scratch was already budgeted in the baseline arena (0 MiB net VRAM increase).
        std::size_t grant = (unmapped_elastic_kv == 0 || free + wsl_wddm_slack >= unmapped_elastic_kv + reclaimed_left)
                                ? std::min(need_extra, reclaimed_left)
                                : std::size_t{0};
        if (use_headroom) {
          const std::size_t avail = free > safety_reserve ? free - safety_reserve : 0;
          grant = std::min(need_extra, std::max(grant, avail));
        }
        grant &= ~std::size_t(255);
        if (grant >= (8u << 20)) {
          try {
            extra_lend_ = DeviceBuffer(grant);
          } catch (const std::exception& e) {
            spdlog::warn("permanent extra lend skipped ({:.1f} MiB): {}", double(grant) / (1024.0 * 1024.0), e.what());
          }
        }
      }
      rt_.setup_prefill_lend(prefiller_.lend_arena(), prefiller_.lend_arena_bytes(), extra_lend_.p, extra_lend_.bytes);
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    }
    if (options.park_host_mb > 0) {
      park_budget_ = std::size_t(options.park_host_mb) << 20;
    } else if (options.park_mb < 0) {  // leave room for the workspaces a long prefill adds later
      std::size_t free = 0, total = 0;
      CUDA_CHECK(cudaMemGetInfo(&free, &total));
      park_budget_ = std::min<std::size_t>(3072, std::max<std::size_t>(free >> 20, 4096) - 4096) << 20;
    } else {
      park_budget_ = std::size_t(options.park_mb) << 20;
    }
    // parked conversations are best-effort: a device allocation that fails releases them and retries
    if (options.park_host_mb == 0) release_hook_ = add_release_hook([this] { return release_parked(); });
  }

 public:
  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    if (prompt.empty()) throw std::invalid_argument("prompt is empty");
    const int n = int(prompt.size());
    const int image_tokens = check_images(full_prompt);
    if (!sampling.forced.empty()) max_new_tokens = std::min(max_new_tokens, int(sampling.forced.size()));
    // a verify call writes up to max(verify widths) positions
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    if (n + std::int64_t(max_new_tokens) + reserve > options_.max_ctx) {
      max_new_tokens = options_.max_ctx - n - reserve;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(options_.max_ctx));
    }
    GenerateStats stats;
    head::SamplerRng rng;
    rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::lock_guard<std::recursive_mutex> lock(mutex_);

    auto t = std::chrono::steady_clock::now();
    // Map the admitted request (including speculative padding) before mutating the live
    // conversation. A mapping failure leaves its prefix and parked checkpoints intact.
    rt_.state().ensure_full_rows(n + std::max(0, max_new_tokens) + reserve);
    try {
      const bool use_flash = flash_ && (sampling.temperature <= 0.f || !sampling.forced.empty());
      if (!prefill(prompt, full_prompt.images, use_flash, stats)) {
        stats.prompt_tokens = n;
        stats.image_tokens = image_tokens;
        stats.prefill_seconds = seconds_since(t);
        return stats;
      }
      stats.prompt_tokens = n;
      stats.image_tokens = image_tokens;
      if (spec_) {
        std::int32_t token = sample(static_cast<const float*>(logits_.p), sampling, rng);
        if (!sampling.forced.empty()) token = sampling.forced[0];
        stats.prefill_seconds = seconds_since(t);
        t = std::chrono::steady_clock::now();
        if (max_new_tokens > 0) {
          rt_.populate_prefill_lend();
          drafter_->set_seed(rng.seed);
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state_);
        }
      } else {
        if (max_new_tokens > 1) rt_.populate_prefill_lend();
        decode(n, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, t);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  void short_begin(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                   std::span<const std::int32_t> stop_ids) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (rt_.short_slot_ctx() <= 0) throw std::logic_error("short slot is not enabled");
    if (prompt.empty()) throw std::invalid_argument("short prompt is empty");
    const int n = int(prompt.size());
    int budget = max_new_tokens;
    if (!sampling.forced.empty()) budget = std::min(budget, int(sampling.forced.size()));
    if (n + std::int64_t(budget) > rt_.short_slot_ctx()) {
      budget = rt_.short_slot_ctx() - n;
      if (budget <= 0)
        throw std::invalid_argument("short prompt of " + std::to_string(n) + " tokens exceeds short_slot_ctx " +
                                    std::to_string(rt_.short_slot_ctx()));
    }
    ShortSession s;
    s.prompt.assign(prompt.begin(), prompt.end());
    s.max_new_tokens = budget;
    s.sampling = sampling;
    s.sampling.forced = {};  // copied into s.forced below so span stays valid
    s.forced.assign(sampling.forced.begin(), sampling.forced.end());
    s.stop_ids.assign(stop_ids.begin(), stop_ids.end());
    s.rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    s.stats.prompt_tokens = n;
    s.t_prefill_start = std::chrono::steady_clock::now();

    State& st = rt_.short_state();
    const cudaStream_t stream = rt_.stream();
    const bool extend = !short_tokens_in_state_.empty() && int(short_tokens_in_state_.size()) < n &&
                        std::equal(short_tokens_in_state_.begin(), short_tokens_in_state_.end(), s.prompt.begin());
    if (extend) {
      s.prefill_pos = int(short_tokens_in_state_.size());
      s.stats.reused_tokens = s.prefill_pos;
      s.stats.reuse = Reuse::Extend;
    } else {
      reset_state(st, stream);
      short_tokens_in_state_.clear();
      s.prefill_pos = 0;
      s.stats.reused_tokens = 0;
      s.stats.reuse = Reuse::None;
    }
    st.length = s.prefill_pos;
    s.active = true;
    short_session_ = std::move(s);
  }

  ShortStepResult short_step(int max_prefill_chunk) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ShortStepResult res;
    if (!short_session_.active || short_session_.finished) {
      res.done = true;
      res.stats = short_session_.stats;
      return res;
    }
    auto& s = short_session_;
    const cudaStream_t stream = rt_.stream();
    const int n = int(s.prompt.size());
    auto is_stop = [&](std::int32_t tok) {
      return std::find(s.stop_ids.begin(), s.stop_ids.end(), tok) != s.stop_ids.end();
    };
    try {
      if (!s.prefill_done) {
        const int chunk =
            std::clamp(max_prefill_chunk, std::min(16, options_.prefill_chunk), options_.prefill_chunk);
        const int T = std::min(chunk, n - s.prefill_pos);
        rt_.vacate_prefill_lend();
        prefiller_.sync_transfer_after_stream(stream);
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, s.prompt.data() + s.prefill_pos,
                                   std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
        const bool last_chunk = (s.prefill_pos + T == n);
        float* out_logits = last_chunk ? static_cast<float*>(short_logits_.p) : nullptr;
        prefiller_.run(rt_.short_state(), static_cast<const std::int32_t*>(chunk_tokens_.p), T, s.prefill_pos,
                       out_logits, nullptr, {});
        short_tokens_in_state_.insert(short_tokens_in_state_.end(), s.prompt.begin() + s.prefill_pos,
                                      s.prompt.begin() + s.prefill_pos + T);
        s.prefill_pos += T;
        if (last_chunk) {
          std::int32_t tok = sample(static_cast<const float*>(short_logits_.p), s.sampling, s.rng);
          if (!s.forced.empty()) tok = s.forced[0];
          s.stats.prefill_seconds = seconds_since(s.t_prefill_start);
          s.t_decode_start = std::chrono::steady_clock::now();
          s.prefill_done = true;
          s.generated = 1;
          s.stats.generated_tokens = 1;
          s.pending_tok = tok;
          s.next_pos = n;
          res.tokens.push_back(tok);
          if (s.generated >= s.max_new_tokens || is_stop(tok)) {
            s.finished = true;
            s.stats.decode_seconds = seconds_since(s.t_decode_start);
            res.done = true;
            res.stats = s.stats;
          }
        } else {
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return res;
      }

      // Decode one width-1 step on short_state_ using short_decoder_'s CUDA graph (permanent extra_lend_ only).
      const std::int32_t in_tok[1] = {s.pending_tok};
      rt_.set_inputs(in_tok, s.next_pos);
      const float* logits = rt_.run_short_step();
      short_tokens_in_state_.push_back(s.pending_tok);
      std::int32_t tok = sample(logits, s.sampling, s.rng);
      if (s.generated < int(s.forced.size())) tok = s.forced[std::size_t(s.generated)];
      ++s.next_pos;
      ++s.generated;
      s.stats.generated_tokens = s.generated;
      s.pending_tok = tok;
      res.tokens.push_back(tok);
      if (s.generated >= s.max_new_tokens || is_stop(tok)) {
        s.finished = true;
        s.stats.decode_seconds = seconds_since(s.t_decode_start);
        res.done = true;
        res.stats = s.stats;
      }
      return res;
    } catch (...) {
      short_cancel();
      throw;
    }
  }

  void short_cancel() noexcept override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
    if (rt_.short_slot_ctx() > 0) reset_state(rt_.short_state(), rt_.stream());
    short_tokens_in_state_.clear();
    short_session_ = ShortSession{};
  }

  ~EngineGenerator() override {
    if (release_hook_ >= 0) remove_release_hook(release_hook_);
    // nothing queued may outlive the graphs and buffers of the members destroyed below
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
  }

 private:
  // The images of a prompt lie inside it, in order and without overlap, and cover exactly its negative ids
  // (an image token's id; anything else negative would index outside the embedding table). Returns their tokens.
  int check_images(const Prompt& prompt) const {
    if (!prompt.images.empty() && !vision_) {
      throw std::invalid_argument("the prompt has images but the vision tower is not loaded (RuntimeOptions::vision)");
    }
    const std::int64_t n = std::int64_t(prompt.ids.size());
    std::int64_t end = 0, tokens = 0;
    for (const PromptImage& image : prompt.images) {
      if (!image.rgb || image.height < 1 || image.width < 1 ||
          image.rgb->size() != std::size_t(image.height) * std::size_t(image.width) * 3) {
        throw std::invalid_argument("a prompt image has no pixels or pixels of another size");
      }
      if (image.pos < end || std::int64_t(image.pos) + image.tokens() > n) {
        throw std::invalid_argument("the prompt's images overlap, are out of order or lie outside the prompt");
      }
      end = std::int64_t(image.pos) + image.tokens();
      tokens += image.tokens();
    }
    const std::int64_t negative = std::count_if(prompt.ids.begin(), prompt.ids.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == tokens;
    for (const PromptImage& image : prompt.images) {
      for (int k = 0; covered && k < image.tokens(); ++k) covered = prompt.ids[std::size_t(image.pos + k)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image tokens");
    return int(tokens);
  }

  // After a failure anywhere in a request the device state may be ahead of or behind tokens_in_state_ (a step
  // in flight, a partial prefill, a round between launch and bookkeeping): wait for the stream and forget
  // everything reusable, so the next request starts from an empty state.
  void forget_state() noexcept {
    cudaStreamSynchronize(rt_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    if (drafter_) drafter_->reset();  // stream-ordered; CUDA failures abort (CUDA_CHECK)
    if (flash_) flash_->reset();
  }

  // Plain decoding after the prefill of n tokens (logits in logits_): the token at position p is sampled on
  // the device, chain_advance makes it the width-1 step's input, and the step at p is launched before the
  // host reads that token, so the GPU never waits for the host. A step launched for a token that ends the
  // generation (stop token, cancel) is undone, leaving the state at tokens_in_state_. Sets prefill_seconds
  // (until the first token is known) and restarts `t` for the decode time.
  void decode(int n, int max_new_tokens, const Sampling& sampling, head::SamplerRng& rng,
              std::span<const std::int32_t> stop_ids,
              const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
              std::chrono::steady_clock::time_point& t) {
    const cudaStream_t stream = rt_.stream();
    const head::SamplingParams params{sampling.temperature, sampling.top_k, sampling.top_p};
    auto* sampled = static_cast<std::int32_t*>(token_.p);
    // forced replay: the forced tokens on the device; each sampled token is replaced by its forced one
    DeviceBuffer forced;
    if (!sampling.forced.empty()) {
      forced = DeviceBuffer(sampling.forced.size_bytes());
      CUDA_CHECK(cudaMemcpyAsync(forced.p, sampling.forced.data(), sampling.forced.size_bytes(),
                                 cudaMemcpyHostToDevice, stream));
    }
    // engine._sample of the logits into `sampled`, then the inputs of the step at `position`
    auto sample_for = [&](const float* logits, int position) {
      head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
      if (forced.p)
        CUDA_CHECK(cudaMemcpyAsync(sampled, static_cast<const std::int32_t*>(forced.p) + (position - n),
                                   sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
      rt_.chain_advance(sampled, position);
    };
    // the step at `position` (its input token is on the device), then the next token
    auto launch = [&](int position) { sample_for(rt_.run_step(1), position + 1); };
    auto is_stop = [&](std::int32_t tok) { return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end(); };

    sample_for(static_cast<const float*>(logits_.p), n);
    if (max_new_tokens > 1) launch(n);
    std::int32_t token = rt_.chain_token(n);
    stats.prefill_seconds = seconds_since(t);
    t = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new_tokens; ++i) {
      // `token` is at position n + i; its step is in flight unless it is the budget's last token
      const bool last = i + 1 == max_new_tokens;
      stats.generated_tokens = i + 1;
      const std::int32_t out[1] = {token};
      const bool go_on = on_tokens(out);
      if (last || is_stop(token) || !go_on) {
        if (!last) rt_.chain_undo(n + i);
        break;
      }
      tokens_in_state_.push_back(token);
      if (i + 2 < max_new_tokens) launch(n + i + 1);
      token = rt_.chain_token(n + i + 1);
    }
  }

  // engine._prefill with prompt checkpoints: brings the state to `ids` (last logits in logits_) and sets
  // stats.reused_tokens and stats.reuse.
  // * Extend: `ids` extends tokens_in_state_ (the previous prompt and the generated tokens processed since):
  //   prefill the new suffix.
  // * Checkpoint: the prompt of the request that saved the checkpoint (the state right after its prefill) is a
  //   prefix of `ids`: restore it and prefill the rest. This is the agent-loop case: the next prompt
  //   re-renders the previous answer differently from the tokens the model generated.
  // * Parked: a parked conversation's prompt is a longer prefix of `ids` than the live state offers: park the
  //   live conversation, restore the parked one's checkpoint and prefill the rest.
  // * None: park the live conversation, reset and prefill everything.
  // After a prefill the checkpoint moves to the end of `ids`.
  //
  // Images: an image token's id is a function of the image's content, so the comparisons above tell images
  // apart. The vision tower encodes an image when the first chunk that holds some of its tokens is reached
  // (images inside the reused prefix are not encoded again), and the Prefiller writes its rows over the
  // embeddings of its tokens; an image may span chunks.
  bool prefill(std::span<const std::int32_t> ids, std::span<const PromptImage> images, bool use_flash,
               GenerateStats& stats) {
    const std::vector<std::int32_t>& prev = tokens_in_state_;
    const std::size_t n = ids.size();
    // Only the active drafter (DFlash2 when use_flash, else DSpark) needs to stay in step with prev.
    const bool drafter_in_step = use_flash ? (flash_->length() == int(prev.size()))
                                           : (!drafter_ || drafter_->length() == int(prev.size()));
    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    const bool extend =
        drafter_in_step && !prev.empty() && prev.size() < n && std::equal(prev.begin(), prev.end(), ids.begin());
    const bool checkpoint = !use_flash && !extend && !checkpoint_ids_.empty() && checkpoint_ids_.size() <= n &&
                            std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());
    Parked* parked = use_flash ? nullptr : find_parked(ids, extend ? prev.size() : checkpoint ? checkpoint_ids_.size() : 0);
    std::size_t start = 0;
    if (parked) {
      // parking the live conversation may move the parked list (never evicting the one to restore)
      const std::vector<std::int32_t> keep = parked->ids;
      park_live(&keep);
      unpark(*std::find_if(parked_.begin(), parked_.end(), [&](const Parked& p) { return p.ids == keep; }));
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Parked;
    } else if (extend) {
      start = prev.size();
      stats.reuse = Reuse::Extend;
    } else if (checkpoint) {
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Checkpoint;
    } else {
      park_live();
      reset_state(st, stream);
      if (drafter_) drafter_->reset();
      if (flash_) flash_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      stats.reuse = Reuse::None;
    }
    st.length = int(start);  // decode steps advance the state without its host-side length
    if (on_prefill_start) on_prefill_start(int(start), int(n));
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    const std::size_t yield_chunk = std::size_t(read_yield_chunk());
    struct Encoded {
      const PromptImage* image;
      DeviceBuffer rows;  // bf16 [>= tokens, HIDDEN]
      std::shared_ptr<const std::vector<std::uint16_t>> host_keepalive;
    };
    std::deque<Encoded> encoded;  // images whose rows the chunks still need (or were queued to read)
    std::size_t next_image = 0;
    while (next_image < images.size() &&
           std::size_t(images[next_image].pos) + std::size_t(images[next_image].tokens()) <= start) {
      ++next_image;  // inside the reused prefix
    }
    std::vector<EmbedRows> rows;
    if (start < n) {
      rt_.vacate_prefill_lend();
      prefiller_.sync_transfer_after_stream(stream);
    }
    for (std::size_t s = start; s < n;) {
      if (is_prefill_cancelled && is_prefill_cancelled()) {
        if (!encoded.empty()) CUDA_CHECK(cudaStreamSynchronize(stream));
        forget_state();
        stats.reused_tokens = int(start);
        return false;
      }
      const bool want_yield = rt_.short_slot_ctx() > 0 && should_yield_prefill && should_yield_prefill();
      const std::size_t step_chunk = want_yield ? yield_chunk : chunk;
      const int T = int(std::min(step_chunk, n - s));
      const auto t_chunk = std::chrono::steady_clock::now();
      for (; next_image < images.size() && std::size_t(images[next_image].pos) < s + std::size_t(T); ++next_image) {
        const PromptImage& image = images[next_image];
        const auto t = std::chrono::steady_clock::now();
        const std::size_t embed_elems = std::size_t(image.tokens()) * HIDDEN;
        const std::size_t embed_bytes = embed_elems * sizeof(std::uint16_t);
        const ImageEmbedKey key = image_embed_cache_.enabled() ? image_embed_key(image) : ImageEmbedKey{};
        if (auto cached = image_embed_cache_.enabled() ? image_embed_cache_.get(key) : nullptr;
            cached && cached->size() == embed_elems) {
          DeviceBuffer out(embed_bytes);
          CUDA_CHECK(cudaMemcpyAsync(out.p, cached->data(), embed_bytes, cudaMemcpyHostToDevice, stream));
          encoded.push_back(Encoded{&image, std::move(out), std::move(cached)});
          stats.vision_seconds += seconds_since(t);
          ++stats.images_cached;
        } else {
          DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
          // encode() returns with the stream idle: the rows of images that ended before this chunk have been read
          while (!encoded.empty() && std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= s) {
            encoded.pop_front();
          }
          if (image_embed_cache_.fits(embed_bytes)) {
            auto host_emb = std::make_shared<std::vector<std::uint16_t>>(embed_elems);
            CUDA_CHECK(cudaMemcpy(host_emb->data(), out.p, embed_bytes, cudaMemcpyDeviceToHost));
            image_embed_cache_.put(key, std::move(host_emb));
          }
          encoded.push_back(Encoded{&image, std::move(out), nullptr});
          stats.vision_seconds += seconds_since(t);
          ++stats.images_encoded;
        }
      }
      rows.clear();
      for (const Encoded& e : encoded) {
        const std::int64_t first = std::max<std::int64_t>(e.image->pos, std::int64_t(s));
        const std::int64_t last = std::min<std::int64_t>(std::int64_t(e.image->pos) + e.image->tokens(), std::int64_t(s) + T);
        if (first < last) {
          rows.push_back(EmbedRows{int(first - std::int64_t(s)), int(last - first),
                                   static_cast<const __nv_bfloat16*>(e.rows.p) + std::size_t(first - e.image->pos) * HIDDEN});
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + s, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      const std::size_t chunk_end = s + std::size_t(T);
      const std::size_t dspark_keep =
          (!use_flash && drafter_) ? std::max<std::size_t>(std::size_t(drafter_->ctx()), std::size_t(WINDOW)) : 0;
      const bool need_dspark_chunk = !use_flash && drafter_ && (chunk_end > (n > dspark_keep ? n - dspark_keep : 0));
      const bool need_flash_chunk =
          use_flash && (chunk_end > (n > std::size_t(DFlash2::window) ? n - std::size_t(DFlash2::window) : 0));
      const bool need_taps = need_dspark_chunk || need_flash_chunk;
      float* chunk_logits = (chunk_end == n) ? static_cast<float*>(logits_.p) : nullptr;
      Tensor taps;
      if (need_taps) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(s), chunk_logits,
                     need_taps ? &taps : nullptr, rows);
      if (on_prefill_chunk) {  // count the chunk once the GPU has run it, without waiting for it here
        struct Done {
          const std::function<void(int)>* f;
          int tokens;
        };
        auto done = std::make_unique<Done>(Done{&on_prefill_chunk, T});
        CUDA_CHECK(cudaLaunchHostFunc(
            stream,
            [](void* p) {
              const std::unique_ptr<Done> d(static_cast<Done*>(p));
              (*d->f)(d->tokens);
            },
            done.get()));
        done.release();
      }
      if (!use_flash && drafter_) {
        // Only note the tail 6144 prompt tokens so long prompts do not fill CONTEXT_ROWS with early filler
        // and lock out the end of the prompt + generated tokens.
        const std::size_t tail_start = n > 6144 ? n - 6144 : 0;
        if (chunk_end > tail_start) {
          const std::size_t lo = std::max(s, tail_start);
          drafter_->note_tokens(ids.subspan(lo, chunk_end - lo));
        }
        drafter_->commit(need_dspark_chunk ? static_cast<const __nv_bfloat16*>(taps_.p) : nullptr, T, int(s), int(n));
      }
      if (use_flash)
        flash_->commit(need_flash_chunk ? static_cast<const __nv_bfloat16*>(taps_.p) : nullptr, T, int(s), false,
                       int(n));
      s = chunk_end;
      if (s < n && rt_.short_slot_ctx() > 0 && should_yield_prefill && should_yield_prefill() && on_prefill_yield) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // Any image whose tokens all precede s has already been consumed; release its buffer before yielding.
        while (!encoded.empty() && std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= s) {
          encoded.pop_front();
        }
        on_prefill_yield(seconds_since(t_chunk));
        rt_.vacate_prefill_lend();
        prefiller_.sync_transfer_after_stream(stream);
      }
    }
    if (!encoded.empty()) CUDA_CHECK(cudaStreamSynchronize(stream));  // queued chunks read the rows freed here
    tokens_in_state_.assign(ids.begin(), ids.end());
    if (!use_flash && start < n)
      save_checkpoint();
    else if (use_flash)
      checkpoint_ids_.clear();
    stats.reused_tokens = int(start);
    return true;
  }

  // Conversation parking. A parked conversation is a packed copy of a prompt checkpoint (target state |
  // drafter checkpoint regions | last logits) plus the target's full-attention rows [0, n) of its n prompt
  // tokens, in device or pinned host memory within park_budget_ (least recently used evicted), and the
  // drafter's context tokens of the checkpoint (its shortlist rows).
  struct FreeHost {
    void operator()(char* p) const noexcept { (void)cudaFreeHost(p); }
  };
  struct Parked {
    std::vector<std::int32_t> ids, context;
    DeviceBuffer device;
    std::unique_ptr<char, FreeHost> host;
    std::size_t bytes = 0;
    std::uint64_t used = 0;
    char* data() const { return host ? host.get() : static_cast<char*>(device.p); }
  };
  static constexpr std::size_t kMinParked = 256;  // shorter prompts are cheaper to prefill than to keep

  // the layout of a parked copy of n tokens: {offset, bytes} of each drafter region, logits, full rows
  struct ParkLayout {
    std::array<Drafter::Region, 3> drafter{};
    std::size_t drafter_off[3] = {}, logits = 0, rows = 0, bytes = 0;
  };
  ParkLayout park_layout(int n) const {
    ParkLayout l;
    std::size_t off = checkpoint_drafter_;
    if (drafter_) {
      l.drafter = drafter_->checkpoint_regions(n);
      for (int i = 0; i < 3; ++i) l.drafter_off[i] = off, off += carved(l.drafter[i].bytes);
    }
    l.logits = off;
    l.rows = off + carved(logits_.bytes);
    l.bytes = l.rows + rt_.full_rows_bytes(n);
    return l;
  }

  // the parked conversation whose prompt is the longest prefix of `ids`, if longer than `live` (and kMinParked)
  Parked* find_parked(std::span<const std::int32_t> ids, std::size_t live) {
    Parked* best = nullptr;
    for (Parked& p : parked_)
      if (p.ids.size() >= kMinParked && p.ids.size() > live && p.ids.size() <= ids.size() &&
          (!best || p.ids.size() > best->ids.size()) && std::equal(p.ids.begin(), p.ids.end(), ids.begin()))
        best = &p;
    return best;
  }

  // The release hook (core/arena.h): a device allocation failed; drop every parked conversation so that it can
  // be retried. Runs on the allocating thread, i.e. inside a request (the Generator allocates nothing else).
  bool release_parked() {
    if (parking_ || parked_.empty()) return false;
    cudaStreamSynchronize(rt_.stream());  // copies from or into parked buffers may be queued
    std::fprintf(stderr, "device memory low: released %zu parked conversation(s)\n", parked_.size());
    parked_.clear();
    return true;
  }

  // Parks the live conversation's checkpoint (the state after its last prompt; the full rows [0, n) are still
  // in the caches) unless it is short, already parked or larger than the budget; the parked conversation with
  // prompt `keep` (if given) stays. Never fails the request: a failed allocation disables parking.
  void park_live(const std::vector<std::int32_t>* keep = nullptr) {
    const std::size_t n = checkpoint_ids_.size();
    if (park_budget_ == 0 || host_parking_failed_ || n < kMinParked) return;
    for (Parked& p : parked_)
      if (p.ids == checkpoint_ids_) {
        p.used = ++clock_;
        return;
      }
    auto kept = [&](const Parked& p) { return keep && p.ids == *keep; };
    // a parked prefix of this conversation is superseded by it
    std::erase_if(parked_, [&](const Parked& p) {
      return !kept(p) && p.ids.size() < n && std::equal(p.ids.begin(), p.ids.end(), checkpoint_ids_.begin());
    });
    const ParkLayout l = park_layout(int(n));
    std::size_t used = 0, kept_bytes = 0;
    for (const Parked& p : parked_) used += p.bytes, kept_bytes += kept(p) ? p.bytes : 0;
    if (kept_bytes + l.bytes > park_budget_) return;
    while (used + l.bytes > park_budget_) {  // least recently used first
      auto lru = parked_.end();
      for (auto it = parked_.begin(); it != parked_.end(); ++it)
        if (!kept(*it) && (lru == parked_.end() || it->used < lru->used)) lru = it;
      used -= lru->bytes;
      parked_.erase(lru);
    }
    Parked p;
    p.ids = checkpoint_ids_;
    if (drafter_) p.context = drafter_->checkpoint_context();
    // Finish potentially throwing host allocations before queuing copies into the new buffer.
    parked_.reserve(parked_.size() + 1);
    if (options_.park_host_mb > 0) {
      void* pinned = nullptr;
      const cudaError_t rc = cudaMallocHost(&pinned, l.bytes);
      if (rc != cudaSuccess) {
        std::fprintf(stderr, "host conversation parking disabled: %s\n", cudaGetErrorString(rc));
        (void)cudaGetLastError();
        host_parking_failed_ = true;
        return;
      }
      p.host.reset(static_cast<char*>(pinned));
    } else {
      try {
        parking_ = true;  // a failure here must not release the parked conversations through the hook
        p.device = DeviceBuffer(l.bytes);
        parking_ = false;
      } catch (const std::exception& e) {
        parking_ = false;
        std::fprintf(stderr, "conversation parking disabled: %s\n", e.what());
        cudaGetLastError();  // the failed allocation is not a sticky error
        park_budget_ = 0;
        std::erase_if(parked_, [&](const Parked& q) { return !kept(q); });
        return;
      }
    }
    p.bytes = l.bytes;
    char* d = p.data();
    const char* c = static_cast<const char*>(checkpoint_->data());
    const cudaStream_t s = rt_.stream();
    const cudaMemcpyKind direction = p.host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpyAsync(d, c, checkpoint_drafter_, cudaMemcpyDefault, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(d + l.drafter_off[i], c + checkpoint_drafter_ + l.drafter[i].offset,
                                 l.drafter[i].bytes, cudaMemcpyDefault, s));
    CUDA_CHECK(cudaMemcpyAsync(d + l.logits, c + checkpoint_logits_, logits_.bytes, cudaMemcpyDefault, s));
    rt_.save_full_rows(d + l.rows, int(n), direction);
    p.used = ++clock_;
    parked_.push_back(std::move(p));
  }

  // Puts a parked conversation back as the prompt checkpoint (restore_checkpoint() then restores it) and its
  // full rows into the caches. It stays parked.
  void unpark(Parked& p) {
    const int n = int(p.ids.size());
    const ParkLayout l = park_layout(n);
    const char* d = p.data();
    char* c = static_cast<char*>(checkpoint_->data());
    const cudaStream_t s = rt_.stream();
    const cudaMemcpyKind direction = p.host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpyAsync(c, d, checkpoint_drafter_, cudaMemcpyDefault, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_drafter_ + l.drafter[i].offset, d + l.drafter_off[i],
                                 l.drafter[i].bytes, cudaMemcpyDefault, s));
    CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_logits_, d + l.logits, logits_.bytes, cudaMemcpyDefault, s));
    rt_.restore_full_rows(d + l.rows, n, direction);
    if (drafter_) drafter_->adopt_checkpoint(c + checkpoint_drafter_, n, p.context);
    checkpoint_ids_ = p.ids;
    p.used = ++clock_;
  }

  // The checkpoint (in pinned host RAM): target state (Runtime::save_checkpoint) | drafter context
  // (Drafter::save_checkpoint) | logits of the last prompt token.
  void save_checkpoint() {
    char* p = static_cast<char*>(checkpoint_->data());
    rt_.save_checkpoint(p);
    if (drafter_) drafter_->save_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(p + checkpoint_logits_, logits_.p, logits_.bytes, cudaMemcpyDefault,
                               rt_.stream()));
    checkpoint_ids_ = tokens_in_state_;
  }

  void restore_checkpoint() {
    const char* p = static_cast<const char*>(checkpoint_->data());
    rt_.restore_checkpoint(p);
    if (drafter_) drafter_->restore_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(logits_.p, p + checkpoint_logits_, logits_.bytes, cudaMemcpyDefault,
                               rt_.stream()));
    tokens_in_state_ = checkpoint_ids_;
  }

  static std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

  // engine._sample with a host synchronisation (the speculative loop's first anchor): argmax at
  // temperature <= 0, else one draw from engine._probs.
  std::int32_t sample(const float* logits, const Sampling& sampling, head::SamplerRng& rng) {
    head::SamplingParams p;
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k;
    p.top_p = sampling.top_p;
    head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, p, rng, static_cast<std::int32_t*>(token_.p),
                 rt_.stream());
    CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), token_.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               rt_.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    return *static_cast<const std::int32_t*>(host_token_.data());
  }

  struct ShortSession {
    std::vector<std::int32_t> prompt, forced, stop_ids;
    int max_new_tokens = 0;
    Sampling sampling;
    head::SamplerRng rng;
    GenerateStats stats;
    std::chrono::steady_clock::time_point t_prefill_start;
    std::chrono::steady_clock::time_point t_decode_start;
    int prefill_pos = 0;
    int generated = 0;
    int next_pos = 0;
    std::int32_t pending_tok = 0;
    bool prefill_done = false;
    bool finished = false;
    bool active = false;
  };

  RuntimeOptions options_;
  std::unique_ptr<Runtime> runtime_;
  Runtime& rt_;
  Prefiller prefiller_;
  std::unique_ptr<Drafter> drafter_;
  std::unique_ptr<DFlash2> flash_;  // declared before spec_: the loop holds a pointer to it
  std::unique_ptr<SpecLoop> spec_;
  std::unique_ptr<VisionEncoder> vision_;  // image input (RuntimeOptions::vision)
  ImageEmbedCache image_embed_cache_;      // host RAM LRU cache for encoded vision rows
  DeviceBuffer extra_lend_;                // permanent reclaimed-scratch pool for extra GPU decode experts
  DeviceBuffer chunk_tokens_, logits_, short_logits_, token_, taps_;
  PinnedHostBuffer host_token_;
  // prompt checkpoint (save_checkpoint) and the prompt it holds (empty: none)
  std::unique_ptr<PinnedHostBuffer> checkpoint_;
  std::size_t checkpoint_drafter_ = 0, checkpoint_logits_ = 0;  // byte offsets in checkpoint_
  std::vector<std::int32_t> checkpoint_ids_;
  std::vector<std::int32_t> tokens_in_state_;
  std::vector<std::int32_t> short_tokens_in_state_;
  ShortSession short_session_;
  std::vector<Parked> parked_;
  std::size_t park_budget_ = 0;  // bytes
  std::uint64_t clock_ = 0;      // last use of a parked conversation
  bool parking_ = false;         // park_live is allocating
  bool host_parking_failed_ = false;
  int release_hook_ = -1;
  std::recursive_mutex mutex_;
};

}  // namespace

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<EngineGenerator>(options);
}

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation) {
  return std::make_unique<EngineGenerator>(options, std::move(weights), std::move(ablation));
}

}  // namespace ingine::model
