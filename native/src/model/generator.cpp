// The Generator (engine.Engine): one resident model, one request at a time. Prefill runs in chunks through
// the Prefiller; plain decoding replays the width-1 graph per token, pipelined (each step's input token
// stays on the device, the host launches the next step before it reads the current token); with
// options.spec the speculative loop (SpecLoop) drafts with DSpark and verifies with the width-2/4/8 graphs.
// A prompt that extends the tokens already in the state only prefills the new suffix; any other prompt
// starts from an empty state.
#include "ingine/generator.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/vram.h"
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
#include <list>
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
  int rider_slots() const override { return int(riders_.size()); }
  int rider_ctx() const override { return riders_.empty() ? 0 : rt_.slot_ctx(); }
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
    if (options.batch_slots > 1) enable_riders();
    // checkpoint layout: target state | drafter context | last prompt logits (in pinned host RAM to free ~300 MiB VRAM)
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = std::make_unique<PinnedHostBuffer>(checkpoint_logits_ + logits_.bytes);
    // the vision tower's weights are resident: loaded before short-slot, extra lend and park budgets are measured
    if (options.vision) {
      // v4: the tower waits in pinned host RAM between images (INGINE_VISION_ON_DEMAND=0 keeps it resident); the
      // expert tier fills the VRAM it leaves and gives it back when an image needs encoding
      const char* e = std::getenv("INGINE_VISION_ON_DEMAND");
      const bool on_demand = !e || std::atoi(e) != 0;
      vision_ = std::make_unique<VisionEncoder>(options.model_dir, rt_.stream(), on_demand);
      if (on_demand)
        spdlog::info("vision tower on demand: {:.0f} MiB in host RAM, mapped while images are encoded",
                     double(vision_->acquire_bytes()) / 1048576.0);
    }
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
          (res_env ? std::size_t(std::max(0, std::atoi(res_env))) : std::size_t(vision_ && !vision_->on_demand() ? 704 : 256)) << 20;
      return base + unmapped_elastic_kv;
    }();
    const std::size_t wsl_wddm_slack = is_wsl ? (std::size_t{640} << 20) : std::size_t{0};
    std::size_t reclaimed_left = prefiller_.reclaimed_bytes();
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
    tier_enabled_ = [] {
      const char* e = std::getenv("INGINE_EXPERT_TIER");
      return !e || std::atoi(e) != 0;
    }();
    if (tier_enabled_) {
      rt_.setup_tier();
      const auto t0 = std::chrono::steady_clock::now();
      const int steps = rt_.tier_fill(tier_keep_free(), 1 << 20);
      spdlog::info("expert tier: {} more experts in VRAM ({:.0f} MiB, {:.2f} s), {:.0f} MiB free (keeps {:.0f})", steps,
                   double(rt_.tier_bytes()) / 1048576.0, seconds_since(t0), double(vram_free_bytes()) / 1048576.0,
                   double(tier_keep_free()) / 1048576.0);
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
    prefix_budget_ = std::size_t(std::max(0, options.prefix_cache_mb)) << 20;
    if (prefix_budget_ > 0) {
      ring_bytes_ = carved(ring_snapshot_bytes(rt_.state()));
      row_bytes_ = full_row_bytes(rt_.state());
      if (prefix_budget_ < 4 * ring_bytes_) prefix_budget_ = 0;
      spdlog::info("prefix cache: {:.0f} MiB host RAM ({:.0f} MiB per snapshot + {:.1f} KiB per cached position)",
                   double(prefix_budget_) / 1048576.0, double(ring_bytes_) / 1048576.0, double(row_bytes_) / 1024.0);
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
    // (elastic caches: the prompt and a growth step now, more as the answer grows; riders give way if memory is short)
    ensure_main_rows(n + reserve + 1);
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
          spec_->on_rows = [this](int rows) { ensure_main_rows(rows); };
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, tokens_in_state_,
                          riders_.empty() ? nullptr : &batch_hooks_);
        }
      } else {
        if (max_new_tokens > 1) rt_.populate_prefill_lend();
        decode(n, max_new_tokens, sampling, rng, stop_ids, on_tokens, stats, t);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      // give back cache rows the answer did not use (the conversation stays for the next turn)
      if (rt_.state().elastic()) rt_.state().shrink_full_rows(int(tokens_in_state_.size()) + reserve + kMainStep);
      if (tier_enabled_ && riders_active() == 0) rt_.tier_fill(tier_keep_free(), 64);
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  // ---- batched decode: riders (RuntimeOptions::batch_slots). Rider ids are the scheduler's; physical slots are
  // Runtime::rider_state(i). Decoding riders always hold slots [0, d) (the batch graphs name slots 0..n-1); at most
  // one rider prefills at a time, in slot d. A rider that ends gives its slot back at once and the others move
  // down (state copy), so the order holds; its last tokens wait in its session until rider_take.
  bool rider_begin(int id, std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                   std::span<const std::int32_t> stop_ids) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    RiderSession& r = riders_.at(std::size_t(id));
    if (r.active) throw std::logic_error("rider_begin: rider slot in use");
    if (prompt.empty()) throw std::invalid_argument("rider prompt is empty");
    const int n = int(prompt.size());
    if (n + kRiderReserve > rt_.slot_ctx())
      throw std::invalid_argument("rider prompt of " + std::to_string(n) + " tokens exceeds the slot context");
    for (const RiderSession& o : riders_)
      if (o.active && o.slot >= 0 && !o.prefill_done) return false;  // one prefill at a time
    const int slot = slots_held();
    if (slot >= int(riders_.size())) return false;
    State& st = rt_.rider_state(slot);
    const int rows = std::min(rt_.slot_ctx(), n + kRiderReserve);
    if (tier_enabled_) rt_.tier_release(slot_bytes(st, rows), rider_keep_free());
    if (!vram_fits(slot_bytes(st, rows))) {
      const auto now = std::chrono::steady_clock::now();
      if (now - last_refusal_log_ > std::chrono::seconds(5)) {
        last_refusal_log_ = now;
        spdlog::info("rider waits for memory: slot needs {:.0f} MiB, {:.0f} MiB free, floor {} MiB",
                     double(slot_bytes(st, rows)) / 1048576.0, double(vram_free_bytes()) / 1048576.0,
                     options_.vram_floor_mib);
      }
      return false;
    }
    try {
      slot_map(st, rows, rt_.stream());
    } catch (const std::exception& e) {
      cudaGetLastError();
      spdlog::warn("rider slot {} not mapped ({} rows): {}", slot, rows, e.what());
      return false;
    }
    RiderSession s;
    s.active = true;
    s.slot = slot;
    s.rows = rows;
    s.prompt.assign(prompt.begin(), prompt.end());
    s.requested_tokens = sampling.forced.empty() ? max_new_tokens : std::min(max_new_tokens, int(sampling.forced.size()));
    s.max_new_tokens = std::min(s.requested_tokens, rt_.slot_ctx() - n);
    s.sampling = sampling;
    s.sampling.forced = {};
    s.forced.assign(sampling.forced.begin(), sampling.forced.end());
    s.stop_ids.assign(stop_ids.begin(), stop_ids.end());
    s.rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    s.stats.prompt_tokens = n;
    s.stats.reuse = Reuse::None;
    s.t_prefill_start = std::chrono::steady_clock::now();
    if (prefix_budget_ > 0) {
      if (const PrefixHit hit = find_prefix(prompt, kPrefixMinGain)) {
        restore_prefix(rt_.rider_state(slot), hit, rt_.stream());
        s.prefill_pos = hit.pos;
        s.stats.reuse = Reuse::Prefix;
        s.stats.reused_tokens = hit.pos;
      }
      s.snap_targets = snapshot_targets(prompt, s.prefill_pos);
      note_recent(prompt);
    }
    r = std::move(s);
    slot_owner_[std::size_t(slot)] = id;
    return true;
  }

  bool rider_prefilling(int id) const override {
    const RiderSession& r = riders_.at(std::size_t(id));
    return r.active && r.slot >= 0 && !r.prefill_done;
  }

  ShortStepResult rider_prefill(int id, int max_chunk) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    RiderSession& s = riders_.at(std::size_t(id));
    ShortStepResult res;
    if (!rider_prefilling(id)) {
      res.idle = true;
      return res;
    }
    const cudaStream_t stream = rt_.stream();
    const int n = int(s.prompt.size());
    try {
      const int chunk = std::clamp(max_chunk, std::min(16, options_.prefill_chunk), options_.prefill_chunk);
      int T = std::min(chunk, n - s.prefill_pos);
      const int target = next_target(s.snap_targets, s.prefill_pos);
      if (target > 0 && target < s.prefill_pos + T) T = target - s.prefill_pos;
      rt_.vacate_prefill_lend();
      prefiller_.sync_transfer_after_stream(stream);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, s.prompt.data() + s.prefill_pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      const bool last = s.prefill_pos + T == n;
      prefiller_.run(rt_.rider_state(s.slot), static_cast<const std::int32_t*>(chunk_tokens_.p), T, s.prefill_pos,
                     last ? static_cast<float*>(rider_logits_.p) : nullptr, nullptr, {});
      s.prefill_pos += T;
      if (target > 0 && s.prefill_pos == target) save_prefix(rt_.rider_state(s.slot), s.prompt, target, s.snap_targets.back());
      if (!last) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return res;
      }
      std::int32_t tok = sample(static_cast<const float*>(rider_logits_.p), s.sampling, s.rng);
      if (!s.forced.empty()) tok = s.forced[0];
      s.stats.prefill_seconds = seconds_since(s.t_prefill_start);
      s.t_decode_start = std::chrono::steady_clock::now();
      s.prefill_done = true;
      s.next_pos = n;
      rider_emit(s, tok);
      if (s.finished) release_rider(id);
      return rider_take(id);
    } catch (...) {
      rider_cancel(id);
      throw;
    }
  }

  bool rider_round() override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    RiderInputs in;
    const int n = rider_inputs(in, int(riders_.size()));
    if (n == 0) return false;
    const cudaStream_t stream = rt_.stream();
    rt_.populate_prefill_lend();
    std::array<std::int32_t, kernels::kMaxRiders> toks{};
    std::array<int, kernels::kMaxRiders> poss{};
    for (int i = 0; i < n; ++i) toks[i] = in[i].token, poss[i] = in[i].position;
    rt_.set_rider_inputs(n, toks.data(), poss.data());
    rt_.run_rider_step(n);
    auto* sampled = static_cast<std::int32_t*>(rider_sampled_.p);
    for (int i = 0; i < n; ++i)
      head::sample(rt_.rider_logits() + std::size_t(i) * UNPADDED_VOCAB, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, in[i].params,
                   *in[i].rng, sampled + i, stream);
    CUDA_CHECK(cudaMemcpyAsync(rider_host_.data(), sampled, std::size_t(n) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::array<std::int32_t, kernels::kMaxRiders> got{};
    std::memcpy(got.data(), rider_host_.data(), std::size_t(n) * sizeof(std::int32_t));
    batch_end(std::span<const std::int32_t>(got.data(), std::size_t(n)));
    return true;
  }

  ShortStepResult rider_take(int id) override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    RiderSession& s = riders_.at(std::size_t(id));
    ShortStepResult res;
    res.tokens = std::move(s.pending_out);
    s.pending_out.clear();
    res.done = s.finished || !s.active;
    res.clipped = s.finished && s.clipped;
    res.stats = s.stats;
    if (res.done) s = RiderSession{};
    return res;
  }

  void rider_cancel(int id) noexcept override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (id < 0 || id >= int(riders_.size())) return;
    try {
      release_rider(id);
    } catch (...) {
    }
    riders_[std::size_t(id)] = RiderSession{};
  }

  ~EngineGenerator() override {
    if (release_hook_ >= 0) remove_release_hook(release_hook_);
    // nothing queued may outlive the graphs and buffers of the members destroyed below
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
  }

 private:
  struct RiderSession {
    bool active = false;  // claimed by rider_begin, until rider_take reports it done
    int slot = -1;        // physical slot while it holds one
    int rows = 0;         // cache rows mapped in its slot
    std::vector<std::int32_t> prompt, forced, stop_ids;
    int max_new_tokens = 0, requested_tokens = 0;
    Sampling sampling;
    head::SamplerRng rng;
    GenerateStats stats;
    std::chrono::steady_clock::time_point t_prefill_start, t_decode_start;
    int prefill_pos = 0, generated = 0, next_pos = 0;
    std::int32_t pending_tok = 0;
    bool prefill_done = false, finished = false, clipped = false;
    std::vector<std::int32_t> pending_out;  // emitted, not yet taken
    std::vector<int> snap_targets;          // prefix snapshot positions its prefill still passes (ascending)
  };

  static constexpr int kRiderReserve = 1024;  // rows a rider's prompt leaves for its answer (mapped as it decodes)
  static constexpr int kMainStep = 4096;      // elastic main caches grow by this many rows

  // Elastic main caches: map rows [0, rows) (plus a growth step) before a prefill or decode round needs them. Free
  // VRAM must stay above the floor; riders give way first (each continues later as a main job, output unchanged).
  void ensure_main_rows(int rows) {
    State& st = rt_.state();
    if (!st.elastic()) return;
    rows = std::min(rows, st.max_ctx);
    mapped_rows_ = st.mapped_full_rows();
    if (rows <= mapped_rows_) return;
    const int target = std::min(st.max_ctx, rows + kMainStep);
    const std::size_t per_row = rt_.full_rows_bytes(1);
    const std::size_t bytes = per_row * std::size_t(target - mapped_rows_);
    const std::size_t floor = std::size_t(std::max(0, options_.vram_floor_mib)) << 20;
    if (tier_enabled_) rt_.tier_release(bytes, floor + (std::size_t(32) << 20));
    while (vram_free_bytes() < bytes + floor && preempt_rider()) {
    }
    st.ensure_full_rows(target);
    mapped_rows_ = st.mapped_full_rows();
  }

  // Memory pressure: the most recently started rider stops and gives its slot back (the scheduler resumes it as a
  // main job from where it stopped). False when no rider holds a slot.
  bool preempt_rider() {
    int victim = -1;
    for (int id = 0; id < int(riders_.size()); ++id) {
      const RiderSession& r = riders_[std::size_t(id)];
      if (r.slot >= 0 && (victim < 0 || r.t_prefill_start > riders_[std::size_t(victim)].t_prefill_start)) victim = id;
    }
    if (victim < 0) return false;
    RiderSession& r = riders_[std::size_t(victim)];
    if (!r.prefill_done) {  // nothing emitted yet: back to the queue as it was
      r.prefill_done = true;
      r.generated = 0;
      r.pending_out.clear();
    }
    r.finished = true;
    r.clipped = true;
    r.stats.decode_seconds = seconds_since(r.t_decode_start);
    spdlog::info("rider {} preempted for main-context memory after {} tokens", victim, r.generated);
    release_rider(victim);
    return true;
  }

  void enable_riders() {
    const int riders = std::clamp(options_.batch_slots - 1, 1, 6);
    if (!spec_ || flash_ || options_.suffix_draft) {
      spdlog::warn("batched decode needs --spec without DFlash2 or suffix drafts: serving one request at a time");
      return;
    }
    const int slot_ctx = std::clamp(options_.slot_ctx, 2 * kRiderReserve, options_.max_ctx);
    try {
      rt_.enable_riders(riders, slot_ctx);
      if (!spec_->enable_batch()) return;
    } catch (const std::exception& e) {
      cudaGetLastError();
      spdlog::warn("batched decode disabled: {}", e.what());
      return;
    }
    riders_.assign(std::size_t(riders), RiderSession{});
    slot_owner_.assign(std::size_t(riders), -1);
    rider_logits_ = DeviceBuffer(std::size_t(UNPADDED_VOCAB) * sizeof(float));
    rider_sampled_ = DeviceBuffer(kernels::kMaxRiders * sizeof(std::int32_t));
    batch_hooks_.begin = [this](RiderInputs& in) { return batch_begin(in); };
    batch_hooks_.end = [this](std::span<const std::int32_t> t) { batch_end(t); };
    spdlog::info("batched decode: {} requests at once (main + {} riders, slot context {}, VRAM floor {} MiB, {} {:.0f} MiB free)",
                 riders + 1, riders, slot_ctx, options_.vram_floor_mib, vram_from_nvml() ? "NVML" : "cudaMemGetInfo",
                 double(vram_free_bytes()) / 1048576.0);
  }

  std::size_t rider_keep_free() const {
    return (std::size_t(std::max(0, options_.vram_floor_mib)) << 20) + (std::size_t(64) << 20);
  }
  bool vram_fits(std::size_t bytes) const { return vram_free_bytes() >= bytes + rider_keep_free(); }
  // free VRAM the expert tier leaves: the floor plus room for transient allocations (images, workspaces)
  std::size_t tier_keep_free() const {
    const char* e = std::getenv("INGINE_TIER_HEADROOM_MIB");
    const std::size_t headroom = std::size_t(e ? std::max(0, std::atoi(e)) : 192) << 20;
    return (std::size_t(std::max(0, options_.vram_floor_mib)) << 20) + headroom;
  }
  int riders_active() const {
    int n = 0;
    for (const RiderSession& r : riders_) n += r.active;
    return n;
  }

 public:
  // Idle time (nothing queued or running): grow the expert tier into free VRAM, a bounded batch per call.
  bool idle_work() override {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!tier_enabled_ || riders_active() > 0) return false;
    return rt_.tier_fill(tier_keep_free(), 48) > 0;
  }

 private:

  int slots_held() const {
    int n = 0;
    for (int o : slot_owner_) n += o >= 0;
    return n;
  }

  // a token sampled for a rider (prefill's first token or a decode row): emitted, and the next input
  void rider_emit(RiderSession& s, std::int32_t tok) {
    if (s.generated < int(s.forced.size())) tok = s.forced[std::size_t(s.generated)];
    ++s.generated;
    s.stats.generated_tokens = s.generated;
    s.pending_tok = tok;
    s.pending_out.push_back(tok);
    const bool stop = std::find(s.stop_ids.begin(), s.stop_ids.end(), tok) != s.stop_ids.end();
    if (s.generated >= s.max_new_tokens || stop) {
      s.finished = true;
      s.clipped = !stop && s.max_new_tokens < s.requested_tokens;
      s.stats.decode_seconds = seconds_since(s.t_decode_start);
    }
  }

  // The decoding riders' inputs in slot order (slots [0, d)), at most `limit`; maps more cache rows when a rider's
  // next position needs them (a rider that cannot grow ends as clipped).
  int rider_inputs(RiderInputs& in, int limit) {
    for (int slot = 0; slot < int(slot_owner_.size()); ++slot) {
      const int id = slot_owner_[std::size_t(slot)];
      if (id < 0) continue;
      RiderSession& s = riders_[std::size_t(id)];
      if (!s.prefill_done || s.finished || s.next_pos + 1 <= s.rows) continue;
      const int rows = std::min(rt_.slot_ctx(), s.rows + kRiderReserve);
      State& st = rt_.rider_state(slot);
      if (tier_enabled_) rt_.tier_release(slot_bytes(st, rows) - slot_bytes(st, s.rows), rider_keep_free());
      bool grown = rows > s.next_pos && vram_fits(slot_bytes(st, rows) - slot_bytes(st, s.rows));
      if (grown) {
        try {
          st.ensure_full_rows(rows);
          s.rows = rows;
        } catch (const std::exception& e) {
          cudaGetLastError();
          grown = false;
        }
      }
      if (!grown) {  // the slot is full: the scheduler continues the request as a main job
        s.finished = true;
        s.clipped = true;
        s.stats.decode_seconds = seconds_since(s.t_decode_start);
        release_rider(id);
      }
    }
    int n = 0;
    for (int slot = 0; slot < int(slot_owner_.size()) && n < limit; ++slot) {
      const int id = slot_owner_[std::size_t(slot)];
      if (id < 0) break;
      RiderSession& s = riders_[std::size_t(id)];
      if (!s.prefill_done || s.finished) break;  // decoding riders come first, in slots [0, d)
      in[n].token = s.pending_tok;
      in[n].position = s.next_pos;
      in[n].params = head::SamplingParams{s.sampling.temperature, s.sampling.top_k, s.sampling.top_p};
      in[n].rng = &s.rng;
      ++n;
    }
    return n;
  }

  // SpecLoop hooks (worker thread, inside generate()). Before a main round: the scheduler admits / cancels riders
  // and takes their output (a new rider's prefill runs here and vacates the arena lend), the lend is restored, and
  // the decoding riders ride along (at most the widest batch the runtime captured).
  int batch_begin(RiderInputs& in) {
    if (on_decode_round) on_decode_round();
    rt_.populate_prefill_lend();
    return rider_inputs(in, rt_.riders_max());
  }

  // After a round with n riders: rider i (slot i) gets its sampled token; riders that end give their slot back.
  void batch_end(std::span<const std::int32_t> tokens) {
    std::vector<int> ended;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const int id = slot_owner_.at(i);
      RiderSession& s = riders_[std::size_t(id)];
      ++s.next_pos;
      ++s.stats.spec_rounds;
      rider_emit(s, tokens[i]);
      if (s.finished) ended.push_back(id);
    }
    for (int id : ended) release_rider(id);
  }

  // Frees a rider's slot and moves the others down so that decoding riders hold slots [0, d) and a prefilling one
  // slot d (state copies on the stream; the stream is idle before any slot is unmapped).
  void release_rider(int id) {
    RiderSession& r = riders_.at(std::size_t(id));
    if (r.slot < 0) return;
    const cudaStream_t stream = rt_.stream();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    slot_unmap(rt_.rider_state(r.slot));
    slot_owner_[std::size_t(r.slot)] = -1;
    r.slot = -1;
    std::vector<int> order;  // holders: decoding first, then the prefilling one, each by current slot
    for (int pass = 0; pass < 2; ++pass)
      for (int slot = 0; slot < int(slot_owner_.size()); ++slot) {
        const int o = slot_owner_[std::size_t(slot)];
        if (o >= 0 && (riders_[std::size_t(o)].prefill_done != (pass == 1))) order.push_back(o);
      }
    for (int want = 0; want < int(order.size()); ++want) {
      RiderSession& s = riders_[std::size_t(order[std::size_t(want)])];
      if (s.slot == want) continue;
      State& dst = rt_.rider_state(want);
      State& src = rt_.rider_state(s.slot);
      slot_map(dst, s.rows, stream);
      slot_copy(dst, src, s.rows, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      slot_unmap(src);
      slot_owner_[std::size_t(s.slot)] = -1;
      slot_owner_[std::size_t(want)] = order[std::size_t(want)];
      s.slot = want;
    }
  }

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
    if (vision_) vision_->release_weights();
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
      if (rt_.state().elastic() && n + i + 3 > mapped_rows_) ensure_main_rows(n + i + 3);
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
    const std::size_t reuse_len = parked ? parked->ids.size() : extend ? prev.size() : checkpoint ? checkpoint_ids_.size() : 0;
    const PrefixHit hit =
        (!use_flash && prefix_budget_ > 0) ? find_prefix(ids, int(reuse_len) + kPrefixMinGain) : PrefixHit{};
    std::size_t start = 0;
    if (hit) {
      park_live();
      reset_state(st, stream);
      if (st.elastic()) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        st.shrink_full_rows(std::max<int>(int(n) + 8 + kMainStep, st.length));
      }
      if (drafter_) drafter_->reset();
      if (flash_) flash_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      restore_prefix(st, hit, stream);
      start = std::size_t(hit.pos);
      stats.reuse = Reuse::Prefix;
      if (drafter_) {  // the drafter's shortlist knows the prompt tail it would have noted
        const std::size_t tail_start = n > 6144 ? n - 6144 : 0;
        if (start > tail_start) drafter_->note_tokens(ids.subspan(tail_start, start - tail_start));
      }
    } else if (parked) {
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
      if (st.elastic()) {  // a new conversation: cache rows beyond what this request maps now go back
        CUDA_CHECK(cudaStreamSynchronize(stream));
        st.shrink_full_rows(std::max<int>(int(n) + 8 + kMainStep, st.length));
      }
      if (drafter_) drafter_->reset();
      if (flash_) flash_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      stats.reuse = Reuse::None;
    }
    st.length = int(start);  // decode steps advance the state without its host-side length
    std::vector<int> targets;
    if (!use_flash && prefix_budget_ > 0) {
      targets = snapshot_targets(ids, int(start));
      note_recent(ids);
    }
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
      const bool want_yield = !riders_.empty() && should_yield_prefill && should_yield_prefill(int(n - s));
      const std::size_t step_chunk = want_yield ? yield_chunk : chunk;
      int T = int(std::min(step_chunk, n - s));
      const int target = next_target(targets, int(s));
      if (target > 0 && target < int(s) + T) T = target - int(s);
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
          if (vision_->on_demand()) {  // room for the tower, its workspace and the rows: experts and riders give way
            const std::size_t need = vision_->acquire_bytes() + vision_->workspace_bytes(image.height, image.width) +
                                     embed_bytes + (std::size_t(64) << 20);
            const std::size_t keep = std::size_t(std::max(0, options_.vram_floor_mib)) << 20;
            if (tier_enabled_) rt_.tier_release(need, keep);
            while (vram_free_bytes() < need + keep && preempt_rider()) {
            }
          }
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
      if (target > 0 && int(s) == target) save_prefix(st, ids, target, targets.back());
      if (s < n && !riders_.empty() && should_yield_prefill && should_yield_prefill(int(n - s)) && on_prefill_yield) {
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
    if (vision_) vision_->release_weights();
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

  // ---- shared-prefix snapshots (RuntimeOptions::prefix_cache_mb). A chain holds the full-cache rows of a token
  // prefix in pinned host RAM and, at some of its positions, the rings and conv states there: together the exact
  // state after those tokens, for the main state or any rider slot. Least recently used chains are evicted.
  struct PrefixPoint {
    int pos = 0;
    std::unique_ptr<char, FreeHost> ring;
  };
  struct PrefixChain {
    std::vector<std::int32_t> ids;  // the tokens whose rows are held: [0, ids.size())
    std::unique_ptr<char, FreeHost> rows;
    int stride = 0;  // rows the host buffer holds per plane
    std::vector<PrefixPoint> points;  // ascending positions, all <= ids.size()
    std::size_t bytes = 0;
    std::uint64_t used = 0;
  };
  struct PrefixHit {
    PrefixChain* chain = nullptr;
    int pos = 0;
    std::size_t point = 0;
    explicit operator bool() const { return chain != nullptr; }
  };
  static constexpr int kSnapEvery = 4096;     // automatic snapshot positions: every kSnapEvery tokens up to ...
  static constexpr int kSnapAutoMax = 16384;  // ... this position
  static constexpr int kSnapMin = 2048;       // shorter shared prefixes are not worth a snapshot
  static constexpr int kPrefixMinGain = 1024; // restore only when it skips at least this many tokens more
  static constexpr std::size_t kRecentPrompts = 16, kRecentTokens = 65536;

  static std::size_t common_prefix(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    const std::size_t m = std::min(a.size(), b.size());
    return std::size_t(std::mismatch(a.begin(), a.begin() + std::ptrdiff_t(m), b.begin()).first - a.begin());
  }

  // The longest snapshot of a prefix of `ids` that leaves at least one token to prefill, if beyond `min_pos`.
  PrefixHit find_prefix(std::span<const std::int32_t> ids, int min_pos) {
    PrefixHit best;
    for (PrefixChain& c : chains_) {
      const std::size_t l = std::min(common_prefix(c.ids, ids), ids.size() - 1);
      for (std::size_t i = c.points.size(); i-- > 0;) {
        const int pos = c.points[i].pos;
        if (std::size_t(pos) <= l) {
          if (pos > min_pos && pos > best.pos) best = PrefixHit{&c, pos, i};
          break;
        }
      }
    }
    if (best) best.chain->used = ++clock_;
    return best;
  }

  void restore_prefix(State& st, const PrefixHit& hit, cudaStream_t stream) {
    restore_ring_snapshot(st, hit.chain->points[hit.point].ring.get(), stream);
    copy_full_rows(st, hit.chain->rows.get(), hit.chain->stride, 0, hit.pos, false, stream);
    st.length = hit.pos;
  }

  void note_recent(std::span<const std::int32_t> ids) {
    const std::size_t m = std::min(ids.size(), kRecentTokens);
    for (auto& r : recent_)
      if (r.size() == m && std::equal(r.begin(), r.end(), ids.begin())) return;
    recent_.emplace_back(ids.begin(), ids.begin() + std::ptrdiff_t(m));
    if (recent_.size() > kRecentPrompts) recent_.pop_front();
  }

  // Snapshot positions a prefill of `ids` from `start` passes (ascending): every kSnapEvery tokens up to
  // kSnapAutoMax, and where `ids` stops matching a recent prompt; not those a chain already holds for `ids`.
  std::vector<int> snapshot_targets(std::span<const std::int32_t> ids, int start) const {
    std::vector<int> t;
    const int n = int(ids.size());
    if (n <= kSnapMin) return t;
    for (int p = kSnapEvery; p <= std::min(kSnapAutoMax, n - 1); p += kSnapEvery) t.push_back(p);
    std::size_t shared = 0;
    for (const auto& r : recent_) shared = std::max(shared, common_prefix(r, ids));
    static const bool lcp_targets = [] {  // INGINE_PREFIX_LCP=0: only the chunk-aligned automatic positions (tests)
      const char* e = std::getenv("INGINE_PREFIX_LCP");
      return !e || std::atoi(e) != 0;
    }();
    if (lcp_targets && shared >= std::size_t(kSnapMin) && shared < std::size_t(n) && shared < kRecentTokens)
      t.push_back(int(shared));
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    std::erase_if(t, [&](int p) {
      if (p <= start) return true;
      for (const PrefixChain& c : chains_)
        if (common_prefix(c.ids, ids) >= std::size_t(p))
          for (const PrefixPoint& q : c.points)
            if (q.pos == p) return true;
      return false;
    });
    return t;
  }

  static int next_target(const std::vector<int>& targets, int pos) {
    for (int t : targets)
      if (t > pos) return t;
    return 0;
  }

  // Drops least recently used chains (never `keep`) until `need` more bytes fit the budget; false if they cannot.
  // Their ring snapshots go back to the pool (the next snapshots reuse the pinned blocks).
  bool make_prefix_room(std::size_t need, const PrefixChain* keep) {
    if (need > prefix_budget_) return false;
    bool synced = false;
    while (prefix_used_ + need > prefix_budget_) {
      auto lru = chains_.end();
      for (auto it = chains_.begin(); it != chains_.end(); ++it)
        if (&*it != keep && (lru == chains_.end() || it->used < lru->used)) lru = it;
      if (lru == chains_.end()) return false;
      if (!synced) CUDA_CHECK(cudaStreamSynchronize(rt_.stream())), synced = true;  // queued copies may read it
      prefix_used_ -= lru->bytes;
      for (PrefixPoint& q : lru->points)
        if (ring_pool_.size() < 4) ring_pool_.push_back(std::move(q.ring));
      chains_.erase(lru);
    }
    return true;
  }

  std::unique_ptr<char, FreeHost> ring_block() {
    if (!ring_pool_.empty()) {
      auto b = std::move(ring_pool_.back());
      ring_pool_.pop_back();
      return b;
    }
    return pinned(ring_bytes_);
  }

  static std::unique_ptr<char, FreeHost> pinned(std::size_t bytes) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
      (void)cudaGetLastError();
      return nullptr;
    }
    return std::unique_ptr<char, FreeHost>(static_cast<char*>(p));
  }

  // The state `st` holds `ids[0, pos)` (stream-ordered): keep a snapshot there. `plan` is the furthest position
  // this prefill will snapshot (sizes a new chain's rows). Best effort: no room or memory skips it.
  void save_prefix(State& st, std::span<const std::int32_t> ids, int pos, int plan) {
    try {
      const cudaStream_t stream = rt_.stream();
      PrefixChain* chain = nullptr;
      for (PrefixChain& c : chains_)
        if (c.ids.size() <= std::size_t(pos) && c.stride >= pos && common_prefix(c.ids, ids) >= c.ids.size() &&
            (!chain || c.ids.size() > chain->ids.size()))
          chain = &c;
      if (!chain) {
        const int stride = (std::max(pos, plan) + kSnapEvery - 1) / kSnapEvery * kSnapEvery;
        const std::size_t rows_bytes = row_bytes_ * std::size_t(stride);
        if (!make_prefix_room(rows_bytes + ring_bytes_, nullptr)) return;
        auto rows = pinned(rows_bytes);
        if (!rows) return;
        PrefixChain c;
        c.rows = std::move(rows);
        c.stride = stride;
        c.bytes = rows_bytes;
        prefix_used_ += rows_bytes;
        chains_.push_back(std::move(c));
        chain = &chains_.back();
      } else if (!make_prefix_room(ring_bytes_, chain)) {
        return;
      }
      chain->used = ++clock_;
      auto ring = ring_block();
      if (!ring) return;
      const int have = int(chain->ids.size());
      copy_full_rows(st, chain->rows.get(), chain->stride, have, pos, true, stream);
      save_ring_snapshot(st, ring.get(), stream);
      chain->ids.assign(ids.begin(), ids.begin() + pos);
      chain->points.push_back(PrefixPoint{pos, std::move(ring)});
      chain->bytes += ring_bytes_;
      prefix_used_ += ring_bytes_;
    } catch (const std::exception& e) {
      spdlog::warn("prefix snapshot at {} skipped: {}", pos, e.what());
    }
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

  RuntimeOptions options_;
  std::unique_ptr<Runtime> runtime_;
  Runtime& rt_;
  Prefiller prefiller_;
  std::unique_ptr<Drafter> drafter_;
  std::unique_ptr<DFlash2> flash_;  // declared before spec_: the loop holds a pointer to it
  std::unique_ptr<SpecLoop> spec_;
  std::vector<RiderSession> riders_;  // by rider id (empty: batched decode off)
  std::vector<int> slot_owner_;       // physical slot -> rider id (-1: free)
  BatchHooks batch_hooks_;
  int mapped_rows_ = 0;  // elastic main cache rows mapped (cached for the per-token check)
  bool tier_enabled_ = false;
  std::chrono::steady_clock::time_point last_refusal_log_{};
  DeviceBuffer rider_logits_, rider_sampled_;
  PinnedHostBuffer rider_host_{kernels::kMaxRiders * sizeof(std::int32_t)};
  std::unique_ptr<VisionEncoder> vision_;  // image input (RuntimeOptions::vision)
  ImageEmbedCache image_embed_cache_;      // host RAM LRU cache for encoded vision rows
  DeviceBuffer extra_lend_;                // permanent reclaimed-scratch pool for extra GPU decode experts
  DeviceBuffer chunk_tokens_, logits_, token_, taps_;
  PinnedHostBuffer host_token_;
  // prompt checkpoint (save_checkpoint) and the prompt it holds (empty: none)
  std::unique_ptr<PinnedHostBuffer> checkpoint_;
  std::size_t checkpoint_drafter_ = 0, checkpoint_logits_ = 0;  // byte offsets in checkpoint_
  std::vector<std::int32_t> checkpoint_ids_;
  std::vector<std::int32_t> tokens_in_state_;
  std::vector<Parked> parked_;
  std::list<PrefixChain> chains_;  // shared-prefix snapshots (stable addresses)
  std::vector<std::unique_ptr<char, FreeHost>> ring_pool_;  // pinned ring blocks of evicted snapshots
  std::deque<std::vector<std::int32_t>> recent_;  // the first tokens of recent prompts
  std::size_t prefix_budget_ = 0, prefix_used_ = 0, ring_bytes_ = 0, row_bytes_ = 0;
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
