// The token generator interface the server drives (mirror of engine.Engine.generate). CUDA-free so the
// scheduler, the HTTP layer and their tests build without the model; ingine_model implements make_generator.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;
  int top_k = 0;  // 0 => disabled
  std::optional<uint64_t> seed;
  // Teacher-forced replay (test/benchmark only; empty = off): generate() emits exactly these tokens
  // (max_new_tokens is capped at their count), running its real loop along them: plain decoding samples as
  // usual and then takes the forced token; speculative decoding accepts a draft iff it equals the forced token
  // and continues with the forced token after the accepted run. Fills GenerateStats::spec_trace.
  std::span<const int32_t> forced;
};

// The token whose embedding an image token replaces (<|unused_200054|>, the chat template's image placeholder).
inline constexpr std::int32_t IMAGE_PLACEHOLDER_ID = 200054;

// One image of a prompt. The chat template marks an image with one placeholder token; the prompt holds
// tokens() ids in its place, one per 40x40-pixel tile in raster order, whose embeddings the vision tower
// computes from the pixels. These ids are negative (never a vocabulary id) and a function of the image
// content and the tile index (image::token_id), so prompts compare equal exactly when their images do.
struct PromptImage {
  int pos = 0;                                           // prompt position of the image's first token
  int height = 0, width = 0;                             // pixels
  std::shared_ptr<const std::vector<std::uint8_t>> rgb;  // [height, width, 3]
  [[nodiscard]] int rows() const { return (height + 39) / 40; }
  [[nodiscard]] int cols() const { return (width + 39) / 40; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// A prompt: token ids and its images, in the order of their positions (without overlap).
struct Prompt {
  std::span<const std::int32_t> ids;
  std::span<const PromptImage> images;
};

// How the prompt reused the state of earlier requests (reused_tokens were not prefilled again).
enum class Reuse {
  None,        // empty state, the whole prompt prefilled
  Extend,      // the prompt extends the tokens in the state (previous prompt + processed generated tokens)
  Checkpoint,  // restored the checkpoint taken after the previous prompt's prefill (a prefix of this prompt)
  Parked,      // restored a parked conversation's checkpoint (a prefix of this prompt; RuntimeOptions::park_mb)
  Prefix,      // restored a shared-prefix snapshot (RuntimeOptions::prefix_cache_mb): a prefix another prompt had
};
inline const char* to_string(Reuse reuse) {
  switch (reuse) {
    case Reuse::Extend: return "extend";
    case Reuse::Checkpoint: return "checkpoint";
    case Reuse::Parked: return "parked";
    case Reuse::Prefix: return "prefix";
    default: return "none";
  }
}

// One speculative round of a forced replay: verify width, accepted drafts, the drafts that would have been
// accepted had all 7 been verified, and GPU time of the round's verify (+ acceptance) and of its draft.
struct SpecRoundRecord {
  int width = 0, accepted = 0, accepted_all = 0;
  float verify_ms = 0, draft_ms = 0;
};

struct ExpertRouteStats {
  std::uint64_t rounds = 0;
  std::uint64_t device_pairs = 0, host_pairs = 0, invalid_pairs = 0;
  std::uint64_t committed_device_pairs = 0, committed_host_pairs = 0;
  std::uint64_t host_logical_bytes = 0, host_unique_logical_bytes = 0;
};

struct GenerateStats {
  int prompt_tokens = 0, reused_tokens = 0, generated_tokens = 0;
  Reuse reuse = Reuse::None;
  double prefill_seconds = 0, decode_seconds = 0;
  int spec_rounds = 0, spec_accepted = 0;
  int spec_drafted = 0;  // drafts verified over all rounds (verify width - 1 per round)
  int spec_suffix_rounds = 0, spec_suffix_accepted = 0;
  std::vector<SpecRoundRecord> spec_trace;
  ExpertRouteStats expert_routes;
  // Images: tokens of the prompt's images, how many images the vision tower encoded for this request (those
  // not inside the reused prefix) and how many came from the host image-embedding cache; vision_seconds is
  // part of prefill_seconds.
  int image_tokens = 0, images_encoded = 0, images_cached = 0;
  double vision_seconds = 0;
};

struct RuntimeOptions {
  std::filesystem::path model_dir, ablation;  // empty ablation: original model
  int max_ctx = 65536;
  // Tokens per prefill chunk. Larger chunks stage experts fewer times and use more scratch.
  int prefill_chunk = 3072;
  bool dense_fp8 = true, kv_fp8 = false, spec = false;
  float spec_threshold = 0.8f;
  bool profile_spec = false;
  bool profile_experts = false;
  int spec_shortlist_rows = 32768;
  bool suffix_draft = false;
  // DFlash2 block-diffusion drafter (incoai/Inkling-2-Mini-DFlash2 checkpoint directory) in place of DSpark's
  // proposals; DSpark stays loaded for the loop's scratch. Empty: DSpark.
  std::filesystem::path dflash2_dir;
  // Conversation parking: device memory (MiB) for the checkpoints of conversations displaced by another
  // one, least recently used evicted, all released when a device allocation fails; 0 disables; negative:
  // min(3072, free memory after start-up - 4096), at least 0.
  int park_mb = -1;
  // Optional host-backed checkpoint budget. A positive value uses host RAM in place of device parking.
  int park_host_mb = 0;
  // Shared-prefix snapshots (pinned host RAM, MiB; 0: off): the state at a few positions of recent prompts (every
  // 4096 tokens up to 16K, and where a prompt stops matching a recent one), so a new prompt that starts the same
  // way (agents sharing a system prompt and tool list) prefills only from the longest such prefix. Main and riders.
  int prefix_cache_mb = 0;
  // Image input: load the vision tower (636 MB of the checkpoint, resident) and accept prompts with images.
  bool vision = false;
  // RTX 5080 port. embed_host: the token embedding table (0.93 GB BF16) stays in mapped pinned host memory;
  // the embedding kernels read only the rows of the tokens they embed (a few KB per step over PCIe).
  bool embed_host = false;
  // expert_plan: JSON file placing each layer's routed experts (tools/expert_plan.py): per layer an expert
  // order, `hot` experts in VRAM, then `keep - hot` in pinned host memory (read over PCIe), the rest pruned
  // (never routed: their router bias is -1e30, the top-8 weights renormalise over the kept experts).
  // Empty: every expert in VRAM.
  std::filesystem::path expert_plan;
  // VRAM (MiB) the prefill uses to stage a visit's host-resident experts (prompts read at device bandwidth
  // instead of over PCIe); 0: off.
  int prefill_stage_mib = 0;
  bool prefill_overlap = false;  // overlap the next expert copy with the current visit's non-expert work
  bool kv_v4 = false;  // symmetric INT4 global values, requires FP8 global keys
  bool kv_k4 = false;  // symmetric INT4 global keys + values (K4/V4)
  bool elastic_kv = false;  // reserve stable global-KV addresses and map device pages as needed
  // Batched decode: up to batch_slots requests at once (1 = one at a time). The first runs in the main state
  // (max_ctx, prompt checkpoints, speculative decoding); the others ("riders", text only, prompts up to slot_ctx)
  // each get a request slot whose caches are mapped from free VRAM when the request starts (admission waits while
  // vram_floor_mib would not stay free) and returned when it ends. Riders decode one row each inside the main
  // request's verify calls (one forward pass for all), or together while no main request decodes; while a long
  // prefill runs they are served between its chunks.
  int batch_slots = 1;
  int slot_ctx = 32768;
  int vram_floor_mib = 450;    // free VRAM (NVML view) admission keeps
  int read_yield_chunk = 2048;  // chunk rows during long prefill when a rider is active or waiting
  int read_yield_share = 25;   // % of previous long-prefill chunk wall time budgeted to the riders (1..90)
};

struct ShortStepResult {
  std::vector<std::int32_t> tokens;
  bool done = false;
  bool idle = false;     // rider_prefill: the rider is not prefilling
  bool clipped = false;  // done because the slot's context is full (the request wants more tokens)
  GenerateStats stats;
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;  // "inkling-2-mini-abliterated" with an ablation, else "inkling-2-mini"
  virtual int max_model_len() const = 0;     // = max_ctx
  // One request at a time. Emits sampled tokens in order through on_tokens (a speculative round emits several);
  // stops after a token in stop_ids, after max_new_tokens, or when on_tokens returns false (cancel).
  // Throws std::invalid_argument when the prompt does not fit max_ctx (reserve as engine.py does).
  virtual GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
  // The same for a prompt with images. Generators without image input take prompts without images only.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    if (!prompt.images.empty()) throw std::invalid_argument("this generator does not take images");
    return generate(prompt.ids, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  virtual bool supports_images() const { return false; }
  // Drafts a speculative round verifies at most (0 without speculation); GET /metrics reports it.
  virtual int spec_draft_window() const { return 0; }
  virtual int read_yield_chunk() const { return 512; }
  virtual int read_yield_share() const { return 25; }
  // ---- batched decode (riders, see RuntimeOptions::batch_slots), driven by the scheduler on the worker thread.
  // rider_slots(): how many requests can ride besides the main one (0 = off); rider_ctx(): the longest prompt plus
  // answer a rider holds. rider_begin claims a free slot for a request (false: its memory does not fit now; retry
  // later); rider_prefill runs one prefill chunk of at most max_chunk tokens (the first token comes with the last
  // one); rider_round decodes one token for every decoding rider together (false: none) when no main request
  // decodes (during its decode they ride along in its rounds); rider_take returns what a rider decoded since the
  // last take and whether it is done; rider_cancel frees the slot.
  virtual int rider_slots() const { return 0; }
  virtual int rider_ctx() const { return 0; }
  virtual bool rider_begin(int, std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>) {
    throw std::logic_error("batched decode not supported");
  }
  virtual bool rider_prefilling(int) const { return false; }
  virtual ShortStepResult rider_prefill(int, int) { throw std::logic_error("batched decode not supported"); }
  virtual bool rider_round() { return false; }
  virtual ShortStepResult rider_take(int) { throw std::logic_error("batched decode not supported"); }
  virtual void rider_cancel(int) noexcept {}
  // Called on the worker thread before every speculative round of the main request (rider admission and output).
  std::function<void()> on_decode_round;
  // Background work while nothing is queued or running (worker thread); true: call again (more to do).
  virtual bool idle_work() { return false; }
  // Progress hooks for GET /metrics, optional for generators: on_prefill_start(reused, prompt) once per request
  // when the reused prefix is known; on_prefill_chunk(tokens) as each prefill chunk finishes on the GPU (it runs
  // in a CUDA host callback, so it must not call CUDA).
  std::function<void(int, int)> on_prefill_start;
  std::function<void(int)> on_prefill_chunk;
  // Cooperative prefill yielding + mid-prefill cancellation hooks (set by Scheduler on the worker thread).
  // should_yield_prefill(remaining): serve riders between prefill chunks (remaining = prompt tokens still to prefill)
  std::function<bool(int)> should_yield_prefill;
  std::function<void(double)> on_prefill_yield;
  std::function<bool()> is_prefill_cancelled;
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);  // the model (ingine_model)

}  // namespace ingine::model
