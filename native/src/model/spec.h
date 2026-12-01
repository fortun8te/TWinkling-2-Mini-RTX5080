// DSpark speculative decoding loop: C++ port of engine.Engine._generate_spec / _accept / _rollback.
//
// Per round: the drafter proposes 7 tokens after the anchor (the last sampled, not yet processed token at
// position P); only the leading drafts whose confidence (max softmax probability) exceeds
// options.spec_threshold are verified, in the smallest verify width of {2, 4, 8} holding anchor + them; the
// verify call runs the target's decode step of that width (history + taps); acceptance is the longest
// prefix equal to the target argmax (greedy) or speculative rejection sampling against the drafts' own
// distributions (sampled, exact for the target's distribution); rejected rows are rolled back (conv states
// from the call's history, ring slots from the backup), the accepted rows' taps become draft context, and
// the accepted drafts plus the correction/bonus token are emitted.
//
// The width choice, the backup, the acceptance and the rollback run on the device (two graphs with a switch
// over the verify widths), and so do the commit of the accepted rows and the next draft (Drafter::advance,
// bound to this loop's device buffers), so a round and the next draft are launched as a whole: one host
// synchronisation per round, after the acceptance, while the next draft already runs.
#pragma once

#include "kernels/head/head.h"
#include "model/drafter.h"
#include "model/dflash2.h"
#include "model/runtime.h"

#include "ingine/generator.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ingine::model {

// Other requests decoded together with the main one (batched decode, Runtime::record_batch_step): before each
// round `begin` may admit them (a new one's prefill runs on the stream there) and returns how many ride along in
// this round (0..riders_max), each with its input token, position and sampler; `end` receives the token sampled
// from each rider's row once the round completed.
struct RiderInput {
  std::int32_t token = 0;
  int position = 0;
  kernels::head::SamplingParams params{};
  kernels::head::SamplerRng* rng = nullptr;
};
using RiderInputs = std::array<RiderInput, kernels::kMaxRiders>;
struct BatchHooks {
  std::function<int(RiderInputs&)> begin;
  std::function<void(std::span<const std::int32_t>)> end;
};

class SpecLoop {
 public:
  // Captures the verify graph (verify_select -> switch { save_verify + decode(m) }) for `rt` and `drafter`
  // (same stream; rt with the verify widths). Both must outlive the loop.
  // flash: optional DFlash2 drafter whose proposals replace DSpark's (greedy and forced replay); the DSpark
  // drafter then only lends its acceptance scratch and is not advanced.
  SpecLoop(Runtime& rt, Drafter& drafter, DFlash2* flash = nullptr);
  ~SpecLoop();
  SpecLoop(const SpecLoop&) = delete;
  SpecLoop& operator=(const SpecLoop&) = delete;

  // Generates after a prefill: `token` is the first sampled token (not yet processed), at position
  // P = tokens_in_state.size(); the drafter must hold every position before P (drafter.length() == P).
  // Emits tokens through on_tokens (several per round; stops after a token in stop_ids, after
  // max_new_tokens tokens, or when on_tokens returns false). Appends every processed token to
  // tokens_in_state and sets stats.generated_tokens, spec_rounds and spec_accepted. Sampled acceptance draws
  // from `rng` (and seeds the drafter's Gumbel noise from it). The caller reserves BLOCK positions of
  // max_ctx for the verify calls (engine.generate: prompt + max_new_tokens + 8 <= max_ctx).
  void generate(std::int32_t token, int max_new_tokens, const Sampling& sampling, kernels::head::SamplerRng& rng,
                std::span<const std::int32_t> stop_ids,
                const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                std::vector<std::int32_t>& tokens_in_state, const BatchHooks* batch = nullptr);

  // Captures the batch verify graphs (after Runtime::enable_riders). False if the runtime has no riders.
  bool enable_batch();
  bool has_batch() const { return !batch_verify_.empty(); }
  // Called before each round with the cache rows it needs (elastic main caches grow on demand).
  std::function<void(int)> on_rows;

 private:
  void generate_flash(std::int32_t token, int max_new_tokens, const Sampling& sampling,
                      std::span<const std::int32_t> stop_ids,
                      const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                      std::vector<std::int32_t>& tokens_in_state);
  // The accept graph (width_select -> switch { accept + rollback + publish }) for this sampling setup.
  void prepare_accept(const Sampling& sampling);

  Runtime& rt_;
  Drafter& drafter_;
  DFlash2* flash_ = nullptr;
  Drafter::Draft draft_{};             // the drafter's fixed output buffers
  DeviceBuffer width_;                 // int32: the verify width chosen on the device
  DeviceBuffer coupled_seed_;          // uint64: shared exponential-race seed for coupled speculative sampling
  MappedHostBuffer record_;            // VerifyRecord of the last round
  MappedHostBuffer forced_window_;     // forced replay: int32 [8], the forced tokens after the round's anchor
  MappedHostBuffer suffix_input_;             // optional greedy lookup tokens and confidence
  GraphExec verify_, accept_, suffix_verify_, suffix_accept_, flash_verify_, flash_accept_;
  std::vector<GraphExec> batch_verify_, batch_accept_;  // by rider count (index n - 1)
  DeviceBuffer rider_sampled_;    // int32 [7]: the riders' sampled tokens
  MappedHostBuffer rider_host_;   // int32 [7]: the same, for the host
  struct AcceptKey {
    bool greedy, forced;
    float temperature, top_p;
    int top_k;
    bool operator==(const AcceptKey&) const = default;
  };
  AcceptKey accept_key_{};
  cudaEvent_t done_ = nullptr;
};

}  // namespace ingine::model
