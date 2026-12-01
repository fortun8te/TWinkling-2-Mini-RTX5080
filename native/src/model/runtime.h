// The model runtime shared by the Generator, the Prefiller and the speculative loop: one CUDA stream, the
// weights and ablation, the request state, and the fused decode step (fast.FastDecoder.decode) per call
// width M in {1, 2, 4, 8} replayed as CUDA graphs (engine.Engine.steps / graphs), with the state
// accessors engine.Engine._snapshot/_restore/_rollback need.
//
// Decode inputs live in device buffers the graphs read: buffers(m).token (int64 [m], one int64 [8] buffer
// shared by every width) and pos() (int64 [1], the first row's position; row i is at pos + i). Outputs:
// buffers(m).logits (fp32 [m, UNPADDED_VOCAB], softcapped), buffers(m).taps (bf16 [m, 4, H]) and, for widths
// captured with history, buffers(m).hist_*. Width 1 runs without history; widths 2, 4 and 8 (created when
// spec is on) with history (engine.py).
//
// Pipelined width-1 decoding (chain_*): a step's input token is the previous step's sampled token, moved on
// the device, so the host launches step N+1 before it reads token N; a step launched past the end of the
// generation (stop token, cancel) is undone. Device-selected verify widths (capture_switch, record_*): the
// speculative loop picks the verify width on the device, so the verify call is launched before the draft
// it depends on has finished.
#pragma once

#include "model/model_data.h"
#include "model/model_kernels.h"
#include "kernels/common/riders.h"

#include "core/host_memory.h"

#include "ingine/generator.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <vector>

namespace ingine::model {

// ---- loading (weights.load + FastDecoder._concat_projections/_stack_layer_params/_fp8_dense,
// model.Ablation.load/none, model.State)
Weights load_weights(const std::filesystem::path& model_dir, bool dense_fp8, cudaStream_t stream);
// RTX 5080 port: placement options (RuntimeOptions::embed_host, expert_plan).
struct WeightOptions {
  bool embed_host = false;
  std::filesystem::path expert_plan;
};
Weights load_weights(const std::filesystem::path& model_dir, bool dense_fp8, cudaStream_t stream,
                     const WeightOptions& placement);
// One layer as weights.load_layer (+ the decoder's derived tensors), for kernel tests; owns its memory.
Layer load_layer(const std::filesystem::path& model_dir, int l, bool dense_fp8, cudaStream_t stream,
                 std::vector<DeviceBuffer>& storage);
Ablation load_ablation(const std::filesystem::path& path);  // empty path: Ablation.none()
State make_state(int max_ctx, bool kv_fp8, bool kv_v4 = false, bool elastic_kv = false, bool kv_k4 = false);
// A request slot's State (batched decode riders): every tensor over VMM ranges with stable addresses, so CUDA
// graphs capture it once. Nothing is mapped until slot_map(rows): rings and conv states (fixed size) plus the full
// caches' first `rows` rows; it also resets the state (ring positions -1, conv states 0). slot_grow maps more rows,
// slot_unmap returns every page. slot_bytes(rows) is what slot_map(rows) maps in total.
State make_slot_state(int max_ctx, bool kv_fp8, bool kv_v4, bool kv_k4);
std::size_t slot_bytes(const State& st, int rows);
void slot_map(State& st, int rows, cudaStream_t stream);
void slot_unmap(State& st);
// dst (mapped for `rows`) = src: rings, positions, conv states and the full caches' rows [0, rows). Stream-ordered.
void slot_copy(State& dst, const State& src, int rows, cudaStream_t stream);
// Prefix snapshots of any State (the main one or a rider slot): its rings, ring positions and conv states (the
// same bytes for every State of one model), and rows of its full caches in a host layout of 2 * NUM_FULL_VISITS
// planes (keys, then values) of `stride` rows each. Stream-ordered copies; the host side may be pinned or mapped.
std::size_t ring_snapshot_bytes(const State& st);
void save_ring_snapshot(const State& st, void* dst, cudaStream_t stream);
void restore_ring_snapshot(State& st, const void* src, cudaStream_t stream);
std::size_t full_row_bytes(const State& st);  // one position across every full visit (keys and values)
void copy_full_rows(State& st, void* host, int stride, int begin, int end, bool to_host, cudaStream_t stream);
Buffers make_buffers(int m);
Buffers alias_buffers(const Buffers& base, int m);

// model.State.reset: ring_pos = -1, conv states = 0, length = 0 (caches keep their contents).
void reset_state(State& state, cudaStream_t stream);

// Batched decode: rows [split, split + n) of a decode call are single rows of other sequences ("riders"), each
// with its own state and position (Decoder::decode). split == 0: no main rows.
struct RiderRows {
  int split = 0, n = 0;
  std::array<State*, kernels::kMaxRiders> state{};
  std::array<const std::int64_t*, kernels::kMaxRiders> pos{};  // int64 device: the rider's position
};

// ---- fast.FastDecoder
class Decoder {
 public:
  Decoder(const Weights& w, const Ablation& abl, State& st, bool pdl = true);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // fast.FastDecoder.decode: runs b.m consecutive tokens b.token at positions *pos, *pos + 1, ...;
  // logits in b.logits, taps in b.taps, conv inputs in b.hist_* when `history`. Graph capturable once it
  // ran eagerly for `b` (pointer tables are built on first use).
  // With expert_routes, the router outputs use one [NUM_VISITS, m, TOP_K] device buffer.
  void decode(Buffers& b, const std::int64_t* pos, bool history, cudaStream_t stream, int* expert_routes = nullptr,
              const RiderRows* riders = nullptr);

  void* lend_table() { return lend_table_.p; }
  int* lend_active() { return static_cast<int*>(lend_active_.p); }

 private:
  const std::int64_t* block_table(const std::vector<const float*>& blocks);

  const Weights& w_;
  const Ablation& abl_;
  State& st_;
  bool pdl_;
  DeviceBuffer attn_ws_;  // attn workspace for up to 8 rows (zeroed once)
  std::array<DeviceBuffer, kernels::kMaxRiders> rider_ws_;  // the riders' attention workspaces
  // riders' attention runs on side streams, concurrently with the main rows' (graph branches when captured)
  std::array<cudaStream_t, kernels::kMaxRiders> side_{};
  std::array<cudaEvent_t, kernels::kMaxRiders + 1> fork_join_{};
  bool parallel_attn_ = true;
  bool rider_tc_ = false;  // INGINE_RIDER_TC=1: riders' attention on the tensor-core path (measured no closer to
                           // the main path's output, and slower)
  DeviceBuffer lend_table_;   // kernels::moe::ExpertLend[LAYERS]
  DeviceBuffer lend_active_;  // int32[1]: 1 while Prefiller arena holds lent cold experts
  std::map<std::vector<const float*>, DeviceBuffer> tables_;  // device pointer tables for mix
  std::array<DeviceBuffer, 2> segments_;  // proj segment tables: [single-input sliding, three-input]
  DeviceBuffer full_segments_;
};

// An instantiated CUDA graph (move-only).
class GraphExec {
 public:
  GraphExec() = default;
  explicit GraphExec(cudaGraphExec_t exec) : exec_(exec) {}
  ~GraphExec();
  GraphExec(GraphExec&& o) noexcept : exec_(o.exec_) { o.exec_ = nullptr; }
  GraphExec& operator=(GraphExec&& o) noexcept;
  GraphExec(const GraphExec&) = delete;
  GraphExec& operator=(const GraphExec&) = delete;

  void launch(cudaStream_t stream) const;
  explicit operator bool() const { return exec_ != nullptr; }

 private:
  cudaGraphExec_t exec_ = nullptr;
};

// ---- Runtime
class Runtime {
 public:
  // Loads the weights (options.model_dir, dense_fp8) and ablation (options.ablation).
  explicit Runtime(const RuntimeOptions& options);
  // Uses the given weights and ablation (tests, tools); options.model_dir and ablation are not read.
  Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  const RuntimeOptions& options() const { return options_; }
  cudaStream_t stream() const { return stream_; }
  const Weights& weights() const { return weights_; }
  const Ablation& ablation() const { return ablation_; }
  State& state() { return state_; }
  const State& state() const { return state_; }

  // Call widths available: {1}, or {1, 2, 4, 8} with options.spec.
  bool has_width(int m) const;
  std::span<const int> verify_widths() const;  // {2, 4, 8} with spec, else empty
  Buffers& buffers(int m);
  std::int64_t* pos() { return static_cast<std::int64_t*>(pos_.p); }

  // Stream-ordered step inputs: buffers(tokens.size()).token = tokens, pos = position (a kernel; no copy).
  void set_inputs(std::span<const std::int32_t> tokens, int position);
  // Replays width m's graph; returns buffers(m).logits (device). Stream-ordered, no host sync.
  const float* run_step(int m);
  // set_inputs + run_step for one token (engine._decode_logits).
  const float* decode_logits(std::int32_t token, int position);
  // The same step without graphs (validation, tests).
  const float* run_step_eager(int m);

  // ---- pipelined width-1 decoding
  // After a sampler wrote the token of `position` to `sampled` (device int32 [1]): the width-1 inputs become
  // (*sampled, position), the token is published to the host, and what the step at `position` will overwrite
  // is recorded (StepUndo, by position parity). Stream-ordered; chain_token(position) waits for it.
  void chain_advance(const std::int32_t* sampled, int position);
  // Waits for chain_advance(position) and returns its token.
  std::int32_t chain_token(int position);
  // Undoes the width-1 step at `position`: it must be the last decode step run, launched after
  // chain_advance(position) and before any later chain_advance. Stream-ordered.
  void chain_undo(int position);

  // engine._snapshot/_restore over ring_pos + conv states (device copies, stream-ordered).
  struct Snapshot {
    std::vector<DeviceBuffer> tensors;
  };
  Snapshot snapshot();
  void restore(const Snapshot& snap);

  // Prompt checkpoints: everything a decode step or prefill at later positions overwrites (the sliding rings
  // with their positions and the conv states; the full-attention caches are position-addressed and need
  // only the length). save_checkpoint copies it to `dst` (device or pinned host memory, checkpoint_bytes()
  // long); restore_checkpoint puts it back, so the state equals the one at the save up to rows past its
  // length, which nothing reads before overwriting. Stream-ordered.
  std::size_t checkpoint_bytes() const;
  void save_checkpoint(void* dst);
  void restore_checkpoint(const void* src);

  // Conversation parking: a checkpoint holds everything but the full-attention caches; save_full_rows copies
  // their rows [0, n) (k and v of every full visit, positions 0..n-1) to `dst` (device or pinned host memory,
  // full_rows_bytes(n) long, packed), restore_full_rows puts them back. A checkpoint taken at length n plus
  // its full rows [0, n) restore the state exactly, whatever ran in between. Stream-ordered.
  std::size_t full_rows_bytes(int n) const;
  void save_full_rows(void* dst, int n, cudaMemcpyKind direction = cudaMemcpyDefault);
  void restore_full_rows(const void* src, int n, cudaMemcpyKind direction = cudaMemcpyDefault);

  // Speculative rollback (engine._generate_spec / _rollback). save_verify before a verify call of m rows at
  // P..P+m-1 saves the conv states and the ring slots (P + i) % WINDOW the call will overwrite;
  // rollback(P, commit, m) after it leaves the state as after its first `commit` rows (no-op if
  // commit == m). Uses buffers(m).hist_* (the call must run with history). Stream-ordered kernels.
  void save_verify(int P, int m);
  void rollback(int P, int commit, int m, int hist_rows = 0);  // hist_rows: the call's rows (0 = m)

  // ---- device-selected verify widths (graph building; `stream` is a capturing stream)
  // A graph of `head` (captured; it must set the switch condition to an index into verify_widths()) followed
  // by a switch node whose branch i is `branch(verify_widths()[i])` (captured).
  // `widths` (default verify_widths()) are the branches' widths.
  GraphExec capture_switch(const std::function<void(cudaStream_t, cudaGraphConditionalHandle)>& head,
                           const std::function<void(cudaStream_t, int)>& branch, std::span<const int> widths = {});
  // Records width m's decode step, save_verify(*pos(), m) and rollback(*pos(), *accepted + 1, m) on `stream`
  // (positions and the accepted count read on the device).
  void record_step(int m, cudaStream_t stream);
  void record_save_verify(int m, cudaStream_t stream);
  void record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream);
  std::int64_t* tokens() { return static_cast<std::int64_t*>(token_.p); }  // the shared int64 [8] input tokens

  // Diagnostic: enqueue a pinned-host copy after the target graph. Count only after that copy completes
  // and before staging another round. `committed` includes the anchor and verified drafts kept.
  void stage_expert_routes();
  void count_expert_routes(int width, int committed, ExpertRouteStats& totals) const;

  // Total bytes of host-resident (cold) experts across all tiered layers (for sizing reclaimed lend pools).
  std::size_t cold_expert_bytes() const;
  // Prefiller arena lending: reuse the idle prefill scratch + staging arena during decode (and optional
  // permanent reclaimed VRAM pool `extra`) to cache extra cold experts in VRAM (bit-identical, CUDA-graph safe).
  void setup_prefill_lend(void* arena, std::size_t arena_bytes, void* extra = nullptr, std::size_t extra_bytes = 0);
  void populate_prefill_lend();
  void vacate_prefill_lend();

  // ---- expert tier (v3): free VRAM holds copies of host-resident experts (TieredBuffer::promote), most valuable
  // first, and gives them back on demand. Callers synchronise the device around fills and releases.
  // setup_tier() orders the steps (one expert of one layer each) after setup_prefill_lend; tier_fill promotes steps
  // while free VRAM stays above `keep_free` (at most max_steps; returns steps promoted); tier_release demotes the
  // most recent steps until `need` bytes are free above `keep_free` (returns bytes released).
  void setup_tier();
  int tier_fill(std::size_t keep_free, int max_steps);
  std::size_t tier_release(std::size_t need, std::size_t keep_free);
  int tier_steps() const { return tier_next_; }
  std::size_t tier_bytes() const;

  // ---- batched decode: request slots ("riders") decoded one row each inside the main request's verify calls, or
  // together without it (run_rider_step). Each slot's State is VMM-backed (make_slot_state): mapped while a
  // request holds it. With n riders the main verify widths are batch_widths(n) = {2, 4, 8 - n} (at most 8 rows).
  void enable_riders(int riders, int slot_ctx);
  int riders_max() const { return int(rider_states_.size()); }
  int slot_ctx() const { return slot_ctx_; }
  State& rider_state(int i) { return rider_states_.at(std::size_t(i)); }
  std::vector<int> batch_widths(int n) const;
  // The riders' input tokens and positions (rider i: tokens[i] at positions[i]) for the next call. Stream-ordered.
  void set_rider_inputs(int n, const std::int32_t* tokens, const int* positions);
  // For main width m (>= 1) and n riders: the riders' tokens into rows m.., the (m + n)-row decode (history on), and
  // the riders' logits rows copied to rider_logits() [n, V]. Captured into the batch verify branches.
  void record_batch_step(int m, int n, cudaStream_t stream);
  // record_rollback for the main rows of such a call.
  void record_batch_rollback(int m, int n, const std::int32_t* accepted, cudaStream_t stream);
  // One decode call of n riders and no main rows (graph); their logits in rider_logits(). Stream-ordered.
  void run_rider_step(int n);
  const float* rider_logits() const { return static_cast<const float*>(rider_logits_.p); }

 private:
  struct LendCopy {
    void* dst = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0;
    bool pad_zero = false;
  };
  void init();
  void record_rider_step(int n, cudaStream_t stream);
  void capture(int m, bool history);
  StatePtrs state_ptrs() const;

  RuntimeOptions options_;
  cudaStream_t stream_ = nullptr;
  Weights weights_;
  Ablation ablation_;
  State state_;
  std::unique_ptr<Decoder> decoder_;
  int slot_ctx_ = 0;
  std::vector<State> rider_states_;
  DeviceBuffer rider_pos_, rider_tok_, rider_logits_;  // int64 [7], int32 [7], fp32 [7, V]
  std::map<int, cudaGraphExec_t> rider_graphs_;        // rider-only calls by rider count
  DeviceBuffer pos_, token_;
  Buffers buffers_base_;
  std::map<int, Buffers> buffers_;
  std::map<int, bool> history_;
  std::map<int, cudaGraphExec_t> graphs_;
  std::vector<int> verify_widths_;
  // rollback scratch (VerifyBackup) and the width-1 undo records (StepUndo by position parity)
  DeviceBuffer backup_storage_;
  VerifyBackup backup_{};
  std::array<DeviceBuffer, 2> undo_storage_;
  std::array<StepUndo, 2> undo_{};
  MappedHostBuffer chain_host_;  // int32 [2]: tokens published by chain_advance, by position parity
  std::array<cudaEvent_t, 2> chain_done_{};
  cudaStream_t capture_stream_ = nullptr;
  DeviceBuffer expert_routes_;
  std::unique_ptr<PinnedHostBuffer> expert_routes_host_;
  std::vector<std::array<std::size_t, EXPERTS>> expert_host_bytes_;
  std::vector<LendCopy> lend_copies_;
  std::array<int, LAYERS> lend_n_{};  // experts lent per layer (arena + permanent)
  struct TierStep {
    std::vector<std::pair<int, std::uint32_t>> chunks;  // (tiered buffer, chunk)
  };
  std::vector<TierStep> tier_steps_;
  std::vector<std::vector<std::uint16_t>> tier_refs_;  // per tiered buffer, per chunk: promoted steps using it
  int tier_next_ = 0;                                  // steps [0, tier_next_) are promoted
  int lend_total_ = 0;
  bool lend_populated_ = false;
};

// The Generator (make_generator) over given weights and ablation, for tests: plain decoding only
// (options.spec needs the drafter's files in model_dir).
std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation);

}  // namespace ingine::model
