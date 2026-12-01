// Model runtime: weights + ablation + state + decoder, decode graphs per call width (engine.Engine._capture),
// state snapshots and speculative rollback (engine.Engine._snapshot/_restore/_rollback), pipelined width-1
// steps and the switch graphs of device-selected verify widths.
#include "model/runtime.h"

#include "core/device.h"
#include "kernels/common/value4.h"
#include "kernels/moe/moe.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>

namespace ingine::model {
namespace {

constexpr int kMaxWidth = 8;
constexpr std::array<int, 3> kVerifyWidths = {2, 4, 8};
constexpr std::size_t kExpertRouteBytes = std::size_t(NUM_VISITS) * kMaxWidth * TOP_K * sizeof(int);

cudaStream_t make_high_priority_stream() {
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  cudaStream_t s = nullptr;
  CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, hi));
  return s;
}

DeviceBuffer device_copy(const Tensor& t, cudaStream_t stream) {
  DeviceBuffer b(t.bytes());
  CUDA_CHECK(cudaMemcpyAsync(b.p, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
  return b;
}

// Carves consecutive 256-byte aligned pieces out of one allocation.
struct Carve {
  char* p;
  template <class T>
  T* take(std::size_t count) {
    T* r = reinterpret_cast<T*>(p);
    p += (count * sizeof(T) + 255) / 256 * 256;
    return r;
  }
};
constexpr std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

constexpr std::size_t kUndoBytes = carved(std::size_t(NUM_VISITS) * CONV_ROW_FLOATS * 4) +
                                   2 * carved(std::size_t(NUM_SLIDING_VISITS) * KV_DIM * 2) +
                                   carved(std::size_t(NUM_SLIDING_VISITS) * 8);
constexpr std::size_t kBackupBytes = 2 * carved(std::size_t(NUM_VISITS) * 3 * KV_DIM * 4) +
                                     2 * carved(std::size_t(NUM_VISITS) * 3 * HIDDEN * 4) +
                                     2 * carved(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM * 2) +
                                     carved(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * 8);

}  // namespace

GraphExec::~GraphExec() {
  if (exec_) cudaGraphExecDestroy(exec_);
}

GraphExec& GraphExec::operator=(GraphExec&& o) noexcept {
  if (this != &o) {
    if (exec_) cudaGraphExecDestroy(exec_);
    exec_ = o.exec_;
    o.exec_ = nullptr;
  }
  return *this;
}

void GraphExec::launch(cudaStream_t stream) const {
  if (!exec_) throw std::logic_error("GraphExec::launch: empty graph");
  CUDA_CHECK(cudaGraphLaunch(exec_, stream));
}

Runtime::Runtime(const RuntimeOptions& options) : options_(options) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  stream_ = make_high_priority_stream();
  weights_ = load_weights(options.model_dir, options.dense_fp8, stream_, WeightOptions{options.embed_host, options.expert_plan});
  ablation_ = load_ablation(options.ablation);
  init();
}

Runtime::Runtime(const RuntimeOptions& options, Weights weights, Ablation ablation)
    : options_(options), weights_(std::move(weights)), ablation_(std::move(ablation)) {
  if (options.max_ctx < 16) throw std::invalid_argument("max_ctx must be at least 16");
  stream_ = make_high_priority_stream();
  init();
}

void Runtime::init() {
  const RuntimeOptions& options = options_;
  state_ = make_state(options.max_ctx, options.kv_fp8, options.kv_v4, options.elastic_kv, options.kv_k4);
  state_.ensure_full_rows(kMaxWidth);  // eager graph warmup writes starting at position 0
  decoder_ = std::make_unique<Decoder>(weights_, ablation_, state_, true);
  pos_ = DeviceBuffer(sizeof(std::int64_t));
  pos_.fill(0);
  token_ = DeviceBuffer(kMaxWidth * sizeof(std::int64_t));
  token_.fill(0);
  CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
  for (cudaEvent_t& e : chain_done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  chain_host_ = MappedHostBuffer(2 * sizeof(std::int32_t));
  if (options.profile_experts) {
    expert_routes_ = DeviceBuffer(kExpertRouteBytes);
    expert_routes_.fill(0);
    expert_routes_host_ = std::make_unique<PinnedHostBuffer>(kExpertRouteBytes);
    expert_host_bytes_.resize(LAYERS);
    for (int l = 0; l < LAYERS; ++l) {
      const auto& ex = weights_.layers[l].experts;
      for (const Tensor* tensor : {&ex.w13, &ex.w13_scale, &ex.w2, &ex.w2_scale}) {
        const auto mapping = std::find_if(weights_.tiered.begin(), weights_.tiered.end(),
                                          [tensor](const auto& span) { return span.data() == tensor->data; });
        if (mapping == weights_.tiered.end()) continue;  // standalone device allocation
        // Mappings round up the device boundary independently for each tensor. An expert may straddle it.
        const std::size_t stride = tensor->bytes() / EXPERTS;
        const std::size_t device_bytes = mapping->device_bytes();
        for (int e = 0; e < weights_.experts_keep[l]; ++e) {
          const std::size_t offset = std::size_t(e) * stride;
          const std::size_t on_device = offset < device_bytes ? std::min(stride, device_bytes - offset) : 0;
          expert_host_bytes_[l][e] += stride - on_device;
        }
      }
    }
  }
  const std::size_t ring_elem = state_.ring_fp8 ? 1 : 2;
  for (int i = 0; i < 2; ++i) {
    undo_storage_[i] = DeviceBuffer(kUndoBytes);
    Carve c{static_cast<char*>(undo_storage_[i].p)};
    undo_[i].conv = c.take<float>(std::size_t(NUM_VISITS) * CONV_ROW_FLOATS);
    undo_[i].k = c.take<std::uint8_t>(std::size_t(NUM_SLIDING_VISITS) * KV_DIM * ring_elem);
    undo_[i].v = c.take<std::uint8_t>(std::size_t(NUM_SLIDING_VISITS) * KV_DIM * ring_elem);
    undo_[i].pos = c.take<std::int64_t>(NUM_SLIDING_VISITS);
  }

  buffers_base_ = make_buffers(options.spec ? kMaxWidth : 1);
  buffers_.emplace(1, alias_buffers(buffers_base_, 1));
  history_[1] = false;
  if (options.spec) {
    for (int w : kVerifyWidths) {
      buffers_.emplace(w, alias_buffers(buffers_base_, w));
      history_[w] = true;
      verify_widths_.push_back(w);
    }
    backup_storage_ = DeviceBuffer(kBackupBytes);
    Carve c{static_cast<char*>(backup_storage_.p)};
    for (int i = 0; i < 4; ++i) backup_.conv[i] = c.take<float>(std::size_t(NUM_VISITS) * 3 * CONV_COLS[i]);
    backup_.k = c.take<std::uint8_t>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM * ring_elem);
    backup_.v = c.take<std::uint8_t>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth * KV_DIM * ring_elem);
    backup_.pos = c.take<std::int64_t>(std::size_t(NUM_SLIDING_VISITS) * kMaxWidth);
  }
  // every width reads its tokens from the shared buffer (set_inputs, chain_advance and the verify selector
  // write one place)
  for (auto& [m, b] : buffers_) b.token = rm(token_.p, DType::I64, {m});
  for (const auto& [m, history] : history_) capture(m, history);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

Runtime::~Runtime() {
  if (stream_) cudaStreamSynchronize(stream_);
  if (short_graph_) {
    cudaGraphExecDestroy(short_graph_);
    short_graph_ = nullptr;
  }
  short_decoder_.reset();
  for (auto& [m, exec] : graphs_) cudaGraphExecDestroy(exec);
  graphs_.clear();
  decoder_.reset();
  for (cudaEvent_t e : chain_done_)
    if (e) cudaEventDestroy(e);
  if (capture_stream_) cudaStreamDestroy(capture_stream_);
  if (stream_) cudaStreamDestroy(stream_);
}

bool Runtime::has_width(int m) const { return buffers_.count(m) != 0; }

std::span<const int> Runtime::verify_widths() const { return verify_widths_; }

Buffers& Runtime::buffers(int m) {
  auto it = buffers_.find(m);
  if (it == buffers_.end()) throw std::invalid_argument("no decode buffers for width " + std::to_string(m));
  return it->second;
}

StatePtrs Runtime::state_ptrs() const {
  StatePtrs p;
  p.conv[0] = ptr<float>(state_.conv_k);
  p.conv[1] = ptr<float>(state_.conv_v);
  p.conv[2] = ptr<float>(state_.conv_attn);
  p.conv[3] = ptr<float>(state_.conv_mlp);
  p.k_ring = state_.k_ring.data;
  p.v_ring = state_.v_ring.data;
  p.ring_pos = ptr<std::int64_t>(state_.ring_pos);
  p.ring_fp8 = state_.ring_fp8;
  return p;
}

void Runtime::capture(int m, bool history) {
  // warm up so the pointer tables and kernel attributes are set outside capture; the scratch writes to the
  // conv states and ring positions are undone afterwards (the cache rows it wrote are never valid)
  const Snapshot saved = snapshot();
  Buffers& b = buffers(m);
  auto* expert_routes = static_cast<int*>(expert_routes_.p);
  for (int i = 0; i < 2; ++i) decoder_->decode(b, pos(), history, stream_, expert_routes);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    decoder_->decode(b, pos(), history, stream_, expert_routes);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  graphs_[m] = exec;
  restore(saved);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::set_inputs(std::span<const std::int32_t> tokens, int position) {
  const int m = int(tokens.size());
  buffers(m);  // the width must exist
  set_step_inputs(tokens.data(), m, position, this->tokens(), pos(), stream_);
}

const float* Runtime::run_step(int m) {
  auto it = graphs_.find(m);
  if (it == graphs_.end()) throw std::invalid_argument("no decode graph for width " + std::to_string(m));
  CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
  return static_cast<const float*>(buffers(m).logits.data);
}

const float* Runtime::run_step_eager(int m) {
  Buffers& b = buffers(m);
  decoder_->decode(b, pos(), history_.at(m), stream_, static_cast<int*>(expert_routes_.p));
  return static_cast<const float*>(b.logits.data);
}

const float* Runtime::decode_logits(std::int32_t token, int position) {
  const std::int32_t t[1] = {token};
  set_inputs(t, position);
  return run_step(1);
}

void Runtime::chain_advance(const std::int32_t* sampled, int position) {
  const int k = position & 1;
  model::chain_advance(sampled, tokens(), pos(), position, static_cast<std::int32_t*>(chain_host_.device_ptr()) + k,
                       state_ptrs(), undo_[k], stream_);
  CUDA_CHECK(cudaEventRecord(chain_done_[k], stream_));
}

std::int32_t Runtime::chain_token(int position) {
  const int k = position & 1;
  CUDA_CHECK(cudaEventSynchronize(chain_done_[k]));
  return static_cast<const volatile std::int32_t*>(chain_host_.data())[k];
}

void Runtime::chain_undo(int position) { model::chain_undo(state_ptrs(), undo_[position & 1], position, stream_); }

Runtime::Snapshot Runtime::snapshot() {
  Snapshot s;
  for (const Tensor* t : {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp})
    s.tensors.push_back(device_copy(*t, stream_));
  return s;
}

void Runtime::restore(const Snapshot& snap) {
  const Tensor* ts[5] = {&state_.ring_pos, &state_.conv_k, &state_.conv_v, &state_.conv_attn, &state_.conv_mlp};
  for (int i = 0; i < 5; ++i)
    CUDA_CHECK(cudaMemcpyAsync(ts[i]->data, snap.tensors[i].p, ts[i]->bytes(), cudaMemcpyDeviceToDevice, stream_));
}

namespace {
// the state tensors a prompt checkpoint holds, in checkpoint order
std::array<const Tensor*, 7> checkpoint_tensors(const State& st) {
  return {&st.k_ring, &st.v_ring, &st.ring_pos, &st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp};
}
}  // namespace

std::size_t Runtime::checkpoint_bytes() const {
  std::size_t n = 0;
  for (const Tensor* t : checkpoint_tensors(state_)) n += carved(t->bytes());
  return n;
}

void Runtime::save_checkpoint(void* dst) {
  char* p = static_cast<char*>(dst);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(p, t->data, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
}

void Runtime::restore_checkpoint(const void* src) {
  const char* p = static_cast<const char*>(src);
  for (const Tensor* t : checkpoint_tensors(state_)) {
    CUDA_CHECK(cudaMemcpyAsync(t->data, p, t->bytes(), cudaMemcpyDefault, stream_));
    p += carved(t->bytes());
  }
}

std::size_t Runtime::full_rows_bytes(int n) const {
  if (n < 0 || n > options_.max_ctx)
    throw std::invalid_argument("full_rows_bytes: n = " + std::to_string(n) + " outside [0, max_ctx = " +
                                std::to_string(options_.max_ctx) + "]");
  const std::size_t position = (state_.k_full_at(0).bytes() + state_.v_full_at(0).bytes()) /
                               std::size_t(options_.max_ctx) * NUM_FULL_VISITS;
  return position * std::size_t(n);
}

// Packed in the parked copy (k visits, then v visits). The eager cache uses two 2D copies.
// Elastic visits are separate virtual ranges, so each copy touches only mapped rows in one visit.
void Runtime::save_full_rows(void* dst, int n, cudaMemcpyKind direction) {
  if (full_rows_bytes(n) == 0) return;
  char* p = static_cast<char*>(dst);
  if (state_.elastic()) {
    for (bool value : {false, true}) {
      for (int i = 0; i < NUM_FULL_VISITS; ++i) {
        const Tensor t = value ? state_.v_full_at(i) : state_.k_full_at(i);
        const std::size_t bytes = t.bytes() / std::size_t(options_.max_ctx) * std::size_t(n);
        CUDA_CHECK(cudaMemcpyAsync(p, t.data, bytes, direction, stream_));
        p += bytes;
      }
    }
    return;
  }
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    const std::size_t pitch = t->bytes() / NUM_FULL_VISITS;
    const std::size_t width = (pitch / std::size_t(options_.max_ctx)) * std::size_t(n);
    CUDA_CHECK(cudaMemcpy2DAsync(p, width, t->data, pitch, width, NUM_FULL_VISITS, direction, stream_));
    p += width * NUM_FULL_VISITS;
  }
}

void Runtime::restore_full_rows(const void* src, int n, cudaMemcpyKind direction) {
  if (full_rows_bytes(n) == 0) return;
  const char* p = static_cast<const char*>(src);
  if (state_.elastic()) {
    state_.ensure_full_rows(n);
    for (bool value : {false, true}) {
      for (int i = 0; i < NUM_FULL_VISITS; ++i) {
        const Tensor t = value ? state_.v_full_at(i) : state_.k_full_at(i);
        const std::size_t bytes = t.bytes() / std::size_t(options_.max_ctx) * std::size_t(n);
        CUDA_CHECK(cudaMemcpyAsync(t.data, p, bytes, direction, stream_));
        p += bytes;
      }
    }
    return;
  }
  for (const Tensor* t : {&state_.k_full, &state_.v_full}) {
    const std::size_t pitch = t->bytes() / NUM_FULL_VISITS;
    const std::size_t width = (pitch / std::size_t(options_.max_ctx)) * std::size_t(n);
    CUDA_CHECK(cudaMemcpy2DAsync(t->data, pitch, p, width, width, NUM_FULL_VISITS, direction, stream_));
    p += width * NUM_FULL_VISITS;
  }
}

void Runtime::save_verify(int P, int m) {
  if (verify_widths_.empty()) throw std::logic_error("save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, nullptr, P, m, stream_);
}

void Runtime::rollback(int P, int commit, int m) {
  if (commit == m) return;
  if (commit < 1 || commit > m) throw std::invalid_argument("rollback: commit out of range");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, nullptr, P, nullptr, commit, m, stream_);
}

void Runtime::record_step(int m, cudaStream_t stream) {
  if (!graphs_.count(m)) throw std::invalid_argument("record_step: no decode graph for width " + std::to_string(m));
  decoder_->decode(buffers(m), pos(), history_.at(m), stream, static_cast<int*>(expert_routes_.p));
}

void Runtime::stage_expert_routes() {
  if (!expert_routes_host_) return;
  CUDA_CHECK(cudaMemcpyAsync(expert_routes_host_->data(), expert_routes_.p, kExpertRouteBytes,
                             cudaMemcpyDeviceToHost, stream_));
}

void Runtime::count_expert_routes(int width, int committed, ExpertRouteStats& totals) const {
  if (!expert_routes_host_) return;
  if (!has_width(width) || committed < 0 || committed > width)
    throw std::invalid_argument("count_expert_routes: invalid decode width or committed rows");
  const auto* ids = static_cast<const int*>(expert_routes_host_->data());
  ++totals.rounds;
  for (const auto& visit : VISITS) {
    const int layer = visit.layer;
    const int keep = weights_.experts_keep[layer];
    std::array<bool, EXPERTS> seen{};
    for (int pair = 0; pair < width * TOP_K; ++pair) {
      const int id = *ids++;
      const bool kept_row = pair < committed * TOP_K;
      if (id < 0 || id >= keep) {
        ++totals.invalid_pairs;
        continue;
      }
      const std::size_t host_bytes = expert_host_bytes_[layer][id];
      if (!host_bytes) {
        ++totals.device_pairs;
        totals.committed_device_pairs += kept_row;
      } else {
        ++totals.host_pairs;
        totals.committed_host_pairs += kept_row;
        totals.host_logical_bytes += host_bytes;
        if (!seen[id]) {
          seen[id] = true;
          totals.host_unique_logical_bytes += host_bytes;
        }
      }
    }
  }
}

void Runtime::record_save_verify(int m, cudaStream_t stream) {
  if (verify_widths_.empty()) throw std::logic_error("record_save_verify needs the speculative widths (options.spec)");
  verify_save(state_ptrs(), backup_, pos(), 0, m, stream);
}

void Runtime::record_rollback(int m, const std::int32_t* accepted, cudaStream_t stream) {
  if (!history_.count(m) || !history_.at(m)) throw std::invalid_argument("record_rollback: width without history");
  const Buffers& b = buffers(m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, pos(), 0, accepted, 0, m, stream);
}

GraphExec Runtime::capture_switch(const std::function<void(cudaStream_t, cudaGraphConditionalHandle)>& head,
                                  const std::function<void(cudaStream_t, int)>& branch) {
  if (verify_widths_.empty()) throw std::logic_error("capture_switch needs the speculative widths (options.spec)");
  const cudaStream_t s = capture_stream_;
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));
  struct Owned {
    cudaGraph_t g;
    ~Owned() { cudaGraphDestroy(g); }
  } owned{graph};
  // run `body` captured into `g` (an exception ends the capture first)
  auto captured = [&](cudaGraph_t g, const std::function<void()>& body) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    try {
      body();
    } catch (...) {
      cudaGraph_t out = nullptr;
      cudaStreamEndCapture(s, &out);
      throw;
    }
    cudaGraph_t out = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(s, &out));
  };

  cudaGraphConditionalHandle handle;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
  cudaGraph_t* bodies = nullptr;
  captured(graph, [&] {
    head(s, handle);
    cudaStreamCaptureStatus status;
    cudaGraph_t g = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    std::size_t n = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &status, nullptr, &g, &deps, &edges, &n));
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = handle;
    p.conditional.type = cudaGraphCondTypeSwitch;
    p.conditional.size = unsigned(verify_widths_.size());
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edges, n, &p));
    bodies = p.conditional.phGraph_out;
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
  });
  for (std::size_t i = 0; i < verify_widths_.size(); ++i)
    captured(bodies[i], [&] { branch(s, verify_widths_[i]); });

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  GraphExec result(exec);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  return result;
}

std::size_t Runtime::cold_expert_bytes() const {
  std::size_t total = 0;
  for (int l = 0; l < LAYERS; ++l) {
    const Experts& ex = weights_.layers[l].experts;
    if (ex.gguf() || weights_.experts_keep[l] <= weights_.experts_hot[l]) continue;
    const int cold = weights_.experts_keep[l] - weights_.experts_hot[l];
    const std::size_t b13 = ex.w13.bytes() / EXPERTS;
    const std::size_t b13s = ex.w13_scale.bytes() / EXPERTS;
    const std::size_t b2 = ex.w2.bytes() / EXPERTS;
    const std::size_t b2s = ex.w2_scale.bytes() / EXPERTS;
    total += carved(std::size_t(cold) * b13) + carved(std::size_t(cold) * b13s + 16) +
             carved(std::size_t(cold) * b2) + carved(std::size_t(cold) * b2s + 16);
  }
  return total;
}

void Runtime::setup_prefill_lend(void* arena, std::size_t arena_bytes, void* extra, std::size_t extra_bytes) {
  static const bool enabled = [] {
    const char* e = std::getenv("INGINE_PREFILL_LEND");
    return !e || std::atoi(e) != 0;
  }();
  lend_copies_.clear();
  lend_total_ = 0;
  lend_populated_ = false;
  if (!enabled) return;
  if (!arena) arena_bytes = 0;
  if (!extra) extra_bytes = 0;
  if (arena_bytes + extra_bytes < (8u << 20)) return;

  std::array<int, LAYERS> lend_n{};
  std::array<std::size_t, LAYERS> b13{}, b13s{}, b2{}, b2s{}, per_ex{};
  bool any_cold = false;
  for (int l = 0; l < LAYERS; ++l) {
    const Experts& ex = weights_.layers[l].experts;
    if (ex.gguf() || weights_.experts_keep[l] <= weights_.experts_hot[l]) continue;
    b13[l] = ex.w13.bytes() / EXPERTS;
    b13s[l] = ex.w13_scale.bytes() / EXPERTS;
    b2[l] = ex.w2.bytes() / EXPERTS;
    b2s[l] = ex.w2_scale.bytes() / EXPERTS;
    per_ex[l] = b13[l] + b13s[l] + b2[l] + b2s[l];
    any_cold = true;
  }
  if (!any_cold) return;

  auto layer_bytes = [&](int l, int n) -> std::size_t {
    if (n <= 0) return 0;
    return carved(std::size_t(n) * b13[l]) + carved(std::size_t(n) * b13s[l] + 16) +
           carved(std::size_t(n) * b2[l]) + carved(std::size_t(n) * b2s[l] + 16);
  };

  // First-fit-decreasing bin packing of active layers into permanent `extra` pool first, then ephemeral `arena`.
  auto pack_pools = [&](const std::array<int, LAYERS>& counts, std::array<int, LAYERS>& pool_of) -> bool {
    std::array<int, LAYERS> order{};
    int nact = 0;
    for (int l = 0; l < LAYERS; ++l) {
      pool_of[l] = -1;
      if (counts[l] > 0) order[nact++] = l;
    }
    std::sort(order.begin(), order.begin() + nact,
              [&](int a, int b) { return layer_bytes(a, counts[a]) > layer_bytes(b, counts[b]); });
    std::size_t rem_extra = extra_bytes, rem_arena = arena_bytes;
    for (int idx = 0; idx < nact; ++idx) {
      const int l = order[idx];
      const std::size_t need = layer_bytes(l, counts[l]);
      if (need <= rem_extra) {
        pool_of[l] = 0;
        rem_extra -= need;
      } else if (need <= rem_arena) {
        pool_of[l] = 1;
        rem_arena -= need;
      } else {
        return false;
      }
    }
    return true;
  };

  // Water-fill extra hot experts across cold layers (loop layers weighted 3x by visit count).
  std::array<bool, LAYERS> capped{};
  std::array<int, LAYERS> pool_of{};
  int total_lent = 0;
  while (true) {
    int best_l = -1;
    double best_score = 1e30;
    for (int l = 0; l < LAYERS; ++l) {
      if (per_ex[l] == 0 || capped[l]) continue;
      const int cur = weights_.experts_hot[l] + lend_n[l];
      if (cur >= weights_.experts_keep[l]) continue;
      const double score = double(cur) / (is_loop_layer(l) ? 3.0 : 1.0);
      if (score < best_score) {
        best_score = score;
        best_l = l;
      }
    }
    if (best_l < 0) break;
    ++lend_n[best_l];
    std::array<int, LAYERS> trial_pool{};
    if (pack_pools(lend_n, trial_pool)) {
      pool_of = trial_pool;
      ++total_lent;
    } else {
      --lend_n[best_l];
      capped[best_l] = true;
    }
  }
  if (total_lent == 0) return;

  std::array<kernels::moe::ExpertLend, LAYERS> table{};
  std::array<kernels::moe::ExpertLend, LAYERS> perm_table{};
  char* dst_extra = static_cast<char*>(extra);
  char* dst_arena = static_cast<char*>(arena);
  int layers_lent = 0, perm_experts = 0, arena_experts = 0;
  auto carve_copy = [&](char*& dst, bool permanent, const Tensor& t, int first, int count, std::size_t eb,
                        bool pad_zero) -> void* {
    void* p = dst;
    const std::size_t bytes = std::size_t(count) * eb;
    const void* src = static_cast<const char*>(t.data) + std::size_t(first) * eb;
    if (permanent) {
      CUDA_CHECK(cudaMemcpyAsync(p, src, bytes, cudaMemcpyDefault, stream_));
      if (pad_zero) CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(p) + bytes, 0, 16, stream_));
    } else {
      lend_copies_.push_back(LendCopy{p, src, bytes, pad_zero});
    }
    dst += carved(bytes + (pad_zero ? 16 : 0));
    return p;
  };
  for (int l = 0; l < LAYERS; ++l) {
    if (lend_n[l] == 0) continue;
    ++layers_lent;
    const bool perm = pool_of[l] == 0;
    char*& dst = perm ? dst_extra : dst_arena;
    if (perm) perm_experts += lend_n[l];
    else arena_experts += lend_n[l];
    const int first = weights_.experts_hot[l];
    const int count = lend_n[l];
    const Experts& ex = weights_.layers[l].experts;
    table[l].first = first;
    table[l].count = count;
    table[l].w13 = carve_copy(dst, perm, ex.w13, first, count, b13[l], false);
    table[l].w13_scale = carve_copy(dst, perm, ex.w13_scale, first, count, b13s[l], true);
    table[l].w2 = carve_copy(dst, perm, ex.w2, first, count, b2[l], false);
    table[l].w2_scale = carve_copy(dst, perm, ex.w2_scale, first, count, b2s[l], true);
    if (perm) perm_table[l] = table[l];
  }
  const std::size_t used_extra = extra ? std::size_t(dst_extra - static_cast<char*>(extra)) : 0;
  const std::size_t used_arena = arena ? std::size_t(dst_arena - static_cast<char*>(arena)) : 0;
  if (used_extra > extra_bytes || used_arena > arena_bytes)
    throw std::logic_error("setup_prefill_lend: exceeded pool capacity");
  lend_total_ = total_lent;
  CUDA_CHECK(cudaMemcpy(decoder_->lend_table(), table.data(), sizeof(table), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(decoder_->lend_active(), 0, sizeof(int)));
  if (short_decoder_) {
    // Short slot uses ONLY permanent extra_lend_ experts (never arena_) so mid-prefill yield decode
    // never aliases Prefiller::arena_ and pays zero lend-copy overhead at yield boundaries.
    CUDA_CHECK(cudaMemcpy(short_decoder_->lend_table(), perm_table.data(), sizeof(perm_table), cudaMemcpyHostToDevice));
    const int active = perm_experts > 0 ? 1 : 0;
    CUDA_CHECK(cudaMemcpy(short_decoder_->lend_active(), &active, sizeof(int), cudaMemcpyHostToDevice));
  }
  spdlog::info("prefill arena lend: +{} decode experts across {} layers (arena: +{} / {:.1f}/{:.1f} MiB, permanent: +{} / {:.1f}/{:.1f} MiB)",
               total_lent, layers_lent, arena_experts, double(used_arena) / (1024.0 * 1024.0),
               double(arena_bytes) / (1024.0 * 1024.0), perm_experts, double(used_extra) / (1024.0 * 1024.0),
               double(extra_bytes) / (1024.0 * 1024.0));
}

std::size_t Runtime::short_slot_estimate_bytes(int short_ctx) const {
  if (short_ctx <= 0) return 0;
  const std::size_t ring_elem = state_.ring_fp8 ? 1 : 2;
  const std::size_t rings = 2 * std::size_t(NUM_SLIDING_VISITS) * WINDOW * KV_DIM * ring_elem +
                            std::size_t(NUM_SLIDING_VISITS) * WINDOW * sizeof(std::int64_t);
  const std::size_t k_row = options_.kv_k4 ? std::size_t(KV_HEADS) * kernels::value4::kHeadBytes
                                           : std::size_t(KV_DIM) * (options_.kv_fp8 ? 1 : 2);
  const std::size_t v_row = options_.kv_v4 ? std::size_t(KV_HEADS) * kernels::value4::kHeadBytes
                                           : std::size_t(KV_DIM) * (options_.kv_fp8 ? 1 : 2);
  const std::size_t full_kv = std::size_t(NUM_FULL_VISITS) * std::size_t(short_ctx) * (k_row + v_row);
  const std::size_t convs = std::size_t(NUM_VISITS) * (CONV_K - 1) * (2 * KV_DIM + 2 * HIDDEN) * sizeof(float);
  // 24 MiB covers short Decoder workspace, width-1 CUDA graph nodes, and short logits buffer.
  return rings + full_kv + convs + (24u << 20);
}

void Runtime::enable_short_slot(int short_ctx) {
  if (short_ctx < 64 || short_ctx > options_.max_ctx)
    throw std::invalid_argument("short_slot_ctx must be in 64..max_ctx");
  if (short_graph_) {
    cudaGraphExecDestroy(short_graph_);
    short_graph_ = nullptr;
  }
  short_decoder_.reset();
  short_state_ = make_state(short_ctx, options_.kv_fp8, options_.kv_v4, false, options_.kv_k4);
  short_decoder_ = std::make_unique<Decoder>(weights_, ablation_, short_state_, true);
  Buffers& b = buffers(1);
  // Warm up outside capture so pointer tables & kernel attributes are initialized, then capture width-1 graph.
  for (int i = 0; i < 2; ++i) short_decoder_->decode(b, pos(), false, stream_, nullptr);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  try {
    short_decoder_->decode(b, pos(), false, stream_, nullptr);
  } catch (...) {
    cudaStreamEndCapture(stream_, &graph);
    if (graph) cudaGraphDestroy(graph);
    throw;
  }
  CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CUDA_CHECK(err);
  CUDA_CHECK(cudaGraphUpload(exec, stream_));
  short_graph_ = exec;
  reset_state(short_state_, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  short_slot_ctx_ = short_ctx;
}

const float* Runtime::run_short_step() {
  if (!short_graph_) throw std::logic_error("short slot is not enabled");
  CUDA_CHECK(cudaGraphLaunch(short_graph_, stream_));
  return static_cast<const float*>(buffers(1).logits.data);
}

void Runtime::populate_prefill_lend() {
  if (lend_total_ == 0 || lend_populated_) return;
  for (const LendCopy& c : lend_copies_) {
    CUDA_CHECK(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyDefault, stream_));
    if (c.pad_zero) CUDA_CHECK(cudaMemsetAsync(static_cast<char*>(c.dst) + c.bytes, 0, 16, stream_));
  }
  CUDA_CHECK(cudaMemsetAsync(decoder_->lend_active(), 1, 1, stream_));  // int32 = 1 on little-endian
  lend_populated_ = true;
}

void Runtime::vacate_prefill_lend() {
  if (!lend_populated_) return;
  CUDA_CHECK(cudaMemsetAsync(decoder_->lend_active(), 0, sizeof(int), stream_));
  lend_populated_ = false;
}

}  // namespace ingine::model
