// Model runtime: weights + ablation + state + decoder, decode graphs per call width (engine.Engine._capture),
// state snapshots and speculative rollback (engine.Engine._snapshot/_restore/_rollback), pipelined width-1
// steps and the switch graphs of device-selected verify widths.
#include "model/runtime.h"

#include "core/device.h"
#include "core/vram.h"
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
  for (auto& [n, exec] : rider_graphs_) cudaGraphExecDestroy(exec);
  rider_graphs_.clear();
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

std::size_t ring_snapshot_bytes(const State& st) {
  std::size_t n = 0;
  for (const Tensor* t : checkpoint_tensors(st)) n += carved(t->bytes());
  return n;
}

void save_ring_snapshot(const State& st, void* dst, cudaStream_t stream) {
  char* p = static_cast<char*>(dst);
  for (const Tensor* t : checkpoint_tensors(st)) {
    CUDA_CHECK(cudaMemcpyAsync(p, t->data, t->bytes(), cudaMemcpyDefault, stream));
    p += carved(t->bytes());
  }
}

void restore_ring_snapshot(State& st, const void* src, cudaStream_t stream) {
  const char* p = static_cast<const char*>(src);
  for (const Tensor* t : checkpoint_tensors(st)) {
    CUDA_CHECK(cudaMemcpyAsync(t->data, p, t->bytes(), cudaMemcpyDefault, stream));
    p += carved(t->bytes());
  }
}

std::size_t full_row_bytes(const State& st) {
  return (st.k_full_at(0).bytes() + st.v_full_at(0).bytes()) / std::size_t(st.max_ctx) * NUM_FULL_VISITS;
}

void copy_full_rows(State& st, void* host, int stride, int begin, int end, bool to_host, cudaStream_t stream) {
  if (end <= begin) return;
  if (begin < 0 || end > stride || end > st.max_ctx) throw std::invalid_argument("copy_full_rows: rows out of range");
  if (!to_host && st.elastic()) st.ensure_full_rows(end);
  char* h = static_cast<char*>(host);
  for (bool value : {false, true}) {
    for (int i = 0; i < NUM_FULL_VISITS; ++i) {
      const Tensor t = value ? st.v_full_at(i) : st.k_full_at(i);
      const std::size_t row = t.bytes() / std::size_t(st.max_ctx);
      char* dev = static_cast<char*>(t.data) + row * std::size_t(begin);
      char* hp = h + row * std::size_t(begin);
      const std::size_t bytes = row * std::size_t(end - begin);
      if (to_host) CUDA_CHECK(cudaMemcpyAsync(hp, dev, bytes, cudaMemcpyDeviceToHost, stream));
      else CUDA_CHECK(cudaMemcpyAsync(dev, hp, bytes, cudaMemcpyHostToDevice, stream));
      h += row * std::size_t(stride);
    }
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

void Runtime::rollback(int P, int commit, int m, int hist_rows) {
  if (commit == m) return;
  if (commit < 1 || commit > m) throw std::invalid_argument("rollback: commit out of range");
  const Buffers& b = buffers(hist_rows > 0 ? hist_rows : m);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, nullptr, P, nullptr, commit, m, stream_, hist_rows);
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
                                  const std::function<void(cudaStream_t, int)>& branch, std::span<const int> widths_in) {
  if (verify_widths_.empty()) throw std::logic_error("capture_switch needs the speculative widths (options.spec)");
  const std::vector<int> widths = widths_in.empty() ? verify_widths_ : std::vector<int>(widths_in.begin(), widths_in.end());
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
    p.conditional.size = unsigned(widths.size());
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, deps, edges, n, &p));
    bodies = p.conditional.phGraph_out;
    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
  });
  for (std::size_t i = 0; i < widths.size(); ++i)
    captured(bodies[i], [&] { branch(s, widths[i]); });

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
  }
  const std::size_t used_extra = extra ? std::size_t(dst_extra - static_cast<char*>(extra)) : 0;
  const std::size_t used_arena = arena ? std::size_t(dst_arena - static_cast<char*>(arena)) : 0;
  if (used_extra > extra_bytes || used_arena > arena_bytes)
    throw std::logic_error("setup_prefill_lend: exceeded pool capacity");
  lend_total_ = total_lent;
  lend_n_ = lend_n;
  CUDA_CHECK(cudaMemcpy(decoder_->lend_table(), table.data(), sizeof(table), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(decoder_->lend_active(), 0, sizeof(int)));
  spdlog::info("prefill arena lend: +{} decode experts across {} layers (arena: +{} / {:.1f}/{:.1f} MiB, permanent: +{} / {:.1f}/{:.1f} MiB)",
               total_lent, layers_lent, arena_experts, double(used_arena) / (1024.0 * 1024.0),
               double(arena_bytes) / (1024.0 * 1024.0), perm_experts, double(used_extra) / (1024.0 * 1024.0),
               double(extra_bytes) / (1024.0 * 1024.0));
}

void Runtime::setup_tier() {
  tier_steps_.clear();
  tier_refs_.assign(weights_.tiered.size(), {});
  tier_next_ = 0;
  for (std::size_t b = 0; b < weights_.tiered.size(); ++b)
    tier_refs_[b].assign(weights_.tiered[b].tail_chunks(), 0);
  struct Tensors {
    int buf[4];
    std::size_t eb[4];
  };
  std::array<Tensors, LAYERS> tl{};
  std::array<bool, LAYERS> tiered_layer{};
  for (int l = 0; l < LAYERS; ++l) {
    const Experts& ex = weights_.layers[l].experts;
    if (ex.gguf() || weights_.experts_keep[l] <= weights_.experts_hot[l]) continue;
    const Tensor* ts[4] = {&ex.w13, &ex.w13_scale, &ex.w2, &ex.w2_scale};
    bool all = true;
    for (int k = 0; k < 4; ++k) {
      auto it = std::find_if(weights_.tiered.begin(), weights_.tiered.end(),
                             [&](const TieredBuffer& t) { return t.data() == ts[k]->data; });
      if (it == weights_.tiered.end()) {
        all = false;
        break;
      }
      tl[l].buf[k] = int(it - weights_.tiered.begin());
      tl[l].eb[k] = ts[k]->bytes() / EXPERTS;
    }
    tiered_layer[l] = all;
  }
  // water-fill: the next expert goes to the layer with the fewest VRAM experts per decode visit (loop layers run
  // three times per token), after its hot and lent experts
  std::array<int, LAYERS> next{};
  for (int l = 0; l < LAYERS; ++l) next[l] = weights_.experts_hot[l] + lend_n_[l];
  for (;;) {
    int best = -1;
    double best_score = 1e30;
    for (int l = 0; l < LAYERS; ++l) {
      if (!tiered_layer[l] || next[l] >= weights_.experts_keep[l]) continue;
      const double score = double(next[l]) / (is_loop_layer(l) ? 3.0 : 1.0);
      if (score < best_score) best_score = score, best = l;
    }
    if (best < 0) break;
    const int e = next[best]++;
    TierStep step;
    for (int k = 0; k < 4; ++k) {
      const TieredBuffer& t = weights_.tiered[std::size_t(tl[best].buf[k])];
      const std::size_t ch = t.chunk_bytes();
      if (ch == 0) continue;
      const std::size_t lo = std::max(std::size_t(e) * tl[best].eb[k], t.device_bytes());
      const std::size_t hi = std::size_t(e + 1) * tl[best].eb[k];
      for (std::size_t off = lo; off < hi; off = t.device_bytes() + ((off - t.device_bytes()) / ch + 1) * ch) {
        const std::size_t c = (off - t.device_bytes()) / ch;
        if (c < t.tail_chunks()) step.chunks.emplace_back(tl[best].buf[k], std::uint32_t(c));
      }
    }
    if (!step.chunks.empty()) tier_steps_.push_back(std::move(step));
  }
}

std::size_t Runtime::tier_bytes() const {
  std::size_t n = 0;
  for (const TieredBuffer& t : weights_.tiered) n += t.promoted_bytes();
  return n;
}

int Runtime::tier_fill(std::size_t keep_free, int max_steps) {
  if (tier_next_ >= int(tier_steps_.size()) || max_steps <= 0) return 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  int done = 0;
  std::size_t free = vram_free_bytes();
  while (done < max_steps && tier_next_ < int(tier_steps_.size())) {
    const TierStep& step = tier_steps_[std::size_t(tier_next_)];
    std::size_t need = 0;
    for (const auto& [b, c] : step.chunks)
      need += tier_refs_[std::size_t(b)][c] == 0 ? weights_.tiered[std::size_t(b)].chunk_size(c) : 0;
    if (free < keep_free + need) break;
    std::size_t k = 0;
    try {
      for (; k < step.chunks.size(); ++k) {
        const auto& [b, c] = step.chunks[k];
        if (tier_refs_[std::size_t(b)][c]++ == 0) weights_.tiered[std::size_t(b)].promote(c, stream_);
      }
    } catch (const std::exception& e) {
      cudaGetLastError();
      tier_refs_[std::size_t(step.chunks[k].first)][step.chunks[k].second]--;  // the failed chunk
      for (std::size_t j = 0; j < k; ++j) {                                      // undo the step's others
        const auto& [b, c] = step.chunks[j];
        if (--tier_refs_[std::size_t(b)][c] == 0) weights_.tiered[std::size_t(b)].demote(c);
      }
      spdlog::warn("expert tier: promotion stopped ({})", e.what());
      break;
    }
    ++tier_next_;
    ++done;
    free = free > need ? free - need : 0;
    if (done % 32 == 0) free = vram_free_bytes();  // re-read now and then (other processes)
  }
  return done;
}

std::size_t Runtime::tier_release(std::size_t need, std::size_t keep_free) {
  if (tier_next_ == 0) return 0;
  std::size_t free = vram_free_bytes();
  if (free >= need + keep_free) return 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  std::size_t released = 0;
  while (tier_next_ > 0 && free + released < need + keep_free) {
    const TierStep& step = tier_steps_[std::size_t(--tier_next_)];
    for (const auto& [b, c] : step.chunks)
      if (--tier_refs_[std::size_t(b)][c] == 0) {
        weights_.tiered[std::size_t(b)].demote(c);
        released += weights_.tiered[std::size_t(b)].chunk_size(c);
      }
  }
  return released;
}

std::vector<int> Runtime::batch_widths(int n) const {
  std::vector<int> w;
  for (int x : {2, 4, 8 - n})
    if (x >= 2 && x + n <= kMaxWidth && std::find(w.begin(), w.end(), x) == w.end()) w.push_back(x);
  std::sort(w.begin(), w.end());
  return w;
}

namespace {
RiderRows rider_rows(std::vector<State>& states, const DeviceBuffer& pos, int split, int n) {
  RiderRows r;
  r.split = split;
  r.n = n;
  for (int i = 0; i < n; ++i) {
    r.state[i] = &states[std::size_t(i)];
    r.pos[i] = static_cast<const std::int64_t*>(pos.p) + i;
  }
  return r;
}
}  // namespace

// Request slots for batched decode. Their states map no memory until a request takes the slot; here every one is
// mapped briefly so each combined call width can run eagerly once (pointer tables, kernel attributes) before the
// SpecLoop and the rider-only graphs capture them.
void Runtime::enable_riders(int riders, int slot_ctx) {
  if (riders < 1 || riders > 6) throw std::invalid_argument("riders must be in 1..6");
  if (!options_.spec) throw std::invalid_argument("batched decode needs speculative decoding (verify calls)");
  if (slot_ctx < 64 || slot_ctx > options_.max_ctx) throw std::invalid_argument("slot_ctx must be in 64..max_ctx");
  slot_ctx_ = slot_ctx;
  rider_states_.clear();
  for (int i = 0; i < riders; ++i)
    rider_states_.push_back(make_slot_state(slot_ctx, options_.kv_fp8, options_.kv_v4, options_.kv_k4));
  rider_pos_ = DeviceBuffer(kernels::kMaxRiders * sizeof(std::int64_t));
  rider_pos_.fill(0);
  rider_tok_ = DeviceBuffer(kernels::kMaxRiders * sizeof(std::int32_t));
  rider_tok_.fill(0);
  rider_logits_ = DeviceBuffer(std::size_t(kernels::kMaxRiders) * UNPADDED_VOCAB * sizeof(float));
  for (int m = 1; m <= kMaxWidth; ++m)
    if (!buffers_.count(m)) {
      buffers_.emplace(m, alias_buffers(buffers_base_, m));
      buffers_.at(m).token = rm(token_.p, DType::I64, {m});
    }
  const Snapshot saved = snapshot();
  try {
    for (State& st : rider_states_) slot_map(st, 16, stream_);
    for (int n = 1; n <= riders; ++n) {
      for (int m : batch_widths(n)) {
        const RiderRows r = rider_rows(rider_states_, rider_pos_, m, n);
        for (int i = 0; i < 2; ++i) decoder_->decode(buffers(m + n), pos(), true, stream_, nullptr, &r);
      }
      const RiderRows r = rider_rows(rider_states_, rider_pos_, 0, n);
      for (int i = 0; i < 2; ++i) decoder_->decode(buffers(n), pos(), false, stream_, nullptr, &r);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
  } catch (...) {
    for (State& st : rider_states_) slot_unmap(st);
    throw;
  }
  restore(saved);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  for (State& st : rider_states_) slot_unmap(st);
  for (int n = 1; n <= riders; ++n) {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    try {
      record_rider_step(n, stream_);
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
    rider_graphs_[n] = exec;
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Runtime::set_rider_inputs(int n, const std::int32_t* tokens, const int* positions) {
  if (n < 1 || n > riders_max()) throw std::invalid_argument("set_rider_inputs: rider count out of range");
  model::set_rider_inputs(n, tokens, positions, static_cast<std::int32_t*>(rider_tok_.p),
                          static_cast<std::int64_t*>(rider_pos_.p), stream_);
}

void Runtime::record_batch_step(int m, int n, cudaStream_t stream) {
  if (n < 1 || n > riders_max() || m < 1 || m + n > kMaxWidth) throw std::invalid_argument("record_batch_step: bad shape");
  rider_tokens(static_cast<const std::int32_t*>(rider_tok_.p), tokens(), m, n, stream);
  const RiderRows r = rider_rows(rider_states_, rider_pos_, m, n);
  Buffers& b = buffers(m + n);
  decoder_->decode(b, pos(), true, stream, nullptr, &r);
  CUDA_CHECK(cudaMemcpyAsync(rider_logits_.p, static_cast<const float*>(b.logits.data) + std::size_t(m) * UNPADDED_VOCAB,
                             std::size_t(n) * UNPADDED_VOCAB * sizeof(float), cudaMemcpyDeviceToDevice, stream));
}

void Runtime::record_rider_step(int n, cudaStream_t stream) {
  rider_tokens(static_cast<const std::int32_t*>(rider_tok_.p), tokens(), 0, n, stream);
  const RiderRows r = rider_rows(rider_states_, rider_pos_, 0, n);
  Buffers& b = buffers(n);
  decoder_->decode(b, pos(), false, stream, nullptr, &r);
  CUDA_CHECK(cudaMemcpyAsync(rider_logits_.p, b.logits.data, std::size_t(n) * UNPADDED_VOCAB * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
}

void Runtime::run_rider_step(int n) {
  auto it = rider_graphs_.find(n);
  if (it == rider_graphs_.end()) throw std::invalid_argument("no rider graph for " + std::to_string(n) + " riders");
  CUDA_CHECK(cudaGraphLaunch(it->second, stream_));
}

void Runtime::record_batch_rollback(int m, int n, const std::int32_t* accepted, cudaStream_t stream) {
  const Buffers& b = buffers(m + n);
  const float* hist[4] = {ptr<float>(b.hist_k), ptr<float>(b.hist_v), ptr<float>(b.hist_attn), ptr<float>(b.hist_mlp)};
  verify_rollback(state_ptrs(), backup_, hist, pos(), 0, accepted, 0, m, stream, m + n);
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
