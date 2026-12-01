// Weights in the decoder's device layouts, read from the Hugging Face checkpoint: weights.load / load_layer,
// plus fast.FastDecoder._concat_projections (one [R, H] projection matrix per layer, the per-projection
// matrices are row views of it), _stack_layer_params (stacked norms and gate weights) and _fp8_dense
// (wproj, wo and the unembedding as FP8 rows + FP32 row scales, the BF16 copies freed), and
// model.Ablation.load / none.
//
// Large tensors are uploaded straight from the file with the core DeviceUploader; small per-channel
// parameters are read on the host, widened to FP32 (exact from BF16) and copied.
#include "model/runtime.h"
#include "kernels/head/nvfp4_head.h"
#include "kernels/moe/moe.h"
#include "model/gguf.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ingine::model {
namespace {

namespace fs = std::filesystem;

float bf16_bits_to_float(std::uint16_t b) {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

std::uint16_t float_to_bf16_bits(float f) {  // round to nearest even (torch .to(bfloat16))
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

// Checkpoint values widened to FP32 on the host (BF16 -> FP32 exact, F32 as is).
std::vector<float> host_f32(const SafetensorsModel& m, const std::string& name) {
  const SafetensorsRef ref = m.at(name);
  const std::vector<std::byte> raw = m.read(name);
  const std::size_t n = std::size_t(ref->numel());
  std::vector<float> out(n);
  if (ref->dtype == "F32") {
    std::memcpy(out.data(), raw.data(), n * 4);
  } else if (ref->dtype == "BF16") {
    for (std::size_t i = 0; i < n; ++i) {
      std::uint16_t b;
      std::memcpy(&b, raw.data() + 2 * i, 2);
      out[i] = bf16_bits_to_float(b);
    }
  } else {
    throw std::runtime_error("weights: " + name + " has unsupported dtype " + ref->dtype);
  }
  return out;
}

// load profile (seconds): device allocations, tiered (VRAM + host) expert ranges
double g_alloc_s = 0, g_tier_s = 0;
struct Timed {
  double& acc;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  ~Timed() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

class Loader {
 public:
  Loader(const SafetensorsModel& m, DeviceUploader& up, cudaStream_t stream, std::vector<DeviceBuffer>& storage,
         std::vector<TieredBuffer>* tiered = nullptr)
      : m_(m), up_(up), stream_(stream), storage_(storage), tiered_(tiered) {}

  // Routed-expert tensor [128, ...] with expert j of the result = expert order[j] of the checkpoint, the first
  // `hot` experts in VRAM, experts hot..keep-1 in pinned host memory, experts past `keep` not stored (RTX 5080
  // port). Uploaded at flush(). When every expert is hot and kept, stays in plain device memory without 2 MiB
  // VMM padding.
  Tensor experts(const std::string& name, const std::array<int, EXPERTS>& order, int hot, int keep) {
    const SafetensorsRef ref = m_.at(name);
    if (ref->shape.empty() || ref->shape[0] != EXPERTS) throw std::runtime_error("weights: " + name + " is not [128, ...]");
    const std::uint64_t eb = ref->bytes / EXPERTS;
    void* base = nullptr;
    if (hot == EXPERTS && keep == EXPERTS) {
      base = alloc(std::size_t(eb) * keep + 16);
    } else {
      if (tiered_ == nullptr) throw std::logic_error("Loader::experts: no tiered storage");
      Timed t{g_tier_s};
      tiered_->emplace_back(std::size_t(eb) * keep, std::size_t(eb) * hot);
      base = tiered_->back().data();
    }
    queue_experts_impl(ref, order, keep, base);
    return ref->view(base);
  }

  // Queues the first `keep` experts (according to `order`) into `dst`, packed starting at offset 0.
  void queue_experts(const std::string& name, const std::array<int, EXPERTS>& order, int keep, void* dst) {
    const SafetensorsRef ref = m_.at(name);
    if (ref->shape.empty() || ref->shape[0] != EXPERTS) throw std::runtime_error("weights: " + name + " is not [128, ...]");
    queue_experts_impl(ref, order, keep, dst);
  }

  std::vector<TieredBuffer>* tiered() const { return tiered_; }

  void* alloc(std::size_t bytes) {
    Timed t{g_alloc_s};
    storage_.emplace_back(bytes);
    return storage_.back().p;
  }

  Tensor upload_f32(const std::vector<float>& host, std::initializer_list<std::int32_t> shape) {
    void* d = alloc(host.size() * 4);
    CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
    return rm(d, DType::FP32, shape);
  }

  Tensor upload_bf16(const std::vector<float>& host, std::initializer_list<std::int32_t> shape) {
    std::vector<std::uint16_t> b(host.size());
    for (std::size_t i = 0; i < host.size(); ++i) b[i] = float_to_bf16_bits(host[i]);
    void* d = alloc(b.size() * 2);
    CUDA_CHECK(cudaMemcpy(d, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    return rm(d, DType::BF16, shape);
  }

  // f32(name): checkpoint tensor as FP32 (weights.load_layer's `f32`), viewed with `shape`.
  Tensor f32(const std::string& name, std::initializer_list<std::int32_t> shape) {
    return upload_f32(host_f32(m_, name), shape);
  }

  // Queues the raw bytes of `name` (rows [0, rows) if rows >= 0) for upload to `dst`.
  void queue(const std::string& name, void* dst, std::int64_t rows = -1) {
    const SafetensorsRef ref = m_.at(name);
    UploadRequest r = upload_request(ref, dst);
    if (rows >= 0) r.bytes = ref->bytes / std::uint64_t(ref->shape[0]) * std::uint64_t(rows);
    pending_.push_back(r);
  }

  // Raw checkpoint tensor (any dtype) in new device memory, uploaded at flush().
  Tensor raw(const std::string& name) {
    const SafetensorsRef ref = m_.at(name);
    void* d = alloc(ref->bytes);
    queue(name, d);
    return ref->view(d);
  }

  void flush() {
    if (pending_.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const UploadStats st = up_.upload(pending_, stream_);
    upload_reads_ += st.read_calls;
    upload_bytes_ += st.bytes;
    upload_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    pending_.clear();
  }

  const SafetensorsModel& model() const { return m_; }
  cudaStream_t stream() const { return stream_; }
  std::size_t upload_reads() const { return upload_reads_; }
  std::uint64_t upload_bytes() const { return upload_bytes_; }
  double upload_seconds() const { return upload_seconds_; }

 private:
  void queue_experts_impl(const SafetensorsRef& ref, const std::array<int, EXPERTS>& order, int keep, void* dst) {
    const std::uint64_t eb = ref->bytes / EXPERTS;
    auto* base = static_cast<std::byte*>(dst);
    // Read in checkpoint order so adjacent experts can share a staged read. The inverse mapping
    // keeps the original hot/cold order in the CUDA allocation, including plans that omit experts.
    std::array<int, EXPERTS> destination;
    destination.fill(-1);
    for (int j = 0; j < keep; ++j) destination[order[j]] = j;
    for (int expert = 0; expert < EXPERTS; ++expert) {
      const int j = destination[expert];
      if (j < 0) continue;
      pending_.push_back(UploadRequest{ref.file, ref->offset + std::uint64_t(expert) * eb,
                                       eb, base + std::size_t(j) * eb});
    }
  }

  const SafetensorsModel& m_;
  DeviceUploader& up_;
  cudaStream_t stream_;
  std::vector<DeviceBuffer>& storage_;
  std::vector<TieredBuffer>* tiered_;
  std::vector<UploadRequest> pending_;
  std::size_t upload_reads_ = 0;
  std::uint64_t upload_bytes_ = 0;
  double upload_seconds_ = 0;
};

bool pack_scales_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("INGINE_PACK_SCALES");
    return !e || std::atoi(e) != 0;
  }();
  return on;
}

struct PackScratch {
  DeviceBuffer s13, s2, minmax;
  PackScratch()
      : s13(std::size_t(EXPERTS) * 2 * INTER * (HIDDEN / 16)),
        s2(std::size_t(EXPERTS) * HIDDEN * (INTER / 16)),
        minmax(4 * sizeof(std::uint32_t)) {}
};

struct PackStats {
  int planes = 0;
  std::size_t saved_bytes = 0;
};

// Placement of one layer's routed experts (WeightOptions::expert_plan).
struct LayerPlan {
  std::array<int, EXPERTS> order{};
  int hot = EXPERTS, keep = EXPERTS;
  LayerPlan() {
    for (int j = 0; j < EXPERTS; ++j) order[j] = j;
  }
  bool identity() const {
    for (int j = 0; j < EXPERTS; ++j)
      if (order[j] != j) return false;
    return hot == EXPERTS && keep == EXPERTS;
  }
};

// {"layers": [{"layer": l, "order": [128 ids], "hot": n, "keep": m}, ...]}; absent layers or fields: identity
// order, every expert hot.
std::array<LayerPlan, LAYERS> read_plan(const fs::path& path) {
  std::array<LayerPlan, LAYERS> plan;
  if (path.empty()) return plan;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("expert plan: cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  for (const auto& e : j.at("layers")) {
    const int l = e.at("layer").get<int>();
    if (l < 0 || l >= LAYERS) throw std::runtime_error("expert plan: layer out of range");
    LayerPlan& p = plan[l];
    if (e.contains("order")) {
      const std::vector<int> o = e.at("order").get<std::vector<int>>();
      if (o.size() != EXPERTS) throw std::runtime_error("expert plan: layer " + std::to_string(l) + " order needs 128 ids");
      std::array<bool, EXPERTS> seen{};
      for (int k = 0; k < EXPERTS; ++k) {
        if (o[k] < 0 || o[k] >= EXPERTS || seen[o[k]]) throw std::runtime_error("expert plan: layer " + std::to_string(l) + " order is not a permutation");
        seen[o[k]] = true;
        p.order[k] = o[k];
      }
    }
    p.keep = e.value("keep", EXPERTS);
    p.hot = e.value("hot", p.keep);
    if (p.keep < TOP_K || p.keep > EXPERTS || p.hot < 0 || p.hot > p.keep)
      throw std::runtime_error("expert plan: layer " + std::to_string(l) + " needs 8 <= keep <= 128 and 0 <= hot <= keep");
  }
  return plan;
}

constexpr float kPrunedBias = -1e30f;  // never among the top 8 (sigmoid scores are in [0, 1])

std::array<ExpertFormat, LAYERS> expert_formats(const fs::path& model_dir) {
  std::ifstream in(model_dir / "hf_quant_config.json");
  if (!in) throw std::runtime_error("weights: cannot open " + (model_dir / "hf_quant_config.json").string());
  const nlohmann::json q = nlohmann::json::parse(in);
  std::array<ExpertFormat, LAYERS> fmt{};
  std::array<bool, LAYERS> seen{};
  const std::string suffix = "mlp.experts.w13_weight";
  for (const auto& group : q.at("model").at("parameter_groups")) {
    const std::string dt = group.at("compute_dtype").get<std::string>();
    for (const auto& t : group.at("tensors")) {
      const std::string name = t.get<std::string>();
      if (name.size() < suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
        continue;
      // model.llm.layers.<l>.mlp.experts.w13_weight
      const std::size_t a = std::string("model.llm.layers.").size();
      const int l = std::stoi(name.substr(a, name.find('.', a) - a));
      if (l < 0 || l >= LAYERS) continue;
      if (dt == "nvfp4") fmt[l] = ExpertFormat::NVFP4;
      else if (dt == "mxfp8") fmt[l] = ExpertFormat::MXFP8;
      else throw std::runtime_error("weights: unsupported expert format " + dt);
      seen[l] = true;
    }
  }
  for (int l = 0; l < LAYERS; ++l)
    if (!seen[l]) throw std::runtime_error("weights: no expert format for layer " + std::to_string(l));
  return fmt;
}

// FP8 rows + scales of a BF16 matrix (dense fp8_rows), into new storage.
Dense to_fp8(Loader& ld, const Tensor& bf16, int rows, int cols) {
  // INGINE_SIM_NVFP4_DENSE=1: quality screen for 4-bit dense weights (NVFP4 values carried in the FP8 path)
  static const bool sim = [] {
    const char* e = std::getenv("INGINE_SIM_NVFP4_DENSE");
    return e && std::atoi(e) != 0;
  }();
  if (sim) kernels::head::nvfp4_roundtrip_rows(static_cast<__nv_bfloat16*>(bf16.data), rows, cols, ld.stream());
  void* q = ld.alloc(std::size_t(rows) * cols);
  float* s = static_cast<float*>(ld.alloc(std::size_t(rows) * 4));
  kernels::dense::fp8_rows(static_cast<const __nv_bfloat16*>(bf16.data), rows, cols, q, s, ld.stream());
  return Dense{rm(q, DType::FP8_E4M3FN, {rows, cols}), rm(s, DType::FP32, {rows})};
}

Dense row_view(const Dense& d, int begin, int end) {
  const int cols = d.cols();
  const std::size_t esize = d.fp8() ? 1 : 2;
  Dense v;
  v.w = rm(static_cast<char*>(d.w.data) + std::size_t(begin) * cols * esize, d.w.dtype, {end - begin, cols});
  if (d.fp8()) v.scale = rm(static_cast<float*>(d.scale.data) + begin, DType::FP32, {end - begin});
  return v;
}

// GGUF expert mode: set by load_weights for the duration of a load.
const GgufFile* g_gguf_experts = nullptr;

Layer load_layer_into(Loader& ld, int l, ExpertFormat fmt, bool dense_fp8, const LayerPlan& plan = LayerPlan{},
                      PackScratch* pack = nullptr, PackStats* pack_stats = nullptr) {
  const SafetensorsModel& m = ld.model();
  const std::string p = "model.llm.layers." + std::to_string(l) + ".";
  Layer layer;
  layer.idx = l;
  layer.full = is_full_layer(l);
  layer.loop = is_loop_layer(l);
  const int H = HIDDEN;

  if (layer.full) {
    layer.q_norm = ld.f32(p + "q_input_norm.weight", {H});
    layer.k_norm = ld.f32(p + "k_input_norm.weight", {H});
    layer.v_norm = ld.f32(p + "v_input_norm.weight", {H});
  } else {
    layer.attn_norm = ld.f32(p + "attn_norm.weight", {H});
  }
  layer.mlp_norm = ld.f32(p + "mlp_norm.weight", {H});

  // projections: one [R, H] BF16 matrix in SEG order (fast._concat_projections)
  static const char* seg_names[NUM_SEGS] = {"attn.wq_du.weight",        "attn.gate_attn.weight",
                                            "attn.wr_du.weight",        "attn.attn_sink_proj.weight",
                                            "attn.wk_dv.weight",        "attn.wv_dv.weight",
                                            "attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj"};
  const int R = proj_rows(layer.full);
  DeviceBuffer proj_tmp, wo_tmp;
  Tensor wproj_bf16, wo_bf16;
  auto queue_bf16_rows = [&](const std::string& name, void* dst, int rows, int cols) {
    const SafetensorsRef ref = m.at(name);
    if (ref->dtype != "BF16" || ref->numel() != std::int64_t(rows) * cols)
      throw std::runtime_error("weights: " + name + " must be BF16 [" + std::to_string(rows) + ", " +
                               std::to_string(cols) + "]");
    ld.queue(name, dst);
  };
  {
    void* d = dense_fp8 ? (proj_tmp = DeviceBuffer(std::size_t(R) * H * 2)).p : ld.alloc(std::size_t(R) * H * 2);
    for (int s = 0; s < num_segs(layer.full); ++s)
      queue_bf16_rows(p + seg_names[s], static_cast<char*>(d) + std::size_t(SEG_BEGIN[s]) * H * 2, SEG_ROWS[s], H);
    wproj_bf16 = rm(d, DType::BF16, {R, H});
    void* o = dense_fp8 ? (wo_tmp = DeviceBuffer(std::size_t(H) * 3072 * 2)).p : ld.alloc(std::size_t(H) * 3072 * 2);
    queue_bf16_rows(p + "attn.wo_ud.weight", o, H, HEADS * HEAD_DIM);
    wo_bf16 = rm(o, DType::BF16, {H, HEADS * HEAD_DIM});
  }

  layer.q_scale = ld.f32(p + "attn.q_l2_clip.scale", {HEADS, HEAD_DIM});
  layer.r_scale = ld.f32(p + "attn.rel_l2_clip.scale", {HEADS, D_REL});
  layer.rel_proj = ld.f32(p + "attn.rel_logits_proj.proj", {D_REL, REL_EXTENT});
  if (layer.full) {
    layer.k_static = ld.f32(p + "attn.k_sconv.static_w", {CONV_K, KV_DIM});
    layer.v_static = ld.f32(p + "attn.v_sconv.static_w", {CONV_K, KV_DIM});
  } else {
    layer.k_conv = ld.f32(p + "attn.k_sconv.weight", {KV_DIM, CONV_K});  // [C, 1, K] squeezed
    layer.v_conv = ld.f32(p + "attn.v_sconv.weight", {KV_DIM, CONV_K});
  }
  layer.attn_conv = ld.f32(p + "attn_sconv.weight", {H, CONV_K});
  layer.mlp_conv = ld.f32(p + "mlp_sconv.weight", {H, CONV_K});
  {
    // expert j of this layer = checkpoint expert plan.order[j]; experts past plan.keep are never routed
    const std::vector<float> rw = host_f32(m, p + "mlp.gate.weight"), rb = host_f32(m, p + "mlp.gate.bias");
    std::vector<float> w(rw.size()), b(EXPERTS);
    for (int j = 0; j < EXPERTS; ++j) {
      std::copy_n(rw.begin() + std::ptrdiff_t(plan.order[j]) * H, H, w.begin() + std::ptrdiff_t(j) * H);
      b[j] = j < plan.keep ? rb[plan.order[j]] : kPrunedBias;
    }
    layer.router_bias = ld.upload_f32(b, {EXPERTS});
    layer.router_bf16 = ld.upload_bf16(w, {EXPERTS, H});  // exact
  }
  if (l > 0) {
    const std::string qn = "model.llm.attn_res.attn_queries." + std::to_string(l - 1);
    const std::int32_t nq = std::int32_t(m.at(qn)->numel() / H);
    layer.attn_query = ld.f32(qn, {nq, H});
  }
  layer.mlp_query = ld.f32("model.llm.attn_res.mlp_queries." + std::to_string(l), {1, H});

  // stacked norm weights (fast._stack_layer_params)
  {
    std::vector<float> n3(std::size_t(3) * H);
    if (layer.full) {
      const char* names[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
      for (int g = 0; g < 3; ++g) {
        const std::vector<float> v = host_f32(m, p + names[g]);
        std::copy(v.begin(), v.end(), n3.begin() + std::ptrdiff_t(g) * H);
      }
    } else {
      const std::vector<float> v = host_f32(m, p + "attn_norm.weight");
      for (int g = 0; g < 3; ++g) std::copy(v.begin(), v.end(), n3.begin() + std::ptrdiff_t(g) * H);
    }
    layer.attn_norm3 = ld.upload_f32(n3, {3, H});
    layer.attn_norm_mix = layer.full ? layer.attn_norm3 : rm(layer.attn_norm3.data, DType::FP32, {1, H});
    layer.mlp_norm1 = rm(layer.mlp_norm.data, DType::FP32, {1, H});
  }

  if (layer.loop) {
    // checkpoint controllers: attn (q), k, v, mlp; stacks [q, k, v] and [mlp]
    const char* ckpt[4] = {"attn", "k", "v", "mlp"};
    std::vector<float> down[4], forget[4], gain[4];
    for (int g = 0; g < 4; ++g) {
      const std::string c = p + "controllers." + ckpt[g] + ".";
      down[g] = host_f32(m, c + "down_weight");
      forget[g] = host_f32(m, c + "forget_weight");
      gain[g] = host_f32(m, c + "gain_weight");
    }
    auto stack = [](std::vector<float>* parts, int n) {
      std::vector<float> out;
      for (int i = 0; i < n; ++i) out.insert(out.end(), parts[i].begin(), parts[i].end());
      return out;
    };
    const int D2 = 2 * H;
    layer.qkv_gate_down = ld.upload_bf16(stack(down, 3), {3, GATE_RANK, D2});  // exact (BF16 checkpoint)
    layer.qkv_gate_forget16 = ld.upload_bf16(stack(forget, 3), {3, H, GATE_RANK});
    layer.qkv_gate_gain16 = ld.upload_bf16(stack(gain, 3), {3, H, GATE_RANK});
    layer.mlp1_gate_down = ld.upload_bf16(down[3], {1, GATE_RANK, D2});
    layer.mlp1_gate_forget16 = ld.upload_bf16(forget[3], {1, H, GATE_RANK});
    layer.mlp1_gate_gain16 = ld.upload_bf16(gain[3], {1, H, GATE_RANK});
    auto at = [](const Tensor& stack, int g, DType dt, std::int32_t a, std::int32_t b) {
      const std::size_t es = dt == DType::FP32 ? 4 : 2;
      return rm(static_cast<char*>(stack.data) + std::size_t(g) * a * b * es, dt, {a, b});
    };
    Tensor* downs[3] = {&layer.q_gate_down, &layer.k_gate_down, &layer.v_gate_down};
    for (int g = 0; g < 3; ++g) {
      *downs[g] = at(layer.qkv_gate_down, g, DType::BF16, GATE_RANK, D2);
    }
    layer.mlp_gate_down = at(layer.mlp1_gate_down, 0, DType::BF16, GATE_RANK, D2);
  }

  // routed experts in checkpoint encoding
  const std::string e = p + "mlp.experts.";
  Experts& ex = layer.experts;
  ex.fmt = fmt;
  const bool nv = fmt == ExpertFormat::NVFP4;
  const std::string want_codes = nv ? "U8" : "F8_E4M3", want_scales = nv ? "F8_E4M3" : "U8";
  if (!g_gguf_experts && (m.at(e + "w13_weight")->dtype != want_codes || m.at(e + "w13_weight_scale")->dtype != want_scales ||
      m.at(e + "w2_weight")->dtype != want_codes || m.at(e + "w2_weight_scale")->dtype != want_scales))
    throw std::runtime_error("weights: layer " + std::to_string(l) + " experts do not match their format");

  std::unique_ptr<PackScratch> local_pack;
  const bool pack_nv_scales = nv && !g_gguf_experts && pack_scales_enabled();
  if (pack_nv_scales && !pack) {
    local_pack = std::make_unique<PackScratch>();
    pack = local_pack.get();
  }

  if (g_gguf_experts) {
    if (!plan.identity()) throw std::invalid_argument("weights: GGUF experts need the identity expert plan");
    const GgufFile& g = *g_gguf_experts;
    const std::string b = "blk." + std::to_string(l) + ".";
    const GgufTensorInfo& gu = g.at(b + "ffn_gate_up_exps.weight");
    const GgufTensorInfo& dn = g.at(b + "ffn_down_exps.weight");
    if (gu.ne.size() != 3 || gu.ne[0] != std::uint64_t(H) || gu.ne[1] != std::uint64_t(2 * INTER) || gu.ne[2] != EXPERTS ||
        dn.ne.size() != 3 || dn.ne[0] != std::uint64_t(INTER) || dn.ne[1] != std::uint64_t(H) || dn.ne[2] != EXPERTS)
      throw std::runtime_error("weights: GGUF layer " + std::to_string(l) + " expert shapes differ");
    ex.g13_type = gu.type;
    ex.g2_type = dn.type;
    ex.g13_row = kernels::moe::gguf_row_bytes(gu.type, H);
    ex.g2_row = kernels::moe::gguf_row_bytes(dn.type, INTER);
    if (!ex.g13_row || !ex.g2_row)
      throw std::runtime_error("weights: GGUF layer " + std::to_string(l) + " has unsupported expert types " +
                               std::to_string(gu.type) + "/" + std::to_string(dn.type));
    const std::size_t b13 = ex.g13_row * 2 * INTER * EXPERTS, b2 = ex.g2_row * H * EXPERTS;
    void* d13 = ld.alloc(b13 + 64);  // + 64: the decode kernels stage 16-byte aligned spans
    void* d2 = ld.alloc(b2 + 64);
    g.read_to_device(gu.offset, b13, d13, ld.stream());
    g.read_to_device(dn.offset, b2, d2, ld.stream());
    ex.g13 = d13;
    ex.g2 = d2;
    ex.fmt = ExpertFormat::NVFP4;  // the prefill's transcoded layout
  } else if (pack_nv_scales) {
    if (plan.identity()) {
      ex.w13 = ld.raw(e + "w13_weight");
      ex.w2 = ld.raw(e + "w2_weight");
    } else {
      ex.w13 = ld.experts(e + "w13_weight", plan.order, plan.hot, plan.keep);
      ex.w2 = ld.experts(e + "w2_weight", plan.order, plan.hot, plan.keep);
    }
    ld.queue_experts(e + "w13_weight_scale", plan.order, plan.keep, pack->s13.p);
    ld.queue_experts(e + "w2_weight_scale", plan.order, plan.keep, pack->s2.p);
  } else if (plan.identity()) {
    ex.w13 = ld.raw(e + "w13_weight");
    ex.w13_scale = ld.raw(e + "w13_weight_scale");
    ex.w2 = ld.raw(e + "w2_weight");
    ex.w2_scale = ld.raw(e + "w2_weight_scale");
  } else {
    ex.w13 = ld.experts(e + "w13_weight", plan.order, plan.hot, plan.keep);
    ex.w13_scale = ld.experts(e + "w13_weight_scale", plan.order, plan.hot, plan.keep);
    ex.w2 = ld.experts(e + "w2_weight", plan.order, plan.hot, plan.keep);
    ex.w2_scale = ld.experts(e + "w2_weight_scale", plan.order, plan.hot, plan.keep);
  }
  if (nv && !ex.gguf()) {
    for (const char* w : {"w13", "w2"}) {
      const std::vector<float> amax = host_f32(m, e + w + "_weight_amax");
      const std::vector<float> den = host_f32(m, e + w + "_weight_outer_scale_denominator");
      std::vector<float> f(EXPERTS);
      for (int i = 0; i < EXPERTS; ++i) {
        const int c = plan.order[i];
        f[i] = amax[c] / den[den.size() == 1 ? 0 : c];  // FP32 division
      }
      (std::string(w) == "w13" ? ex.w13_factor : ex.w2_factor) = ld.upload_f32(f, {EXPERTS});
    }
  }

  ld.flush();
  if (dense_fp8) {
    layer.wproj = to_fp8(ld, wproj_bf16, R, H);
    layer.wo = to_fp8(ld, wo_bf16, H, HEADS * HEAD_DIM);
    if (!pack_nv_scales) CUDA_CHECK(cudaStreamSynchronize(ld.stream()));  // before the BF16 temporaries are freed
  } else {
    layer.wproj = Dense{wproj_bf16, {}};
    layer.wo = Dense{wo_bf16, {}};
  }
  if (pack_nv_scales) {
    const SafetensorsRef r13 = m.at(e + "w13_weight_scale");
    const SafetensorsRef r2 = m.at(e + "w2_weight_scale");
    const std::size_t c13 = std::size_t(plan.keep) * (r13->bytes / EXPERTS);
    const std::size_t c2 = std::size_t(plan.keep) * (r2->bytes / EXPERTS);
    auto* mm_dev = static_cast<std::uint32_t*>(pack->minmax.p);
    kernels::moe::nvfp4_scales_minmax(static_cast<const std::uint8_t*>(pack->s13.p), c13, mm_dev, ld.stream());
    kernels::moe::nvfp4_scales_minmax(static_cast<const std::uint8_t*>(pack->s2.p), c2, mm_dev + 2, ld.stream());
    std::array<std::uint32_t, 4> mm_host{};
    CUDA_CHECK(cudaMemcpyAsync(mm_host.data(), mm_dev, sizeof(mm_host), cudaMemcpyDeviceToHost, ld.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ld.stream()));
    auto finalize_scale = [&](const SafetensorsRef& ref, const void* raw_dev, std::uint32_t lo, std::uint32_t hi,
                              Tensor& out_tensor, int& out_base) {
      const std::size_t raw_eb = ref->bytes / EXPERTS;
      const std::size_t raw_bytes = std::size_t(plan.keep) * raw_eb;
      const std::int32_t rows = std::int32_t(ref->shape.at(1));
      const std::int32_t raw_cols = std::int32_t(ref->shape.at(2));
      const bool can_pack = (hi >= lo && hi - lo <= 63 && (raw_cols % 4) == 0 && (raw_eb % 16) == 0);
      if (can_pack) {
        const std::size_t packed_eb = (raw_eb / 4) * 3;
        const std::size_t packed_bytes = std::size_t(plan.keep) * packed_eb;
        void* dst = nullptr;
        if (plan.hot == EXPERTS && plan.keep == EXPERTS) {
          dst = ld.alloc(packed_bytes + 16);
        } else {
          if (ld.tiered() == nullptr) throw std::logic_error("finalize_scale: no tiered storage");
          Timed t{g_tier_s};
          ld.tiered()->emplace_back(packed_bytes + 16, std::size_t(plan.hot) * packed_eb);
          dst = ld.tiered()->back().data();
        }
        kernels::moe::pack_nvfp4_scales_6bit(static_cast<const std::uint8_t*>(raw_dev),
                                             static_cast<std::uint32_t*>(dst), raw_bytes, std::uint8_t(lo),
                                             ld.stream());
        out_base = int(lo);
        out_tensor = rm(dst, DType::U8, {EXPERTS, rows, (raw_cols / 4) * 3});
        if (pack_stats) {
          ++pack_stats->planes;
          pack_stats->saved_bytes += raw_bytes - packed_bytes;
        }
      } else {
        void* dst = nullptr;
        if (plan.hot == EXPERTS && plan.keep == EXPERTS) {
          dst = ld.alloc(raw_bytes);
        } else {
          if (ld.tiered() == nullptr) throw std::logic_error("finalize_scale: no tiered storage");
          ld.tiered()->emplace_back(raw_bytes, std::size_t(plan.hot) * raw_eb);
          dst = ld.tiered()->back().data();
        }
        CUDA_CHECK(cudaMemcpyAsync(dst, raw_dev, raw_bytes, cudaMemcpyDeviceToDevice, ld.stream()));
        out_base = -1;
        out_tensor = rm(dst, DType::FP8_E4M3FN, {EXPERTS, rows, raw_cols});
      }
    };
    finalize_scale(r13, pack->s13.p, mm_host[0], mm_host[1], ex.w13_scale, ex.w13_scale_base);
    finalize_scale(r2, pack->s2.p, mm_host[2], mm_host[3], ex.w2_scale, ex.w2_scale_base);
    if (local_pack) CUDA_CHECK(cudaStreamSynchronize(ld.stream()));
  }
  Dense* views[NUM_SEGS] = {&layer.wq, &layer.wgate, &layer.wr, &layer.wsink,
                            &layer.wk, &layer.wv,    &layer.wk_dyn, &layer.wv_dyn};
  for (int s = 0; s < num_segs(layer.full); ++s) *views[s] = row_view(layer.wproj, SEG_BEGIN[s], SEG_BEGIN[s + 1]);
  return layer;
}

}  // namespace

Weights load_weights(const fs::path& model_dir, bool dense_fp8, cudaStream_t stream) {
  return load_weights(model_dir, dense_fp8, stream, WeightOptions{});
}

Weights load_weights(const fs::path& model_dir, bool dense_fp8, cudaStream_t stream, const WeightOptions& placement) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const SafetensorsModel m(model_dir);
  const auto indexed = Clock::now();
  DeviceUploader up;
  Weights w;
  w.dense_fp8 = dense_fp8;
  w.expert_formats = expert_formats(model_dir);
  w.storage.reserve(4096);
  w.tiered.reserve(4 * LAYERS);
  Loader ld(m, up, stream, w.storage, &w.tiered);
  const int H = HIDDEN;
  const std::array<LayerPlan, LAYERS> plan = read_plan(placement.expert_plan);
  std::unique_ptr<GgufFile> gguf;
  if (const char* e = std::getenv("INGINE_GGUF_EXPERTS"); e && *e) gguf = std::make_unique<GgufFile>(e);
  g_gguf_experts = gguf.get();
  struct Reset {
    ~Reset() { g_gguf_experts = nullptr; }
  } reset_gguf;
  std::unique_ptr<PackScratch> pack_scratch;
  PackStats pack_stats;
  if (!g_gguf_experts && pack_scales_enabled()) {
    for (int l = 0; l < LAYERS; ++l) {
      if (w.expert_formats[l] == ExpertFormat::NVFP4) {
        pack_scratch = std::make_unique<PackScratch>();
        break;
      }
    }
  }
  for (int l = 0; l < LAYERS; ++l) {
    w.layers.push_back(load_layer_into(ld, l, w.expert_formats[l], dense_fp8, plan[l], pack_scratch.get(), &pack_stats));
    w.experts_hot[l] = plan[l].hot;
    w.experts_keep[l] = plan[l].keep;
  }
  if (pack_scratch) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    pack_scratch.reset();
    if (pack_stats.planes > 0)
      spdlog::info("packed {} NVFP4 expert scale planes to 6-bit (saved {:.1f} MiB)", pack_stats.planes,
                   double(pack_stats.saved_bytes) / 1048576.0);
  }

  const auto layers_ready = Clock::now();
  // message_queries [12, 4, H] = cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1) with queries and
  // kv_queries [24, H] unflattened to [12, 2, H]
  {
    const std::vector<float> q = host_f32(m, "model.llm.middle_cycle_cross_pass_queries");
    const std::vector<float> kv = host_f32(m, "model.llm.middle_cycle_cross_pass_kv_queries");
    const int n = int(q.size() / H / 2);
    std::vector<float> mq(std::size_t(n) * 4 * H);
    for (int i = 0; i < n; ++i) {
      const float* rows[4] = {&q[std::size_t(2 * i) * H], &kv[std::size_t(2 * i) * H], &kv[std::size_t(2 * i + 1) * H],
                              &q[std::size_t(2 * i + 1) * H]};
      for (int j = 0; j < 4; ++j) std::copy(rows[j], rows[j] + H, mq.begin() + (std::ptrdiff_t(i) * 4 + j) * H);
    }
    w.message_queries = ld.upload_f32(mq, {n, 4, H});
  }
  if (placement.embed_host) {
    // the embedding table in mapped pinned host memory: the kernels gather a few rows per step over PCIe
    const SafetensorsRef ref = m.at("model.llm.embed.weight");
    w.host.emplace_back(std::size_t(ref->bytes));
    ref.file->read_range(ref->offset, ref->bytes, w.host.back().data());
    w.embed = ref->view(w.host.back().device_ptr());
  } else {
    w.embed = ld.raw("model.llm.embed.weight");
  }
  if (w.embed.dtype != DType::BF16) throw std::runtime_error("weights: embed must be BF16");
  w.embed_norm = ld.f32("model.llm.embed_norm.weight", {H});
  w.final_query = ld.f32("model.llm.attn_res.output_query", {1, H});
  w.final_norm = ld.f32("model.llm.norm.weight", {H});
  const auto embeddings_ready = Clock::now();
  std::size_t head_reads = 0;
  {
    const std::string name = "model.llm.unembed.weight";
    const SafetensorsRef ref = m.at(name);
    if (ref->dtype != "BF16") throw std::runtime_error("weights: unembed must be BF16");
    const std::size_t row_bytes = std::size_t(H) * 2;
    if (dense_fp8) {
      const bool lazy_head = [] {
        const char* e = std::getenv("INGINE_LAZY_HEAD");
        return e && std::atoi(e) != 0;
      }();
      constexpr int kPiece = 16384;
      DeviceBuffer tmp(std::size_t(kPiece) * row_bytes);
      // DFlash2 draft head: an NVFP4 copy of every row in VRAM, packed from the BF16 pieces with one global
      // outer scale (a first pass finds the matrix amax).
      const bool head_nvfp4 = [] {
        const char* e = std::getenv("INGINE_HEAD_NVFP4");
        return e && std::atoi(e) != 0;
      }();
      std::uint8_t *nv_codes = nullptr, *nv_scales = nullptr;
      float nv_outer = 0.f;
      if (head_nvfp4) {
        for (int r0 = 0; r0 < UNPADDED_VOCAB; r0 += kPiece) {
          const int n = std::min(kPiece, UNPADDED_VOCAB - r0);
          const UploadRequest req{ref.file, ref->offset + std::uint64_t(r0) * row_bytes, std::uint64_t(n) * row_bytes, tmp.p};
          head_reads += up.upload(std::span<const UploadRequest>(&req, 1), stream).read_calls;
          nv_outer = std::max(nv_outer, kernels::head::nvfp4_outer_scale(static_cast<const __nv_bfloat16*>(tmp.p),
                                                                          std::size_t(n) * H, stream));
        }
        nv_codes = static_cast<std::uint8_t*>(ld.alloc(std::size_t(UNPADDED_VOCAB) * (H / 2)));
        nv_scales = static_cast<std::uint8_t*>(ld.alloc(std::size_t(UNPADDED_VOCAB) * (H / 16)));
        w.unembed_nvfp4 = kernels::head::Nvfp4Matrix{nv_codes, nv_scales, nv_outer, UNPADDED_VOCAB, 0};
      }
      auto pack_nvfp4 = [&](int r0, int n) {
        if (!head_nvfp4) return;
        kernels::head::nvfp4_pack_rows(static_cast<const __nv_bfloat16*>(tmp.p), n, H, nv_outer,
                                       nv_codes + std::size_t(r0) * (H / 2), nv_scales + std::size_t(r0) * (H / 16),
                                       stream);
      };
      if (lazy_head) {
        // Certified Lazy 4-Bit LM Head: Q4 proxy in VRAM (247 MiB) + exact FP8 rows in mapped host RAM (0 MiB VRAM).
        void* q4c = ld.alloc(std::size_t(UNPADDED_VOCAB) * (H / 2));
        void* q4s = ld.alloc(std::size_t(UNPADDED_VOCAB) * (H / 32) * 2);
        w.host.emplace_back(std::size_t(UNPADDED_VOCAB) * H);
        void* fp8_host = w.host.back().device_ptr();
        float* sc = static_cast<float*>(ld.alloc(std::size_t(UNPADDED_VOCAB) * 4));
        for (int r0 = 0; r0 < UNPADDED_VOCAB; r0 += kPiece) {
          const int n = std::min(kPiece, UNPADDED_VOCAB - r0);
          const UploadRequest req{ref.file, ref->offset + std::uint64_t(r0) * row_bytes, std::uint64_t(n) * row_bytes, tmp.p};
          head_reads += up.upload(std::span<const UploadRequest>(&req, 1), stream).read_calls;
          kernels::dense::quantize_q4_and_fp8_rows(
              static_cast<const __nv_bfloat16*>(tmp.p), n,
              static_cast<std::uint8_t*>(q4c) + std::size_t(r0) * (H / 2),
              static_cast<std::uint8_t*>(q4s) + std::size_t(r0) * (H / 32) * 2,
              static_cast<std::uint8_t*>(fp8_host) + std::size_t(r0) * H,
              sc + r0, stream);
          pack_nvfp4(r0, n);
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        w.unembed = Dense{rm(fp8_host, DType::FP8_E4M3FN, {UNPADDED_VOCAB, H}), rm(sc, DType::FP32, {UNPADDED_VOCAB})};
        w.unembed_q4_codes = rm(q4c, DType::U8, {UNPADDED_VOCAB, H / 2});
        w.unembed_q4_scales = rm(q4s, DType::U8, {UNPADDED_VOCAB, (H / 32) * 2});
      } else {
        // FP8 rows converted in pieces of 16384 rows (RTX 5080 port: no full BF16 copy on the device; fp8_rows is
        // per row, so the result is the same)
        void* q = ld.alloc(std::size_t(UNPADDED_VOCAB) * H);
        float* sc = static_cast<float*>(ld.alloc(std::size_t(UNPADDED_VOCAB) * 4));
        for (int r0 = 0; r0 < UNPADDED_VOCAB; r0 += kPiece) {
          const int n = std::min(kPiece, UNPADDED_VOCAB - r0);
          const UploadRequest req{ref.file, ref->offset + std::uint64_t(r0) * row_bytes, std::uint64_t(n) * row_bytes, tmp.p};
          head_reads += up.upload(std::span<const UploadRequest>(&req, 1), stream).read_calls;
          kernels::dense::fp8_rows(static_cast<const __nv_bfloat16*>(tmp.p), n, H,
                                   static_cast<std::uint8_t*>(q) + std::size_t(r0) * H, sc + r0, stream);
          pack_nvfp4(r0, n);
          CUDA_CHECK(cudaStreamSynchronize(stream));  // before tmp is reused
        }
        w.unembed = Dense{rm(q, DType::FP8_E4M3FN, {UNPADDED_VOCAB, H}), rm(sc, DType::FP32, {UNPADDED_VOCAB})};
      }
    } else {
      void* d = ld.alloc(std::size_t(UNPADDED_VOCAB) * row_bytes);
      ld.queue(name, d, UNPADDED_VOCAB);  // unembed[:UNPADDED_VOCAB]
      ld.flush();
      w.unembed = Dense{rm(d, DType::BF16, {UNPADDED_VOCAB, H}), {}};
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto ready = Clock::now();
  const auto ms = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };
  spdlog::info("weights loaded in {:.0f} ms (index {:.0f}, layers {:.0f}, embeddings {:.0f}, LM head {:.0f}; "
               "{} staged read ranges)",
               ms(ready - start), ms(indexed - start), ms(layers_ready - indexed),
               ms(embeddings_ready - layers_ready), ms(ready - embeddings_ready),
               ld.upload_reads() + head_reads);
  spdlog::info("weight uploads: {:.2f} GiB in {:.2f} s ({:.1f} GB/s); device allocations {:.2f} s ({} buffers), "
               "tiered expert ranges {:.2f} s ({})", double(ld.upload_bytes()) / 1073741824.0, ld.upload_seconds(),
               ld.upload_seconds() > 0 ? double(ld.upload_bytes()) / ld.upload_seconds() / 1e9 : 0.0, g_alloc_s,
               w.storage.size(), g_tier_s, w.tiered.size());
  return w;
}

Layer load_layer(const fs::path& model_dir, int l, bool dense_fp8, cudaStream_t stream,
                 std::vector<DeviceBuffer>& storage) {
  if (l < 0 || l >= LAYERS) throw std::invalid_argument("load_layer: layer out of range");
  const SafetensorsModel m(model_dir);
  DeviceUploader up;
  Loader ld(m, up, stream, storage);
  Layer layer = load_layer_into(ld, l, expert_formats(model_dir)[l], dense_fp8);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return layer;
}

// File layouts (FP32 or BF16 tensors):
//   attn_dirs, mlp_dirs [48, H]; attn_w, mlp_w [48]                                  plain projection
//   attn_dirs, mlp_dirs [48, H]; attn_weight, mlp_weight, attn_offset, mlp_offset [48]; gate [1];
//       optionally attn_det, mlp_det [48, H] and attn_threshold, mlp_threshold [48]
// The second form removes w * r * (r . y - offset), limited to components above the offset when gate is
// non-zero and, with detectors, to writes with det . y above the threshold. Its weights carry other names so
// that engines that only know the first form reject the file.
Ablation load_ablation(const fs::path& path) {
  Ablation a;
  const int H = HIDDEN;
  const std::size_t nd = std::size_t(NUM_VISITS) * H;
  // rows 0..47: directions, rows 48..95: detectors (zero without them)
  std::vector<float> attn_dirs(2 * nd, 0.f), mlp_dirs(2 * nd, 0.f);
  std::vector<float> attn_w(std::size_t(NUM_VISITS) * 4, 0.f), mlp_w(attn_w.size(), 0.f);
  if (!path.empty()) {
    const SafetensorsModel m(path);
    auto read = [&](const std::string& name, std::size_t n) {
      std::vector<float> v = host_f32(m, name);
      if (v.size() != n) throw std::runtime_error("ablation: " + name + " has the wrong size");
      return v;
    };
    // F.normalize(dirs, dim=-1): x / max(||x||, 1e-12) in FP32
    auto normalize = [&](std::vector<float> v) {
      for (int r = 0; r < NUM_VISITS; ++r) {
        double ss = 0;
        for (int c = 0; c < H; ++c) ss += double(v[std::size_t(r) * H + c]) * v[std::size_t(r) * H + c];
        const float norm = std::max(float(std::sqrt(ss)), 1e-12f);
        for (int c = 0; c < H; ++c) v[std::size_t(r) * H + c] = v[std::size_t(r) * H + c] / norm;
      }
      return v;
    };
    const bool plain = m.contains("attn_w");
    a.detect = !plain && m.contains("attn_det");
    const float floor = !plain && read("gate", 1)[0] != 0.f ? 0.f : -std::numeric_limits<float>::max();
    auto load = [&](const std::string& kind, std::vector<float>& dirs, std::vector<float>& rows) {
      const std::vector<float> r = normalize(read(kind + "_dirs", nd));
      std::copy(r.begin(), r.end(), dirs.begin());
      const std::vector<float> w = read(kind + (plain ? "_w" : "_weight"), NUM_VISITS);
      const std::vector<float> c = plain ? std::vector<float>(NUM_VISITS, 0.f) : read(kind + "_offset", NUM_VISITS);
      std::vector<float> tau(NUM_VISITS, 0.f);
      if (a.detect) {
        const std::vector<float> d = read(kind + "_det", nd);  // as stored: the threshold is in its units
        std::copy(d.begin(), d.end(), dirs.begin() + std::ptrdiff_t(nd));
        tau = read(kind + "_threshold", NUM_VISITS);
      }
      for (int v = 0; v < NUM_VISITS; ++v)
        rows[4 * v] = w[v], rows[4 * v + 1] = c[v], rows[4 * v + 2] = floor, rows[4 * v + 3] = tau[v];
    };
    load("attn", attn_dirs, attn_w);
    load("mlp", mlp_dirs, mlp_w);
    a.active = true;
  }
  auto up = [&](const std::vector<float>& h, std::initializer_list<std::int32_t> shape) {
    a.storage.emplace_back(h.size() * 4);
    CUDA_CHECK(cudaMemcpy(a.storage.back().p, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return rm(a.storage.back().p, DType::FP32, shape);
  };
  a.attn_dirs = up(attn_dirs, {2 * NUM_VISITS, H});
  a.attn_w = up(attn_w, {NUM_VISITS, 4});
  a.mlp_dirs = up(mlp_dirs, {2 * NUM_VISITS, H});
  a.mlp_w = up(mlp_w, {NUM_VISITS, 4});
  return a;
}

}  // namespace ingine::model
