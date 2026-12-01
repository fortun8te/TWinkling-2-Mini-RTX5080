// model.State and fast.Buffers allocation.
#include "model/runtime.h"

#include "core/device.h"
#include "kernels/common/value4.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace ingine::model {
namespace {

bool ring_fp8_enabled() {
  static const bool on = [] {
    // Opt-in: FP8 sliding-window caches raise KL vs the reference from 0.0083 to 0.0105 (top-1 95.2% -> 94.5%).
    const char* e = std::getenv("INGINE_RING_FP8");
    return e && std::atoi(e) != 0;
  }();
  return on;
}

Tensor zeros(std::vector<DeviceBuffer>& storage, DType dt, std::initializer_list<std::int32_t> shape) {
  std::size_t n = 1;
  for (std::int32_t d : shape) n *= std::size_t(d);
  storage.emplace_back(n * dtype_size(dt));
  CUDA_CHECK(cudaMemset(storage.back().p, 0, storage.back().bytes));
  return rm(storage.back().p, dt, shape);
}

}  // namespace

Tensor State::k_ring_at(int ring) const {
  const std::size_t es = ring_fp8 ? 1 : 2;
  return rm(ptr<char>(k_ring) + std::size_t(ring) * WINDOW * KV_DIM * es,
            ring_fp8 ? DType::FP8_E4M3FN : DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
Tensor State::v_ring_at(int ring) const {
  const std::size_t es = ring_fp8 ? 1 : 2;
  return rm(ptr<char>(v_ring) + std::size_t(ring) * WINDOW * KV_DIM * es,
            ring_fp8 ? DType::FP8_E4M3FN : DType::BF16, {WINDOW, KV_HEADS, HEAD_DIM});
}
std::int64_t* State::ring_pos_at(int ring) const { return ptr<std::int64_t>(ring_pos) + std::size_t(ring) * WINDOW; }
Tensor State::k_full_at(int full) const {
  if (kv_k4) {
    constexpr int bytes = kernels::value4::kHeadBytes;
    void* data = elastic() ? elastic_k.at(full).data() : ptr<char>(k_full) + std::size_t(full) * max_ctx * KV_HEADS * bytes;
    return rm(data, DType::U8, {max_ctx, KV_HEADS, bytes});
  }
  const std::size_t es = kv_fp8 ? 1 : 2;
  void* data = elastic() ? elastic_k.at(full).data() : ptr<char>(k_full) + std::size_t(full) * max_ctx * KV_DIM * es;
  return rm(data, kv_fp8 ? DType::FP8_E4M3FN : DType::BF16, {max_ctx, KV_HEADS, HEAD_DIM});
}
Tensor State::v_full_at(int full) const {
  if (kv_v4) {
    constexpr int bytes = kernels::value4::kHeadBytes;
    void* data = elastic() ? elastic_v.at(full).data() : ptr<char>(v_full) + std::size_t(full) * max_ctx * KV_HEADS * bytes;
    return rm(data, DType::U8, {max_ctx, KV_HEADS, bytes});
  }
  const std::size_t es = kv_fp8 ? 1 : 2;
  void* data = elastic() ? elastic_v.at(full).data() : ptr<char>(v_full) + std::size_t(full) * max_ctx * KV_DIM * es;
  return rm(data, kv_fp8 ? DType::FP8_E4M3FN : DType::BF16, {max_ctx, KV_HEADS, HEAD_DIM});
}

void State::ensure_full_rows(int rows) {
  if (!elastic()) return;
  if (rows < 0 || rows > max_ctx) throw std::invalid_argument("elastic KV rows exceed max_ctx");
  const std::size_t k_bytes = kv_k4 ? std::size_t(rows) * KV_HEADS * kernels::value4::kHeadBytes
                                    : std::size_t(rows) * KV_DIM * (kv_fp8 ? 1 : 2);
  const std::size_t v_bytes = kv_v4 ? std::size_t(rows) * KV_HEADS * kernels::value4::kHeadBytes
                                    : std::size_t(rows) * KV_DIM * (kv_fp8 ? 1 : 2);
  std::array<std::size_t, NUM_FULL_VISITS> old_k{}, old_v{};
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    old_k[i] = elastic_k[i].mapped_bytes();
    old_v[i] = elastic_v[i].mapped_bytes();
  }
  try {
    for (int i = 0; i < NUM_FULL_VISITS; ++i) {
      elastic_k[i].grow(k_bytes);
      elastic_v[i].grow(v_bytes);
    }
  } catch (...) {
    for (int i = 0; i < NUM_FULL_VISITS; ++i) {
      elastic_k[i].rollback(old_k[i]);
      elastic_v[i].rollback(old_v[i]);
    }
    throw;
  }
}

namespace {
constexpr std::size_t kSlotPage = std::size_t(2) << 20;
std::size_t page_up(std::size_t b) { return (b + kSlotPage - 1) / kSlotPage * kSlotPage; }
// the fixed-size tensors of a slot: k_ring, v_ring, ring_pos, conv_k, conv_v, conv_attn, conv_mlp
std::array<std::size_t, 7> slot_fixed_bytes(bool ring_fp8) {
  const std::size_t ring = std::size_t(NUM_SLIDING_VISITS) * WINDOW * KV_DIM * (ring_fp8 ? 1 : 2);
  const std::size_t kv_conv = std::size_t(NUM_VISITS) * (CONV_K - 1) * KV_DIM * 4;
  const std::size_t h_conv = std::size_t(NUM_VISITS) * (CONV_K - 1) * HIDDEN * 4;
  return {ring, ring, std::size_t(NUM_SLIDING_VISITS) * WINDOW * 8, kv_conv, kv_conv, h_conv, h_conv};
}
std::size_t full_row_bytes(const State& st, bool value) {
  const bool four = value ? st.kv_v4 : st.kv_k4;
  return four ? std::size_t(KV_HEADS) * kernels::value4::kHeadBytes : std::size_t(KV_DIM) * (st.kv_fp8 ? 1 : 2);
}
}  // namespace

std::size_t State::shrink_full_rows(int rows) {
  if (!elastic()) return 0;
  rows = std::max(rows, 0);
  std::size_t freed = 0;
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    for (GrowableBuffer* b : {&elastic_k[i], &elastic_v[i]}) {
      const std::size_t before = b->mapped_bytes();
      const bool value = b == &elastic_v[i];
      b->rollback(std::size_t(rows) * full_row_bytes(*this, value));
      freed += before - b->mapped_bytes();
    }
  }
  return freed;
}

int State::mapped_full_rows() const {
  if (!elastic()) return max_ctx;
  std::size_t rows = std::size_t(max_ctx);
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    rows = std::min(rows, elastic_k[i].mapped_bytes() / full_row_bytes(*this, false));
    rows = std::min(rows, elastic_v[i].mapped_bytes() / full_row_bytes(*this, true));
  }
  return int(rows);
}

State make_slot_state(int max_ctx, bool kv_fp8, bool kv_v4, bool kv_k4) {
  if (kv_v4 && !kv_fp8) throw std::invalid_argument("INT4 global values require FP8 global keys");
  if (kv_k4 && !kv_v4) throw std::invalid_argument("INT4 global keys require INT4 global values");
  if (max_ctx < 64 || max_ctx > (1 << 30)) throw std::invalid_argument("slot max_ctx must be in 64..2^30");
  State st;
  st.max_ctx = max_ctx;
  st.kv_fp8 = kv_fp8;
  st.ring_fp8 = kv_fp8 && ring_fp8_enabled();
  st.kv_v4 = kv_v4;
  st.kv_k4 = kv_k4;
  for (std::size_t b : slot_fixed_bytes(st.ring_fp8)) st.slot_buffers.emplace_back(b);
  const DType ring_dt = st.ring_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  auto& sb = st.slot_buffers;
  st.k_ring = rm(sb[0].data(), ring_dt, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.v_ring = rm(sb[1].data(), ring_dt, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.ring_pos = rm(sb[2].data(), DType::I64, {NUM_SLIDING_VISITS, WINDOW});
  st.conv_k = rm(sb[3].data(), DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_v = rm(sb[4].data(), DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_attn = rm(sb[5].data(), DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  st.conv_mlp = rm(sb[6].data(), DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  const std::size_t k_bytes = std::size_t(max_ctx) * full_row_bytes(st, false);
  const std::size_t v_bytes = std::size_t(max_ctx) * full_row_bytes(st, true);
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    st.elastic_k[i] = GrowableBuffer(k_bytes);
    st.elastic_v[i] = GrowableBuffer(v_bytes);
  }
  return st;
}

std::size_t slot_bytes(const State& st, int rows) {
  std::size_t n = 0;
  for (std::size_t b : slot_fixed_bytes(st.ring_fp8)) n += page_up(b);
  n += NUM_FULL_VISITS * (page_up(std::size_t(rows) * full_row_bytes(st, false)) +
                          page_up(std::size_t(rows) * full_row_bytes(st, true)));
  return n;
}

void slot_map(State& st, int rows, cudaStream_t stream) {
  if (!st.slot()) throw std::logic_error("slot_map: not a slot state");
  const std::array<std::size_t, 7> fixed = slot_fixed_bytes(st.ring_fp8);
  try {
    for (std::size_t i = 0; i < fixed.size(); ++i) st.slot_buffers[i].grow(fixed[i]);
    st.ensure_full_rows(std::max(rows, 8));
  } catch (...) {
    slot_unmap(st);
    throw;
  }
  reset_state(st, stream);
  st.length = 0;
}

void slot_unmap(State& st) {
  for (auto& b : st.slot_buffers) b.rollback(0);
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    st.elastic_k[i].rollback(0);
    st.elastic_v[i].rollback(0);
  }
  st.length = 0;
}

void slot_copy(State& dst, const State& src, int rows, cudaStream_t stream) {
  if (!dst.slot() || !src.slot() || dst.ring_fp8 != src.ring_fp8 || dst.kv_k4 != src.kv_k4 || dst.kv_v4 != src.kv_v4)
    throw std::invalid_argument("slot_copy: incompatible slots");
  for (auto t : {&State::k_ring, &State::v_ring, &State::ring_pos, &State::conv_k, &State::conv_v, &State::conv_attn,
                 &State::conv_mlp})
    CUDA_CHECK(cudaMemcpyAsync((dst.*t).data, (src.*t).data, (src.*t).bytes(), cudaMemcpyDeviceToDevice, stream));
  for (int i = 0; i < NUM_FULL_VISITS; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(dst.k_full_at(i).data, src.k_full_at(i).data, std::size_t(rows) * full_row_bytes(src, false),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dst.v_full_at(i).data, src.v_full_at(i).data, std::size_t(rows) * full_row_bytes(src, true),
                               cudaMemcpyDeviceToDevice, stream));
  }
  dst.length = src.length;
}

State make_state(int max_ctx, bool kv_fp8, bool kv_v4, bool elastic_kv, bool kv_k4) {
  if (kv_v4 && !kv_fp8) throw std::invalid_argument("INT4 global values require FP8 global keys");
  if (kv_k4 && !kv_v4) throw std::invalid_argument("INT4 global keys require INT4 global values");
  // the attention kernel keeps positions in int32 and caps full caches at 2^30 rows
  if (max_ctx < 1 || max_ctx > (1 << 30)) throw std::invalid_argument("max_ctx must be in 1..2^30");
  State st;
  st.max_ctx = max_ctx;
  st.kv_fp8 = kv_fp8;
  st.ring_fp8 = kv_fp8 && ring_fp8_enabled();
  st.kv_v4 = kv_v4;
  st.kv_k4 = kv_k4;
  const DType full = kv_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  const DType ring_dt = st.ring_fp8 ? DType::FP8_E4M3FN : DType::BF16;
  st.k_ring = zeros(st.storage, ring_dt, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.v_ring = zeros(st.storage, ring_dt, {NUM_SLIDING_VISITS, WINDOW, KV_HEADS, HEAD_DIM});
  st.ring_pos = zeros(st.storage, DType::I64, {NUM_SLIDING_VISITS, WINDOW});
  CUDA_CHECK(cudaMemset(st.ring_pos.data, 0xff, st.storage.back().bytes));  // -1
  if (elastic_kv) {
    const std::size_t k_bytes = kv_k4 ? std::size_t(max_ctx) * KV_HEADS * kernels::value4::kHeadBytes
                                      : std::size_t(max_ctx) * KV_DIM * dtype_size(full);
    const std::size_t v_bytes = kv_v4 ? std::size_t(max_ctx) * KV_HEADS * kernels::value4::kHeadBytes
                                      : std::size_t(max_ctx) * KV_DIM * dtype_size(full);
    for (int i = 0; i < NUM_FULL_VISITS; ++i) {
      st.elastic_k[i] = GrowableBuffer(k_bytes);
      st.elastic_v[i] = GrowableBuffer(v_bytes);
    }
  } else {
    st.k_full = kv_k4 ? zeros(st.storage, DType::U8, {NUM_FULL_VISITS, max_ctx, KV_HEADS, kernels::value4::kHeadBytes})
                      : zeros(st.storage, full, {NUM_FULL_VISITS, max_ctx, KV_HEADS, HEAD_DIM});
    st.v_full = kv_v4 ? zeros(st.storage, DType::U8, {NUM_FULL_VISITS, max_ctx, KV_HEADS, kernels::value4::kHeadBytes})
                      : zeros(st.storage, full, {NUM_FULL_VISITS, max_ctx, KV_HEADS, HEAD_DIM});
  }
  st.conv_k = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_v = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, KV_DIM});
  st.conv_attn = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  st.conv_mlp = zeros(st.storage, DType::FP32, {NUM_VISITS, CONV_K - 1, HIDDEN});
  st.length = 0;
  return st;
}

void reset_state(State& st, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(st.ring_pos.data, 0xff, st.ring_pos.bytes(), stream));
  for (Tensor* t : {&st.conv_k, &st.conv_v, &st.conv_attn, &st.conv_mlp})
    CUDA_CHECK(cudaMemsetAsync(t->data, 0, t->bytes(), stream));
  st.length = 0;
}

Buffers make_buffers(int m) {
  if (m < 1 || m > 8) throw std::invalid_argument("call width must be in 1..8");
  Buffers b;
  b.m = m;
  auto& s = b.storage;
  const int H = HIDDEN;
  b.token = zeros(s, DType::I64, {m});
  b.B0 = zeros(s, DType::FP32, {m, H});
  b.B1 = zeros(s, DType::FP32, {m, H});
  for (int p = 0; p < PASSES; ++p) {
    b.B2[p] = zeros(s, DType::FP32, {m, H});
    b.E[p] = zeros(s, DType::FP32, {m, H});
  }
  b.hid = zeros(s, DType::FP32, {m, H});
  b.part = zeros(s, DType::FP32, {m, H});
  b.y = zeros(s, DType::FP32, {m, H});
  b.y2 = zeros(s, DType::FP32, {m, H});
  b.xin = zeros(s, DType::BF16, {3, m, H});
  b.mixf = zeros(s, DType::FP32, {3, m, H});
  b.msgs = zeros(s, DType::FP32, {4, m, H});
  b.xm = zeros(s, DType::BF16, {1, m, H});
  b.mixm = zeros(s, DType::FP32, {1, m, H});
  b.proj_sliding = zeros(s, DType::FP32, {m, PROJ_ROWS_SLIDING});
  b.proj_full = zeros(s, DType::FP32, {m, PROJ_ROWS_FULL});
  b.attn_out = zeros(s, DType::BF16, {m, HEADS * HEAD_DIM});
  b.idx = zeros(s, DType::I32, {m, TOP_K});
  b.wts = zeros(s, DType::FP32, {m, TOP_K});
  b.act = zeros(s, DType::BF16, {m, TOP_K, INTER});
  b.xq8 = zeros(s, DType::U8, {m * (H / 32) * 36});
  b.actq8 = zeros(s, DType::U8, {m * TOP_K * (INTER / 32) * 36});
  b.ydown = zeros(s, DType::FP32, {64 * 8 * H});
  b.xf = zeros(s, DType::BF16, {1, m, H});
  b.logits = zeros(s, DType::FP32, {m, UNPADDED_VOCAB});
  b.taps = zeros(s, DType::BF16, {m, NUM_TAPS, H});
  b.hist_attn = zeros(s, DType::FP32, {NUM_VISITS, m, H});
  b.hist_mlp = zeros(s, DType::FP32, {NUM_VISITS, m, H});
  b.hist_k = zeros(s, DType::FP32, {NUM_VISITS, m, KV_DIM});
  b.hist_v = zeros(s, DType::FP32, {NUM_VISITS, m, KV_DIM});
  return b;
}

Buffers alias_buffers(const Buffers& base, int m) {
  if (m < 1 || m > base.m) throw std::invalid_argument("alias_buffers: m exceeds base.m");
  Buffers b;
  b.m = m;
  const int H = HIDDEN;
  auto view = [](const Tensor& t, std::initializer_list<std::int32_t> shape) { return rm(t.data, t.dtype, shape); };
  b.token = view(base.token, {m});
  b.B0 = view(base.B0, {m, H});
  b.B1 = view(base.B1, {m, H});
  for (int p = 0; p < PASSES; ++p) {
    b.B2[p] = view(base.B2[p], {m, H});
    b.E[p] = view(base.E[p], {m, H});
  }
  b.hid = view(base.hid, {m, H});
  b.part = view(base.part, {m, H});
  b.y = view(base.y, {m, H});
  b.y2 = view(base.y2, {m, H});
  b.xin = view(base.xin, {3, m, H});
  b.mixf = view(base.mixf, {3, m, H});
  b.msgs = view(base.msgs, {4, m, H});
  b.xq8 = view(base.xq8, {m * (H / 32) * 36});
  b.actq8 = view(base.actq8, {m * TOP_K * (INTER / 32) * 36});
  b.ydown = view(base.ydown, {64 * 8 * H});
  b.xm = view(base.xm, {1, m, H});
  b.mixm = view(base.mixm, {1, m, H});
  b.proj_sliding = view(base.proj_sliding, {m, PROJ_ROWS_SLIDING});
  b.proj_full = view(base.proj_full, {m, PROJ_ROWS_FULL});
  b.attn_out = view(base.attn_out, {m, HEADS * HEAD_DIM});
  b.idx = view(base.idx, {m, TOP_K});
  b.wts = view(base.wts, {m, TOP_K});
  b.act = view(base.act, {m, TOP_K, INTER});
  b.xf = view(base.xf, {1, m, H});
  b.logits = view(base.logits, {m, UNPADDED_VOCAB});
  b.taps = view(base.taps, {m, NUM_TAPS, H});
  b.hist_attn = view(base.hist_attn, {NUM_VISITS, m, H});
  b.hist_mlp = view(base.hist_mlp, {NUM_VISITS, m, H});
  b.hist_k = view(base.hist_k, {NUM_VISITS, m, KV_DIM});
  b.hist_v = view(base.hist_v, {NUM_VISITS, m, KV_DIM});
  return b;
}

std::vector<const float*> Buffers::blocks(int l, int p) const {
  auto f = [](const Tensor& t) { return static_cast<const float*>(t.data); };
  if (l < 1) return {};
  if (l < 7) return {f(B0)};
  if (l < 13) return {f(B0), f(B1)};
  if (l < 19) return {f(B0), f(B1), f(B2[l < LOOP_END ? p : 2])};
  return {f(B0), f(B1), f(B2[2]), f(E[2])};
}

}  // namespace ingine::model
