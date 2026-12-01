// Inkling-2's vision tower on the GPU (transformers Inkling2VisionModel): RGB pixels of one image -> one
// 2304-wide embedding row per image token, the rows that replace the embeddings of the image's placeholder
// tokens in the language model's input.
//
// The tower's weights (model.visual.*, 636 MB of BF16 in the checkpoint) stay resident. Matrix products
// take BF16 operands with FP32 accumulation (cuBLASLt, tensor cores); the residual stream, LayerNorm,
// softmax and GELU are FP32, so the result is closer to FP32 arithmetic than transformers' BF16 model.
// Attention is one GEMM pair per head over chunks of queries, the scores of a chunk held in FP32.
#pragma once

#include "core/arena.h"
#include "core/vmm.h"
#include "kernels/prefill/prefill.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace ingine::model {

inline constexpr int VISION_LAYERS = 23;
inline constexpr int VISION_OUT = 2304;  // the language model's hidden size

struct VisionLayer {
  const float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;  // [1024]
  const float *ls1 = nullptr, *ls2 = nullptr;                                          // layer scale [1024]
  const __nv_bfloat16* wqkv = nullptr;  // [3072, 1024]: q, k and v projections stacked
  const float* bqkv = nullptr;          // [3072]
  const __nv_bfloat16* wo = nullptr;    // [1024, 1024]
  const float* bo = nullptr;
  const __nv_bfloat16* fc = nullptr;    // [4096, 1024]
  const float* bfc = nullptr;           // [4096]
  const __nv_bfloat16* proj = nullptr;  // [1024, 4096]
  const float* bproj = nullptr;
};

struct VisionWeights {
  std::vector<DeviceBuffer> storage;
  const __nv_bfloat16* patch_w = nullptr;   // [1024, 1200]
  const float* pos = nullptr;               // [32 * 32, 1024]
  const float* cls = nullptr;               // [1024]: class embedding + class position embedding
  const float *ln_pre_w = nullptr, *ln_pre_b = nullptr;
  std::array<VisionLayer, VISION_LAYERS> layers{};
  const __nv_bfloat16* proj_in = nullptr;   // [4096, 4096]
  const __nv_bfloat16* proj_out = nullptr;  // [2304, 4096]
  const float* inv_freq = nullptr;          // [16] rotary frequencies
  std::size_t bytes = 0;                    // device memory held
  // On-demand towers (VisionEncoder(.., on_demand)): every tensor lives in one VMM range with a stable address,
  // so the pointers above stay valid while its pages are unmapped and the weights wait in pinned host RAM.
  GrowableBuffer arena;
  std::size_t arena_used = 0;
};

// Reads model.visual.* from the checkpoint in model_dir; returns once the weights are on the device.
VisionWeights load_vision_weights(const std::filesystem::path& model_dir, cudaStream_t stream, bool arena = false);

class VisionEncoder {
 public:
  // on_demand: the weights stay in pinned host RAM and are mapped into VRAM only around encode() calls
  // (acquire_weights / release_weights), freeing ~0.6 GB of VRAM for experts between images.
  VisionEncoder(const std::filesystem::path& model_dir, cudaStream_t stream, bool on_demand = false);

  bool on_demand() const { return on_demand_; }
  bool weights_resident() const { return !on_demand_ || resident_; }
  // VRAM the weights need when not resident (0 when they are).
  std::size_t acquire_bytes() const { return weights_resident() ? 0 : weights_.arena_used; }
  // Maps the weights and copies them in (stream-ordered; the stream is idle when it returns). No-op if resident.
  void acquire_weights();
  // Unmaps them (synchronises the stream first). No-op unless on demand and resident.
  void release_weights();

  // Embeddings of the image rgb u8 [height, width, 3] (host): bf16 [padded_tokens(N), 2304] on the device,
  // rows [0, N) for its N = ceil(height / 40) * ceil(width / 40) tokens in raster order (the rest is
  // padding). Returns once they are computed. Working memory (workspace_bytes) is held only during the call.
  DeviceBuffer encode(const std::uint8_t* rgb, int height, int width);

  [[nodiscard]] static int padded_tokens(int tokens) { return (tokens + 15) / 16 * 16; }
  [[nodiscard]] std::size_t workspace_bytes(int height, int width) const;
  [[nodiscard]] std::size_t weight_bytes() const { return weights_.bytes; }

  // Device memory for the attention scores and probabilities of one chunk of queries (default 256 MiB):
  // the queries per GEMM are what fits, at least 64.
  void set_score_bytes(std::size_t bytes) { score_bytes_ = bytes; }

  // Tests: called with -1 after the embeddings (before ln_pre) and with i after encoder layer i; h is the
  // residual stream f32 [tokens, 1024] on the device, complete once the stream is synchronised.
  std::function<void(int stage, const float* h, int tokens)> observer;

 private:
  cudaStream_t stream_;
  VisionWeights weights_;
  bool on_demand_ = false, resident_ = true;
  std::unique_ptr<PinnedHostBuffer> host_copy_;
  kernels::prefill::Gemm gemm_;
  std::size_t score_bytes_ = std::size_t(256) << 20;
};

}  // namespace ingine::model
