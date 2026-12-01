// Native prompt processing: model.Model.prefill for one chunk, without PyTorch.
#pragma once

#include "core/arena.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace ingine::kernels::prefill {
class Gemm;
}

namespace ingine::model {

// Processes prompt tokens [T] (device int32) at positions pos0..pos0+T-1 on top of `state` (exactly
// model.Model.prefill for one chunk): writes caches/conv state, sets state.length = pos0 + T, returns the last
// token's logits (device fp32 [UNPADDED_VOCAB], softcapped like the head) and, if taps != nullptr, every row's
// DSpark taps (bf16 [T, 4, H], model.TAP_VISITS + final normed hidden).
//
// The visit sequence is fast.FastDecoder.decode's (the same block-state wiring and mix / message-gate kernels)
// with T rows; projections are cuBLASLt BF16 GEMMs over the dequantized weight rows (weights.dequant), the
// attention a flash-attention prefill kernel, the MoE grouped GEMMs over the experts decoded on the fly.
// Stream-ordered on `stream`; run() only synchronises for its first use of a block-pointer table.
// Embedding rows computed elsewhere (image tokens from the vision tower) for rows [row, row + count) of a
// chunk: src bf16 [count, HIDDEN] on the device replaces the token embeddings of those rows (which the model
// feeds in as they are: no embedding norm).
struct EmbedRows {
  int row = 0, count = 0;
  const __nv_bfloat16* src = nullptr;
};

class Prefiller {
 public:
  // stage_mib (RTX 5080 port): VRAM for copies of a visit's host-resident experts (RuntimeOptions::expert_plan)
  // during every chunk; 0: the GEMMs read host memory over PCIe.
  Prefiller(const Weights& w, const Ablation& abl, int max_chunk, cudaStream_t stream, int stage_mib = 0,
            bool overlap = false);
  ~Prefiller();
  Prefiller(const Prefiller&) = delete;
  Prefiller& operator=(const Prefiller&) = delete;

  // Tokens with a negative id must be covered by `rows` (their embedding is the image placeholder's otherwise).
  void run(State& state, const std::int32_t* tokens, int T, int pos0, float* logits, Tensor* taps,
           std::span<const EmbedRows> rows = {});

  int max_chunk() const { return max_chunk_; }
  // RTX 5080 port: expert calibration. While set, every run() adds per visit and expert {pairs, sum of
  // weights, sum of weight * ||expert output||} to stats (device fp32 [48, 128, 3]). nullptr: off.
  void set_stats(float* stats) { stats_ = stats; }
  std::size_t device_bytes() const;  // scratch held by this object
  // Contiguous scratch arena (idle between Prefiller::run() calls; lent to decode for cold-expert caching).
  void* lend_arena() const { return arena_.p; }
  std::size_t lend_arena_bytes() const { return arena_.bytes; }
  // Scratch bytes reclaimed vs legacy prefill arena (inline relative bias + reconstructed loop messages + compact act).
  std::size_t reclaimed_bytes() const { return reclaimed_bytes_; }
  // Ensure the async expert-staging stream waits for `s` before writing into `stage_` on the next run().
  void sync_transfer_after_stream(cudaStream_t s);

 private:
  const float* const* block_table(const std::vector<const float*>& blocks);

  const Weights& w_;
  const Ablation& abl_;
  int max_chunk_;
  cudaStream_t stream_;
  std::unique_ptr<kernels::prefill::Gemm> gemm_;
  DeviceBuffer arena_;  // contiguous per-chunk scratch + stage_ (idle during decode)
  std::vector<DeviceBuffer> storage_;  // persistent zero-padded buffers (krows_, vrows_, kpos_, bounds_)
  std::map<std::vector<const float*>, DeviceBuffer> tables_;

  // activations (rows = max_chunk), see prefill.cpp
  float *B0_, *B1_, *B2_[PASSES], *E_[PASSES], *hid_, *part_, *y_, *y2_;
  __nv_bfloat16 *xin_, *xm_, *xf_;
  float *mixf_, *msgs_, *mixm_;
  float2* msg_coef_ = nullptr;
  float* msg_inv_ = nullptr;
  __nv_bfloat16 *proj_, *q_, *rel16_, *rel_, *krows_, *vrows_, *attn_out_, *wo_out_;
  __nv_bfloat16* rel_proj_t_ = nullptr;  // [LAYERS, REL_EXTENT, D_REL] persistent BF16 transposed rel_proj
  int* kpos_;
  int4* bounds_;
  __nv_bfloat16 *gin_, *g16_;
  float *fpre_, *gpre_;
  float *router_logits_, *wts_;
  int* idx_;
  int *counts_, *tiles_n_, *pair_token_, *pair_dst_;
  int4* tiles_;
  __nv_bfloat16 *act_, *down_, *moe_sum_;
  __nv_bfloat16* wscratch_;  // dequantized FP8 rows of wproj / wo (BF16 fallback only)
  bool fp8_dense_ = false;
  bool inline_rel_ = true;
  bool loop_tc_ = true;
  std::size_t reclaimed_bytes_ = 0;
  uint8_t* qbuf_ = nullptr;  // shared scratch for MXFP8 dense + NVFP4 MoE activation quantization
  std::size_t qbuf_bytes_ = 0;
  std::int64_t* ids_;
  int kpos_rows_;
  float* stats_ = nullptr;
  void* stage_ptr_ = nullptr;
  std::size_t stage_bytes_ = 0;
  DeviceBuffer gguf_nv_;  // GGUF expert mode: one layer's experts transcoded to NVFP4 per visit
  int stage_slots_ = 1;
  struct ExpertTransfer;
  std::unique_ptr<ExpertTransfer> transfer_;
};

}  // namespace ingine::model
