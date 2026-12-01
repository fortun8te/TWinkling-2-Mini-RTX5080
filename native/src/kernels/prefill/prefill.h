// Prefill kernels (new for ingine): the pieces of model.Model.prefill for a chunk of T tokens that the decode
// kernels do not cover. Launchers are raw-pointer, run on `stream`, never allocate or synchronise. Shapes are
// row-major (Python order). H = 2304; positions of chunk row t are pos0 + t.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ingine::kernels::prefill {

inline constexpr int kHidden = 2304;
inline constexpr int kHeads = 24, kKvHeads = 8, kHeadDim = 128, kRel = 16, kRelExtent = 1024;
inline constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
inline constexpr int kInter = 1152, kExperts = 128, kTopK = 8;
inline constexpr int kAttnKeyTile = 64;    // keys per attention tile (tile bounds granularity)
inline constexpr int kAttnMaxTiles = 80;   // 1,024 ring rows plus up to 4,096 prompt rows

// ------------------------------------------------------------------------------------------------- GEMM

// cuBLASLt BF16 GEMM: C[M, N] (row-major, ldc) = A[M, K] (bf16, lda) . B[N, K]^T (bf16, ldb), FP32 accumulation
// and FP32 split-K reductions; C is bf16 (rounded once) or fp32.
class Gemm {
 public:
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;
  void run(const __nv_bfloat16* A, int lda, const __nv_bfloat16* B, int ldb, void* C, int ldc, bool c_fp32, int M,
           int N, int K, cudaStream_t stream);

 private:
  struct Impl;
  Impl* impl_;
};

// Blackwell SM120a block-scaled FP8 dense GEMM (mxf8f6f4.block_scale.scale_vec::1X.m16n8k32).
// quantize_mxfp8 quantizes BF16 [rows, k] -> E4M3 values [rows, k] + UE8M0 scales [rows, k/32].
void quantize_mxfp8(const __nv_bfloat16* x, int rows, int k, uint8_t* values, uint8_t* scales, cudaStream_t stream);

struct Fp8GemmProduct {
  const void* w = nullptr;        // E4M3 [n, k]
  const float* w_scale = nullptr; // FP32 [n]
  const uint8_t* x = nullptr;     // E4M3 [m, k]
  const uint8_t* x_scale = nullptr; // UE8M0 [m, k/32]
  __nv_bfloat16* out = nullptr;   // BF16 [m, out_ld]
  int n = 0;
  int out_ld = 0;
};
void gemm_fp8_batch(const Fp8GemmProduct* products, int count, int m, int k, cudaStream_t stream);

// ------------------------------------------------------------------------------------------- attention

// Keys/values of one sliding visit for the chunk: rows [0, 1024) are the ring before the chunk, rotated so
// row i holds slot (pos0 + i) % 1024 (position order for a filled ring), rows [1024, 1024 + T) the chunk.
// ring_gather fills rows [0, 1024) and the positions of every row (kpos int32 [kpos_rows], -1 = empty, padding
// rows -1); attn_prep writes the chunk rows.
void ring_gather(const __nv_bfloat16* k_ring, const __nv_bfloat16* v_ring, const int64_t* ring_pos, int pos0, int T,
                 __nv_bfloat16* k_rows, __nv_bfloat16* v_rows, int* kpos, int kpos_rows, cudaStream_t stream);
void ring_gather(const void* k_ring, const void* v_ring, const int64_t* ring_pos, int pos0, int T, void* k_rows,
                 void* v_rows, int* kpos, int kpos_rows, bool fp8, cudaStream_t stream);

// model.prefill's ring update: the last min(T, 1024) chunk rows (rows 1024.. of k_rows/v_rows) into their slots
// (pos % 1024), ring_pos = pos.
void ring_update(const __nv_bfloat16* k_rows, const __nv_bfloat16* v_rows, int pos0, int T, __nv_bfloat16* k_ring,
                 __nv_bfloat16* v_ring, int64_t* ring_pos, cudaStream_t stream);
void ring_update(const void* k_rows, const void* v_rows, int pos0, int T, void* k_ring, void* v_ring,
                 int64_t* ring_pos, bool fp8, cudaStream_t stream);

// Per key tile of kAttnKeyTile rows: int4 {min valid position, max valid position, all rows valid, any valid}.
void key_tile_bounds(const int* kpos, int L, int4* bounds, cudaStream_t stream);

struct AttnPrepParams {
  const __nv_bfloat16* proj = nullptr;  // [T, ld] BF16-rounded projections in SEG order (fast.proj_layout)
  int ld = 0;
  int T = 0, pos0 = 0;
  bool full = false;
  const float* q_scale = nullptr;  // [24, 128]
  const float* r_scale = nullptr;  // [24, 16]
  const float* k_w = nullptr;      // full: k_static [4, 1024] by lag; sliding: k_conv [1024, 4] conv1d order
  const float* v_w = nullptr;
  const float* conv_k = nullptr;   // [3, 1024] previous conv inputs (read only; see conv_state_update)
  const float* conv_v = nullptr;
  __nv_bfloat16* q = nullptr;      // out [T, 24, 128]
  __nv_bfloat16* rel = nullptr;    // out [T, 24, 16]
  void* k_out = nullptr;           // out [T, 8, 128] rows: bf16, or fp8 e4m3 (out_fp8: full caches with kv_fp8)
  void* v_out = nullptr;
  bool out_fp8 = false;
  bool out_v4 = false;
  bool out_k4 = false;
};
// model._qkv per token: q (scale, clip, tau, BF16), rel (scale, clip, tau, BF16), keys/values through the
// static (sliding) or dynamic (full) conv, BF16, key clip / value RMS norm, stored at the cache precision.
void attn_prep(const AttnPrepParams& p, cudaStream_t stream);

// rel_logits[t, h, d] = bf16(sum_j rel[t, h, j] * bf16(rel_proj[j, d])), rel bf16 [T, 24, 16], rel_proj fp32
// [16, 1024], out bf16 [T, 24, 1024].
void rel_logits(const __nv_bfloat16* rel, const float* rel_proj, int T, __nv_bfloat16* out, cudaStream_t stream);
// Transpose + BF16-round rel_proj fp32 [16, 1024] -> rel_proj_t bf16 [1024, 16] (once per layer for inline bias).
void transpose_rel_proj(const float* rel_proj, __nv_bfloat16* rel_proj_t, cudaStream_t stream);

struct AttnParams {
  const __nv_bfloat16* q = nullptr;  // [T, 24, 128]
  const void* k = nullptr;           // key rows [L, 8, 128]: bf16, or fp8 e4m3 (kv_fp8)
  const void* v = nullptr;
  bool kv_fp8 = false;
  bool kv_v4 = false;
  bool kv_k4 = false;
  const int* kpos = nullptr;         // positions of the L keys (padded to tiles with -1), or null: key j at j
  const int4* bounds = nullptr;      // key_tile_bounds of kpos (with kpos)
  int L = 0;
  int T = 0, pos0 = 0;
  int window = 0;                    // 0: causal; else keys with 0 <= qpos - kpos < window
  const __nv_bfloat16* rel = nullptr;         // materialized rel_logits [T, 24, 1024] (legacy / unit tests)
  const __nv_bfloat16* rel16 = nullptr;       // [T, 24, 16] for inline relative bias (Mia 0034)
  const __nv_bfloat16* rel_proj_t = nullptr;  // [1024, 16] BF16 transposed rel_proj (with rel16)
  const __nv_bfloat16* proj = nullptr;        // [T, ld]: gate (sigmoid input) and sink logits in SEG order
  int ld = 0;
  __nv_bfloat16* out = nullptr;        // [T, 3072] = bf16(bf16(attention * sigmoid(lse - sink)) * sigmoid(gate))
};
// flex.attend + the output gate of model._visit: scores (q.k)/sqrt(128) + rel bias (distance < 1024), masked,
// softmax with the per-head sink folded in through the log-sum-exp. Q.K in BF16 MMA with FP32 accumulation
// (exact products), probabilities in FP16 (scaled by 2^15) times FP16 values (exact for BF16/E4M3 values in
// range), FP32 accumulation; FP32 softmax statistics.
void attention(const AttnParams& p, cudaStream_t stream);

// ----------------------------------------------------------------------------------------- convolutions

// model.static_conv on BF16-valued inputs: out[t, c] = (sum_j w[c, j] * ext[t + j] + x[t, c]) / sqrt(5),
// ext = [state (3 rows), x]; x bf16 [T, ld], w fp32 [C, 4], state fp32 [3, C], out fp32 [T, C].
void static_conv(const __nv_bfloat16* x, int ld, int T, int C, const float* w, const float* state, float* out,
                 cudaStream_t stream);

// state <- the last three rows of [state, x] (x bf16 [T, ld], C channels). Run after every reader of state.
void conv_state_update(float* state, const __nv_bfloat16* x, int ld, int T, int C, cudaStream_t stream);

// ---------------------------------------------------------------------------------------- message gates

// gin[g, t] = bf16([rms_norm(h[g, t]), rms_norm(msg[g, t])]) (bf16 [G, T, 2H]); h_g / msg_g fp32 [T, H].
struct GateRows {
  const float* h[3] = {};
  const float* msg[3] = {};
};
void gate_inputs(const GateRows& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream);
// Fused gate_inputs + down_proj GEMM: out [G, T, 64] = bf16(norm(h[g]), norm(msg[g])) * down[g]^T.
void gate_down_fused(const GateRows& rows, int G, int T, const __nv_bfloat16* down, __nv_bfloat16* out,
                     cudaStream_t stream);

// out[t] = bf16(rms_norm((1 - tanh(f)) * h + tanh(g) * msg) * norm_w); f, g fp32 [T, H] (the forget / gain
// products of the BF16 down projection).
void gate_apply(const float* h, const float* msg, const float* f, const float* g, const float* norm_w, int T,
                __nv_bfloat16* out, cudaStream_t stream);

// Loop message mix without materializing the 4 FP32 [T, H] message planes (Mia 0035): computes
// partial_out = base + ablate(write) (when partial_out != nullptr), then for 4 message queries over the two
// sources (s0 = block0, s1 = base + ablate(write)), outputs scaled mix coefficients coef[q, t] = {c0, c1}
// (so msg[q, t, c] = c0 * s0[t, c] + c1 * s1[t, c]) and msg_inv[q, t] = 1/rms(msg[q, t]).
struct MsgMixParams {
  const float* s0 = nullptr;       // B2_[p - 1] fp32 [T, H]
  const float* base = nullptr;     // part_ (i==0) or E_[p - 1] (i>0), fp32 [T, H]
  const float* write = nullptr;    // y2_ (i==0) or nullptr (i>0), fp32 [T, H]
  const float* abl_r = nullptr;    // optional ablation direction [H]
  const float* abl_d = nullptr;    // optional ablation detector [H]
  const float* abl_w = nullptr;    // optional ablation params [4]
  float* partial_out = nullptr;    // E_[p - 1] (i==0) or nullptr (i>0)
  const float* queries = nullptr;  // message_queries[i] fp32 [4, H]
  float2* coef_out = nullptr;      // [4, T] scaled mix weights {p0 * rinv0, p1 * rinv1}
  float* inv_out = nullptr;        // [4, T] 1/rms(msg[q, t])
  int T = 0;
};
void msg_mix_coef(const MsgMixParams& p, cudaStream_t stream);

// Fused rank-64 tensor-core loop gate with reconstructed messages (Mia 0037 + 0048): replaces gate_inputs /
// gate_down_fused + forget/gain GEMMs + gate_apply in a single CTA per (gate, 16 rows) with uncapped registers.
struct GateTcParams {
  const float* h[3] = {};                 // per-gate state fp32 [T, H]
  const float* s0 = nullptr;              // B2_[p - 1] fp32 [T, H]
  const float* s1 = nullptr;              // E_[p - 1] fp32 [T, H]
  const float2* msg_coef = nullptr;       // [4, T] from msg_mix_coef
  const float* msg_inv = nullptr;         // [4, T] from msg_mix_coef
  int msg_slot_base = 0;                  // 0 for attn Q/K/V (G=3), 3 for MLP (G=1)
  const __nv_bfloat16* down = nullptr;    // [G, 64, 2*H]
  const __nv_bfloat16* forget16 = nullptr;// [G, H, 64]
  const __nv_bfloat16* gain16 = nullptr;  // [G, H, 64]
  const float* norm_w = nullptr;          // [G, H] fp32
  __nv_bfloat16* out = nullptr;           // [G, T, H]
  int G = 0;
  int T = 0;
};
void gate_tc(const GateTcParams& p, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------- MoE

struct MoeWork {
  int* counts = nullptr;      // [128] (zeroed by moe_topk's caller)
  int* tiles_n = nullptr;     // [1]
  int4* tiles = nullptr;      // [moe_max_tiles(T)] {expert, first pair, pairs, 0}
  int* pair_token = nullptr;  // [T * 8] token of each expert-sorted pair
  int* pair_dst = nullptr;    // [T * 8] t * 8 + slot of each expert-sorted pair
};
// (token, expert) pairs per grouped-GEMM tile: 32 for small chunks (few pairs per expert: deeper weight
// prefetch), 128 otherwise. INGINE_MOE_TILE_ROWS (32 or 128) overrides it (benchmarks).
int moe_tile_rows(int T);
inline int moe_max_tiles(int T) { return (T * kTopK + moe_tile_rows(T) - 1) / moe_tile_rows(T) + kExperts; }
// tile-list capacity for every chunk size up to max_T
int moe_tiles_capacity(int max_T);

// Router selection on FP32 logits [T, 128] (x . router^T): s = sigmoid, top-8 of s + bias (descending),
// wts = 8 s / (sum s + 1e-20); counts[e] += hits.
void moe_topk(const float* logits, const float* bias, int T, int* idx, float* wts, int* counts, cudaStream_t stream);
// Expert-sorted pair lists and moe_tile_rows(T)-pair tiles from idx and counts.
void moe_route(const int* idx, int T, const MoeWork& w, cudaStream_t stream);

struct MoeExperts {
  int fmt = 0;  // 0 NVFP4, 1 MXFP8 (weights.py layouts)
  const void* w13 = nullptr;
  const void* w13_scale = nullptr;
  const float* w13_factor = nullptr;
  const void* w2 = nullptr;
  const void* w2_scale = nullptr;
  const float* w2_factor = nullptr;
  // RTX 5080 port: experts stage_first .. stage_first + stage_n - 1 are read from VRAM copies (staged from host
  // memory for this visit), expert stage_first + j at index j of the stage_* arrays (same layouts).
  int stage_first = 0, stage_n = 0;
  const void *stage_w13 = nullptr, *stage_w13_scale = nullptr, *stage_w2 = nullptr, *stage_w2_scale = nullptr;
  int w13_scale_base = -1, w2_scale_base = -1;  // >= 0: 6-bit packed NVFP4 E4M3 scales with this base code
};
inline constexpr float kFusedActOuter = 1.f / 16.f;
// Scratch for SM120a NVFP4 W4A4 activation quantization (Four-Over-Six).
struct MoeQuantScratch {
  uint8_t* xq = nullptr;         // [rows, K/2] E2M1 packed
  uint8_t* xscale = nullptr;     // [rows, K/16] E4M3 block scales
  float* xouter = nullptr;       // [rows] FP32 outer scales (null when xouter_const > 0)
  float xouter_const = 0.f;      // constant outer scale when prequantized
  bool prequantized = false;     // input already quantized in xq/xscale
  uint8_t* out_xq = nullptr;     // optional fused output codes [T * 8, kInter / 2] for moe_gate_up
  uint8_t* out_xscale = nullptr; // optional fused output scales [T * 8, kInter / 16] for moe_gate_up
};
bool moe_fused_actq_active(int fmt, int T);
// act[pair] = bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25)), g/u = bf16(W13_e . x[token]) (experts decoded
// exactly as model.decode_experts, or native SM120a NVFP4 W4A4 when qscratch != nullptr).
void moe_gate_up(const MoeExperts& e, const __nv_bfloat16* x, int T, const MoeWork& w, __nv_bfloat16* act,
                 cudaStream_t stream, const MoeQuantScratch* qscratch = nullptr);
// down[t * 8 + slot] = bf16(W2_e . act[pair]), bf16 [T * 8, H].
void moe_down(const MoeExperts& e, const __nv_bfloat16* act, int T, const MoeWork& w, __nv_bfloat16* down,
              cudaStream_t stream, const MoeQuantScratch* qscratch = nullptr);
// out[t] = bf16(sum over slots in order of down[t, slot] * wts[t, slot]), bf16 [T, H].
void moe_combine(const __nv_bfloat16* down, const float* wts, int T, __nv_bfloat16* out, cudaStream_t stream);
// RTX 5080 port (expert calibration): stats fp32 [128, 3] += per expert {pairs, sum of weights, sum of
// weight * ||expert output||_2} over the T * 8 pairs (REAP saliency).
void moe_stats(const int* idx, const float* wts, const __nv_bfloat16* down, int T, float* stats, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ misc

// int32 -> int64 token ids; a negative id (an image token, whose embedding row put_rows replaces) becomes
// `negative_as`, so the embedding lookup stays inside its table.
void widen_ids(const int32_t* in, int T, int64_t* out, int32_t negative_as, cudaStream_t stream);
// dst[r] = float(src[r]) for `count` rows of H: precomputed embedding rows (image tokens) over the rows of
// the embedding block. src bf16 [count, H], dst f32 [count, H].
void put_rows(const __nv_bfloat16* src, int count, float* dst, cudaStream_t stream);
// out[t * out_stride] = bf16(x[t]) per row, x fp32 [T, H] (DSpark taps).
void store_tap(const float* x, int T, __nv_bfloat16* out, int64_t out_stride, cudaStream_t stream);
// model.logits for one row: out[v] = 30 tanh(bf16(w_v . x) / 30), w bf16 [V, H] or FP8 rows dequantized
// as weights.dequant (bf16(fp8 * scale[v])); x bf16 [H].
void head_logits(const __nv_bfloat16* x, const void* w, const float* scale, int V, float* out, cudaStream_t stream);

}  // namespace ingine::kernels::prefill
