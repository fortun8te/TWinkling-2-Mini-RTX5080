// Prefill per-row kernels: attention input post-processing (model._qkv), relative logits, the short
// convolutions over time, message-gate pieces, taps, and the last row's logits. Arithmetic follows the PyTorch
// reference operation by operation (separately rounded products/sums where torch runs separate kernels;
// divisions by Python scalars as multiplications by the FP32 reciprocal, as torch does).
#include "kernels/common/value4.cuh"
#include "kernels/prefill/common.cuh"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ingine::kernels::prefill {
namespace {

constexpr int H = kHidden;
constexpr float kEps = 1e-6f;
constexpr int OFF_Q = 0, OFF_REL = 6144, OFF_SINK = 6528, OFF_K = 6552, OFF_V = 7576,
              OFF_KDYN = 8600, OFF_VDYN = 8632;
static_assert(OFF_V + kKvDim == OFF_KDYN && OFF_SINK + kHeads == OFF_K);

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// model.l2_clip factor: (threshold * reciprocal(norm + 1e-6)).clamp(max=1) (torch scalar / tensor).
__device__ __forceinline__ float clip_factor(float sumsq, float threshold) {
  return fminf((1.f / (sqrtf(sumsq) + kEps)) * threshold, 1.f);
}

__device__ __forceinline__ void load_bf16x4(const uint16_t* p, float (&f)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  f[0] = bf_lo(u.x), f[1] = bf_hi(u.x), f[2] = bf_lo(u.y), f[3] = bf_hi(u.y);
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, const float (&f)[4]) {
  *reinterpret_cast<uint2*>(p) = make_uint2(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]));
}

// ---- attn_prep: one CTA (8 warps) per token

__global__ void __launch_bounds__(256) attn_prep_kernel(const AttnPrepParams p) {
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint16_t* row = reinterpret_cast<const uint16_t*>(p.proj) + size_t(t) * p.ld;
  const int pos = p.pos0 + t;
  // model.log_scale: 1 + 0.1 * log(clamp((p + 1) / 8192, min=1))
  const float tau = 1.f + 0.1f * logf(fmaxf(float(pos + 1) * (1.f / 8192.f), 1.f));
  const float qk_clip = 22.627416997969522f, rel_clip = 8.f;

  // q: heads warp, warp + 8, warp + 16; 4 dims per lane
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int h = warp + 8 * i, d = lane * 4;
    float x[4];
    load_bf16x4(row + OFF_Q + h * kHeadDim + d, x);
    const float4 sc = *reinterpret_cast<const float4*>(p.q_scale + h * kHeadDim + d);
    x[0] *= sc.x, x[1] *= sc.y, x[2] *= sc.z, x[3] *= sc.w;
    const float f = clip_factor(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), qk_clip);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[j] = round_bf16(x[j] * f);
      if (p.full) x[j] = round_bf16(x[j] * tau);
    }
    store_bf16x4(reinterpret_cast<uint16_t*>(p.q) + (size_t(t) * kHeads + h) * kHeadDim + d, x);
  }
  // rel: heads warp, warp + 8, warp + 16; lanes 0-15 one dim each (16-31 duplicate)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int h = warp + 8 * i, j = lane & 15;
    float x = bf2f(row[OFF_REL + h * kRel + j]) * p.r_scale[h * kRel + j];
    float ss = x * x;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    x = round_bf16(x * clip_factor(ss, rel_clip));
    if (p.full) x = round_bf16(x * tau);
    if (lane < 16) reinterpret_cast<uint16_t*>(p.rel)[(size_t(t) * kHeads + h) * kRel + j] = f2bf_bits(x);
  }
  // keys / values of KV head `warp`, 4 channels per lane
  const int c = warp * kHeadDim + lane * 4;
#pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const int off = kv == 0 ? OFF_K : OFF_V;
    const float* state = kv == 0 ? p.conv_k : p.conv_v;
    const float* wt = kv == 0 ? p.k_w : p.v_w;
    // ext[j] = conv input at t - 3 + j (BF16-rounded projections; the state before the chunk)
    float ext[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int src = t - 3 + j;
      if (src >= 0) {
        load_bf16x4(reinterpret_cast<const uint16_t*>(p.proj) + size_t(src) * p.ld + off + c, ext[j]);
      } else {
        const float4 s4 = *reinterpret_cast<const float4*>(state + (3 + src) * kKvDim + c);
        ext[j][0] = s4.x, ext[j][1] = s4.y, ext[j][2] = s4.z, ext[j][3] = s4.w;
      }
    }
    float y[4];
    if (p.full) {  // model.dynamic_conv: w = static_w[lag] + dyn[t, head, lag]; (sum + x) / 3
      const int dyn_off = kv == 0 ? OFF_KDYN : OFF_VDYN;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int lag = 0; lag < 4; ++lag) {
        const float dyn = bf2f(row[dyn_off + warp * 4 + lag]);
        const float4 sw = *reinterpret_cast<const float4*>(wt + lag * kKvDim + c);
        const float swv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
        for (int q = 0; q < 4; ++q)
          acc[q] = __fadd_rn(acc[q], __fmul_rn(__fadd_rn(swv[q], dyn), ext[3 - lag][q]));
      }
      const float inv = 1.f / 3.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(__fmul_rn(__fadd_rn(acc[q], ext[3][q]), inv));
    } else {  // model.static_conv: weight [C, 4] conv1d order, (sum + x) / sqrt(5)
      const float inv = 1.f / 2.2360679774997896f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 w4 = *reinterpret_cast<const float4*>(wt + size_t(c + q) * 4);
        float acc = __fmul_rn(w4.x, ext[0][q]);
        acc = __fadd_rn(acc, __fmul_rn(w4.y, ext[1][q]));
        acc = __fadd_rn(acc, __fmul_rn(w4.z, ext[2][q]));
        acc = __fadd_rn(acc, __fmul_rn(w4.w, ext[3][q]));
        y[q] = round_bf16(__fmul_rn(__fadd_rn(acc, ext[3][q]), inv));
      }
    }
    const float ss = warp_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
    if (kv == 0) {  // keys: l2_clip(QK_CLIP), BF16
      const float f = clip_factor(ss, qk_clip);
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * f);
    } else {  // values: rms_norm without weight, BF16
      const float r = rsqrtf(ss * (1.f / kHeadDim) + kEps);
#pragma unroll
      for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * r);
    }
    void* dst = kv == 0 ? p.k_out : p.v_out;
    if ((p.out_v4 && kv == 1) || (p.out_k4 && kv == 0)) {
      value4::store(value4::head(static_cast<char*>(dst), size_t(t) * kKvHeads + warp), lane, y);
    } else if (p.out_fp8) {  // State.full_store: saturate to +-448, E4M3 round to nearest even
      const uint32_t b = uint32_t(f2e4m3(y[0])) | (uint32_t(f2e4m3(y[1])) << 8) | (uint32_t(f2e4m3(y[2])) << 16) |
                         (uint32_t(f2e4m3(y[3])) << 24);
      *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(dst) + size_t(t) * kKvDim + c) = b;
    } else {
      store_bf16x4(static_cast<uint16_t*>(dst) + size_t(t) * kKvDim + c, y);
    }
  }
}

// ---- rel_logits: 1024 distances x 4 per thread, rel_proj columns in registers; a CTA covers 8 heads of `tpb`
// consecutive tokens (grid: token groups x 3 head groups, enough CTAs for small chunks)

__global__ void __launch_bounds__(256) rel_logits_kernel(const uint16_t* __restrict__ rel,
                                                         const float* __restrict__ rel_proj, int T, int tpb,
                                                         uint16_t* __restrict__ out) {
  const int d = threadIdx.x * 4;
  float rp[kRel][4];
#pragma unroll
  for (int j = 0; j < kRel; ++j) {
    const float4 v = *reinterpret_cast<const float4*>(rel_proj + j * kRelExtent + d);
    rp[j][0] = round_bf16(v.x), rp[j][1] = round_bf16(v.y), rp[j][2] = round_bf16(v.z), rp[j][3] = round_bf16(v.w);
  }
  const int t1 = min(T, (blockIdx.x + 1) * tpb);
  for (int t = blockIdx.x * tpb; t < t1; ++t) {
    for (int h = blockIdx.y * 8; h < blockIdx.y * 8 + 8; ++h) {
      const uint16_t* r = rel + (size_t(t) * kHeads + h) * kRel;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < kRel; ++j) {
        const float x = bf2f(__ldg(r + j));
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[q] = fmaf(x, rp[j][q], acc[q]);
      }
      store_bf16x4(out + (size_t(t) * kHeads + h) * kRelExtent + d, acc);
    }
  }
}

__global__ void __launch_bounds__(256)
    transpose_rel_proj_kernel(const float* __restrict__ rel_proj, uint16_t* __restrict__ rel_proj_t) {
  const int d = blockIdx.x * 16 + (threadIdx.x >> 4);
  const int j = threadIdx.x & 15;
  rel_proj_t[d * kRel + j] = f2bf_bits(rel_proj[j * kRelExtent + d]);
}

// ---- static conv over time: thread = channel, CONV_ROWS consecutive rows

constexpr int CONV_ROWS = 16;

__global__ void static_conv_kernel(const uint16_t* __restrict__ x, int ld, int T, int C, const float* __restrict__ w,
                                   const float* __restrict__ state, float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int t0 = blockIdx.y * CONV_ROWS, t1 = min(T, t0 + CONV_ROWS);
  const float4 w4 = *reinterpret_cast<const float4*>(w + size_t(c) * 4);
  auto in = [&](int src) { return src >= 0 ? bf2f(x[size_t(src) * ld + c]) : state[(3 + src) * C + c]; };
  float e0 = in(t0 - 3), e1 = in(t0 - 2), e2 = in(t0 - 1);
  const float inv = 1.f / 2.2360679774997896f;
  for (int t = t0; t < t1; ++t) {
    const float e3 = bf2f(x[size_t(t) * ld + c]);
    float acc = __fmul_rn(w4.x, e0);
    acc = __fadd_rn(acc, __fmul_rn(w4.y, e1));
    acc = __fadd_rn(acc, __fmul_rn(w4.z, e2));
    acc = __fadd_rn(acc, __fmul_rn(w4.w, e3));
    out[size_t(t) * C + c] = __fmul_rn(__fadd_rn(acc, e3), inv);
    e0 = e1, e1 = e2, e2 = e3;
  }
}

__global__ void conv_state_kernel(float* __restrict__ state, const uint16_t* __restrict__ x, int ld, int T, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  for (int i = 0; i < 3; ++i) {  // in order: reads row T + i of the old state before row i is written
    const int src = T - 3 + i;
    state[i * C + c] = src >= 0 ? bf2f(x[size_t(src) * ld + c]) : state[(3 + src) * C + c];
  }
}

// ---- message gates (H / 4 threads per row, float4 each)

constexpr int ROW_T = H / 4;  // 576
constexpr int ROW_W = ROW_T / 32;

template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N]) {
  __shared__ float red[ROW_W][N];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = warp_sum(v[i]);
  if (lane == 0)
#pragma unroll
    for (int i = 0; i < N; ++i) red[warp][i] = v[i];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float s = 0.f;
    for (int w = 0; w < ROW_W; ++w) s += red[w][i];
    v[i] = s;
  }
}

__device__ __forceinline__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// 192 threads = 6 warps x 3 quads for 8 CTAs/SM (100% occupancy on sm_120) while preserving bit-exact
// 18-reference-warp reduction order.
constexpr int GI_T = 192;
constexpr int GI_W = GI_T / 32;
constexpr int GI_V = ROW_W / GI_W;
static_assert(GI_V * GI_W == ROW_W);

__global__ void __launch_bounds__(GI_T) gate_inputs_kernel(const __grid_constant__ GateRows rows, int T,
                                                           uint16_t* __restrict__ gin) {
  const int t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  __shared__ float red[ROW_W][2];
  float4 h[GI_V], m[GI_V];
#pragma unroll
  for (int u = 0; u < GI_V; ++u) {
    const int c = 4 * (tid + u * GI_T);
    h[u] = *reinterpret_cast<const float4*>(rows.h[g] + size_t(t) * H + c);
    m[u] = *reinterpret_cast<const float4*>(rows.msg[g] + size_t(t) * H + c);
    const float sh = warp_sum(dot4(h[u], h[u]));
    const float sm = warp_sum(dot4(m[u], m[u]));
    if (lane == 0) {
      red[warp + u * GI_W][0] = sh;
      red[warp + u * GI_W][1] = sm;
    }
  }
  __syncthreads();
  float sh = 0.f, sm = 0.f;
  if (lane == 0) {
#pragma unroll
    for (int w = 0; w < ROW_W; ++w) sh += red[w][0], sm += red[w][1];
  }
  sh = __shfl_sync(0xffffffffu, sh, 0);
  sm = __shfl_sync(0xffffffffu, sm, 0);
  const float rh = rsqrtf(sh * (1.f / H) + kEps), rm = rsqrtf(sm * (1.f / H) + kEps);
  uint16_t* o = gin + (size_t(g) * T + t) * 2 * H;
#pragma unroll
  for (int u = 0; u < GI_V; ++u) {
    const int c = 4 * (tid + u * GI_T);
    store_bf16x4(o + c, {h[u].x * rh, h[u].y * rh, h[u].z * rh, h[u].w * rh});
    store_bf16x4(o + H + c, {m[u].x * rm, m[u].y * rm, m[u].z * rm, m[u].w * rm});
  }
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

// Fused gate_inputs + down_proj GEMM: block computes 16 tokens x 64 rank cols for one gate g.
__global__ void __launch_bounds__(256)
    gate_down_fused_kernel(const GateRows rows, int T, const __nv_bfloat16* __restrict__ down,
                           uint16_t* __restrict__ out) {
  constexpr int BM = 16, BN = 64, BK = 64, NT = 256;
  __shared__ float inv_h[BM], inv_m[BM];
  __shared__ __align__(16) uint16_t sx[BM * BK];
  __shared__ __align__(16) uint16_t sw[BN * BK];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.y, t0 = blockIdx.x * BM;
  const float* hp = rows.h[g];
  const float* mp = rows.msg[g];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int r = warp + 8 * j;
    if (t0 + r < T) {
      const float4* hr = reinterpret_cast<const float4*>(hp + size_t(t0 + r) * H);
      const float4* mr = reinterpret_cast<const float4*>(mp + size_t(t0 + r) * H);
      float sh = 0.f, sm = 0.f;
      for (int c4 = lane; c4 < H / 4; c4 += 32) {
        const float4 hv = hr[c4], mv = mr[c4];
        sh += dot4(hv, hv);
        sm += dot4(mv, mv);
      }
      sh = warp_sum(sh);
      sm = warp_sum(sm);
      if (lane == 0) {
        inv_h[r] = rsqrtf(sh * (1.f / H) + kEps);
        inv_m[r] = rsqrtf(sm * (1.f / H) + kEps);
      }
    }
  }
  __syncthreads();

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const __nv_bfloat16* dg = down + size_t(g) * BN * 2 * H;
#pragma unroll 1
  for (int k0 = 0; k0 < 2 * H; k0 += BK) {
    const float* xptr = k0 < H ? hp + k0 : mp + (k0 - H);
    const float* iv = k0 < H ? inv_h : inv_m;
    if (tid < BM * (BK / 8)) {
      const int r = tid >> 3, ch = tid & 7;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (t0 + r < T) {
        const float s = iv[r];
        const float* p = xptr + size_t(t0 + r) * H + ch * 8;
        const float4 a = *reinterpret_cast<const float4*>(p);
        const float4 b = *reinterpret_cast<const float4*>(p + 4);
        v = make_uint4(pack_bf16x2(a.x * s, a.y * s), pack_bf16x2(a.z * s, a.w * s),
                       pack_bf16x2(b.x * s, b.y * s), pack_bf16x2(b.z * s, b.w * s));
      }
      *reinterpret_cast<uint4*>(sx + swz<8>(r, ch)) = v;
    }
    const __nv_bfloat16* wp = dg + k0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int id = tid + i * NT, r = id >> 3, ch = id & 7;
      cp_async16(sw + swz<8>(r, ch), wp + size_t(r) * 2 * H + ch * 8);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      unsigned a[4], b0, b1;
      ldmatrix_x4(a[0], a[1], a[2], a[3], smem_addr(sx + swz<8>(lane & 15, kk * 2 + (lane >> 4))));
      ldmatrix_x2(b0, b1, smem_addr(sw + swz<8>(warp * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1))));
      mma_bf16(acc, a, b0, b1);
    }
    __syncthreads();
  }

  const int row0 = lane >> 2, row1 = row0 + 8, col = warp * 8 + (lane & 3) * 2;
  uint16_t* dst = out + (size_t(g) * T + t0) * BN + col;
  if (t0 + row0 < T) *reinterpret_cast<uint32_t*>(dst + size_t(row0) * BN) = pack_bf16x2(acc[0], acc[1]);
  if (t0 + row1 < T) *reinterpret_cast<uint32_t*>(dst + size_t(row1) * BN) = pack_bf16x2(acc[2], acc[3]);
}

__global__ void __launch_bounds__(ROW_T) gate_apply_kernel(const float* __restrict__ h, const float* __restrict__ msg,
                                                           const float* __restrict__ f, const float* __restrict__ gn,
                                                           const float* __restrict__ norm_w, uint16_t* __restrict__ out) {
  const size_t off = size_t(blockIdx.x) * H + threadIdx.x * 4;
  const float4 h4 = *reinterpret_cast<const float4*>(h + off), m4 = *reinterpret_cast<const float4*>(msg + off);
  const float4 f4 = *reinterpret_cast<const float4*>(f + off), g4 = *reinterpret_cast<const float4*>(gn + off);
  const float hv[4] = {h4.x, h4.y, h4.z, h4.w}, mv[4] = {m4.x, m4.y, m4.z, m4.w};
  const float fv[4] = {f4.x, f4.y, f4.z, f4.w}, gv[4] = {g4.x, g4.y, g4.z, g4.w};
  float y[4];
  float ss[1] = {0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // (1 - forget) * hidden + gain * message
    y[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(fv[i])), hv[i]), __fmul_rn(tanhf(gv[i]), mv[i]));
    ss[0] += y[i] * y[i];
  }
  block_sum(ss);
  const float r = rsqrtf(ss[0] * (1.f / H) + kEps);
  const float4 w4 = *reinterpret_cast<const float4*>(norm_w + threadIdx.x * 4);
  store_bf16x4(out + off, {y[0] * r * w4.x, y[1] * r * w4.y, y[2] * r * w4.z, y[3] * r * w4.w});
}

// ---- Loop message mix coefficients + fused rank-64 tensor-core loop gate (Mia 0035 + 0037 + 0048)

__global__ void __launch_bounds__(GI_T) msg_mix_coef_kernel(const __grid_constant__ MsgMixParams p) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const size_t row = size_t(t) * H;
  __shared__ float red[ROW_W][10];

  auto reduce_n = [&]<int N>(float (&tot)[N]) {
    __syncthreads();
    float s = 0.f;
    if (lane < N) {
#pragma unroll
      for (int w = 0; w < ROW_W; ++w) s += red[w][lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) tot[i] = __shfl_sync(0xffffffffu, s, i);
    // Ensure every warp has finished reading red[] before any warp starts the next reduction.
    __syncthreads();
  };

  float4 s0[GI_V], nw[GI_V];
#pragma unroll
  for (int u = 0; u < GI_V; ++u) {
    const int c = 4 * (tid + u * GI_T);
    s0[u] = *reinterpret_cast<const float4*>(p.s0 + row + c);
    nw[u] = *reinterpret_cast<const float4*>(p.base + row + c);
  }
  if (p.write) {
    float4 y[GI_V];
#pragma unroll
    for (int u = 0; u < GI_V; ++u) {
      const int c = 4 * (tid + u * GI_T);
      y[u] = *reinterpret_cast<const float4*>(p.write + row + c);
    }
    if (p.abl_r) {
      float4 r4[GI_V], d4[GI_V];
      const float4 aw = __ldg(reinterpret_cast<const float4*>(p.abl_w));
#pragma unroll
      for (int u = 0; u < GI_V; ++u) {
        const int c = 4 * (tid + u * GI_T);
        r4[u] = *reinterpret_cast<const float4*>(p.abl_r + c);
        const float dr = warp_sum(dot4(y[u], r4[u]));
        if (lane == 0) red[warp + u * GI_W][0] = dr;
        if (p.abl_d) {
          d4[u] = *reinterpret_cast<const float4*>(p.abl_d + c);
          const float dd = warp_sum(dot4(y[u], d4[u]));
          if (lane == 0) red[warp + u * GI_W][1] = dd;
        }
      }
      float tot[2] = {0.f, 0.f};
      if (p.abl_d) {
        reduce_n.template operator()<2>(tot);
      } else {
        float t1[1] = {0.f};
        reduce_n.template operator()<1>(t1);
        tot[0] = t1[0];
      }
      const float coeff = (!p.abl_d || tot[1] > aw.w) ? aw.x * fmaxf(tot[0] - aw.y, aw.z) : 0.f;
#pragma unroll
      for (int u = 0; u < GI_V; ++u) {
        y[u].x -= coeff * r4[u].x;
        y[u].y -= coeff * r4[u].y;
        y[u].z -= coeff * r4[u].z;
        y[u].w -= coeff * r4[u].w;
      }
    }
#pragma unroll
    for (int u = 0; u < GI_V; ++u) {
      nw[u].x += y[u].x;
      nw[u].y += y[u].y;
      nw[u].z += y[u].z;
      nw[u].w += y[u].w;
      if (p.partial_out) {
        const int c = 4 * (tid + u * GI_T);
        *reinterpret_cast<float4*>(p.partial_out + row + c) = nw[u];
      }
    }
  } else if (p.partial_out) {
#pragma unroll
    for (int u = 0; u < GI_V; ++u) {
      const int c = 4 * (tid + u * GI_T);
      *reinterpret_cast<float4*>(p.partial_out + row + c) = nw[u];
    }
  }

  // 10-value reduction: s0.s0, s1.s1, q_j.s0, q_j.s1 (j = 0..3)
#pragma unroll
  for (int u = 0; u < GI_V; ++u) {
    const int c = 4 * (tid + u * GI_T);
    const int rw = warp + u * GI_W;
    float d[10];
    d[0] = warp_sum(dot4(s0[u], s0[u]));
    d[1] = warp_sum(dot4(nw[u], nw[u]));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 qv = *reinterpret_cast<const float4*>(p.queries + size_t(q) * H + c);
      d[2 + 2 * q] = warp_sum(dot4(qv, s0[u]));
      d[2 + 2 * q + 1] = warp_sum(dot4(qv, nw[u]));
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < 10; ++k) red[rw][k] = d[k];
    }
  }
  float v[10] = {};
  reduce_n.template operator()<10>(v);

  const float rinv0 = rsqrtf(v[0] * (1.f / H) + kEps);
  const float rinv1 = rsqrtf(v[1] * (1.f / H) + kEps);
  constexpr float kInvSqrtH = 1.f / 48.f;
  float c0[4], c1[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float lg0 = v[2 + 2 * q] * rinv0 * kInvSqrtH;
    const float lg1 = v[2 + 2 * q + 1] * rinv1 * kInvSqrtH;
    const float mx = fmaxf(lg0, lg1);
    const float e0 = expf(lg0 - mx), e1 = expf(lg1 - mx);
    const float inv_den = 1.f / (e0 + e1);
    c0[q] = (e0 * inv_den) * rinv0;
    c1[q] = (e1 * inv_den) * rinv1;
  }

  // Sum of squares of each reconstructed message m[q] = c0[q] * s0 + c1[q] * s1
#pragma unroll
  for (int u = 0; u < GI_V; ++u) {
    const int rw = warp + u * GI_W;
    float ss[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 m = make_float4(fmaf(c1[q], nw[u].x, c0[q] * s0[u].x), fmaf(c1[q], nw[u].y, c0[q] * s0[u].y),
                                   fmaf(c1[q], nw[u].z, c0[q] * s0[u].z), fmaf(c1[q], nw[u].w, c0[q] * s0[u].w));
      ss[q] = warp_sum(dot4(m, m));
    }
    if (lane == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) red[rw][q] = ss[q];
    }
  }
  float sm[4] = {};
  reduce_n.template operator()<4>(sm);
  if (tid < 4) {
    const size_t idx = size_t(tid) * p.T + t;
    p.coef_out[idx] = make_float2(c0[tid], c1[tid]);
    p.inv_out[idx] = rsqrtf(sm[tid] * (1.f / H) + kEps);
  }
}

constexpr int kGateTr = 16;
constexpr int kGateRank = 64;
constexpr int kGateWarps = 8;
constexpr int kGateThreads = kGateWarps * 32;

struct GateTcSmem {
  float part[kGateWarps][kGateTr][kGateRank];
  __align__(16) uint16_t dn[kGateTr][kGateRank + 8];
  float2 cm[kGateTr];
  float inv[kGateTr][2];
  float ssw[kGateWarps][kGateTr];
  float yinv[kGateTr];
};

__device__ __forceinline__ void ld16_bf16(uint32_t (&p)[8], const uint16_t* src) {
  const uint4 u0 = *reinterpret_cast<const uint4*>(src);
  const uint4 u1 = *reinterpret_cast<const uint4*>(src + 8);
  p[0] = u0.x; p[1] = u0.y; p[2] = u0.z; p[3] = u0.w;
  p[4] = u1.x; p[5] = u1.y; p[6] = u1.z; p[7] = u1.w;
}

__device__ __forceinline__ void stage_gate_x(uint32_t (&p)[8], const float* h_ptr, const float* s0_ptr,
                                             const float* s1_ptr, const GateTcSmem& sm, size_t row0, int j, int nr,
                                             int c) {
  if (j >= nr) {
#pragma unroll
    for (int q = 0; q < 8; ++q) p[q] = 0u;
    return;
  }
  const size_t row = row0 + j;
  float xv[16];
  float sc;
  if (c < H) {
    sc = sm.inv[j][0];
    const float4* hp = reinterpret_cast<const float4*>(h_ptr + row * H + c);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 v = hp[q];
      xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
    }
  } else {
    sc = sm.inv[j][1];
    const float2 cm = sm.cm[j];
    const size_t off = row * H + (c - H);
    const float4* p0 = reinterpret_cast<const float4*>(s0_ptr + off);
    const float4* p1 = reinterpret_cast<const float4*>(s1_ptr + off);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 a0 = p0[q], a1 = p1[q];
      xv[4 * q] = fmaf(cm.y, a1.x, cm.x * a0.x);
      xv[4 * q + 1] = fmaf(cm.y, a1.y, cm.x * a0.y);
      xv[4 * q + 2] = fmaf(cm.y, a1.z, cm.x * a0.z);
      xv[4 * q + 3] = fmaf(cm.y, a1.w, cm.x * a0.w);
    }
  }
#pragma unroll
  for (int q = 0; q < 8; ++q) p[q] = pack_bf16x2(xv[2 * q] * sc, xv[2 * q + 1] * sc);
}

__device__ __forceinline__ void gated_pair(float (&y)[2], const float* h_ptr, const float* s0_ptr, const float* s1_ptr,
                                           const GateTcSmem& sm, size_t row0, int j, int nr, int col, float f0,
                                           float f1, float g0, float g1) {
  if (j >= nr) {
    y[0] = y[1] = 0.f;
    return;
  }
  const size_t at = (row0 + j) * H + col;
  const float2 hv = *reinterpret_cast<const float2*>(h_ptr + at);
  const float2 a0 = *reinterpret_cast<const float2*>(s0_ptr + at);
  const float2 a1 = *reinterpret_cast<const float2*>(s1_ptr + at);
  const float2 cm = sm.cm[j];
  const float m0 = fmaf(cm.y, a1.x, cm.x * a0.x);
  const float m1 = fmaf(cm.y, a1.y, cm.x * a0.y);
  y[0] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(f0)), hv.x), __fmul_rn(tanhf(g0), m0));
  y[1] = __fadd_rn(__fmul_rn(__fsub_rn(1.f, tanhf(f1)), hv.y), __fmul_rn(tanhf(g1), m1));
}

// One CTA per (gate g, 16 rows) at __launch_bounds__(256, 1) (Mia 0037 + 0048: uncapped registers, zero spills).
__global__ void __launch_bounds__(kGateThreads, 1) gate_tc_kernel(const __grid_constant__ GateTcParams p) {
  __shared__ GateTcSmem sm;
  const int g = blockIdx.x;
  const size_t row0 = size_t(blockIdx.y) * kGateTr;
  const int nr = min(kGateTr, p.T - int(row0));
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gq = lane >> 2, t = lane & 3;
  const float* h_ptr = p.h[g];
  const float* s0_ptr = p.s0;
  const float* s1_ptr = p.s1;
  const int slot = p.msg_slot_base + g;

  // Stage inv_h (computed per row by the 8 warps), inv_m and msg_coef into smem.
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int j = w + 8 * pass;
    if (j < nr) {
      const float4* hr = reinterpret_cast<const float4*>(h_ptr + (row0 + j) * H);
      float sh = 0.f;
      for (int c4 = lane; c4 < H / 4; c4 += 32) {
        const float4 hv = hr[c4];
        sh += dot4(hv, hv);
      }
      sh = warp_sum(sh);
      if (lane == 0) sm.inv[j][0] = rsqrtf(sh * (1.f / H) + kEps);
    } else if (lane == 0) {
      sm.inv[j][0] = 0.f;
    }
  }
  if (tid < kGateTr) {
    const size_t midx = size_t(slot) * p.T + row0 + tid;
    sm.inv[tid][1] = tid < nr ? p.msg_inv[midx] : 0.f;
    sm.cm[tid] = tid < nr ? p.msg_coef[midx] : make_float2(0.f, 0.f);
  }
  __syncthreads();

  // Down projection: [16, 2H] @ [64, 2H]^T -> sm.dn[16][64] BF16
  {
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    const uint16_t* wd = reinterpret_cast<const uint16_t*>(p.down) + size_t(g) * kGateRank * (2 * H);
    for (int grp = w; grp < (2 * H) / 64; grp += kGateWarps) {
      const int c = grp * 64 + 16 * t;
      uint32_t xl[8], xh[8];
      stage_gate_x(xl, h_ptr, s0_ptr, s1_ptr, sm, row0, gq, nr, c);
      stage_gate_x(xh, h_ptr, s0_ptr, s1_ptr, sm, row0, gq + 8, nr, c);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        uint32_t b[8];
        ld16_bf16(b, wd + size_t(8 * n + gq) * (2 * H) + c);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const unsigned a[4] = {xl[2 * s], xh[2 * s], xl[2 * s + 1], xh[2 * s + 1]};
          mma_bf16(acc[n], a, b[2 * s], b[2 * s + 1]);
        }
      }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      sm.part[w][gq][8 * n + 2 * t] = acc[n][0];
      sm.part[w][gq][8 * n + 2 * t + 1] = acc[n][1];
      sm.part[w][gq + 8][8 * n + 2 * t] = acc[n][2];
      sm.part[w][gq + 8][8 * n + 2 * t + 1] = acc[n][3];
    }
  }
  __syncthreads();
  for (int e = tid; e < kGateTr * kGateRank; e += kGateThreads) {
    const int j = e / kGateRank, r = e % kGateRank;
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < kGateWarps; ++q) v += sm.part[q][j][r];
    sm.dn[j][r] = f2bf_bits(v);
  }
  __syncthreads();

  uint32_t dl[8], dh[8];
  ld16_bf16(dl, &sm.dn[gq][16 * t]);
  ld16_bf16(dh, &sm.dn[gq + 8][16 * t]);
  const uint16_t* wf = reinterpret_cast<const uint16_t*>(p.forget16) + size_t(g) * H * kGateRank;
  const uint16_t* wg = reinterpret_cast<const uint16_t*>(p.gain16) + size_t(g) * H * kGateRank;
  const float* norm_g = p.norm_w + size_t(g) * H;
  uint16_t* out_g = reinterpret_cast<uint16_t*>(p.out) + size_t(g) * p.T * H;

  // Two passes: pass 0 computes RMS norm 1/rms; pass 1 writes BF16 normed gated output.
  for (int pass = 0; pass < 2; ++pass) {
    float ss_lo = 0.f, ss_hi = 0.f;
    const float il = pass ? sm.yinv[gq] : 0.f;
    const float ih = pass ? sm.yinv[gq + 8] : 0.f;
    for (int cc = w; cc < H / 32; cc += kGateWarps) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int n0 = cc * 32 + 8 * n;
        uint32_t bf_[8], bg_[8];
        ld16_bf16(bf_, wf + size_t(n0 + gq) * kGateRank + 16 * t);
        ld16_bf16(bg_, wg + size_t(n0 + gq) * kGateRank + 16 * t);
        float f[4] = {0.f, 0.f, 0.f, 0.f}, gn[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const unsigned a[4] = {dl[2 * s], dh[2 * s], dl[2 * s + 1], dh[2 * s + 1]};
          mma_bf16(f, a, bf_[2 * s], bf_[2 * s + 1]);
          mma_bf16(gn, a, bg_[2 * s], bg_[2 * s + 1]);
        }
        const int col = n0 + 2 * t;
        float yl[2], yh[2];
        gated_pair(yl, h_ptr, s0_ptr, s1_ptr, sm, row0, gq, nr, col, f[0], f[1], gn[0], gn[1]);
        gated_pair(yh, h_ptr, s0_ptr, s1_ptr, sm, row0, gq + 8, nr, col, f[2], f[3], gn[2], gn[3]);
        if (!pass) {
          ss_lo = fmaf(yl[0], yl[0], ss_lo);
          ss_lo = fmaf(yl[1], yl[1], ss_lo);
          ss_hi = fmaf(yh[0], yh[0], ss_hi);
          ss_hi = fmaf(yh[1], yh[1], ss_hi);
        } else {
          const float2 nw = *reinterpret_cast<const float2*>(norm_g + col);
          if (gq < nr)
            *reinterpret_cast<uint32_t*>(out_g + (row0 + gq) * H + col) =
                pack_bf16x2(yl[0] * il * nw.x, yl[1] * il * nw.y);
          if (gq + 8 < nr)
            *reinterpret_cast<uint32_t*>(out_g + (row0 + gq + 8) * H + col) =
                pack_bf16x2(yh[0] * ih * nw.x, yh[1] * ih * nw.y);
        }
      }
    }
    if (!pass) {
      ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 1);
      ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 2);
      ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 1);
      ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 2);
      if (t == 0) {
        sm.ssw[w][gq] = ss_lo;
        sm.ssw[w][gq + 8] = ss_hi;
      }
      __syncthreads();
      if (tid < kGateTr) {
        float v = 0.f;
#pragma unroll
        for (int q = 0; q < kGateWarps; ++q) v += sm.ssw[q][tid];
        sm.yinv[tid] = rsqrtf(v * (1.f / H) + kEps);
      }
      __syncthreads();
    }
  }
}

// ---- misc

__global__ void widen_kernel(const int32_t* __restrict__ in, int T, int64_t* __restrict__ out, int32_t negative_as) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < T) out[i] = in[i] < 0 ? negative_as : in[i];
}

__global__ void __launch_bounds__(ROW_T) put_rows_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst) {
  const size_t off = size_t(blockIdx.x) * H + threadIdx.x * 4;
  const uint16_t* s = src + off;
  *reinterpret_cast<float4*>(dst + off) = make_float4(bf2f(s[0]), bf2f(s[1]), bf2f(s[2]), bf2f(s[3]));
}

__global__ void __launch_bounds__(ROW_T) tap_kernel(const float* __restrict__ x, uint16_t* __restrict__ out,
                                                    int64_t stride) {
  const int t = blockIdx.x, c = threadIdx.x * 4;
  const float4 v = *reinterpret_cast<const float4*>(x + size_t(t) * H + c);
  store_bf16x4(out + size_t(t) * stride + c, {v.x, v.y, v.z, v.w});
}

// Warp per vocabulary row: dot in FP32 of bf16(w) (or bf16(fp8 * scale)) with x, BF16-rounded, softcapped.
template <bool FP8>
__global__ void __launch_bounds__(256) head_kernel(const uint16_t* __restrict__ x, const void* __restrict__ w,
                                                   const float* __restrict__ scale, int V, float* __restrict__ out) {
  __shared__ float xs[H];
  for (int i = threadIdx.x; i < H; i += blockDim.x) xs[i] = bf2f(x[i]);
  __syncthreads();
  const int v = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (v >= V) return;
  float acc = 0.f;
  if constexpr (FP8) {
    const uint8_t* row = static_cast<const uint8_t*>(w) + size_t(v) * H;
    const float s = scale[v];
    for (int k = lane * 8; k < H; k += 256) {
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(row + k));
      const uint32_t ws[2] = {u.x, u.y};
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float2 a = e4m3x2_to_float2(ws[q] & 0xffff), b = e4m3x2_to_float2(ws[q] >> 16);
        acc = fmaf(round_bf16(a.x * s), xs[k + 4 * q], acc);
        acc = fmaf(round_bf16(a.y * s), xs[k + 4 * q + 1], acc);
        acc = fmaf(round_bf16(b.x * s), xs[k + 4 * q + 2], acc);
        acc = fmaf(round_bf16(b.y * s), xs[k + 4 * q + 3], acc);
      }
    }
  } else {
    const uint16_t* row = static_cast<const uint16_t*>(w) + size_t(v) * H;
    for (int k = lane * 8; k < H; k += 256) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(row + k));
      const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc = fmaf(bf_lo(ws[q]), xs[k + 2 * q], acc);
        acc = fmaf(bf_hi(ws[q]), xs[k + 2 * q + 1], acc);
      }
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) out[v] = tanhf(round_bf16(acc) * (1.f / 30.f)) * 30.f;
}

}  // namespace

void attn_prep(const AttnPrepParams& p, cudaStream_t stream) {
  if (p.out_v4 && (!p.out_fp8 || !p.full))
    throw std::invalid_argument("prefill attention: INT4 values require FP8 keys on a full visit");
  if (p.T <= 0 || !p.proj || !p.q || !p.rel || !p.k_out || !p.v_out || !p.conv_k || !p.conv_v)
    throw std::invalid_argument("attn_prep: missing argument");
  attn_prep_kernel<<<p.T, 256, 0, stream>>>(p);
}

void rel_logits(const __nv_bfloat16* rel, const float* rel_proj, int T, __nv_bfloat16* out, cudaStream_t stream) {
  const int tpb = std::min(16, std::max(1, T / 128));
  rel_logits_kernel<<<dim3((T + tpb - 1) / tpb, kHeads / 8), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(rel), rel_proj, T, tpb, reinterpret_cast<uint16_t*>(out));
}

void transpose_rel_proj(const float* rel_proj, __nv_bfloat16* rel_proj_t, cudaStream_t stream) {
  transpose_rel_proj_kernel<<<kRelExtent / 16, 256, 0, stream>>>(rel_proj, reinterpret_cast<uint16_t*>(rel_proj_t));
}

void static_conv(const __nv_bfloat16* x, int ld, int T, int C, const float* w, const float* state, float* out,
                 cudaStream_t stream) {
  const dim3 grid((C + 127) / 128, (T + CONV_ROWS - 1) / CONV_ROWS);
  static_conv_kernel<<<grid, 128, 0, stream>>>(reinterpret_cast<const uint16_t*>(x), ld, T, C, w, state, out);
}

void conv_state_update(float* state, const __nv_bfloat16* x, int ld, int T, int C, cudaStream_t stream) {
  conv_state_kernel<<<(C + 127) / 128, 128, 0, stream>>>(state, reinterpret_cast<const uint16_t*>(x), ld, T, C);
}

void gate_inputs(const GateRows& rows, int G, int T, __nv_bfloat16* gin, cudaStream_t stream) {
  gate_inputs_kernel<<<dim3(T, G), GI_T, 0, stream>>>(rows, T, reinterpret_cast<uint16_t*>(gin));
}

void gate_down_fused(const GateRows& rows, int G, int T, const __nv_bfloat16* down, __nv_bfloat16* out,
                     cudaStream_t stream) {
  if (T <= 0 || G <= 0) return;
  gate_down_fused_kernel<<<dim3((T + 15) / 16, G), 256, 0, stream>>>(rows, T, down, reinterpret_cast<uint16_t*>(out));
}

void gate_apply(const float* h, const float* msg, const float* f, const float* g, const float* norm_w, int T,
                __nv_bfloat16* out, cudaStream_t stream) {
  gate_apply_kernel<<<T, ROW_T, 0, stream>>>(h, msg, f, g, norm_w, reinterpret_cast<uint16_t*>(out));
}

void msg_mix_coef(const MsgMixParams& p, cudaStream_t stream) {
  if (p.T <= 0) return;
  msg_mix_coef_kernel<<<p.T, GI_T, 0, stream>>>(p);
}

void gate_tc(const GateTcParams& p, cudaStream_t stream) {
  if (p.T <= 0 || p.G <= 0) return;
  gate_tc_kernel<<<dim3(p.G, (p.T + kGateTr - 1) / kGateTr), kGateThreads, 0, stream>>>(p);
}

void widen_ids(const int32_t* in, int T, int64_t* out, int32_t negative_as, cudaStream_t stream) {
  widen_kernel<<<(T + 255) / 256, 256, 0, stream>>>(in, T, out, negative_as);
}

void put_rows(const __nv_bfloat16* src, int count, float* dst, cudaStream_t stream) {
  if (count > 0) put_rows_kernel<<<count, ROW_T, 0, stream>>>(reinterpret_cast<const uint16_t*>(src), dst);
}

void store_tap(const float* x, int T, __nv_bfloat16* out, int64_t out_stride, cudaStream_t stream) {
  tap_kernel<<<T, ROW_T, 0, stream>>>(x, reinterpret_cast<uint16_t*>(out), out_stride);
}

void head_logits(const __nv_bfloat16* x, const void* w, const float* scale, int V, float* out, cudaStream_t stream) {
  const auto* xs = reinterpret_cast<const uint16_t*>(x);
  if (scale) head_kernel<true><<<(V + 7) / 8, 256, 0, stream>>>(xs, w, scale, V, out);
  else head_kernel<false><<<(V + 7) / 8, 256, 0, stream>>>(xs, w, scale, V, out);
}

}  // namespace ingine::kernels::prefill
