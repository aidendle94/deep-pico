// Fused CUDA implementation of dsv41_r7 (v6.4) PassIndexedConnector + CoreLayerLoRA for 4x DGX Spark (TP=4).
// High-occupancy Split-K LoRA-A, fused sh_w13, coalesced B_T[RANK][N], vectorized uint4 q_pe save/restore.
#include "model/loop_adapter.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

#include "common/check.h"
#include "weights/safetensors.h"

namespace model {
namespace {

using bf16 = __nv_bfloat16;

template <class T>
T* dalloc_zero(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}

template <class T>
void dfree(T*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ float bf2f(bf16 b) { return __bfloat162float(b); }
__device__ __forceinline__ bf16 f2bf(float f) { return __float2bfloat16_rn(f); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
  return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
  __shared__ float sm[8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float out = 0.0f;
  if (warp == 0) {
    out = lane < 8 ? sm[lane] : 0.0f;
    out = warp_sum(out);
    if (lane == 0) sm[0] = out;
  }
  __syncthreads();
  const float res = sm[0];
  __syncthreads();
  return res;
}

// Dot product of two uint4-packed bf16x8 vectors in FP32.
__device__ __forceinline__ float dot_bf16x8(const uint4& a, const uint4& b) {
  const uint32_t* wa = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* wb = reinterpret_cast<const uint32_t*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s = fmaf(bf2f((uint16_t)(wa[i] & 0xffffu)), bf2f((uint16_t)(wb[i] & 0xffffu)), s);
    s = fmaf(bf2f((uint16_t)(wa[i] >> 16)), bf2f((uint16_t)(wb[i] >> 16)), s);
  }
  return s;
}

// ------------------------------------------------------------------ Connector Kernels

// 1. Collapse 4-stream taps {H_23, H_27, H_31, H_35} -> unit-RMS bf16 vectors.
// Grid: (4, R), Block: 256. Each thread owns 20 columns (20 * 256 = 5120).
__global__ void __launch_bounds__(256)
k_conn_collapse(const bf16* h23, const bf16* h27, const bf16* h31, const bf16* h35,
                const float* sw, bf16* c_cat, bf16* c_h27, bf16* c_h31) {
  const int tap = blockIdx.x;  // 0=H23, 1=H27, 2=H31, 3=H35
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const bf16* src = tap == 0 ? h23 : tap == 1 ? h27 : tap == 2 ? h31 : h35;
  src += (size_t)r * kHcDim;
  const float w0 = sw[tap * 4 + 0], w1 = sw[tap * 4 + 1], w2 = sw[tap * 4 + 2], w3 = sw[tap * 4 + 3];

  float vals[20];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    const int d = tid + i * 256;
    float v = w0 * bf2f(src[0 * kDim + d]) + w1 * bf2f(src[1 * kDim + d])
            + w2 * bf2f(src[2 * kDim + d]) + w3 * bf2f(src[3 * kDim + d]);
    vals[i] = v;
    ss = fmaf(v, v, ss);
  }
  const float rms = sqrtf(block_sum_256(ss) * (1.0f / kDim) + 1e-12f);
  const float inv = 1.0f / rms;
  bf16* dst = tap == 0 ? (c_cat + (size_t)r * (2 * kDim))
            : tap == 3 ? (c_cat + (size_t)r * (2 * kDim) + kDim)
            : tap == 1 ? (c_h27 + (size_t)r * kDim)
                       : (c_h31 + (size_t)r * kDim);
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    const int d = tid + i * 256;
    dst[d] = f2bf(vals[i] * inv);
  }
}

// 2. Fused high-occupancy Split-K tap27_down + tap31_down: [R, 5120] @ [64, 5120]^T -> split[2][R][64][SK]
// Grid: (SK=4, 64/8=8, 2*rg), Block: 256 (8 warps). 64*rg CTAs in a single launch!
template <int SK>
__global__ void __launch_bounds__(256)
k_tap2731_down_splitk(const bf16* c_h27, const bf16* w27, const bf16* c_h31, const bf16* w31,
                      float* split_out, int R, int rg) {
  constexpr int N = LoopAdapter::kRtap;  // 64
  constexpr int K8 = kDim >> 3;          // 640
  const int s = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 8 + warp;
  const int which = blockIdx.z >= rg ? 1 : 0;
  const int r0 = (which ? (blockIdx.z - rg) : blockIdx.z) * 8;
  const int m = min(8, R - r0);
  const bf16* X = which ? c_h31 : c_h27;
  const bf16* W = which ? w31 : w27;
  const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)n * kDim);
  const int k0 = (s * K8) / SK;
  const int k1 = ((s + 1) * K8) / SK;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = k0 + lane; k < k1; k += 32) {
    const uint4 w = __ldg(wv + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < m) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(r0 + i) * kDim) + k);
        acc[i] += dot_bf16x8(x, w);
      }
    }
  }
  float* sp = split_out + (size_t)which * kMaxRows * N * SK;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      const float sum = warp_sum(acc[i]);
      if (lane == 0) sp[((size_t)(r0 + i) * N + n) * SK + s] = sum;
    }
  }
}

// Deterministic reduction + BF16 SiLU for tap27_down + tap31_down.
// Grid: ((R * 64 + 127) / 128, 2), Block: 128.
template <int SK>
__global__ void __launch_bounds__(128)
k_tap2731_reduce(const float* split_in, bf16* c_t27, bf16* c_t31, int R) {
  constexpr int N = LoopAdapter::kRtap;  // 64
  const int idx = blockIdx.x * 128 + threadIdx.x;
  const int which = blockIdx.y;
  if (idx >= R * N) return;
  const float* p = split_in + ((size_t)which * kMaxRows * N + idx) * SK;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < SK; ++s) sum += p[s];
  const float v = silu_f(bf2f(f2bf(sum)));
  (which ? c_t31 : c_t27)[idx] = f2bf(v);
}

// 3. Fused Connector middle z = bf16(SiLU(bf16(c_cat @ A_main^T) + bf16(t27 @ tap27_up^T) + bf16(t31 @ tap31_up^T)))
// Grid: (384 / 8 = 48, (R + 7) / 8), Block: 256 (8 warps).
__global__ void __launch_bounds__(256)
k_conn_z(const bf16* c_cat, const bf16* a_main, const bf16* t27, const bf16* tap27_up,
         const bf16* t31, const bf16* tap31_up, bf16* c_z, int R) {
  constexpr int N = LoopAdapter::kRe;      // 384
  constexpr int K = 2 * kDim;              // 10240
  constexpr int K8 = K >> 3;               // 1280
  constexpr int Rtap = LoopAdapter::kRtap; // 64
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int r0 = blockIdx.y * 8;
  if (n >= N) return;
  const int m = min(8, R - r0);
  const uint4* wv = reinterpret_cast<const uint4*>(a_main + (size_t)n * K);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = lane; k < K8; k += 32) {
    const uint4 w = __ldg(wv + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < m) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(c_cat + (size_t)(r0 + i) * K) + k);
        acc[i] += dot_bf16x8(x, w);
      }
    }
  }
  const bf16* u27 = tap27_up + (size_t)n * Rtap;
  const bf16* u31 = tap31_up + (size_t)n * Rtap;
  const float w27a = bf2f(u27[2 * lane]), w27b = bf2f(u27[2 * lane + 1]);
  const float w31a = bf2f(u31[2 * lane]), w31b = bf2f(u31[2 * lane + 1]);
  float a27[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a31[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      const bf16* x27 = t27 + (size_t)(r0 + i) * Rtap;
      const bf16* x31 = t31 + (size_t)(r0 + i) * Rtap;
      a27[i] = bf2f(x27[2 * lane]) * w27a + bf2f(x27[2 * lane + 1]) * w27b;
      a31[i] = bf2f(x31[2 * lane]) * w31a + bf2f(x31[2 * lane + 1]) * w31b;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      float sm = warp_sum(acc[i]);
      float s27 = warp_sum(a27[i]);
      float s31 = warp_sum(a31[i]);
      if (lane == 0) {
        float z = bf2f(f2bf(bf2f(f2bf(bf2f(f2bf(sm)) + bf2f(f2bf(s27)))) + bf2f(f2bf(s31))));
        c_z[(size_t)(r0 + i) * N + n] = f2bf(silu_f(z));
      }
    }
  }
}

// 4. Connector B projection: c_draw[R, 5120] (fp32, BF16-rounded to match PyTorch BF16 linear .float())
// Grid: (5120 / 8 = 640, (R + 7) / 8), Block: 256 (8 warps).
__global__ void __launch_bounds__(256)
k_conn_b(const bf16* c_z, const bf16* b_main, float* c_draw, int R) {
  constexpr int N = kDim;                 // 5120
  constexpr int K = LoopAdapter::kRe;     // 384
  constexpr int K8 = K >> 3;              // 48
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * 8 + warp;
  const int r0 = blockIdx.y * 8;
  if (n >= N) return;
  const int m = min(8, R - r0);
  const uint4* wv = reinterpret_cast<const uint4*>(b_main + (size_t)n * K);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = lane; k < K8; k += 32) {
    const uint4 w = __ldg(wv + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < m) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(c_z + (size_t)(r0 + i) * K) + k);
        acc[i] += dot_bf16x8(x, w);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      float s = warp_sum(acc[i]);
      if (lane == 0) c_draw[(size_t)(r0 + i) * N + n] = bf2f(f2bf(s));
    }
  }
}

// 5. Fused FP32 Connector Epilogue (all 4 streams x all R rows in registers!):
// Grid: (4, R), Block: 256 (20 floats/thread = 5120).
__global__ void __launch_bounds__(256)
k_conn_epilogue(const bf16* h23, const bf16* h27, const bf16* h31, const bf16* h35,
                const float* c_draw, const float* t_gs, const float* t_gm27,
                const float* t_gm31, const float* t_gm35, const float* t_e1,
                bf16* h_in_out) {
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t off = (size_t)r * kHcDim + (size_t)h * kDim;
  const size_t goff = (size_t)h * kDim;
  const float* dr_row = c_draw + (size_t)r * kDim;

  float v23[20], d27[20], d31[20], d35[20], dr[20];
  float s23 = 0.f, sdr = 0.f, s27 = 0.f, s31 = 0.f, s35 = 0.f;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    const int d = tid + i * 256;
    const float a = bf2f(h23[off + d]);
    const float b27 = bf2f(h27[off + d]) - a;
    const float b31 = bf2f(h31[off + d]) - a;
    const float b35 = bf2f(h35[off + d]) - a;
    const float xdr = dr_row[d];
    v23[i] = a;
    d27[i] = b27;
    d31[i] = b31;
    d35[i] = b35;
    dr[i] = xdr;
    s23 = fmaf(a, a, s23);
    sdr = fmaf(xdr, xdr, sdr);
    s27 = fmaf(b27, b27, s27);
    s31 = fmaf(b31, b31, s31);
    s35 = fmaf(b35, b35, s35);
  }
  const float invD = 1.0f / (float)kDim;
  const float sigma = sqrtf(block_sum_256(s23) * invD + 1e-12f);
  const float rel_eps = (1e-3f * sigma) * (1e-3f * sigma) + 1e-12f;
  const float m_dr = sigma / sqrtf(block_sum_256(sdr) * invD + rel_eps);
  const float m_27 = sigma / sqrtf(block_sum_256(s27) * invD + rel_eps);
  const float m_31 = sigma / sqrtf(block_sum_256(s31) * invD + rel_eps);
  const float m_35 = sigma / sqrtf(block_sum_256(s35) * invD + rel_eps);

  float dH[20];
  float sdH = 0.f;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    const int d = tid + i * 256;
    float v = t_gs[goff + d] * (dr[i] * m_dr)
            + t_gm35[goff + d] * (d35[i] * m_35)
            + t_e1[goff + d] * sigma
            + t_gm27[goff + d] * (d27[i] * m_27)
            + t_gm31[goff + d] * (d31[i] * m_31);
    dH[i] = v;
    sdH = fmaf(v, v, sdH);
  }
  const float dH_rms = sqrtf(block_sum_256(sdH) * invD + 1e-12f);
  const float cap = LoopAdapter::kRhoMax * sigma;
  const float sc = cap / fmaxf(dH_rms, cap);

  float Hraw[20];
  float sraw = 0.f;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    float hr = v23[i] + dH[i] * sc;
    Hraw[i] = hr;
    sraw = fmaf(hr, hr, sraw);
  }
  const float rms_raw = sqrtf(block_sum_256(sraw) * invD + 1e-12f);
  const float post_sc = sigma / rms_raw;
#pragma unroll
  for (int i = 0; i < 20; ++i) {
    const int d = tid + i * 256;
    h_in_out[off + d] = f2bf(Hraw[i] * post_sc);
  }
}

// ------------------------------------------------------------------ Vectorized uint4 q_pe Save / Restore (G2)

// 16 heads * 64 bf16 = 16 * 8 uint4 = 128 uint4 per row. Grid: R, Block: 128.
__global__ void __launch_bounds__(128)
k_save_q_pe_vec(const bf16* q, bf16* dst) {
  const int r = blockIdx.x;
  const int h = threadIdx.x >> 3;  // 0..15
  const int v = threadIdx.x & 7;   // 0..7 (each uint4 = 8 bf16)
  const uint4* qv = reinterpret_cast<const uint4*>(q) + ((size_t)r * kHeads + h) * 64 + 56 + v;
  uint4* dv = reinterpret_cast<uint4*>(dst) + ((size_t)r * kHeads + h) * 8 + v;
  *dv = __ldg(qv);
}

__global__ void __launch_bounds__(128)
k_restore_q_pe_vec(const bf16* src, bf16* q) {
  const int r = blockIdx.x;
  const int h = threadIdx.x >> 3;  // 0..15
  const int v = threadIdx.x & 7;   // 0..7
  const uint4* sv = reinterpret_cast<const uint4*>(src) + ((size_t)r * kHeads + h) * 8 + v;
  uint4* qv = reinterpret_cast<uint4*>(q) + ((size_t)r * kHeads + h) * 64 + 56 + v;
  *qv = __ldg(sv);
}

// ------------------------------------------------------------------ High-Occupancy Split-K CoreLoRA Kernels

// Stage 1 (generic): X[R, K] @ A[RANK, K]^T -> split[(r * RANK + n) * SK + s] (FP32)
// Grid: (SK, RANK / 8, (R + 7) / 8), Block: 256 (8 warps).
template <int SK, int RANK>
__global__ void __launch_bounds__(256)
k_lora_a_splitk(const bf16* X, const bf16* A, float* split_out, int R, int K) {
  const int s = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 8 + warp;
  const int r0 = blockIdx.z * 8;
  if (n >= RANK) return;
  const int m = min(8, R - r0);
  const int K8 = K >> 3;
  const int k0 = (s * K8) / SK;
  const int k1 = ((s + 1) * K8) / SK;
  const uint4* av = reinterpret_cast<const uint4*>(A + (size_t)n * K);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = k0 + lane; k < k1; k += 32) {
    const uint4 w = __ldg(av + k);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < m) {
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(r0 + i) * K) + k);
        acc[i] += dot_bf16x8(x, w);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      const float sum = warp_sum(acc[i]);
      if (lane == 0) split_out[((size_t)(r0 + i) * RANK + n) * SK + s] = sum;
    }
  }
}

// Stage 2 (generic): Fused deterministic Split-K reduction + coalesced B_T[RANK][N] matmul + epilogue.
// Grid: ((N + 127) / 128, (R + 7) / 8), Block: 128.
// Mode 0: add into bf16 part[R, N]
// Mode 1: add into f32 ymoe[R, N]
// Mode 3: add into bf16 q[R, 16, 512] at d < 448 (N = 7168 = 16 * 448)
template <int SK, int RANK, int MODE>
__global__ void __launch_bounds__(128)
k_lora_b_from_split(const float* split_in, const bf16* B_T, void* out, int R, int N, float scale) {
  const int r0 = blockIdx.y * 8;
  const int m = min(8, R - r0);
  __shared__ float sm[8][RANK];

  // Cooperatively reduce m * RANK split-K sums in fixed deterministic order s = 0..SK-1
  for (int idx = threadIdx.x; idx < m * RANK; idx += 128) {
    const int ri = idx / RANK;
    const int rk = idx - ri * RANK;
    const float* p = split_in + ((size_t)(r0 + ri) * RANK + rk) * SK;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SK; ++s) sum += p[s];
    sm[ri][rk] = bf2f(f2bf(sum));
  }
  __syncthreads();

  const int tid = blockIdx.x * 128 + threadIdx.x;
  if (tid >= N) return;

  // 100% coalesced load from B_T[RANK][N]
  float bw[RANK];
#pragma unroll
  for (int k = 0; k < RANK; ++k) bw[k] = bf2f(__ldg(B_T + (size_t)k * N + tid));

  const int h = (MODE == 3) ? (tid / LoopAdapter::kNopeDim) : 0;
  const int d = (MODE == 3) ? (tid % LoopAdapter::kNopeDim) : 0;

  for (int i = 0; i < m; ++i) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < RANK; ++k) s = fmaf(sm[i][k], bw[k], s);
    const float delta = bf2f(f2bf(s)) * scale;
    const int r = r0 + i;
    if constexpr (MODE == 0) {
      bf16* p = static_cast<bf16*>(out) + (size_t)r * N + tid;
      *p = f2bf(bf2f(*p) + bf2f(f2bf(delta)));
    } else if constexpr (MODE == 1) {
      float* p = static_cast<float*>(out) + (size_t)r * N + tid;
      *p += bf2f(f2bf(delta));
    } else if constexpr (MODE == 3) {
      bf16* p = static_cast<bf16*>(out) + ((size_t)r * kHeads + h) * kHead + d;
      *p = f2bf(bf2f(*p) + bf2f(f2bf(delta)));
    }
  }
}

// Fused Stage 1 for sh_w1_a + sh_w3_a: reads y_normed ONCE!
// K = 5120 -> K8 = 640. SK = 20 -> K8/20 = 32 = EXACTLY 1 uint4 per lane (zero loop overhead!).
// Grid: (20, 2, (R + 7) / 8) = 40*rg CTAs, Block: 256 (8 warps).
template <int SK>
__global__ void __launch_bounds__(256)
k_sh13_a_splitk(const bf16* X, const bf16* W1, const bf16* W3, float* split_w1, float* split_w3, int R) {
  constexpr int RANK = LoopAdapter::kRShared;  // 16
  const int s = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.y * 8 + warp;
  const int r0 = blockIdx.z * 8;
  const int m = min(8, R - r0);
  const int k = s * 32 + lane;  // 20 * 32 = 640 = kDim / 8
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(W1 + (size_t)n * kDim) + k);
  const uint4 w3 = __ldg(reinterpret_cast<const uint4*>(W3 + (size_t)n * kDim) + k);
  float a1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float a3[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      const uint4 x = __ldg(reinterpret_cast<const uint4*>(X + (size_t)(r0 + i) * kDim) + k);
      a1[i] = dot_bf16x8(x, w1);
      a3[i] = dot_bf16x8(x, w3);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (i < m) {
      const float s1 = warp_sum(a1[i]);
      const float s3 = warp_sum(a3[i]);
      if (lane == 0) {
        const size_t off = ((size_t)(r0 + i) * RANK + n) * SK + s;
        split_w1[off] = s1;
        split_w3[off] = s3;
      }
    }
  }
}

// Fused Stage 2 for sh_w1_b + sh_w3_b: reduces split-K + coalesced B_T[16][576] -> sh_dw1 / sh_dw3.
// Grid: (576 / 64 = 9, (R + 7) / 8, 2) = 18*rg CTAs, Block: 64 (0 wasted lanes!).
template <int SK>
__global__ void __launch_bounds__(64)
k_sh13_b_from_split(const float* split_w1, const float* split_w3,
                    const bf16* B1_T, const bf16* B3_T,
                    float* sh_dw1, float* sh_dw3, int R, float scale) {
  constexpr int RANK = LoopAdapter::kRShared;  // 16
  const int which = blockIdx.z;                // 0 = w1, 1 = w3
  const int r0 = blockIdx.y * 8;
  const int m = min(8, R - r0);
  const float* sp = which ? split_w3 : split_w1;
  const bf16* B_T = which ? B3_T : B1_T;
  float* out = which ? sh_dw3 : sh_dw1;
  __shared__ float sm[8][RANK];

  for (int idx = threadIdx.x; idx < m * RANK; idx += 64) {
    const int ri = idx >> 4;
    const int rk = idx & 15;
    const float* p = sp + ((size_t)(r0 + ri) * RANK + rk) * SK;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < SK; ++s) sum += p[s];
    sm[ri][rk] = bf2f(f2bf(sum));
  }
  __syncthreads();

  const int tid = blockIdx.x * 64 + threadIdx.x;
  if (tid >= kInterPart) return;

  float bw[RANK];
#pragma unroll
  for (int k = 0; k < RANK; ++k) bw[k] = bf2f(__ldg(B_T + (size_t)k * kInterPart + tid));

  for (int i = 0; i < m; ++i) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < RANK; ++k) s = fmaf(sm[i][k], bw[k], s);
    const float delta = bf2f(f2bf(s)) * scale;
    out[(size_t)(r0 + i) * kInterPart + tid] = bf2f(f2bf(delta));
  }
}

// Blend x_p2 = bf16((1 - alpha) * x_p1 + alpha * x_p2)
__global__ void __launch_bounds__(256)
k_blend_x(const bf16* x_p1, bf16* x_p2, int total, float alpha) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= total) return;
  x_p2[i] = f2bf((1.0f - alpha) * bf2f(x_p1[i]) + alpha * bf2f(x_p2[i]));
}

// ------------------------------------------------------------------ Safetensors Loader

struct StEntry {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t o0 = 0, o1 = 0;
};

static std::unordered_map<std::string, StEntry> parse_st_header(const std::string& path, uint64_t& data_base) {
  std::ifstream f(path, std::ios::binary);
  if (!f) die("loop_adapter: cannot open %s", path.c_str());
  uint64_t hlen = 0;
  f.read(reinterpret_cast<char*>(&hlen), 8);
  if (!f || hlen == 0 || hlen > (64ull << 20)) die("loop_adapter: bad safetensors header len in %s", path.c_str());
  std::string htxt(hlen, 0);
  f.read(htxt.data(), hlen);
  if (!f) die("loop_adapter: short read on header of %s", path.c_str());
  data_base = 8 + hlen;

  dsw::Json root = dsw::Json::parse(htxt);
  if (root.t != dsw::Json::T::Obj) die("loop_adapter: header root is not object");
  std::unordered_map<std::string, StEntry> out;
  for (const auto& kv : root.obj) {
    if (kv.first == "__metadata__") continue;
    const dsw::Json& o = kv.second;
    const dsw::Json* dt = o.get("dtype");
    const dsw::Json* sh = o.get("shape");
    const dsw::Json* of = o.get("data_offsets");
    if (!dt || !sh || !of || of->arr.size() != 2) die("loop_adapter: malformed tensor %s", kv.first.c_str());
    StEntry e;
    e.dtype = dt->s;
    for (const auto& d : sh->arr) e.shape.push_back((uint64_t)d.i);
    e.o0 = (uint64_t)of->arr[0].i;
    e.o1 = (uint64_t)of->arr[1].i;
    out.emplace(kv.first, std::move(e));
  }
  return out;
}

static std::vector<uint16_t> read_bf16(std::ifstream& f, uint64_t base,
                                       const std::unordered_map<std::string, StEntry>& hdr,
                                       const std::string& name,
                                       const std::vector<uint64_t>& expect_shape) {
  auto it = hdr.find(name);
  if (it == hdr.end()) die("loop_adapter: missing tensor %s", name.c_str());
  const StEntry& e = it->second;
  if (e.dtype != "BF16") die("loop_adapter: %s dtype %s != BF16", name.c_str(), e.dtype.c_str());
  if (e.shape != expect_shape) die("loop_adapter: %s shape mismatch", name.c_str());
  const uint64_t nbytes = e.o1 - e.o0;
  std::vector<uint16_t> buf(nbytes / 2);
  f.seekg((std::streamoff)(base + e.o0));
  f.read(reinterpret_cast<char*>(buf.data()), nbytes);
  if (!f) die("loop_adapter: short read on %s", name.c_str());
  return buf;
}

static float u16_bf_to_f32(uint16_t u) {
  uint32_t bits = (uint32_t)u << 16;
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

static __nv_bfloat16* upload_bf16(const std::vector<uint16_t>& v) {
  __nv_bfloat16* p = dalloc_zero<__nv_bfloat16>(v.size());
  CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
  return p;
}

static float* upload_f32(const std::vector<float>& v) {
  float* p = dalloc_zero<float>(v.size());
  CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return p;
}

static std::vector<uint16_t> slice_rows(const std::vector<uint16_t>& src, size_t cols, size_t r0, size_t nrows) {
  std::vector<uint16_t> out(nrows * cols);
  std::memcpy(out.data(), src.data() + r0 * cols, nrows * cols * 2);
  return out;
}

static std::vector<uint16_t> slice_cols(const std::vector<uint16_t>& src, size_t rows, size_t cols, size_t c0, size_t ncols) {
  std::vector<uint16_t> out(rows * ncols);
  for (size_t r = 0; r < rows; ++r)
    std::memcpy(out.data() + r * ncols, src.data() + r * cols + c0, ncols * 2);
  return out;
}

static std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& src, size_t rows, size_t cols) {
  std::vector<uint16_t> out(rows * cols);
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c)
      out[c * rows + r] = src[r * cols + c];
  return out;
}

static float* upload_tanh_gate(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = std::tanh(u16_bf_to_f32(v[i]));
  return upload_f32(f);
}

}  // namespace

LoopAdapter::~LoopAdapter() { free_all(); }

void LoopAdapter::free_all() {
  dfree(sw); dfree(t_gs); dfree(t_gm27); dfree(t_gm31); dfree(t_gm35); dfree(t_e1);
  dfree(a_main); dfree(b_main); dfree(tap27_down); dfree(tap27_up); dfree(tap31_down); dfree(tap31_up);
  for (auto& c : core) {
    dfree(c.sh_w1_a); dfree(c.sh_w1_b);
    dfree(c.sh_w3_a); dfree(c.sh_w3_b);
    dfree(c.sh_w2_a); dfree(c.sh_w2_b);
    dfree(c.wo_b_a);  dfree(c.wo_b_b);
    dfree(c.wq_b_a);  dfree(c.wq_b_b);
  }
  dfree(tap_h23); dfree(tap_h27); dfree(tap_h31); dfree(tap_h35);
  dfree(p1_x); dfree(saved_pre24); dfree(saved_q_pe);
  dfree(c_cat); dfree(c_h27); dfree(c_h31); dfree(c_t27); dfree(c_t31); dfree(c_z); dfree(c_draw);
  dfree(lora_tmp); dfree(lora_split); dfree(wo_bf16); dfree(sh_dw1); dfree(sh_dw3); dfree(sh_h_out);
  loaded = false;
}

void LoopAdapter::load(const std::string& safetensors_path, int tp_rank) {
  free_all();
  rank = tp_rank;
  path = safetensors_path;

  if (const char* e = getenv("DSGB10_LOOP_ALPHA")) alpha = (float)std::atof(e);
  if (const char* e = getenv("DSGB10_LOOP_ADAPTIVE_K")) adaptive_k = std::atoi(e);
  if (const char* e = getenv("DSGB10_LOOP_MAX_ROWS")) max_rows = std::atoi(e);
  if (const char* e = getenv("DSGB10_LOOP_SPEC_P1")) spec_p1 = std::atoi(e) != 0;

  uint64_t base = 0;
  auto hdr = parse_st_header(safetensors_path, base);
  std::ifstream f(safetensors_path, std::ios::binary);
  if (!f) die("loop_adapter: cannot reopen %s", safetensors_path.c_str());

  // 1. Connector weights (replicated)
  {
    auto raw_sw = read_bf16(f, base, hdr, "connector.stream_w", {4, 4});
    std::vector<float> swf(16);
    for (int t = 0; t < 4; ++t) {
      float mx = -1e30f, vals[4];
      for (int h = 0; h < 4; ++h) {
        vals[h] = u16_bf_to_f32(raw_sw[t * 4 + h]);
        if (vals[h] > mx) mx = vals[h];
      }
      float sum = 0.f;
      for (int h = 0; h < 4; ++h) { vals[h] = std::exp(vals[h] - mx); sum += vals[h]; }
      for (int h = 0; h < 4; ++h) swf[t * 4 + h] = vals[h] / sum;
    }
    sw = upload_f32(swf);
  }
  t_gs   = upload_tanh_gate(read_bf16(f, base, hdr, "connector.gs",    {4, kDim}));
  t_gm27 = upload_tanh_gate(read_bf16(f, base, hdr, "connector.gm_27", {4, kDim}));
  t_gm31 = upload_tanh_gate(read_bf16(f, base, hdr, "connector.gm_31", {4, kDim}));
  t_gm35 = upload_tanh_gate(read_bf16(f, base, hdr, "connector.gm_35", {4, kDim}));
  t_e1   = upload_tanh_gate(read_bf16(f, base, hdr, "connector.e_1",   {1, 4, kDim}));

  a_main     = upload_bf16(read_bf16(f, base, hdr, "connector.A_main.weight",     {kRe, 2 * kDim}));
  b_main     = upload_bf16(read_bf16(f, base, hdr, "connector.B.weight",          {kDim, kRe}));
  tap27_down = upload_bf16(read_bf16(f, base, hdr, "connector.tap27_down.weight", {kRtap, kDim}));
  tap27_up   = upload_bf16(read_bf16(f, base, hdr, "connector.tap27_up.weight",   {kRe, kRtap}));
  tap31_down = upload_bf16(read_bf16(f, base, hdr, "connector.tap31_down.weight", {kRtap, kDim}));
  tap31_up   = upload_bf16(read_bf16(f, base, hdr, "connector.tap31_up.weight",   {kRe, kRtap}));

  // 2. Per-Core-layer TP-sharded LoRA weights (L24..35); B matrices stored transposed [rank][N]
  for (int i = 0; i < kCoreCount; ++i) {
    const int L = kCoreStart + i;
    const std::string p = "core_loras." + std::to_string(L) + ".";
    CoreLora& c = core[i];

    // shared_w1, shared_w3: A [16, 5120] rep, B [2304, 16] -> slice [576, 16] -> B_T [16, 576]
    c.sh_w1_a = upload_bf16(read_bf16(f, base, hdr, p + "shared_w1.A", {kRShared, kDim}));
    c.sh_w1_b = upload_bf16(transpose_bf16(
        slice_rows(read_bf16(f, base, hdr, p + "shared_w1.B", {2304, kRShared}),
                   kRShared, (size_t)rank * kInterPart, kInterPart),
        kInterPart, kRShared));
    c.sh_w3_a = upload_bf16(read_bf16(f, base, hdr, p + "shared_w3.A", {kRShared, kDim}));
    c.sh_w3_b = upload_bf16(transpose_bf16(
        slice_rows(read_bf16(f, base, hdr, p + "shared_w3.B", {2304, kRShared}),
                   kRShared, (size_t)rank * kInterPart, kInterPart),
        kInterPart, kRShared));

    // shared_w2: A [16, 2304] -> cols [rank*576 .. +576), B [5120, 16] -> B_T [16, 5120]
    c.sh_w2_a = upload_bf16(slice_cols(read_bf16(f, base, hdr, p + "shared_w2.A", {kRShared, 2304}),
                                       kRShared, 2304, (size_t)rank * kInterPart, kInterPart));
    c.sh_w2_b = upload_bf16(transpose_bf16(
        read_bf16(f, base, hdr, p + "shared_w2.B", {kDim, kRShared}), kDim, kRShared));

    // wo_b: A [24, 8192] -> cols [rank*2048 .. +2048), B [5120, 24] -> B_T [24, 5120]
    c.wo_b_a = upload_bf16(slice_cols(read_bf16(f, base, hdr, p + "wo_b.A", {kRWoB, 8192}),
                                      kRWoB, 8192, (size_t)rank * kOPart, kOPart));
    c.wo_b_b = upload_bf16(transpose_bf16(
        read_bf16(f, base, hdr, p + "wo_b.B", {kDim, kRWoB}), kDim, kRWoB));

    // wq_b_nope: L24, L28, L32 only: A [16, 1280] rep, B [28672, 16] -> slice [7168, 16] -> B_T [16, 7168]
    if (L == 24 || L == 28 || L == 32) {
      constexpr size_t kLocNope = (size_t)kHeads * kNopeDim;  // 16 * 448 = 7168
      c.wq_b_a = upload_bf16(read_bf16(f, base, hdr, p + "wq_b_nope.A", {kRWqBNope, kQLora}));
      c.wq_b_b = upload_bf16(transpose_bf16(
          slice_rows(read_bf16(f, base, hdr, p + "wq_b_nope.B", {28672, kRWqBNope}),
                     kRWqBNope, (size_t)rank * kLocNope, kLocNope),
          kLocNope, kRWqBNope));
    }
  }

  // 3. Runtime step buffers (sized for kMaxRows = 64 -> ~17.3 MB total)
  tap_h23     = dalloc_zero<bf16>((size_t)kMaxRows * kHcDim);
  tap_h27     = dalloc_zero<bf16>((size_t)kMaxRows * kHcDim);
  tap_h31     = dalloc_zero<bf16>((size_t)kMaxRows * kHcDim);
  tap_h35     = dalloc_zero<bf16>((size_t)kMaxRows * kHcDim);
  p1_x        = dalloc_zero<bf16>((size_t)kMaxRows * kHcDim);
  saved_pre24 = dalloc_zero<float>((size_t)kMaxRows * kHc);
  saved_q_pe  = dalloc_zero<bf16>((size_t)kLoopLayers * kMaxRows * kHeads * kRopeDim);

  c_cat  = dalloc_zero<bf16>((size_t)kMaxRows * 2 * kDim);
  c_h27  = dalloc_zero<bf16>((size_t)kMaxRows * kDim);
  c_h31  = dalloc_zero<bf16>((size_t)kMaxRows * kDim);
  c_t27  = dalloc_zero<bf16>((size_t)kMaxRows * kRtap);
  c_t31  = dalloc_zero<bf16>((size_t)kMaxRows * kRtap);
  c_z    = dalloc_zero<bf16>((size_t)kMaxRows * kRe);
  c_draw = dalloc_zero<float>((size_t)kMaxRows * kDim);

  lora_tmp   = dalloc_zero<bf16>((size_t)kMaxRows * 64);
  lora_split = dalloc_zero<float>((size_t)20 * kMaxRows * 64);  // 320 KB
  wo_bf16    = dalloc_zero<bf16>((size_t)kMaxRows * kOPart);
  sh_dw1     = dalloc_zero<float>((size_t)kMaxRows * kInterPart);
  sh_dw3     = dalloc_zero<float>((size_t)kMaxRows * kInterPart);
  sh_h_out   = dalloc_zero<bf16>((size_t)kMaxRows * kInterPart);

  CUDA_CHECK(cudaDeviceSynchronize());
  loaded = true;
  if (rank == 0) {
    std::fprintf(stderr,
                 "loop_adapter: loaded dsv41_r7 (%s) alpha=%.3f adaptive_k=%d max_rows=%d spec_p1=%d\n",
                 safetensors_path.c_str(), alpha, adaptive_k, max_rows, (int)spec_p1);
  }
}

void LoopAdapter::run_connector(int R, bf16* h_in_out, cudaStream_t st) const {
  prepare_connector(R, st);
  finish_connector(R, h_in_out, st);
}

void LoopAdapter::prepare_connector(int R, cudaStream_t st) const {
  const int rg = (R + 7) / 8;
  k_conn_collapse<<<dim3(4, R), 256, 0, st>>>(tap_h23, tap_h27, tap_h31, tap_h35, sw, c_cat, c_h27, c_h31);
  k_tap2731_down_splitk<4><<<dim3(4, kRtap / 8, 2 * rg), 256, 0, st>>>(
      c_h27, tap27_down, c_h31, tap31_down, lora_split, R, rg);
  k_tap2731_reduce<4><<<dim3((R * kRtap + 127) / 128, 2), 128, 0, st>>>(lora_split, c_t27, c_t31, R);
  k_conn_z<<<dim3(kRe / 8, rg), 256, 0, st>>>(c_cat, a_main, c_t27, tap27_up, c_t31, tap31_up, c_z, R);
  k_conn_b<<<dim3(kDim / 8, rg), 256, 0, st>>>(c_z, b_main, c_draw, R);
}

void LoopAdapter::finish_connector(int R, bf16* h_in_out, cudaStream_t st) const {
  k_conn_epilogue<<<dim3(4, R), 256, 0, st>>>(tap_h23, tap_h27, tap_h31, tap_h35, c_draw,
                                              t_gs, t_gm27, t_gm31, t_gm35, t_e1, h_in_out);
}

void LoopAdapter::save_q_pe(int L, int R, const bf16* q, cudaStream_t st) const {
  bf16* dst = saved_q_pe + (size_t)(L - kCoreStart) * kMaxRows * kHeads * kRopeDim;
  k_save_q_pe_vec<<<R, 128, 0, st>>>(q, dst);
}

void LoopAdapter::restore_q_pe(int L, int R, bf16* q, cudaStream_t st) const {
  const bf16* src = saved_q_pe + (size_t)(L - kCoreStart) * kMaxRows * kHeads * kRopeDim;
  k_restore_q_pe_vec<<<R, 128, 0, st>>>(src, q);
}

void LoopAdapter::apply_wq_b_nope(int L, int R, const bf16* q_lora_bf16, bf16* q, cudaStream_t st) const {
  if (L != 24 && L != 28 && L != 32) return;
  const CoreLora& c = core[L - kCoreStart];
  const int rg = (R + 7) / 8;
  constexpr int N = kHeads * kNopeDim;  // 7168
  k_lora_a_splitk<5, kRWqBNope><<<dim3(5, kRWqBNope / 8, rg), 256, 0, st>>>(
      q_lora_bf16, c.wq_b_a, lora_split, R, kQLora);
  k_lora_b_from_split<5, kRWqBNope, 3><<<dim3((N + 127) / 128, rg), 128, 0, st>>>(
      lora_split, c.wq_b_b, q, R, N, kScaleWqB);
}

void LoopAdapter::apply_wo_b_stage1(int L, int R, const bf16* wo_a_bf16, cudaStream_t st) const {
  if (L < kCoreStart || L >= kCoreEnd) return;
  const CoreLora& c = core[L - kCoreStart];
  const int rg = (R + 7) / 8;
  k_lora_a_splitk<8, kRWoB><<<dim3(8, kRWoB / 8, rg), 256, 0, st>>>(
      wo_a_bf16, c.wo_b_a, lora_split, R, kOPart);
}

void LoopAdapter::apply_wo_b_stage2(int L, int R, bf16* part, cudaStream_t st) const {
  if (L < kCoreStart || L >= kCoreEnd) return;
  const CoreLora& c = core[L - kCoreStart];
  const int rg = (R + 7) / 8;
  k_lora_b_from_split<8, kRWoB, 0><<<dim3((kDim + 127) / 128, rg), 128, 0, st>>>(
      lora_split, c.wo_b_b, part, R, kDim, kScaleWoB);
}

void LoopAdapter::apply_wo_b(int L, int R, const bf16* wo_a_bf16, bf16* part, cudaStream_t st) const {
  apply_wo_b_stage1(L, R, wo_a_bf16, st);
  apply_wo_b_stage2(L, R, part, st);
}

void LoopAdapter::compute_sh_w13(int L, int R, const bf16* y_normed, cudaStream_t st) const {
  if (L < kCoreStart || L >= kCoreEnd) return;
  const CoreLora& c = core[L - kCoreStart];
  const int rg = (R + 7) / 8;
  float* sp1 = lora_split;
  float* sp3 = lora_split + (size_t)kMaxRows * kRShared * 20;
  k_sh13_a_splitk<20><<<dim3(20, kRShared / 8, rg), 256, 0, st>>>(
      y_normed, c.sh_w1_a, c.sh_w3_a, sp1, sp3, R);
  k_sh13_b_from_split<20><<<dim3(kInterPart / 64, rg, 2), 64, 0, st>>>(
      sp1, sp3, c.sh_w1_b, c.sh_w3_b, sh_dw1, sh_dw3, R, kScaleShared);
}

void LoopAdapter::apply_sh_w2(int L, int R, float* ymoe, cudaStream_t st) const {
  if (L < kCoreStart || L >= kCoreEnd) return;
  const CoreLora& c = core[L - kCoreStart];
  const int rg = (R + 7) / 8;
  k_lora_a_splitk<4, kRShared><<<dim3(4, kRShared / 8, rg), 256, 0, st>>>(
      sh_h_out, c.sh_w2_a, lora_split, R, kInterPart);
  k_lora_b_from_split<4, kRShared, 1><<<dim3((kDim + 127) / 128, rg), 128, 0, st>>>(
      lora_split, c.sh_w2_b, ymoe, R, kDim, kScaleShared);
}

void LoopAdapter::blend_x(int R, const bf16* x_p1, bf16* x_p2, cudaStream_t st) const {
  const int total = R * kHcDim;
  k_blend_x<<<(total + 255) / 256, 256, 0, st>>>(x_p1, x_p2, total, alpha);
}

}  // namespace model
