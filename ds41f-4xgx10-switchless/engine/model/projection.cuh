// Small-row, tiled FP8 projections for the TP=4 DeepSeek V4.1 Flash layout.
// Every split uses the generic GEMV's 64-column steps in the same order.
// This code only runs for the fixed shapes below and at most eight rows.
#pragma once
#include "kernels/common.cuh"

namespace dsk::gb10 {
namespace {

struct ProjSegments {
  Fp8Seg a, b;
};

__device__ __forceinline__ uint4 read_weight(const uint8_t* p) {
  uint4 w;
  asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(p));
  return w;
}

// Activations are produced by the preceding grid. Keep these reads after
// griddepcontrol.wait and on the coherent path even for restrict-qualified
// pointers. Non-coherent loads are reserved for immutable model weights.
__device__ __forceinline__ uint16_t read_scale(const uint8_t* p) {
  uint16_t s;
  asm volatile("ld.global.ca.u16 %0, [%1];" : "=h"(s) : "l"(p) : "memory");
  return s;
}

__device__ __forceinline__ uint2 read_activation(const uint8_t* p) {
  uint2 v;
  asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
  return v;
}

template <int K>
struct Shape {
  static_assert(K == 1280 || K == 2048 || K == 5120);
  static constexpr int splits = K == 2048 ? 16 : 8;
  // At 1280, adjacent splits have two and three steps. Assign the pair to one
  // warp, keeping separate accumulators and shared-memory slots for both.
  static constexpr int fold = K == 1280 ? 2 : 1;
  static constexpr int threads = 32 * splits / fold;
  static constexpr int steps = (K / 64) * fold / splits;
  static_assert(steps * splits == (K / 64) * fold && threads >= 64);
};

template <int K>
__global__ void __launch_bounds__(Shape<K>::threads)
project(const uint8_t* __restrict__ x, const uint8_t* __restrict__ xs, int rows, ProjSegments segs) {
  constexpr int splits = Shape<K>::splits, fold = Shape<K>::fold, steps = Shape<K>::steps, kb = K / 32;
  __shared__ __align__(8) float partial[splits][64];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int first = 8 * blockIdx.x;
  const bool second = first >= segs.a.N;
  const int n = second ? first - segs.a.N : first;
  const Fp8Seg& s = second ? segs.b : segs.a;
  const int p0 = warp * steps;
  // Only immutable model data can be loaded before the programmatic dependency.
  const uint8_t* w = s.W + n * K + 16 * lane + 512 * p0;
  uint4 b[steps];
#pragma unroll
  for (int u = 0; u < steps; ++u) b[u] = read_weight(w + 512 * u);
  const uint8_t* sw = s.S + (n / 32) * kb;
  uint16_t sb[steps];
#pragma unroll
  for (int u = 0; u < steps; ++u) sb[u] = __ldg(reinterpret_cast<const uint16_t*>(sw + 2 * (p0 + u)));
  pdl_launch_dependents();
  pdl_wait();

  const bool live = g < rows;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* xr = x + (live ? g : 0) * K + off + 64 * p0;
  const uint8_t* sr = xs + (live ? g : 0) * kb + 2 * p0;
  uint2 a[steps][2];
  uint16_t sa[steps];
#pragma unroll
  for (int u = 0; u < steps; ++u) {
    sa[u] = live && !(lane & 1) ? read_scale(sr + 2 * u) : 0x7f7f;
#pragma unroll
    for (int h = 0; h < 2; ++h)
      a[u][h] = live ? read_activation(xr + 64 * u + 32 * h) : make_uint2(0, 0);
  }
#pragma unroll
  for (int f = 0; f < fold; ++f) {
    float acc[4] = {};
#pragma unroll
    for (int u = f * steps / fold; u < (f + 1) * steps / fold; ++u) {
      const uint4 v = b[u];
      const bool lo = t < 2;
      const uint32_t r0 = __shfl_xor_sync(~0u, lo ? v.z : v.x, 2);
      const uint32_t r1 = __shfl_xor_sync(~0u, lo ? v.w : v.y, 2);
      mma_e4m3_e4m3(acc, a[u][0].x, 0, a[u][0].y, 0, lo ? v.x : r0, lo ? v.y : r1, sa[u] & 255, sb[u] & 255);
      mma_e4m3_e4m3(acc, a[u][1].x, 0, a[u][1].y, 0, lo ? r0 : v.z, lo ? r1 : v.w, sa[u] >> 8, sb[u] >> 8);
    }
    *reinterpret_cast<float2*>(&partial[warp * fold + f][2 * lane]) = make_float2(acc[0], acc[1]);
  }
  __syncthreads();
  if (tid < rows * 8) {
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < splits; ++j) v += partial[j][tid];
    s.y[(tid / 8) * s.N + n + (tid & 7)] = __float2bfloat16_rn(v);
  }
}

// Inputs are the engine's aligned, tiled segments with N a multiple of 8.
template <int K>
void launch(const uint8_t* x, const uint8_t* xs, int rows, const Fp8Seg* s, int n, cudaStream_t st) {
  const ProjSegments segs{s[0], n == 2 ? s[1] : Fp8Seg{}};
  const dim3 grid((segs.a.N + segs.b.N) / 8), block(Shape<K>::threads);
  launch_pdl(project<K>, grid, block, 0, st, true, x, xs, rows, segs);
}
}  // namespace
}  // namespace dsk::gb10
