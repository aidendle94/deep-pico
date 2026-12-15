#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common/check.h"
#include "model/loop_adapter.h"

using bf16 = __nv_bfloat16;

static std::vector<uint16_t> load_bin_u16(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) die("open %s", p.c_str());
  size_t n = f.tellg();
  f.seekg(0);
  std::vector<uint16_t> v(n / 2);
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}
static std::vector<float> load_bin_f32(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) die("open %s", p.c_str());
  size_t n = f.tellg();
  f.seekg(0);
  std::vector<float> v(n / 4);
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}
static float bf_to_f(uint16_t u) {
  uint32_t b = (uint32_t)u << 16;
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}
static void check_vec(const char* name, const std::vector<float>& got, const std::vector<float>& ref) {
  if (got.size() != ref.size()) die("%s size mismatch %zu vs %zu", name, got.size(), ref.size());
  double dot = 0, ng = 0, nr = 0, max_abs = 0, mae = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    double g = got[i], r = ref[i];
    dot += g * r;
    ng += g * g;
    nr += r * r;
    double e = std::abs(g - r);
    mae += e;
    if (e > max_abs) max_abs = e;
  }
  double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-30);
  std::printf("  %-18s cos=%.8f  max_abs=%.6f  mae=%.6f\n", name, cos, max_abs, mae / got.size());
  if (!(cos > 0.9999)) die("%s FAILED cos=%.8f", name, cos);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "Usage: loop_adapter_test <fixture-directory> <adapter.safetensors>\n");
    return 2;
  }
  const std::string dir = argv[1];
  const std::string st_path = argv[2];
  const int R = 8;

  // Load inputs
  auto h23_h = load_bin_u16(dir + "/h23.bf16");
  auto h27_h = load_bin_u16(dir + "/h27.bf16");
  auto h31_h = load_bin_u16(dir + "/h31.bf16");
  auto h35_h = load_bin_u16(dir + "/h35.bf16");
  auto ql_h  = load_bin_u16(dir + "/q_lora.bf16");
  auto woa_h = load_bin_u16(dir + "/wo_a.bf16");
  auto yn_h  = load_bin_u16(dir + "/y_norm.bf16");
  auto shh_h = load_bin_u16(dir + "/sh_h.bf16");

  // References
  auto ref_hin = load_bin_f32(dir + "/ref_h_in.f32");
  auto ref_dq  = load_bin_f32(dir + "/ref_dq_nope.f32");
  auto ref_dwo = load_bin_f32(dir + "/ref_dwo_b.f32");
  auto ref_dw1 = load_bin_f32(dir + "/ref_dw1.f32");
  auto ref_dw3 = load_bin_f32(dir + "/ref_dw3.f32");
  auto ref_dw2 = load_bin_f32(dir + "/ref_dw2.f32");

  // Accumulate TP=4 results across all 4 ranks
  std::vector<float> got_hin(R * model::kHcDim, 0.f);
  std::vector<float> got_dq(R * 64 * 448, 0.f);
  std::vector<float> got_dwo(R * model::kDim, 0.f);
  std::vector<float> got_dw1(R * 2304, 0.f);
  std::vector<float> got_dw3(R * 2304, 0.f);
  std::vector<float> got_dw2(R * model::kDim, 0.f);

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));

  for (int rk = 0; rk < 4; ++rk) {
    model::LoopAdapter ad;
    ad.load(st_path, rk);

    // 1. Connector (replicated, test on rank 0)
    if (rk == 0) {
      CUDA_CHECK(cudaMemcpy(ad.tap_h23, h23_h.data(), h23_h.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ad.tap_h27, h27_h.data(), h27_h.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ad.tap_h31, h31_h.data(), h31_h.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ad.tap_h35, h35_h.data(), h35_h.size() * 2, cudaMemcpyHostToDevice));
      bf16* d_hin = nullptr;
      CUDA_CHECK(cudaMalloc(&d_hin, (size_t)R * model::kHcDim * 2));
      ad.run_connector(R, d_hin, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint16_t> out_u16(R * model::kHcDim);
      CUDA_CHECK(cudaMemcpy(out_u16.data(), d_hin, out_u16.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < out_u16.size(); ++i) got_hin[i] = bf_to_f(out_u16[i]);

      // Latency benchmark for R=1 and R=8
      for (int br : {1, 8}) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        for (int it = 0; it < 10; ++it) ad.run_connector(br, d_hin, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaEventRecord(e0, st));
        for (int it = 0; it < 100; ++it) ad.run_connector(br, d_hin, st);
        CUDA_CHECK(cudaEventRecord(e1, st));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  Connector timing (R=%d): %.1f us\n", br, ms * 10.0f);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
      }
      cudaFree(d_hin);
    }

    // 2. wq_b_nope (L24, col-sharded heads 16*rk..+16)
    {
      bf16 *d_ql = nullptr, *d_q = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ql, ql_h.size() * 2));
      CUDA_CHECK(cudaMalloc(&d_q, (size_t)R * 16 * 512 * 2));
      CUDA_CHECK(cudaMemset(d_q, 0, (size_t)R * 16 * 512 * 2));
      CUDA_CHECK(cudaMemcpy(d_ql, ql_h.data(), ql_h.size() * 2, cudaMemcpyHostToDevice));
      ad.apply_wq_b_nope(24, R, d_ql, d_q, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint16_t> q_u16(R * 16 * 512);
      CUDA_CHECK(cudaMemcpy(q_u16.data(), d_q, q_u16.size() * 2, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        for (int h = 0; h < 16; ++h) {
          for (int d = 0; d < 448; ++d) {
            got_dq[((size_t)r * 64 + (rk * 16 + h)) * 448 + d] = bf_to_f(q_u16[((size_t)r * 16 + h) * 512 + d]);
          }
          for (int d = 448; d < 512; ++d) {
            if (q_u16[((size_t)r * 16 + h) * 512 + d] != 0) die("q_pe touched!");
          }
        }
      }
      cudaFree(d_ql); cudaFree(d_q);
    }

    // 3. wo_b (L24, row-sharded input cols 2048*rk..+2048, partial sums summed across ranks)
    {
      std::vector<uint16_t> loc(R * 2048);
      for (int r = 0; r < R; ++r)
        std::memcpy(&loc[r * 2048], &woa_h[r * 8192 + rk * 2048], 2048 * 2);
      bf16 *d_part = nullptr;
      CUDA_CHECK(cudaMalloc(&d_part, (size_t)R * model::kDim * 2));
      CUDA_CHECK(cudaMemset(d_part, 0, (size_t)R * model::kDim * 2));
      CUDA_CHECK(cudaMemcpy(ad.wo_bf16, loc.data(), loc.size() * 2, cudaMemcpyHostToDevice));
      ad.apply_wo_b(24, R, ad.wo_bf16, d_part, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<uint16_t> p_u16(R * model::kDim);
      CUDA_CHECK(cudaMemcpy(p_u16.data(), d_part, p_u16.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < p_u16.size(); ++i) got_dwo[i] += bf_to_f(p_u16[i]);
      cudaFree(d_part);
    }

    // 4. shared_w1, shared_w3 (L24, col-sharded 576*rk..+576)
    {
      bf16* d_yn = nullptr;
      CUDA_CHECK(cudaMalloc(&d_yn, yn_h.size() * 2));
      CUDA_CHECK(cudaMemcpy(d_yn, yn_h.data(), yn_h.size() * 2, cudaMemcpyHostToDevice));
      ad.compute_sh_w13(24, R, d_yn, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> w1(R * 576), w3(R * 576);
      CUDA_CHECK(cudaMemcpy(w1.data(), ad.sh_dw1, w1.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(w3.data(), ad.sh_dw3, w3.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        std::memcpy(&got_dw1[r * 2304 + rk * 576], &w1[r * 576], 576 * 4);
        std::memcpy(&got_dw3[r * 2304 + rk * 576], &w3[r * 576], 576 * 4);
      }
      cudaFree(d_yn);
    }

    // 5. shared_w2 (L24, row-sharded 576*rk..+576, summed across ranks)
    {
      std::vector<uint16_t> loc(R * 576);
      for (int r = 0; r < R; ++r)
        std::memcpy(&loc[r * 576], &shh_h[r * 2304 + rk * 576], 576 * 2);
      float* d_ym = nullptr;
      CUDA_CHECK(cudaMalloc(&d_ym, (size_t)R * model::kDim * 4));
      CUDA_CHECK(cudaMemset(d_ym, 0, (size_t)R * model::kDim * 4));
      CUDA_CHECK(cudaMemcpy(ad.sh_h_out, loc.data(), loc.size() * 2, cudaMemcpyHostToDevice));
      ad.apply_sh_w2(24, R, d_ym, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> ym(R * model::kDim);
      CUDA_CHECK(cudaMemcpy(ym.data(), d_ym, ym.size() * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < ym.size(); ++i) got_dw2[i] += ym[i];
      cudaFree(d_ym);
    }
  }

  std::printf("=== CUDA vs PyTorch connector.py parity (R=%d, TP=4) ===\n", R);
  check_vec("PassIndexedConn", got_hin, ref_hin);
  check_vec("L24.wq_b_nope",   got_dq,  ref_dq);
  check_vec("L24.wo_b (TP4)",  got_dwo, ref_dwo);
  check_vec("L24.shared_w1",   got_dw1, ref_dw1);
  check_vec("L24.shared_w3",   got_dw3, ref_dw3);
  check_vec("L24.shared_w2",   got_dw2, ref_dw2);
  std::printf("ALL LOOP ADAPTER PARITY TESTS PASSED!\n");
  return 0;
}
