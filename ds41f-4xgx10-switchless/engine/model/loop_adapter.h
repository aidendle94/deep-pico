// dsv41_r7 (v6.4) Pass-1-Frozen R=2 Looping Adapter for DeepSeek-V4.1-Flash-1017 on 4x DGX Spark (TP=4).
// - Prefill: 100% untouched stock (0% overhead).
// - Decode Pass 1: 100% stock; snapshots taps {H_23, H_27, H_31, H_35}, pre_mix_24, and pre-RoPE q_pe^(1) for L24..39.
// - Decode Pass 2: Fused CUDA PassIndexedConnector -> L24..39 strictly Read-Only on Pass-1 SWA KV,
//   restored q_pe^(1), reused Pass-1 Top-512 indices (L24/28/32/36 skip indexers), and exact BF16/FP32 CoreLoRA
//   on wo_b, shared_experts.{w1,w2,w3} (L24..35), and wq_b_nope[:448] (L24, 28, 32) with 0 extra RoCE collectives.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

#include "model/config.h"

namespace model {

struct LoopAdapter {
  using bf16 = __nv_bfloat16;

  static constexpr int kCoreStart = 24;
  static constexpr int kCoreEnd = 36;    // exclusive: L24..35 (12 Core layers)
  static constexpr int kCodaEnd = 40;    // exclusive: L36..39 (4 Coda layers)
  static constexpr int kCoreCount = kCoreEnd - kCoreStart;   // 12
  static constexpr int kLoopLayers = kCodaEnd - kCoreStart;  // 16
  static constexpr int kRe = 384;
  static constexpr int kRtap = 64;
  static constexpr int kRShared = 16;
  static constexpr int kRWoB = 24;
  static constexpr int kRWqBNope = 16;
  static constexpr int kNopeDim = 448;
  static constexpr int kRopeDim = 64;
  static constexpr float kRhoMax = 0.35f;
  static constexpr float kScaleShared = 2.0f / kRShared;   // 0.125
  static constexpr float kScaleWoB = 2.0f / kRWoB;         // 1/12
  static constexpr float kScaleWqB = 1.0f / kRWqBNope;     // 0.0625

  bool loaded = false;
  int rank = 0;
  float alpha = 1.0f;           // DSGB10_LOOP_ALPHA (0.0 = bit-exact stock; 1.0 = full Pass 2)
  int adaptive_k = 0;           // DSGB10_LOOP_ADAPTIVE_K (>0: use 40L T=1 fast path when R >= adaptive_k)
  int max_rows = 0;             // DSGB10_LOOP_MAX_ROWS (>0: use 40L T=1 fast path when R > max_rows)
  bool spec_p1 = false;         // DSGB10_LOOP_SPEC_P1 (0: DSpark reads Pass-2 H37..39; 1: Pass-1 H37..39)
  std::string path;

  // Connector weights (replicated on all 4 ranks)
  float* sw = nullptr;          // [4][4] softmax(stream_w)
  float* t_gs = nullptr;        // [4][5120] tanh(gs)
  float* t_gm27 = nullptr;      // [4][5120] tanh(gm_27)
  float* t_gm31 = nullptr;      // [4][5120] tanh(gm_31)
  float* t_gm35 = nullptr;      // [4][5120] tanh(gm_35)
  float* t_e1 = nullptr;        // [4][5120] tanh(e_1)
  bf16* a_main = nullptr;       // [384][10240]
  bf16* b_main = nullptr;       // [5120][384]
  bf16* tap27_down = nullptr;   // [64][5120]
  bf16* tap27_up = nullptr;     // [384][64]
  bf16* tap31_down = nullptr;   // [64][5120]
  bf16* tap31_up = nullptr;     // [384][64]

  // Per-Core-layer TP-sharded LoRA weights (index i = L - 24, i in 0..11)
  // Note: B matrices are stored transposed [rank][N] on device for 100% coalesced warp loads.
  struct CoreLora {
    bf16 *sh_w1_a = nullptr, *sh_w1_b = nullptr;  // A [16][5120] rep, B_T [16][576] col-sharded
    bf16 *sh_w3_a = nullptr, *sh_w3_b = nullptr;  // A [16][5120] rep, B_T [16][576] col-sharded
    bf16 *sh_w2_a = nullptr, *sh_w2_b = nullptr;  // A [16][576] row-sharded, B_T [16][5120] rep
    bf16 *wo_b_a = nullptr, *wo_b_b = nullptr;    // A [24][2048] row-sharded, B_T [24][5120] rep
    bf16 *wq_b_a = nullptr, *wq_b_b = nullptr;    // L24/28/32 only: A [16][1280] rep, B_T [16][7168] col-sharded
  };
  CoreLora core[kCoreCount];

  // Runtime step buffers (allocated once at load, sized for kMaxRows = 64 -> ~17.3 MB total)
  bf16 *tap_h23 = nullptr, *tap_h27 = nullptr, *tap_h31 = nullptr, *tap_h35 = nullptr;  // [kMaxRows][kHcDim]
  bf16 *p1_x = nullptr;             // [kMaxRows][kHcDim] (only needed if 0 < alpha < 1)
  float *saved_pre24 = nullptr;     // [kMaxRows][kHc]
  bf16 *saved_q_pe = nullptr;       // [kLoopLayers][kMaxRows][kHeads][kRopeDim]
  // Connector scratch
  bf16 *c_cat = nullptr;            // [kMaxRows][2 * kDim]
  bf16 *c_h27 = nullptr;            // [kMaxRows][kDim]
  bf16 *c_h31 = nullptr;            // [kMaxRows][kDim]
  bf16 *c_t27 = nullptr;            // [kMaxRows][kRtap]
  bf16 *c_t31 = nullptr;            // [kMaxRows][kRtap]
  bf16 *c_z = nullptr;              // [kMaxRows][kRe]
  float *c_draw = nullptr;          // [kMaxRows][kDim]
  // LoRA scratch
  bf16 *lora_tmp = nullptr;         // [kMaxRows][64]
  float *lora_split = nullptr;      // [20][kMaxRows][64] (deterministic FP32 split-K partials)
  bf16 *wo_bf16 = nullptr;          // [kMaxRows][kOPart]
  float *sh_dw1 = nullptr;          // [kMaxRows][kInterPart]
  float *sh_dw3 = nullptr;          // [kMaxRows][kInterPart]
  bf16 *sh_h_out = nullptr;         // [kMaxRows][kInterPart]

  ~LoopAdapter();

  void load(const std::string& safetensors_path, int tp_rank);
  void free_all();

  bool active_for(int R, bool batch_graph = false) const {
    if (!loaded || alpha <= 0.0f) return false;
    if (!batch_graph && adaptive_k > 0 && R >= adaptive_k) return false;
    if (max_rows > 0 && R > max_rows) return false;
    return true;
  }

  // Fused PassIndexedConnector: (tap_h23, tap_h35, tap_h27, tap_h31) -> H_in (x)
  void run_connector(int R, bf16* h_in_out, cudaStream_t st) const;
  // prepare reads the four frozen taps and writes connector scratch and lora_split.
  // finish must wait for prepare and for the last use of the pass-one residual.
  void prepare_connector(int R, cudaStream_t st) const;
  void finish_connector(int R, bf16* h_in_out, cudaStream_t st) const;

  // Pass-1 / Pass-2 RoPE slice q_pe save & restore (L in 24..39)
  void save_q_pe(int L, int R, const bf16* q, cudaStream_t st) const;
  void restore_q_pe(int L, int R, bf16* q, cudaStream_t st) const;

  // Pass-2 CoreLoRAs (L in 24..35; wq_b_nope only on 24, 28, 32)
  void apply_wq_b_nope(int L, int R, const bf16* q_lora_bf16, bf16* q, cudaStream_t st) const;
  void apply_wo_b_stage1(int L, int R, const bf16* wo_a_bf16, cudaStream_t st) const;
  void apply_wo_b_stage2(int L, int R, bf16* part, cudaStream_t st) const;
  void apply_wo_b(int L, int R, const bf16* wo_a_bf16, bf16* part, cudaStream_t st) const;
  void compute_sh_w13(int L, int R, const bf16* y_normed, cudaStream_t st) const;
  void apply_sh_w2(int L, int R, float* ymoe, cudaStream_t st) const;

  // Optional 0 < alpha < 1 blend on final 4-stream x
  void blend_x(int R, const bf16* x_p1, bf16* x_p2, cudaStream_t st) const;
};

}  // namespace model
