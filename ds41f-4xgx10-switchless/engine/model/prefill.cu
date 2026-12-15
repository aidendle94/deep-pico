// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/state.h"

namespace model {

using namespace detail;

// DSGB10_FAST_PROJ=1 enables the small projection kernels on this rank at startup.
static void project_bf16(const bf16* x, int n, const uint8_t* w, int cols, float* y, bool round, cudaStream_t st) {
  static const bool fast = [] {
    const char* v = std::getenv("DSGB10_FAST_PROJ");
    return v && v[0] == '1' && v[1] == 0;
  }();
  if (fast && dsk::project_bf16_p(x, n, w, cols, kDim, y, round, st)) return;
  dsk::gemm_bf16_p(x, n, w, cols, kDim, y, st);
  if (round) ops::round_bf16(y, (size_t)n * cols, st);
}

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), M4 = 4 * Q;  // CED replays 128 rows
  p.cap = M, p.Q = Q;
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  p.wpf = dalloc<float>((size_t)Q * kIdxHeads);
  p.iq = dalloc<bf16>((size_t)Q * kIdxQ);
  p.part = dalloc<bf16>((size_t)M4 * kDim);
  p.qa = dalloc<bf16>((size_t)M4 * kQLora);
  p.kvx = dalloc<bf16>((size_t)M4 * kHead);
  p.qr = dalloc<bf16>((size_t)M * kQLora);
  // Between layers 19 and 20 this buffer is also the local replay staging area.
  p.q = dalloc<bf16>(std::max((size_t)M * kQ, (size_t)Q * kCedRow / sizeof(bf16)));
  p.o = dalloc<bf16>((size_t)M * kQ);
  p.ckvf = dalloc<float>((size_t)M4 * kHead);
  p.cscf = dalloc<float>((size_t)M4 * kHead);
  p.rwts = dalloc<float>((size_t)M4 * kTopK);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>((size_t)M4 * kDim);
  p.ys = dalloc<uint8_t>((size_t)M4 * kDim / 32);
  p.qq = dalloc<uint8_t>((size_t)M * kQLora);
  p.qs = dalloc<uint8_t>((size_t)M * kQLora / 32);
  p.oq = dalloc<uint8_t>((size_t)M * kOPart);
  p.os = dalloc<uint8_t>((size_t)M * kOPart / 32);
  p.oqa = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.osa = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.gath = dalloc<uint8_t>((size_t)comm::kMaxAgSegs * kRanks * kDim * 2);
  p.lin_kv = dalloc<uint8_t>((size_t)(M + 127 * nslots) * kHead);
  p.lin_sc = dalloc<uint8_t>((size_t)(M + 127 * nslots) * kHead / 32);
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.ridx = dalloc<int>((size_t)M4 * kTopK);
  p.counters = dalloc<int>(Q);
  p.topk_mine = dalloc<int>((size_t)Q * kIdxTopk);
  for (auto& t : p.topk) t = dalloc<int>((size_t)M4 * kIdxTopk);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  p.keys = dalloc<uint16_t>(std::max((size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8));
  p.bkeys = dalloc<uint16_t>((size_t)kIdxBatch * kstride / 8);
  p.iqf = dalloc<uint8_t>((size_t)Q * kIdxHeads * 64);
  p.iqsc = dalloc<uint32_t>((size_t)Q * kIdxHeads);
  p.iqw = dalloc<float>((size_t)Q * kIdxHeads);
  p.topkey = dalloc<uint16_t>((size_t)Q * kIdxTopk);
  p.poolkey = dalloc<uint16_t>((size_t)Q * kPoolBlocks);
  p.moe_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, kExperts));
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
  }
  p.tok_h = halloc<int32_t>(M);
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;  // one rank may own every cell
  for (int set = 0; set < 2; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = halloc<uint8_t>(seg);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>(4);
  p.e_wait = halloc<uint64_t>(4);
  p.e_gath = dalloc<uint8_t>(kRanks * seg);
  p.e_xq = dalloc<uint8_t>((size_t)Q * kEngramK);
  p.e_xs = dalloc<uint8_t>((size_t)Q * kEngramK / 32);
  p.e_kv = dalloc<bf16>((size_t)kRanks * Q * kEngramN);
  p.e_part = dalloc<uint8_t>((size_t)kRanks * Q * kEngramPartBytes);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
    g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, g.wob, (size_t)kDim * kOPart},
                               {w.sob, g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1) / 1073741824.0, free1 / 1073741824.0);
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  if (p.pack) {
    // Hash in each request's own history, never across a boundary.
    size_t off = 0;
    for (int i = 0; i < p.pieces; ++i) {
      const PackedPrompt& f = p.pack[i];
      use_slot(f.slot);
      engram::hash_positions(*emap, hist.data(), nullptr, f.start, f.rows, p.ids[set].data() + off);
      off += (size_t)f.rows * 2 * kEngramCols;
    }
  } else {
    if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
    engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  }
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered), then every rank's quarter of the
// keys and the value with every rank's weights (one GEMM of four segments), the partial dots in the
// decode step's per-rank pieces, and the combine summing them in rank order.
void Model::Impl::engram_apply_p(int L, int M, int set) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
  comm::allgather(ch, p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
  const int n = p.n;
  if (n == 0) return;
  ops::engram_pack(p.e_gath, p.e_off[set][e] + (size_t)p.r0 * kEngramCols, n, p.e_xq, p.e_xs, st);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
  dsk::gemm_fp8_p(p.e_xq, p.e_xs, n, seg, kRanks, kEngramK, st);
  for (int r = 0; r < kRanks; ++r)
    ops::engram_partial(p.x, p.e_kv + (size_t)r * p.Q * kEngramN, w.e_w, r, n, p.e_part + (size_t)r * n * kEngramPartBytes,
                        st);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  b.x_out = U(p.yraw);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y), b.xq = p.yq + (size_t)p.r0 * kDim, b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    dsk::gemm_fp8_p(p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * kQLora / 32, n, &qs, 1, kQLora, st);
    project_bf16(p.y, n, w.p_wproj, kIdxHeads, p.wpf, true, st);
    // The queries share a projection. Key selection stays inside the
    // sequence, including the candidate pool reused across index layers.
    auto select = [&](int j, int rows, int end) {
      const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
      const auto* iq = U(p.iq) + (size_t)j * kIdxQ;
      const float* wp = p.wpf + (size_t)j * kIdxHeads;
      const int* pos = p.pos + r0 + j;
      int* mine = p.topk_mine + (size_t)j * kIdxTopk;
      int* pool = p.pool + (size_t)j * kPoolBlocks;
      if (reindex(L)) {
        attn::IndexScan sc;
        sc.blocks = pool;
        sc.nblocks = kPoolBlocks;
        const attn::IndexSel top{kIdxTopk, mine, p.topkey, kIdxTopk};
        attn::index_fused(iq, wp, pos, rope_yarn, rows, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                          kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
      } else {
        const int max_scan =
            std::min(kstride, (end / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
        const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
        attn::index_q_prep(iq, wp, pos, rope_yarn, q, nullptr, rows, st);
        dsk::index_topk_p(q, pos, rows, ratio, ik, max_scan, kIdxBatch, p.keys, kstride, kIdxTopk, mine,
                          p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, pool, p.poolkey, st);
      }
    };
    if (!p.pack) select(0, n, a + M);
    else {
      int off = 0;
      for (int i = 0; i < p.pieces; ++i) {
        const auto& f = p.pack[i];
        const int count = p.piece_rows(i);
        const int lo = std::max(r0, off), hi = std::min(r0 + n, off + count);
        if (hi > lo) {
          use_slot(f.slot);
          select(lo - r0, hi - lo, f.start + f.rows);
        }
        off += count;
      }
    }
  }
  comm::allgather(ch, p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin) {
  Prefill& p = *pf;
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    uint8_t* rk = ring_kv[L] + slot * kv;
    uint8_t* rs = ring_sc[L] + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  // this rank's rows of wq_a, wkv and the compressor (all of each), then every row by one all-gather
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (ncomp) {
      project_bf16(p.y, n, g.ckv, kHead, p.ckvf + (size_t)r0 * kHead, ncomp == 1, st);
      if (ncomp > 1) project_bf16(p.y, n, g.cgate, kHead, p.cscf + (size_t)r0 * kHead, false, st);
    }
  }
  const comm::AgSeg ag[4] = {{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2},
                             {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                             {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                             {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
  comm::allgather_multi(ch, ag, 2 + ncomp, st);
  // the window: the 127 positions before the chunk (none in the replay), then the chunk's own keys
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  // Work that reads or updates sequence state always uses local positions
  // and the slot's own storage, even if a sequence crosses a rank boundary.
  auto each = [&](auto fn) {
    int off = 0;
    for (int i = 0; i < (p.pack ? p.pieces : 1); ++i) {
      if (p.pack) use_slot(p.pack[i].slot);
      const int rows = p.pack ? p.piece_rows(i) : M;
      const int start = p.pack ? p.pack[i].start + p.pack[i].rows - rows : a;
      const bool trunc = p.replaying && p.pack[i].rows >= kReplay;
      const int lo = p.pack ? (trunc ? start : std::max(0, start - 127)) : base;
      const int at = off + i * 127;
      const attn::Window win{p.lin_kv + (size_t)at * kHead, p.lin_sc + (size_t)at * (kHead / 32), -1, lo};
      fn(off, rows, start, lo, at, trunc, win);
      off += rows;
    }
  };
  each([&](int off, int rows, int start, int lo, int at, bool, attn::Window win) {
    const size_t h = (size_t)off * kHead;
    ring_copy(L, lo, start, lo - at, true);
    attn::kv_write(U(p.kvx) + h, U(w.kv_norm), p.pos + off, tab, win, nullptr, rows, st);
    if (ncomp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf + h, p.cscf + h, p.pos + off, rows, cw,
                            attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
  });
  // queries: q_norm, act_quant, wq_b; the index layers' top-k
  attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
  dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
  if (idx_src(L)) index_p(L, a, M);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  each([&](int off, int rows, int start, int lo, int at, bool trunc, attn::Window win) {
    const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
    const size_t h = (size_t)off * kQ;
    dsk::sparse_attn_p(U(p.q) + h, p.pos + off, rows, tab, win, ckv, tk ? tk + (size_t)off * kmax : nullptr,
                       kmax, w.sink, U(p.o) + h, st, trunc ? start : std::max(win_lo, 0));
    ring_copy(L, std::max(lo, start + rows - attn::kRing), start + rows, lo - at, false);
  });
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }
  // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
  // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
  // the comm stream while this rank's own slice computes. The bf16 partials, added in rank order, are
  // the sums a reduce-scatter of every row's partials gives, for a fifth of its traffic. Then the
  // boundary on this rank's rows: mid and the FFN's input
  dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  // For a short chunk, reading four full wo_b matrices per rank costs more than
  // exchanging the bf16 partials. Project this rank's slice once across all
  // rows. Both paths round each partial to bf16, then add in rank order.
  static const int short_rs = [] {
    const char* v = std::getenv("DSGB10_PF_SHORT_RS");
    return v ? std::atoi(v) : 0;
  }();
  if (M <= short_rs) {
    const dsk::Fp8Seg seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &seg, 1, kOPart, st);
    const size_t rows = (size_t)kRanks * Q;
    if (rows > M)
      CUDA_CHECK(cudaMemsetAsync(p.part + (size_t)M * kDim, 0, (rows - M) * kDim * sizeof(bf16), st));
    comm::reduce_scatter_bulk_bf16(ch, p.part, p.sub, rows * kDim, st);
    if (n > 0)
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    return;
  }
  cs_after(p, st, 0);
  const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                              {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
  comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
  auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
    const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                          p.part + (size_t)k * Q * kDim, kDim};
    dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
  };
  if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
  rs_join(p, st);
  if (n > 0) {
    for (int k = 0; k < kRanks; ++k)
      if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
    dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
    boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}

void Model::Impl::ffn_p(int L, int M) {
  NVTX_RANGE("ffn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (!img_span.empty() && w.gate_bias_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  // every row's act_quant and routes for the MoE
  const comm::AgSeg ag[4] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                             {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
                             {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                             {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
  comm::allgather_multi(ch, ag, 4, st);
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  // the MoE (bucketing, shared expert, up), then down in column groups. Each group's combine and its
  // reduce-scatter by rows (fp32 sums in rank order, rounded to bf16) run as one kernel on the comm
  // stream under the next group's down; for chunks whose combine runs inside the down kernel
  // (moe_prefill_fuses), each group's fp32 outputs are reduce-scattered instead
  dsk::MoePCfg mc;
  mc.phases = 1 | 2 | 4;
  dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
  const bool fuses = dsk::moe_prefill_fuses(M);
  for (int c = 0; c < kColGroups; ++c) {
    mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * kGroupCols, mc.cols = kGroupCols;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    cs_after(p, st, c);
    if (fuses)
      comm::reduce_scatter_rows_f32(ch, p.ymoe + mc.col0, kDim, p.ysum + mc.col0, kDim, Q, kGroupCols, p.cs,
                                    pf_rsb()[2]);
    else
      dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, kGroupCols, p.sub, kDim, p.cs, pf_rsb()[1]);
  }
  rs_join(p, st);
  if (n == 0) return;
  if (fuses) ops::f32_to_bf16(p.ysum, p.sub, n * kDim, st);
  // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
  // layer only the head's collapse
  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
             p.a_comb);
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  if (p.n > 0) {
    project_bf16(p.y, p.n, p.pl[L].ckv, kHead, p.ckvf + (size_t)p.r0 * kHead, true, st);
  }
  const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
  comm::allgather_multi(ch, &ag, 1, st);
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  int off = 0;
  for (int i = 0; i < (p.pack ? p.pieces : 1); ++i) {
    if (p.pack) use_slot(p.pack[i].slot);
    const KvSrc& k = kvs[kv_slot(L)];
    const int rows = p.pack ? p.pack[i].rows : M;
    const size_t h = (size_t)off * kHead;
    attn::compressor_emit(p.ckvf + h, p.cscf + h, p.pos + off, rows, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc},
                          rope_yarn, k.compressed(), k.keys(), nullptr, 0, st);
    off += rows;
  }
}

// Regroup the encoder outputs for a batch of independent suffixes. Only
// the last min(length, 128) positions of each request enter the decoder.
// Copy into idle projection scratch first, since an earlier request's
// destination might overlap a later request's source. The circular slot
// mapping of ced_keep isn't needed: the entire prompt was in this chunk.
static int packed_replay(Prefill& p, int rank, const comm::DevChannel& ch, cudaStream_t st) {
  p.replaying = true;
  int total = 0;
  for (int i = 0; i < p.pieces; ++i) total += p.piece_rows(i);
  const int Q = q_rows(total), r0 = rank * Q, n = std::clamp(total - r0, 0, Q);
  auto* tmp = reinterpret_cast<uint8_t*>(p.q);
  int enc = 0, dec = 0;
  for (int i = 0; i < p.pieces; ++i) {
    const int rows = p.piece_rows(i), start = p.pack[i].rows - rows;
    const int src = enc + start;
    const int begin = std::max(src, p.r0), end = std::min(src + rows, p.r0 + p.n);
    if (begin < end)
      ced_copy(p, p.ced_rows + (size_t)(begin - src) * kCedRow, begin - p.r0, end - begin, true, st);
    comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
    // The sequence can span multiple source ranks. Its rows are consecutive
    // within each source block at the offset relative to its own suffix.
    for (int j = std::max(dec, r0); j < std::min(dec + rows, r0 + n);) {
      const int idx = src + j - dec, owner = idx / p.rq;
      const int count = std::min({dec + rows - j, r0 + n - j, p.rq - idx % p.rq});
      CUDA_CHECK(cudaMemcpyAsync(tmp + (size_t)(j - r0) * kCedRow,
                                  p.ced_gath + ((size_t)owner * kReplay + j - dec) * kCedRow,
                                  (size_t)count * kCedRow, cudaMemcpyDeviceToDevice, st));
      j += count;
    }
    ops::iota(p.pos + dec, p.pack[i].start + start, rows, st);
    enc += p.pack[i].rows;
    dec += rows;
  }
  p.rq = Q, p.r0 = r0, p.n = n;
  if (n > 0) ced_copy(p, tmp, 0, n, false, st);
  return total;
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
  for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
    const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
    int cnt = 1;
    while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
    ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
    i += cnt;
  }
  ops::iota(p.pos, s, M, st);
  for (int L = 20; L < kLayers; ++L) {
    NVTX_RANGE("rep L%02d", L);
    // here x holds this rank's replay rows' layer-L input (DSpark's hidden-state hook, a = s, M = 128)
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, snaps, s);
    ffn_p(L, M);
  }
}

// ---- a chunk ---------------------------------------------------------------------------------------

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced) {
  NVTX_RANGE("chunk a=%d M=%d%s%s", a, M, ced ? " ced" : "", sp ? " sample" : "");
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  if (M < 1 || M > p.cap || a < 0 || (!p.pack && a + M > slot_ctx_[cur_slot])) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if (!p.pack && (int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  // this chunk's Engram lookups, unless prefill_lookup() started them
  int set = -1;
  for (int k = 0; k < 2; ++k)
    if (p.e_pos0[k] == a && p.e_n[k] == M) set = k;
  if (set < 0) {  // after the drain either set is free on the device
    set = 1 - p.e_last;
    prefill_engram(a, M, set);
  }
  p.e_last = set;
  std::vector<std::pair<int, uint8_t*>> snaps;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
  }
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  if (p.pack) {
    int off = 0;
    for (int i = 0; i < p.pieces; ++i) {
      const PackedPrompt& f = p.pack[i];
      use_slot(f.slot);
      std::memcpy(p.tok_h + off, hist.data() + f.start, (size_t)f.rows * 4);
      ops::iota(p.pos + off, f.start, f.rows, st);
      off += f.rows;
    }
  } else {
    std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
  }
  p.a_cur = a;
  if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
    for (int i = 0; i < M; ++i)
      if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  if (!p.pack) ops::iota(p.pos, a, M, st);
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });
  if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
  p.ced_end = ced && !p.pack ? a + M : -1;
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  for (int L = 0; L < (ced ? 20 : kLayers); ++L) {
    NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (spec) spec_prefill_hidden(L, a, M, snap_pos);  // DSpark: main_hidden of the rows its windows take
    if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);  // drafter2: feature dump
    attention_p(L, a, M, snaps);
    if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
    ffn_p(L, M);
  }
  p.e_pos0[set] = -1;  // used
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  int Mh = ced ? kReplay : M;  // rows of the pass the head reads
  if (ced && p.pack) {
    ced_project(M);
    Mh = packed_replay(p, rank, ch, st);
    for (int L = 20; L < kLayers; ++L) {
      if (spec) spec_prefill_hidden(L, 0, Mh, {});
      attention_p(L, 0, Mh, {}, 0);
      ffn_p(L, Mh);
    }
  } else if (ced) {
    ced_project(M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  // After queueing the head, park the CPU for the body of the prefill.
  // The ring proxy and Engram worker run independently. The regular sample
  // sequence check still validates completion, including the last layer.
  static const bool block = getenv("DSGB10_PF_BLOCK") && atoi(getenv("DSGB10_PF_BLOCK")) == 1;
  uint64_t n = ~0ull;
  auto sample_last = [&](int at, int pos, const Sampling& sampling) {
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    const int owner = at / p.rq;
    const int row = rank == owner ? at % p.rq : 0;
    comm::allgather(ch, p.yraw + (size_t)row * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)owner * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[pos] < 0 ? 129264 : hist[pos];  // vision: -1 marks an image position
    next_in(n, 1, pos, &t, sampling);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
    n_steps = n + 1;
  };
  static const bool packed_head = getenv("DSGB10_PF_HEAD") && atoi(getenv("DSGB10_PF_HEAD")) > 0;
  if (p.pack && packed_head && p.pieces > 1) {
    // Each prompt contributes its own final row and sampling parameters.
    // The decode batch head shares the vocabulary weights across these rows.
    static_assert(kQ >= kDim && kMaxSlots <= ops::kMaxSess && kMaxSlots <= kDecodeRows);
    const int R = p.pieces;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    ops::StepIn& in = in_h[n % ops::kInSlots];
    int end = 0;
    for (int i = 0; i < R; ) {
      comm::AgSeg seg[comm::kMaxAgSegs];
      int owner[comm::kMaxAgSegs];
      const int count = std::min(comm::kMaxAgSegs, R - i);
      constexpr size_t bytes = kDim * sizeof(bf16);
      for (int j = 0; j < count; ++j) {
        const int r = i + j;
        const PackedPrompt& f = p.pack[r];
        end += p.piece_rows(r);
        owner[j] = (end - 1) / p.rq;
        const int row = rank == owner[j] ? (end - 1) % p.rq : 0;
        seg[j] = {p.yraw + (size_t)row * kDim, p.gath + j * kRanks * bytes, bytes};
        use_slot(f.slot);
        in.pos[r] = f.start + f.rows - 1;
        in.tokens[r] = hist[in.pos[r]];
        in.slot[r] = cur_unit;
        in.sess[r] = r;
        const auto& z = f.sp;
        in.samp[r] = {z.seed, z.temperature, z.top_p, z.top_k, z.n_top};
      }
      comm::allgather_multi(ch, seg, count, st);
      // The final attention layer has finished reading p.q.
      for (int j = 0; j < count; ++j)
        CUDA_CHECK(cudaMemcpyAsync(p.q + (size_t)(i + j) * kDim, p.gath + (j * kRanks + owner[j]) * bytes,
                                   bytes, cudaMemcpyDeviceToDevice, st));
      i += count;
    }
    for (int r = R; r < kMaxRows; ++r) {
      in.pos[r] = in.pos[R - 1], in.tokens[r] = 0;
      in.slot[r] = in.slot[R - 1], in.sess[r] = R - 1;
    }
    for (int i = R; i < ops::kMaxSess; ++i) in.samp[i] = in.samp[R - 1];
    in.rows = in.nsess = R;
    in.step = (uint32_t)n, in.sbatch = 0;
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(p.q, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(p.q, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st);
    n_steps = n + 1;
    CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
    if (block) CUDA_CHECK(cudaEventSynchronize(ev_pf[2]));
    const ops::SampleOut& o = wait(n);
    for (int i = 0; i < R; ++i) {
      ops::SampleOut& out = p.results[i];
      out.seq = o.seq, out.ctl = o.ctl, out.rows = 1, out.n_top = p.pack[i].sp.n_top;
      out.row[0] = o.row[i];
      std::copy_n(o.top_id[i], out.n_top, out.top_id[0]);
      std::copy_n(o.top_lp[i], out.n_top, out.top_lp[0]);
    }
  } else if (p.pack) {
    // Keep each sampling step unchanged, including the local position and
    // seed. Copy completed samples before their circular buffer is reused.
    int off = 0, got = 0;
    const uint64_t first = n_steps;
    for (int i = 0; i < p.pieces; ++i) {
      if (i >= ops::kOutSlots) {
        p.results[got] = wait(first + got);
        ++got;
      }
      const PackedPrompt& f = p.pack[i];
      use_slot(f.slot);
      off += p.piece_rows(i);
      sample_last(off - 1, f.start + f.rows - 1, f.sp);
      CUDA_CHECK(cudaEventRecord(ev_end[n % ops::kOutSlots], st));
    }
    for (; got < p.pieces; ++got) p.results[got] = wait(first + got);
  } else if (sp) {
    sample_last(Mh - 1, a + M - 1, *sp);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, p.pack ? Mh : M, handle, snap_pos, ced && !p.pack, sp);
  CUDA_CHECK(cudaEventRecord(ev_end[p.pack ? n % ops::kOutSlots : slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  if (block && !p.pack) CUDA_CHECK(cudaEventSynchronize(ev_pf[2]));
  return n;
}

// ---- Model -----------------------------------------------------------------------------------------

std::vector<SampleOut> Model::prefill_packed(const std::vector<PackedPrompt>& batch) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  if (batch.empty() || batch.size() > (size_t)d_->nslots || !d_->img_span.empty() ||
      !feat_dir().empty() || d_->opt.wave_probe) die("model: invalid packed prefill");
  int rows = 0;
  bool replay = false;
  std::vector<bool> used(d_->nslots);
  for (const auto& f : batch) {
    d_->use_slot(f.slot);
    if (used[f.slot] || f.start < 0 || f.rows <= 0 || f.rows > d_->slot_ctx_[f.slot] - f.start ||
        f.start + f.rows != (int)d_->hist.size() || f.rows > p.cap - rows) die("model: invalid packed prompt");
    used[f.slot] = true;
    replay |= f.rows >= kReplay;
    rows += f.rows;
  }
  std::vector<SampleOut> out(batch.size());
  p.e_pos0[0] = p.e_pos0[1] = -1;
  p.pack = batch.data(), p.pieces = (int)batch.size(), p.results = out.data();
  d_->prefill(0, rows, &batch.front().sp, -1, {}, replay);
  p.pack = nullptr, p.pieces = 0, p.results = nullptr, p.replaying = false;
  return out;
}

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  // not the set of the chunk in flight; the other one's chunk has finished (prefill() drains first)
  d_->prefill_engram(a, M, 1 - p.e_last);
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced) {
  return d_->prefill(a, M, sp, handle, snaps, ced);
}

}  // namespace model
