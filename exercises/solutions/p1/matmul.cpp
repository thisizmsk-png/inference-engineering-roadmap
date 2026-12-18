// matmul.cpp - P1 reference solution: five single-precision matmul variants (MIT).
//
// C[M x N] = A[M x K] * B[K x N], all row-major, square sizes for simplicity.
// Build:  c++ -O3 -march=native -std=c++17 -pthread matmul.cpp -o matmul
//         (Apple silicon: use -mcpu=native instead of -march=native)
// Run:    ./matmul <naive|ikj|blocked|threads|micro|micro_threads|all> <N> [threads]
// Output: CSV rows  variant,n,threads,median_ms,p90_ms,gflops,max_abs_err
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "bench.h"

using Mat = std::vector<float>;

static void naive(const float* A, const float* B, float* C, int n, int r0, int r1) {
  for (int i = r0; i < r1; ++i)
    for (int j = 0; j < n; ++j) {
      float acc = 0.f;
      for (int k = 0; k < n; ++k) acc += A[i * n + k] * B[k * n + j];  // B walked by column: stride n
      C[i * n + j] = acc;
    }
}

static void ikj(const float* A, const float* B, float* C, int n, int r0, int r1) {
  for (int i = r0; i < r1; ++i) {
    float* c = C + i * n;
    std::fill(c, c + n, 0.f);
    for (int k = 0; k < n; ++k) {
      float a = A[i * n + k];
      const float* b = B + k * n;               // B walked by row: stride 1, vectorizable
      for (int j = 0; j < n; ++j) c[j] += a * b[j];
    }
  }
}

// Cache blocking: work on BS x BS tiles so the B tile stays in cache while it is reused.
static void blocked(const float* A, const float* B, float* C, int n, int r0, int r1, int BS = 64) {
  for (int i = r0; i < r1; ++i) std::fill(C + i * n, C + i * n + n, 0.f);
  for (int ii = r0; ii < r1; ii += BS)
    for (int kk = 0; kk < n; kk += BS)
      for (int jj = 0; jj < n; jj += BS) {
        int ie = std::min(ii + BS, r1), ke = std::min(kk + BS, n), je = std::min(jj + BS, n);
        for (int i = ii; i < ie; ++i)
          for (int k = kk; k < ke; ++k) {
            float a = A[i * n + k];
            const float* b = B + k * n;
            float* c = C + i * n;
            for (int j = jj; j < je; ++j) c[j] += a * b[j];
          }
      }
}

// Register blocking: an MR x NR block of C lives in local accumulators for a whole K panel.
// B is packed so the micro-kernel reads it with stride 1.
constexpr int MR = 4, NR = 16, KC = 256, NC = 256;

static inline void micro_kernel(const float* A, int lda, const float* Bp, float* C, int ldc, int kc) {
  float acc[MR][NR] = {};
  for (int k = 0; k < kc; ++k) {
    const float* b = Bp + k * NR;
    for (int i = 0; i < MR; ++i) {
      float a = A[i * lda + k];
      for (int j = 0; j < NR; ++j) acc[i][j] += a * b[j];
    }
  }
  for (int i = 0; i < MR; ++i)
    for (int j = 0; j < NR; ++j) C[i * ldc + j] += acc[i][j];
}

static void micro(const float* A, const float* B, float* C, int n, int r0, int r1) {
  for (int i = r0; i < r1; ++i) std::fill(C + i * n, C + i * n + n, 0.f);
  std::vector<float> Bp((size_t)KC * NC);
  for (int jc = 0; jc < n; jc += NC)
    for (int kc = 0; kc < n; kc += KC) {
      int kb = std::min(KC, n - kc), nb = std::min(NC, n - jc);
      // pack B[kc:kc+kb, jc:jc+nb] as nb/NR panels, each kb x NR contiguous
      for (int jr = 0; jr < nb; jr += NR)
        for (int k = 0; k < kb; ++k)
          std::memcpy(&Bp[(size_t)jr * kb + k * NR], &B[(size_t)(kc + k) * n + jc + jr], NR * sizeof(float));
      for (int i = r0; i < r1; i += MR)
        for (int jr = 0; jr < nb; jr += NR)
          micro_kernel(A + (size_t)i * n + kc, n, &Bp[(size_t)jr * kb], C + (size_t)i * n + jc + jr, n, kb);
    }
}

using Fn = void (*)(const float*, const float*, float*, int, int, int);

static void parallel_rows(Fn f, const float* A, const float* B, float* C, int n, int threads, int align) {
  std::vector<std::thread> pool;
  int rows = n / align;  // split in units of `align` rows so micro-kernel blocks stay whole
  for (int t = 0; t < threads; ++t) {
    int r0 = (int)((long)rows * t / threads) * align, r1 = (int)((long)rows * (t + 1) / threads) * align;
    pool.emplace_back([=] { f(A, B, C, n, r0, r1); });
  }
  for (auto& th : pool) th.join();
}

static float max_abs_diff(const Mat& x, const Mat& y) {
  float m = 0;
  for (size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs(x[i] - y[i]));
  return m;
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s <variant|all> <n> [threads]\n", argv[0]); return 1; }
  std::string which = argv[1];
  int n = std::atoi(argv[2]);
  int threads = argc > 3 ? std::atoi(argv[3]) : (int)std::max(1u, std::thread::hardware_concurrency());
  if (n % NR != 0 || n % MR != 0) { std::fprintf(stderr, "n must be a multiple of %d\n", NR); return 1; }

  Mat A((size_t)n * n), B((size_t)n * n), C((size_t)n * n), ref((size_t)n * n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  for (auto& x : A) x = U(rng);
  for (auto& x : B) x = U(rng);
  ikj(A.data(), B.data(), ref.data(), n, 0, n);  // reference result

  struct V { const char* name; Fn f; bool par; };
  V vars[] = {{"naive", naive, false}, {"ikj", ikj, false}, {"blocked", [](const float* a, const float* b, float* c, int n, int r0, int r1) { blocked(a, b, c, n, r0, r1); }, false},
              {"threads", [](const float* a, const float* b, float* c, int n, int r0, int r1) { blocked(a, b, c, n, r0, r1); }, true},
              {"micro", micro, false}, {"micro_threads", micro, true}};
  std::printf("variant,n,threads,median_ms,p90_ms,gflops,max_abs_err\n");
  for (auto& v : vars) {
    if (which != "all" && which != v.name) continue;
    if (which == "all" && std::string(v.name) == "naive" && n > 1024) continue;  // too slow
    int th = v.par ? threads : 1;
    auto s = bench::run([&] {
      if (v.par) parallel_rows(v.f, A.data(), B.data(), C.data(), n, th, MR);
      else v.f(A.data(), B.data(), C.data(), n, 0, n);
      bench::do_not_optimize(C[0]);
    }, 1, n <= 512 ? 7 : 3);
    double gflops = 2.0 * n * n * (double)n / (s.median_ms * 1e6);
    std::printf("%s,%d,%d,%.3f,%.3f,%.2f,%.2e\n", v.name, n, th, s.median_ms, s.p90_ms, gflops, max_abs_diff(C, ref));
  }
  return 0;
}
