// matmul.cpp - P1 reference solution: five single-precision matmul variants (MIT).
//
// C[M x N] = A[M x K] * B[K x N], all row-major, square sizes for simplicity.
// Build:  c++ -O3 -march=native -std=c++17 -pthread matmul.cpp -o matmul
//         (Apple silicon: use -mcpu=native instead of -march=native)
// Run:    ./matmul <naive|ikj|blocked|threads|micro|micro_threads|all> <N> [threads]
//         ./matmul selftest     (the checker must reject wrong, NaN and partial outputs)
// Output: CSV rows  variant,n,threads,median_ms,p90_ms,gflops,max_abs_err,err_over_tol,ok
// Exit:   0 all checked variants pass, 1 bad arguments, 2 unknown variant, 3 a variant failed its check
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

// Independent oracle: each checked entry is recomputed in double from A and B (no fp32 variant
// is used as the reference). The tolerance is the standard worst-case fp32 dot-product bound,
// |c - c_exact| <= gamma_n * sum_k |a_ik * b_kj| with gamma_n = n*u/(1 - n*u), u = 2^-24,
// so it scales with each entry's own magnitude instead of one global number.
struct Check { double max_abs_err; double worst_ratio; bool finite; bool ok; };

static Check check(const Mat& A, const Mat& B, const Mat& C, int n) {
  const double u = std::ldexp(1.0, -24), gamma = n * u / (1 - n * u);
  std::vector<std::pair<int, int>> idx;
  if ((long)n * n <= 65536) {                       // validation shapes: every entry
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) idx.push_back({i, j});
  } else {                                          // large shapes: fixed random sample + corners
    std::mt19937 r(7);
    std::uniform_int_distribution<int> D(0, n - 1);
    for (int s = 0; s < 4096; ++s) idx.push_back({D(r), D(r)});
    idx.push_back({0, 0}); idx.push_back({0, n - 1}); idx.push_back({n - 1, 0}); idx.push_back({n - 1, n - 1});
  }
  Check c{0, 0, true, true};
  for (auto [i, j] : idx) {
    double exact = 0, mag = 0;
    for (int k = 0; k < n; ++k) {
      double p = (double)A[(size_t)i * n + k] * (double)B[(size_t)k * n + j];
      exact += p; mag += std::fabs(p);
    }
    double got = C[(size_t)i * n + j];
    if (!std::isfinite(got)) { c.finite = false; c.ok = false; continue; }
    double err = std::fabs(got - exact), tol = gamma * mag + 1e-30;
    c.max_abs_err = std::max(c.max_abs_err, err);
    c.worst_ratio = std::max(c.worst_ratio, err / tol);
    if (err > tol) c.ok = false;
  }
  return c;
}

// The checker must reject wrong answers, not just accept right ones.
static int selftest() {
  int n = 64, bad = 0;
  Mat A((size_t)n * n), B((size_t)n * n), C((size_t)n * n);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  for (auto& x : A) x = U(rng);
  for (auto& x : B) x = U(rng);
  auto expect = [&](const char* what, bool want_ok) {
    Check c = check(A, B, C, n);
    bool pass = c.ok == want_ok;
    std::printf("%-44s %s\n", what, pass ? "PASS" : "FAIL");
    bad += !pass;
  };
  naive(A.data(), B.data(), C.data(), n, 0, n);
  expect("correct naive result accepted", true);
  micro(A.data(), B.data(), C.data(), n, 0, n);
  expect("correct micro result accepted", true);
  C[5 * n + 9] += 1e-3f;
  expect("one entry off by 1e-3 rejected", false);
  micro(A.data(), B.data(), C.data(), n, 0, n);
  C[n * n - 1] = NAN;
  expect("NaN entry rejected", false);
  micro(A.data(), B.data(), C.data(), n, 0, n);
  C[0] = INFINITY;
  expect("infinite entry rejected", false);
  micro(A.data(), B.data(), C.data(), n, 0, n);
  for (int j = 0; j < n; ++j) C[3 * n + j] = 0.f;
  expect("one row left unwritten rejected", false);
  std::printf(bad ? "FAILURES\n" : "ALL PASS\n");
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "selftest") return selftest();
  if (argc < 3) { std::fprintf(stderr, "usage: %s <variant|all> <n> [threads] | %s selftest\n", argv[0], argv[0]); return 1; }
  std::string which = argv[1];
  int n = std::atoi(argv[2]);
  int threads = argc > 3 ? std::atoi(argv[3]) : (int)std::max(1u, std::thread::hardware_concurrency());
  if (n <= 0 || n % NR != 0 || n % MR != 0) { std::fprintf(stderr, "n must be a positive multiple of %d\n", NR); return 1; }
  if (threads < 1) { std::fprintf(stderr, "threads must be at least 1\n"); return 1; }

  struct V { const char* name; Fn f; bool par; };
  V vars[] = {{"naive", naive, false}, {"ikj", ikj, false}, {"blocked", [](const float* a, const float* b, float* c, int n, int r0, int r1) { blocked(a, b, c, n, r0, r1); }, false},
              {"threads", [](const float* a, const float* b, float* c, int n, int r0, int r1) { blocked(a, b, c, n, r0, r1); }, true},
              {"micro", micro, false}, {"micro_threads", micro, true}};
  bool known = which == "all";
  for (auto& v : vars) known |= which == v.name;
  if (!known) { std::fprintf(stderr, "unknown variant '%s'\n", which.c_str()); return 2; }

  Mat A((size_t)n * n), B((size_t)n * n), C((size_t)n * n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  for (auto& x : A) x = U(rng);
  for (auto& x : B) x = U(rng);

  int failed = 0;
  std::printf("variant,n,threads,median_ms,p90_ms,gflops,max_abs_err,err_over_tol,ok\n");
  for (auto& v : vars) {
    if (which != "all" && which != v.name) continue;
    if (which == "all" && std::string(v.name) == "naive" && n > 1024) continue;  // too slow
    int th = v.par ? threads : 1;
    std::fill(C.begin(), C.end(), NAN);  // a variant that skips entries cannot inherit old results
    auto s = bench::run([&] {
      if (v.par) parallel_rows(v.f, A.data(), B.data(), C.data(), n, th, MR);
      else v.f(A.data(), B.data(), C.data(), n, 0, n);
      bench::do_not_optimize(C[0]);
    }, 1, n <= 512 ? 7 : 5);
    Check c = check(A, B, C, n);
    double gflops = 2.0 * n * n * (double)n / (s.median_ms * 1e6);
    std::printf("%s,%d,%d,%.3f,%.3f,%.2f,%.2e,%.3f,%d\n", v.name, n, th, s.median_ms, s.p90_ms, gflops,
                c.max_abs_err, c.worst_ratio, c.ok);
    if (!c.ok) {
      std::fprintf(stderr, "FAIL %s n=%d: %s\n", v.name, n, c.finite ? "error above fp32 bound" : "non-finite output");
      ++failed;
    }
  }
  return failed ? 3 : 0;
}
