// blas_sgemm.cpp - time cblas_sgemm from a tuned BLAS for comparison with your kernels (MIT).
// Linux (OpenBLAS): c++ -O2 -std=c++17 blas_sgemm.cpp -o blas_sgemm -lopenblas
//   thread count: OPENBLAS_NUM_THREADS=1 ./blas_sgemm 1024
// macOS (Accelerate): c++ -O2 -std=c++17 -DACCELERATE_NEW_LAPACK blas_sgemm.cpp -o blas_sgemm -framework Accelerate
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include "bench.h"

int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : 1024;
  std::vector<float> A((size_t)n * n), B((size_t)n * n), C((size_t)n * n);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  for (auto& x : A) x = U(rng);
  for (auto& x : B) x = U(rng);
  auto s = bench::run([&] {
    // C = 1.0 * A * B + 0.0 * C, all row-major, no transposes, leading dimension n
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A.data(), n, B.data(), n, 0.0f, C.data(), n);
    bench::do_not_optimize(C[0]);
  }, 2, 7);
  std::printf("blas,%d,lib,%.3f,%.3f,%.2f,-\n", n, s.median_ms, s.p90_ms, 2.0 * n * n * (double)n / (s.median_ms * 1e6));
}
