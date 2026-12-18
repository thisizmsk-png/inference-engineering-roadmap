// gemv.cpp - y = W x with W [rows x cols] row-major, float32 (MIT).
// Two inner loops: one accumulator (a dependent chain; without -ffast-math the compiler may not
// reorder float adds, so it cannot vectorize the reduction) and eight independent accumulators.
// Build: c++ -O3 -march=native -std=c++17 gemv.cpp -o gemv   (Apple silicon: -mcpu=native)
// Run:   ./gemv 4096 4096
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "bench.h"

static float dot1(const float* w, const float* x, int n) {
  float acc = 0.f;
  for (int c = 0; c < n; ++c) acc += w[c] * x[c];
  return acc;
}

static float dot8(const float* w, const float* x, int n) {  // n must be a multiple of 8
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int c = 0; c < n; c += 8)
    for (int k = 0; k < 8; ++k) a[k] += w[c + k] * x[c + k];
  return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}

int main(int argc, char** argv) {
  int rows = argc > 1 ? std::atoi(argv[1]) : 4096, cols = argc > 2 ? std::atoi(argv[2]) : 4096;
  if (cols % 8) { std::fprintf(stderr, "cols must be a multiple of 8\n"); return 1; }
  std::vector<float> W((size_t)rows * cols, 0.5f), x(cols, 1.f), y(rows);
  double flops = 2.0 * rows * cols, bytes = 4.0 * rows * cols + 4.0 * cols + 4.0 * rows;
  for (int variant = 1; variant <= 8; variant += 7) {
    auto s = bench::run([&] {
      for (int r = 0; r < rows; ++r)
        y[r] = variant == 1 ? dot1(&W[(size_t)r * cols], x.data(), cols) : dot8(&W[(size_t)r * cols], x.data(), cols);
      bench::do_not_optimize(y[0]);
    }, 2, 10);
    std::printf("accumulators=%d rows=%d cols=%d median=%.3f ms  %.2f GFLOP/s  %.1f GB/s  intensity=%.3f FLOP/byte\n",
                variant, rows, cols, s.median_ms, flops / (s.median_ms * 1e6), bytes / (s.median_ms * 1e6), flops / bytes);
  }
}
