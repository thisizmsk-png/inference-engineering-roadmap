// triad.cpp - STREAM-style triad a[i] = b[i] + s*c[i], single and multi-threaded (MIT).
// Bytes counted per element: read b, read c, write a = 12 bytes (ignores write-allocate traffic).
// Build: c++ -O3 -std=c++17 -pthread triad.cpp -o triad     Run: ./triad [threads]
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "bench.h"

int main(int argc, char** argv) {
  const size_t n = 1u << 26;  // 64 Mi floats per array = 256 MiB each, far larger than any cache
  int max_t = argc > 1 ? std::atoi(argv[1]) : (int)std::thread::hardware_concurrency();
  std::vector<float> a(n), b(n, 1.f), c(n, 2.f);
  printf("threads,median_ms,GB_per_s\n");
  for (int t = 1; t <= max_t; t *= 2) {
    auto s = bench::run([&] {
      std::vector<std::thread> pool;
      for (int k = 0; k < t; ++k)
        pool.emplace_back([&, k] {
          size_t lo = n * k / t, hi = n * (k + 1) / t;
          for (size_t i = lo; i < hi; ++i) a[i] = b[i] + 3.f * c[i];
        });
      for (auto& th : pool) th.join();
      bench::do_not_optimize(a[n / 2]);
    }, 1, 5);
    printf("%d,%.2f,%.1f\n", t, s.median_ms, 12.0 * n / (s.median_ms * 1e6));
  }
  return 0;
}
