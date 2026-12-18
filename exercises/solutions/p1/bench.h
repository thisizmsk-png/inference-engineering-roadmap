// bench.h - a tiny, honest timing harness (C++17, header-only, MIT).
// Usage:
//   auto s = bench::run([&]{ work(); }, /*warmup=*/2, /*reps=*/10);
//   printf("median %.3f ms  p90 %.3f ms\n", s.median_ms, s.p90_ms);
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace bench {

struct Stats {
  double min_ms, median_ms, p90_ms, max_ms, mean_ms, stdev_ms;
  int reps;
};

// Prevents the compiler from deleting a computation whose result is unused.
template <class T>
inline void do_not_optimize(T const& value) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r,m"(value) : "memory");
#else
  volatile auto sink = value; (void)sink;
#endif
}

inline void clobber_memory() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : : "memory");
#endif
}

// Nearest-rank percentile of an already sorted vector, p in [0, 100].
inline double percentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) return 0.0;
  size_t rank = (size_t)std::ceil(p / 100.0 * sorted.size());
  if (rank < 1) rank = 1;
  return sorted[std::min(rank, sorted.size()) - 1];
}

template <class F>
Stats run(F&& fn, int warmup = 2, int reps = 10) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> t;
  t.reserve(reps);
  for (int i = 0; i < reps; ++i) {
    auto a = std::chrono::steady_clock::now();
    fn();
    clobber_memory();
    auto b = std::chrono::steady_clock::now();
    t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
  }
  std::sort(t.begin(), t.end());
  double mean = 0;
  for (double x : t) mean += x;
  mean /= t.size();
  double var = 0;
  for (double x : t) var += (x - mean) * (x - mean);
  double sd = t.size() > 1 ? std::sqrt(var / (t.size() - 1)) : 0.0;
  return {t.front(), percentile(t, 50), percentile(t, 90), t.back(), mean, sd, reps};
}

}  // namespace bench
