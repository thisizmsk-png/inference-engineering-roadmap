// schedule.cpp - static vs dynamic work partitioning on uneven work (MIT).
// Row i of a lower-triangular job costs ~i units, so equal row ranges give unequal work.
// Build: c++ -O2 -std=c++17 -pthread schedule.cpp -o schedule     Run: ./schedule [threads]
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include "bench.h"

static const int ROWS = 4000;
static double row_work(int i) {               // cost grows linearly with i
  double s = 0;
  for (int k = 0; k < i * 200; ++k) s += std::sqrt((double)k + i);
  return s;
}

int main(int argc, char** argv) {
  int T = argc > 1 ? std::atoi(argv[1]) : (int)std::thread::hardware_concurrency();
  std::vector<double> out(ROWS);
  auto stat = bench::run([&] {                 // static: thread t gets rows [t*R/T, (t+1)*R/T)
    std::vector<std::thread> p;
    for (int t = 0; t < T; ++t)
      p.emplace_back([&, t] { for (int i = ROWS * t / T; i < ROWS * (t + 1) / T; ++i) out[i] = row_work(i); });
    for (auto& th : p) th.join();
  }, 1, 5);
  auto dyn = bench::run([&] {                  // dynamic: threads grab chunks of 16 rows from a shared counter
    std::atomic<int> next{0};
    std::vector<std::thread> p;
    for (int t = 0; t < T; ++t)
      p.emplace_back([&] {
        for (int start; (start = next.fetch_add(16)) < ROWS;)
          for (int i = start; i < std::min(start + 16, ROWS); ++i) out[i] = row_work(i);
      });
    for (auto& th : p) th.join();
  }, 1, 5);
  bench::do_not_optimize(out[ROWS - 1]);
  std::printf("threads=%d static=%.1f ms dynamic=%.1f ms speedup=%.2fx\n", T, stat.median_ms, dyn.median_ms, stat.median_ms / dyn.median_ms);
}
