// false_sharing.cpp - two threads increment two different counters (MIT).
// Packed: the counters share one cache line. Padded: each counter has its own line.
// Build: c++ -O2 -std=c++17 -pthread false_sharing.cpp -o false_sharing
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

struct Packed { std::atomic<long> a{0}; std::atomic<long> b{0}; };
struct Padded { alignas(128) std::atomic<long> a{0}; alignas(128) std::atomic<long> b{0}; };  // 128 covers 64- and 128-byte lines

template <class S>
double run() {
  S s;
  const long N = 50'000'000;
  auto t0 = std::chrono::steady_clock::now();
  std::thread t1([&] { for (long i = 0; i < N; ++i) s.a.fetch_add(1, std::memory_order_relaxed); });
  std::thread t2([&] { for (long i = 0; i < N; ++i) s.b.fetch_add(1, std::memory_order_relaxed); });
  t1.join(); t2.join();
  auto t3 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t3 - t0).count();
}

int main() {
  double p = run<Packed>(), q = run<Padded>();
  std::printf("same cache line: %.0f ms\nseparate lines : %.0f ms\nratio: %.1fx\n", p, q, p / q);
}
