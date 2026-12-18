// spsc_ring.cpp - single-producer single-consumer lock-free ring buffer (MIT).
// The producer publishes with a release store of `head`; the consumer reads it with an acquire
// load, which guarantees it also sees the slot contents written before the store.
// Build: c++ -O2 -std=c++17 -pthread spsc_ring.cpp -o spsc_ring
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

template <class T>
class SpscRing {
 public:
  explicit SpscRing(size_t pow2) : buf_(pow2), mask_(pow2 - 1) {}
  bool try_push(const T& v) {
    size_t h = head_.load(std::memory_order_relaxed);             // only the producer writes head
    if (h - tail_.load(std::memory_order_acquire) == buf_.size()) return false;  // full
    buf_[h & mask_] = v;
    head_.store(h + 1, std::memory_order_release);                // publish the slot
    return true;
  }
  bool try_pop(T& out) {
    size_t t = tail_.load(std::memory_order_relaxed);             // only the consumer writes tail
    if (t == head_.load(std::memory_order_acquire)) return false; // empty
    out = buf_[t & mask_];
    tail_.store(t + 1, std::memory_order_release);                // free the slot
    return true;
  }
 private:
  std::vector<T> buf_;
  size_t mask_;
  alignas(128) std::atomic<size_t> head_{0};  // separate lines: no false sharing (Day 15)
  alignas(128) std::atomic<size_t> tail_{0};
};

int main() {
  const long N = 20'000'000;
  SpscRing<long> r(1024);
  long sum = 0;
  auto t0 = std::chrono::steady_clock::now();
  std::thread cons([&] { long v; for (long i = 0; i < N;) if (r.try_pop(v)) { sum += v; ++i; } });
  for (long i = 0; i < N;) if (r.try_push(i)) ++i;
  cons.join();
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  bool ok = sum == N * (N - 1) / 2;
  std::printf("%ld items, sum %s, %.1f M items/s\n", N, ok ? "OK" : "WRONG", N / s / 1e6);
  return ok ? 0 : 1;
}
