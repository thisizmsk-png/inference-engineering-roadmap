// queue_test.cpp - 4 producers, 4 consumers through BoundedQueue; checks nothing is lost (MIT).
// Build: c++ -O2 -std=c++17 -pthread queue_test.cpp -o queue_test
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#include "bounded_queue.h"

int main() {
  const int P = 4, C = 4, N = 250000;  // items per producer
  BoundedQueue<long> q(1024);
  std::atomic<long> sum{0}, count{0};
  auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> prod, cons;
  for (int c = 0; c < C; ++c)
    cons.emplace_back([&] { while (auto v = q.pop()) { sum += *v; ++count; } });
  for (int p = 0; p < P; ++p)
    prod.emplace_back([&, p] { for (long i = 0; i < N; ++i) q.push((long)p * N + i); });
  for (auto& t : prod) t.join();
  q.close();
  for (auto& t : cons) t.join();
  auto t1 = std::chrono::steady_clock::now();
  long n = (long)P * N, expect = n * (n - 1) / 2;
  double s = std::chrono::duration<double>(t1 - t0).count();
  std::printf("items %ld, sum %s, %.2f M items/s\n", count.load(), sum == expect ? "OK" : "WRONG", count / s / 1e6);
  return sum == expect ? 0 : 1;
}
