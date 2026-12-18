// pool_latency.cpp - Day 34 lab: a thread pool fed by an open-loop load generator (MIT).
// Requests arrive as a Poisson process at rate lambda; each needs an exponentially distributed
// amount of CPU work (mean 200 us). Latency = finish time - arrival time, so queueing counts.
// Build: c++ -O2 -std=c++17 -pthread pool_latency.cpp -o pool_latency
// Run:   ./pool_latency [workers]     (prints p50/p90/p99 at increasing utilization)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include "bounded_queue.h"

using Clock = std::chrono::steady_clock;
struct Job { Clock::time_point arrival; double work_us; };

static void spin_for_us(double us) {  // burn CPU for `us` microseconds (simulated model work)
  auto end = Clock::now() + std::chrono::duration<double, std::micro>(us);
  while (Clock::now() < end) {}
}

static double pct(std::vector<double>& v, double p) {
  std::sort(v.begin(), v.end());
  size_t r = (size_t)std::ceil(p / 100.0 * v.size());
  return v[std::max<size_t>(r, 1) - 1];
}

int main(int argc, char** argv) {
  int W = argc > 1 ? std::atoi(argv[1]) : 4;
  const double mean_work_us = 200.0;
  const int N = 20000;
  std::printf("workers=%d mean_service=%.0fus requests=%d\n", W, mean_work_us, N);
  std::printf("utilization,offered_rps,p50_ms,p90_ms,p99_ms,max_ms\n");
  for (double util : {0.3, 0.5, 0.7, 0.8, 0.9, 0.95}) {
    double lambda = util * W / (mean_work_us * 1e-6);  // arrivals per second
    BoundedQueue<Job> q(100000);
    std::vector<double> lat;
    lat.reserve(N);
    std::mutex lat_mu;
    std::vector<std::thread> workers;
    for (int w = 0; w < W; ++w)
      workers.emplace_back([&] {
        while (auto j = q.pop()) {
          spin_for_us(j->work_us);
          double ms = std::chrono::duration<double, std::milli>(Clock::now() - j->arrival).count();
          std::lock_guard<std::mutex> lk(lat_mu);
          lat.push_back(ms);
        }
      });
    std::mt19937_64 rng(7);
    std::exponential_distribution<double> gap(lambda), work(1.0 / mean_work_us);
    auto next = Clock::now();
    for (int i = 0; i < N; ++i) {  // open loop: arrivals do not wait for completions
      next += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(gap(rng)));
      while (Clock::now() < next) {}
      q.push(Job{next, work(rng)});  // timestamp = scheduled arrival (avoids coordinated omission)
    }
    q.close();
    for (auto& t : workers) t.join();
    std::printf("%.2f,%.0f,%.2f,%.2f,%.2f,%.2f\n", util, lambda, pct(lat, 50), pct(lat, 90), pct(lat, 99), pct(lat, 100));
  }
}
