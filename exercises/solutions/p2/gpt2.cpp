// gpt2.cpp - GPT-2 forward pass in C++17 with a KV cache, mmap-loaded weights and threads (MIT).
//
// Weight file format "IEG2" (written by export_gpt2.py or make_random_weights.py):
//   int32 header[8] = {magic 0x32474549, version 1, n_layer, n_head, d_model, vocab, n_ctx, 0}
//   then float32 tensors, row-major, in this order. Linear weights are stored [out x in], like
//   PyTorch's nn.Linear, so y[j] = b[j] + dot(W[j, :], x) reads one contiguous row per output.
//   (Hugging Face's GPT-2 stores them [in x out] in Conv1D layers; the exporter transposes.)
//   wte[vocab x d], wpe[n_ctx x d],
//   per layer: ln1_w[d] ln1_b[d] attn_w[d x 3d] attn_b[3d] proj_w[d x d] proj_b[d]
//              ln2_w[d] ln2_b[d] fc_w[d x 4d] fc_b[4d] fcproj_w[4d x d] fcproj_b[d]
//   lnf_w[d], lnf_b[d]      (the output head reuses wte: logits = h wte^T)
//
// Build: c++ -O3 -march=native -std=c++17 -pthread gpt2.cpp -o gpt2   (Apple: -mcpu=native)
// Run:   ./gpt2 selftest model.bin          compare cached decode against a full recompute
//        ./gpt2 generate model.bin N t0 t1 ... greedy-generate N tokens after the prompt ids
//        environment variable THREADS sets the thread count (default: all cores);
//        SPAWN=1 starts fresh threads for every matrix-vector product instead of using the
//        persistent pool, to show why the pool matters (Day 62).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct Layer { const float *ln1_w, *ln1_b, *attn_w, *attn_b, *proj_w, *proj_b, *ln2_w, *ln2_b, *fc_w, *fc_b, *fcproj_w, *fcproj_b; };

struct Model {
  int n_layer, n_head, d, vocab, n_ctx;
  const float *wte, *wpe, *lnf_w, *lnf_b;
  std::vector<Layer> layers;
  void* map = nullptr;
  size_t map_bytes = 0;
};

static Model load(const char* path) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror(path); std::exit(1); }
  struct stat st;
  fstat(fd, &st);
  void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);  // pages load lazily on first touch
  close(fd);
  if (p == MAP_FAILED) { perror("mmap"); std::exit(1); }
  const int32_t* h = (const int32_t*)p;
  if (h[0] != 0x32474549 || h[1] != 1) { std::fprintf(stderr, "bad magic/version\n"); std::exit(1); }
  Model m{h[2], h[3], h[4], h[5], h[6], nullptr, nullptr, nullptr, nullptr, {}, p, (size_t)st.st_size};
  const float* f = (const float*)(h + 8);
  auto take = [&](size_t n) { const float* r = f; f += n; return r; };
  size_t d = m.d;
  m.wte = take((size_t)m.vocab * d);
  m.wpe = take((size_t)m.n_ctx * d);
  for (int l = 0; l < m.n_layer; ++l) {
    Layer L;
    L.ln1_w = take(d); L.ln1_b = take(d); L.attn_w = take(d * 3 * d); L.attn_b = take(3 * d);
    L.proj_w = take(d * d); L.proj_b = take(d); L.ln2_w = take(d); L.ln2_b = take(d);
    L.fc_w = take(d * 4 * d); L.fc_b = take(4 * d); L.fcproj_w = take(4 * d * d); L.fcproj_b = take(d);
    m.layers.push_back(L);
  }
  m.lnf_w = take(d); m.lnf_b = take(d);
  if ((const char*)f - (const char*)p != (long)st.st_size) { std::fprintf(stderr, "size mismatch: file is %lld bytes, expected %ld\n", (long long)st.st_size, (long)((const char*)f - (const char*)p)); std::exit(1); }
  return m;
}

static int g_threads = 1;
static bool g_spawn = false;

// A persistent thread pool: workers sleep on a condition variable and wake for each job.
// Starting threads costs tens of microseconds; a decode step runs ~50 matrix-vector products.
struct Pool {
  int T;
  std::vector<std::thread> workers;
  std::mutex mu;
  std::condition_variable wake, done;
  std::function<void(int, int)> job;
  int n = 0, generation = 0, pending = 0;
  bool stop = false;
  explicit Pool(int threads) : T(threads) {
    for (int t = 1; t < T; ++t)
      workers.emplace_back([this, t] {
        int seen = 0;
        for (;;) {
          std::unique_lock<std::mutex> lk(mu);
          wake.wait(lk, [&] { return stop || generation != seen; });
          if (stop) return;
          seen = generation;
          auto fn = job;
          int nn = n;
          lk.unlock();
          fn((int)((long)nn * t / T), (int)((long)nn * (t + 1) / T));
          lk.lock();
          if (--pending == 0) done.notify_one();
        }
      });
  }
  void run(int nn, const std::function<void(int, int)>& fn) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = fn; n = nn; pending = T - 1; ++generation;
    }
    wake.notify_all();
    fn(0, (int)((long)nn / T));  // the calling thread takes slice 0
    std::unique_lock<std::mutex> lk(mu);
    done.wait(lk, [&] { return pending == 0; });
  }
  ~Pool() {
    { std::lock_guard<std::mutex> lk(mu); stop = true; }
    wake.notify_all();
    for (auto& w : workers) w.join();
  }
};
static Pool* g_pool = nullptr;

// Run fn(lo, hi) over [0, n) split into g_threads contiguous ranges.
template <class F>
static void parallel_for(int n, F fn) {
  if (g_threads <= 1 || n < 256) { fn(0, n); return; }
  if (!g_spawn) { g_pool->run(n, fn); return; }
  std::vector<std::thread> pool;
  for (int t = 0; t < g_threads; ++t) pool.emplace_back([&, t] { fn((int)((long)n * t / g_threads), (int)((long)n * (t + 1) / g_threads)); });
  for (auto& th : pool) th.join();
}

// Dot product with eight independent accumulators so it vectorizes (Day 23).
static inline float dot(const float* a, const float* b, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
  float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// y[out] = W[out x in] x[in] + b. Each thread owns a contiguous block of rows of W.
static void linear(const float* x, const float* W, const float* b, float* y, int in, int out) {
  parallel_for(out, [&](int lo, int hi) {
    for (int j = lo; j < hi; ++j) y[j] = (b ? b[j] : 0.f) + dot(W + (size_t)j * in, x, in);
  });
}

static void layernorm(const float* x, const float* w, const float* b, float* y, int d) {
  float mean = 0, var = 0;
  for (int i = 0; i < d; ++i) mean += x[i];
  mean /= d;
  for (int i = 0; i < d; ++i) var += (x[i] - mean) * (x[i] - mean);
  var /= d;
  float inv = 1.f / std::sqrt(var + 1e-5f);
  for (int i = 0; i < d; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static inline float gelu_tanh(float x) {  // GPT-2's "gelu_new"
  const float c = 0.7978845608028654f;    // sqrt(2/pi)
  return 0.5f * x * (1.f + std::tanh(c * (x + 0.044715f * x * x * x)));
}

struct KVCache {
  int n_layer, n_ctx, d;
  std::vector<float> k, v;  // [n_layer][n_ctx][d]
  KVCache(const Model& m) : n_layer(m.n_layer), n_ctx(m.n_ctx), d(m.d), k((size_t)m.n_layer * m.n_ctx * m.d), v(k.size()) {}
  float* K(int l, int t) { return &k[((size_t)l * n_ctx + t) * d]; }
  float* V(int l, int t) { return &v[((size_t)l * n_ctx + t) * d]; }
};

// One decode step: process token `tok` at position `pos`, append its K/V to the cache, return logits.
static void forward_token(const Model& m, KVCache& c, int tok, int pos, std::vector<float>& logits) {
  int d = m.d, H = m.n_head, hd = d / H;
  std::vector<float> x(d), h(d), qkv(3 * d), att(d), tmp(d), ff(4 * d), scores(pos + 1);
  for (int i = 0; i < d; ++i) x[i] = m.wte[(size_t)tok * d + i] + m.wpe[(size_t)pos * d + i];
  for (int l = 0; l < m.n_layer; ++l) {
    const Layer& L = m.layers[l];
    layernorm(x.data(), L.ln1_w, L.ln1_b, h.data(), d);
    linear(h.data(), L.attn_w, L.attn_b, qkv.data(), d, 3 * d);
    std::memcpy(c.K(l, pos), &qkv[d], d * sizeof(float));
    std::memcpy(c.V(l, pos), &qkv[2 * d], d * sizeof(float));
    for (int hh = 0; hh < H; ++hh) {
      const float* q = &qkv[hh * hd];
      float mx = -INFINITY;
      for (int t = 0; t <= pos; ++t) {  // causal: attend to positions 0..pos only
        const float* k = c.K(l, t) + hh * hd;
        float s = 0;
        for (int i = 0; i < hd; ++i) s += q[i] * k[i];
        scores[t] = s / std::sqrt((float)hd);
        mx = std::max(mx, scores[t]);
      }
      float sum = 0;
      for (int t = 0; t <= pos; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
      float* o = &att[hh * hd];
      std::fill(o, o + hd, 0.f);
      for (int t = 0; t <= pos; ++t) {
        const float* v = c.V(l, t) + hh * hd;
        float p = scores[t] / sum;
        for (int i = 0; i < hd; ++i) o[i] += p * v[i];
      }
    }
    linear(att.data(), L.proj_w, L.proj_b, tmp.data(), d, d);
    for (int i = 0; i < d; ++i) x[i] += tmp[i];  // residual
    layernorm(x.data(), L.ln2_w, L.ln2_b, h.data(), d);
    linear(h.data(), L.fc_w, L.fc_b, ff.data(), d, 4 * d);
    for (auto& f : ff) f = gelu_tanh(f);
    linear(ff.data(), L.fcproj_w, L.fcproj_b, tmp.data(), 4 * d, d);
    for (int i = 0; i < d; ++i) x[i] += tmp[i];  // residual
  }
  layernorm(x.data(), m.lnf_w, m.lnf_b, h.data(), d);
  logits.assign(m.vocab, 0.f);
  parallel_for(m.vocab, [&](int lo, int hi) {  // tied output head: logits[v] = h . wte[v]
    for (int v = lo; v < hi; ++v) logits[v] = dot(&m.wte[(size_t)v * d], h.data(), d);
  });
}

// Independent check: full-sequence forward with no cache, causal attention over all T positions.
static std::vector<float> forward_full_last(const Model& m, const std::vector<int>& toks) {
  int d = m.d, H = m.n_head, hd = d / H, T = (int)toks.size();
  std::vector<float> X((size_t)T * d), Hn((size_t)T * d), QKV((size_t)T * 3 * d), A((size_t)T * d), tmp(d), ff(4 * d);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < d; ++i) X[(size_t)t * d + i] = m.wte[(size_t)toks[t] * d + i] + m.wpe[(size_t)t * d + i];
  for (const Layer& L : m.layers) {
    for (int t = 0; t < T; ++t) {
      layernorm(&X[(size_t)t * d], L.ln1_w, L.ln1_b, &Hn[(size_t)t * d], d);
      linear(&Hn[(size_t)t * d], L.attn_w, L.attn_b, &QKV[(size_t)t * 3 * d], d, 3 * d);
    }
    for (int t = 0; t < T; ++t)
      for (int hh = 0; hh < H; ++hh) {
        std::vector<double> s(t + 1);  // double here on purpose: a different numeric path
        double mx = -1e300, sum = 0;
        for (int u = 0; u <= t; ++u) {
          double acc = 0;
          for (int i = 0; i < hd; ++i) acc += (double)QKV[(size_t)t * 3 * d + hh * hd + i] * QKV[(size_t)u * 3 * d + d + hh * hd + i];
          s[u] = acc / std::sqrt((double)hd);
          mx = std::max(mx, s[u]);
        }
        for (int u = 0; u <= t; ++u) { s[u] = std::exp(s[u] - mx); sum += s[u]; }
        for (int i = 0; i < hd; ++i) {
          double o = 0;
          for (int u = 0; u <= t; ++u) o += s[u] / sum * QKV[(size_t)u * 3 * d + 2 * d + hh * hd + i];
          A[(size_t)t * d + hh * hd + i] = (float)o;
        }
      }
    for (int t = 0; t < T; ++t) {
      float* x = &X[(size_t)t * d];
      linear(&A[(size_t)t * d], L.proj_w, L.proj_b, tmp.data(), d, d);
      for (int i = 0; i < d; ++i) x[i] += tmp[i];
      layernorm(x, L.ln2_w, L.ln2_b, &Hn[(size_t)t * d], d);
      linear(&Hn[(size_t)t * d], L.fc_w, L.fc_b, ff.data(), d, 4 * d);
      for (auto& f : ff) f = gelu_tanh(f);
      linear(ff.data(), L.fcproj_w, L.fcproj_b, tmp.data(), 4 * d, d);
      for (int i = 0; i < d; ++i) x[i] += tmp[i];
    }
  }
  std::vector<float> h(d), logits(m.vocab);
  layernorm(&X[(size_t)(T - 1) * d], m.lnf_w, m.lnf_b, h.data(), d);
  for (int v = 0; v < m.vocab; ++v) {
    float s = 0;
    for (int i = 0; i < d; ++i) s += h[i] * m.wte[(size_t)v * d + i];
    logits[v] = s;
  }
  return logits;
}

static int argmax(const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s selftest|generate model.bin [N tokens...]\n", argv[0]); return 1; }
  const char* th = std::getenv("THREADS");
  g_threads = th ? std::max(1, std::atoi(th)) : (int)std::max(1u, std::thread::hardware_concurrency());
  g_spawn = std::getenv("SPAWN") && std::atoi(std::getenv("SPAWN")) == 1;
  Pool pool(g_threads);
  g_pool = &pool;
  Model m = load(argv[2]);
  std::fprintf(stderr, "model: %d layers, %d heads, d=%d, vocab=%d, ctx=%d, %.1f MB, threads=%d\n", m.n_layer, m.n_head, m.d, m.vocab, m.n_ctx, m.map_bytes / 1e6, g_threads);
  std::string mode = argv[1];
  if (mode == "selftest") {
    std::vector<int> toks;
    for (int i = 0; i < std::min(24, m.n_ctx); ++i) toks.push_back((i * 7919 + 13) % m.vocab);
    KVCache c(m);
    std::vector<float> logits;
    for (int t = 0; t < (int)toks.size(); ++t) forward_token(m, c, toks[t], t, logits);
    std::vector<float> ref = forward_full_last(m, toks);
    float maxdiff = 0, maxabs = 0;
    for (int v = 0; v < m.vocab; ++v) { maxdiff = std::max(maxdiff, std::fabs(logits[v] - ref[v])); maxabs = std::max(maxabs, std::fabs(ref[v])); }
    bool ok = maxdiff <= 1e-4f * std::max(1.f, maxabs) && argmax(logits) == argmax(ref);
    std::printf("selftest: max |cached - full| = %.3g (max |logit| %.3g), argmax %d vs %d -> %s\n", maxdiff, maxabs, argmax(logits), argmax(ref), ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
  }
  if (mode == "generate") {
    int n = argc > 3 ? std::atoi(argv[3]) : 20;
    std::vector<int> toks;
    for (int i = 4; i < argc; ++i) toks.push_back(std::atoi(argv[i]));
    if (toks.empty()) toks.push_back(0);
    if ((int)toks.size() + n > m.n_ctx) { std::fprintf(stderr, "prompt + N exceeds context\n"); return 1; }
    KVCache c(m);
    std::vector<float> logits;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < (int)toks.size(); ++t) forward_token(m, c, toks[t], t, logits);  // prefill, one token at a time
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
      int next = argmax(logits);
      std::printf("%d ", next);
      std::fflush(stdout);
      toks.push_back(next);
      forward_token(m, c, next, (int)toks.size() - 1, logits);
    }
    auto t2 = std::chrono::steady_clock::now();
    double pre = std::chrono::duration<double>(t1 - t0).count(), dec = std::chrono::duration<double>(t2 - t1).count();
    std::printf("\nprefill %.1f ms for %zu tokens; decode %.2f ms/token (%.1f tokens/s)\n", pre * 1e3, toks.size() - n, dec * 1e3 / n, n / dec);
    return 0;
  }
  std::fprintf(stderr, "unknown mode\n");
  return 1;
}
