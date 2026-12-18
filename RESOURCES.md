# Resources

The main books, courses and documentation this course draws on, and what each is best for. Days
link to the exact section they need; this page is for choosing what to read beyond them. All links
accessed 2026-12-18.

## Comparison

| Resource | Kind | Best for | Depth | Cost | Used in |
|---|---|---|---|---|---|
| [*Inference Engineering*, Philip Kiely](https://www.baseten.co/inference-engineering/book/overview.md) (accessed 2026-12-18) | Book, free online | A map of the whole field: models, hardware, engines, techniques, production | Broad, practitioner level | Free | Every phase, as the overview text |
| ["How to Scale Your Model"](https://jax-ml.github.io/scaling-book/roofline/) (accessed 2026-12-18) | Online book | Rooflines, sharding, collectives and inference arithmetic with worked problems | Deep, quantitative | Free | Phases 3 and 6 |
| [Kipply, "Transformer Inference Arithmetic"](https://kipp.ly/transformer-inference-arithmetic/) (accessed 2026-12-18) | Blog post | Parameter, FLOP, KV-cache and latency estimates from first principles | Focused | Free | Phases 2 and 3 |
| [Bakhvalov, *Performance Analysis and Tuning on Modern CPUs*](https://github.com/dendibakh/perf-book) (accessed 2026-12-18) | Book, free PDF | CPU microarchitecture, counters and profiling | Deep | Free | Phase 1 |
| [Algorithmica, "Algorithms for Modern Hardware"](https://en.algorithmica.org/hpc/algorithms/matmul/) (accessed 2026-12-18) | Online book | Cache-aware and SIMD code, with matmul as a running example | Deep, code-first | Free | Phase 1 |
| [OSTEP, *Operating Systems: Three Easy Pieces*](https://pages.cs.wisc.edu/~remzi/OSTEP/) (accessed 2026-12-18) | Book, free online | Virtual memory, threads, locks and condition variables | Introductory to intermediate | Free | Phase 2 |
| [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) (accessed 2026-12-18) and [Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) (accessed 2026-12-18) | Vendor docs | The GPU execution and memory model, and how to optimize against it | Reference | Free | Phase 4 |
| [Simon Boehm, "How to Optimize a CUDA Matmul Kernel"](https://siboehm.com/articles/22/CUDA-MMM) (accessed 2026-12-18) | Blog post | Step-by-step GPU matmul optimization with measurements | Deep, focused | Free | Phase 4 |
| [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) (accessed 2026-12-18) | Tutorials | Writing GPU kernels in Python, up to fused attention | Hands-on | Free | Phase 4 |
| [vLLM documentation](https://docs.vllm.ai/en/latest/design/arch_overview/) (accessed 2026-12-18) | Engine docs | How a production engine implements paging, prefix caching, speculation and parallelism | Reference | Free | Phases 5 and 6 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (accessed 2026-12-18) | Engine source and docs | Local inference, GGUF quantization, a simple server to benchmark | Hands-on | Free | Phases 3 and 5 |
| [Google SRE Book](https://sre.google/sre-book/service-level-objectives/) (accessed 2026-12-18) | Book, free online | SLOs, overload, on-call and postmortems | Practitioner | Free | Phases 5 and 6 |
| [AWS Neuron NKI documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) (accessed 2026-12-18) | Vendor docs | Kernels for Trainium and Inferentia, with a CPU simulator | Reference | Free (hardware is paid) | [Optional track](tracks/neuron-nki.md) |
| [Tech Interview Handbook](https://www.techinterviewhandbook.org/coding-interview-prep/) (accessed 2026-12-18) | Guide | Coding, system design and behavioural interview formats | Introductory | Free | Phase 6 |

## How to choose

- **Short on time:** read the *Inference Engineering* sections each day links, plus Kipply. Together
  they cover the ideas; the course supplies the practice.
- **Want depth on one layer:** CPU: Bakhvalov and Algorithmica. GPU: the CUDA guides, Boehm and
  Triton. Scale: "How to Scale Your Model". Serving: the vLLM design docs and the papers in Phase 5.
- **Prefer code to prose:** nanoGPT and llama2.c (Phase 2), Boehm's kernels and the Triton tutorials
  (Phase 4), and llama.cpp and vLLM (Phase 5).

Papers are cited on the day that uses them, with the sections to read. A
[glossary](GLOSSARY.md) defines the course's terms.
