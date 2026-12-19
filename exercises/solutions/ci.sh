#!/bin/sh
# Runs the reference solutions as checks. Used by .github/workflows/solutions.yml; also runs locally.
#
#   sh exercises/solutions/ci.sh stdlib   # every stdlib Python self-test, every C/C++ file compiled
#                                         # with -Wall -Wextra -Werror, the quick ones run (no installs)
#   sh exercises/solutions/ci.sh torch    # the PyTorch, transformers and Triton-interpreter files
#                                         # (needs CPU torch, transformers, safetensors, triton)
#
# Exits nonzero on the first failure. Needs no GPU.
set -eu
cd "$(dirname "$0")"
SOL=$(pwd)
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then ARCH=-mcpu=native; else ARCH=-march=native; fi
WARN="-Wall -Wextra -Werror"
step() { printf '\n== %s\n' "$*"; }

stdlib() {
    step "stdlib Python self-tests"
    (cd p1 && python3 fp_formats.py > /dev/null)
    (cd p2 && python3 sampling.py > /dev/null && python3 make_random_weights.py "$OUT/tiny.bin" --layers 2 --heads 4 --dim 64 --vocab 1000 --ctx 128)
    (cd p3 && python3 calc.py --selftest && python3 online_softmax.py > /dev/null && python3 quant.py > /dev/null)
    (cd p4 && python3 gpu_sim.py > /dev/null && python3 split_k_attention.py > /dev/null)
    (cd p5 && python3 backend.py --selftest && python3 block_manager.py && python3 detok.py > /dev/null \
        && python3 sched_sim.py > /dev/null && python3 -m unittest test_engine test_loadgen && python3 loadgen.py --selftest)
    (cd p6 && python3 ring_allreduce.py > /dev/null && python3 tp_mlp.py > /dev/null && python3 spec_sampling.py > /dev/null)

    step "C and C++: compile everything with warnings as errors"
    for f in p1/cache_walk.c p1/ilp.c p2/mmap_load.c p2/page_faults.c; do
        cc -O2 -std=c11 $WARN "$f" -o "$OUT/$(basename "$f" .c)"
    done
    cc -O3 $ARCH -std=gnu11 $WARN p1/peak.c -o "$OUT/peak"
    for f in p1/false_sharing.cpp p1/schedule.cpp p1/triad.cpp p2/pool_latency.cpp p2/queue_test.cpp p2/spsc_ring.cpp; do
        c++ -O2 -std=c++17 -pthread $WARN "$f" -o "$OUT/$(basename "$f" .cpp)"
    done
    for f in p1/matmul.cpp p1/gemv.cpp p2/gpt2.cpp p3/int8_gemv.cpp; do
        c++ -O3 $ARCH -std=c++17 -pthread $WARN "$f" -o "$OUT/$(basename "$f" .cpp)"
    done

    step "C and C++: quick runs"
    "$OUT/matmul" selftest
    "$OUT/matmul" all 256 2 > /dev/null
    "$OUT/gpt2" selftest "$OUT/tiny.bin"
    "$OUT/mmap_load" "$OUT/tiny.bin" > /dev/null
    "$OUT/queue_test" > /dev/null
    "$OUT/spsc_ring" > /dev/null
}

torch_files() {
    step "PyTorch and transformers files (CPU)"
    (cd p2 && python3 attention.py && python3 gpt2.py check && python3 gpt2.py cache && python3 gpt2.py batch \
        && python3 export_gpt2.py "$OUT/gpt2.bin")
    c++ -O3 $ARCH -std=c++17 -pthread p2/gpt2.cpp -o "$OUT/gpt2"
    "$OUT/gpt2" selftest "$OUT/gpt2.bin"
    cat ../../README.md ../../OUTLINE.md ../../SDE2-LEVEL.md ../../projects/*.md > "$OUT/text.txt"
    (cd p3 && python3 ppl.py --selftest \
        && python3 ppl.py --text "$OUT/text.txt" --max-tokens 4096 --max-len 512 --stride 256 --compare-tokens 256 --sweep)
    step "Triton under the CPU interpreter"
    (cd p4 && TRITON_INTERPRET=1 python3 triton_kernels.py --cpu)
}

case "${1:-stdlib}" in
    stdlib) stdlib ;;
    torch) torch_files ;;
    *) echo "usage: $0 stdlib|torch" >&2; exit 2 ;;
esac
printf '\nALL CHECKS PASSED (%s)\n' "${1:-stdlib}"
