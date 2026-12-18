"""make_random_weights.py - write a small random GPT-2-shaped model in the IEG2 format (stdlib, MIT).

Lets you test gpt2.cpp (and your own C++ port) without PyTorch or a download.
Linear weights are [out x in]; with random values only the element count matters here.
Run: python3 make_random_weights.py tiny.bin --layers 2 --heads 4 --dim 64 --vocab 1000 --ctx 128
"""
import argparse
import array
import random
import struct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert a.dim % a.heads == 0
    rng = random.Random(a.seed)
    d = a.dim

    def normal(n, std=0.02):
        return array.array("f", (rng.gauss(0.0, std) for _ in range(n)))

    def const(n, value):
        return array.array("f", [value] * n)

    with open(a.out, "wb") as f:
        f.write(struct.pack("<8i", 0x32474549, 1, a.layers, a.heads, d, a.vocab, a.ctx, 0))
        normal(a.vocab * d).tofile(f)          # wte
        normal(a.ctx * d, 0.01).tofile(f)      # wpe
        for _ in range(a.layers):
            const(d, 1.0).tofile(f); const(d, 0.0).tofile(f)              # ln1
            normal(d * 3 * d).tofile(f); normal(3 * d, 0.01).tofile(f)    # attn
            normal(d * d).tofile(f); normal(d, 0.01).tofile(f)            # proj
            const(d, 1.0).tofile(f); const(d, 0.0).tofile(f)              # ln2
            normal(d * 4 * d).tofile(f); normal(4 * d, 0.01).tofile(f)    # fc
            normal(4 * d * d).tofile(f); normal(d, 0.01).tofile(f)        # fcproj
        const(d, 1.0).tofile(f); const(d, 0.0).tofile(f)                  # ln_f
    print("wrote", a.out)


if __name__ == "__main__":
    main()
