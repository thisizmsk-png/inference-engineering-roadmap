"""export_gpt2.py - write GPT-2 weights in the IEG2 format that gpt2.cpp reads (MIT).

Status: UNTESTED in the authoring environment (no PyTorch there); verifying it is Day 59.
Linear weights are transposed from Hugging Face's Conv1D layout [in, out] to [out, in].
Run: python export_gpt2.py gpt2.bin
Then tokenize a prompt and run the C++ engine:
  python -c "from transformers import GPT2TokenizerFast as T; print(*T.from_pretrained('openai-community/gpt2')('Hello, my name is').input_ids)"
  ./gpt2 generate gpt2.bin 20 <the ids printed above>
"""
import struct
import sys

from gpt2 import load_state_dict


def export(sd, path, n_layer=12, n_head=12):
    vocab, d = sd["wte.weight"].shape
    n_ctx = sd["wpe.weight"].shape[0]
    with open(path, "wb") as f:
        f.write(struct.pack("<8i", 0x32474549, 1, n_layer, n_head, d, vocab, n_ctx, 0))

        def put(t):
            f.write(t.detach().float().contiguous().numpy().astype("<f4").tobytes())

        put(sd["wte.weight"])
        put(sd["wpe.weight"])
        for l in range(n_layer):
            p = "h.%d." % l
            put(sd[p + "ln_1.weight"]); put(sd[p + "ln_1.bias"])
            put(sd[p + "attn.c_attn.weight"].T); put(sd[p + "attn.c_attn.bias"])
            put(sd[p + "attn.c_proj.weight"].T); put(sd[p + "attn.c_proj.bias"])
            put(sd[p + "ln_2.weight"]); put(sd[p + "ln_2.bias"])
            put(sd[p + "mlp.c_fc.weight"].T); put(sd[p + "mlp.c_fc.bias"])
            put(sd[p + "mlp.c_proj.weight"].T); put(sd[p + "mlp.c_proj.bias"])
        put(sd["ln_f.weight"])
        put(sd["ln_f.bias"])
    print("wrote", path)


if __name__ == "__main__":
    export(load_state_dict(), sys.argv[1] if len(sys.argv) > 1 else "gpt2.bin")
