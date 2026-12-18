"""Streaming detokenization (Day 143). Stdlib only.  Run: python3 detok.py

Byte-level BPE tokenizers (GPT-2, Llama 3) map tokens to BYTE strings, and one character can
be split across tokens: an emoji is 4 UTF-8 bytes, a Telugu letter 3. Decoding each token on
its own produces replacement characters (U+FFFD). A streaming server must hold back bytes
until they form complete characters, and must also hold back text that might be the start of
a stop string.
"""
import codecs


class StreamDecoder:
    def __init__(self, vocab, stop=()):
        self.vocab = vocab                                   # token id -> bytes
        self.utf8 = codecs.getincrementaldecoder("utf-8")()
        self.stop = list(stop)
        self.pending = ""                                     # decoded text not yet emitted
        self.done = False

    def push(self, tok):
        """Feed one token; return the text that is now safe to send to the client."""
        if self.done:
            return ""
        self.pending += self.utf8.decode(self.vocab[tok])   # incomplete bytes stay inside utf8
        for s in self.stop:
            i = self.pending.find(s)
            if i >= 0:                                       # stop string found: emit up to it
                out, self.pending, self.done = self.pending[:i], "", True
                return out
        hold = 0                                             # longest suffix that could start a stop string
        for s in self.stop:
            for k in range(min(len(s) - 1, len(self.pending)), 0, -1):
                if self.pending.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out = self.pending[:len(self.pending) - hold]
        self.pending = self.pending[len(out):]
        return out

    def flush(self):
        out = self.pending + self.utf8.decode(b"", final=True)
        self.pending = ""
        return out


def _test():
    text = "Hi 👋 నమస్తే END tail"
    raw = text.encode()
    # a toy byte-level vocabulary: chop the bytes into 2-byte tokens, so multi-byte
    # characters are split across token boundaries
    vocab, ids = {}, []
    for i in range(0, len(raw), 2):
        vocab[len(vocab)] = raw[i:i + 2]
        ids.append(len(vocab) - 1)

    naive = "".join(vocab[t].decode("utf-8", errors="replace") for t in ids)
    assert "�" in naive
    print("decoding each token separately: %r" % naive[:24])

    d = StreamDecoder(vocab)
    chunks = [d.push(t) for t in ids] + [d.flush()]
    assert "".join(chunks) == text and all("�" not in c for c in chunks)
    print("incremental decoding: %r (in %d chunks)" % ("".join(chunks), sum(bool(c) for c in chunks)))

    d = StreamDecoder(vocab, stop=["END"])
    out = "".join(d.push(t) for t in ids) + d.flush()
    assert out == "Hi 👋 నమస్తే ", out
    print("with stop string 'END': %r (the stop string itself never reaches the client)" % out)
    print("all self-tests passed")


if __name__ == "__main__":
    _test()
