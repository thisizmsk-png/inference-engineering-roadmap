# Glossary

### KV cache

Stored key and value tensors from earlier tokens, so each new token attends to them without recomputing them.

### TTFT (time to first token)

Time from a request arriving to the first output token leaving the server. Dominated by queueing and the prefill pass.

### Cache line

The unit a CPU moves between memory and cache, usually 64 bytes. Touching one byte loads the whole line.
