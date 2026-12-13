# qwen.c

Qwen language models in plain C, written to be read. Each folder is one complete program in a
single C file, with no libraries beyond libc, libm and pthreads. Read them in this order:

| Folder | Model | What you learn there |
|---|---|---|
| [`scalar/`](scalar/) | Qwen2, Qwen3 (small) | The whole transformer in plain loops: embedding, RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU, a byte-level BPE tokenizer and sampling. |
| [`qwen2/`](qwen2/) | Qwen2, Qwen2.5 | The same model made fast: f16 weights mapped from disk, SIMD dot products, a thread pool, and a chat that keeps its KV cache across turns. |
| [`qwen3/`](qwen3/) | Qwen3 (dense) | What changed from Qwen2: no Q/K/V bias, RMSNorm on each query and key head, and thinking. `diff qwen2/qwen2.c qwen3/qwen3.c` shows all of it. |
| [`qwen4/`](qwen4/) | Qwen4-35B-A3B | A modern hybrid MoE: Gated DeltaNet linear attention, indexed sparse attention, 256 experts, hyper-connections, n-gram embeddings and int8 weights. |
| [`qwen3-asr/`](qwen3-asr/) | Qwen3-ASR | Speech recognition: a log-mel frontend, a `Conv2d` stem and a non-causal audio encoder feeding the qwen3 decoder. Includes an ffmpeg `af_qwen3asr` filter. |
| [`agent/`](agent/) | all of the above | An app on top: a multi-line chat editor and an agent mode that runs tools in a Docker sandbox. |

The programs repeat some code (the tokenizer, the thread pool), so that each file can be read on
its own.

## Quick start

```sh
make                                   # builds all five programs
python3 -m venv .venv && .venv/bin/pip install numpy

# download Qwen/Qwen3-0.6B from Hugging Face into hf/qwen3-0.6b, then:
.venv/bin/python qwen3/export.py hf/qwen3-0.6b qwen3-0.6b.bin

./scalar/qwen qwen3-0.6b.bin "Why is the sky blue?"
./qwen3/qwen3 qwen3-0.6b.bin            # chat
```

The exporters need only numpy, not PyTorch. Each folder's README covers its model.

## Checking a change

All programs read the same file formats. With `-t 0` the model always picks the most likely
token, so the output is deterministic and two programs can be compared directly:

```sh
./scalar/qwen qwen3-0.6b.bin "def fibonacci(n):" --raw -n 50 > a.txt
./qwen3/qwen3 qwen3-0.6b.bin "def fibonacci(n):" --raw -n 50 -t 0 > b.txt
cmp a.txt b.txt
```

## Performance

Generating text is limited by memory bandwidth: each token reads every weight it uses once.
Measured on an Apple M4 Pro (10 performance cores, 48 GB):

| Model | Data read for each token | Speed |
|---|---|---|
| Qwen4-35B-A3B (int8, 8 of 256 experts for each token) | 3.5 GB | 24 to 38 tokens/s |
| Qwen3-8B (f16, dense) | 16 GB | 12.5 tokens/s |

Qwen4 has more weights than Qwen3-8B, but each token uses only about 10% of them, so it reads
less and runs faster.
