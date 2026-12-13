# qwen3-asr

Qwen3-ASR speech recognition in plain C. Audio in, text out, on the CPU.

The decoder is the same Qwen3 transformer as [`../qwen3/qwen3.c`](../qwen3/qwen3.c).
What is new is the front: a Whisper-style log-mel frontend, a `Conv2d` stem, a
24-layer non-causal audio encoder and a projector. Its output embeddings are
spliced into the decoder at the `<|audio_pad|>` positions, and the decoder writes
the transcript.

```
16 kHz mono  ->  log-mel (128)  ->  Conv2d x3 (8x downsample)  ->  24-layer
encoder  ->  projector (a_dim -> dim)  ->  [audio embeddings]  ->  Qwen3 decoder
```

## Build the model file

```sh
# needs only numpy
pip install huggingface_hub
python3 -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Qwen/Qwen3-ASR-1.7B', local_dir='hf/qwen3-asr-1.7b')"
python3 qwen3-asr/export.py hf/qwen3-asr-1.7b qwen3-asr-1.7b.bin
```

`export.py` reads the split `vocab.json` + `merges.txt` tokenizer, bakes the mel
filterbank (slaney scale, verified against
`transformers.audio_utils.mel_filter_bank`) and the periodic Hann window into the
`.bin`, so the C program needs no audio libraries. The 0.6B model works too.

## Transcribe

```sh
make qwen3-asr/qwen3_asr
./qwen3-asr/qwen3_asr qwen3-asr-1.7b.bin audio.wav          # f16
QWEN3ASR_Q8=1 ./qwen3-asr/qwen3_asr qwen3-asr-1.7b.bin audio.wav   # int8 decoder
```

The transcript is written to stdout; the detected language and (with
`QWEN3ASR_VERBOSE=1`) timing go to stderr. The WAV must be 16 kHz PCM (16-bit,
32-bit int, or float); other formats convert with ffmpeg:

```sh
ffmpeg -i input.mp4 -ac 1 -ar 16000 audio.wav
```

## Speed

Everything runs on the CPU with the shared thread pool. The hot paths were moved
off per-token GEMVs onto batched GEMMs that stream each weight once:

- conv stem is threaded and its weights are pre-dequantized to f32;
- the encoder projections and the decoder **prefill** are batched over tokens;
- `QWEN3ASR_Q8=1` quantizes the decoder weights to per-row int8 (weight-only),
  which roughly halves the bytes read per generated token — generation is
  memory-bandwidth bound, so this is the main lever there. It is lossless on the
  clips tested (identical transcripts to f16).

A thread sweep confirms the split: the encoder is compute-bound (scales with
cores), decode generation is memory-bound (saturates ~4 cores).

## ffmpeg filter (`af_qwen3asr`)

[`af_qwen3asr.c`](af_qwen3asr.c) is an in-tree libavfilter audio filter built on
the engine as a library. It buffers 16 kHz mono PCM into windows, transcribes
each window, and attaches the text as frame metadata (`lavfi.qwen3asr.text`),
optionally writing text/SRT/JSON to a destination.

Build the engine as a static library, then drop the filter into an ffmpeg tree:

```sh
cc -O3 -march=native -std=c11 -DQWEN3ASR_NO_MAIN -c qwen3-asr/qwen3_asr.c -o qwen3_asr.o
ar rcs libqwen3asr.a qwen3_asr.o

cp qwen3-asr/af_qwen3asr.c  <ffmpeg>/libavfilter/
# register the filter:
#   libavfilter/allfilters.c :  extern const FFFilter ff_af_qwen3asr;
#   libavfilter/Makefile     :  OBJS-$(CONFIG_QWEN3ASR_FILTER) += af_qwen3asr.o
#   configure                :  enabled qwen3asr_filter && prepend avfilter_deps "avformat"
cd <ffmpeg> && ./configure \
    --extra-cflags=-I<path>/qwen3-asr --extra-ldflags=-L<path> --extra-libs=-lqwen3asr
make -j
```

Then:

```sh
ffmpeg -i input.mp4 -af qwen3asr=model=qwen3-asr-1.7b.bin:destination=-:format=srt -f null -
```

## Implementation notes

- **M-RoPE → 1-D RoPE.** `mrope_section` is `[24,20,20]`, but for speech-only
  input the temporal/height/width position ids are equal, so M-RoPE reduces to
  ordinary RoPE and the qwen3 `rope()` is reused unchanged.
- The conv stem runs over the whole signal (not the reference's `conv_chunksize`
  windows); the convs are local, so this only differs, if at all, at boundaries.
- `conv_out` flattening is channel-major, freq inner; encoder LayerNorm eps 1e-5.
- Output format is `language <LANG><asr_text><transcript>`; the transcript starts
  after the `<asr_text>` token (151704).

Verified: identical transcripts from synthetic and real (streamed) speech, on both
arm64 (NEON) and x86-64 (AVX2/F16C).
