// Public C API for the Qwen3-ASR engine, so it can be linked into other programs
// (the CLI in qwen3_asr.c and the ffmpeg filter in ffmpeg/af_qwen3asr.c).
//
// Build as a library:
//     cc -O3 -march=native -std=c11 -DQWEN3ASR_NO_MAIN -c qwen3_asr.c -o qwen3_asr.o
//     ar rcs libqwen3asr.a qwen3_asr.o
#ifndef QWEN3_ASR_H
#define QWEN3_ASR_H

typedef struct Qwen3Asr Qwen3Asr;

// Load a model .bin (written by export.py). context is the decoder KV-cache length
// (<=0 picks a default); n_threads <=0 uses the performance core count. Returns NULL
// on failure.
Qwen3Asr *qwen3asr_load(const char *model_path, int context, int n_threads);

// The audio sample rate the engine expects (16000). PCM passed to transcribe must be
// mono float in [-1, 1] at this rate; resampling is the caller's job.
int qwen3asr_sample_rate(const Qwen3Asr *m);

// Transcribe n_samples of mono float PCM. The transcript (without the model's
// language/marker header) is written NUL-terminated into out (up to out_size-1
// bytes). max_tokens caps the decode length (<=0 picks a default). Returns the
// transcript length in bytes, or -1 on error.
int qwen3asr_transcribe(Qwen3Asr *m, const float *pcm, int n_samples,
                        int max_tokens, char *out, int out_size);

void qwen3asr_free(Qwen3Asr *m);

#endif
