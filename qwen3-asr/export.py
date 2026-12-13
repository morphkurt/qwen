#!/usr/bin/env python3
"""
Qwen3-ASR Hugging Face checkpoint -> .bin file for qwen3_asr.c

Reads config.json, tokenizer.json, tokenizer_config.json and *.safetensors
directly (only needs numpy). Writes an "asr" format file that packs, in order:

    header, text (qwen3) decoder weights, audio-encoder weights, projector,
    a baked log-mel filterbank + window, then the tokenizer.

The audio frontend matches WhisperFeatureExtractor (128 mels, n_fft=400,
hop=160, 16 kHz, log10 + Whisper's (+4)/4 scaling). The mel filterbank is
computed here with the slaney scale so qwen3_asr.c only needs a matmul.

Usage:
    python3 export.py <hf_model_dir> <out.bin> [max_seq=2048]

Checkpoint tensor names (Qwen3-ASR-1.7B):
    thinker.model.embed_tokens.weight, thinker.model.norm.weight,
    thinker.model.layers.{L}.{input_layernorm, self_attn.{q,k,v,o}_proj,
        self_attn.{q,k}_norm, post_attention_layernorm, mlp.{gate,up,down}_proj}
    thinker.audio_tower.conv2d{1,2,3}.{weight,bias}, conv_out.weight,
        layers.{L}.{self_attn.{q,k,v,out}_proj, self_attn_layer_norm,
                    fc1, fc2, final_layer_norm}, ln_post,
        proj1.{weight,bias}, proj2.{weight,bias}
"""
import sys, os, json, struct, glob
import numpy as np

MAGIC   = 0x71336173   # "q3as"
VERSION = 1

FLAG_QK_NORM  = 2      # Qwen3 per-head QK RMSNorm (always set for this model)
# audio attention bias presence (Whisper-style: usually q/v/out have bias, k none)
A_Q_BIAS, A_K_BIAS, A_V_BIAS, A_OUT_BIAS = 1, 2, 4, 8


# --- byte-level BPE vocab decoding (identical to qwen3/export.py) --------------
def _build_byte_decoder():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

BYTE_DECODER = _build_byte_decoder()

def vocab_to_bytes(s):
    out = bytearray()
    for ch in s:
        if ch in BYTE_DECODER: out.append(BYTE_DECODER[ch])
        else: out.extend(ch.encode("utf-8"))
    return bytes(out)


class SafeTensors:
    """Minimal memory-mapped safetensors reader (handles sharded files)."""
    def __init__(self, model_dir):
        self.index = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hlen))
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            base = 8 + hlen
            for name, info in header.items():
                if name == "__metadata__": continue
                self.index[name] = (mm, base, info)
        if not self.index:
            sys.exit(f"no .safetensors files in {model_dir}")

    def __contains__(self, k): return k in self.index

    def get(self, name):
        mm, base, info = self.index[name]
        s, e = info["data_offsets"]
        raw = mm[base + s: base + e]
        dt, shape = info["dtype"], info["shape"]
        if dt == "BF16":
            a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            a = raw.view(np.float16).astype(np.float32)
        elif dt == "F32":
            a = raw.view(np.float32)
        else:
            sys.exit(f"unsupported dtype {dt} for {name}")
        return a.reshape(shape)


def write_f16(f, a, name=""):
    m = float(np.abs(a).max()) if a.size else 0.0
    if m > 65504:
        print(f"  WARNING: {name} max |x|={m:g} overflows f16")
    f.write(np.ascontiguousarray(a, dtype=np.float16).tobytes())


# --- Whisper log-mel filterbank (slaney scale), matches HF audio_utils ---------
def hz_to_mel(freq):
    f_min, f_sp = 0.0, 200.0 / 3
    mels = (freq - f_min) / f_sp
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    big = freq >= min_log_hz
    with np.errstate(divide="ignore"):
        log_part = min_log_mel + np.log(freq / min_log_hz) / logstep
    return np.where(big, log_part, mels)

def mel_to_hz(mels):
    f_min, f_sp = 0.0, 200.0 / 3
    freq = f_min + f_sp * mels
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    big = mels >= min_log_mel
    freq = np.where(big, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freq)
    return freq

def mel_filterbank(n_mels, n_fft, sr, fmax):
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0, sr / 2, n_freqs)
    mel_min, mel_max = hz_to_mel(0.0), hz_to_mel(fmax)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        lower = -ramps[m]     / fdiff[m]
        upper =  ramps[m + 2] / fdiff[m + 1]
        fb[m] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2:n_mels + 2] - hz_pts[:n_mels])   # slaney norm
    fb *= enorm[:, None]
    return fb


def export(model_dir, out_path, max_seq=2048):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tokc = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
    st = SafeTensors(model_dir)

    thinker = cfg.get("thinker_config", cfg)
    tc = thinker["text_config"]
    ac = thinker["audio_config"]

    # text/decoder config
    dim, hidden = tc["hidden_size"], tc["intermediate_size"]
    nl, nh, nkv = tc["num_hidden_layers"], tc["num_attention_heads"], tc["num_key_value_heads"]
    vs = tc["vocab_size"]
    hs = tc.get("head_dim") or dim // nh
    seq = min(tc.get("max_position_embeddings", 65536), max_seq)
    theta = float(tc.get("rope_theta", 1e6))
    eps = float(tc.get("rms_norm_eps", 1e-6))
    mrope = (tc.get("rope_scaling") or {}).get("mrope_section", [hs // 2, 0, 0])
    mrope = (mrope + [0, 0, 0])[:3]

    # audio config
    n_mels = ac["num_mel_bins"]
    a_dim  = ac["d_model"]
    a_nl   = ac["encoder_layers"]
    a_nh   = ac["encoder_attention_heads"]
    a_ffn  = ac["encoder_ffn_dim"]
    ds_hid = ac["downsample_hidden_size"]
    out_dim = ac["output_dim"]
    n_fft, hop, sr, chunk = 400, 160, 16000, 30

    # freq bins after 3× Conv2d(k3,s2,p1): (L-1)//2 + 1 applied to the mel axis
    freq = n_mels
    for _ in range(3):
        freq = (freq - 1) // 2 + 1
    conv_out_in = ds_hid * freq

    T = "thinker.model.layers.{}."
    A = "thinker.audio_tower.layers.{}."
    assert (T.format(0) + "self_attn.q_norm.weight") in st, "not a Qwen3-ASR checkpoint"

    aflags = 0
    if (A.format(0) + "self_attn.q_proj.bias")   in st: aflags |= A_Q_BIAS
    if (A.format(0) + "self_attn.k_proj.bias")   in st: aflags |= A_K_BIAS
    if (A.format(0) + "self_attn.v_proj.bias")   in st: aflags |= A_V_BIAS
    if (A.format(0) + "self_attn.out_proj.bias") in st: aflags |= A_OUT_BIAS

    print(f"text:  dim={dim} hidden={hidden} layers={nl} heads={nh} kv={nkv} "
          f"head={hs} vocab={vs} seq={seq} theta={theta:g} mrope={mrope}")
    print(f"audio: mels={n_mels} dim={a_dim} layers={a_nl} heads={a_nh} ffn={a_ffn} "
          f"ds_hid={ds_hid} freq_bins={freq} conv_out_in={conv_out_in} out_dim={out_dim} "
          f"aflags={aflags}")

    def special(key, default):
        v = thinker.get(key)
        return int(v) if v is not None else default
    audio_start = special("audio_start_token_id", 151669)
    audio_end   = special("audio_end_token_id",   151670)
    audio_token = special("audio_token_id",        151676)

    fb = mel_filterbank(n_mels, n_fft, sr, sr / 2)     # (n_mels, n_fft/2+1) f32
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)  # periodic hann

    def dlayers(suffix, f):
        for l in range(nl):  write_f16(f, st.get(T.format(l) + suffix), suffix)

    def alayers(suffix, f, optional=False):
        for l in range(a_nl):
            name = A.format(l) + suffix
            if optional and name not in st: continue
            write_f16(f, st.get(name), suffix)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", MAGIC, VERSION))
        # text config
        f.write(struct.pack("<8i", dim, hidden, nl, nh, nkv, vs, seq, hs))
        f.write(struct.pack("<iff", FLAG_QK_NORM, theta, eps))
        f.write(struct.pack("<3i", *mrope))
        # audio config
        f.write(struct.pack("<8i", n_mels, a_dim, a_nl, a_nh, a_ffn, ds_hid, conv_out_in, out_dim))
        f.write(struct.pack("<5i", n_fft, hop, sr, chunk, freq))
        f.write(struct.pack("<i", aflags))
        # special tokens (bos/eos filled in after tokenizer scan below)
        bos_eos_pos = f.tell()
        f.write(struct.pack("<5i", audio_start, audio_end, audio_token, 0, 0))

        # baked frontend tables
        f.write(np.ascontiguousarray(fb, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(win, dtype=np.float32).tobytes())

        # --- text / decoder weights (same order as qwen3/export.py) ---
        print("writing decoder ...")
        write_f16(f, st.get("thinker.model.embed_tokens.weight"), "embed")
        dlayers("input_layernorm.weight", f)
        dlayers("self_attn.q_proj.weight", f)
        dlayers("self_attn.k_proj.weight", f)
        dlayers("self_attn.v_proj.weight", f)
        dlayers("self_attn.q_norm.weight", f)
        dlayers("self_attn.k_norm.weight", f)
        dlayers("self_attn.o_proj.weight", f)
        dlayers("post_attention_layernorm.weight", f)
        dlayers("mlp.gate_proj.weight", f)
        dlayers("mlp.up_proj.weight", f)
        dlayers("mlp.down_proj.weight", f)
        write_f16(f, st.get("thinker.model.norm.weight"), "norm")
        lm = "thinker.lm_head.weight" if "thinker.lm_head.weight" in st else "thinker.model.embed_tokens.weight"
        write_f16(f, st.get(lm), "lm_head")

        # --- audio encoder weights ---
        print("writing audio encoder ...")
        AT = "thinker.audio_tower."
        for c in ("conv2d1", "conv2d2", "conv2d3"):
            write_f16(f, st.get(AT + c + ".weight"), c + ".w")   # (out,in,3,3)
            write_f16(f, st.get(AT + c + ".bias"),   c + ".b")   # (out,)
        write_f16(f, st.get(AT + "conv_out.weight"), "conv_out") # (a_dim, conv_out_in), Linear bias=False
        assert AT + "conv_out.bias" not in st, "unexpected conv_out bias"
        # per encoder layer: pre-norm attn, then pre-norm ffn (Whisper-style)
        alayers("self_attn_layer_norm.weight", f)
        alayers("self_attn_layer_norm.bias",   f)
        alayers("self_attn.q_proj.weight", f)
        if aflags & A_Q_BIAS:   alayers("self_attn.q_proj.bias", f)
        alayers("self_attn.k_proj.weight", f)
        if aflags & A_K_BIAS:   alayers("self_attn.k_proj.bias", f)
        alayers("self_attn.v_proj.weight", f)
        if aflags & A_V_BIAS:   alayers("self_attn.v_proj.bias", f)
        alayers("self_attn.out_proj.weight", f)
        if aflags & A_OUT_BIAS: alayers("self_attn.out_proj.bias", f)
        alayers("final_layer_norm.weight", f)
        alayers("final_layer_norm.bias",   f)
        alayers("fc1.weight", f); alayers("fc1.bias", f)
        alayers("fc2.weight", f); alayers("fc2.bias", f)
        write_f16(f, st.get(AT + "ln_post.weight"), "ln_post.w")
        write_f16(f, st.get(AT + "ln_post.bias"),   "ln_post.b")
        # multimodal projector: linear_1 -> gelu -> linear_2
        write_f16(f, st.get(AT + "proj1.weight"), "proj1.w")   # (a_dim, a_dim)
        write_f16(f, st.get(AT + "proj1.bias"),   "proj1.b")
        write_f16(f, st.get(AT + "proj2.weight"), "proj2.w")   # (out_dim, a_dim)
        write_f16(f, st.get(AT + "proj2.bias"),   "proj2.b")

        # --- tokenizer ---
        # Supports both the fused tokenizer.json and the split vocab.json +
        # merges.txt + added_tokens_decoder layout (Qwen3-ASR ships the latter).
        print("writing tokenizer ...")
        tj = os.path.join(model_dir, "tokenizer.json")
        specialset = set()
        if os.path.exists(tj):
            tokj = json.load(open(tj))
            vocab = dict(tokj["model"]["vocab"])
            for t in tokj.get("added_tokens", []):
                vocab[t["content"]] = t["id"]; specialset.add(t["content"])
            raw_merges = tokj["model"].get("merges", [])
        else:
            vocab = dict(json.load(open(os.path.join(model_dir, "vocab.json"))))
            for i, t in tokc.get("added_tokens_decoder", {}).items():
                vocab[t["content"]] = int(i); specialset.add(t["content"])
            raw_merges = []
            with open(os.path.join(model_dir, "merges.txt")) as mf:
                for line in mf:
                    line = line.rstrip("\n")
                    if line and not line.startswith("#"): raw_merges.append(line)

        arr = [b""] * vs
        for s, i in vocab.items():
            if 0 <= i < vs:
                arr[i] = s.encode("utf-8") if s in specialset else vocab_to_bytes(s)
        f.write(struct.pack("<i", vs))
        for b in arr:
            f.write(struct.pack("<i", len(b))); f.write(b)

        merges = []
        for m in raw_merges:
            parts = m.split(" ") if isinstance(m, str) else list(m)
            if len(parts) == 2 and parts[0] in vocab and parts[1] in vocab:
                merges.append((vocab[parts[0]], vocab[parts[1]]))
        f.write(struct.pack("<i", len(merges)))
        f.write(np.array(merges, dtype=np.int32).tobytes())

        def tid(key, default):
            v = tokc.get(key)
            if isinstance(v, dict): v = v.get("content")
            return vocab.get(v, default) if v else default
        bos = tid("bos_token", cfg.get("bos_token_id") or 151643)
        eos = tid("eos_token", 151645)
        f.write(struct.pack("<ii", bos, eos))

        # backfill bos/eos into the header's special-token block
        end = f.tell()
        f.seek(bos_eos_pos + 12)
        f.write(struct.pack("<ii", bos, eos))
        f.seek(end)
        print(f"  vocab={vs} merges={len(merges)} bos={bos} eos={eos} "
              f"audio_token={audio_token}")

    print(f"done -> {out_path} ({os.path.getsize(out_path) / 1024**3:.2f} GB)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    export(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048)
