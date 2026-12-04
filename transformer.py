"""Minimal VinciGPT: TinyStories -> logits. NumPy forward pass only.

Install: python -m pip install numpy tokenizers
Run:     python transformer.py
Offline: python transformer.py --local-text /path/to/TinyStories-train.txt

Next file can import build_inputs(), forward(), make_batch(), load_snapshot().
No loss, automatic differentiation, backpropagation or optimizer here.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


# STEP 1. Configuration
B, T, V = 2, 8, 512             # batch, sequence length, vocabulary
D, H, L, F = 16, 2, 1, 64       # embedding, heads, layers, MLP
DH = D // H
N_STORIES, SEED = 1000, 42
EPS = 1e-5
DTYPE = np.float64
EOT = "<|endoftext|>"
DATA_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "tiny_data"
SNAPSHOT = ROOT / "transformer_output.npz"


# STEP 2. Training data: raw text stream -> first 1,000 stories.
# Read only the required prefix; never download the entire training file.
def read_stories(stream, n=N_STORIES):
    marker = EOT.encode("utf-8")
    pending = b""
    stories = []
    while len(stories) < n:
        chunk = stream.read(65536)
        if not chunk:
            # Also accept a last story without a trailing separator.
            if pending.strip():
                stories.append(pending.decode("utf-8").strip())
            break
        parts = (pending + chunk).split(marker)
        pending = parts.pop()
        for part in parts:
            if part.strip():
                stories.append(part.decode("utf-8").strip())
                if len(stories) == n:
                    break
    if len(stories) != n:
        raise ValueError(f"Expected {n} stories; found {len(stories)}.")
    return stories


def get_stories(folder, local_text=None):
    path = folder / "stories.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if local_text is not None:
        with Path(local_text).open("rb") as stream:
            stories = read_stories(stream)
    else:
        print("Reading the first 1,000 TinyStories (one-time setup)...", flush=True)
        request = Request(DATA_URL, headers={"User-Agent": "VinciGPT-learning/1.0"})
        with urlopen(request, timeout=60) as stream:
            stories = read_stories(stream)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(stories, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    return stories


# STEPS 3-5. Byte-level BPE training -> token IDs + EOT -> train.bin.
# Story offsets preserve boundaries for batch selection.
def prepare_data(data_dir=DATA_DIR, local_text=None):
    folder = Path(data_dir) / f"v{V}_n{N_STORIES}_bpe1"
    if local_text is not None:
        source = Path(local_text).resolve()
        stat = source.stat()
        tag = hashlib.sha256(f"{source}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:12]
        folder = folder / tag
    folder.mkdir(parents=True, exist_ok=True)
    tok_path = folder / "tokenizer.json"
    bin_path = folder / "train.bin"
    offsets_path = folder / "offsets.npy"

    if not all(p.exists() for p in (tok_path, bin_path, offsets_path)):
        # Imported only when preparing new data. Forward/backprop needs NumPy only.
        from tokenizers import ByteLevelBPETokenizer

        stories = get_stories(folder, local_text)
        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train_from_iterator(stories, vocab_size=V, min_frequency=1,
                                      special_tokens=[EOT], length=len(stories))
        if tokenizer.get_vocab_size() != V:
            raise ValueError(f"Expected vocabulary size {V}; got {tokenizer.get_vocab_size()}.")
        eot_id = tokenizer.token_to_id(EOT)
        encoded = tokenizer.encode_batch(stories)
        sequences = [np.asarray(item.ids + [eot_id], dtype="<u2") for item in encoded]
        tokens = np.concatenate(sequences)
        offsets = np.concatenate(([0], np.cumsum([len(s) for s in sequences], dtype=np.int64)))
        # Write tokenizer last: its existence indicates completed preparation.
        tokens.tofile(bin_path)
        np.save(offsets_path, offsets, allow_pickle=False)
        tokenizer.save(str(tok_path))

    tokens = np.memmap(bin_path, dtype="<u2", mode="r")
    offsets = np.load(offsets_path, allow_pickle=False)
    if (len(offsets) != N_STORIES + 1 or offsets[0] != 0 or offsets[-1] != len(tokens)
            or np.any(np.diff(offsets) <= 0) or np.any(tokens >= V)):
        raise ValueError(f"Invalid token cache: {folder}. Remove it and rerun.")
    return tokens, offsets


# STEP 6. Batch generation: token stream -> X and Y, each (B,T).
# Each row is T+1 consecutive tokens within ONE story (including its EOT).
# Every valid window has equal probability. No attention across story boundaries.
def make_batch(tokens, offsets, rng):
    counts = np.maximum(np.diff(offsets) - T, 0)
    cumulative = np.cumsum(counts)
    if not len(cumulative) or cumulative[-1] == 0:
        raise ValueError("No story contains enough tokens for a training window.")
    choices = rng.integers(0, cumulative[-1], size=B)
    story_ids = np.searchsorted(cumulative, choices, side="right")
    previous = np.concatenate(([0], cumulative[:-1]))
    starts = offsets[story_ids] + choices - previous[story_ids]
    windows = np.asarray([tokens[s:s + T + 1] for s in starts], dtype=np.int64)
    return windows[:, :-1].copy(), windows[:, 1:].copy()


# STEPS 7-12. Initialize all trainable parameters, once.
# Pre-LN GPT, learned positions, no linear biases, untied output embedding.
def init_parameters(seed=SEED):
    rng = np.random.default_rng(seed)

    def weight(*shape):
        return rng.normal(0.0, 0.02, shape).astype(DTYPE)

    return {
        "E": weight(V, D),                  # token embedding
        "P": weight(T, D),                  # position embedding
        "ln1_g": np.ones(D, dtype=DTYPE),
        "ln1_b": np.zeros(D, dtype=DTYPE),
        "W_Q": weight(D, D),
        "W_K": weight(D, D),
        "W_V": weight(D, D),
        "W_O": weight(D, D),
        "ln2_g": np.ones(D, dtype=DTYPE),
        "ln2_b": np.zeros(D, dtype=DTYPE),
        "W_1": weight(D, F),
        "W_2": weight(F, D),
        "lnf_g": np.ones(D, dtype=DTYPE),
        "lnf_b": np.zeros(D, dtype=DTYPE),
        "W_out": weight(D, V),
    }


# Mathematical helpers. All intermediate values required for manual derivatives
# are explicitly retained. No automatic differentiation.
def layer_norm(x, g, b, cache, name):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = (centered ** 2).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + EPS)
    normalized = centered * inv_std
    out = normalized * g + b
    for key, value in (("input", x), ("mean", mean), ("centered", centered),
                       ("variance", variance), ("inv_std", inv_std),
                       ("normalized", normalized), ("output", out)):
        cache[f"{name}_{key}"] = value
    return out


def split_heads(x):
    return x.reshape(B, T, H, DH).transpose(0, 2, 1, 3)


# STEPS 13-31. Forward computation: X + parameters -> logits + cache.
# Call this again after updating parameters; each call creates a fresh cache.
def forward(X, params):
    if X.shape != (B, T) or not np.issubdtype(X.dtype, np.integer):
        raise ValueError(f"X must contain integer IDs of shape {(B, T)}.")
    if np.any(X < 0) or np.any(X >= V):
        raise ValueError("Input token ID outside vocabulary.")
    p = params
    c = {"X": X.copy()}

    # 13. Token embedding: (B,T) -> (B,T,D)
    c["token_embedding"] = p["E"][X]
    # 14. Learned position embedding: broadcast (T,D) across B.
    c["x0"] = c["token_embedding"] + p["P"]

    # 15. Layer normalization before attention.
    u = layer_norm(c["x0"], p["ln1_g"], p["ln1_b"], c, "ln1")
    # 16. Q, K, V projections: (B,T,D)
    c["Q"], c["K"], c["V"] = u @ p["W_Q"], u @ p["W_K"], u @ p["W_V"]
    # 17. Split heads: (B,H,T,DH)
    c["Qh"], c["Kh"], c["Vh"] = map(split_heads, (c["Q"], c["K"], c["V"]))
    # 18. Scaled dot product: (B,H,T,T)
    c["scores"] = (c["Qh"] @ c["Kh"].swapaxes(-1, -2)) / np.sqrt(DH)
    # 19. Causal mask: future token positions cannot contribute.
    c["mask"] = np.tril(np.ones((T, T), dtype=bool))
    c["masked_scores"] = np.where(c["mask"], c["scores"], -np.inf)
    # 20. Numerically stable softmax over key positions.
    c["score_max"] = c["masked_scores"].max(axis=-1, keepdims=True)
    c["exp_scores"] = np.exp(c["masked_scores"] - c["score_max"])
    c["exp_sum"] = c["exp_scores"].sum(axis=-1, keepdims=True)
    c["attention_probs"] = c["exp_scores"] / c["exp_sum"]
    # 21. Context mixing: (B,H,T,DH)
    c["context_heads"] = c["attention_probs"] @ c["Vh"]
    # 22. Merge heads: (B,T,D)
    c["context"] = c["context_heads"].transpose(0, 2, 1, 3).reshape(B, T, D)
    # 23. Attention output projection.
    c["attention_out"] = c["context"] @ p["W_O"]
    # 24. First residual connection.
    c["x1"] = c["x0"] + c["attention_out"]

    # 25. Layer normalization before MLP.
    v = layer_norm(c["x1"], p["ln2_g"], p["ln2_b"], c, "ln2")
    # 26. MLP expansion: (B,T,D) -> (B,T,F)
    z = c["mlp_pre"] = v @ p["W_1"]
    # 27. GELU (standard tanh approximation).
    c["gelu_inner"] = np.sqrt(2.0 / np.pi) * (z + 0.044715 * z ** 3)
    c["gelu_tanh"] = np.tanh(c["gelu_inner"])
    c["mlp_activation"] = 0.5 * z * (1.0 + c["gelu_tanh"])
    # 28. MLP contraction: (B,T,F) -> (B,T,D)
    c["mlp_out"] = c["mlp_activation"] @ p["W_2"]
    # 29. Second residual connection.
    c["x2"] = c["x1"] + c["mlp_out"]

    # 30. Final layer normalization.
    h = layer_norm(c["x2"], p["lnf_g"], p["lnf_b"], c, "lnf")
    # 31. Vocabulary projection: (B,T,D) -> (B,T,V)
    logits = h @ p["W_out"]
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits.")
    return logits, c


# Interface to the next file. No computation occurs merely by importing.
def build_inputs(data_dir=DATA_DIR, local_text=None, seed=SEED):
    tokens, offsets = prepare_data(data_dir, local_text)
    X, Y = make_batch(tokens, offsets, np.random.default_rng(seed + 1))
    params = init_parameters(seed)
    logits, cache = forward(X, params)
    return {"X": X, "Y": Y, "logits": logits, "params": params, "cache": cache}


# Persist the exact initial forward pass; no pickle or external model framework.
# Use load_snapshot() in the next file to restore it without the dataset/tokenizer.
def save_snapshot(output, path=SNAPSHOT):
    arrays = {k: output[k] for k in ("X", "Y", "logits")}
    for group in ("params", "cache"):
        arrays.update({f"{group}.{k}": v for k, v in output[group].items()})
    np.savez(path, **arrays)


def load_snapshot(path=SNAPSHOT):
    with np.load(path, allow_pickle=False) as arrays:
        output = {k: arrays[k] for k in ("X", "Y", "logits")}
        for group in ("params", "cache"):
            prefix = group + "."
            output[group] = {k[len(prefix):]: arrays[k] for k in arrays.files if k.startswith(prefix)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-text", type=Path, help="Existing TinyStories text file (EOT separated)")
    args = parser.parse_args()
    output = build_inputs(local_text=args.local_text)
    save_snapshot(output)
    print("Input token IDs X:\n", output["X"])
    print("Target token IDs Y:\n", output["Y"])
    print("Logits shape:", output["logits"].shape)
    print("First position, first 8 logits:", output["logits"][0, 0, :8])
    print("Trainable parameters:", sum(p.size for p in output["params"].values()))
    print("Cached intermediate arrays:", len(output["cache"]))
    print("Saved:", SNAPSHOT)


if __name__ == "__main__":
    main()
