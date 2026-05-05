"""
ROCO Subsample Curve

Untuk N in {100, 300, 655, 1000, 2000, 5000, 8173}, ambil subsample random
(seed=42) dari per-sample cache ROCO, lalu hitung:
  - 8 metrik rata-rata untuk Baseline / RAG / RAG+TTT
  - Bootstrap (B=2000, seed=42, 95% CI) untuk delta RAG+TTT - RAG
    pada metrik utama: bleu1, meteor, cider, rouge_l, bertscore_f1.

Output: subsample_curve.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

CACHE = Path("tier1_per_sample_cache_pubmedbert.json")
OUT = Path("subsample_curve.json")
N_LIST = [100, 300, 655, 1000, 2000, 5000, 8173]
METRICS_ALL = ["bleu1", "bleu2", "bleu3", "bleu4",
               "meteor", "cider", "rouge_l", "bertscore_f1"]
METRICS_BOOT = ["bleu1", "meteor", "cider", "rouge_l", "bertscore_f1"]
BOOT_B = 2000
SEED = 42
ALPHA = 0.05


def load_cache():
    with CACHE.open() as f:
        d = json.load(f)
    keys = ["roco_baseline", "roco_rag", "roco_rag_ttt"]
    out = {}
    for k in keys:
        v = d[k]
        out[k] = {m: np.asarray(v[m], dtype=np.float64) for m in METRICS_ALL}
        out[k]["ids"] = list(v["ids"])
        out[k]["n"] = int(v["n"])
    n_full = out["roco_baseline"]["n"]
    for k in keys[1:]:
        assert out[k]["n"] == n_full, f"{k} length mismatch"
        assert out[k]["ids"] == out["roco_baseline"]["ids"], (
            f"{k} ids mismatch with baseline (paired bootstrap requires alignment)")
    return out, n_full


def bootstrap_delta(a: np.ndarray, b: np.ndarray, B: int, rng: np.random.Generator):
    """Paired bootstrap: per-sample (b - a), resample with replacement, return CI."""
    n = a.size
    diff = b - a
    point = float(diff.mean())
    idx = rng.integers(0, n, size=(B, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, ALPHA / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - ALPHA / 2.0))
    sig = bool(lo > 0.0 or hi < 0.0)
    return point, lo, hi, sig


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; aborting per concern check.")
    print(f"[init] torch={torch.__version__}  cuda=True  device={torch.cuda.get_device_name(0)}",
          flush=True)

    if not CACHE.exists():
        print(f"[fatal] cache not found: {CACHE}", file=sys.stderr)
        sys.exit(1)

    print(f"[load] reading {CACHE} ...", flush=True)
    cache, n_full = load_cache()
    print(f"[load] full N = {n_full}", flush=True)

    rng_sub = np.random.default_rng(SEED)
    rng_boot = np.random.default_rng(SEED)

    curve = []
    for N in N_LIST:
        if N > n_full:
            print(f"[skip] N={N} > n_full={n_full}", flush=True)
            continue

        if N == n_full:
            sel = np.arange(n_full)
        else:
            sel = rng_sub.choice(n_full, size=N, replace=False)
            sel.sort()

        means = {}
        for variant in ["roco_baseline", "roco_rag", "roco_rag_ttt"]:
            means[variant] = {m: float(cache[variant][m][sel].mean())
                              for m in METRICS_ALL}

        rag = cache["roco_rag"]
        ttt = cache["roco_rag_ttt"]
        boot_block = {}
        for m in METRICS_BOOT:
            a = rag[m][sel]
            b = ttt[m][sel]
            point, lo, hi, sig = bootstrap_delta(a, b, BOOT_B, rng_boot)
            boot_block[m] = {"delta": point, "ci_lo": lo,
                             "ci_hi": hi, "sig": sig}
            print(f"[N={N:>5d}] {m:>12s}  delta={point:+.5f}  "
                  f"CI=[{lo:+.5f}, {hi:+.5f}]  sig={sig}",
                  flush=True)

        curve.append({
            "n": int(N),
            "means": means,
            "roco_rag_ttt_minus_rag": boot_block,
        })
        print(f"[done] N={N}", flush=True)

    payload = {
        "config": {
            "cache_file": str(CACHE),
            "n_list": N_LIST,
            "seed": SEED,
            "bootstrap_B": BOOT_B,
            "alpha": ALPHA,
            "metrics": METRICS_ALL,
            "bootstrap_metrics": METRICS_BOOT,
        },
        "subsample_curve": curve,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"[write] {OUT}", flush=True)


if __name__ == "__main__":
    main()
