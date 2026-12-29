"""Unified evaluation: classical baseline vs keyed neural sequential model.

Outputs:
    results/eval_metrics.csv          one row per method/image/cycles/attack
    results/eval_summary.json         aggregated metrics + config + capacity/cost
    results/plots/sequential_cycles.png
    results/plots/robustness_after_seq2.png
    results/plots/tradeoff_cost.png

Usage:
    python scripts/evaluate.py --n_images 5
    python scripts/evaluate.py --n_images 5 --source samples
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.pipeline import get_attack_specs

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
DATA_ROOT = PROJECT_ROOT / "data" / "coco_subset"


def load_images(n_images: int, source: str = "auto"):
    """Yield (image_id, RGB uint8 256x256). COCO test split -> sample fallback."""
    items = []
    if source in ("auto", "coco"):
        split_file = DATA_ROOT / "splits" / "test.txt"
        if split_file.exists():
            lines = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
            for line in lines[:n_images]:
                p = DATA_ROOT / line
                if not p.exists():
                    continue
                bgr = cv2.imread(str(p))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
                items.append((Path(line).stem, rgb))
    if not items:
        for name in ["test", "city", "animal", "person", "object"]:
            p = PROJECT_ROOT / "data" / "samples" / f"{name}.png"
            if p.exists():
                img = Image.open(p).convert("RGB").resize((256, 256))
                items.append((name, np.array(img, dtype=np.uint8)))
            if len(items) >= n_images:
                break
    return items[:n_images]


class BaselineMethod:
    name = "baseline_dwt_dct_svd"
    supports_keys = False

    def __init__(self):
        from src.baselines import insert, extract
        self._insert = insert
        self._extract = extract

    def encode(self, img_rgb: np.ndarray, msg, key: int = 0) -> np.ndarray:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        out = self._insert(bgr, np.asarray(msg).astype(int))
        return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    def decode(self, img_rgb: np.ndarray, key: int = 0) -> np.ndarray:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        return np.asarray(self._extract(bgr), dtype=int)


class NeuralMethod:
    name = "neural_keyed"
    supports_keys = True

    def __init__(self, checkpoint: str = ""):
        from src.models.wrapper import KeyedWatermarker
        ckpt = checkpoint or None
        self.wm = KeyedWatermarker(checkpoint_path=ckpt)

    def encode(self, img_rgb: np.ndarray, msg, key: int = 0) -> np.ndarray:
        return self.wm.encode(img_rgb, np.asarray(msg).astype(int), key=key)

    def decode(self, img_rgb: np.ndarray, key: int = 0) -> np.ndarray:
        return self.wm.decode(img_rgb, key=key)


def bits_metrics(original, recovered):
    a = np.asarray(original).astype(int)
    b = np.asarray(recovered).astype(int)
    ber = float(np.mean(a != b))
    return ber, 1.0 - ber


def run_evaluation(n_images: int = 5, source: str = "auto",
                   checkpoint: str = "", save_outputs: bool = True,
                   verbose: bool = True):
    attack_specs = get_attack_specs()
    images = load_images(n_images, source=source)
    if not images:
        raise RuntimeError("No evaluation images found")

    methods = []
    try:
        methods.append(BaselineMethod())
    except Exception as exc:
        print(f"[eval] classical baseline unavailable, skipping: {exc}")
    try:
        methods.append(NeuralMethod(checkpoint=checkpoint))
    except Exception as exc:
        print(f"[eval] neural model unavailable, skipping: {exc}")
    if not methods:
        raise RuntimeError("No watermarking methods available")

    capacity = {
        "bits_per_mark": 32,
        "baseline_payload_bits": 32,
        "neural_keys_slots": 3,
        "neural_coexisting_bits": 96,
        "note": "Baseline extracts only the last inserted mark; neural reads msg1 with key=0 after msg2/msg3.",
    }

    rows = []
    timing = {m.name: {"encode_time": 0.0, "encode_calls": 0,
                       "decode_time": 0.0, "decode_calls": 0}
              for m in methods}

    for img_idx, (image_id, original) in enumerate(images):
        rng = np.random.default_rng(1000 + img_idx)
        messages = [rng.integers(0, 2, size=32).astype(int) for _ in range(3)]

        for method in methods:
            t = time.perf_counter()
            state = original.copy()
            states = {}
            for cycle in range(3):
                t0 = time.perf_counter()
                state = method.encode(state, messages[cycle], key=cycle)
                timing[method.name]["encode_time"] += time.perf_counter() - t0
                timing[method.name]["encode_calls"] += 1
                states[cycle + 1] = state.copy()

            for cycle in (1, 2, 3):
                base = states[cycle]
                for attack_name, attack_param, attack_fn in attack_specs:
                    attacked = attack_fn(base, 700 + img_idx + cycle)
                    psnr_v = float(peak_signal_noise_ratio(original, attacked, data_range=255))
                    ssim_v = float(structural_similarity(
                        original, attacked, channel_axis=2, data_range=255))

                    t0 = time.perf_counter()
                    # key 0 -> msg1; key 1 -> msg2; key 2 -> msg3.
                    # For the baseline, decode() ignores keys and always returns the
                    # last inserted message (that is the overwrite failure we expose).
                    pred = {}
                    for key in range(3):
                        t1 = time.perf_counter()
                        pred[key] = method.decode(attacked, key=key)
                    timing[method.name]["decode_time"] += time.perf_counter() - t0
                    timing[method.name]["decode_calls"] += 3

                    accs = {}
                    bers = {}
                    for key in range(3):
                        if key < cycle:
                            bers[key], accs[key] = bits_metrics(messages[key], pred[key])
                        else:
                            bers[key], accs[key] = float("nan"), float("nan")

                    last_key = cycle - 1
                    rows.append({
                        "method": method.name,
                        "image_id": image_id,
                        "cycles": cycle,
                        "attack": attack_name,
                        "attack_param": attack_param,
                        "psnr": psnr_v,
                        "ssim": ssim_v,
                        "ber_msg1": bers[0],
                        "acc_msg1": accs[0],
                        "ber_msg2": bers[1],
                        "acc_msg2": accs[1],
                        "ber_msg3": bers[2],
                        "acc_msg3": accs[2],
                        "ber_last": bers[last_key],
                        "acc_last": accs[last_key],
                    })

            if verbose:
                # quick clean sequential report per image/method
                s2 = states[2]
                if method.supports_keys:
                    a1 = bits_metrics(messages[0], method.decode(s2, key=0))[1]
                    a2 = bits_metrics(messages[1], method.decode(s2, key=1))[1]
                else:
                    d = method.decode(s2, key=0)
                    a1 = bits_metrics(messages[0], d)[1]
                    a2 = bits_metrics(messages[1], d)[1]
                print(f"[eval] {method.name:<22} {image_id:<14} "
                      f"Acc(msg1 after msg2)={a1:.3f} | Acc(msg2)={a2:.3f}")

    # ---------------- Aggregation ----------------
    def mean(vals):
        vals = [float(v) for v in vals if not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")

    def aggregate_cycle(method_name, cycle, attack=None):
        sel = [r for r in rows if r["method"] == method_name and r["cycles"] == cycle]
        if attack is not None:
            sel = [r for r in sel if r["attack"] == attack]
        if not sel:
            return None
        return {
            "n": len(sel),
            "psnr_mean": round(mean(r["psnr"] for r in sel), 4),
            "ssim_mean": round(mean(r["ssim"] for r in sel), 4),
            "ber_msg1_mean": round(mean(r["ber_msg1"] for r in sel), 4),
            "acc_msg1_mean": round(mean(r["acc_msg1"] for r in sel), 4),
            "ber_msg2_mean": round(mean(r["ber_msg2"] for r in sel), 4),
            "acc_msg2_mean": round(mean(r["acc_msg2"] for r in sel), 4),
            "ber_msg3_mean": round(mean(r["ber_msg3"] for r in sel), 4),
            "acc_msg3_mean": round(mean(r["acc_msg3"] for r in sel), 4),
            "ber_last_mean": round(mean(r["ber_last"] for r in sel), 4),
            "acc_last_mean": round(mean(r["acc_last"] for r in sel), 4),
        }

    summary = {
        "config": {
            "n_images": len(images),
            "image_ids": [i for i, _ in images],
            "source": source,
            "attacks": [a[0] for a in attack_specs],
        },
        "capacity": capacity,
        "methods": {},
    }

    for method in methods:
        tm = timing[method.name]
        avg_enc_ms = 1000.0 * tm["encode_time"] / max(1, tm["encode_calls"])
        avg_dec_ms = 1000.0 * tm["decode_time"] / max(1, tm["decode_calls"])
        msum = {
            "avg_encode_ms": round(avg_enc_ms, 2),
            "avg_decode_ms": round(avg_dec_ms, 2),
            "sequential_clean": {},
            "robustness_after_seq2": {},
        }
        for cycle in (1, 2, 3):
            msum["sequential_clean"][str(cycle)] = aggregate_cycle(
                method.name, cycle, attack="clean")
        for attack_name, _, _ in attack_specs:
            msum["robustness_after_seq2"][attack_name] = aggregate_cycle(
                method.name, 2, attack=attack_name)
        summary["methods"][method.name] = msum

    # Highlight star metric
    star = {}
    for method in methods:
        seq2 = summary["methods"][method.name]["sequential_clean"]["2"]
        star[method.name] = {
            "acc_msg1_after_msg2": seq2["acc_msg1_mean"] if seq2 else None,
            "acc_msg2_after_msg2": seq2["acc_msg2_mean"] if seq2 else None,
            "psnr_after_seq2": seq2["psnr_mean"] if seq2 else None,
        }
    summary["star_metric"] = star

    if save_outputs:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = RESULTS_DIR / "eval_metrics.csv"
        fieldnames = ["method", "image_id", "cycles", "attack", "attack_param",
                      "psnr", "ssim", "ber_msg1", "acc_msg1", "ber_msg2", "acc_msg2",
                      "ber_msg3", "acc_msg3", "ber_last", "acc_last"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                out = {}
                for k in fieldnames:
                    v = r[k]
                    if isinstance(v, float):
                        out[k] = round(v, 6) if not np.isnan(v) else ""
                    else:
                        out[k] = v
                writer.writerow(out)
        json_path = RESULTS_DIR / "eval_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        _make_plots(summary, rows)
        if verbose:
            print(f"[eval] CSV: {csv_path}")
            print(f"[eval] JSON: {json_path}")
            print(f"[eval] Plots: {PLOTS_DIR}")

    return summary, rows


def _make_plots(summary, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[eval] matplotlib unavailable, skipping plots: {exc}")
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    method_names = list(summary["methods"].keys())
    colors = {"baseline_dwt_dct_svd": "#4C72B0", "neural_keyed": "#DD8452"}
    labels = {"baseline_dwt_dct_svd": "Baseline DWT-DCT-SVD",
              "neural_keyed": "Neural keyed (ours)"}

    # 1) sequential cycles: invisibility + robustness of msg1 across cycles
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cycles = [1, 2, 3]
    for m in method_names:
        seq = summary["methods"][m]["sequential_clean"]
        psnr = [seq[str(c)]["psnr_mean"] for c in cycles]
        acc1 = [seq[str(c)]["acc_msg1_mean"] for c in cycles]
        ber1 = [seq[str(c)]["ber_msg1_mean"] for c in cycles]
        axes[0].plot(cycles, psnr, marker="o", label=labels.get(m, m),
                     color=colors.get(m))
        axes[1].plot(cycles, acc1, marker="o", label=f"{labels.get(m, m)} Acc(msg1)",
                     color=colors.get(m))
        axes[1].plot(cycles, [(1 - b) for b in ber1], marker="x", linestyle="--",
                     alpha=0.55, color=colors.get(m))
    axes[0].set_title("Invisibility vs sequential cycles")
    axes[0].set_xlabel("Sequential cycles")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_xticks(cycles)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].axvline(2, color="gray", linestyle=":", alpha=0.6)
    axes[1].set_title("Recoverability of msg_1 after msg_N (key=0)")
    axes[1].set_xlabel("Sequential cycles (highlight: msg1 after msg2)")
    axes[1].set_ylabel("Bit accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_xticks(cycles)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sequential_cycles.png", dpi=140)
    plt.close(fig)

    # 2) robustness after seq2 per attack (Acc msg1)
    attacks = [a for a in summary["methods"][method_names[0]]["robustness_after_seq2"].keys()]
    x = np.arange(len(attacks))
    width = 0.8 / max(1, len(method_names))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for j, m in enumerate(method_names):
        rob = summary["methods"][m]["robustness_after_seq2"]
        vals = [rob[a]["acc_msg1_mean"] if rob[a] else 0.0 for a in attacks]
        ax.bar(x + (j - (len(method_names) - 1) / 2) * width, vals, width,
               label=labels.get(m, m), color=colors.get(m))
    ax.axhline(0.5, color="red", linestyle="--", alpha=0.5, label="chance (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Bit accuracy of msg_1 (key=0)")
    ax.set_title("Robustness after 2 sequential embeddings + attack")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "robustness_after_seq2.png", dpi=140)
    plt.close(fig)

    # 3) trade-off (invisibility vs robustness) + cost
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in method_names:
        rob = summary["methods"][m]["robustness_after_seq2"]
        xs, ys = [], []
        for a, d in rob.items():
            if d:
                xs.append(d["psnr_mean"])
                ys.append(d["acc_msg1_mean"])
        axes[0].scatter(xs, ys, label=labels.get(m, m), color=colors.get(m), alpha=0.8)
        # annotate sequential clean point
        seq2 = summary["methods"][m]["sequential_clean"]["2"]
        if seq2:
            axes[0].scatter([seq2["psnr_mean"]], [seq2["acc_msg1_mean"]],
                            marker="*", s=180, color=colors.get(m), edgecolors="black")
    axes[0].set_xlabel("PSNR (dB, invisibility ->)")
    axes[0].set_ylabel("Acc(msg1) after seq2 + attack (robustness ->)")
    axes[0].set_title("Invisibility vs robustness trade-off")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].text(0.02, 0.02,
                 f"Capacity: 32 bits/mark; neural 3 keys = 96 co-existing bits",
                 transform=axes[0].transAxes, fontsize=7.5, color="dimgray")

    enc = [summary["methods"][m]["avg_encode_ms"] for m in method_names]
    dec = [summary["methods"][m]["avg_decode_ms"] for m in method_names]
    xx = np.arange(len(method_names))
    axes[1].bar(xx - 0.18, enc, 0.36, label="encode ms", color="#55A868")
    axes[1].bar(xx + 0.18, dec, 0.36, label="decode ms", color="#C44E52")
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels([labels.get(m, m) for m in method_names], fontsize=8)
    axes[1].set_ylabel("ms / image")
    axes[1].set_title("Runtime cost (CPU/available device)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "tradeoff_cost.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=5)
    parser.add_argument("--source", choices=["auto", "coco", "samples"], default="auto")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()
    run_evaluation(n_images=args.n_images, source=args.source,
                   checkpoint=args.checkpoint)
