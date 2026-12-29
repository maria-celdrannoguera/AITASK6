"""Single-command demo / smoke test for the sequential watermarking project.

Runs:
  * classical baseline (DWT-DCT-SVD)
  * keyed neural model (ours): msg1 -> msg2 (-> msg3), attacks, recovery of msg1
  * writes results/eval_metrics.csv, results/eval_summary.json and plots

Usage:
    python scripts/demo.py
    python scripts/demo.py --n_images 5 --source samples
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate import run_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=3,
                        help="number of test images (small value = fast smoke test)")
    parser.add_argument("--source", choices=["auto", "coco", "samples"], default="auto")
    parser.add_argument("--checkpoint", type=str, default="")
    args = parser.parse_args()

    summary, rows = run_evaluation(n_images=args.n_images, source=args.source,
                                   checkpoint=args.checkpoint, save_outputs=True,
                                   verbose=True)

    print("\n=== STAR REQUIREMENT ===")
    star = summary.get("star_metric", {})
    for method, metrics in star.items():
        print(f"{method:<22} | Acc(msg_1 after msg_2) = {metrics['acc_msg1_after_msg2']} "
              f"| Acc(msg_2 after msg_2) = {metrics['acc_msg2_after_msg2']} "
              f"| PSNR(seq2) = {metrics['psnr_after_seq2']} dB")

    print("\n=== SEQUENTIAL CLEAN (mean over images) ===")
    for method, m in summary["methods"].items():
        seq = m["sequential_clean"]
        print(f"{method}:")
        for c in ("1", "2", "3"):
            d = seq[c]
            if d:
                print(f"  cycles={c}: PSNR={d['psnr_mean']:.2f} dB SSIM={d['ssim_mean']:.3f} "
                      f"Acc(msg1)={d['acc_msg1_mean']:.3f} BER(msg1)={d['ber_msg1_mean']:.3f} "
                      f"Acc(last)={d['acc_last_mean']:.3f}")

    print("\n=== ROBUSTNESS AFTER SEQ2 (selected attacks, Acc(msg1)) ===")
    selected = ["clean", "jpeg_q50", "jpeg_q30", "noise_s10", "crop_keep90",
                "scale_050", "blur_gauss", "sharpen", "regen_light"]
    header = f"{'attack':<14}" + "".join(f"{m:>24}" for m in summary["methods"])
    print(header)
    for a in selected:
        if a not in summary["methods"][next(iter(summary["methods"]))]["robustness_after_seq2"]:
            continue
        line = f"{a:<14}"
        for m in summary["methods"]:
            d = summary["methods"][m]["robustness_after_seq2"][a]
            line += f"{(d['acc_msg1_mean'] if d else float('nan')):>24.3f}"
        print(line)

    print("\nOutputs: results/eval_metrics.csv, results/eval_summary.json, results/plots/")


if __name__ == "__main__":
    main()
