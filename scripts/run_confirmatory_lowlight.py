"""Locked holdout confirmation of adaptive denoising in ECE253 low-light OCR.

This script was specified after inspecting the prior 400-word exploratory
evaluation. It samples 400 further IIIT5K word identities that were unused in
all prior studies. The sole primary comparison is adaptive-denoise gate versus
the otherwise identical gate without a denoising branch at exposure 0.055.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from rapidocr_onnxruntime import RapidOCR

from run_public_ocr_experiment import (
    PARQUET, PILOT_INDICES, ROOT, ZERO_DIR, clahe, edit_distance,
    load_zero_dce, resized_word, sha256, torch_restore,
)
from run_adaptive_lowlight_study import (
    LEVELS, darken, denoise_clahe, estimate_noise_strength, recognize, splits,
)


NEW_HOLDOUT_SEED = 2532029
MARGIN = 0.01
FIXED_H = 12.0
METHODS = ("raw", "clahe", "zero_dce", "fixed_denoise_clahe", "adaptive_denoise_clahe")
SELECTORS = {
    "gate_without_denoise": ("raw", "clahe", "zero_dce"),
    "gate_fixed_denoise": ("raw", "clahe", "zero_dce", "fixed_denoise_clahe"),
    "gate_adaptive_denoise": ("raw", "clahe", "zero_dce", "adaptive_denoise_clahe"),
}


def save(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def new_indices(labels: list[str], count: int) -> tuple[list[int], set[int]]:
    old_dev, old_eval, earlier = splits(labels, 200, 400)
    used = set(earlier) | set(old_dev) | set(old_eval)
    eligible = [i for i, word in enumerate(labels) if 3 <= len(word.strip()) <= 16 and i not in PILOT_INDICES and i not in used]
    if count > len(eligible):
        raise ValueError(f"Requested {count} word identities; only {len(eligible)} unused")
    chosen = sorted(random.Random(NEW_HOLDOUT_SEED).sample(eligible, count))
    assert not (set(chosen) & used)
    return chosen, used


def gate(group: dict[str, dict[str, object]], methods: tuple[str, ...]) -> dict[str, object]:
    raw = group["raw"]
    best = max((group[name] for name in methods[1:]),
               key=lambda r: (float(r["confidence"]), -methods.index(str(r["method"]))))
    if float(best["confidence"]) > float(raw["confidence"]) + MARGIN and float(best["confidence"]) >= 0.35:
        return best
    return raw


def paired(left: list[int], right: list[int], seed: int) -> dict[str, object]:
    delta = np.asarray(left, np.int8) - np.asarray(right, np.int8)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(5000, len(delta)))
    estimates = delta[draws].mean(axis=1)
    return {"delta_pp": round(100 * float(delta.mean()), 3),
        "ci_low_pp": round(100 * float(np.quantile(estimates, .025)), 3),
        "ci_high_pp": round(100 * float(np.quantile(estimates, .975)), 3),
        "rescued": int((delta > 0).sum()), "harmed": int((delta < 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "confirmatory_lowlight_400")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    table = pq.read_table(PARQUET)
    selected, used = new_indices(table.column("text").to_pylist(), args.count)
    model = load_zero_dce(args.device)
    ocr = RapidOCR()
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for position, index in enumerate(selected, 1):
        record = table.slice(index, 1).to_pylist()[0]
        clean = resized_word(record["image"]["bytes"])
        gt = record["text"].strip().upper()
        for exposure in LEVELS:
            raw = darken(clean, index, exposure)
            sigma, adaptive_h = estimate_noise_strength(raw)
            group: dict[str, dict[str, object]] = {}
            for method in METHODS:
                start = time.perf_counter()
                if method == "raw":
                    image = raw
                elif method == "clahe":
                    image = clahe(raw)
                elif method == "zero_dce":
                    image = torch_restore(raw, model, zero_dce=True)
                elif method == "fixed_denoise_clahe":
                    image = denoise_clahe(raw, FIXED_H)
                else:
                    image = denoise_clahe(raw, adaptive_h)
                restoration_ms = 0.0 if method == "raw" else (time.perf_counter() - start) * 1000
                prediction, confidence, ocr_ms = recognize(ocr, image)
                group[method] = {"dataset_index": index, "exposure": exposure, "method": method,
                    "ground_truth": gt, "prediction": prediction, "confidence": round(confidence, 6),
                    "exact": int(prediction == gt), "edit_distance": edit_distance(gt, prediction),
                    "gt_characters": len(gt), "psnr_db": round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 5),
                    "ssim": round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 6),
                    "restore_ms": round(restoration_ms, 3), "ocr_ms": round(ocr_ms, 3),
                    "estimated_noise_sigma": round(sigma, 4), "denoise_h": round(adaptive_h, 4),
                    "selected_branch": method}
            rows.extend(group.values())
            for name, methods in SELECTORS.items():
                winner = gate(group, methods)
                selected_row = dict(winner)
                selected_row["method"] = name
                selected_row["selected_branch"] = winner["method"]
                selected_row["restore_ms"] = round(sum(float(group[m]["restore_ms"]) for m in methods), 3)
                selected_row["ocr_ms"] = round(sum(float(group[m]["ocr_ms"]) for m in methods), 3)
                rows.append(selected_row)
        if position % 25 == 0 or position == len(selected):
            save(args.output / "per_image.csv", rows)
            print(f"{position}/{len(selected)} words; {time.perf_counter()-started:.1f}s", flush=True)

    summary = []
    comparisons = []
    for exposure in LEVELS:
        for method in METHODS + tuple(SELECTORS):
            part = [r for r in rows if r["exposure"] == exposure and r["method"] == method]
            summary.append({"exposure": exposure, "method": method, "words": len(part),
                "exact": sum(int(r["exact"]) for r in part),
                "exact_pct": round(100 * np.mean([int(r["exact"]) for r in part]), 2),
                "pooled_cer": round(sum(int(r["edit_distance"]) for r in part) / sum(int(r["gt_characters"]) for r in part), 5),
                "median_restore_ms": round(float(np.median([float(r["restore_ms"]) for r in part])), 2),
                "median_ocr_ms": round(float(np.median([float(r["ocr_ms"]) for r in part])), 2)})
        lookup = {(int(r["dataset_index"]), r["method"]): int(r["exact"]) for r in rows if r["exposure"] == exposure}
        for left, right in (("gate_adaptive_denoise", "gate_without_denoise"),
                            ("gate_adaptive_denoise", "gate_fixed_denoise"),
                            ("adaptive_denoise_clahe", "fixed_denoise_clahe"),
                            ("gate_adaptive_denoise", "raw")):
            stats = paired([lookup[(i, left)] for i in selected], [lookup[(i, right)] for i in selected],
                           seed=NEW_HOLDOUT_SEED + round(exposure * 1000))
            comparisons.append({"exposure": exposure, "left": left, "right": right, "n_words": len(selected), **stats})
    save(args.output / "summary.csv", summary)
    save(args.output / "paired_differences.csv", comparisons)
    manifest = {"scope": "new disjoint IIIT5K public-word holdout under synthetic low light",
        "primary_comparison": "gate_adaptive_denoise minus gate_without_denoise at exposure 0.055",
        "secondary_comparisons": "fixed-vs-adaptive denoising, raw comparisons, exposures 0.11/0.22",
        "locked_margin": MARGIN, "fixed_h": FIXED_H,
        "noise_adaptation": "h=clip(6+1.2*MAD_sRGB,8,24); dark-pixel residual; all fixed before holdout",
        "source_dataset_sha256": sha256(PARQUET), "zero_dce_sha256": sha256(ZERO_DIR / "snapshots" / "Epoch99.pth"),
        "selected_indices": selected, "previously_used_indices": sorted(used),
        "exposures": LEVELS, "seed": NEW_HOLDOUT_SEED, "device": args.device,
        "hardware": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__,
        "runtime_seconds": round(time.perf_counter() - started, 2),
        "limitations": ["same public IIIT5K source, distinct word identities", "synthetic corruption", "not real equipment labels"]}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = ["# Locked confirmatory low-light result", "",
        f"{len(selected)} new IIIT5K word identities, disjoint from all prior public experiments; synthetic low illumination.",
        "Primary contrast fixed before this holdout: adaptive-denoise gate versus identical gate without denoising at exposure 0.055.",
        "Confidence margin 0.01 and adaptive denoising function are frozen from the earlier development phase.", "",
        "| Exposure | Method | Exact | CER |", "|---:|---|---:|---:|"]
    for item in summary:
        report.append(f"| {item['exposure']:.3f} | {item['method']} | {item['exact']}/{item['words']} ({item['exact_pct']}%) | {item['pooled_cer']} |")
    report += ["", "| Exposure | Comparison | Difference (pp) | Exploratory 95% paired bootstrap CI | Rescued / harmed |",
        "|---:|---|---:|---:|---:|"]
    for item in comparisons:
        report.append(f"| {item['exposure']:.3f} | {item['left']} − {item['right']} | {item['delta_pp']:+.2f} | [{item['ci_low_pp']:+.2f}, {item['ci_high_pp']:+.2f}] | {item['rescued']} / {item['harmed']} |")
    report += ["", "Only the first listed primary contrast was designated before this holdout. Other contrasts are secondary/exploratory."]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved {args.output}: {len(rows)} records", flush=True)


if __name__ == "__main__":
    main()
