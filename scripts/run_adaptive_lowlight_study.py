"""ECE253: noise-aware, OCR-consensus low-light study on disjoint IIIT5K words.

This extends the original low-light artifact branch without changing the project.
It compares raw, CLAHE, Zero-DCE, denoising->CLAHE, and two development-tuned
OCR selectors across three predeclared synthetic exposure levels. The word
identities are disjoint from both earlier public experiments and their pilots.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import rapidocr_onnxruntime
import torch
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_public_ocr_experiment import (
    PARQUET, PILOT_INDICES, ROOT, ZERO_DIR, clahe, edit_distance,
    load_zero_dce, resized_word, sha256, torch_restore,
)


LEVELS = (0.055, 0.11, 0.22)
BASE_METHODS = ("raw", "clahe", "zero_dce", "denoise_clahe")
MARGINS = (0.0, 0.01, 0.03, 0.05, 0.10)
BONUSES = (0.0, 0.03, 0.06)
PREVIOUS_SEED = 999
FOLLOWUP_SEED = 2027
NEW_SEED = 2532028


def splits(labels: list[str], dev_count: int, eval_count: int) -> tuple[list[int], list[int], list[int]]:
    eligible = [i for i, word in enumerate(labels) if 3 <= len(word.strip()) <= 16 and i not in PILOT_INDICES]
    earlier = set(random.Random(PREVIOUS_SEED).sample(eligible, 300))
    remaining = [i for i in eligible if i not in earlier]
    earlier.update(random.Random(FOLLOWUP_SEED).sample(remaining, 500))
    unused = [i for i in eligible if i not in earlier]
    if dev_count + eval_count > len(unused):
        raise ValueError("Too few unused eligible words")
    selected = random.Random(NEW_SEED).sample(unused, dev_count + eval_count)
    assert not (set(selected) & earlier)
    return sorted(selected[:dev_count]), sorted(selected[dev_count:]), sorted(earlier)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(y * 255), 0, 255).astype(np.uint8)


def darken(clean: np.ndarray, index: int, exposure: float) -> np.ndarray:
    """Fixed scene geometry; exposure-dependent shot noise and read noise."""
    rng = np.random.default_rng(NEW_SEED * 10000 + index * 10 + LEVELS.index(exposure))
    h, w = clean.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    x = x / max(w - 1, 1)
    y = y / max(h - 1, 1)
    center = 0.45 + 0.12 * np.sin(index * 0.37)
    field = 0.45 + 0.55 * np.exp(-((x - center) ** 2 + (y - 0.4) ** 2) / 0.55 ** 2)
    signal = srgb_to_linear(clean) * (exposure * field[:, :, None])
    photons = 250.0
    shot = rng.standard_normal(signal.shape, dtype=np.float32) * np.sqrt(np.maximum(signal, 1e-6) / photons)
    read = rng.standard_normal(signal.shape, dtype=np.float32) * 0.0035
    return linear_to_srgb(signal + shot + read)


def estimate_noise_strength(image: np.ndarray) -> tuple[float, float]:
    """Robust high-frequency residual on darker pixels; fixed mapping to NLM h."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    values = residual[gray <= np.quantile(gray, 0.65)]
    center = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - center)))
    return sigma, float(np.clip(6.0 + 1.2 * sigma, 8.0, 24.0))


def denoise_clahe(image: np.ndarray, h: float) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 7, 21)
    return clahe(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))


def recognize(ocr: RapidOCR, image: np.ndarray) -> tuple[str, float, float]:
    start = time.perf_counter()
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=False, use_cls=False)
    elapsed = (time.perf_counter() - start) * 1000
    if not result:
        return "", 0.0, elapsed
    return str(result[0][0]).strip().upper(), float(result[0][1]), elapsed


def save_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(group: dict[str, dict[str, object]], margin: float, bonus: float) -> dict[str, object]:
    raw = group["raw"]
    alternatives = [group[name] for name in BASE_METHODS[1:]]
    scored = []
    for candidate in alternatives:
        prediction = str(candidate["prediction"])
        agreement = bool(prediction) and sum(str(other["prediction"]) == prediction for other in alternatives) >= 2
        score = float(candidate["confidence"]) + (bonus if agreement else 0.0)
        scored.append((score, -BASE_METHODS.index(str(candidate["method"])), candidate))
    best_score, _, best = max(scored, key=lambda value: value[:2])
    if best_score > float(raw["confidence"]) + margin and float(best["confidence"]) >= 0.35:
        return best
    return raw


def grouped(rows: list[dict[str, object]], split: str) -> dict[tuple[int, float], dict[str, dict[str, object]]]:
    groups: dict[tuple[int, float], dict[str, dict[str, object]]] = defaultdict(dict)
    for row in rows:
        if row["split"] == split and row["method"] in BASE_METHODS:
            groups[(int(row["dataset_index"]), float(row["exposure"]))][str(row["method"])] = row
    if any(set(group) != set(BASE_METHODS) for group in groups.values()):
        raise ValueError("Incomplete method group")
    return groups


def tuned_selectors(rows: list[dict[str, object]]) -> tuple[dict[str, tuple[float, float]], list[dict[str, object]]]:
    dev = grouped(rows, "dev")
    tuning = []
    for margin in MARGINS:
        for bonus in BONUSES:
            chosen = [select(group, margin, bonus) for group in dev.values()]
            tuning.append({"margin": margin, "agreement_bonus": bonus, "n": len(chosen),
                "exact": sum(int(row["exact"]) for row in chosen),
                "accuracy": sum(int(row["exact"]) for row in chosen) / len(chosen)})
    locked = {}
    for name, options in (("confidence_gate", [r for r in tuning if r["agreement_bonus"] == 0.0]),
                          ("consensus_gate", [r for r in tuning if r["agreement_bonus"] > 0.0])):
        winner = max(options, key=lambda r: (r["accuracy"], r["margin"], -r["agreement_bonus"]))
        locked[name] = (float(winner["margin"]), float(winner["agreement_bonus"]))
    return locked, tuning


def append_selector_rows(rows: list[dict[str, object]], split: str, name: str, settings: tuple[float, float]) -> list[dict[str, object]]:
    margin, bonus = settings
    output = []
    for (index, exposure), group in grouped(rows, split).items():
        chosen = select(group, margin, bonus)
        new = dict(chosen)
        new["method"] = name
        new["selected_branch"] = chosen["method"]
        new["restore_ms"] = round(sum(float(r["restore_ms"]) for r in group.values()), 3)
        new["ocr_ms"] = round(sum(float(r["ocr_ms"]) for r in group.values()), 3)
        output.append(new)
    return output


def summarize(rows: list[dict[str, object]], output: Path) -> list[dict[str, object]]:
    summary = []
    methods = list(BASE_METHODS) + ["confidence_gate", "consensus_gate"]
    for split in ("dev", "eval"):
        for exposure in LEVELS:
            for method in methods:
                part = [r for r in rows if r["split"] == split and r["exposure"] == exposure and r["method"] == method]
                if not part:
                    continue
                summary.append({"split": split, "exposure": exposure, "method": method,
                    "words": len(part), "exact": sum(int(r["exact"]) for r in part),
                    "exact_pct": round(100 * np.mean([int(r["exact"]) for r in part]), 2),
                    "pooled_cer": round(sum(int(r["edit_distance"]) for r in part) / sum(int(r["gt_characters"]) for r in part), 5),
                    "mean_psnr_db": round(float(np.mean([float(r["psnr_db"]) for r in part])), 3),
                    "mean_ssim": round(float(np.mean([float(r["ssim"]) for r in part])), 4),
                    "median_restore_ms": round(float(np.median([float(r["restore_ms"]) for r in part])), 2),
                    "median_ocr_ms": round(float(np.median([float(r["ocr_ms"]) for r in part])), 2)})
    save_rows(output / "summary.csv", summary)
    return summary


def paired_bootstrap(rows: list[dict[str, object]], output: Path) -> list[dict[str, object]]:
    part = [r for r in rows if r["split"] == "eval"]
    groups = grouped(part, "eval")
    # Add selector rows from the full records for paired comparison.
    by_key = {(int(r["dataset_index"]), float(r["exposure"]), str(r["method"])): r for r in part}
    comparisons = []
    rng = np.random.default_rng(2532028)
    for exposure in LEVELS:
        keys = sorted(index for index, level in groups if level == exposure)
        for method in ("clahe", "zero_dce", "denoise_clahe", "confidence_gate", "consensus_gate"):
            differences = np.array([int(by_key[(i, exposure, method)]["exact"]) - int(by_key[(i, exposure, "raw")]["exact"]) for i in keys])
            draws = rng.integers(0, len(keys), size=(2000, len(keys)))
            estimates = differences[draws].mean(axis=1)
            comparisons.append({"exposure": exposure, "method": method, "vs": "raw", "n_words": len(keys),
                "delta_pp": round(100 * float(differences.mean()), 2),
                "ci_low_pp": round(100 * float(np.quantile(estimates, .025)), 2),
                "ci_high_pp": round(100 * float(np.quantile(estimates, .975)), 2),
                "rescued": int((differences > 0).sum()), "harmed": int((differences < 0).sum())})
    save_rows(output / "paired_differences.csv", comparisons)
    return comparisons


def figure(summary: list[dict[str, object]], path: Path) -> None:
    colors = {"raw": "#253e56", "clahe": "#87a8b9", "zero_dce": "#bb7f2b",
              "denoise_clahe": "#d9a441", "confidence_gate": "#7495a5", "consensus_gate": "#187a71"}
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, color in colors.items():
        part = [r for r in summary if r["split"] == "eval" and r["method"] == method]
        ax.plot([float(r["exposure"]) for r in part], [float(r["exact_pct"]) for r in part],
                marker="o", label=method.replace("_", " "), color=color)
    ax.set_xlabel("Simulated linear exposure factor")
    ax.set_ylabel("Exact word accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=.25)
    ax.legend(ncol=2)
    ax.set_title("Noise-aware low-light OCR on disjoint public words")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-count", type=int, default=200)
    parser.add_argument("--eval-count", type=int, default=400)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "adaptive_lowlight_disjoint")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    table = pq.read_table(PARQUET)
    dev_indices, eval_indices, excluded = splits(table.column("text").to_pylist(), args.dev_count, args.eval_count)
    model = load_zero_dce(args.device)
    ocr = RapidOCR()
    rows: list[dict[str, object]] = []
    clear_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for split, indices in (("dev", dev_indices), ("eval", eval_indices)):
        for position, index in enumerate(indices, 1):
            record = table.slice(index, 1).to_pylist()[0]
            clean = resized_word(record["image"]["bytes"])
            target = record["text"].strip().upper()
            clean_prediction, _, _ = recognize(ocr, clean)
            clear_rows.append({"split": split, "dataset_index": index, "ground_truth": target,
                "prediction": clean_prediction, "exact": int(clean_prediction == target),
                "edit_distance": edit_distance(target, clean_prediction), "gt_characters": len(target)})
            for exposure in LEVELS:
                source = darken(clean, index, exposure)
                noise_sigma, denoise_h = estimate_noise_strength(source)
                candidates = {}
                for method in BASE_METHODS:
                    start = time.perf_counter()
                    if method == "raw":
                        image = source
                    elif method == "clahe":
                        image = clahe(source)
                    elif method == "zero_dce":
                        image = torch_restore(source, model, zero_dce=True)
                    else:
                        image = denoise_clahe(source, denoise_h)
                    restore_ms = (time.perf_counter() - start) * 1000 if method != "raw" else 0.0
                    prediction, confidence, ocr_ms = recognize(ocr, image)
                    candidates[method] = {"split": split, "dataset_index": index, "exposure": exposure,
                        "method": method, "ground_truth": target, "prediction": prediction,
                        "confidence": round(confidence, 6), "exact": int(prediction == target),
                        "edit_distance": edit_distance(target, prediction), "gt_characters": len(target),
                        "psnr_db": round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 5),
                        "ssim": round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 6),
                        "restore_ms": round(restore_ms, 3), "ocr_ms": round(ocr_ms, 3),
                        "estimated_noise_sigma": round(noise_sigma, 4), "denoise_h": round(denoise_h, 4),
                        "selected_branch": method}
                rows.extend(candidates.values())
            if position % 25 == 0 or position == len(indices):
                save_rows(args.output / "candidate_per_image.csv", rows)
                print(f"{split} {position}/{len(indices)}; {time.perf_counter()-started:.1f}s", flush=True)
    locked, tuning = tuned_selectors(rows)
    save_rows(args.output / "selector_tuning.csv", tuning)
    selected_rows = []
    for split in ("dev", "eval"):
        for name, settings in locked.items():
            selected_rows.extend(append_selector_rows(rows, split, name, settings))
    all_rows = rows + selected_rows
    save_rows(args.output / "clear_baseline.csv", clear_rows)
    save_rows(args.output / "all_per_image.csv", all_rows)
    summary = summarize(all_rows, args.output)
    comparisons = paired_bootstrap(all_rows, args.output)
    figure(summary, args.output / "accuracy_by_exposure.png")
    manifest = {"scope": "IIIT5K public word crops, synthetic physics-motivated low illumination",
        "dataset_sha256": sha256(PARQUET), "zero_dce_sha256": sha256(ZERO_DIR / "snapshots" / "Epoch99.pth"),
        "ocr_model_sha256": sha256(Path(rapidocr_onnxruntime.__file__).parent / "models" / "ch_PP-OCRv4_rec_infer.onnx"),
        "excluded_prior_indices": sorted(excluded), "dev_indices": dev_indices, "eval_indices": eval_indices,
        "exposure_factors": LEVELS, "shot_photon_scale": 250, "read_noise_sigma_linear": .0035,
        "noise_adaptation": "MAD of 3x3 median residual on darkest 65% of grayscale pixels; NLM h=clip(6+1.2*sigma,8,24)",
        "candidate_methods": BASE_METHODS, "selector_grid": {"margins": MARGINS, "agreement_bonuses": BONUSES},
        "locked_selectors": locked, "primary_metric": "exact word accuracy",
        "selection": "margin/bonus tuned on dev only; eval used only once after lock",
        "hardware": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__,
        "device": args.device, "runtime_seconds": round(time.perf_counter()-started, 2),
        "limitations": ["synthetic low-light, not camera-captured", "public cropped words, not equipment serials", "same OCR model on correlated processing branches", "unadjusted exploratory CIs"]}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    report = ["# ECE253 noise-aware low-light preliminary experiment", "",
        "Public IIIT5K word crops; all corruption simulated. No previous pilot/dev/eval word identity reused.",
        f"Development: {len(dev_indices)} words; locked evaluation: {len(eval_indices)} words at each of three exposure levels.",
        f"Clean-reference exact recognition on the evaluation words: {sum(int(r['exact']) for r in clear_rows if r['split'] == 'eval')}/{len(eval_indices)}.",
        f"Locked selectors: {locked}. All methods use the same frozen PP-OCRv4 recognizer.", "",
        "## Evaluation", "", "| Exposure | Method | Exact | CER | PSNR | SSIM |",
        "|---:|---|---:|---:|---:|---:|"]
    for row in summary:
        if row["split"] == "eval":
            report.append(f"| {row['exposure']:.3f} | {row['method']} | {row['exact']}/{row['words']} ({row['exact_pct']}%) | {row['pooled_cer']} | {row['mean_psnr_db']} | {row['mean_ssim']} |")
    report += ["", "Paired exact-accuracy differences versus raw with exploratory 95% bootstrap intervals are in `paired_differences.csv`.",
        "Do not present the dev-tuned selector or a single exposure cell as a pre-registered publication claim. Evaluate on independent real low-light text before asserting generalization."]
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved {args.output}; {len(all_rows)} method/image records", flush=True)


if __name__ == "__main__":
    main()
