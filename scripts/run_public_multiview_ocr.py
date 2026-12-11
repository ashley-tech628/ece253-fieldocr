"""Locked development/evaluation study of OCR-aware multi-view restoration.

The method extends the existing low-light and motion-blur project. Ground-truth
words are used to choose two gate parameters on a new development set only.
The evaluation set is disjoint by image index AND normalized word string.
All restoration branches and the RapidOCR checkpoint are frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from rapidocr_onnxruntime import RapidOCR

from run_adaptive_lowlight_study import darken, denoise_clahe, recognize, splits
from run_confirmatory_lowlight import new_indices
from run_public_ocr_experiment import (
    PARQUET, PILOT_INDICES, clahe, edit_distance, load_nafnet,
    load_zero_dce, resized_word, sha256, synthetic_inputs, torch_restore,
)

SEED = 2532073
EXPOSURE = 0.055
SCALES = (1.0, 2.0)
MARGINS = (0.0, 0.01, 0.03, 0.05, 0.10)
VOTE_BONUSES = (0.0, 0.02, 0.05, 0.08)
CONDITIONS = ("low", "blur", "mixed")


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fresh_split(labels: list[str], dev_count: int, eval_count: int) -> tuple[list[int], list[int], list[int]]:
    old_dev, old_eval, earlier = splits(labels, 200, 400)
    confirmatory, _ = new_indices(labels, 400)
    blocked = set(earlier) | set(old_dev) | set(old_eval) | set(confirmatory) | PILOT_INDICES
    # One image per normalized word prevents duplicate spellings crossing the split.
    eligible = [i for i, word in enumerate(labels) if i not in blocked and 3 <= len(word.strip()) <= 16]
    random.Random(SEED).shuffle(eligible)
    unique = {}
    for index in eligible:
        unique.setdefault(labels[index].strip().upper(), index)
    chosen = list(unique.values())
    if len(chosen) < dev_count + eval_count:
        raise ValueError(f"Only {len(chosen)} unused distinct words; request fewer than {dev_count + eval_count}")
    return sorted(chosen[:dev_count]), sorted(chosen[dev_count:dev_count + eval_count]), sorted(blocked)


def gamma_clahe(image: np.ndarray) -> np.ndarray:
    bright = np.clip(np.rint(255 * np.power(image.astype(np.float32) / 255.0, 0.65)), 0, 255).astype(np.uint8)
    return clahe(bright)


def unsharp(image: np.ndarray) -> np.ndarray:
    smooth = cv2.GaussianBlur(image, (0, 0), 1.2)
    return cv2.addWeighted(image, 1.5, smooth, -0.5, 0)


def branches(condition: str, image: np.ndarray, zero: object, naf: object) -> dict[str, np.ndarray]:
    result = {"raw": image}
    if condition in ("low", "mixed"):
        result["clahe"] = clahe(image)
        result["denoise_clahe"] = denoise_clahe(image, 12.0)
        result["gamma_clahe"] = gamma_clahe(image)
        result["zero_dce"] = torch_restore(image, zero, zero_dce=True)
    if condition in ("blur", "mixed"):
        result["nafnet"] = torch_restore(image, naf, zero_dce=False)
    if condition == "blur":
        result["unsharp"] = unsharp(image)
    if condition == "mixed":
        result["clahe_unsharp"] = unsharp(result["clahe"])
    return result


def predict_views(ocr: RapidOCR, images: dict[str, np.ndarray], gt: str,
                  split: str, condition: str, index: int) -> list[dict]:
    rows = []
    for branch, image in images.items():
        for scale in SCALES:
            view = image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            prediction, confidence, ocr_ms = recognize(ocr, view)
            rows.append({"split": split, "condition": condition, "dataset_index": index,
                         "ground_truth": gt, "branch": branch, "scale": scale,
                         "prediction": prediction, "confidence": round(confidence, 6),
                         "exact": int(prediction == gt), "ocr_ms": round(ocr_ms, 3)})
    return rows


def baseline(group: list[dict], condition: str) -> dict:
    lookup = {(r["branch"], r["scale"]): r for r in group}
    raw = lookup[("raw", 1.0)]
    if condition == "low":
        names = ("clahe", "zero_dce", "denoise_clahe")
    elif condition == "blur":
        names = ("nafnet",)
    else:
        names = ("clahe", "nafnet")
    best = max((lookup[(name, 1.0)] for name in names), key=lambda r: r["confidence"])
    return best if best["confidence"] >= 0.35 and best["confidence"] > raw["confidence"] + 0.01 else raw


def gate(group: list[dict], margin: float, bonus: float) -> dict:
    raw = next(r for r in group if r["branch"] == "raw" and r["scale"] == 1.0)
    votes = Counter(r["prediction"] for r in group if r["prediction"] and r["confidence"] >= 0.35)
    candidates = []
    for order, row in enumerate(group):
        if not row["prediction"] or row["confidence"] < 0.35:
            continue
        support = min(votes[row["prediction"]] - 1, 3)
        score = row["confidence"] + bonus * support
        candidates.append((score, row["confidence"], -order, row))
    if not candidates:
        return raw
    score, _, _, best = max(candidates, key=lambda item: item[:3])
    return best if score > raw["confidence"] + margin else raw


def summarize(rows: list[dict], method: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["condition"])].append(row)
    output = []
    for (split, condition), part in sorted(groups.items()):
        output.append({"split": split, "condition": condition, "method": method,
                       "n": len(part), "exact": sum(r["exact"] for r in part),
                       "exact_pct": round(100 * np.mean([r["exact"] for r in part]), 2),
                       "cer": round(sum(edit_distance(r["ground_truth"], r["prediction"]) for r in part) /
                                    sum(len(r["ground_truth"]) for r in part), 4)})
    return output


def paired_ci(left: list[dict], right: list[dict], seed: int) -> dict:
    right_by_id = {(r["condition"], r["dataset_index"]): r for r in right}
    delta = np.array([r["exact"] - right_by_id[(r["condition"], r["dataset_index"])]["exact"] for r in left])
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(4000, len(delta)))].mean(axis=1)
    return {"delta_pp": round(100 * float(delta.mean()), 2),
            "ci_low_pp": round(100 * float(np.quantile(draws, .025)), 2),
            "ci_high_pp": round(100 * float(np.quantile(draws, .975)), 2),
            "rescued": int((delta > 0).sum()), "harmed": int((delta < 0).sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--eval-count", type=int, default=250)
    parser.add_argument("--conditions", default="low,blur,mixed")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/public_multiview_ocr"))
    args = parser.parse_args()
    conditions = tuple(args.conditions.split(","))
    if not conditions or any(c not in CONDITIONS for c in conditions) or len(set(conditions)) != len(conditions):
        parser.error("--conditions must be unique names from low,blur,mixed")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if args.dev_count < 30 or args.eval_count < 50:
        parser.error("Use at least 30 development and 50 evaluation words")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(PARQUET)
    labels = table.column("text").to_pylist()
    dev, test, blocked = fresh_split(labels, args.dev_count, args.eval_count)
    ocr = RapidOCR()
    zero = load_zero_dce(args.device) if any(c in ("low", "mixed") for c in conditions) else None
    naf = load_nafnet(args.device) if any(c in ("blur", "mixed") for c in conditions) else None
    candidate_rows = []
    started = time.perf_counter()
    for split, indices in (("dev", dev), ("eval", test)):
        for position, index in enumerate(indices, 1):
            record = table.slice(index, 1).to_pylist()[0]
            clean = resized_word(record["image"]["bytes"])
            gt = record["text"].strip().upper()
            generated = None
            for condition in conditions:
                if condition == "low":
                    source = darken(clean, index, EXPOSURE)
                else:
                    if generated is None:
                        generated = synthetic_inputs(clean, 999 * 100000 + index)[0]
                    source = generated[condition]
                candidate_rows.extend(predict_views(ocr, branches(condition, source, zero, naf), gt,
                                                     split, condition, index))
            if position % 25 == 0 or position == len(indices):
                save_csv(args.output / "per_candidate.csv", candidate_rows)
                print(f"{split} {position}/{len(indices)}; {time.perf_counter()-started:.1f}s", flush=True)
    grouped = defaultdict(list)
    for row in candidate_rows:
        grouped[(row["split"], row["condition"], row["dataset_index"])].append(row)
    baseline_rows = []
    for key, group in grouped.items():
        baseline_rows.append({**baseline(group, key[1]), "method": "fixed_single_scale_gate"})
    tuning = []
    locked = {}
    for condition in conditions:
        dev_groups = [group for (split, name, _), group in grouped.items() if split == "dev" and name == condition]
        for margin in MARGINS:
            for bonus in VOTE_BONUSES:
                chosen = [gate(group, margin, bonus) for group in dev_groups]
                tuning.append({"condition": condition, "margin": margin, "vote_bonus": bonus,
                               "dev_n": len(chosen), "dev_exact": sum(r["exact"] for r in chosen)})
        options = [r for r in tuning if r["condition"] == condition]
        best = max(options, key=lambda r: (r["dev_exact"], r["margin"], -r["vote_bonus"]))
        locked[condition] = (best["margin"], best["vote_bonus"])
    selected_rows = []
    for (split, condition, _), group in grouped.items():
        margin, bonus = locked[condition]
        selected_rows.append({**gate(group, margin, bonus), "method": "dev_locked_multiview_gate"})
    save_csv(args.output / "dev_tuning.csv", tuning)
    save_csv(args.output / "selected_per_image.csv", baseline_rows + selected_rows)
    summary = summarize(baseline_rows, "fixed_single_scale_gate") + summarize(selected_rows, "dev_locked_multiview_gate")
    for name, branch, scale in (("raw_1x", "raw", 1.0), ("raw_2x", "raw", 2.0),
                                ("clahe_1x", "clahe", 1.0), ("nafnet_1x", "nafnet", 1.0)):
        subset = [{**r, "method": name} for r in candidate_rows if r["branch"] == branch and r["scale"] == scale]
        summary.extend(summarize(subset, name))
    save_csv(args.output / "summary.csv", summary)
    comparisons = []
    for condition in conditions:
        left = [r for r in selected_rows if r["split"] == "eval" and r["condition"] == condition]
        right = [r for r in baseline_rows if r["split"] == "eval" and r["condition"] == condition]
        comparisons.append({"condition": condition, "n": len(left), **paired_ci(left, right, SEED + CONDITIONS.index(condition))})
    save_csv(args.output / "paired_eval.csv", comparisons)
    info = {"dataset": "IIIT5K test word crops", "source_sha256": sha256(PARQUET),
            "seed": SEED, "prior_indices_excluded": len(blocked), "dev_indices": dev,
            "eval_indices": test, "split_rule": "unused indices, unique GT strings across dev/eval",
            "conditions": conditions, "low_exposure": EXPOSURE,
            "blur_mixed_generation": "same synthetic_inputs recipe as initial public IIIT5K study",
            "gate_parameters_selected_on": "new development GT only", "locked_parameters": locked,
            "evaluation_used_for_tuning": False, "ocr": "frozen RapidOCR recognition, no detection",
            "seconds": round(time.perf_counter() - started, 1)}
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    lines = ["# Public multi-view OCR experiment", "", "Development parameters were frozen before evaluating new word crops.",
             "The primary comparison is dev-locked multi-view gate versus the fixed single-scale gate on the same evaluation words.",
             "Results are public word OCR, not equipment-ID accuracy. Both degradations are simulated.", "",
             "| Split | Condition | Method | Exact | CER |", "|---|---|---|---:|---:|"]
    for row in summary:
        if row["method"] in ("fixed_single_scale_gate", "dev_locked_multiview_gate"):
            lines.append(f"| {row['split']} | {row['condition']} | {row['method']} | {row['exact']}/{row['n']} ({row['exact_pct']}%) | {row['cer']} |")
    lines += ["", "| Condition | Eval gain pp | Exploratory paired 95% CI | Rescued | Harmed |",
              "|---|---:|---:|---:|---:|"]
    for row in comparisons:
        lines.append(f"| {row['condition']} | {row['delta_pp']:+.2f} | [{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}] | {row['rescued']} | {row['harmed']} |")
    (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
