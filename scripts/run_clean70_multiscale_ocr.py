"""Degraded-image-only OCR localization on the fixed Clean70 split.

No target text, clean image, or clean-derived orientation/ROI is used to form
OCR candidates. Target drafts are used only when scoring the six test photos.
The four overlapping tiles are a fixed, label-free way to enlarge small text.
This experiment reports target retrieval (presence among OCR lines), NOT a
single selected asset ID. The six test photos were inspected before this run.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_clean70_paired_study import clahe, model_restore, normalize, read_ocr, read_rgb, resize_pair, write_csv
from run_clean70_severity_pilot import generate_pair, orientation_score, rotated
from train_clean70_clahe_residual import BoundedResidual
from train_clean70_joint_nafnet import split_records

CONDITIONS = ("low_light", "low_light_motion_blur")
BRANCHES = ("raw", "clahe", "clahe_residual")


def load_model(path: Path, device: str) -> BoundedResidual:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BoundedResidual()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def fixed_tiles(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    h, w = image.shape[:2]
    boxes = ((0, 0, .62, .62), (.38, 0, 1, .62),
             (0, .38, .62, 1), (.38, .38, 1, 1))
    result = []
    for index, (x0, y0, x1, y1) in enumerate(boxes, 1):
        left, top = round(x0 * w), round(y0 * h)
        right, bottom = round(x1 * w), round(y1 * h)
        tile = image[top:bottom, left:right]
        if min(tile.shape[:2]) < 8:
            raise ValueError("Image too small for fixed tiles")
        scale = min(2.0, 1600 / max(tile.shape[:2]))
        if scale > 1.01:
            tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        result.append((f"tile_{index}", tile))
    return result


def scan(ocr: RapidOCR, image: np.ndarray) -> tuple[list[dict], float]:
    start = time.perf_counter()
    _, lines = read_ocr(ocr, image)
    return lines, round(1000 * (time.perf_counter() - start), 2)


def target_hit(lines: list[dict], target: str) -> int | str:
    if not target:
        return ""
    expected = normalize(target)
    return int(any(expected in normalize(line["text"]) for line in lines))


def clean_proxy_recall(lines: list[dict], clean_lines: list[dict]) -> float | str:
    tokens = {normalize(line["text"]) for line in clean_lines if len(normalize(line["text"])) >= 4}
    if not tokens:
        return ""
    observed = [normalize(line["text"]) for line in lines]
    return round(sum(any(token in value for value in observed) for token in tokens) / len(tokens), 4)


def evaluate_one(ocr: RapidOCR, model: BoundedResidual, record: dict, data: Path,
                 labels: dict[str, dict], split: str, condition: str, device: str,
                 tile_size: int, max_side: int) -> tuple[list[dict], list[dict]]:
    clean_original = read_rgb(data / record["clean_path"])
    if condition == "low_light":
        degraded_original = read_rgb(data / record["low_light_path"])
    else:
        _, degraded_original = generate_pair(clean_original, record, 7)
    clean = resize_pair(clean_original, max_side)
    raw = resize_pair(degraded_original, max_side)
    contrast = clahe(raw)
    residual = model_restore(contrast, model, device, False, tile_size)
    images = {"raw": raw, "clahe": contrast, "clahe_residual": residual}
    # The orientation is inferred from the degraded CLAHE view only.
    orientation = []
    for turns in range(4):
        lines, _ = scan(ocr, rotated(contrast, turns))
        orientation.append((orientation_score(lines), -turns, turns))
    turns = max(orientation)[2]
    clean_lines, _ = scan(ocr, rotated(clean, turns))  # evaluation proxy only
    draft = labels.get(record["id"])
    target = draft["target_text"] if draft else ""
    per_image, per_line = [], []
    branch_lines = {}
    for branch, image in images.items():
        oriented = rotated(image, turns)
        full, full_ms = scan(ocr, oriented)
        all_lines = list(full)
        tile_ms = 0.0
        for line in full:
            per_line.append({"split": split, "condition": condition, "id": record["id"],
                             "branch": branch, "view": "full", **line})
        for view, tile in fixed_tiles(oriented):
            lines, milliseconds = scan(ocr, tile)
            tile_ms += milliseconds
            all_lines.extend(lines)
            for line in lines:
                per_line.append({"split": split, "condition": condition, "id": record["id"],
                                 "branch": branch, "view": view, **line})
        branch_lines[branch] = all_lines
        for arm, lines, elapsed in ((f"{branch}_full", full, full_ms),
                                    (f"{branch}_multiscale", all_lines, full_ms + tile_ms)):
            per_image.append({"split": split, "condition": condition, "id": record["id"],
                              "source_group": record["source_group"], "arm": arm,
                              "turns_from_degraded": turns, "target_status": draft["verification_status"] if draft else "",
                              "target_text": target, "target_retrieval_hit": target_hit(lines, target),
                              "clean_ocr_proxy_recall": clean_proxy_recall(lines, clean_lines),
                              "candidate_lines": len(lines), "ocr_ms": round(elapsed, 2),
                              "psnr_db": round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 3),
                              "ssim": round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 4)})
    fused = sum((branch_lines[name] for name in BRANCHES), [])
    per_image.append({"split": split, "condition": condition, "id": record["id"],
                      "source_group": record["source_group"], "arm": "fusion_multiscale",
                      "turns_from_degraded": turns, "target_status": draft["verification_status"] if draft else "",
                      "target_text": target, "target_retrieval_hit": target_hit(fused, target),
                      "clean_ocr_proxy_recall": clean_proxy_recall(fused, clean_lines),
                      "candidate_lines": len(fused),
                      "ocr_ms": round(sum(r["ocr_ms"] for r in per_image if r["arm"].endswith("_multiscale")), 2),
                      "psnr_db": "", "ssim": ""})
    return per_image, per_line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/clean70_multiscale_ocr"))
    parser.add_argument("--conditions", default="low_light,low_light_motion_blur")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tile", type=int, default=384)
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args()
    conditions = tuple(args.conditions.split(","))
    if not conditions or any(c not in CONDITIONS for c in conditions) or len(set(conditions)) != len(conditions):
        parser.error("Invalid --conditions")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.data / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    train, val, test, split_info = split_records(records)
    if (len(train), len(val), len(test)) != (53, 11, 6):
        raise ValueError("Unexpected source-group split")
    with args.labels.open(encoding="utf-8", newline="") as stream:
        labels = {row["id"]: row for row in csv.DictReader(stream)}
    if set(labels) != {row["id"] for row in test}:
        raise ValueError("Draft target labels must cover exactly the six test sources")
    (args.output / "split.json").write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")
    model = load_model(args.checkpoint, args.device)
    ocr = RapidOCR()
    rows, line_rows = [], []
    start = time.perf_counter()
    for split, subset in (("val", val), ("test", test)):
        for condition in conditions:
            for position, record in enumerate(subset, 1):
                current, lines = evaluate_one(ocr, model, record, args.data, labels, split, condition,
                                              args.device, args.tile, args.max_side)
                rows.extend(current)
                line_rows.extend(lines)
                write_csv(args.output / "per_image.csv", rows)
                write_csv(args.output / "per_line.csv", line_rows)
                print(f"{split} {condition} {position}/{len(subset)} {record['id']} "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["split"], row["condition"], row["arm"])].append(row)
    summary = []
    for (split, condition, arm), part in sorted(grouped.items()):
        proxy = [float(r["clean_ocr_proxy_recall"]) for r in part if r["clean_ocr_proxy_recall"] != ""]
        summary.append({"split": split, "condition": condition, "arm": arm,
                        "images": len(part), "target_hits": sum(int(r["target_retrieval_hit"]) for r in part if r["target_retrieval_hit"] != ""),
                        "target_labeled": sum(r["target_retrieval_hit"] != "" for r in part),
                        "mean_clean_ocr_proxy_recall": round(float(np.mean(proxy)), 4) if proxy else "",
                        "median_ocr_ms": round(float(np.median([r["ocr_ms"] for r in part])), 1),
                        "mean_candidate_lines": round(float(np.mean([r["candidate_lines"] for r in part])), 1),
                        "mean_psnr_db": round(float(np.mean([r["psnr_db"] for r in part])), 3) if arm != "fusion_multiscale" else ""})
    write_csv(args.output / "summary.csv", summary)
    info = {"sources": 70, "val": 11, "test": 6, "conditions": conditions,
            "degradation": "simulated on clean images; mixed uses 7 px directional PSF",
            "orientation": "selected from degraded CLAHE OCR, never clean",
            "tiles": "fixed overlapping 2x2; up to 2x enlargement; no target-dependent ROI",
            "restoration": "frozen pre-trained CLAHE bounded residual checkpoint",
            "metric": "target-string retrieval among OCR lines, not single-ID selection",
            "labels": "six assistant visual drafts requiring source-owner verification",
            "test_status": "exploratory; same six photos previously inspected",
            "runtime_seconds": round(time.perf_counter() - start, 1)}
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    report = ["# Degraded-image multi-scale OCR", "",
              "Fixed tiles and orientation use only degraded images. Clean OCR provides a validation proxy only.",
              "Target retrieval means the full target appears in at least one OCR line. It is not a single selected identifier.",
              "The six draft target strings require confirmation and the six test photos were previously inspected.", "",
              "| Split | Condition | Arm | Target retrieval | Clean OCR proxy recall | Median OCR ms |",
              "|---|---|---|---:|---:|---:|"]
    for row in summary:
        report.append(f"| {row['split']} | {row['condition']} | {row['arm']} | "
                      f"{row['target_hits']}/{row['target_labeled']} | {row['mean_clean_ocr_proxy_recall']} | {row['median_ocr_ms']} |")
    (args.output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
