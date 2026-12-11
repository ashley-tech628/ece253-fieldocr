"""Disjoint public-data follow-up: OCR-aware gating, PSF error, severity grid.

All samples are IIIT5K public test word crops with synthetic corruption. The
development and evaluation subsets exclude the previous 300-image experiment.
Only the development labels select the OCR confidence margin; evaluation labels
are used once to measure the locked rule. No method is trained on test labels.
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
import rapidocr_onnxruntime
import skimage
import torch
from rapidocr_onnxruntime import RapidOCR
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from run_public_ocr_experiment import (
    NAF_CKPT, PARQUET, PILOT_INDICES, ROOT, ZERO_DIR, clahe, circular_blur,
    edit_distance, line_psf, load_nafnet, psf_otf, resized_word, sha256,
    synthetic_inputs, torch_restore, wiener_oracle,
)

BASE_SEED = 999
SPLIT_SEED = 2027
CANDIDATES = ("raw", "clahe", "nafnet", "clahe_then_nafnet")
MARGINS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 1.0)
GRID_BRIGHTNESS = (0.70, 1.00, 1.30)
GRID_LENGTHS = (5, 9, 13)


def splits(labels: list[str], dev_count: int, eval_count: int) -> tuple[list[int], list[int], list[int]]:
    eligible = [i for i, word in enumerate(labels) if 3 <= len(word.strip()) <= 16 and i not in PILOT_INDICES]
    previous = set(random.Random(BASE_SEED).sample(eligible, 300))
    remaining = [i for i in eligible if i not in previous]
    if dev_count + eval_count > len(remaining):
        raise ValueError("Not enough unused eligible IIIT5K words")
    chosen = random.Random(SPLIT_SEED).sample(remaining, dev_count + eval_count)
    return sorted(chosen[:dev_count]), sorted(chosen[dev_count:]), sorted(previous)


def recognize(ocr: RapidOCR, image: np.ndarray) -> tuple[str, float]:
    result, _ = ocr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), use_det=False, use_cls=False)
    if not result:
        return "", 0.0
    return str(result[0][0]).strip().upper(), float(result[0][1])


def evaluate(
    ocr: RapidOCR, clean: np.ndarray, image: np.ndarray, ground_truth: str,
    *, split: str, index: int, condition: str, method: str, restoration_ms: float,
    psf_length: int, psf_angle: float, brightness: float | None = None,
    nominal_length: int | None = None,
) -> dict[str, object]:
    start = time.perf_counter()
    prediction, confidence = recognize(ocr, image)
    ocr_ms = (time.perf_counter() - start) * 1000
    return {
        "split": split, "image_id": f"iiit5k_test_{index:04d}", "dataset_index": index,
        "condition": condition, "method": method, "ground_truth": ground_truth,
        "prediction": prediction, "confidence": round(confidence, 6),
        "exact": int(prediction == ground_truth),
        "edit_distance": edit_distance(ground_truth, prediction),
        "gt_characters": len(ground_truth),
        "psnr_db": round(float(peak_signal_noise_ratio(clean, image, data_range=255)), 5),
        "ssim": round(float(structural_similarity(clean, image, data_range=255, channel_axis=2)), 6),
        "restoration_ms": round(restoration_ms, 3), "ocr_ms": round(ocr_ms, 3),
        "psf_length": psf_length, "psf_angle": psf_angle,
        "brightness_multiplier": brightness if brightness is not None else "",
        "nominal_psf_length": nominal_length if nominal_length is not None else "",
    }


def save_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_timed(function, image: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = function(image)
    return result, (time.perf_counter() - start) * 1000


def candidate_images(source: np.ndarray, naf_model: torch.nn.Module) -> dict[str, tuple[np.ndarray, float]]:
    clahe_image, clahe_ms = apply_timed(clahe, source)
    naf_image, naf_ms = apply_timed(lambda x: torch_restore(x, naf_model, zero_dce=False), source)
    pair_image, pair_ms = apply_timed(lambda x: torch_restore(x, naf_model, zero_dce=False), clahe_image)
    return {
        "raw": (source, 0.0), "clahe": (clahe_image, clahe_ms),
        "nafnet": (naf_image, naf_ms),
        "clahe_then_nafnet": (pair_image, clahe_ms + pair_ms),
    }


def oracle_and_errors(source: np.ndarray, shape: tuple[int, int], length: int, angle: float):
    # These conditions explicitly use the true parameters to construct error cases.
    # They are sensitivity diagnostics, not blind PSF estimates.
    settings = {
        "wiener_oracle": (length, angle),
        "wiener_length_plus2": (length + 2, angle),
        "wiener_angle_plus15": (length, angle + 15),
        "wiener_both_error": (length + 2, angle + 15),
        "wiener_fixed_prior": (9, 75.0),
    }
    for name, (assumed_length, assumed_angle) in settings.items():
        transfer = psf_otf(line_psf(assumed_length, assumed_angle), shape)
        image, ms = apply_timed(lambda x: wiener_oracle(x, transfer), source)
        yield name, image, ms


def synthetic_grid_input(clean: np.ndarray, seed: int, brightness: float, length: int) -> tuple[np.ndarray, float]:
    # Same base geometry and angle for a given image across the 3x3 grid.
    rng = np.random.default_rng(seed)
    height, width = clean.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width]
    x, y = xx / max(1, width - 1), yy / max(1, height - 1)
    shadow_x = rng.uniform(0.25, 0.75)
    shadow = 1.0 - 0.4 * np.exp(-(((x - shadow_x) / 0.24) ** 2 + ((y - 0.5) / 0.5) ** 2))
    illumination = (0.28 + 0.15 * x + 0.04 * y) * shadow * brightness
    angle = float(rng.choice([15, 45, 75, 105, 135, 165]))
    transfer = psf_otf(line_psf(length, angle), (height, width))
    radiance = clean.astype(np.float32) / 255.0 * illumination[:, :, None]
    blurred = np.clip(circular_blur(radiance.astype(np.float32), transfer), 0, 1)
    # Independent but deterministic shot/read noise for each cell.
    noise_rng = np.random.default_rng(seed + length * 100 + round(brightness * 10000) * 1000)
    shot = noise_rng.poisson(blurred * 3000.0).astype(np.float32) / 3000.0
    read = noise_rng.normal(0, 0.003, blurred.shape).astype(np.float32)
    return np.clip(np.rint((shot + read) * 255), 0, 255).astype(np.uint8), angle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-count", type=int, default=200)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument("--grid-count", type=int, default=120, help="Must not exceed eval-count")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "followup_public")
    args = parser.parse_args()
    if not 0 < args.grid_count <= args.eval_count:
        parser.error("grid-count must be between 1 and eval-count")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    data = pq.read_table(PARQUET)
    dev_indices, eval_indices, previous_indices = splits(data.column("text").to_pylist(), args.dev_count, args.eval_count)
    assert not (set(dev_indices) & set(eval_indices))
    assert not (set(dev_indices + eval_indices) & set(previous_indices))
    naf_model = load_nafnet(args.device)
    ocr = RapidOCR()
    start_all = time.perf_counter()
    main_rows: list[dict[str, object]] = []

    for split, indices in (("dev", dev_indices), ("eval", eval_indices)):
        for pos, index in enumerate(indices, start=1):
            record = data.slice(index, 1).to_pylist()[0]
            clean = resized_word(record["image"]["bytes"])
            gt = record["text"].strip().upper()
            inputs, _, info = synthetic_inputs(clean, BASE_SEED * 100000 + index)
            for condition in ("low", "blur", "mixed"):
                source = inputs[condition]
                for method, (image, ms) in candidate_images(source, naf_model).items():
                    main_rows.append(evaluate(ocr, clean, image, gt, split=split, index=index,
                        condition=condition, method=method, restoration_ms=ms,
                        psf_length=info["length"], psf_angle=info["angle"]))
                if split == "eval" and condition in ("blur", "mixed"):
                    for method, image, ms in oracle_and_errors(source, clean.shape[:2], info["length"], info["angle"]):
                        main_rows.append(evaluate(ocr, clean, image, gt, split=split, index=index,
                            condition=condition, method=method, restoration_ms=ms,
                            psf_length=info["length"], psf_angle=info["angle"]))
            if pos % 25 == 0 or pos == len(indices):
                print(f"{split} {pos}/{len(indices)}; {time.perf_counter()-start_all:.1f}s", flush=True)
        save_rows(args.output / "main_per_image.csv", main_rows)
    print("Main rows saved; starting severity grid", flush=True)

    grid_rows: list[dict[str, object]] = []
    for pos, index in enumerate(eval_indices[:args.grid_count], start=1):
        record = data.slice(index, 1).to_pylist()[0]
        clean = resized_word(record["image"]["bytes"])
        gt = record["text"].strip().upper()
        seed = BASE_SEED * 100000 + index
        for brightness in GRID_BRIGHTNESS:
            for length in GRID_LENGTHS:
                source, angle = synthetic_grid_input(clean, seed, brightness, length)
                for method, (image, ms) in candidate_images(source, naf_model).items():
                    grid_rows.append(evaluate(ocr, clean, image, gt, split="eval_grid", index=index,
                        condition="mixed_grid", method=method, restoration_ms=ms,
                        psf_length=length, psf_angle=angle, brightness=brightness,
                        nominal_length=length))
        if pos % 20 == 0 or pos == args.grid_count:
            print(f"grid {pos}/{args.grid_count}; {time.perf_counter()-start_all:.1f}s", flush=True)
            save_rows(args.output / "grid_per_image.csv", grid_rows)

    manifest = {
        "scope": "IIIT5K public test word crops; synthetic corruption; no self-collected data",
        "dataset_sha256": sha256(PARQUET),
        "prior_experiment": "300 indices sampled from eligible IIIT5K test words with seed 999; all excluded",
        "split_seed": SPLIT_SEED, "dev_indices": dev_indices, "eval_indices": eval_indices,
        "grid_indices": eval_indices[:args.grid_count],
        "dev_count": len(dev_indices), "eval_count": len(eval_indices), "grid_count": args.grid_count,
        "candidate_methods": list(CANDIDATES), "confidence_margin_candidates": list(MARGINS),
        "gate": "choose highest OCR confidence among nonraw candidates only if it exceeds raw by margin; margin selected using dev exact accuracy only; tie chooses larger margin",
        "wiener": "oracle and true-parameter perturbations are diagnostic; fixed_prior (length 9 angle 75) uses no true PSF at inference but is not an estimated PSF",
        "severity_grid": {"brightness_multipliers": GRID_BRIGHTNESS, "psf_lengths": GRID_LENGTHS, "images": args.grid_count},
        "image_model": "same base low-light geometry/noise/circular blur as baseline; grid noise deterministic per image/cell",
        "nafnet_checkpoint_sha256": sha256(NAF_CKPT),
        "ocr_model_sha256": sha256(Path(rapidocr_onnxruntime.__file__).parent / "models" / "ch_PP-OCRv4_rec_infer.onnx"),
        "hardware": platform.platform(), "device": args.device, "torch": torch.__version__,
        "opencv": cv2.__version__, "numpy": np.__version__, "skimage": skimage.__version__,
        "runtime_seconds": round(time.perf_counter() - start_all, 3),
        "limitations": ["public word crops, not equipment IDs", "test-split-internal dev/eval split", "synthetic degradations", "prior observations motivated candidates", "no true blind PSF estimation"],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}; {len(main_rows)} main and {len(grid_rows)} grid rows", flush=True)


if __name__ == "__main__":
    main()
